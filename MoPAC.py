import torch
import numpy as np
import gymnasium as gym
from typing import List, Tuple, Dict
from sac import SAC, ReplayBuffer
from mpc import MPCController, MPRolloutGenerator, create_mopa_components_single
from env_model import SingleEnvNet, EnvModelTrainer
    

class MoPAC:
    """Model Predictive Actor-Critic 算法"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        action_range: Tuple[float, float] = (-1.0, 1.0),
        
        # SAC参数
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float = 0.2,
        
        # MPC参数
        mpc_horizon: int = 20,
        mpc_num_samples: int = 500,
        mpc_num_elite: int = 200,
        
        # 环境模型参数
        model_lr: float = 1e-3,
        
        # 训练参数
        model_replay_ratio: float = 0.3,
        min_rollout_length: int = 5,
        max_rollout_length: int = 15,
        real_batch_size: int = 512,
        model_batch_size: int = 256,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_range = action_range
        self.device = device
        self.model_replay_ratio = model_replay_ratio
        self.real_batch_size = real_batch_size
        self.model_batch_size = model_batch_size
        
        # 1. 初始化SAC算法
        self.sac = SAC(
            state_dim=state_dim,
            action_dim=action_dim,
            action_range=action_range,
            lr=lr,
            gamma=gamma,
            tau=tau,
            alpha=alpha,
            device=device
        )
        
        # 2. 初始化环境模型和MPC组件
        self.env_model, self.policy_network, self.value_network, self.mpc_controller = (
            create_mopa_components_single(
                state_dim=state_dim,
                action_dim=action_dim,
                action_range=action_range,
                device=device
            )
        )
        
        # 3. 环境模型训练器
        self.env_model_trainer = EnvModelTrainer(self.env_model, lr=model_lr)
        
        # 4. MPC rollout生成器
        self.mpc_controller.horizon = mpc_horizon
        self.mpc_controller.num_samples = mpc_num_samples
        self.mpc_controller.num_elite = mpc_num_elite
        
        self.rollout_generator = MPRolloutGenerator(
            mpc_controller=self.mpc_controller,
            model_replay_ratio=model_replay_ratio,
            min_rollout_length=min_rollout_length,
            max_rollout_length=max_rollout_length
        )
        
        # 5. 回放缓冲区
        self.real_buffer = ReplayBuffer(state_dim, action_dim, max_size=int(1e6))
        self.model_buffer = ReplayBuffer(state_dim, action_dim, max_size=int(1e5))
        
        # 训练统计
        self.training_step = 0

    # 动作选择：选择策略网络预测的动作并执行    
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """选择动作（使用SAC策略）"""
        return self.sac.select_action(state, deterministic)
    
    # 记录与环境交互的结果，保存经验
    def store_real_transition(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """存储真实环境转移"""
        self.real_buffer.add(state, action, reward, next_state, done)
    
    def train_step(self) -> Dict[str, float]:
        """执行一次训练步骤"""
        self.training_step += 1
        losses = {}
        
        # 1. 训练环境模型
        if self.real_buffer.size > self.real_batch_size:
            model_loss = self._train_env_model()
            losses['model_loss'] = model_loss
        
        # 2. 生成模型预测rollouts
        if self.real_buffer.size > 1000:  # 有足够真实数据后才开始MPC
            self._generate_model_rollouts()
        
        # 3. 更新SAC策略（混合真实数据和模型数据）
        if self.real_buffer.size > self.real_batch_size:
            sac_losses = self._update_sac_policy()
            losses.update(sac_losses)
        
        return losses
    
    # 训练环境动力学模型
    def _train_env_model(self) -> float:
        """训练环境动力学模型"""
        # 从真实缓冲区采样
        states, actions, _, next_states, _ = self.real_buffer.sample(self.real_batch_size)
        
        # 转换为张量
        state_tensor = torch.FloatTensor(states).to(self.device)
        action_tensor = torch.FloatTensor(actions).to(self.device)
        next_state_tensor = torch.FloatTensor(next_states).to(self.device)
        
        # 训练环境模型
        model_loss = self.env_model_trainer.train_step(
            state_tensor, action_tensor, next_state_tensor
        )
        
        return model_loss
    
    # 将专家轨迹转换为训练经验
    def _generate_model_rollouts(self):
        """生成模型预测rollouts并存储到模型缓冲区"""
        # 从真实数据中采样起始状态
        if self.real_buffer.size < 50:
            return
            
        # 采样一些真实状态作为MPC起始点
        real_states = []
        real_actions = []
        real_rewards = []
        
        # 从真实缓冲区获取最新的一些数据
        indices = np.random.choice(self.real_buffer.size, size=min(50, self.real_buffer.size), replace=False)
        real_states = self.real_buffer.state[indices]
        real_actions = self.real_buffer.action[indices]
        real_rewards = self.real_buffer.reward[indices].flatten()
        
        # 生成模型rollouts
        num_rollouts = max(1, int(self.model_replay_ratio * 10))
        model_transitions = self.rollout_generator.generate_rollouts(
            real_states.tolist(),
            real_actions.tolist(),
            real_rewards.tolist(),
            num_rollouts
        )
        
        # 存储到模型缓冲区
        for state, action, reward, next_state, done in model_transitions:
            self.model_buffer.add(state, action, reward, next_state, done)
    
    # 更新SAC网络
    def _update_sac_policy(self) -> Dict[str, float]:
        """更新SAC策略（混合真实和模型数据）"""
        # 确定批次大小
        real_batch_size = self.real_batch_size
        model_batch_size = int(self.model_replay_ratio * real_batch_size)
        total_batch_size = real_batch_size + model_batch_size
        
        # 从真实缓冲区采样
        real_states, real_actions, real_rewards, real_next_states, real_dones = self.real_buffer.sample(real_batch_size)

        # 从模型缓冲区采样（如果有足够数据）
        if self.model_buffer.size >= model_batch_size:
            model_states, model_actions, model_rewards, model_next_states, model_dones = self.model_buffer.sample(model_batch_size)
            
            # 合并数据
            mixed_states = np.concatenate([real_states, model_states], axis=0)
            mixed_actions = np.concatenate([real_actions, model_actions], axis=0)
            mixed_rewards = np.concatenate([real_rewards, model_rewards], axis=0)
            mixed_next_states = np.concatenate([real_next_states, model_next_states], axis=0)
            mixed_dones = np.concatenate([real_dones, model_dones], axis=0)
            
            # 创建混合回放缓冲区用于SAC更新
            class MixedReplayBuffer:
                def __init__(self, state, action, reward, next_state, done):
                    self.state = state
                    self.action = action
                    self.reward = reward
                    self.next_state = next_state
                    self.done = done
                    self.size = len(state)
                
                def sample(self, batch_size):
                    indices = np.random.randint(0, self.size, size=batch_size)
                    return (
                        self.state[indices],
                        self.action[indices],
                        self.reward[indices],
                        self.next_state[indices],
                        self.done[indices]
                    )
            
            mixed_buffer = MixedReplayBuffer(
                mixed_states, mixed_actions, mixed_rewards, mixed_next_states, mixed_dones
            )
            
            # 使用混合数据更新SAC
            sac_losses = self.sac.update(mixed_buffer, total_batch_size)
        else:
            # 只有真实数据时使用真实数据更新
            sac_losses = self.sac.update(self.real_buffer, real_batch_size)
        
        return sac_losses
    
    def sync_networks(self):
        """同步SAC网络到MPC组件"""
        # 将SAC的策略网络参数复制到MPC的策略网络
        self.policy_network.load_state_dict(self.sac.policy.state_dict())
        
        # 将SAC的Q网络参数复制到MPC的价值网络（近似）
        # 注意：这里需要适配，因为SAC使用双Q网络而MPC使用单一价值网络
        # 简单起见，使用第一个Q网络作为价值网络
        q1_state_dict = self.sac.q_network.q1.state_dict()
        adapted_state_dict = {}
        for key, value in q1_state_dict.items():
            # 适配层名称（如果必要）
            if 'mlp.layers' in key:
                new_key = key.replace('mlp.layers', 'layers')
                adapted_state_dict[new_key] = value
            else:
                adapted_state_dict[key] = value
        
        try:
            self.value_network.load_state_dict(adapted_state_dict, strict=False)
        except:
            print("Warning: Value network synchronization failed, continuing...")
    
    def save_models(self, filename: str):
        """保存所有模型"""
        checkpoint = {
            'sac_state_dict': self.sac.save(filename + '_sac.pth'),
            'env_model_state_dict': self.env_model.state_dict(),
            'env_model_trainer_optimizer': self.env_model_trainer.optimizer.state_dict(),
            'training_step': self.training_step
        }
        torch.save(checkpoint, filename + '_mopac.pth')
    
    def load_models(self, filename: str):
        """加载所有模型"""
        checkpoint = torch.load(filename + '_mopac.pth')
        
        # 加载SAC
        self.sac.load(filename + '_sac.pth')
        
        # 加载环境模型
        self.env_model.load_state_dict(checkpoint['env_model_state_dict'])
        self.env_model_trainer.optimizer.load_state_dict(
            checkpoint['env_model_trainer_optimizer']
        )
        
        self.training_step = checkpoint['training_step']
        
        # 同步网络
        self.sync_networks()

# Humanoid-v4环境的训练循环示例
def train_mopac_humanoid(env, max_steps: int = 100000):
    """在Humanoid-v4环境中训练MoPAC"""
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_range = (env.action_space.low[0], env.action_space.high[0])
    
    print(f"State dim: {state_dim}, Action dim: {action_dim}, Action range: {action_range}")
    
    # 初始化MoPAC
    mopac = MoPAC(
        state_dim=state_dim,
        action_dim=action_dim,
        action_range=action_range,
        mpc_horizon=15,  # Humanoid需要较长的规划时域
        real_batch_size=256,
        model_batch_size=128
    )
    
    # 训练循环
    episode = 0
    total_steps = 0
    
    while total_steps < max_steps:
        state, _ = env.reset()
        episode_reward = 0
        episode_steps = 0
        done = False
        
        while not done and episode_steps < 1000:  # 限制每回合最大步数
            # 选择动作
            action = mopac.select_action(state)
            
            # 执行动作
            next_state, reward, done, truncated, info = env.step(action)
            done = done or truncated
            
            # 存储真实转移
            mopac.store_real_transition(state, action, reward, next_state, done)
            
            # 训练步骤
            if total_steps % 4 == 0:  # 每4步训练一次
                losses = mopac.train_step()
                
                
                # 定期同步网络
                if total_steps % 1000 == 0:
                    mopac.sync_networks()
            
            state = next_state
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            
            # 定期输出训练信息
            if total_steps % 1000 == 0:
                print(f"Step {total_steps}, Episode {episode}, Reward: {episode_reward:.2f}")
                if losses:
                    print(f"Losses: {losses}")
        
        episode += 1
        
    # 定期保存模型
    mopac.save_models(f"mopac_humanoid_episode_{episode}")
    
    env.close()
    return mopac

# 测试函数
def test_model_performance(env, model_path: str, num_episodes: int = 10, render: bool = False):
    """测试当前训练模型在环境中的性能"""
    print("=" * 50)
    print("测试模型性能")
    print("=" * 50)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_range = (env.action_space.low[0], env.action_space.high[0])
    
    # 加载模型
    mopac = MoPAC(
        state_dim=state_dim,
        action_dim=action_dim,
        action_range=action_range
    )
    mopac.load_models(model_path)
    print(f"✓ 模型加载成功: {model_path}")
    
    # 测试
    episode_rewards = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action = mopac.select_action(state, deterministic=True)
            next_state, reward, done, truncated, _ = env.step(action)
            done = done or truncated
            
            if render:
                env.render()
            
            state = next_state
            episode_reward += reward
        
        episode_rewards.append(episode_reward)
        print(f"回合 {episode + 1}: 奖励 = {episode_reward:.2f}")
    
    # 输出统计结果
    avg_reward = np.mean(episode_rewards)
    print(f"\n平均奖励: {avg_reward:.2f} ± {np.std(episode_rewards):.2f}")
    print(f"最大奖励: {np.max(episode_rewards):.2f}")
    print(f"最小奖励: {np.min(episode_rewards):.2f}")
    
    return avg_reward

# 使用示例
if __name__ == "__main__":
    
    # 创建Humanoid-v4环境
    env = gym.make('Humanoid-v5')
    
    # 开始训练
    mopac_agent = train_mopac_humanoid(env)