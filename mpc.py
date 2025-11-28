import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Optional
from env_model import SingleEnvNet
from model import GaussianPolicy, ValueNetwork

# mpc算法：生成轨迹
class MPCController:
    """模型预测控制器（基于i-MPPI）"""
    
    def __init__(
        self,
        state_dim: int, # 状态空间维度
        action_dim: int, # 动作空间维度
        env_model: SingleEnvNet, # 单网络环境模型
        policy_network: GaussianPolicy, # 策略网络
        value_network: nn.Module, # 价值网络
        action_range: Tuple[float, float] = (-1.0, 1.0), # 动作范围
        horizon: int = 10, # 预测空间维度
        num_samples: int = 1000, # 采样轨迹数量
        num_elite: int = 100, # 精英轨迹数量 
        temperature: float = 1.0, # 温度参数
        noise_std: float = 0.5, # 动作噪声标准差
        lambda_: float = 1.0, # 重要性采样参数
        gamma: float = 0.99, # 折扣因子
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.env_model = env_model.to(device)
        self.policy_network = policy_network.to(device)
        self.value_network = value_network.to(device)
        self.action_range = action_range
        self.horizon = horizon
        self.num_samples = num_samples
        self.num_elite = num_elite
        self.temperature = temperature
        self.noise_std = noise_std
        self.lambda_ = lambda_
        self.gamma = gamma
        self.device = device
        
        # 动作范围
        self.action_low, self.action_high = action_range
        
    def model_predictive_rollouts(
        self,
        start_state: np.ndarray,
        annealing_param: float = 1.0,
        actuation_noise: Optional[torch.distributions.Distribution] = None
    ) -> Tuple[np.ndarray, np.ndarray, List[float]]:
        """
        模型预测rollouts - 算法1的实现
        
        Args:
            start_state: 起始状态
            annealing_param: 退火参数，用于调整规划时域
            actuation_noise: 动作噪声分布
            
        Returns:
            optimal_actions: 最优动作序列
            optimal_states: 最优状态序列  
            trajectory_rewards: 轨迹奖励
        """
        # 调整规划时域（模拟退火）
        effective_horizon = self._anneal_horizon(annealing_param)
        
        # 初始化噪声分布，后续从分布中采样
        # 扩展轨迹的多样性，否则预测出来出来的轨迹都是类似的，没有参考价值
        if actuation_noise is None:
            actuation_noise = torch.distributions.Normal(
                torch.zeros(self.action_dim, device=self.device), 
                self.noise_std * torch.ones(self.action_dim, device=self.device)
            )
        
        # 从策略网络采样初始动作序列
        initial_actions = self._sample_initial_actions(
            start_state, effective_horizon
        )
        
        # 生成候选轨迹
        trajectories, rewards = self._generate_candidate_trajectories(
            start_state, initial_actions, actuation_noise, effective_horizon
        )
        
        # 重要性采样选择最优轨迹
        optimal_actions, optimal_states = self._importance_sampling(
            trajectories, rewards, initial_actions, start_state
        )
        
        return optimal_actions, optimal_states, rewards
    
    # 模拟退火机制动态调整预测时域大小
    def _anneal_horizon(self, annealing_param: float) -> int:
        return max(1, int(self.horizon * annealing_param))
    
    # 采样动作序列（控制时域）
    def _sample_initial_actions(
        self, 
        start_state: np.ndarray, 
        horizon: int
    ) -> torch.Tensor:
        """从策略网络采样初始动作序列"""
        state_tensor = torch.FloatTensor(start_state).unsqueeze(0).to(self.device)
        
        initial_actions = []
        current_state = state_tensor
        
        for _ in range(horizon):
            with torch.no_grad():
                action, _, _, _ = self.policy_network(
                    current_state, deterministic=False, with_logprob=False
                )
            initial_actions.append(action)
            
            # 预测下一个状态（使用环境模型）
            next_state = self.env_model.predict(
                current_state, action, deterministic=True
            )
            current_state = next_state
        
        return torch.stack(initial_actions).squeeze(1)
    
    # 由控制序列预测多条轨迹
    def _generate_candidate_trajectories(
        self,
        start_state: np.ndarray,
        initial_actions: torch.Tensor,
        noise_dist: torch.distributions.Distribution,
        horizon: int
    ) -> Tuple[List[torch.Tensor], List[float]]:
        """生成候选轨迹"""
        trajectories = []
        trajectory_rewards = []
        
        for i in range(self.num_samples):
            # 为每个样本生成噪声序列
            noise_sequence = noise_dist.sample((horizon,))
            
            # 生成轨迹
            states, actions, rewards = self._simulate_trajectory(
                start_state, initial_actions, noise_sequence, horizon
            )
            
            trajectories.append((states, actions))
            trajectory_rewards.append(sum(rewards))
        
        return trajectories, trajectory_rewards
    
    # 由控制序列计算单条轨迹
    def _simulate_trajectory(
        self,
        start_state: np.ndarray,
        initial_actions: torch.Tensor,
        noise_sequence: torch.Tensor,
        horizon: int
    ) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
        """模拟单条轨迹"""
        states = [torch.FloatTensor(start_state).to(self.device)]
        actions = []
        rewards = []
        
        current_state = states[0]
        
        for t in range(horizon):
            # 确保动作维度正确
            if initial_actions[t].dim() == 1:
                action_t = initial_actions[t].unsqueeze(0)
            else:
                action_t = initial_actions[t]
                
            # 添加噪声的动作
            noisy_action = action_t + noise_sequence[t].unsqueeze(0).to(self.device)
            noisy_action = torch.clamp(noisy_action, -1.0, 1.0)
            
            # 预测下一个状态
            next_state = self.env_model.predict(
                current_state, noisy_action, deterministic=True
            )
            
            # 如果返回的是批量结果，取第一个
            if next_state.dim() > 1 and next_state.shape[0] == 1:
                next_state = next_state.squeeze(0)
            
            # 计算奖励
            reward = self._compute_reward(current_state, noisy_action.squeeze(0), next_state)
            
            states.append(next_state)
            actions.append(noisy_action.squeeze(0))
            rewards.append(reward * (self.gamma ** t))
            
            current_state = next_state
        
        # 添加终端状态的价值函数
        if current_state.dim() == 1:
            current_state_batch = current_state.unsqueeze(0)
        else:
            current_state_batch = current_state
            
        terminal_value = self.value_network(current_state_batch).item()
        rewards.append(terminal_value * (self.gamma ** horizon))
        
        return torch.stack(states), torch.stack(actions), rewards
    
    # 计算轨迹奖励
    def _compute_reward(
        self, 
        state: torch.Tensor, 
        action: torch.Tensor, 
        next_state: torch.Tensor
    ) -> float:
        """
        计算奖励函数
        需要根据具体任务实现，这里提供通用模板
        """
        # 示例：简单的位置跟踪奖励
        if hasattr(self, 'target_state'):
            # 如果有目标状态，计算跟踪误差
            position_error = torch.norm(next_state[:3] - self.target_state[:3])
            reward = -position_error.item()
        else:
            # 默认奖励
            reward = -torch.norm(action).item() * 0.01  # 动作惩罚
        
        return reward
    
    # 重要性采样
    def _importance_sampling(
        self,
        trajectories: List[Tuple[torch.Tensor, torch.Tensor]],
        rewards: List[float],
        initial_actions: torch.Tensor,
        start_state: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """重要性采样选择最优轨迹"""
        rewards_array = np.array(rewards)
        
        # 转换为成本（负奖励）
        costs = -rewards_array
        
        # 计算最小成本
        min_cost = np.min(costs)
        
        # 计算重要性权重
        eta = np.sum(np.exp(-(costs - min_cost) / self.lambda_))
        weights = np.exp(-(costs - min_cost) / self.lambda_) / eta
        
        # 选择精英样本
        elite_indices = np.argsort(costs)[:self.num_elite]
        elite_weights = weights[elite_indices]
        elite_weights = elite_weights / np.sum(elite_weights)  # 重新归一化
        
        # 加权平均得到最优动作序列
        horizon = len(initial_actions)
        optimal_actions = np.zeros((horizon, self.action_dim))
        
        for t in range(horizon):
            for i, idx in enumerate(elite_indices):
                _, actions = trajectories[idx]
                optimal_actions[t] += elite_weights[i] * actions[t].cpu().numpy()
        
        # 模拟最优动作序列得到状态序列
        optimal_states = self._simulate_optimal_trajectory(start_state, optimal_actions)
        
        return optimal_actions, optimal_states
    
    # 模拟最优控制序列轨迹
    def _simulate_optimal_trajectory(
        self, 
        start_state: np.ndarray, 
        optimal_actions: np.ndarray
    ) -> np.ndarray:
        """模拟最优动作序列得到状态序列"""
        states = [start_state]
        current_state = torch.FloatTensor(start_state).to(self.device)
        
        for action in optimal_actions:
            action_tensor = torch.FloatTensor(action).unsqueeze(0).to(self.device)
            next_state = self.env_model.predict(
                current_state, action_tensor, deterministic=True
            ).squeeze(0)
            
            states.append(next_state.cpu().detach().numpy())
            current_state = next_state
        
        return np.array(states)
    
    def set_target_state(self, target_state: np.ndarray):
        """设置目标状态（用于奖励计算）"""
        self.target_state = torch.FloatTensor(target_state).to(self.device)

# 将轨迹拆分为经验存储
class MPRolloutGenerator:
    """模型预测rollouts生成器（用于MoPAC训练）"""
    
    def __init__(
        self,
        mpc_controller: MPCController,
        model_replay_ratio: float = 0.5,
        min_rollout_length: int = 1,
        max_rollout_length: int = 15
    ):
        self.mpc = mpc_controller
        self.model_replay_ratio = model_replay_ratio
        self.min_rollout_length = min_rollout_length
        self.max_rollout_length = max_rollout_length
        
    def generate_rollouts(
        self,
        real_states: List[np.ndarray],
        real_actions: List[np.ndarray],
        real_rewards: List[float],
        num_rollouts: int
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        生成模型预测rollouts数据
        
        Returns:
            List of (state, action, reward, next_state, done) transitions
        """
        model_transitions = []
        
        for _ in range(num_rollouts):
            # 从真实数据中随机选择起始状态
            start_idx = np.random.randint(0, len(real_states))
            start_state = real_states[start_idx]
            
            # 随机选择rollout长度
            rollout_length = np.random.randint(
                self.min_rollout_length, self.max_rollout_length + 1
            )
            
            # 生成MPC轨迹
            optimal_actions, optimal_states, trajectory_rewards = (
                self.mpc.model_predictive_rollouts(start_state)
            )
            
            # 将轨迹分解为单步转移
            for t in range(min(rollout_length, len(optimal_actions))):
                state = optimal_states[t]
                action = optimal_actions[t]
                next_state = optimal_states[t + 1]
                reward = trajectory_rewards[t] if t < len(trajectory_rewards) else 0.0
                done = 0.0  # 模型生成的数据没有终止标志
                
                model_transitions.append((state, action, reward, next_state, done))
        
        return model_transitions

# 创建单模型mpc控制器
def create_mopa_components_single(
    state_dim: int,
    action_dim: int,
    action_range: Tuple[float, float] = (-1.0, 1.0),
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
):
    """创建MoPAC所需的所有组件（单个模型版本）"""
    
    # 创建单个环境模型
    env_model = SingleEnvNet(state_dim, action_dim)
    
    # 创建策略网络
    policy_network = GaussianPolicy(state_dim, action_dim)
    
    # 创建价值网络
    value_network = ValueNetwork(state_dim)
    
    # 创建MPC控制器
    mpc_controller = MPCController(
        state_dim=state_dim,
        action_dim=action_dim,
        env_model=env_model,  # 使用单个模型
        policy_network=policy_network,
        value_network=value_network,
        action_range=action_range,
        device=device
    )
    
    return env_model, policy_network, value_network, mpc_controller

# 工具函数
def normalize_actions(actions: np.ndarray, action_range: Tuple[float, float]) -> np.ndarray:
    """将动作从[-1, 1]归一化到实际动作范围"""
    low, high = action_range
    return low + (actions + 1.0) * (high - low) / 2.0

def denormalize_actions(actions: np.ndarray, action_range: Tuple[float, float]) -> np.ndarray:
    """将动作从实际范围反归一化到[-1, 1]"""
    low, high = action_range
    return 2.0 * (actions - low) / (high - low) - 1.0