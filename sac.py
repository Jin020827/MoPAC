import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from copy import deepcopy
from model import DoubleQNetwork, GaussianPolicy

# SAC算法 - 使用双Q网络，不使用价值网络
class SAC:
    """Soft Actor-Critic 算法 - 标准实现（双Q网络）"""
    def __init__(
        self,
        state_dim,
        action_dim,
        action_range=(-1.0, 1.0),
        lr=3e-4,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        automatic_entropy_tuning=True,
        hidden_sizes=[256, 256],
        device='cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.state_dim = state_dim # 状态维度
        self.action_dim = action_dim # 动作维度
        self.action_range = action_range # 动作范围
        self.gamma = gamma # 奖励折扣率
        self.tau = tau # 目标网络软更新系数
        self.alpha = alpha # 熵权重系数
        self.automatic_entropy_tuning = automatic_entropy_tuning # 自动调整熵权重
        self.device = device
        
        # 策略网络
        self.policy = GaussianPolicy(state_dim, action_dim, hidden_sizes).to(device)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        
        # 双Q网络
        self.q_network = DoubleQNetwork(state_dim, action_dim, hidden_sizes).to(device)
        self.q_optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        
        # 目标Q网络
        self.target_q_network = deepcopy(self.q_network).to(device)
        
        # 自动调整熵权重
        if automatic_entropy_tuning:
            self.target_entropy = -torch.prod(torch.Tensor([action_dim]).to(device)).item()
            self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
    
    @property
    def alpha_(self):
        return self.log_alpha.exp() if self.automatic_entropy_tuning else self.alpha
    
    # 动作选择
    def select_action(self, state, deterministic=False):
        """选择动作"""
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action, _, _, _ = self.policy(state, deterministic=deterministic, with_logprob=False)
        action = action.cpu().numpy()[0]
        
        # 将动作从[-1, 1]映射到实际动作范围
        low, high = self.action_range
        action = low + (action + 1.0) * (high - low) / 2.0
        return action
    
    # 参数更新
    def update(self, replay_buffer, batch_size=256):
        """更新网络参数"""
        # 从回放缓冲区采样
        state, action, reward, next_state, done = replay_buffer.sample(batch_size)
        
        # 转换为张量
        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        done = torch.FloatTensor(done).to(self.device)

        # 确保reward和done是正确形状
        if reward.dim() == 1:
            reward = reward.unsqueeze(1)
        if done.dim() == 1:
            done = done.unsqueeze(1)
        
        # 更新Q网络
        with torch.no_grad():
            next_action, next_log_prob, _, _ = self.policy(next_state)
            q1_next, q2_next = self.target_q_network(next_state, next_action)
            q_next = torch.min(q1_next, q2_next) - self.alpha_ * next_log_prob.unsqueeze(1)
            q_target = reward + (1 - done) * self.gamma * q_next
        
        # 计算Q损失
        q1, q2 = self.q_network(state, action)
        q1_loss = F.mse_loss(q1, q_target)
        q2_loss = F.mse_loss(q2, q_target)
        q_loss = q1_loss + q2_loss
        
        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()
        
        # 更新策略网络
        new_action, log_prob, _, _ = self.policy(state) # 预测动作
        q1_new, q2_new = self.q_network(state, new_action) # 执行动作计算新Q值
        q_new = torch.min(q1_new, q2_new) # 取较小的Q值
        
        policy_loss = (self.alpha_ * log_prob.unsqueeze(1) - q_new).mean() # 计算策略损失
        
        self.policy_optimizer.zero_grad() # 梯度清零
        policy_loss.backward() # 反向传播计算梯度
        self.policy_optimizer.step() # 参数更新
        
        # 自动调整熵权重
        if self.automatic_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
        
        # 软更新目标Q网络
        self.soft_update(self.q_network, self.target_q_network)
        
        return {
            'q_loss': q_loss.item(),
            'policy_loss': policy_loss.item(),
            'alpha': self.alpha_.item()
        }
    
    # 软更新目标网络参数
    def soft_update(self, source, target):
        """软更新目标网络"""
        for param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
    
    # 保存模型
    def save(self, filename):
        """保存模型"""
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'q_network_state_dict': self.q_network.state_dict(),
            'target_q_network_state_dict': self.target_q_network.state_dict(),
            'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
            'q_optimizer_state_dict': self.q_optimizer.state_dict(),
            'log_alpha': self.log_alpha if self.automatic_entropy_tuning else None,
            'alpha_optimizer_state_dict': self.alpha_optimizer.state_dict() if self.automatic_entropy_tuning else None,
        }, filename)
    
    # 加载模型
    def load(self, filename):
        """加载模型"""
        checkpoint = torch.load(filename)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_q_network.load_state_dict(checkpoint['target_q_network_state_dict'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
        self.q_optimizer.load_state_dict(checkpoint['q_optimizer_state_dict'])
        
        if self.automatic_entropy_tuning and checkpoint['log_alpha'] is not None:
            self.log_alpha = checkpoint['log_alpha']
            self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer_state_dict'])


class ReplayBuffer:
    """经验回放缓冲区"""
    def __init__(self, state_dim, action_dim, max_size=int(1e6)):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        
        self.state = np.zeros((max_size, state_dim))
        self.action = np.zeros((max_size, action_dim))
        self.reward = np.zeros((max_size, 1))  # 保持二维形状
        self.next_state = np.zeros((max_size, state_dim))
        self.done = np.zeros((max_size, 1))    # 保持二维形状
    
    def add(self, state, action, reward, next_state, done):
        """添加经验"""
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.reward[self.ptr] = reward
        self.next_state[self.ptr] = next_state
        self.done[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
    
    def sample(self, batch_size):
        """采样经验"""
        ind = np.random.randint(0, self.size, size=batch_size)
        
        return (
            self.state[ind],
            self.action[ind],
            self.reward[ind].flatten(),  # 展平reward
            self.next_state[ind],
            self.done[ind].flatten()     # 展平done
        )