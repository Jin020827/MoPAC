import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# 基础神经网络
class MLP(nn.Module):
    """基础多层感知机"""
    # 初始化函数
    def __init__(self, input_dim, output_dim, hidden_sizes=[256, 256], activation=F.relu, output_activation=None):
        super(MLP, self).__init__()
        self.activation = activation # 
        self.output_activation = output_activation
        
        layers = [] # 隐藏层
        prev_size = input_dim 
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, output_dim))
        
        self.layers = nn.ModuleList(layers)
    
    # 前向传播
    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if i == len(self.layers) - 1:  # 输出层
                x = layer(x)
                if self.output_activation is not None:
                    x = self.output_activation(x)
            else:
                x = self.activation(layer(x))
        return x

# V值预测网络
class ValueNetwork(nn.Module):
    """价值网络"""
    def __init__(self, state_dim, hidden_sizes=[256, 256]):
        super(ValueNetwork, self).__init__()
        self.mlp = MLP(state_dim, 1, hidden_sizes)
    
    def forward(self, state):
        return self.mlp(state)

# Q值预测网络
class QNetwork(nn.Module):
    """Q值网络"""
    def __init__(self, state_dim, action_dim, hidden_sizes=[256, 256]):
        super(QNetwork, self).__init__()
        self.mlp = MLP(state_dim + action_dim, 1, hidden_sizes)
    
    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.mlp(x)

# 竞争Q值预测网络
class DoubleQNetwork(nn.Module):
    """双Q网络（减少Q值过高估计）"""
    def __init__(self, state_dim, action_dim, hidden_sizes=[256, 256]):
        super(DoubleQNetwork, self).__init__()
        self.q1 = QNetwork(state_dim, action_dim, hidden_sizes)
        self.q2 = QNetwork(state_dim, action_dim, hidden_sizes)
    
    def forward(self, state, action):
        return self.q1(state, action), self.q2(state, action)

# 高斯策略网络
class GaussianPolicy(nn.Module):
    """高斯策略网络"""
    def __init__(self, state_dim, action_dim, hidden_sizes=[256, 256], log_std_min=-20, log_std_max=2):
        super(GaussianPolicy, self).__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        
        self.net = MLP(state_dim, hidden_sizes[-1], hidden_sizes[:-1])
        self.mean_layer = nn.Linear(hidden_sizes[-1], action_dim)
        self.log_std_layer = nn.Linear(hidden_sizes[-1], action_dim)
    
    def forward(self, state, deterministic=False, with_logprob=True):
        x = self.net(state)
        mean = self.mean_layer(x)
        log_std = self.log_std_layer(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        
        # 确定性动作
        if deterministic:
            action = mean
            log_prob = None
        # 从分布中随机采样动作
        else:
            normal = torch.distributions.Normal(mean, std)
            action = normal.rsample()  # 重参数化采样
            if with_logprob:
                log_prob = normal.log_prob(action).sum(axis=-1)
                log_prob -= (2 * (np.log(2) - action - F.softplus(-2 * action))).sum(axis=-1)  # 修正项
            else:
                log_prob = None
        
        # 使用tanh将动作限制在[-1, 1]范围内
        action = torch.tanh(action)
        
        return action, log_prob, mean, log_std

class DeterministicPolicy(nn.Module):
    """确定性策略网络"""
    def __init__(self, state_dim, action_dim, hidden_sizes=[256, 256]):
        super(DeterministicPolicy, self).__init__()
        self.mlp = MLP(state_dim, action_dim, hidden_sizes, output_activation=torch.tanh)
    
    def forward(self, state):
        return self.mlp(state)