import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from model import MLP

class ProbabilisticEnvNet(nn.Module):
    """概率性环境动力学模型（单个模型版本）"""
    def __init__(self, state_dim, action_dim, hidden_sizes=[200, 200], output_dim=None):
        super(ProbabilisticEnvNet, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.output_dim = output_dim or state_dim
        
        # 输出均值和对数方差
        self.net = MLP(state_dim + action_dim, 2 * self.output_dim, hidden_sizes)
    
    def forward(self, state, action):
        """前向传播"""
        # 确保输入维度一致
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if action.dim() == 1:
            action = action.unsqueeze(0)
            
        x = torch.cat([state, action], dim=-1)
        output = self.net(x)
        
        mean, log_std = torch.chunk(output, 2, dim=-1)
        log_std = torch.clamp(log_std, -10, 2)  # 限制对数方差范围
        
        return mean, log_std
    
    def predict(self, state, action, deterministic=False):
        """预测下一个状态"""
        mean, log_std = self.forward(state, action)
        
        if deterministic:
            next_state = mean
        else:
            std = torch.exp(log_std)
            normal = torch.distributions.Normal(mean, std)
            next_state = normal.rsample()  # 重参数化采样
        
        # 如果输入是单样本，输出也应该是单样本
        if state.dim() == 1:
            next_state = next_state.squeeze(0)
        
        return next_state
    
class SingleEnvNet(nn.Module):
    """单环境动力学模型"""
    def __init__(self, state_dim, action_dim, hidden_sizes=[200, 200]):
        super(SingleEnvNet, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 单个概率环境模型
        self.model = ProbabilisticEnvNet(state_dim, action_dim, hidden_sizes)
        
        # 跟踪验证损失（用于监控）
        self.validation_loss = torch.tensor(float('inf'))
    
    def forward(self, state, action):
        """前向传播"""
        return self.model(state, action)
    
    def predict(self, state, action, deterministic=False):
        """预测下一个状态"""
        return self.model.predict(state, action, deterministic)
    
    def update_validation_loss(self, loss):
        """更新验证损失（用于监控）"""
        self.validation_loss = loss

class EnvModelTrainer:
    """环境模型训练器（单个模型版本）"""
    def __init__(self, model, lr=1e-3, weight_decay=1e-4):
        self.model = model
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.device = next(self.model.parameters()).device
    
    def train_step(self, state_batch, action_batch, next_state_batch):
        """训练步骤"""
        
        state_batch = state_batch.to(self.device)
        action_batch = action_batch.to(self.device)
        next_state_batch = next_state_batch.to(self.device)

        self.model.train()
        self.optimizer.zero_grad()
        
        # 单个模型的训练
        mean, log_std = self.model(state_batch, action_batch)
        std = torch.exp(log_std)
        
        # 负对数似然损失
        normal = torch.distributions.Normal(mean, std)
        nll_loss = -normal.log_prob(next_state_batch).mean()
        
        nll_loss.backward()
        self.optimizer.step()
        
        return nll_loss.item()
    
    def validation_step(self, state_batch, action_batch, next_state_batch):
        """验证步骤"""
        self.model.eval()
        with torch.no_grad():
            mean, log_std = self.model(state_batch, action_batch)
            std = torch.exp(log_std)
            
            normal = torch.distributions.Normal(mean, std)
            nll_loss = -normal.log_prob(next_state_batch).mean()
            
            # 更新验证损失
            self.model.update_validation_loss(nll_loss)
        
        return nll_loss.item()