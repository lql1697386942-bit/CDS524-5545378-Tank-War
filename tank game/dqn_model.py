# -*- coding: utf-8 -*-
"""
CDS524 Reinforcement Learning Course Assignment - DQN Model and Experience Replay Module
dqn_model.py - Deep Q Network, experience pool, epsilon-greedy strategy

Network structure: 4 fully connected layers 256->128->64->5
Activation function: ReLU
Output: Q values for 5 actions
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from typing import List, Tuple, Optional

# Action space dimension
NUM_ACTIONS = 6
STATE_DIM = 42


# ==================== Experience Replay Buffer ====================
class ReplayBuffer:
    """
    Experience replay buffer: stores (state, action, reward, next_state, done)
    Random sampling during training to break sample correlation
    """
    
    def __init__(self, capacity: int = 10000):
        """
        Args:
            capacity: Maximum capacity of experience buffer
        """
        self.buffer = deque(maxlen=capacity)
        
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool) -> None:
        """Store one experience"""
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, 
                                                torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Randomly sample a batch
        
        Returns:
            states, actions, rewards, next_states, dones
        """
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states = torch.FloatTensor(np.array([e[0] for e in batch]))
        actions = torch.LongTensor([e[1] for e in batch])
        rewards = torch.FloatTensor([e[2] for e in batch])
        next_states = torch.FloatTensor(np.array([e[3] for e in batch]))
        dones = torch.FloatTensor([e[4] for e in batch])
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        return len(self.buffer)


# ==================== DQN Network ====================
class DQN(nn.Module):
    """
    DQN network: 4 fully connected layers
    256 -> 128 -> 64 -> 5
    Activation function ReLU, outputs Q values for each action
    """
    
    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = NUM_ACTIONS,
                 hidden_dims: List[int] = None):
        """
        Args:
            state_dim: State dimension 42
            action_dim: Action dimension 5
            hidden_dims: Hidden layer dimensions [256, 128, 64]
        """
        super(DQN, self).__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]
            
        layers = []
        prev_dim = state_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward propagation, output Q values"""
        return self.network(x)


# ==================== DQN Agent ====================
class DQNAgent:
    """
    DQN Agent: encapsulates model, epsilon-greedy, training logic
    """
    
    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = NUM_ACTIONS,
                 lr: float = 0.001, gamma: float = 0.95, epsilon: float = 1.0,
                 epsilon_min: float = 0.01, epsilon_decay: float = 0.995,
                 device: Optional[torch.device] = None):
        """
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            lr: Learning rate
            gamma: Discount factor
            epsilon: Initial exploration rate
            epsilon_min: Minimum exploration rate
            epsilon_decay: Decay rate per episode
            device: Computing device
        """
        # Prefer GPU
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            else:
                self.device = torch.device("cpu")
                print("No GPU detected, using CPU")
        else:
            self.device = device
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        
        self.policy_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        epsilon-greedy strategy for action selection
        
        Args:
            state: Current state
            training: Whether in training mode (random exploration only during training)
            
        Returns:
            Selected action index 0-4
        """
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
            
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_t)
            return q_values.argmax(dim=1).item()
            
    def decay_epsilon(self) -> None:
        """Decay epsilon"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
    def train_step(self, replay_buffer: ReplayBuffer, batch_size: int) -> float:
        """
        Execute one training step
        
        Returns:
            Loss value
        """
        if len(replay_buffer) < batch_size:
            return 0.0
            
        states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # Current Q value
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Target Q value: r + gamma * max_a Q(s',a)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + self.gamma * next_q * (1 - dones)
            
        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_net(self) -> None:
        """Update target network"""
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
    def save(self, path: str) -> None:
        """Save model"""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, path)
        
    def load(self, path: str) -> None:
        """Load model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        if 'optimizer' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer'])
        if 'epsilon' in checkpoint:
            self.epsilon = checkpoint['epsilon']
