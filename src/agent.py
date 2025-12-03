"""
Mock RL Agent for Text-to-Action Parsing

Simple policy network using PyTorch (CPU only)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
from typing import List, Tuple


class PolicyNetwork(nn.Module):
    """Simple MLP policy network"""
    
    def __init__(
        self, 
        obs_dim: int, 
        action_dim: int, 
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # Build MLP
        layers = []
        in_dim = obs_dim
        for _ in range(num_layers):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
            
        self.backbone = nn.Sequential(*layers)
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)
        
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning action logits and value"""
        features = self.backbone(obs)
        action_logits = self.policy_head(features)
        value = self.value_head(features)
        return action_logits, value
    
    def get_action(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[int, float, float]:
        """Sample action from policy"""
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            logits, value = self.forward(obs_tensor)
            probs = F.softmax(logits, dim=-1)
            
            if deterministic:
                action = probs.argmax(dim=-1).item()
            else:
                dist = Categorical(probs)
                action = dist.sample().item()
                
            action_prob = probs[0, action].item()
            
        return action, action_prob, value.item()


class RLAgent:
    """RL Agent with training capabilities"""
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        dropout: float = 0.1,
        device: str = "cpu"
    ):
        self.device = device
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        
        self.policy = PolicyNetwork(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        ).to(device)
        
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=learning_rate
        )
        
        # Store hyperparams for logging
        self.hyperparams = {
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "learning_rate": learning_rate,
            "gamma": gamma,
            "entropy_coef": entropy_coef,
            "value_coef": value_coef,
            "dropout": dropout
        }
        
    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[int, float, float]:
        """Select action given observation"""
        return self.policy.get_action(obs, deterministic)
    
    def compute_returns(self, rewards: List[float]) -> List[float]:
        """Compute discounted returns"""
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + self.gamma * R
            returns.insert(0, R)
        return returns
    
    def update(
        self, 
        observations: List[np.ndarray],
        actions: List[int],
        rewards: List[float],
        values: List[float]
    ) -> dict:
        """
        Update policy using collected experience (REINFORCE with baseline)
        
        Returns dict of training metrics
        """
        # Convert to tensors
        obs_tensor = torch.FloatTensor(np.array(observations)).to(self.device)
        action_tensor = torch.LongTensor(actions).to(self.device)
        
        # Compute returns
        returns = self.compute_returns(rewards)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        values_tensor = torch.FloatTensor(values).to(self.device)
        
        # Normalize returns
        returns_tensor = (returns_tensor - returns_tensor.mean()) / (returns_tensor.std() + 1e-8)
        
        # Forward pass
        logits, pred_values = self.policy(obs_tensor)
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        
        # Gather log probs for taken actions
        action_log_probs = log_probs.gather(1, action_tensor.unsqueeze(1)).squeeze()
        
        # Compute advantages
        advantages = returns_tensor - values_tensor
        
        # Policy loss (negative because we want to maximize)
        policy_loss = -(action_log_probs * advantages.detach()).mean()
        
        # Value loss
        value_loss = F.mse_loss(pred_values.squeeze(), returns_tensor)
        
        # Entropy bonus (for exploration)
        entropy = -(probs * log_probs).sum(dim=-1).mean()
        
        # Total loss
        total_loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
        
        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
        self.optimizer.step()
        
        # Return metrics
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "total_loss": total_loss.item(),
            "mean_return": np.mean(returns),
            "mean_advantage": advantages.mean().item()
        }
    
    def save(self, path: str):
        """Save model checkpoint"""
        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "hyperparams": self.hyperparams
        }, path)
        
    def load(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

