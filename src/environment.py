"""
Mock RL Environment for Text-to-Action Parsing

This environment simulates a multi-step action generation task:
Input: "Send $5 to @John"
Output: Step 1: find_user(john) -> Step 2: check_balance() -> Step 3: send_money(5)
"""

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class ActionStep:
    """Represents a single action step in the rollout"""
    step_id: int
    action_type: str
    action_params: dict
    observation: str
    reward: float
    done: bool


@dataclass 
class Rollout:
    """Complete rollout of an episode"""
    input_text: str
    steps: List[ActionStep]
    total_reward: float
    success: bool
    

class TextToActionEnv:
    """
    Mock RL environment that parses text commands into multi-step actions.
    
    The environment rewards the agent for correctly generating the sequence
    of steps needed to complete a financial transaction.
    """
    
    VALID_COMMANDS = [
        "send",
        "transfer", 
        "pay",
        "check",
        "balance"
    ]
    
    ACTION_TYPES = [
        "find_user",
        "check_balance", 
        "validate_amount",
        "send_money",
        "confirm_transaction",
        "no_op"
    ]
    
    def __init__(self, max_steps: int = 5, noise_level: float = 0.1):
        self.max_steps = max_steps
        self.noise_level = noise_level
        self.current_step = 0
        self.current_input = None
        self.target_sequence = []
        self.completed_actions = []
        self.done = False
        
        # Mock user database
        self.users = {"john": 1001, "jane": 1002, "bob": 1003, "alice": 1004}
        self.balances = {1001: 100, 1002: 250, 1003: 50, 1004: 500}
        
    def _parse_input(self, text: str) -> Tuple[Optional[str], Optional[str], Optional[float]]:
        """Parse input text to extract command, user, and amount"""
        text = text.lower()
        
        # Extract command
        command = None
        for cmd in self.VALID_COMMANDS:
            if cmd in text:
                command = cmd
                break
                
        # Extract user (look for @mention)
        user_match = re.search(r'@(\w+)', text)
        user = user_match.group(1) if user_match else None
        
        # Extract amount (look for $ or number)
        amount_match = re.search(r'\$?(\d+(?:\.\d{2})?)', text)
        amount = float(amount_match.group(1)) if amount_match else None
        
        return command, user, amount
    
    def _generate_target_sequence(self, command: str, user: str, amount: float) -> List[dict]:
        """Generate the ideal action sequence for this command"""
        if command in ["send", "transfer", "pay"]:
            return [
                {"action": "find_user", "params": {"username": user}},
                {"action": "check_balance", "params": {}},
                {"action": "validate_amount", "params": {"amount": amount}},
                {"action": "send_money", "params": {"amount": amount, "user_id": self.users.get(user, -1)}},
                {"action": "confirm_transaction", "params": {}}
            ]
        elif command in ["check", "balance"]:
            return [
                {"action": "check_balance", "params": {}},
                {"action": "confirm_transaction", "params": {}}
            ]
        return []
    
    def reset(self, input_text: str) -> np.ndarray:
        """Reset environment with new input text"""
        self.current_input = input_text
        self.current_step = 0
        self.completed_actions = []
        self.done = False
        
        command, user, amount = self._parse_input(input_text)
        self.target_sequence = self._generate_target_sequence(
            command or "send", 
            user or "unknown",
            amount or 0
        )
        
        # Return observation as encoded state
        # In real scenario this would be text embeddings
        obs = self._get_observation()
        return obs
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation state"""
        # Simple observation: one-hot step position + noise
        obs = np.zeros(self.max_steps + len(self.ACTION_TYPES))
        if self.current_step < self.max_steps:
            obs[self.current_step] = 1.0
        
        # Encode which actions have been taken
        for action in self.completed_actions:
            if action in self.ACTION_TYPES:
                idx = self.ACTION_TYPES.index(action)
                obs[self.max_steps + idx] = 1.0
                
        # Add noise
        obs += np.random.randn(*obs.shape) * self.noise_level
        return obs.astype(np.float32)
    
    def step(self, action_idx: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Take an action step
        
        Args:
            action_idx: Index into ACTION_TYPES
            
        Returns:
            observation, reward, done, info
        """
        action_type = self.ACTION_TYPES[action_idx]
        
        # Calculate reward based on whether action matches target sequence
        reward = 0.0
        if self.current_step < len(self.target_sequence):
            expected_action = self.target_sequence[self.current_step]["action"]
            if action_type == expected_action:
                reward = 1.0
            else:
                reward = -0.5
        else:
            # Extra steps penalized
            reward = -0.2
            
        self.completed_actions.append(action_type)
        self.current_step += 1
        
        # Check if done
        if self.current_step >= self.max_steps or self.current_step >= len(self.target_sequence):
            self.done = True
            
        obs = self._get_observation()
        info = {
            "action_type": action_type,
            "expected": self.target_sequence[min(self.current_step-1, len(self.target_sequence)-1)]["action"] if self.target_sequence else "none",
            "step": self.current_step,
            "target_length": len(self.target_sequence)
        }
        
        return obs, reward, self.done, info
    
    def get_rollout(self) -> Rollout:
        """Get the complete rollout for logging"""
        steps = []
        total_reward = 0.0
        
        for i, action in enumerate(self.completed_actions):
            expected = self.target_sequence[i]["action"] if i < len(self.target_sequence) else "none"
            reward = 1.0 if action == expected else -0.5
            total_reward += reward
            
            step = ActionStep(
                step_id=i,
                action_type=action,
                action_params=self.target_sequence[i]["params"] if i < len(self.target_sequence) else {},
                observation=f"Step {i+1}: {action} (expected: {expected})",
                reward=reward,
                done=(i == len(self.completed_actions) - 1)
            )
            steps.append(step)
            
        # Check if all actions matched
        success = all(
            self.completed_actions[i] == self.target_sequence[i]["action"]
            for i in range(min(len(self.completed_actions), len(self.target_sequence)))
        ) and len(self.completed_actions) >= len(self.target_sequence)
        
        return Rollout(
            input_text=self.current_input,
            steps=steps,
            total_reward=total_reward,
            success=success
        )


# Sample input texts for training
SAMPLE_INPUTS = [
    "Send $5 to @John",
    "Transfer $100 to @Jane",
    "Pay @Bob $25",
    "Send $50 to @Alice",
    "Check my balance",
    "Transfer $75 to @John please",
    "Can you send $10 to @Jane?",
    "Pay $200 to @Bob",
    "Send @Alice $15",
    "Please transfer $30 to @John",
]

