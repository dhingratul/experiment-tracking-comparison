"""
Weights & Biases (W&B) Experiment Tracking Implementation

Demonstrates:
1. Experiment tracking across runs
2. Optuna integration for hyperparameter optimization
3. Rollout logging for on-policy RL (using Tables)
"""

import json
import os
from typing import Dict, List, Optional
from dataclasses import asdict

import wandb
import numpy as np
import optuna

from environment import TextToActionEnv, Rollout, SAMPLE_INPUTS
from agent import RLAgent


class WandbTracker:
    """W&B-based experiment tracker for RL"""
    
    def __init__(
        self,
        project_name: str = "rl-text-to-action",
        entity: Optional[str] = None
    ):
        self.project_name = project_name
        self.entity = entity
        self.run = None
        self.rollout_table = None
        self.step_level_table = None
        self.epoch_rollouts: Dict[str, List[dict]] = {}  # Store rollouts by epoch range
        
    def start_run(
        self, 
        run_name: Optional[str] = None, 
        config: Optional[Dict] = None,
        tags: Optional[List[str]] = None
    ):
        """Start a new W&B run"""
        self.run = wandb.init(
            project=self.project_name,
            entity=self.entity,
            name=run_name,
            config=config,
            tags=tags,
            reinit=True
        )
        
        # Initialize rollout table with columns - summary level
        self.rollout_table = wandb.Table(columns=[
            "episode",
            "epoch",  # Group episodes into epochs
            "input_text", 
            "actions_taken",
            "expected_actions",
            "total_reward",
            "success",
            "num_correct_actions",
            "step_details"
        ])
        
        # Initialize step-level table for detailed analysis
        self.step_level_table = wandb.Table(columns=[
            "episode",
            "epoch",
            "step_number",
            "input_text",
            "action_taken",
            "expected_action",
            "is_correct",
            "step_reward",
            "cumulative_reward"
        ])
        
        self.epoch_rollouts = {}
        
        return self.run
    
    def end_run(self):
        """End the current run and log final artifacts"""
        # Log the complete rollout table
        if self.rollout_table and len(self.rollout_table.data) > 0:
            wandb.log({"rollouts/complete_table": self.rollout_table})
            
        # Log step-level table
        if self.step_level_table and len(self.step_level_table.data) > 0:
            wandb.log({"rollouts/step_level_table": self.step_level_table})
            
        if self.run:
            wandb.finish()
            self.run = None
            
    def log_hyperparams(self, params: Dict):
        """Log hyperparameters (config in W&B)"""
        if self.run:
            wandb.config.update(params)
        
    def log_metrics(self, metrics: Dict, step: Optional[int] = None):
        """Log metrics at a given step"""
        if step is not None:
            metrics["step"] = step
        wandb.log(metrics)
    
    def _get_epoch(self, episode: int, epoch_size: int = 10) -> str:
        """Convert episode number to epoch string"""
        epoch_num = episode // epoch_size
        return f"epoch_{epoch_num:02d}"
        
    def log_rollout(self, rollout: Rollout, episode: int, epoch_size: int = 10):
        """
        Log a single rollout to W&B Table with epoch grouping
        
        W&B Tables are excellent for viewing rollouts - they support
        rich data types and can be queried/filtered in the UI.
        """
        epoch = self._get_epoch(episode, epoch_size)
        
        # Expected action sequence
        expected_actions = ["find_user", "check_balance", "validate_amount", "send_money", "confirm_transaction"]
        
        # Format step details as readable string
        step_details = []
        actions_taken = []
        num_correct = 0
        cumulative_reward = 0.0
        
        for i, step in enumerate(rollout.steps):
            expected = expected_actions[i] if i < len(expected_actions) else "none"
            is_correct = step.action_type == expected
            if is_correct:
                num_correct += 1
            cumulative_reward += step.reward
                
            step_info = (
                f"Step {step.step_id + 1}: {step.action_type} "
                f"({'✓' if is_correct else '✗'} expected: {expected}) "
                f"reward: {step.reward:.2f}"
            )
            step_details.append(step_info)
            actions_taken.append(step.action_type)
            
            # Add to step-level table
            self.step_level_table.add_data(
                episode,
                epoch,
                step.step_id + 1,
                rollout.input_text,
                step.action_type,
                expected,
                is_correct,
                step.reward,
                cumulative_reward
            )
        
        # Add row to rollout table
        self.rollout_table.add_data(
            episode,
            epoch,
            rollout.input_text,
            " → ".join(actions_taken),
            " → ".join(expected_actions),
            rollout.total_reward,
            rollout.success,
            num_correct,
            "\n".join(step_details)
        )
        
        # Store for epoch-based logging
        if epoch not in self.epoch_rollouts:
            self.epoch_rollouts[epoch] = []
        self.epoch_rollouts[epoch].append({
            "episode": episode,
            "input": rollout.input_text,
            "actions": actions_taken,
            "reward": rollout.total_reward,
            "success": rollout.success,
            "num_correct": num_correct
        })
    
    def log_epoch_summary(self, epoch: str):
        """Log a summary table for a specific epoch"""
        if epoch not in self.epoch_rollouts:
            return
            
        rollouts = self.epoch_rollouts[epoch]
        
        # Create epoch-specific table
        epoch_table = wandb.Table(columns=[
            "episode", "input", "actions", "reward", "success", "num_correct"
        ])
        
        for r in rollouts:
            epoch_table.add_data(
                r["episode"],
                r["input"],
                " → ".join(r["actions"]),
                r["reward"],
                r["success"],
                r["num_correct"]
            )
        
        # Log epoch table
        wandb.log({f"rollouts/epoch_tables/{epoch}": epoch_table})
        
        # Log epoch statistics
        rewards = [r["reward"] for r in rollouts]
        successes = [r["success"] for r in rollouts]
        correct_counts = [r["num_correct"] for r in rollouts]
        
        wandb.log({
            f"epoch_stats/{epoch}/mean_reward": np.mean(rewards),
            f"epoch_stats/{epoch}/success_rate": np.mean(successes),
            f"epoch_stats/{epoch}/mean_correct_actions": np.mean(correct_counts),
            f"epoch_stats/{epoch}/num_rollouts": len(rollouts)
        })
        
    def log_rollout_artifact(self, rollouts: List[Rollout], name: str = "rollouts"):
        """
        Log rollouts as a W&B Artifact for versioning and sharing
        """
        artifact = wandb.Artifact(
            name=name,
            type="rollout_data",
            description="On-policy RL training rollouts"
        )
        
        # Convert rollouts to serializable format
        rollout_data = []
        for i, rollout in enumerate(rollouts):
            rollout_data.append({
                "episode": i,
                "epoch": self._get_epoch(i),
                "input_text": rollout.input_text,
                "total_reward": rollout.total_reward,
                "success": rollout.success,
                "steps": [
                    {
                        "step_id": s.step_id,
                        "action_type": s.action_type,
                        "action_params": s.action_params,
                        "observation": s.observation,
                        "reward": s.reward
                    }
                    for s in rollout.steps
                ]
            })
            
        # Save to artifact
        with artifact.new_file("rollouts.json") as f:
            json.dump(rollout_data, f, indent=2)
            
        wandb.log_artifact(artifact)
        
    def log_video_rollout(self, rollout: Rollout, episode: int):
        """
        Log rollout as a rich HTML visualization
        
        This creates a step-by-step visualization with color coding
        that can be viewed in the W&B Media panel.
        """
        expected_actions = ["find_user", "check_balance", "validate_amount", "send_money", "confirm_transaction"]
        epoch = self._get_epoch(episode)
        
        # Build HTML visualization
        html_content = f"""
        <div style="font-family: 'Segoe UI', Arial, sans-serif; padding: 20px; background: #1a1a2e; color: #eee; border-radius: 10px; max-width: 600px;">
            <div style="background: #16213e; padding: 15px; border-radius: 8px; margin-bottom: 15px;">
                <h3 style="margin: 0 0 10px 0; color: #e94560;">Episode {episode} ({epoch})</h3>
                <div style="font-size: 14px; color: #aaa;">Input Command:</div>
                <div style="font-size: 16px; font-weight: bold; color: #fff; margin-top: 5px;">"{rollout.input_text}"</div>
            </div>
            
            <div style="margin-bottom: 15px;">
                <div style="font-size: 12px; color: #888; margin-bottom: 8px;">ACTION SEQUENCE:</div>
        """
        
        for i, step in enumerate(rollout.steps):
            expected = expected_actions[i] if i < len(expected_actions) else "none"
            is_correct = step.action_type == expected
            
            bg_color = "#0f3460" if is_correct else "#4a1942"
            border_color = "#00ff88" if is_correct else "#ff4757"
            icon = "✓" if is_correct else "✗"
            
            html_content += f"""
                <div style="background: {bg_color}; border-left: 4px solid {border_color}; padding: 12px; margin: 8px 0; border-radius: 0 8px 8px 0;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="font-weight: bold; color: #fff;">Step {step.step_id + 1}: {step.action_type}</span>
                        <span style="color: {border_color}; font-size: 18px;">{icon}</span>
                    </div>
                    <div style="font-size: 12px; color: #aaa; margin-top: 5px;">
                        Expected: {expected} | Reward: {step.reward:+.2f}
                    </div>
                </div>
            """
        
        # Result summary
        result_color = "#00ff88" if rollout.success else "#ff4757"
        result_text = "SUCCESS" if rollout.success else "FAILED"
        
        html_content += f"""
            </div>
            
            <div style="background: #16213e; padding: 15px; border-radius: 8px; text-align: center;">
                <div style="font-size: 24px; font-weight: bold; color: {result_color};">{result_text}</div>
                <div style="font-size: 14px; color: #aaa; margin-top: 5px;">
                    Total Reward: <span style="color: #fff; font-weight: bold;">{rollout.total_reward:.2f}</span>
                </div>
            </div>
        </div>
        """
        
        wandb.log({f"rollout_viz/episode_{episode:04d}": wandb.Html(html_content)})
    
    def log_epoch_comparison_viz(self, all_rollouts: List[Rollout], epoch_size: int = 10):
        """
        Create a visual comparison of rollouts across epochs
        Shows how the agent's behavior evolves during training
        """
        num_epochs = (len(all_rollouts) + epoch_size - 1) // epoch_size
        
        # Build comparison HTML
        html_content = """
        <div style="font-family: 'Segoe UI', Arial, sans-serif; padding: 20px; background: #1a1a2e; color: #eee; border-radius: 10px;">
            <h2 style="color: #e94560; margin-bottom: 20px;">Rollout Evolution Across Epochs</h2>
        """
        
        expected_actions = ["find_user", "check_balance", "validate_amount", "send_money", "confirm_transaction"]
        
        for epoch_idx in range(num_epochs):
            start_idx = epoch_idx * epoch_size
            end_idx = min((epoch_idx + 1) * epoch_size, len(all_rollouts))
            epoch_rollouts = all_rollouts[start_idx:end_idx]
            
            # Calculate epoch stats
            rewards = [r.total_reward for r in epoch_rollouts]
            successes = [r.success for r in epoch_rollouts]
            
            avg_reward = np.mean(rewards)
            success_rate = np.mean(successes) * 100
            
            # Color based on performance
            perf_color = "#00ff88" if success_rate > 50 else "#ffa502" if success_rate > 20 else "#ff4757"
            
            html_content += f"""
            <div style="background: #16213e; padding: 15px; border-radius: 8px; margin-bottom: 15px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                    <h3 style="margin: 0; color: #fff;">Epoch {epoch_idx} (Episodes {start_idx}-{end_idx-1})</h3>
                    <div style="text-align: right;">
                        <span style="color: {perf_color}; font-weight: bold;">{success_rate:.0f}% Success</span>
                        <span style="color: #aaa; margin-left: 10px;">Avg Reward: {avg_reward:.2f}</span>
                    </div>
                </div>
                
                <div style="display: flex; flex-wrap: wrap; gap: 5px;">
            """
            
            # Show mini rollout visualizations
            for rollout in epoch_rollouts[:5]:  # Show first 5 of each epoch
                actions_str = "→".join([a[:3] for a in [s.action_type for s in rollout.steps]])
                bg = "#0f3460" if rollout.success else "#4a1942"
                
                html_content += f"""
                    <div style="background: {bg}; padding: 8px 12px; border-radius: 5px; font-size: 11px;">
                        <div style="color: #fff;">{actions_str}</div>
                        <div style="color: #888;">{rollout.total_reward:+.1f}</div>
                    </div>
                """
            
            if len(epoch_rollouts) > 5:
                html_content += f"""
                    <div style="background: #333; padding: 8px 12px; border-radius: 5px; font-size: 11px; color: #888;">
                        +{len(epoch_rollouts) - 5} more
                    </div>
                """
            
            html_content += """
                </div>
            </div>
            """
        
        html_content += "</div>"
        
        wandb.log({"rollouts/epoch_comparison": wandb.Html(html_content)})
        
    def log_model(self, agent: RLAgent, name: str = "model"):
        """Log model as W&B Artifact"""
        import torch
        import tempfile
        
        # Save model to temp file
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            torch.save(agent.policy.state_dict(), f.name)
            temp_path = f.name
            
        # Create and log artifact
        artifact = wandb.Artifact(
            name=name,
            type="model",
            description="Trained policy network"
        )
        artifact.add_file(temp_path, name="policy.pt")
        wandb.log_artifact(artifact)
        
        # Clean up
        os.unlink(temp_path)


def train_with_wandb(
    hidden_dim: int = 64,
    num_layers: int = 2,
    learning_rate: float = 1e-3,
    gamma: float = 0.99,
    entropy_coef: float = 0.01,
    dropout: float = 0.1,
    num_episodes: int = 50,
    run_name: Optional[str] = None,
    log_rollouts: bool = True,
    epoch_size: int = 10
) -> float:
    """
    Train agent with W&B tracking
    
    Returns average reward for Optuna optimization
    """
    # Initialize tracker
    tracker = WandbTracker()
    
    # Prepare config
    config = {
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "learning_rate": learning_rate,
        "gamma": gamma,
        "entropy_coef": entropy_coef,
        "dropout": dropout,
        "num_episodes": num_episodes,
        "epoch_size": epoch_size
    }
    
    tracker.start_run(
        run_name=run_name, 
        config=config,
        tags=["wandb", "text-to-action", "rl", "rollout-tracking"]
    )
    
    # Initialize environment and agent
    env = TextToActionEnv(max_steps=5, noise_level=0.1)
    
    obs_dim = 5 + len(env.ACTION_TYPES)
    action_dim = len(env.ACTION_TYPES)
    
    agent = RLAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        learning_rate=learning_rate,
        gamma=gamma,
        entropy_coef=entropy_coef,
        dropout=dropout
    )
    
    # Training loop
    all_rewards = []
    all_rollouts = []
    
    for episode in range(num_episodes):
        # Select random input
        input_text = np.random.choice(SAMPLE_INPUTS)
        
        # Collect episode
        obs = env.reset(input_text)
        observations, actions, rewards, values = [], [], [], []
        
        while not env.done:
            action, prob, value = agent.select_action(obs)
            next_obs, reward, done, info = env.step(action)
            
            observations.append(obs)
            actions.append(action)
            rewards.append(reward)
            values.append(value)
            
            obs = next_obs
            
        # Get rollout for logging
        rollout = env.get_rollout()
        all_rollouts.append(rollout)
        all_rewards.append(rollout.total_reward)
        
        # Log rollout to table
        if log_rollouts:
            tracker.log_rollout(rollout, episode, epoch_size)
            
            # Log detailed HTML visualization for select episodes (first/last of each epoch)
            epoch_position = episode % epoch_size
            if epoch_position == 0 or epoch_position == epoch_size - 1:
                tracker.log_video_rollout(rollout, episode)
        
        # Update agent
        if len(observations) > 0:
            train_metrics = agent.update(observations, actions, rewards, values)
            
            # Log training metrics
            metrics = {
                "episode_reward": rollout.total_reward,
                "episode_success": float(rollout.success),
                "episode_length": len(rollout.steps),
                "epoch": episode // epoch_size,
                **train_metrics
            }
            tracker.log_metrics(metrics, step=episode)
            
        # Log epoch summary at end of each epoch
        if (episode + 1) % epoch_size == 0:
            epoch = tracker._get_epoch(episode, epoch_size)
            tracker.log_epoch_summary(epoch)
            
            recent_rewards = all_rewards[-epoch_size:]
            tracker.log_metrics({
                "avg_reward_epoch": np.mean(recent_rewards),
                "success_rate_epoch": np.mean([r.success for r in all_rollouts[-epoch_size:]])
            }, step=episode)
            
    # Log final visualizations
    if log_rollouts:
        # Log epoch comparison visualization
        tracker.log_epoch_comparison_viz(all_rollouts, epoch_size)
        
        # Log rollouts as artifact
        tracker.log_rollout_artifact(all_rollouts, f"rollouts_{run_name or 'default'}")
    
    # Log model
    tracker.log_model(agent)
    
    # Log final summary metrics
    final_metrics = {
        "final_avg_reward": np.mean(all_rewards[-10:]),
        "final_success_rate": np.mean([r.success for r in all_rollouts[-10:]]),
        "total_episodes": num_episodes,
        "total_epochs": num_episodes // epoch_size
    }
    tracker.log_metrics(final_metrics)
    
    # Create summary chart
    wandb.summary["best_reward"] = max(all_rewards)
    wandb.summary["final_reward"] = all_rewards[-1] if all_rewards else 0
    
    tracker.end_run()
    
    return np.mean(all_rewards[-10:])


def optuna_objective_wandb(trial: optuna.Trial) -> float:
    """Optuna objective function with W&B tracking"""
    
    # Sample hyperparameters
    hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
    num_layers = trial.suggest_int("num_layers", 1, 3)
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    gamma = trial.suggest_float("gamma", 0.9, 0.999)
    entropy_coef = trial.suggest_float("entropy_coef", 0.001, 0.1, log=True)
    dropout = trial.suggest_float("dropout", 0.0, 0.3)
    
    # Train and return reward
    avg_reward = train_with_wandb(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        learning_rate=learning_rate,
        gamma=gamma,
        entropy_coef=entropy_coef,
        dropout=dropout,
        num_episodes=30,
        run_name=f"optuna_trial_{trial.number}",
        log_rollouts=False
    )
    
    return avg_reward


def run_optuna_with_wandb(n_trials: int = 10) -> optuna.Study:
    """Run Optuna hyperparameter optimization with W&B tracking"""
    
    # Create Optuna study
    study = optuna.create_study(
        direction="maximize",
        study_name="wandb_hparam_search"
    )
    
    # W&B Optuna callback for automatic logging
    wandb_callback = optuna.integration.WeightsAndBiasesCallback(
        metric_name="avg_reward",
        wandb_kwargs={
            "project": "rl-text-to-action",
            "tags": ["optuna", "hparam-search"]
        },
        as_multirun=True
    )
    
    # Run optimization
    study.optimize(
        optuna_objective_wandb,
        n_trials=n_trials,
        callbacks=[wandb_callback],
        show_progress_bar=True
    )
    
    print(f"\nBest trial:")
    print(f"  Value: {study.best_value:.4f}")
    print(f"  Params: {study.best_params}")
    
    return study


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="W&B experiment tracking demo")
    parser.add_argument("--mode", choices=["train", "optuna"], default="train")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--epoch-size", type=int, default=10, help="Episodes per epoch for rollout grouping")
    args = parser.parse_args()
    
    if args.mode == "train":
        print("Running single training run with W&B tracking...")
        reward = train_with_wandb(
            num_episodes=args.episodes, 
            run_name="demo_run",
            epoch_size=args.epoch_size
        )
        print(f"Final average reward: {reward:.4f}")
    else:
        print("Running Optuna hyperparameter optimization with W&B...")
        study = run_optuna_with_wandb(n_trials=args.trials)
