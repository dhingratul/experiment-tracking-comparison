#!/usr/bin/env python3
"""
Enhanced Optuna + W&B Visualization

This script demonstrates how to effectively visualize Optuna hyperparameter
optimization results using W&B's visualization capabilities:

1. Parallel Coordinates Plot - See relationships between hyperparams and metrics
2. Hyperparameter Importance - Identify which params matter most
3. Optimization History - Track improvement over trials
4. Trial Comparison Table - Compare all trials side-by-side
5. Best Trial Visualization - Detailed view of winning configuration
"""

import json
import numpy as np
import optuna
import wandb
from typing import Dict, List, Optional, Tuple

from environment import TextToActionEnv, SAMPLE_INPUTS
from agent import RLAgent


def train_trial(
    hidden_dim: int,
    num_layers: int,
    learning_rate: float,
    gamma: float,
    entropy_coef: float,
    dropout: float,
    num_episodes: int = 30
) -> Tuple[float, List[float], List[bool]]:
    """
    Train a single trial and return metrics
    
    Returns:
        avg_reward: Average reward over last 10 episodes
        all_rewards: List of rewards per episode
        all_successes: List of success flags per episode
    """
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
    
    all_rewards = []
    all_successes = []
    
    for episode in range(num_episodes):
        input_text = np.random.choice(SAMPLE_INPUTS)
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
            
        rollout = env.get_rollout()
        all_rewards.append(rollout.total_reward)
        all_successes.append(rollout.success)
        
        if len(observations) > 0:
            agent.update(observations, actions, rewards, values)
    
    avg_reward = np.mean(all_rewards[-10:])
    return avg_reward, all_rewards, all_successes


def run_optuna_with_wandb_viz(
    n_trials: int = 20,
    project_name: str = "rl-optuna-visualization"
) -> optuna.Study:
    """
    Run Optuna optimization with comprehensive W&B visualization
    """
    
    # Initialize W&B run for the sweep summary
    sweep_run = wandb.init(
        project=project_name,
        name="optuna_sweep_summary",
        tags=["optuna", "sweep-summary", "hyperparameter-search"],
        config={"n_trials": n_trials}
    )
    
    # Create Optuna study
    study = optuna.create_study(
        direction="maximize",
        study_name="rl_hparam_search",
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    
    # Store all trial data for visualization
    all_trial_data = []
    
    def objective(trial: optuna.Trial) -> float:
        """Objective function with per-trial logging"""
        
        # Sample hyperparameters
        params = {
            "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128]),
            "num_layers": trial.suggest_int("num_layers", 1, 3),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            "gamma": trial.suggest_float("gamma", 0.9, 0.999),
            "entropy_coef": trial.suggest_float("entropy_coef", 0.001, 0.1, log=True),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3)
        }
        
        # Train and get metrics
        avg_reward, all_rewards, all_successes = train_trial(**params)
        
        # Store trial data
        trial_data = {
            "trial_number": trial.number,
            **params,
            "avg_reward": avg_reward,
            "best_reward": max(all_rewards),
            "final_success_rate": np.mean(all_successes[-10:]),
            "reward_variance": np.var(all_rewards),
            "improvement": all_rewards[-1] - all_rewards[0] if len(all_rewards) > 1 else 0
        }
        all_trial_data.append(trial_data)
        
        # Log per-trial metrics to W&B
        wandb.log({
            "trial/number": trial.number,
            "trial/avg_reward": avg_reward,
            "trial/best_reward": max(all_rewards),
            "trial/success_rate": np.mean(all_successes[-10:]),
            "trial/hidden_dim": params["hidden_dim"],
            "trial/num_layers": params["num_layers"],
            "trial/learning_rate": params["learning_rate"],
            "trial/gamma": params["gamma"],
            "trial/entropy_coef": params["entropy_coef"],
            "trial/dropout": params["dropout"],
            # Track best so far
            "optimization/best_reward_so_far": max([d["avg_reward"] for d in all_trial_data]) if all_trial_data else avg_reward,
            "optimization/trial_count": trial.number + 1
        })
        
        return avg_reward
    
    # Run optimization
    print(f"\n{'='*60}")
    print(f"Running Optuna HPO with {n_trials} trials")
    print(f"W&B Project: {project_name}")
    print(f"{'='*60}\n")
    
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    # =========================================================================
    # POST-OPTIMIZATION VISUALIZATIONS
    # =========================================================================
    
    print("\nGenerating W&B visualizations...")
    
    # 1. TRIALS TABLE - All trials in one view
    # =========================================================================
    trials_table = wandb.Table(columns=[
        "trial", "hidden_dim", "num_layers", "learning_rate", 
        "gamma", "entropy_coef", "dropout", "avg_reward", 
        "best_reward", "success_rate", "is_best"
    ])
    
    best_trial_num = study.best_trial.number
    for data in all_trial_data:
        trials_table.add_data(
            data["trial_number"],
            data["hidden_dim"],
            data["num_layers"],
            f"{data['learning_rate']:.6f}",
            f"{data['gamma']:.4f}",
            f"{data['entropy_coef']:.6f}",
            f"{data['dropout']:.4f}",
            f"{data['avg_reward']:.3f}",
            f"{data['best_reward']:.3f}",
            f"{data['final_success_rate']:.2%}",
            "✓ BEST" if data["trial_number"] == best_trial_num else ""
        )
    
    wandb.log({"trials/all_trials_table": trials_table})
    
    # 2. PARALLEL COORDINATES DATA
    # =========================================================================
    # Log data in format suitable for W&B parallel coordinates
    for data in all_trial_data:
        wandb.log({
            "parallel_coords/hidden_dim": data["hidden_dim"],
            "parallel_coords/num_layers": data["num_layers"],
            "parallel_coords/learning_rate": data["learning_rate"],
            "parallel_coords/gamma": data["gamma"],
            "parallel_coords/entropy_coef": data["entropy_coef"],
            "parallel_coords/dropout": data["dropout"],
            "parallel_coords/avg_reward": data["avg_reward"],
        })
    
    # 3. HYPERPARAMETER IMPORTANCE (using Optuna's built-in)
    # =========================================================================
    try:
        importance = optuna.importance.get_param_importances(study)
        
        importance_table = wandb.Table(columns=["parameter", "importance"])
        for param, imp in sorted(importance.items(), key=lambda x: -x[1]):
            importance_table.add_data(param, imp)
        
        wandb.log({"hyperparameter_importance/table": importance_table})
        
        # Also log as bar chart data
        for param, imp in importance.items():
            wandb.log({f"hyperparameter_importance/{param}": imp})
            
        # Create importance visualization HTML
        importance_html = create_importance_html(importance)
        wandb.log({"hyperparameter_importance/visualization": wandb.Html(importance_html)})
        
    except Exception as e:
        print(f"Could not compute hyperparameter importance: {e}")
    
    # 4. OPTIMIZATION HISTORY VISUALIZATION
    # =========================================================================
    history_html = create_optimization_history_html(all_trial_data, best_trial_num)
    wandb.log({"optimization/history_visualization": wandb.Html(history_html)})
    
    # 5. BEST TRIAL DETAILED VIEW
    # =========================================================================
    best_html = create_best_trial_html(study.best_trial, study.best_value)
    wandb.log({"best_trial/visualization": wandb.Html(best_html)})
    
    # 6. SUMMARY METRICS
    # =========================================================================
    wandb.summary["best_trial_number"] = study.best_trial.number
    wandb.summary["best_reward"] = study.best_value
    wandb.summary["best_params"] = study.best_params
    wandb.summary["total_trials"] = n_trials
    
    # Calculate statistics
    all_rewards = [d["avg_reward"] for d in all_trial_data]
    wandb.summary["mean_reward_all_trials"] = np.mean(all_rewards)
    wandb.summary["std_reward_all_trials"] = np.std(all_rewards)
    wandb.summary["worst_reward"] = min(all_rewards)
    
    # 7. SCATTER PLOTS DATA
    # =========================================================================
    # Log data for scatter plot visualization
    scatter_table = wandb.Table(
        columns=["learning_rate", "gamma", "entropy_coef", "avg_reward", "hidden_dim"]
    )
    for data in all_trial_data:
        scatter_table.add_data(
            data["learning_rate"],
            data["gamma"],
            data["entropy_coef"],
            data["avg_reward"],
            data["hidden_dim"]
        )
    wandb.log({"scatter_plots/data": scatter_table})
    
    wandb.finish()
    
    # Print results
    print(f"\n{'='*60}")
    print("OPTIMIZATION COMPLETE")
    print(f"{'='*60}")
    print(f"\nBest Trial: #{study.best_trial.number}")
    print(f"Best Reward: {study.best_value:.4f}")
    print(f"\nBest Hyperparameters:")
    for param, value in study.best_params.items():
        print(f"  {param}: {value}")
    
    print(f"\n{'='*60}")
    print("VIEW RESULTS IN W&B")
    print(f"{'='*60}")
    print(f"\nGo to: https://wandb.ai/<your-username>/{project_name}")
    print("""
Navigate to these sections:

1. CHARTS TAB:
   - trial/avg_reward vs trial/number → See reward progression
   - optimization/best_reward_so_far → Track best improvement
   - Use "Add panel" → "Parallel Coordinates" for hyperparam viz

2. TABLES TAB:
   - trials/all_trials_table → Compare all trials
   - hyperparameter_importance/table → See param importance

3. MEDIA TAB:
   - hyperparameter_importance/visualization → Importance bar chart
   - optimization/history_visualization → Optimization timeline
   - best_trial/visualization → Best config details

4. CREATING PARALLEL COORDINATES:
   - Go to Charts tab
   - Click "Add panel" (+ button)
   - Select "Parallel Coordinates"
   - Add all parallel_coords/* metrics
   - Set avg_reward as the target metric
""")
    
    return study


def create_importance_html(importance: Dict[str, float]) -> str:
    """Create HTML visualization of hyperparameter importance"""
    sorted_items = sorted(importance.items(), key=lambda x: -x[1])
    max_importance = max(importance.values())
    
    bars_html = ""
    for param, imp in sorted_items:
        width_pct = (imp / max_importance) * 100
        bars_html += f"""
        <div style="margin: 10px 0;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <div style="width: 120px; font-weight: bold; color: #fff;">{param}</div>
                <div style="flex: 1; background: #333; border-radius: 4px; overflow: hidden;">
                    <div style="width: {width_pct}%; background: linear-gradient(90deg, #e94560, #ff6b6b); 
                                padding: 8px; text-align: right; color: #fff; font-weight: bold;
                                transition: width 0.5s ease;">
                        {imp:.3f}
                    </div>
                </div>
            </div>
        </div>
        """
    
    return f"""
    <div style="font-family: 'Segoe UI', Arial, sans-serif; padding: 20px; 
                background: #1a1a2e; border-radius: 10px; max-width: 600px;">
        <h2 style="color: #e94560; margin-bottom: 20px; border-bottom: 2px solid #e94560; 
                   padding-bottom: 10px;">
            🎯 Hyperparameter Importance
        </h2>
        {bars_html}
        <div style="margin-top: 20px; padding: 15px; background: #16213e; border-radius: 8px;">
            <div style="color: #aaa; font-size: 12px;">
                Higher values indicate stronger influence on the objective metric.
                Focus optimization efforts on high-importance parameters.
            </div>
        </div>
    </div>
    """


def create_optimization_history_html(trial_data: List[dict], best_trial_num: int) -> str:
    """Create HTML visualization of optimization history"""
    
    # Build trial cards
    cards_html = ""
    best_so_far = float('-inf')
    
    for data in trial_data:
        is_best = data["trial_number"] == best_trial_num
        is_improvement = data["avg_reward"] > best_so_far
        best_so_far = max(best_so_far, data["avg_reward"])
        
        if is_best:
            bg_color = "#0f3460"
            border_color = "#00ff88"
            badge = "🏆 BEST"
        elif is_improvement:
            bg_color = "#1a3a5c"
            border_color = "#ffa502"
            badge = "📈 Improvement"
        else:
            bg_color = "#16213e"
            border_color = "#333"
            badge = ""
        
        cards_html += f"""
        <div style="background: {bg_color}; border-left: 4px solid {border_color}; 
                    padding: 12px; margin: 8px 0; border-radius: 0 8px 8px 0;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #fff; font-weight: bold;">Trial #{data['trial_number']}</span>
                <span style="color: {border_color}; font-size: 12px;">{badge}</span>
            </div>
            <div style="margin-top: 8px; display: flex; gap: 15px; flex-wrap: wrap;">
                <span style="color: #aaa; font-size: 12px;">
                    Reward: <span style="color: #fff;">{data['avg_reward']:.3f}</span>
                </span>
                <span style="color: #aaa; font-size: 12px;">
                    LR: <span style="color: #fff;">{data['learning_rate']:.5f}</span>
                </span>
                <span style="color: #aaa; font-size: 12px;">
                    Hidden: <span style="color: #fff;">{data['hidden_dim']}</span>
                </span>
            </div>
        </div>
        """
    
    return f"""
    <div style="font-family: 'Segoe UI', Arial, sans-serif; padding: 20px; 
                background: #1a1a2e; border-radius: 10px; max-width: 700px;">
        <h2 style="color: #e94560; margin-bottom: 20px; border-bottom: 2px solid #e94560; 
                   padding-bottom: 10px;">
            📊 Optimization History ({len(trial_data)} Trials)
        </h2>
        <div style="max-height: 500px; overflow-y: auto;">
            {cards_html}
        </div>
    </div>
    """


def create_best_trial_html(best_trial, best_value: float) -> str:
    """Create HTML visualization of best trial"""
    
    params_html = ""
    for param, value in best_trial.params.items():
        if isinstance(value, float):
            value_str = f"{value:.6f}"
        else:
            value_str = str(value)
        params_html += f"""
        <div style="display: flex; justify-content: space-between; padding: 10px; 
                    background: #0f3460; margin: 5px 0; border-radius: 5px;">
            <span style="color: #aaa;">{param}</span>
            <span style="color: #00ff88; font-weight: bold;">{value_str}</span>
        </div>
        """
    
    return f"""
    <div style="font-family: 'Segoe UI', Arial, sans-serif; padding: 20px; 
                background: #1a1a2e; border-radius: 10px; max-width: 500px;">
        <div style="text-align: center; margin-bottom: 20px;">
            <div style="font-size: 48px;">🏆</div>
            <h2 style="color: #00ff88; margin: 10px 0;">Best Trial #{best_trial.number}</h2>
            <div style="background: #16213e; padding: 15px; border-radius: 8px; display: inline-block;">
                <div style="color: #aaa; font-size: 12px;">BEST REWARD</div>
                <div style="color: #00ff88; font-size: 32px; font-weight: bold;">{best_value:.4f}</div>
            </div>
        </div>
        
        <h3 style="color: #e94560; margin: 20px 0 10px 0;">Winning Configuration</h3>
        {params_html}
        
        <div style="margin-top: 20px; padding: 15px; background: #16213e; border-radius: 8px;">
            <div style="color: #aaa; font-size: 12px;">
                💡 Use these hyperparameters for your production model training.
            </div>
        </div>
    </div>
    """


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Optuna + W&B Visualization Demo")
    parser.add_argument("--trials", type=int, default=20, help="Number of Optuna trials")
    parser.add_argument("--project", type=str, default="rl-optuna-visualization", 
                        help="W&B project name")
    args = parser.parse_args()
    
    study = run_optuna_with_wandb_viz(n_trials=args.trials, project_name=args.project)

