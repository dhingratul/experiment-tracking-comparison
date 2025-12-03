#!/usr/bin/env python3
"""
Enhanced Optuna + MLflow Visualization

This script demonstrates how to effectively visualize Optuna hyperparameter
optimization results using MLflow's visualization capabilities:

1. All Trials Comparison - Parent run with nested trial runs
2. Hyperparameter Importance - Logged as metrics and artifacts
3. Optimization History - JSON artifact with all trial data
4. Best Trial Visualization - HTML artifact with winning configuration
5. Parallel Coordinates Data - CSV for MLflow UI comparison
"""

import json
import os
import tempfile
from typing import Dict, List, Tuple
from datetime import datetime

import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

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


def create_importance_plot(importance: Dict[str, float], save_path: str):
    """Create and save hyperparameter importance bar chart"""
    params = list(importance.keys())
    values = list(importance.values())
    
    # Sort by importance
    sorted_idx = np.argsort(values)[::-1]
    params = [params[i] for i in sorted_idx]
    values = [values[i] for i in sorted_idx]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(params)))[::-1]
    
    bars = ax.barh(params, values, color=colors)
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title('Hyperparameter Importance', fontsize=14, fontweight='bold')
    ax.set_xlim(0, max(values) * 1.1)
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{val:.3f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_optimization_history_plot(trial_data: List[dict], save_path: str):
    """Create optimization history plot"""
    trials = [d["trial_number"] for d in trial_data]
    rewards = [d["avg_reward"] for d in trial_data]
    
    # Calculate best so far
    best_so_far = []
    current_best = float('-inf')
    for r in rewards:
        current_best = max(current_best, r)
        best_so_far.append(current_best)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot all trials
    ax.scatter(trials, rewards, c='steelblue', s=100, alpha=0.7, label='Trial Reward', zorder=2)
    
    # Plot best so far line
    ax.plot(trials, best_so_far, 'r-', linewidth=2, label='Best So Far', zorder=1)
    ax.fill_between(trials, min(rewards) - 0.5, best_so_far, alpha=0.1, color='red')
    
    # Highlight best trial
    best_idx = np.argmax(rewards)
    ax.scatter([trials[best_idx]], [rewards[best_idx]], c='gold', s=200, 
               marker='*', edgecolors='black', linewidths=2, label='Best Trial', zorder=3)
    
    ax.set_xlabel('Trial Number', fontsize=12)
    ax.set_ylabel('Average Reward', fontsize=12)
    ax.set_title('Optimization History', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_parallel_coords_plot(trial_data: List[dict], save_path: str):
    """Create parallel coordinates plot"""
    import pandas as pd
    from pandas.plotting import parallel_coordinates
    
    # Prepare data
    df_data = []
    for d in trial_data:
        df_data.append({
            'hidden_dim': d['hidden_dim'],
            'num_layers': d['num_layers'],
            'learning_rate_log': np.log10(d['learning_rate']),
            'gamma': d['gamma'],
            'entropy_coef_log': np.log10(d['entropy_coef']),
            'dropout': d['dropout'],
            'reward': d['avg_reward'],
            'quality': 'best' if d['avg_reward'] == max(t['avg_reward'] for t in trial_data) else 
                      ('good' if d['avg_reward'] > np.median([t['avg_reward'] for t in trial_data]) else 'poor')
        })
    
    df = pd.DataFrame(df_data)
    
    # Normalize columns for visualization
    cols_to_plot = ['hidden_dim', 'num_layers', 'learning_rate_log', 'gamma', 'entropy_coef_log', 'dropout', 'reward']
    df_norm = df.copy()
    for col in cols_to_plot:
        df_norm[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min() + 1e-8)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    colors = {'best': '#00ff00', 'good': '#0080ff', 'poor': '#ff4444'}
    parallel_coordinates(df_norm[cols_to_plot + ['quality']], 'quality', 
                        colormap=None, color=[colors[q] for q in df_norm['quality']], 
                        alpha=0.6, linewidth=2)
    
    ax.set_title('Parallel Coordinates: Hyperparameter Configurations', fontsize=14, fontweight='bold')
    ax.legend(['Best', 'Good (above median)', 'Poor (below median)'], loc='upper right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_best_trial_html(best_trial, best_value: float) -> str:
    """Create HTML visualization of best trial"""
    params_html = ""
    for param, value in best_trial.params.items():
        if isinstance(value, float):
            value_str = f"{value:.6f}"
        else:
            value_str = str(value)
        params_html += f"""
        <tr>
            <td style="padding: 10px; border-bottom: 1px solid #333;">{param}</td>
            <td style="padding: 10px; border-bottom: 1px solid #333; color: #00ff88; font-weight: bold;">{value_str}</td>
        </tr>
        """
    
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #1a1a2e; color: #eee; padding: 20px; }}
            .container {{ max-width: 600px; margin: 0 auto; }}
            .header {{ text-align: center; margin-bottom: 30px; }}
            .trophy {{ font-size: 64px; }}
            .title {{ color: #00ff88; margin: 10px 0; }}
            .reward-box {{ background: #16213e; padding: 20px; border-radius: 10px; text-align: center; margin: 20px 0; }}
            .reward-label {{ color: #aaa; font-size: 14px; }}
            .reward-value {{ color: #00ff88; font-size: 36px; font-weight: bold; }}
            table {{ width: 100%; border-collapse: collapse; background: #16213e; border-radius: 10px; }}
            th {{ background: #0f3460; padding: 12px; text-align: left; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <div class="trophy">🏆</div>
                <h1 class="title">Best Trial #{best_trial.number}</h1>
            </div>
            
            <div class="reward-box">
                <div class="reward-label">BEST REWARD</div>
                <div class="reward-value">{best_value:.4f}</div>
            </div>
            
            <h3 style="color: #e94560;">Winning Configuration</h3>
            <table>
                <tr>
                    <th>Parameter</th>
                    <th>Value</th>
                </tr>
                {params_html}
            </table>
            
            <div style="margin-top: 20px; padding: 15px; background: #16213e; border-radius: 8px;">
                <p style="color: #aaa; margin: 0;">
                    💡 Use these hyperparameters for your production model training.
                </p>
            </div>
        </div>
    </body>
    </html>
    """


def create_trials_html(trial_data: List[dict], best_trial_num: int) -> str:
    """Create HTML table of all trials"""
    rows_html = ""
    for d in trial_data:
        is_best = d["trial_number"] == best_trial_num
        row_style = "background: #0f3460;" if is_best else ""
        badge = "🏆" if is_best else ""
        
        rows_html += f"""
        <tr style="{row_style}">
            <td>{d['trial_number']} {badge}</td>
            <td>{d['hidden_dim']}</td>
            <td>{d['num_layers']}</td>
            <td>{d['learning_rate']:.6f}</td>
            <td>{d['gamma']:.4f}</td>
            <td>{d['entropy_coef']:.6f}</td>
            <td>{d['dropout']:.4f}</td>
            <td style="font-weight: bold;">{d['avg_reward']:.3f}</td>
        </tr>
        """
    
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #1a1a2e; color: #eee; padding: 20px; }}
            h1 {{ color: #e94560; }}
            table {{ width: 100%; border-collapse: collapse; background: #16213e; }}
            th {{ background: #0f3460; padding: 12px; text-align: left; position: sticky; top: 0; }}
            td {{ padding: 10px; border-bottom: 1px solid #333; }}
            tr:hover {{ background: #1a3a5c; }}
        </style>
    </head>
    <body>
        <h1>📊 All Trials ({len(trial_data)} total)</h1>
        <table>
            <tr>
                <th>Trial</th>
                <th>Hidden Dim</th>
                <th>Layers</th>
                <th>Learning Rate</th>
                <th>Gamma</th>
                <th>Entropy Coef</th>
                <th>Dropout</th>
                <th>Avg Reward</th>
            </tr>
            {rows_html}
        </table>
    </body>
    </html>
    """


def run_optuna_with_mlflow_viz(
    n_trials: int = 20,
    experiment_name: str = "rl-optuna-visualization"
) -> optuna.Study:
    """
    Run Optuna optimization with comprehensive MLflow visualization
    """
    
    # Set up MLflow
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment(experiment_name)
    
    # Create parent run for the entire optimization
    with mlflow.start_run(run_name="optuna_sweep_summary") as parent_run:
        parent_run_id = parent_run.info.run_id
        
        mlflow.set_tags({
            "type": "optuna_sweep",
            "n_trials": str(n_trials),
            "timestamp": datetime.now().isoformat()
        })
        
        # Create Optuna study
        study = optuna.create_study(
            direction="maximize",
            study_name="rl_hparam_search",
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        # Store all trial data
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
            
            # Create nested run for this trial
            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True) as trial_run:
                # Log parameters
                mlflow.log_params(params)
                
                # Train and get metrics
                avg_reward, all_rewards, all_successes = train_trial(**params)
                
                # Log metrics
                mlflow.log_metrics({
                    "avg_reward": avg_reward,
                    "best_reward": max(all_rewards),
                    "worst_reward": min(all_rewards),
                    "reward_std": np.std(all_rewards),
                    "final_success_rate": np.mean(all_successes[-10:])
                })
                
                # Log reward curve
                for i, r in enumerate(all_rewards):
                    mlflow.log_metric("episode_reward", r, step=i)
            
            # Store trial data
            trial_data = {
                "trial_number": trial.number,
                **params,
                "avg_reward": avg_reward,
                "best_reward": max(all_rewards),
                "final_success_rate": np.mean(all_successes[-10:]),
            }
            all_trial_data.append(trial_data)
            
            # Log to parent run
            mlflow.log_metric("trial_reward", avg_reward, step=trial.number)
            best_so_far = max(d["avg_reward"] for d in all_trial_data)
            mlflow.log_metric("best_reward_so_far", best_so_far, step=trial.number)
            
            return avg_reward
        
        # Run optimization
        print(f"\n{'='*60}")
        print(f"Running Optuna HPO with {n_trials} trials")
        print(f"MLflow Experiment: {experiment_name}")
        print(f"{'='*60}\n")
        
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        # =====================================================================
        # POST-OPTIMIZATION: Create visualizations and artifacts
        # =====================================================================
        
        print("\nGenerating MLflow visualizations...")
        
        with tempfile.TemporaryDirectory() as tmpdir:
            
            # 1. HYPERPARAMETER IMPORTANCE
            # =================================================================
            try:
                importance = optuna.importance.get_param_importances(study)
                
                # Log as metrics
                for param, imp in importance.items():
                    mlflow.log_metric(f"importance_{param}", imp)
                
                # Create and log importance plot
                importance_path = os.path.join(tmpdir, "hyperparameter_importance.png")
                create_importance_plot(importance, importance_path)
                mlflow.log_artifact(importance_path, "plots")
                
                # Log importance as JSON
                importance_json_path = os.path.join(tmpdir, "hyperparameter_importance.json")
                with open(importance_json_path, 'w') as f:
                    json.dump(importance, f, indent=2)
                mlflow.log_artifact(importance_json_path, "data")
                
                print(f"  ✓ Hyperparameter importance logged")
            except Exception as e:
                print(f"  ✗ Could not compute importance: {e}")
            
            # 2. OPTIMIZATION HISTORY PLOT
            # =================================================================
            history_path = os.path.join(tmpdir, "optimization_history.png")
            create_optimization_history_plot(all_trial_data, history_path)
            mlflow.log_artifact(history_path, "plots")
            print(f"  ✓ Optimization history plot logged")
            
            # 3. PARALLEL COORDINATES PLOT
            # =================================================================
            parallel_path = os.path.join(tmpdir, "parallel_coordinates.png")
            create_parallel_coords_plot(all_trial_data, parallel_path)
            mlflow.log_artifact(parallel_path, "plots")
            print(f"  ✓ Parallel coordinates plot logged")
            
            # 4. ALL TRIALS DATA (JSON + CSV)
            # =================================================================
            trials_json_path = os.path.join(tmpdir, "all_trials.json")
            with open(trials_json_path, 'w') as f:
                json.dump(all_trial_data, f, indent=2)
            mlflow.log_artifact(trials_json_path, "data")
            
            # CSV for easy import
            import csv
            trials_csv_path = os.path.join(tmpdir, "all_trials.csv")
            with open(trials_csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=all_trial_data[0].keys())
                writer.writeheader()
                writer.writerows(all_trial_data)
            mlflow.log_artifact(trials_csv_path, "data")
            print(f"  ✓ All trials data logged (JSON + CSV)")
            
            # 5. BEST TRIAL HTML VISUALIZATION
            # =================================================================
            best_html = create_best_trial_html(study.best_trial, study.best_value)
            best_html_path = os.path.join(tmpdir, "best_trial.html")
            with open(best_html_path, 'w') as f:
                f.write(best_html)
            mlflow.log_artifact(best_html_path, "visualizations")
            print(f"  ✓ Best trial visualization logged")
            
            # 6. ALL TRIALS HTML TABLE
            # =================================================================
            trials_html = create_trials_html(all_trial_data, study.best_trial.number)
            trials_html_path = os.path.join(tmpdir, "all_trials.html")
            with open(trials_html_path, 'w') as f:
                f.write(trials_html)
            mlflow.log_artifact(trials_html_path, "visualizations")
            print(f"  ✓ All trials table logged")
            
            # 7. SUMMARY METRICS
            # =================================================================
            mlflow.log_metrics({
                "best_trial_number": study.best_trial.number,
                "best_reward": study.best_value,
                "total_trials": n_trials,
                "mean_reward_all_trials": np.mean([d["avg_reward"] for d in all_trial_data]),
                "std_reward_all_trials": np.std([d["avg_reward"] for d in all_trial_data]),
                "worst_reward": min(d["avg_reward"] for d in all_trial_data)
            })
            
            # Log best params
            mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
            
            print(f"  ✓ Summary metrics logged")
        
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
        print("VIEW RESULTS IN MLFLOW")
        print(f"{'='*60}")
        print(f"""
1. Start MLflow UI:
   cd src && mlflow ui --port 5001

2. Open browser to: http://localhost:5001

3. Navigate to experiment: "{experiment_name}"

4. Click on run "optuna_sweep_summary" to see:

   METRICS TAB:
   - trial_reward: Reward for each trial
   - best_reward_so_far: Optimization progress
   - importance_*: Hyperparameter importance values

   ARTIFACTS TAB:
   📁 plots/
      - hyperparameter_importance.png
      - optimization_history.png  
      - parallel_coordinates.png
   
   📁 data/
      - all_trials.json
      - all_trials.csv
      - hyperparameter_importance.json
   
   📁 visualizations/
      - best_trial.html (open in browser)
      - all_trials.html (open in browser)

5. COMPARE TRIALS:
   - Select multiple trial runs (trial_0, trial_1, etc.)
   - Click "Compare" to see side-by-side metrics
   - Use the parallel coordinates in MLflow's compare view

6. View nested trial runs:
   - Each trial is a nested run under the parent
   - Click on any trial_N run to see its parameters
""")
    
    return study


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Optuna + MLflow Visualization Demo")
    parser.add_argument("--trials", type=int, default=20, help="Number of Optuna trials")
    parser.add_argument("--experiment", type=str, default="rl-optuna-visualization",
                        help="MLflow experiment name")
    args = parser.parse_args()
    
    study = run_optuna_with_mlflow_viz(n_trials=args.trials, experiment_name=args.experiment)

