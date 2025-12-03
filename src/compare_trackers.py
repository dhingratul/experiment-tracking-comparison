#!/usr/bin/env python3
"""
Comparison Runner for W&B vs MLflow

This script runs the same training experiment with both tracking frameworks
and provides a side-by-side comparison of their features.
"""

import argparse
import os
import sys
import time
from typing import Dict, Tuple

import numpy as np


def run_mlflow_experiment(
    num_episodes: int = 50,
    run_optuna: bool = False,
    n_trials: int = 5
) -> Tuple[float, float]:
    """Run experiment with MLflow tracking"""
    from mlflow_tracker import train_with_mlflow, run_optuna_with_mlflow
    
    print("\n" + "="*60)
    print("RUNNING MLFLOW EXPERIMENT")
    print("="*60)
    
    start_time = time.time()
    
    if run_optuna:
        study = run_optuna_with_mlflow(n_trials=n_trials)
        reward = study.best_value
    else:
        reward = train_with_mlflow(
            num_episodes=num_episodes,
            run_name="comparison_run",
            log_rollouts=True
        )
    
    elapsed = time.time() - start_time
    
    print(f"\nMLflow Results:")
    print(f"  Final Reward: {reward:.4f}")
    print(f"  Time Elapsed: {elapsed:.2f}s")
    print(f"  View results: Run 'mlflow ui' in the src directory")
    
    return reward, elapsed


def run_wandb_experiment(
    num_episodes: int = 50,
    run_optuna: bool = False,
    n_trials: int = 5
) -> Tuple[float, float]:
    """Run experiment with W&B tracking"""
    from wandb_tracker import train_with_wandb, run_optuna_with_wandb
    
    print("\n" + "="*60)
    print("RUNNING W&B EXPERIMENT")
    print("="*60)
    
    start_time = time.time()
    
    if run_optuna:
        study = run_optuna_with_wandb(n_trials=n_trials)
        reward = study.best_value
    else:
        reward = train_with_wandb(
            num_episodes=num_episodes,
            run_name="comparison_run",
            log_rollouts=True
        )
    
    elapsed = time.time() - start_time
    
    print(f"\nW&B Results:")
    print(f"  Final Reward: {reward:.4f}")
    print(f"  Time Elapsed: {elapsed:.2f}s")
    print(f"  View results: Check your W&B dashboard at https://wandb.ai")
    
    return reward, elapsed


def print_comparison_summary(
    mlflow_results: Tuple[float, float],
    wandb_results: Tuple[float, float]
):
    """Print comparison summary"""
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    
    print(f"""
┌────────────────────┬─────────────────┬─────────────────┐
│     Metric         │     MLflow      │      W&B        │
├────────────────────┼─────────────────┼─────────────────┤
│ Final Reward       │ {mlflow_results[0]:>13.4f}   │ {wandb_results[0]:>13.4f}   │
│ Time (seconds)     │ {mlflow_results[1]:>13.2f}   │ {wandb_results[1]:>13.2f}   │
└────────────────────┴─────────────────┴─────────────────┘
""")

    print("""
FEATURE COMPARISON:
═══════════════════════════════════════════════════════════════════════════════

1. EXPERIMENT TRACKING
   ────────────────────
   MLflow:
   - Local file-based storage (mlruns/)
   - Self-hosted UI via `mlflow ui`
   - Supports remote tracking servers
   - Experiments organized by name
   
   W&B:
   - Cloud-hosted by default (wandb.ai)
   - Automatic dashboard & visualization
   - Real-time metrics streaming
   - Runs organized by project

2. HYPERPARAMETER OPTIMIZATION (OPTUNA INTEGRATION)
   ─────────────────────────────────────────────────
   MLflow:
   - Manual integration (log params per trial)
   - Store trials as separate MLflow runs
   - Query best params via MLflow API
   
   W&B:
   - Built-in Optuna callback (WeightsAndBiasesCallback)
   - Automatic parallel coordinate plots
   - Hyperparameter importance analysis
   - Sweeps feature for native HPO

3. ROLLOUT LOGGING (ON-POLICY RL)
   ───────────────────────────────
   MLflow:
   - Log as JSON artifacts
   - Custom tables via JSON files
   - Artifact browser for viewing
   - Version control via artifacts
   
   W&B:
   - Native Tables for structured data
   - Rich HTML visualizations
   - Query/filter rollouts in UI
   - Artifacts with automatic versioning
   - Media logging (images, video, HTML)

4. MODEL MANAGEMENT
   ─────────────────
   MLflow:
   - Built-in Model Registry
   - Model staging (None → Staging → Production)
   - mlflow.pytorch integration
   
   W&B:
   - Model Artifacts
   - Model Registry (paid feature)
   - Automatic model versioning

5. DEPLOYMENT & HOSTING
   ─────────────────────
   MLflow:
   - Self-hosted (free, full control)
   - Databricks managed
   - MLflow Model Serving
   
   W&B:
   - Cloud-hosted (free tier available)
   - Self-hosted (enterprise)
   - No built-in model serving

6. COST
   ─────
   MLflow:
   - 100% free & open source
   - Self-host = your infrastructure costs
   
   W&B:
   - Free tier: 100GB storage
   - Teams: $50/user/month
   - Enterprise: Custom pricing
""")


def print_viewing_instructions():
    """Print instructions for viewing results"""
    print("""
═══════════════════════════════════════════════════════════════════════════════
HOW TO VIEW RESULTS
═══════════════════════════════════════════════════════════════════════════════

MLFLOW:
  1. Navigate to the src directory:
     $ cd src
  
  2. Start the MLflow UI:
     $ mlflow ui
  
  3. Open browser to: http://localhost:5000
  
  4. Explore:
     - Click on experiment "rl-text-to-action"
     - View runs, compare metrics
     - Check "Artifacts" tab for rollouts

W&B:
  1. Log in to wandb.ai (or run `wandb login` if not authenticated)
  
  2. Navigate to your project:
     https://wandb.ai/<your-username>/rl-text-to-action
  
  3. Explore:
     - View real-time charts
     - Check "Tables" for rollout data  
     - Use "Artifacts" for versioned rollouts
     - See "rollout_viz" for HTML visualizations
""")


def main():
    parser = argparse.ArgumentParser(
        description="Compare W&B vs MLflow for RL experiment tracking"
    )
    parser.add_argument(
        "--tracker",
        choices=["both", "mlflow", "wandb"],
        default="both",
        help="Which tracker to run"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Number of training episodes"
    )
    parser.add_argument(
        "--optuna",
        action="store_true",
        help="Run with Optuna hyperparameter optimization"
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Number of Optuna trials (if --optuna is set)"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run W&B in offline mode"
    )
    
    args = parser.parse_args()
    
    # Set W&B offline mode if requested
    if args.offline:
        os.environ["WANDB_MODE"] = "offline"
        print("W&B running in offline mode")
    
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║           EXPERIMENT TRACKING COMPARISON: W&B vs MLflow                      ║
║                                                                              ║
║  Task: Text-to-Action Multi-Step Generation                                  ║
║  Input:  "Send $5 to @John"                                                  ║
║  Output: find_user → check_balance → validate_amount → send_money → confirm  ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
    
    mlflow_results = None
    wandb_results = None
    
    if args.tracker in ["both", "mlflow"]:
        mlflow_results = run_mlflow_experiment(
            num_episodes=args.episodes,
            run_optuna=args.optuna,
            n_trials=args.trials
        )
        
    if args.tracker in ["both", "wandb"]:
        wandb_results = run_wandb_experiment(
            num_episodes=args.episodes,
            run_optuna=args.optuna,
            n_trials=args.trials
        )
    
    if mlflow_results and wandb_results:
        print_comparison_summary(mlflow_results, wandb_results)
    
    print_viewing_instructions()


if __name__ == "__main__":
    main()

