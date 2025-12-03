# Experiment Tracking Comparison: W&B vs MLflow

A comprehensive comparison of Weights & Biases (W&B) and MLflow for experiment tracking in reinforcement learning, with focus on:

1. **Experiment tracking** across various runs
2. **Optuna integration** for hyperparameter optimization  
3. **Rollout logging** for on-policy RL training

> 📊 **See the full comparison report:** [COMPARISON_REPORT.md](COMPARISON_REPORT.md)

## 🎯 Task Description

Mock RL environment that parses text commands into multi-step actions:

- **Input**: `"Send $5 to @John"`
- **Output**: Multi-step action sequence:
  1. `find_user(john)`
  2. `check_balance()`
  3. `validate_amount(5)`
  4. `send_money(5, john)`
  5. `confirm_transaction()`

## 🚀 Quick Start

### Setup

```bash
# Install dependencies using uv
uv sync

# Activate virtual environment
source .venv/bin/activate
```

### Run Comparison

```bash
cd src

# Run both trackers
python compare_trackers.py --episodes 50

# Run only MLflow
python compare_trackers.py --tracker mlflow --episodes 50

# Run only W&B
python compare_trackers.py --tracker wandb --episodes 50

# Run with Optuna hyperparameter optimization
python compare_trackers.py --optuna --trials 5

# Run W&B in offline mode (no account needed)
python compare_trackers.py --tracker wandb --offline
```

### Individual Trackers

```bash
cd src

# MLflow only
python mlflow_tracker.py --mode train --episodes 50
python mlflow_tracker.py --mode optuna --trials 5

# W&B only  
python wandb_tracker.py --mode train --episodes 50
python wandb_tracker.py --mode optuna --trials 5
```

## 📊 View Results

### MLflow

```bash
cd src
mlflow ui
# Open http://localhost:5000
```

### W&B

Visit [https://wandb.ai](https://wandb.ai) and navigate to your project.

## 📁 Project Structure

```
experiment-tracking-comparison/
├── src/
│   ├── environment.py      # Mock RL environment
│   ├── agent.py            # Policy network & RL agent
│   ├── mlflow_tracker.py   # MLflow implementation
│   ├── wandb_tracker.py    # W&B implementation
│   └── compare_trackers.py # Comparison runner
├── pyproject.toml
└── README.md
```

## 🔄 Feature Comparison

| Feature | MLflow | W&B |
|---------|--------|-----|
| **Hosting** | Self-hosted (free) | Cloud + Self-hosted |
| **UI** | Local web server | Cloud dashboard |
| **Real-time Logging** | ❌ | ✅ |
| **Tables/DataFrames** | JSON artifacts | Native Tables |
| **Model Registry** | ✅ Built-in | ✅ Artifacts |
| **Optuna Integration** | Manual | Built-in callback |
| **Rollout Viz** | Artifacts | Tables + HTML |
| **Cost** | Free | Free tier + Paid |

## 🧪 Rollout Logging

Both platforms support logging on-policy RL rollouts:

### MLflow Approach
- Rollouts logged as JSON artifacts
- Accessible via Artifacts tab
- Can be queried programmatically

```python
tracker.log_rollout(rollout, episode=0)
tracker.log_rollout_table(rollouts, "summary")
```

### W&B Approach
- Native Tables with filtering/querying
- Rich HTML visualizations
- Real-time updates during training

```python
tracker.log_rollout(rollout, episode=0)  # Adds to Table
tracker.log_video_rollout(rollout, episode=0)  # HTML viz
tracker.log_rollout_artifact(rollouts)  # Versioned artifact
```

## 🔧 Optuna Integration

### MLflow + Optuna

```python
def optuna_objective(trial):
    hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
    # ... train and return metric
    return avg_reward

study.optimize(optuna_objective, n_trials=10)
```

### W&B + Optuna

```python
# Built-in callback for automatic logging
wandb_callback = optuna.integration.WeightsAndBiasesCallback(
    metric_name="avg_reward",
    wandb_kwargs={"project": "my-project"}
)

study.optimize(objective, n_trials=10, callbacks=[wandb_callback])
```

## 📝 Key Takeaways

**Choose MLflow if:**
- You need full control over data storage
- Self-hosting is preferred/required
- Cost is a major concern
- You need built-in model serving

**Choose W&B if:**
- You want real-time collaboration
- Rich visualizations are important
- You need native Tables for structured data
- Cloud hosting is acceptable

## 📄 License

MIT

