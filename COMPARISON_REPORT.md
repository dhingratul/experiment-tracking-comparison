# Experiment Tracking Comparison Report
## W&B vs MLflow for On-Policy RL Training

**Date:** December 2025  
**Task:** Text-to-Action Multi-Step Generation  
**Input:** `"Send $5 to @John"`  
**Output:** `find_user → check_balance → validate_amount → send_money → confirm_transaction`

---

## Executive Summary

This report compares **Weights & Biases (W&B)** and **MLflow** for experiment tracking in reinforcement learning, focusing on three key capabilities:

1. **Experiment Tracking** across training runs
2. **Optuna Integration** for hyperparameter optimization
3. **Rollout Visualization** for on-policy RL training

### Quick Verdict

| Use Case | Recommended | Reason |
|----------|-------------|--------|
| **Real-time collaboration** | W&B | Cloud-hosted with live updates |
| **Self-hosted/Air-gapped** | MLflow | 100% local, no external dependencies |
| **Rich rollout visualization** | W&B | Native Tables with filtering |
| **Model registry & deployment** | MLflow | Built-in model staging |
| **Cost-sensitive projects** | MLflow | Completely free |
| **Quick prototyping** | W&B | Zero setup, instant dashboards |

---

## 1. Rollout Visualization for On-Policy RL

### Overview

On-policy RL requires logging rollouts (trajectories) to understand agent behavior during training. Both platforms support this, but with different approaches.

### W&B Rollout Tables

![W&B Rollouts](docs/rollouts_wb.png)

**W&B Features:**
- **Native Tables** with built-in filtering, sorting, and column selection
- **Two-level tracking:**
  - `step_level_table`: Every action at every step (470 rows for 100 episodes × ~5 steps)
  - `epoch_tables/epoch_XX`: Episodes grouped by training epoch
- **Real-time updates** during training
- **Export to CSV** directly from UI
- **Query syntax** for complex filtering

**W&B Table Schema:**
```
step_level_table:
├── episode, epoch, step_number
├── input_text, action_taken, expected_action
├── is_correct (True/False highlighted)
├── step_reward, cumulative_reward

epoch_tables/epoch_09:
├── episode, input
├── actions (full sequence)
├── reward, success, num_correct
```

### MLflow Rollout Artifacts

![MLflow Rollouts JSON](docs/mlflow_rollout_1.png)

![MLflow Rollouts CSV](docs/mlflow_rollouts_2.png)

**MLflow Features:**
- **Artifact-based storage** (CSV, JSON, HTML files)
- **CSV preview** directly in UI (sortable columns)
- **HTML visualizations** with JavaScript filtering
- **Structured artifact folders:**
  ```
  rollouts/
  ├── step_level_table.csv    (470 rows)
  ├── step_level_table.html   (interactive)
  ├── complete_table.csv      (100 rows)
  ├── complete_table.html     (interactive)
  ├── epoch_comparison.html   (visual summary)
  └── epoch_tables/
      ├── epoch_00.csv/html
      ├── epoch_01.csv/html
      └── ... (per-epoch breakdown)
  ```

### Rollout Comparison Summary

| Feature | W&B | MLflow |
|---------|-----|--------|
| **Data Format** | Native Tables | CSV/JSON/HTML artifacts |
| **Filtering** | Built-in UI | JavaScript in HTML files |
| **Real-time** | ✅ Yes | ❌ After run completes |
| **Export** | CSV button | Direct CSV files |
| **Epoch Grouping** | ✅ Separate tables | ✅ Separate files |
| **Step-level Tracking** | ✅ Native | ✅ Via artifacts |
| **Correctness Highlighting** | ✅ Color-coded | ✅ In HTML files |

---

## 2. Hyperparameter Optimization (Optuna Integration)

### W&B + Optuna

![W&B Hyperparameter Importance](docs/hyp_1_wb.png)

![W&B Optimization History](docs/hyp_2_wb.png)

**W&B Optuna Features:**
- **Built-in callback**: `optuna.integration.WeightsAndBiasesCallback`
- **Automatic logging** of all trial parameters and metrics
- **HTML visualizations** for importance and history
- **Native Tables** for trial comparison
- **Real-time** trial progress

**Key Visualizations:**
1. **Hyperparameter Importance** (bar chart with exact values)
   - gamma: 0.532 (most important)
   - entropy_coef: 0.154
   - dropout: 0.130
   - hidden_dim: 0.092
   - learning_rate: 0.057
   - num_layers: 0.035

2. **Optimization History** showing trial progression and improvements

3. **Best Trial Display** with trophy icon and winning configuration

### MLflow + Optuna

![MLflow Optuna](docs/hyp_mlfow.png)

**MLflow Optuna Features:**
- **Nested runs**: Parent sweep + child trials
- **Metrics dashboard** with customizable charts
- **Importance as metrics** (importance_gamma, importance_dropout, etc.)
- **PNG artifacts** for static visualizations
- **Compare view** for trial-by-trial analysis

**Key Visualizations:**
1. **Metrics Panel** with:
   - best_reward: -0.55
   - best_reward_so_far (convergence curve)
   - best_trial_number: 6
   - importance_* metrics

2. **Artifacts:**
   - `plots/hyperparameter_importance.png`
   - `plots/optimization_history.png`
   - `plots/parallel_coordinates.png`

### Optuna Comparison Summary

| Feature | W&B | MLflow |
|---------|-----|--------|
| **Integration** | Native callback | Manual (custom code) |
| **Trial Tracking** | Automatic | Nested runs |
| **Importance Viz** | HTML + Table | PNG artifact + metrics |
| **History Viz** | HTML interactive | PNG static |
| **Parallel Coords** | Add panel in UI | PNG artifact |
| **Best Trial** | Highlighted | Separate run |
| **Real-time** | ✅ Live updates | ❌ Post-run |

---

## 3. General Experiment Tracking

### Metrics & Parameters

| Aspect | W&B | MLflow |
|--------|-----|--------|
| **Metric Logging** | `wandb.log()` | `mlflow.log_metrics()` |
| **Parameter Logging** | `wandb.config` | `mlflow.log_params()` |
| **Step Tracking** | Automatic | Manual step parameter |
| **Metric Types** | Numbers, histograms, media | Numbers only |
| **Nested Metrics** | Via `/` separator | Via `_` (no `/` allowed) |

### Model Management

| Aspect | W&B | MLflow |
|--------|-----|--------|
| **Model Logging** | Artifacts | `mlflow.pytorch.log_model()` |
| **Model Registry** | ✅ (Teams/Enterprise) | ✅ Built-in |
| **Model Versioning** | Via artifacts | Native versions |
| **Model Staging** | Manual | None → Staging → Production |
| **Model Serving** | ❌ | ✅ `mlflow models serve` |

### Collaboration

| Aspect | W&B | MLflow |
|--------|-----|--------|
| **Hosting** | Cloud (wandb.ai) | Self-hosted |
| **Team Sharing** | Built-in | Via shared server |
| **Run Comparison** | Side-by-side UI | Compare view |
| **Comments/Notes** | ✅ On runs | ❌ |
| **Alerts** | ✅ Slack/email | ❌ |

---

## 4. Setup & Infrastructure

### W&B Setup

```bash
# Install
pip install wandb

# Login (one-time)
wandb login

# Use in code
import wandb
wandb.init(project="my-project")
wandb.log({"metric": value})
```

**Pros:**
- Zero infrastructure setup
- Instant dashboards
- Works everywhere (local, cloud, Colab)

**Cons:**
- Requires internet connection
- Data stored externally
- Free tier limits (100GB storage)

### MLflow Setup

```bash
# Install
pip install mlflow

# Start UI (local)
mlflow ui --port 5001

# Use in code
import mlflow
mlflow.set_experiment("my-experiment")
mlflow.log_metrics({"metric": value})
```

**Pros:**
- 100% self-hosted
- No external dependencies
- Full data control
- Free forever

**Cons:**
- Requires server setup for team use
- No real-time updates
- Basic visualization compared to W&B

---

## 5. Cost Analysis

### W&B Pricing

| Tier | Price | Includes |
|------|-------|----------|
| **Personal** | Free | 100GB storage, unlimited projects |
| **Teams** | $50/user/month | Team features, more storage |
| **Enterprise** | Custom | SSO, SLA, dedicated support |

### MLflow Pricing

| Option | Price | Notes |
|--------|-------|-------|
| **Self-hosted** | Free | Your infrastructure costs |
| **Databricks Managed** | Included | With Databricks subscription |

### Total Cost of Ownership

For a team of 5 researchers running 1000 experiments/month:

| Item | W&B | MLflow (Self-hosted) |
|------|-----|---------------------|
| Software | $250/mo (Teams) | $0 |
| Infrastructure | $0 | ~$50-100/mo (small server) |
| Setup Time | 1 hour | 4-8 hours |
| Maintenance | 0 hours/mo | 2-4 hours/mo |
| **Total** | ~$250/mo | ~$50-100/mo + time |

---

## 6. Code Examples

### Logging Rollouts

**W&B:**
```python
# Native table
rollout_table = wandb.Table(columns=["episode", "action", "reward"])
rollout_table.add_data(episode, action, reward)
wandb.log({"rollouts": rollout_table})
```

**MLflow:**
```python
# CSV artifact
import csv
with open("rollouts.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=["episode", "action", "reward"])
    writer.writeheader()
    writer.writerows(data)
mlflow.log_artifact("rollouts.csv", "rollouts")
```

### Optuna Integration

**W&B:**
```python
# Built-in callback
callback = optuna.integration.WeightsAndBiasesCallback(
    metric_name="reward",
    wandb_kwargs={"project": "hpo"}
)
study.optimize(objective, callbacks=[callback])
```

**MLflow:**
```python
# Manual nested runs
with mlflow.start_run(run_name="sweep"):
    def objective(trial):
        with mlflow.start_run(nested=True):
            mlflow.log_params(trial.params)
            reward = train(...)
            mlflow.log_metric("reward", reward)
        return reward
    study.optimize(objective, n_trials=20)
```

---

## 7. Recommendations

### Choose W&B if:

✅ You need **real-time collaboration** with team members  
✅ You want **zero infrastructure** setup  
✅ You're doing **quick experiments** and prototyping  
✅ You need **rich media logging** (images, video, audio)  
✅ Your data can be stored **externally**  
✅ You have budget for **Teams/Enterprise** tier  

### Choose MLflow if:

✅ You need **100% data control** and self-hosting  
✅ You're in an **air-gapped** or regulated environment  
✅ You need **model serving** capabilities  
✅ You want a **free, open-source** solution  
✅ You're already using **Databricks**  
✅ You need **model registry** with staging  

### Hybrid Approach

Many teams use **both**:
- **W&B** for interactive research and exploration
- **MLflow** for production model management and serving

---

## 8. Files in This Repository

```
experiment-tracking-comparison/
├── src/
│   ├── environment.py          # Mock RL environment
│   ├── agent.py                # PyTorch policy network
│   ├── wandb_tracker.py        # W&B implementation
│   ├── mlflow_tracker.py       # MLflow implementation
│   ├── optuna_wandb_viz.py     # Optuna + W&B visualization
│   ├── optuna_mlflow_viz.py    # Optuna + MLflow visualization
│   └── compare_trackers.py     # Side-by-side runner
├── docs/
│   ├── rollouts_wb.png         # W&B rollout tables
│   ├── mlflow_rollout_1.png    # MLflow JSON artifacts
│   ├── mlflow_rollouts_2.png   # MLflow CSV preview
│   ├── hyp_1_wb.png            # W&B hyperparameter importance
│   ├── hyp_2_wb.png            # W&B optimization history
│   └── hyp_mlfow.png           # MLflow metrics dashboard
├── COMPARISON_REPORT.md        # This report
└── README.md                   # Quick start guide
```

---

## 9. Running the Comparison

```bash
# Setup
cd experiment-tracking-comparison
uv sync
source .venv/bin/activate

# Run W&B (requires wandb login)
cd src
python wandb_tracker.py --mode train --episodes 100

# Run MLflow
python mlflow_tracker.py --mode train --episodes 100
mlflow ui --port 5001  # View at http://localhost:5001

# Run Optuna comparison
python optuna_wandb_viz.py --trials 15
python optuna_mlflow_viz.py --trials 15

# Run both side-by-side
python compare_trackers.py --tracker both --episodes 100
```

---

## 10. Conclusion

Both W&B and MLflow are excellent experiment tracking tools with different strengths:

| Dimension | Winner |
|-----------|--------|
| **Ease of Use** | W&B |
| **Self-hosting** | MLflow |
| **Rollout Visualization** | W&B (slight edge) |
| **Optuna Integration** | W&B (native callback) |
| **Model Management** | MLflow |
| **Cost** | MLflow (free) |
| **Real-time Updates** | W&B |
| **Data Privacy** | MLflow |

**For RL research with rollout tracking**, W&B's native Tables provide a slightly better experience for exploring trajectories. However, MLflow's artifact-based approach with HTML visualizations provides comparable functionality with full data control.

**For production ML pipelines**, MLflow's model registry and serving capabilities make it the stronger choice, especially in enterprise environments.

---

*Report generated from actual experiments run on December 2, 2025*

