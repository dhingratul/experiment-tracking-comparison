"""
MLflow Experiment Tracking Implementation

Demonstrates:
1. Experiment tracking across runs
2. Optuna integration for hyperparameter optimization
3. Rollout logging for on-policy RL (with detailed tables like W&B)
"""

import csv
import json
import os
import tempfile
from typing import Dict, List, Optional
from dataclasses import asdict

import mlflow
import mlflow.pytorch
import numpy as np
import optuna

from environment import TextToActionEnv, Rollout, SAMPLE_INPUTS
from agent import RLAgent


class MLflowTracker:
    """MLflow-based experiment tracker for RL with enhanced rollout visualization"""
    
    EXPECTED_ACTIONS = ["find_user", "check_balance", "validate_amount", "send_money", "confirm_transaction"]
    
    def __init__(
        self,
        experiment_name: str = "rl-text-to-action",
        tracking_uri: str = "mlruns"
    ):
        self.experiment_name = experiment_name
        
        # Set up MLflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        
        self.run = None
        self.rollout_buffer: List[dict] = []
        
        # Enhanced rollout tracking (like W&B Tables)
        self.step_level_data: List[dict] = []  # Step-by-step data
        self.episode_level_data: List[dict] = []  # Episode summary data
        self.epoch_data: Dict[str, List[dict]] = {}  # Grouped by epoch
        self.epoch_size = 10
        
    def start_run(self, run_name: Optional[str] = None, tags: Optional[Dict] = None, epoch_size: int = 10):
        """Start a new MLflow run"""
        self.run = mlflow.start_run(run_name=run_name)
        if tags:
            mlflow.set_tags(tags)
        self.rollout_buffer = []
        self.step_level_data = []
        self.episode_level_data = []
        self.epoch_data = {}
        self.epoch_size = epoch_size
        return self.run
    
    def end_run(self):
        """End the current run and save all rollout artifacts"""
        # Save all rollout visualizations before ending
        self._save_all_rollout_artifacts()
        
        if self.run:
            mlflow.end_run()
            self.run = None
    
    def _get_epoch(self, episode: int) -> str:
        """Convert episode number to epoch string"""
        epoch_num = episode // self.epoch_size
        return f"epoch_{epoch_num:02d}"
            
    def log_hyperparams(self, params: Dict):
        """Log hyperparameters"""
        mlflow.log_params(params)
        
    def log_metrics(self, metrics: Dict, step: Optional[int] = None):
        """Log metrics at a given step"""
        mlflow.log_metrics(metrics, step=step)
        
    def log_rollout(self, rollout: Rollout, episode: int):
        """
        Log a single rollout with detailed step-level tracking
        Matches W&B's Tables functionality
        """
        epoch = self._get_epoch(episode)
        
        # Track actions and correctness
        actions_taken = []
        num_correct = 0
        cumulative_reward = 0.0
        
        # Process each step
        for i, step in enumerate(rollout.steps):
            expected = self.EXPECTED_ACTIONS[i] if i < len(self.EXPECTED_ACTIONS) else "none"
            is_correct = step.action_type == expected
            if is_correct:
                num_correct += 1
            cumulative_reward += step.reward
            actions_taken.append(step.action_type)
            
            # Add to step-level data (like W&B step_level_table)
            self.step_level_data.append({
                "episode": episode,
                "epoch": epoch,
                "step_number": step.step_id + 1,
                "input_text": rollout.input_text,
                "action_taken": step.action_type,
                "expected_action": expected,
                "is_correct": is_correct,
                "step_reward": step.reward,
                "cumulative_reward": cumulative_reward
            })
        
        # Add to episode-level data (like W&B complete_table)
        episode_data = {
            "episode": episode,
            "epoch": epoch,
            "input_text": rollout.input_text,
            "actions": " → ".join(actions_taken),
            "expected_actions": " → ".join(self.EXPECTED_ACTIONS),
            "total_reward": rollout.total_reward,
            "success": rollout.success,
            "num_correct_actions": num_correct
        }
        self.episode_level_data.append(episode_data)
        
        # Add to epoch-specific data (like W&B epoch_tables)
        if epoch not in self.epoch_data:
            self.epoch_data[epoch] = []
        self.epoch_data[epoch].append(episode_data)
        
        # Also maintain the legacy rollout buffer
        rollout_dict = {
            "episode": episode,
            "epoch": epoch,
            "input_text": rollout.input_text,
            "total_reward": rollout.total_reward,
            "success": rollout.success,
            "num_steps": len(rollout.steps),
            "steps": [
                {
                    "step_id": step.step_id,
                    "action_type": step.action_type,
                    "action_params": step.action_params,
                    "observation": step.observation,
                    "reward": step.reward,
                    "done": step.done
                }
                for step in rollout.steps
            ]
        }
        self.rollout_buffer.append(rollout_dict)
        
    def log_epoch_summary(self, epoch: str):
        """Log summary metrics for an epoch"""
        if epoch not in self.epoch_data:
            return
            
        epoch_rollouts = self.epoch_data[epoch]
        rewards = [r["total_reward"] for r in epoch_rollouts]
        successes = [r["success"] for r in epoch_rollouts]
        correct_counts = [r["num_correct_actions"] for r in epoch_rollouts]
        
        mlflow.log_metrics({
            f"epoch_{epoch}_mean_reward": np.mean(rewards),
            f"epoch_{epoch}_success_rate": np.mean(successes),
            f"epoch_{epoch}_mean_correct_actions": np.mean(correct_counts),
        })
        
    def _save_all_rollout_artifacts(self):
        """Save all rollout data as artifacts"""
        if not self.step_level_data and not self.episode_level_data:
            return
            
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. STEP-LEVEL TABLE (CSV + HTML) - Like W&B step_level_table
            if self.step_level_data:
                # CSV
                step_csv_path = os.path.join(tmpdir, "step_level_table.csv")
                with open(step_csv_path, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=self.step_level_data[0].keys())
                    writer.writeheader()
                    writer.writerows(self.step_level_data)
                mlflow.log_artifact(step_csv_path, "rollouts")
                
                # HTML
                step_html_path = os.path.join(tmpdir, "step_level_table.html")
                self._create_step_level_html(step_html_path)
                mlflow.log_artifact(step_html_path, "rollouts")
                
                # JSON
                step_json_path = os.path.join(tmpdir, "step_level_table.json")
                with open(step_json_path, 'w') as f:
                    json.dump(self.step_level_data, f, indent=2)
                mlflow.log_artifact(step_json_path, "rollouts")
            
            # 2. EPISODE-LEVEL TABLE (CSV + HTML) - Like W&B complete_table
            if self.episode_level_data:
                # CSV
                episode_csv_path = os.path.join(tmpdir, "complete_table.csv")
                with open(episode_csv_path, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=self.episode_level_data[0].keys())
                    writer.writeheader()
                    writer.writerows(self.episode_level_data)
                mlflow.log_artifact(episode_csv_path, "rollouts")
                
                # HTML
                episode_html_path = os.path.join(tmpdir, "complete_table.html")
                self._create_episode_level_html(episode_html_path)
                mlflow.log_artifact(episode_html_path, "rollouts")
            
            # 3. EPOCH TABLES (CSV + HTML for each) - Like W&B epoch_tables
            epoch_tables_dir = os.path.join(tmpdir, "epoch_tables")
            os.makedirs(epoch_tables_dir, exist_ok=True)
            
            for epoch, epoch_data in self.epoch_data.items():
                # CSV
                epoch_csv_path = os.path.join(epoch_tables_dir, f"{epoch}.csv")
                with open(epoch_csv_path, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=epoch_data[0].keys())
                    writer.writeheader()
                    writer.writerows(epoch_data)
                
                # HTML
                epoch_html_path = os.path.join(epoch_tables_dir, f"{epoch}.html")
                self._create_epoch_html(epoch, epoch_data, epoch_html_path)
            
            mlflow.log_artifacts(epoch_tables_dir, "rollouts/epoch_tables")
            
            # 4. EPOCH COMPARISON VISUALIZATION
            comparison_html_path = os.path.join(tmpdir, "epoch_comparison.html")
            self._create_epoch_comparison_html(comparison_html_path)
            mlflow.log_artifact(comparison_html_path, "rollouts")
            
            # 5. RAW ROLLOUTS JSON (legacy format)
            if self.rollout_buffer:
                rollouts_json_path = os.path.join(tmpdir, "all_rollouts.json")
                with open(rollouts_json_path, 'w') as f:
                    json.dump(self.rollout_buffer, f, indent=2)
                mlflow.log_artifact(rollouts_json_path, "rollouts")
    
    def _create_step_level_html(self, path: str):
        """Create HTML table for step-level data (like W&B step_level_table)"""
        rows_html = ""
        for row in self.step_level_data:
            is_correct = row["is_correct"]
            row_class = "correct" if is_correct else "incorrect"
            correct_icon = "✓" if is_correct else "✗"
            
            rows_html += f"""
            <tr class="{row_class}">
                <td>{row['episode']}</td>
                <td>{row['epoch']}</td>
                <td>{row['step_number']}</td>
                <td class="input-text">{row['input_text']}</td>
                <td><span class="action">{row['action_taken']}</span></td>
                <td><span class="expected">{row['expected_action']}</span></td>
                <td class="{'correct-cell' if is_correct else 'incorrect-cell'}">{correct_icon}</td>
                <td>{row['step_reward']:.2f}</td>
                <td>{row['cumulative_reward']:.2f}</td>
            </tr>
            """
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Step-Level Rollout Table</title>
            <style>
                body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #1a1a2e; color: #eee; padding: 20px; margin: 0; }}
                h1 {{ color: #e94560; border-bottom: 2px solid #e94560; padding-bottom: 10px; }}
                .stats {{ background: #16213e; padding: 15px; border-radius: 8px; margin-bottom: 20px; display: flex; gap: 30px; }}
                .stat {{ text-align: center; }}
                .stat-value {{ font-size: 24px; font-weight: bold; color: #00ff88; }}
                .stat-label {{ font-size: 12px; color: #888; }}
                table {{ width: 100%; border-collapse: collapse; background: #16213e; border-radius: 8px; overflow: hidden; }}
                th {{ background: #0f3460; padding: 12px 8px; text-align: left; position: sticky; top: 0; font-size: 12px; }}
                td {{ padding: 10px 8px; border-bottom: 1px solid #333; font-size: 13px; }}
                tr:hover {{ background: #1a3a5c; }}
                tr.incorrect {{ background: rgba(255, 71, 87, 0.1); }}
                tr.correct {{ background: rgba(0, 255, 136, 0.05); }}
                .input-text {{ max-width: 150px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
                .action {{ background: #0f3460; padding: 3px 8px; border-radius: 4px; font-family: monospace; }}
                .expected {{ color: #888; font-family: monospace; }}
                .correct-cell {{ color: #00ff88; font-weight: bold; }}
                .incorrect-cell {{ color: #ff4757; font-weight: bold; }}
                .filter-bar {{ margin-bottom: 15px; }}
                .filter-bar input {{ padding: 8px 12px; background: #16213e; border: 1px solid #333; color: #fff; border-radius: 4px; width: 300px; }}
                .table-container {{ max-height: 600px; overflow-y: auto; }}
            </style>
            <script>
                function filterTable() {{
                    var input = document.getElementById('filterInput');
                    var filter = input.value.toLowerCase();
                    var table = document.getElementById('dataTable');
                    var tr = table.getElementsByTagName('tr');
                    for (var i = 1; i < tr.length; i++) {{
                        var td = tr[i].getElementsByTagName('td');
                        var show = false;
                        for (var j = 0; j < td.length; j++) {{
                            if (td[j] && td[j].textContent.toLowerCase().indexOf(filter) > -1) {{
                                show = true;
                                break;
                            }}
                        }}
                        tr[i].style.display = show ? '' : 'none';
                    }}
                }}
            </script>
        </head>
        <body>
            <h1>📊 Step-Level Rollout Table</h1>
            
            <div class="stats">
                <div class="stat">
                    <div class="stat-value">{len(self.step_level_data)}</div>
                    <div class="stat-label">Total Steps</div>
                </div>
                <div class="stat">
                    <div class="stat-value">{sum(1 for r in self.step_level_data if r['is_correct'])}</div>
                    <div class="stat-label">Correct Actions</div>
                </div>
                <div class="stat">
                    <div class="stat-value">{100 * sum(1 for r in self.step_level_data if r['is_correct']) / len(self.step_level_data):.1f}%</div>
                    <div class="stat-label">Accuracy</div>
                </div>
            </div>
            
            <div class="filter-bar">
                <input type="text" id="filterInput" onkeyup="filterTable()" placeholder="Filter by any column...">
            </div>
            
            <div class="table-container">
                <table id="dataTable">
                    <tr>
                        <th>Episode</th>
                        <th>Epoch</th>
                        <th>Step</th>
                        <th>Input Text</th>
                        <th>Action Taken</th>
                        <th>Expected Action</th>
                        <th>Correct?</th>
                        <th>Step Reward</th>
                        <th>Cumulative</th>
                    </tr>
                    {rows_html}
                </table>
            </div>
        </body>
        </html>
        """
        
        with open(path, 'w') as f:
            f.write(html)
    
    def _create_episode_level_html(self, path: str):
        """Create HTML table for episode-level data (like W&B complete_table)"""
        rows_html = ""
        for row in self.episode_level_data:
            success = row["success"]
            row_class = "success" if success else "failure"
            success_text = "True" if success else "False"
            success_color = "#00ff88" if success else "#ff4757"
            
            rows_html += f"""
            <tr class="{row_class}">
                <td>{row['episode']}</td>
                <td>{row['epoch']}</td>
                <td class="input-text" title="{row['input_text']}">{row['input_text']}</td>
                <td class="actions">{row['actions']}</td>
                <td>{row['total_reward']:.2f}</td>
                <td style="color: {success_color}; font-weight: bold;">{success_text}</td>
                <td>{row['num_correct_actions']}</td>
            </tr>
            """
        
        total_episodes = len(self.episode_level_data)
        total_success = sum(1 for r in self.episode_level_data if r['success'])
        avg_reward = np.mean([r['total_reward'] for r in self.episode_level_data])
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Complete Rollout Table</title>
            <style>
                body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #1a1a2e; color: #eee; padding: 20px; margin: 0; }}
                h1 {{ color: #e94560; border-bottom: 2px solid #e94560; padding-bottom: 10px; }}
                .stats {{ background: #16213e; padding: 15px; border-radius: 8px; margin-bottom: 20px; display: flex; gap: 30px; }}
                .stat {{ text-align: center; }}
                .stat-value {{ font-size: 24px; font-weight: bold; color: #00ff88; }}
                .stat-label {{ font-size: 12px; color: #888; }}
                table {{ width: 100%; border-collapse: collapse; background: #16213e; border-radius: 8px; overflow: hidden; }}
                th {{ background: #0f3460; padding: 12px 8px; text-align: left; position: sticky; top: 0; }}
                td {{ padding: 10px 8px; border-bottom: 1px solid #333; }}
                tr:hover {{ background: #1a3a5c; }}
                tr.failure {{ background: rgba(255, 71, 87, 0.1); }}
                tr.success {{ background: rgba(0, 255, 136, 0.05); }}
                .input-text {{ max-width: 180px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
                .actions {{ font-family: monospace; font-size: 11px; max-width: 300px; }}
                .filter-bar {{ margin-bottom: 15px; }}
                .filter-bar input {{ padding: 8px 12px; background: #16213e; border: 1px solid #333; color: #fff; border-radius: 4px; width: 300px; }}
                .table-container {{ max-height: 600px; overflow-y: auto; }}
            </style>
            <script>
                function filterTable() {{
                    var input = document.getElementById('filterInput');
                    var filter = input.value.toLowerCase();
                    var table = document.getElementById('dataTable');
                    var tr = table.getElementsByTagName('tr');
                    for (var i = 1; i < tr.length; i++) {{
                        var td = tr[i].getElementsByTagName('td');
                        var show = false;
                        for (var j = 0; j < td.length; j++) {{
                            if (td[j] && td[j].textContent.toLowerCase().indexOf(filter) > -1) {{
                                show = true;
                                break;
                            }}
                        }}
                        tr[i].style.display = show ? '' : 'none';
                    }}
                }}
            </script>
        </head>
        <body>
            <h1>📋 Complete Rollout Table</h1>
            
            <div class="stats">
                <div class="stat">
                    <div class="stat-value">{total_episodes}</div>
                    <div class="stat-label">Total Episodes</div>
                </div>
                <div class="stat">
                    <div class="stat-value">{total_success}</div>
                    <div class="stat-label">Successful</div>
                </div>
                <div class="stat">
                    <div class="stat-value">{100 * total_success / total_episodes:.1f}%</div>
                    <div class="stat-label">Success Rate</div>
                </div>
                <div class="stat">
                    <div class="stat-value">{avg_reward:.2f}</div>
                    <div class="stat-label">Avg Reward</div>
                </div>
            </div>
            
            <div class="filter-bar">
                <input type="text" id="filterInput" onkeyup="filterTable()" placeholder="Filter by any column...">
            </div>
            
            <div class="table-container">
                <table id="dataTable">
                    <tr>
                        <th>Episode</th>
                        <th>Epoch</th>
                        <th>Input Text</th>
                        <th>Actions</th>
                        <th>Reward</th>
                        <th>Success</th>
                        <th># Correct</th>
                    </tr>
                    {rows_html}
                </table>
            </div>
        </body>
        </html>
        """
        
        with open(path, 'w') as f:
            f.write(html)
    
    def _create_epoch_html(self, epoch: str, epoch_data: List[dict], path: str):
        """Create HTML table for a specific epoch (like W&B epoch_tables)"""
        rows_html = ""
        for row in epoch_data:
            success = row["success"]
            success_text = "True" if success else "False"
            success_color = "#00ff88" if success else "#ff4757"
            
            rows_html += f"""
            <tr>
                <td>{row['episode']}</td>
                <td class="input-text" title="{row['input_text']}">{row['input_text']}</td>
                <td class="actions">{row['actions']}</td>
                <td>{row['total_reward']:.2f}</td>
                <td style="color: {success_color}; font-weight: bold;">{success_text}</td>
                <td>{row['num_correct_actions']}</td>
            </tr>
            """
        
        avg_reward = np.mean([r['total_reward'] for r in epoch_data])
        success_rate = np.mean([r['success'] for r in epoch_data])
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{epoch} Rollouts</title>
            <style>
                body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #1a1a2e; color: #eee; padding: 20px; margin: 0; }}
                h1 {{ color: #e94560; }}
                .stats {{ background: #16213e; padding: 15px; border-radius: 8px; margin-bottom: 20px; display: flex; gap: 30px; }}
                .stat {{ text-align: center; }}
                .stat-value {{ font-size: 20px; font-weight: bold; color: #00ff88; }}
                .stat-label {{ font-size: 12px; color: #888; }}
                table {{ width: 100%; border-collapse: collapse; background: #16213e; border-radius: 8px; overflow: hidden; }}
                th {{ background: #0f3460; padding: 12px 8px; text-align: left; }}
                td {{ padding: 10px 8px; border-bottom: 1px solid #333; }}
                tr:hover {{ background: #1a3a5c; }}
                .input-text {{ max-width: 180px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
                .actions {{ font-family: monospace; font-size: 11px; }}
            </style>
        </head>
        <body>
            <h1>📁 {epoch.replace('_', ' ').title()}</h1>
            
            <div class="stats">
                <div class="stat">
                    <div class="stat-value">{len(epoch_data)}</div>
                    <div class="stat-label">Episodes</div>
                </div>
                <div class="stat">
                    <div class="stat-value">{avg_reward:.2f}</div>
                    <div class="stat-label">Avg Reward</div>
                </div>
                <div class="stat">
                    <div class="stat-value">{100 * success_rate:.1f}%</div>
                    <div class="stat-label">Success Rate</div>
                </div>
            </div>
            
            <table>
                <tr>
                    <th>Episode</th>
                    <th>Input</th>
                    <th>Actions</th>
                    <th>Reward</th>
                    <th>Success</th>
                    <th># Correct</th>
                </tr>
                {rows_html}
            </table>
        </body>
        </html>
        """
        
        with open(path, 'w') as f:
            f.write(html)
    
    def _create_epoch_comparison_html(self, path: str):
        """Create epoch comparison visualization (like W&B epoch_comparison)"""
        epochs_html = ""
        
        for epoch in sorted(self.epoch_data.keys()):
            epoch_rollouts = self.epoch_data[epoch]
            rewards = [r["total_reward"] for r in epoch_rollouts]
            successes = [r["success"] for r in epoch_rollouts]
            
            avg_reward = np.mean(rewards)
            success_rate = np.mean(successes) * 100
            
            # Color based on performance
            if success_rate > 50:
                perf_color = "#00ff88"
            elif success_rate > 20:
                perf_color = "#ffa502"
            else:
                perf_color = "#ff4757"
            
            # Mini rollout cards
            cards_html = ""
            for rollout in epoch_rollouts[:5]:
                actions_short = "→".join([a[:3] for a in rollout["actions"].split(" → ")])
                bg = "#0f3460" if rollout["success"] else "#4a1942"
                cards_html += f"""
                <div style="background: {bg}; padding: 8px 12px; border-radius: 5px; font-size: 11px; display: inline-block; margin: 3px;">
                    <div style="color: #fff;">{actions_short}</div>
                    <div style="color: #888;">{rollout['total_reward']:+.1f}</div>
                </div>
                """
            
            if len(epoch_rollouts) > 5:
                cards_html += f"""
                <div style="background: #333; padding: 8px 12px; border-radius: 5px; font-size: 11px; display: inline-block; margin: 3px; color: #888;">
                    +{len(epoch_rollouts) - 5} more
                </div>
                """
            
            epoch_num = epoch.split("_")[1]
            start_ep = int(epoch_num) * self.epoch_size
            end_ep = start_ep + len(epoch_rollouts) - 1
            
            epochs_html += f"""
            <div style="background: #16213e; padding: 15px; border-radius: 8px; margin-bottom: 15px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                    <h3 style="margin: 0; color: #fff;">{epoch.replace('_', ' ').title()} (Episodes {start_ep}-{end_ep})</h3>
                    <div style="text-align: right;">
                        <span style="color: {perf_color}; font-weight: bold;">{success_rate:.0f}% Success</span>
                        <span style="color: #aaa; margin-left: 10px;">Avg Reward: {avg_reward:.2f}</span>
                    </div>
                </div>
                <div>{cards_html}</div>
            </div>
            """
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Epoch Comparison</title>
            <style>
                body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #1a1a2e; color: #eee; padding: 20px; margin: 0; }}
                h1 {{ color: #e94560; border-bottom: 2px solid #e94560; padding-bottom: 10px; }}
            </style>
        </head>
        <body>
            <h1>📈 Rollout Evolution Across Epochs</h1>
            {epochs_html}
        </body>
        </html>
        """
        
        with open(path, 'w') as f:
            f.write(html)
        
    def log_rollout_table(self, rollouts: List[Rollout], name: str = "rollout_summary"):
        """Legacy method - Log rollouts as a table"""
        table_data = []
        for i, rollout in enumerate(rollouts):
            table_data.append({
                "episode": i,
                "input": rollout.input_text,
                "reward": rollout.total_reward,
                "success": rollout.success,
                "actions": " -> ".join([s.action_type for s in rollout.steps])
            })
            
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.json',
            delete=False,
            prefix=f'{name}_'
        ) as f:
            json.dump(table_data, f, indent=2)
            temp_path = f.name
            
        mlflow.log_artifact(temp_path, artifact_path="tables")
        os.unlink(temp_path)
        
    def log_model(self, agent: RLAgent, artifact_path: str = "model"):
        """Log PyTorch model"""
        mlflow.pytorch.log_model(agent.policy, artifact_path)
        
    def log_figure(self, fig, name: str):
        """Log a matplotlib figure"""
        mlflow.log_figure(fig, name)


def train_with_mlflow(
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
    Train agent with MLflow tracking
    
    Returns average reward for Optuna optimization
    """
    # Initialize tracker
    tracker = MLflowTracker()
    tracker.start_run(
        run_name=run_name, 
        tags={"framework": "mlflow", "task": "text-to-action"},
        epoch_size=epoch_size
    )
    
    # Initialize environment and agent
    env = TextToActionEnv(max_steps=5, noise_level=0.1)
    
    obs_dim = 5 + len(env.ACTION_TYPES)  # max_steps + num_actions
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
    
    # Log hyperparameters
    tracker.log_hyperparams(agent.hyperparams)
    tracker.log_hyperparams({"num_episodes": num_episodes, "epoch_size": epoch_size})
    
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
        
        # Log rollout
        if log_rollouts:
            tracker.log_rollout(rollout, episode)
        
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
            epoch = tracker._get_epoch(episode)
            tracker.log_epoch_summary(epoch)
            
            recent_rewards = all_rewards[-epoch_size:]
            tracker.log_metrics({
                "avg_reward_epoch": np.mean(recent_rewards),
                "success_rate_epoch": np.mean([r.success for r in all_rollouts[-epoch_size:]])
            }, step=episode)
    
    # Log final model
    tracker.log_model(agent)
    
    # Log final metrics
    final_metrics = {
        "final_avg_reward": np.mean(all_rewards[-10:]),
        "final_success_rate": np.mean([r.success for r in all_rollouts[-10:]]),
        "total_episodes": num_episodes
    }
    tracker.log_metrics(final_metrics)
    
    tracker.end_run()
    
    return np.mean(all_rewards[-10:])


def optuna_objective_mlflow(trial: optuna.Trial) -> float:
    """Optuna objective function with MLflow tracking"""
    
    # Sample hyperparameters
    hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
    num_layers = trial.suggest_int("num_layers", 1, 3)
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    gamma = trial.suggest_float("gamma", 0.9, 0.999)
    entropy_coef = trial.suggest_float("entropy_coef", 0.001, 0.1, log=True)
    dropout = trial.suggest_float("dropout", 0.0, 0.3)
    
    # Train and return reward
    avg_reward = train_with_mlflow(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        learning_rate=learning_rate,
        gamma=gamma,
        entropy_coef=entropy_coef,
        dropout=dropout,
        num_episodes=30,  # Fewer episodes for optimization
        run_name=f"optuna_trial_{trial.number}",
        log_rollouts=False  # Skip rollout logging during optimization for speed
    )
    
    return avg_reward


def run_optuna_with_mlflow(n_trials: int = 10) -> optuna.Study:
    """Run Optuna hyperparameter optimization with MLflow tracking"""
    
    # Create Optuna study
    study = optuna.create_study(
        direction="maximize",
        study_name="mlflow_hparam_search"
    )
    
    # MLflow callback for Optuna
    def mlflow_callback(study, trial):
        """Log trial results to a summary MLflow run"""
        pass  # Individual trials are logged in objective function
    
    # Run optimization
    study.optimize(
        optuna_objective_mlflow,
        n_trials=n_trials,
        callbacks=[mlflow_callback],
        show_progress_bar=True
    )
    
    # Log best trial to MLflow
    tracker = MLflowTracker()
    tracker.start_run(run_name="optuna_best_trial", tags={"type": "best_hparams"})
    tracker.log_hyperparams(study.best_params)
    tracker.log_metrics({"best_reward": study.best_value})
    tracker.end_run()
    
    print(f"\nBest trial:")
    print(f"  Value: {study.best_value:.4f}")
    print(f"  Params: {study.best_params}")
    
    return study


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="MLflow experiment tracking demo")
    parser.add_argument("--mode", choices=["train", "optuna"], default="train")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--epoch-size", type=int, default=10, help="Episodes per epoch")
    args = parser.parse_args()
    
    if args.mode == "train":
        print("Running single training run with MLflow tracking...")
        reward = train_with_mlflow(
            num_episodes=args.episodes, 
            run_name="demo_run_with_rollouts",
            epoch_size=args.epoch_size
        )
        print(f"Final average reward: {reward:.4f}")
    else:
        print("Running Optuna hyperparameter optimization with MLflow...")
        study = run_optuna_with_mlflow(n_trials=args.trials)
