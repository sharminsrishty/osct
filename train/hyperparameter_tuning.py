"""
Phase 3D: Hyperparameter Tuning for Best RL Model
Uses Optuna to optimize hyperparameters, then trains final model with best params
"""

import os
import sys
import yaml
import json
import argparse
import time
import numpy as np
from pathlib import Path
from datetime import datetime
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from stable_baselines3 import PPO, A2C, DQN
from sb3_contrib import RecurrentPPO, QRDQN
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.evaluation import evaluate_policy

from train.rl_environment import ToMStoryEnv


class HyperparameterTuner:
    """
    Hyperparameter tuning for RL algorithms using Optuna
    """
    
    def __init__(self, config_path="config/pipeline_config.yaml"):
        """Initialize tuner with config"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.config_path = config_path
        self.best_algorithm = self.config.get('hyperparameter_tuning', {}).get('best_algorithm', 'PPO')
        self.n_trials = self.config.get('hyperparameter_tuning', {}).get('n_trials', 50)
        self.n_timesteps = self.config.get('hyperparameter_tuning', {}).get('n_timesteps', 50000)
        self.n_eval_episodes = self.config.get('hyperparameter_tuning', {}).get('n_eval_episodes', 10)
        
        # Algorithm class mapping
        self.algo_classes = {
            'PPO': PPO,
            'A2C': A2C,
            'DQN': DQN,
            'RecurrentPPO': RecurrentPPO,
            'QRDQN': QRDQN
        }
        
        print(f"🎯 Hyperparameter Tuning for: {self.best_algorithm}")
        print(f"📊 Number of trials: {self.n_trials}")
        print(f"⏱️  Timesteps per trial: {self.n_timesteps}")
    
    def sample_ppo_params(self, trial):
        """Sample PPO hyperparameters"""
        return {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'n_steps': trial.suggest_categorical('n_steps', [512, 1024, 2048, 4096]),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128, 256]),
            'n_epochs': trial.suggest_int('n_epochs', 3, 30),
            'gamma': trial.suggest_float('gamma', 0.9, 0.9999, log=True),
            'gae_lambda': trial.suggest_float('gae_lambda', 0.8, 0.99),
            'clip_range': trial.suggest_float('clip_range', 0.1, 0.4),
            'ent_coef': trial.suggest_float('ent_coef', 1e-8, 0.1, log=True),
            'vf_coef': trial.suggest_float('vf_coef', 0.1, 1.0),
            'max_grad_norm': trial.suggest_float('max_grad_norm', 0.3, 5.0),
        }
    
    def sample_a2c_params(self, trial):
        """Sample A2C hyperparameters"""
        return {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'n_steps': trial.suggest_categorical('n_steps', [5, 8, 16, 32]),
            'gamma': trial.suggest_float('gamma', 0.9, 0.9999, log=True),
            'gae_lambda': trial.suggest_float('gae_lambda', 0.8, 1.0),
            'ent_coef': trial.suggest_float('ent_coef', 1e-8, 0.1, log=True),
            'vf_coef': trial.suggest_float('vf_coef', 0.1, 1.0),
            'max_grad_norm': trial.suggest_float('max_grad_norm', 0.3, 5.0),
            'use_rms_prop': trial.suggest_categorical('use_rms_prop', [True, False]),
        }
    
    def sample_dqn_params(self, trial):
        """Sample DQN hyperparameters"""
        return {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'buffer_size': trial.suggest_categorical('buffer_size', [10000, 50000, 100000]),
            'learning_starts': trial.suggest_int('learning_starts', 500, 5000),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128, 256]),
            'tau': trial.suggest_float('tau', 0.001, 1.0, log=True),
            'gamma': trial.suggest_float('gamma', 0.9, 0.9999, log=True),
            'train_freq': trial.suggest_categorical('train_freq', [1, 4, 8, 16]),
            'gradient_steps': trial.suggest_int('gradient_steps', 1, 8),
            'target_update_interval': trial.suggest_categorical('target_update_interval', [500, 1000, 2000, 5000]),
            'exploration_fraction': trial.suggest_float('exploration_fraction', 0.1, 0.5),
            'exploration_initial_eps': 1.0,
            'exploration_final_eps': trial.suggest_float('exploration_final_eps', 0.01, 0.2),
        }
    
    def sample_recurrent_ppo_params(self, trial):
        """Sample RecurrentPPO hyperparameters"""
        return {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'n_steps': trial.suggest_categorical('n_steps', [512, 1024, 2048]),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]),
            'n_epochs': trial.suggest_int('n_epochs', 3, 30),
            'gamma': trial.suggest_float('gamma', 0.9, 0.9999, log=True),
            'gae_lambda': trial.suggest_float('gae_lambda', 0.8, 0.99),
            'clip_range': trial.suggest_float('clip_range', 0.1, 0.4),
            'ent_coef': trial.suggest_float('ent_coef', 1e-8, 0.1, log=True),
            'vf_coef': trial.suggest_float('vf_coef', 0.1, 1.0),
            'max_grad_norm': trial.suggest_float('max_grad_norm', 0.3, 5.0),
        }
    
    def sample_qrdqn_params(self, trial):
        """Sample QRDQN hyperparameters"""
        return {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'buffer_size': trial.suggest_categorical('buffer_size', [10000, 50000, 100000]),
            'learning_starts': trial.suggest_int('learning_starts', 500, 5000),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128, 256]),
            'tau': trial.suggest_float('tau', 0.001, 1.0, log=True),
            'gamma': trial.suggest_float('gamma', 0.9, 0.9999, log=True),
            'train_freq': trial.suggest_categorical('train_freq', [1, 4, 8, 16]),
            'gradient_steps': trial.suggest_int('gradient_steps', 1, 8),
            'target_update_interval': trial.suggest_categorical('target_update_interval', [500, 1000, 2000]),
            'exploration_fraction': trial.suggest_float('exploration_fraction', 0.1, 0.5),
            'exploration_final_eps': trial.suggest_float('exploration_final_eps', 0.01, 0.2),
        }
    
    def sample_hyperparameters(self, trial):
        """Sample hyperparameters based on algorithm"""
        samplers = {
            'PPO': self.sample_ppo_params,
            'A2C': self.sample_a2c_params,
            'DQN': self.sample_dqn_params,
            'RecurrentPPO': self.sample_recurrent_ppo_params,
            'QRDQN': self.sample_qrdqn_params,
        }
        
        if self.best_algorithm not in samplers:
            raise ValueError(f"Unknown algorithm: {self.best_algorithm}")
        
        return samplers[self.best_algorithm](trial)
    
    def make_env(self, rank=0):
        """Create environment"""
        def _init():
            env = ToMStoryEnv(surrogate_model=None, config_path=self.config_path)
            return env
        return _init
    
    def objective(self, trial):
        """
        Optuna objective function
        Returns: mean reward (to be maximized)
        """
        try:
            # Sample hyperparameters
            hyperparams = self.sample_hyperparameters(trial)
            
            # Create environment
            env = DummyVecEnv([self.make_env(0)])
            
            # Use VecNormalize for PPO, A2C, RecurrentPPO
            use_vec_normalize = self.best_algorithm in ['PPO', 'A2C', 'RecurrentPPO']
            if use_vec_normalize:
                env = VecNormalize(env, norm_obs=True, norm_reward=True)
            
            # Get algorithm class
            model_class = self.algo_classes[self.best_algorithm]
            
            # Create model
            device = self.config.get('hardware', {}).get('device', 'auto')
            model = model_class(
                "MlpPolicy",
                env,
                **hyperparams,
                device=device,
                verbose=0
            )
            
            # Train
            model.learn(total_timesteps=self.n_timesteps)
            
            # Evaluate
            eval_env = DummyVecEnv([self.make_env(0)])
            if use_vec_normalize:
                eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=True, training=False)
            
            mean_reward, std_reward = evaluate_policy(
                model, eval_env, n_eval_episodes=self.n_eval_episodes, deterministic=True
            )
            
            # Clean up
            env.close()
            eval_env.close()
            
            # Report intermediate value for pruning
            trial.report(mean_reward, step=self.n_timesteps)
            
            # Check if trial should be pruned
            if trial.should_prune():
                raise optuna.TrialPruned()
            
            return mean_reward
            
        except Exception as e:
            print(f"Trial {trial.number} failed: {e}")
            return -np.inf
    
    def run_tuning(self):
        """Run hyperparameter tuning"""
        print("\n" + "="*70)
        print(f"STARTING HYPERPARAMETER TUNING: {self.best_algorithm}")
        print("="*70)
        
        # Create study
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=42),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=self.n_timesteps // 3)
        )
        
        # Run optimization
        study.optimize(self.objective, n_trials=self.n_trials, show_progress_bar=True)
        
        # Get best results
        best_params = study.best_params
        best_value = study.best_value
        
        print("\n" + "="*70)
        print("TUNING COMPLETE!")
        print("="*70)
        print(f"\n🏆 Best mean reward: {best_value:.3f}")
        print(f"\n📋 Best hyperparameters:")
        for key, value in best_params.items():
            print(f"   {key}: {value}")
        
        # Save results
        self.save_results(study, best_params, best_value)
        
        # Generate visualizations
        self.generate_visualizations(study)
        
        return study, best_params, best_value
    
    def save_results(self, study, best_params, best_value):
        """Save tuning results to JSON"""
        output_dir = f"models/rl/{self.best_algorithm}/hyperparameter_tuning"
        os.makedirs(output_dir, exist_ok=True)
        
        # Prepare results
        results = {
            'metadata': {
                'algorithm': self.best_algorithm,
                'tuning_date': datetime.now().isoformat(),
                'n_trials': self.n_trials,
                'n_timesteps_per_trial': self.n_timesteps,
                'n_eval_episodes': self.n_eval_episodes
            },
            'best_hyperparameters': best_params,
            'best_mean_reward': float(best_value),
            'all_trials': []
        }
        
        # Add all trial results
        for trial in study.trials:
            trial_data = {
                'trial_number': trial.number,
                'params': trial.params,
                'value': trial.value if trial.value is not None else None,
                'state': str(trial.state)
            }
            results['all_trials'].append(trial_data)
        
        # Save to JSON
        json_path = os.path.join(output_dir, 'tuning_results.json')
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n💾 Results saved to: {json_path}")
        
        # Save best params to separate file for easy loading
        best_params_path = os.path.join(output_dir, 'best_hyperparameters.json')
        with open(best_params_path, 'w') as f:
            json.dump(best_params, f, indent=2)
        
        print(f"💾 Best hyperparameters saved to: {best_params_path}")
    
    def generate_visualizations(self, study):
        """Generate visualization plots"""
        output_dir = f"models/rl/{self.best_algorithm}/hyperparameter_tuning"
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            # 1. Optimization History
            fig1 = optuna.visualization.matplotlib.plot_optimization_history(study)
            fig1.figure.savefig(os.path.join(output_dir, 'optimization_history.png'), dpi=300, bbox_inches='tight')
            print(f"📊 Optimization history saved")
            
            # 2. Parameter Importances
            try:
                fig2 = optuna.visualization.matplotlib.plot_param_importances(study)
                fig2.figure.savefig(os.path.join(output_dir, 'param_importances.png'), dpi=300, bbox_inches='tight')
                print(f"📊 Parameter importances saved")
            except:
                print(f"⚠️  Could not generate parameter importances (needs multiple trials)")
            
            # 3. Parallel Coordinate Plot
            try:
                fig3 = optuna.visualization.matplotlib.plot_parallel_coordinate(study)
                fig3.figure.savefig(os.path.join(output_dir, 'parallel_coordinate.png'), dpi=300, bbox_inches='tight')
                print(f"📊 Parallel coordinate plot saved")
            except:
                print(f"⚠️  Could not generate parallel coordinate plot")
            
            # 4. Slice Plot
            try:
                fig4 = optuna.visualization.matplotlib.plot_slice(study)
                fig4.figure.savefig(os.path.join(output_dir, 'slice_plot.png'), dpi=300, bbox_inches='tight')
                print(f"📊 Slice plot saved")
            except:
                print(f"⚠️  Could not generate slice plot")
            
            plt.close('all')
            
        except Exception as e:
            print(f"⚠️  Visualization generation failed: {e}")


def train_final_model(config_path, algorithm, best_params):
    """
    Train final model with optimized hyperparameters
    """
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    total_timesteps = config['rl_generation'].get('total_timesteps', 200000)
    
    print("\n" + "="*70)
    print(f"TRAINING FINAL MODEL: {algorithm}")
    print("="*70)
    print(f"Total timesteps: {total_timesteps:,}")
    
    print("\n📋 Using optimized hyperparameters:")
    for key, value in best_params.items():
        print(f"   {key}: {value}")
    
    # Algorithm class mapping
    algo_classes = {
        'PPO': {'class': PPO, 'use_vec_normalize': True},
        'A2C': {'class': A2C, 'use_vec_normalize': True},
        'DQN': {'class': DQN, 'use_vec_normalize': False},
        'RecurrentPPO': {'class': RecurrentPPO, 'use_vec_normalize': True},
        'QRDQN': {'class': QRDQN, 'use_vec_normalize': False}
    }
    
    algo_config = algo_classes[algorithm]
    model_class = algo_config['class']
    use_vec_normalize = algo_config['use_vec_normalize']
    
    # Create directories
    output_dir = f"models/rl/{algorithm}/optimized"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/logs", exist_ok=True)
    os.makedirs(f"{output_dir}/checkpoints", exist_ok=True)
    
    # Create environment
    def make_env():
        def _init():
            return ToMStoryEnv(surrogate_model=None, config_path=config_path)
        return _init
    
    print(f"\n🌍 Creating environment...")
    env = DummyVecEnv([make_env()])
    if use_vec_normalize:
        env = VecNormalize(env, norm_obs=True, norm_reward=True)
    
    # Create evaluation environment
    eval_env = DummyVecEnv([make_env()])
    if use_vec_normalize:
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=True, training=False)
    
    # Create model with best hyperparameters
    device = config.get('hardware', {}).get('device', 'auto')
    print(f"🖥️  Device: {device}")
    
    model = model_class(
        "MlpPolicy",
        env,
        **best_params,
        device=device,
        verbose=1,
        tensorboard_log=f"./{output_dir}/logs/"
    )
    
    # Setup callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=output_dir,
        log_path=f"{output_dir}/logs",
        eval_freq=10000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
        verbose=1
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path=f"{output_dir}/checkpoints",
        name_prefix=f"{algorithm.lower()}_optimized"
    )
    
    # Train
    print(f"\n🚀 Starting final training with optimized hyperparameters...")
    start_time = time.time()
    
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[eval_callback, checkpoint_callback],
            tb_log_name=f"{algorithm.lower()}_optimized_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
    except KeyboardInterrupt:
        print(f"\n⚠️  Training interrupted by user")
    
    training_time = time.time() - start_time
    
    # Save final model
    final_model_path = f"{output_dir}/{algorithm.lower()}_optimized_final.zip"
    model.save(final_model_path)
    if use_vec_normalize:
        env.save(f"{output_dir}/vec_normalize_final.pkl")
    
    print(f"\n💾 Model saved to: {final_model_path}")
    
    # Final evaluation
    print(f"\n📊 Final evaluation...")
    mean_reward, std_reward = evaluate_policy(
        model, eval_env, n_eval_episodes=20, deterministic=True
    )
    
    # Save training summary
    summary = {
        'algorithm': algorithm,
        'training_date': datetime.now().isoformat(),
        'total_timesteps': total_timesteps,
        'training_time_seconds': training_time,
        'training_time_formatted': format_duration(training_time),
        'hyperparameters': best_params,
        'final_evaluation': {
            'mean_reward': float(mean_reward),
            'std_reward': float(std_reward),
            'n_eval_episodes': 20
        },
        'model_path': final_model_path
    }
    
    summary_path = f"{output_dir}/training_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"💾 Training summary saved to: {summary_path}")
    
    # Print results
    print("\n" + "="*70)
    print("✅ FINAL TRAINING COMPLETE!")
    print("="*70)
    print(f"Training time: {format_duration(training_time)}")
    print(f"Final mean reward: {mean_reward:.3f} ± {std_reward:.3f}")
    print(f"Model saved to: {final_model_path}")
    print("="*70)
    
    return model, mean_reward, std_reward


def format_duration(seconds):
    """Format duration in human-readable format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Hyperparameter tuning and final training for best RL model")
    parser.add_argument("--config", type=str, default="config/pipeline_config.yaml",
                        help="Path to pipeline config file")
    parser.add_argument("--skip-tuning", action="store_true",
                        help="Skip tuning and only train with existing best hyperparameters")
    parser.add_argument("--skip-training", action="store_true",
                        help="Only run tuning, skip final training")
    
    args = parser.parse_args()
    
    # Load config to get algorithm
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    algorithm = config.get('hyperparameter_tuning', {}).get('best_algorithm', 'PPO')
    
    best_params = None
    
    # Step 1: Hyperparameter Tuning
    if not args.skip_tuning:
        tuner = HyperparameterTuner(config_path=args.config)
        study, best_params, best_value = tuner.run_tuning()
    else:
        print("\n⏭️  Skipping hyperparameter tuning...")
        # Load existing best hyperparameters
        best_params_path = f"models/rl/{algorithm}/hyperparameter_tuning/best_hyperparameters.json"
        if not os.path.exists(best_params_path):
            print(f"❌ Error: Best hyperparameters not found at {best_params_path}")
            print("   Please run tuning first (remove --skip-tuning flag)")
            return
        
        with open(best_params_path, 'r') as f:
            best_params = json.load(f)
        print(f"✅ Loaded best hyperparameters from: {best_params_path}")
    
    # Step 2: Final Training
    if not args.skip_training:
        input("\n⏸️  Press ENTER to continue with final training, or Ctrl+C to stop...")
        train_final_model(args.config, algorithm, best_params)
    else:
        print("\n⏭️  Skipping final training...")
    
    print("\n" + "="*70)
    print("✅ ALL COMPLETE!")
    print("="*70)
    print(f"\nNext steps:")
    print(f"1. Review results in: models/rl/{algorithm}/")
    print(f"2. Use optimized model for story generation (Step 4)")
    print("="*70)


if __name__ == "__main__":
    main()
