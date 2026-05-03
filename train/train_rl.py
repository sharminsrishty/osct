"""
Phase 3C: Multi-Algorithm RL Training Script
Train PPO, A2C, DQN, and RecurrentPPO agents to generate hard ToM stories
All algorithms run together and results are saved to JSON for comparison
"""

import os
import sys
import yaml
import argparse
import json
import time
from pathlib import Path
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import torch
import gc
# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from surrogate.inference import ToMInference
from stable_baselines3 import PPO, A2C, DQN
from sb3_contrib import RecurrentPPO, QRDQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.evaluation import evaluate_policy
import gymnasium as gym
from gymnasium import spaces

from train.rl_environment import ToMStoryEnv


def make_env(config_path, rank=0, algo_name="ppo"):
    """Create and wrap the environment"""
    def _init():
        env = ToMStoryEnv(surrogate_model=None, config_path=config_path)
        
        # Logs directory for TensorBoard
        os.makedirs(f"models/rl/{algo_name}/logs", exist_ok=True)
        return env
    return _init


def train_single_algorithm(algo_name, model_class, config, config_path, use_vec_normalize=True, policy_name="MlpPolicy"):
    """
    Train a single RL algorithm
    
    Args:
        algo_name: Name of algorithm (PPO, A2C, DQN, SAC)
        model_class: Stable-Baselines3 model class
        config: Full configuration dictionary
        config_path: Path to config file
        use_vec_normalize: Whether to use VecNormalize wrapper
        policy_name: Policy class name ("MlpPolicy", "MlpLstmPolicy", etc.)
    
    Returns:
        Dictionary with training results
    """
    print("\n" + "="*70)
    print(f"TRAINING {algo_name}")
    print("="*70)
    
    rl_config = config['rl_generation']
    
    # Get algorithm-specific hyperparameters
    param_key = f"{algo_name.lower()}_params"
    hyperparams = rl_config.get(param_key, {})
    
    # Create directories
    os.makedirs(f"models/rl/{algo_name}/", exist_ok=True)
    os.makedirs(f"models/rl/{algo_name}/logs", exist_ok=True)
    
    # Create environment
    print(f"Creating environment for {algo_name}...")
    env = DummyVecEnv([make_env(config_path, 0, algo_name)])
    if use_vec_normalize:
        env = VecNormalize(env, norm_obs=True, norm_reward=True)
    
    # Create model with dynamic batch sizing for memory safety
    device = config.get('hardware', {}).get('device', 'auto')
    print(f"Device: {device}")
    
    # Try dynamic batch size reduction if OOM occurs
    current_batch_size = hyperparams.get('batch_size', 64)
    model = None
    
    while True:
        try:
            if 'batch_size' in hyperparams:
                hyperparams['batch_size'] = current_batch_size
                print(f"Attempting {algo_name} with batch_size={current_batch_size}...")
                
            model = model_class(
                policy_name,
                env,
                **hyperparams,
                device=device,
                verbose=1,
                tensorboard_log=f"./models/rl/{algo_name}/logs/"
            )
            break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower() and 'batch_size' in hyperparams and current_batch_size > 16:
                current_batch_size //= 2
                print(f"⚠️  {algo_name} OOM during model creation! Retrying with batch_size={current_batch_size}...")
                torch.cuda.empty_cache()
                gc.collect()
            else:
                print(f"❌ Failed to initialize {algo_name}: {e}")
                # Clean up before re-raising or returning
                del env
                torch.cuda.empty_cache()
                gc.collect()
                raise e
    
    # Setup evaluation callback
    eval_env = DummyVecEnv([make_env(config_path, 0, algo_name)])
    if use_vec_normalize:
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=True, training=False)
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"./models/rl/{algo_name}/",
        log_path=None,  # Disabled to keep logs clean
        eval_freq=10000,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        verbose=1
    )
    
    # Train
    print(f"\n🚀 Starting {algo_name} training...")
    start_time = time.time()
    
    try:
        model.learn(
            total_timesteps=rl_config['total_timesteps'],
            callback=eval_callback,
            tb_log_name=f"{algo_name.lower()}_tom_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
    except KeyboardInterrupt:
        print(f"\n⚠️  {algo_name} training interrupted")
    
    training_time = time.time() - start_time
    
    # Save model
    model_path = f"models/rl/{algo_name}/{algo_name.lower()}_tom_agent_final.zip"
    model.save(model_path)
    if use_vec_normalize:
        env.save(f"models/rl/{algo_name}/vec_normalize_final.pkl")
    
    # Evaluate
    print(f"\n📊 Evaluating {algo_name}...")
    eval_env_final = DummyVecEnv([make_env(config_path, 0, algo_name)])
    if use_vec_normalize:
        eval_env_final = VecNormalize(eval_env_final, norm_obs=True, norm_reward=True, training=False)
    
    mean_reward, std_reward = evaluate_policy(
        model, eval_env_final, n_eval_episodes=20, deterministic=True
    )
    
    # Evaluate story quality
    quality_metrics = evaluate_story_quality(model, eval_env_final, n_episodes=50)
    
    print(f"✅ {algo_name} training complete!")
    print(f"   Training time: {format_duration(training_time)}")
    print(f"   Mean reward: {mean_reward:.3f} ± {std_reward:.3f}")
    
    # Explicit Cleanup
    del model
    del env
    del eval_env
    del eval_env_final
    gc.collect()
    torch.cuda.empty_cache()
    print(f"🧹 Cleaned up memory after {algo_name}")
    
    return {
        'algorithm': algo_name,
        'training_time_seconds': training_time,
        'training_time_formatted': format_duration(training_time),
        'total_timesteps': rl_config['total_timesteps'],
        'hyperparameters': hyperparams,
        'evaluation': {
            'mean_reward': float(mean_reward),
            'std_reward': float(std_reward),
            'n_eval_episodes': 20
        },
        'story_quality': quality_metrics,
        'model_path': model_path
    }


def evaluate_story_quality(model, env, n_episodes=50):
    """Evaluate story quality metrics using the surrogate model"""
    print(f"   Evaluating story quality over {n_episodes} episodes...")
    
    hardness_scores = []
    diversity_scores = []
    validity_scores = []
    story_lengths = []
    
    for i in range(n_episodes):
        obs = env.reset()
        done = False
        episode_info = []
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            episode_info.append(info[0] if isinstance(info, list) else info)
        
        final_info = episode_info[-1] if episode_info else {}
        story_lengths.append(final_info.get('story_length', 0))
        
        try:
            story = env.envs[0].get_story()
            story_text = "\n".join(story)
            
            # Use surrogate model if available
            surrogate = env.envs[0].surrogate
            if surrogate and len(story_text.strip()) > 0:
                try:
                    scores = surrogate.predict(story_text)
                    hardness = (
                        scores['osct_detector'] * 0.4 +
                        scores['tom_depth'] * 0.3 +
                        scores['deception'] * 0.15 +
                        scores['social_complexity'] * 0.075 +
                        scores['temporal_complexity'] * 0.075
                    )
                    hardness_scores.append(hardness)
                except:
                    pass
            
            diversity_scores.append(min(len(story) / 15.0, 1.0))
            
            # Check validity
            is_valid = (len(story) >= 8 and len(story) <= 20)
            validity_scores.append(1.0 if is_valid else 0.0)
            
        except Exception as e:
            continue
    
    return {
        'mean_hardness': float(np.mean(hardness_scores)) if hardness_scores else None,
        'std_hardness': float(np.std(hardness_scores)) if hardness_scores else None,
        'mean_diversity': float(np.mean(diversity_scores)) if diversity_scores else None,
        'std_diversity': float(np.std(diversity_scores)) if diversity_scores else None,
        'validity_rate': float(np.mean(validity_scores)) if validity_scores else None,
        'mean_story_length': float(np.mean(story_lengths)) if story_lengths else None,
        'std_story_length': float(np.std(story_lengths)) if story_lengths else None,
        'n_episodes_evaluated': len(story_lengths)
    }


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


def save_comparison_results(results, config):
    """Save comparison results to JSON and generate summary"""
    os.makedirs("models/rl/comparison", exist_ok=True)
    
    # Prepare results dictionary
    output = {
        'metadata': {
            'experiment_date': datetime.now().isoformat(),
            'total_timesteps': config['rl_generation']['total_timesteps']
        },
        'algorithms': {}
    }
    
    for result in results:
        algo_name = result['algorithm']
        output['algorithms'][algo_name] = result
    
    # Save JSON
    json_path = "models/rl/comparison/comparison_results.json"
    with open(json_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n💾 Results saved to: {json_path}")
    
    # Save summary table
    save_summary_table(output)
    
    # Generate plots
    generate_comparison_plots(output)


def save_summary_table(results):
    """Save a human-readable summary table"""
    summary_path = "models/rl/comparison/summary_table.txt"
    
    with open(summary_path, 'w') as f:
        f.write("="*100 + "\n")
        f.write("RL ALGORITHM COMPARISON SUMMARY\n")
        f.write("="*100 + "\n\n")
        
        f.write(f"{'Algorithm':<12} {'Training Time':<15} {'Mean Reward':<15} {'Hardness':<15} {'Validity':<12}\n")
        f.write("-"*100 + "\n")
        
        for algo_name, algo_results in results['algorithms'].items():
            training_time = algo_results.get('training_time_formatted', 'N/A')
            
            if 'evaluation' in algo_results:
                mean_reward = algo_results['evaluation']['mean_reward']
                std_reward = algo_results['evaluation']['std_reward']
                reward_str = f"{mean_reward:>6.3f}±{std_reward:<5.3f}"
            else:
                reward_str = "FAILED".center(15)
                
            quality = algo_results.get('story_quality', {})
            hardness = quality.get('mean_hardness')
            validity = quality.get('validity_rate')
            
            hardness_str = f"{hardness:.3f}" if (hardness is not None) else "N/A"
            validity_str = f"{validity*100:.1f}%" if (validity is not None) else "N/A"
            
            f.write(f"{algo_name:<12} {training_time:<15} {reward_str:<15} {hardness_str:<15} {validity_str:<12}\n")
        
        f.write("\n" + "="*100 + "\n")
    
    print(f"💾 Summary table saved to: {summary_path}")


def generate_comparison_plots(results):
    """Generate comparison visualization plots"""
    try:
        algo_names = []
        mean_rewards = []
        std_rewards = []
        hardness_scores = []
        
        for algo_name, algo_results in results['algorithms'].items():
            if 'evaluation' not in algo_results:
                continue
                
            algo_names.append(algo_name)
            mean_rewards.append(algo_results['evaluation']['mean_reward'])
            std_rewards.append(algo_results['evaluation']['std_reward'])
            
            quality = algo_results.get('story_quality', {})
            hardness = quality.get('mean_hardness', 0)
            hardness_scores.append(hardness if hardness is not None else 0)
        
        # Create plots
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Mean Reward
        axes[0].bar(algo_names, mean_rewards, yerr=std_rewards, capsize=5, alpha=0.7)
        axes[0].set_ylabel('Mean Reward')
        axes[0].set_title('Algorithm Performance Comparison')
        axes[0].grid(axis='y', alpha=0.3)
        
        # Plot 2: Story Hardness
        axes[1].bar(algo_names, hardness_scores, alpha=0.7, color='orange')
        axes[1].set_ylabel('Mean Hardness Score')
        axes[1].set_title('Story Quality Comparison')
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plot_path = "models/rl/comparison/algorithm_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📊 Comparison plots saved to: {plot_path}")
        
    except Exception as e:
        print(f"⚠️  Could not generate plots: {e}")


def train_all_algorithms(config_path="config/pipeline_config.yaml", algorithms=None):
    """
    Train all specified RL algorithms and compare results
    
    Args:
        config_path: Path to pipeline config
        algorithms: List of algorithms to train (default: all)
    """
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Get algorithms from config or use provided list
    if algorithms is not None and len(algorithms) == 1 and algorithms[0].lower() == 'all':
        algorithms = None
        
    if algorithms is None:
        config_algo = config['rl_generation'].get('algorithm', 'all')
        if config_algo == 'all':
            algorithms = ['PPO', 'A2C', 'DQN', 'RecurrentPPO', 'QRDQN']
        elif isinstance(config_algo, list):
            algorithms = config_algo
        else:
            algorithms = [config_algo]  # Single algorithm
    
    print("\n" + "="*70)
    print("MULTI-ALGORITHM RL TRAINING FOR ToM STORY GENERATION")
    print("="*70)
    print(f"Algorithms: {', '.join(algorithms)}")
    print(f"Total timesteps per algorithm: {config['rl_generation']['total_timesteps']:,}")
    print("="*70)
    
    # Algorithm configurations
    algo_configs = {
        'PPO': {'class': PPO, 'use_vec_normalize': True, 'policy': 'MlpPolicy'},
        'A2C': {'class': A2C, 'use_vec_normalize': True, 'policy': 'MlpPolicy'},
        'DQN': {'class': DQN, 'use_vec_normalize': False, 'policy': 'MlpPolicy'},
        'RecurrentPPO': {'class': RecurrentPPO, 'use_vec_normalize': True, 'policy': 'MlpLstmPolicy'},
        'QRDQN': {'class': QRDQN, 'use_vec_normalize': False, 'policy': 'MlpPolicy'}
    }
    
    results = []
    
    # Train each algorithm
    for algo_name in algorithms:
        if algo_name not in algo_configs:
            print(f"⚠️  Unknown algorithm: {algo_name}, skipping...")
            continue
        
        try:
            algo_config = algo_configs[algo_name]
            result = train_single_algorithm(
                algo_name,
                algo_config['class'],
                config,
                config_path,
                use_vec_normalize=algo_config['use_vec_normalize'],
                policy_name=algo_config['policy']
            )
            results.append(result)
        except Exception as e:
            print(f"❌ Error training {algo_name}: {e}")
            results.append({
                'algorithm': algo_name,
                'error': str(e),
                'status': 'failed'
            })
    
    # Save comparison results
    save_comparison_results(results, config)
    
    print("\n" + "="*70)
    print("✅ ALL TRAINING COMPLETE")
    print("="*70)
    print(f"Results saved to: models/rl/comparison/comparison_results.json")
    print("="*70)
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL agents for ToM story generation")
    parser.add_argument("--algorithms", nargs='+', default=None,
                        help="Algorithms to train (default: read from config, or all if 'all')")
    parser.add_argument("--config", type=str, default="config/pipeline_config.yaml",
                        help="Path to pipeline config file")
    
    args = parser.parse_args()
    
    train_all_algorithms(config_path=args.config, algorithms=args.algorithms)
