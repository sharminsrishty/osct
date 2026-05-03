"""
Randomization Test for RL Environment
Tests the randomization of the RL environment and saves results to JSON
for research paper comparison and analysis
"""

import sys
import os
import json
from pathlib import Path
import numpy as np
from datetime import datetime
from collections import Counter
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from rl_environment import ToMStoryEnv


def test_randomization(num_episodes=20, config_path=None):
    """
    Test RL environment randomization across multiple episodes
    
    Args:
        num_episodes: Number of episodes to run for testing
        config_path: Path to configuration file
    
    Returns:
        Dictionary with comprehensive randomization metrics
    """
    # Resolve config path to absolute path if not provided
    if config_path is None:
        repo_root = Path(__file__).parent.parent
        config_path = str(repo_root / "config" / "pipeline_config.yaml")
    
    print("="*70)
    print("RL ENVIRONMENT RANDOMIZATION TEST")
    print("="*70)
    print(f"Running {num_episodes} episodes to analyze randomization...\n")
    print(f"Using config: {config_path}\n")
    
    # Create environment
    env = ToMStoryEnv(config_path=config_path)
    
    # Collect data from episodes
    episodes_data = []
    all_people = []
    all_contexts = []
    all_actions = []
    all_story_lengths = []
    all_stories = []
    
    for episode in range(num_episodes):
        print(f"Episode {episode + 1}/{num_episodes}...", end='\r')
        
        # Reset environment
        state, info = env.reset()
        
        # Collect initial state info
        initial_people = env.current_people.copy()
        all_people.extend(initial_people)
        
        # Run episode with random actions
        episode_actions = []
        step_count = 0
        terminated = False
        
        while not terminated and step_count < 15:
            action = env.action_space.sample()
            episode_actions.append(int(action))
            all_actions.append(int(action))
            
            state, reward, terminated, truncated, info = env.step(action)
            step_count += 1
            
            if terminated or truncated:
                break
        
        # Get final story
        story = env.get_story()
        all_stories.append(tuple(story))
        story_length = len(story)
        all_story_lengths.append(story_length)
        
        # Store episode data
        episode_data = {
            'episode_id': episode + 1,
            'initial_people': initial_people,
            'num_people': len(initial_people),
            'actions_taken': episode_actions,
            'num_actions': len(episode_actions),
            'story_length': story_length,
            'story_preview': story[:3] if story else []
        }
        episodes_data.append(episode_data)
    
    print(f"\nCompleted {num_episodes} episodes.                    ")
    
    # Analyze randomization
    print("\nAnalyzing randomization metrics...")
    
    # 1. Character diversity
    unique_people = len(set(all_people))
    people_counter = Counter(all_people)
    most_common_person = people_counter.most_common(1)[0] if people_counter else ("None", 0)
    
    # 2. Action diversity
    action_counter = Counter(all_actions)
    action_distribution = {int(k): v for k, v in sorted(action_counter.items())}
    unique_actions_used = len(action_counter)
    
    # 3. Story diversity
    unique_stories = len(set(all_stories))
    story_uniqueness_rate = unique_stories / num_episodes
    
    # 4. Story length statistics
    story_length_stats = {
        'min': int(np.min(all_story_lengths)),
        'max': int(np.max(all_story_lengths)),
        'mean': float(np.mean(all_story_lengths)),
        'std': float(np.std(all_story_lengths)),
        'median': float(np.median(all_story_lengths))
    }
    
    # 5. People per episode statistics
    people_counts = [ep['num_people'] for ep in episodes_data]
    people_stats = {
        'min': int(np.min(people_counts)),
        'max': int(np.max(people_counts)),
        'mean': float(np.mean(people_counts)),
        'std': float(np.std(people_counts))
    }
    
    # Compile results
    results = {
        'metadata': {
            'test_date': datetime.now().isoformat(),
            'num_episodes': num_episodes,
            'config_path': config_path,
            'environment': 'ToMStoryEnv',
            'action_space_size': env.action_space.n,
            'observation_space_size': env.observation_space.shape[0]
        },
        'randomization_metrics': {
            'character_diversity': {
                'total_characters_sampled': len(all_people),
                'unique_characters': unique_people,
                'uniqueness_rate': unique_people / len(all_people) if all_people else 0,
                'most_common_character': most_common_person[0],
                'most_common_frequency': most_common_person[1]
            },
            'action_diversity': {
                'total_actions_taken': len(all_actions),
                'unique_actions_used': unique_actions_used,
                'action_space_coverage': unique_actions_used / env.action_space.n,
                'action_distribution': action_distribution
            },
            'story_diversity': {
                'total_stories': num_episodes,
                'unique_stories': unique_stories,
                'uniqueness_rate': story_uniqueness_rate,
                'duplicate_stories': num_episodes - unique_stories
            },
            'story_length_variation': story_length_stats,
            'people_per_episode_variation': people_stats
        },
        'episodes': episodes_data,
        'summary': {
            'randomization_verdict': 'PASS' if story_uniqueness_rate > 0.8 else 'PARTIAL' if story_uniqueness_rate > 0.5 else 'FAIL',
            'story_uniqueness_percentage': f"{story_uniqueness_rate * 100:.1f}%",
            'action_coverage_percentage': f"{(unique_actions_used / env.action_space.n) * 100:.1f}%",
            'character_diversity_score': f"{(unique_people / len(all_people) * 100):.1f}%" if all_people else "0%"
        }
    }
    
    return results


def print_summary(results):
    """Print a human-readable summary of the results"""
    print("\n" + "="*70)
    print("RANDOMIZATION TEST SUMMARY")
    print("="*70)
    
    metrics = results['randomization_metrics']
    summary = results['summary']
    
    print(f"\n1. Story Diversity:")
    print(f"   Unique stories: {metrics['story_diversity']['unique_stories']}/{metrics['story_diversity']['total_stories']}")
    print(f"   Uniqueness rate: {summary['story_uniqueness_percentage']}")
    
    print(f"\n2. Character Diversity:")
    print(f"   Unique characters: {metrics['character_diversity']['unique_characters']}")
    print(f"   Diversity score: {summary['character_diversity_score']}")
    
    print(f"\n3. Action Coverage:")
    print(f"   Actions used: {metrics['action_diversity']['unique_actions_used']}/15")
    print(f"   Coverage: {summary['action_coverage_percentage']}")
    
    print(f"\n4. Story Length Variation:")
    stats = metrics['story_length_variation']
    print(f"   Range: {stats['min']} - {stats['max']}")
    print(f"   Mean: {stats['mean']:.1f} ± {stats['std']:.1f}")
    
    print(f"\n5. Overall Verdict: {summary['randomization_verdict']}")
    
    print("\n" + "="*70)


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


def save_results(results, output_path):
    """Save results to JSON file"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)
    
    print(f"\n[SAVED] Full results saved to: {output_path}")


def save_summary_results(results, output_path):
    """
    Save a simplified summary version (without per-episode details)
    Perfect for research papers and citations
    """
    # Create summary-only version
    summary_results = {
        'metadata': results['metadata'],
        'randomization_metrics': results['randomization_metrics'],
        'summary': results['summary']
    }
    
    # Generate summary output path
    base_path = output_path.replace('.json', '_summary.json')
    os.makedirs(os.path.dirname(base_path), exist_ok=True)
    
    with open(base_path, 'w') as f:
        json.dump(summary_results, f, indent=2, cls=NumpyEncoder)
    
    print(f"[SAVED] Summary results saved to: {base_path}")
    print(f"        (Simplified version for research paper - excludes per-episode data)")


def generate_visualizations(results, output_dir):
    """
    Generate graphs for research paper
    Creates 2 key visualizations to demonstrate randomization
    """
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)
    
    # Set publication style
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['font.size'] = 10
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Graph 1: Story Diversity Pie Chart
    print("\n[1/2] Generating story diversity chart...")
    story_div = results['randomization_metrics']['story_diversity']
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sizes = [story_div['unique_stories'], story_div['duplicate_stories']]
    labels = [f"Unique Stories\n({story_div['unique_stories']})", 
              f"Duplicate Stories\n({story_div['duplicate_stories']})"]
    colors = ['#2ecc71', '#e74c3c']
    explode = (0.1, 0)
    
    ax.pie(sizes, explode=explode, labels=labels, colors=colors, 
           autopct='%1.1f%%', shadow=True, startangle=90,
           textprops={'fontsize': 12, 'weight': 'bold'})
    ax.set_title('Story Diversity: Uniqueness Analysis\n', 
                 fontsize=14, weight='bold', pad=20)
    
    graph1_path = output_path / 'story_diversity.png'
    plt.tight_layout()
    plt.savefig(graph1_path, bbox_inches='tight')
    plt.close()
    print(f"      Saved: {graph1_path}")
    
    # Graph 2: Action Distribution Bar Chart
    print("[2/2] Generating action distribution chart...")
    action_dist = results['randomization_metrics']['action_diversity']['action_distribution']
    
    # Get the intended size of action space from metadata
    action_space_size = results['metadata'].get('action_space_size', 15)
    actions = list(range(action_space_size))
    
    # Use .get() to handle cases where an action wasn't taken (freq = 0)
    # Ensure key is cast to the type actually present in action_dist (the script uses int keys)
    counts = []
    for i in actions:
        # Check both string and int keys to be safe with JSON serialization quirks
        val = action_dist.get(i)
        if val is None:
            val = action_dist.get(str(i), 0)
        counts.append(val)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(actions, counts, color='#3498db', edgecolor='black', linewidth=0.7)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontsize=9)
    
    # Add mean reference line
    mean_count = np.mean(counts)
    ax.axhline(y=mean_count, color='red', linestyle='--', 
               label=f'Mean: {mean_count:.1f}', linewidth=2)
    
    ax.set_xlabel('Action Type', fontsize=12, weight='bold')
    ax.set_ylabel('Frequency', fontsize=12, weight='bold')
    ax.set_title('Action Distribution Across Episodes\n(Demonstrates Balanced Exploration)', 
                 fontsize=14, weight='bold', pad=20)
    ax.set_xticks(actions)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    graph2_path = output_path / 'action_distribution.png'
    plt.tight_layout()
    plt.savefig(graph2_path, bbox_inches='tight')
    plt.close()
    print(f"      Saved: {graph2_path}")
    
    print("\n" + "="*70)
    print("VISUALIZATION COMPLETE!")
    print("="*70)
    print("\nGenerated graphs:")
    print(f"  1. {graph1_path}")
    print(f"  2. {graph2_path}")
    print("\nUse these graphs in your research paper to demonstrate")
    print("that the RL environment generates diverse, non-repetitive content.")


if __name__ == "__main__":
    import argparse
    
    # Get repository root
    repo_root = Path(__file__).parent.parent
    
    parser = argparse.ArgumentParser(description="Test RL environment randomization")
    parser.add_argument("--episodes", type=int, default=20,
                        help="Number of episodes to test (default: 20)")
    parser.add_argument("--output", type=str, 
                        default=str(repo_root / "models" / "rl" / "randomization" / "rl_randomization_results.json"),
                        help="Output JSON file path")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config file (default: auto-detect from repo root)")
    
    args = parser.parse_args()
    
    # Run test
    results = test_randomization(
        num_episodes=args.episodes,
        config_path=args.config
    )
    
    # Print summary
    print_summary(results)
    
    # Save full results to JSON
    save_results(results, args.output)
    
    # Save simplified summary (for research paper)
    save_summary_results(results, args.output)
    
    # Generate visualizations
    output_dir = os.path.dirname(args.output)
    generate_visualizations(results, output_dir)
    
    print("\n[COMPLETE] Randomization test complete!")
    print(f"Use the *_summary.json file and generated graphs in your research paper.")

