import os
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datetime import datetime

# ==================================================
# CONFIGURATION
# ==================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLOTS_DIR = os.path.join(BASE_DIR, "models", "llm")
TRAINING_LOGS = os.path.join(PLOTS_DIR, "training_history_v1_std.json")
EVAL_RESULTS = os.path.join(BASE_DIR, "evaluation", "results", "logic_accuracy_comparison.json")

os.makedirs(PLOTS_DIR, exist_ok=True)

# Make sure plotting is set to high DPI for publication
plt.rcParams['figure.dpi'] = 300
plt.style.use('bmh') # Scientific style look

def plot_training_loss():
    """Generates the Level 1 + Level 2 Loss Curve (Proof of Learning)"""
    print("📊 Generating Training Loss Curve...")
    if not os.path.exists(TRAINING_LOGS):
        print(f"⚠️ No training logs found at {TRAINING_LOGS}. Skipping Loss Curve.")
        return

    with open(TRAINING_LOGS) as f:
        logs = json.load(f)
    
    # Filter logs that have 'loss' and separate by level
    # We use global step if available
    losses = [l['loss'] for l in logs if 'loss' in l]
    steps = [l['step'] for l in logs if 'loss' in l]
    levels = [l.get('session_level', 1) for l in logs if 'loss' in l]

    if not losses:
        print("⚠️ No loss values found in the logs.")
        return

    plt.figure(figsize=(10, 5))
    
    # 1. Plot Level 1
    l1_mask = np.array(levels) == 1
    l1_steps = np.array(steps)[l1_mask]
    l1_losses = np.array(losses)[l1_mask]
    if len(l1_losses) > 0:
        plt.plot(l1_steps, l1_losses, color="#1f77b4", linewidth=2, label="Phase 1: Foundation (Orders 1-2)")
        # Smooth line
        df = pd.Series(l1_losses).rolling(window=10).mean()
        plt.plot(l1_steps, df, color="#004c8c", linestyle="--", linewidth=1, alpha=0.5)

    # 2. Plot Level 2 (Shift steps so they follow L1)
    l2_mask = np.array(levels) == 2
    l2_steps = np.array(steps)[l2_mask]
    l2_losses = np.array(losses)[l2_mask]
    if len(l2_losses) > 0:
        last_l1_step = l1_steps[-1] if len(l1_steps) > 0 else 0
        total_steps_l2 = l2_steps + last_l1_step
        plt.plot(total_steps_l2, l2_losses, color="#d62728", linewidth=2, label="Phase 2: Mastery (Orders 3-4)")
        # Smooth line
        df = pd.Series(l2_losses).rolling(window=10).mean()
        plt.plot(total_steps_l2, df, color="#8c0000", linestyle="--", linewidth=1, alpha=0.5)

        # Draw a vertical transition line
        plt.axvline(x=last_l1_step, color="grey", linestyle="dashed", alpha=0.7)
        plt.text(last_l1_step, plt.ylim()[1]*0.9, " Stage Transition ", rotation=90, color="grey")

    plt.title("Theory of Mind Pipeline: Curriculm Fine-Tuning Loss", fontsize=14, fontweight='bold', pad=20)
    plt.xlabel("Global Training Steps", fontsize=12)
    plt.ylabel("Loss (Cross-Entropy)", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    output_path = os.path.join(PLOTS_DIR, "training_loss_curve.png")
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"✅ Loss Curve Saved: {output_path}")

def plot_benchmark_comparison():
    """Generates the Comparison Bar Chart (OSCToM vs Others)"""
    print("📊 Generating Multi-Model Benchmark Comparison...")
    if not os.path.exists(EVAL_RESULTS):
        print(f"⚠️ No evaluation results found at {EVAL_RESULTS}. Please run evaluate_spectrum.py first.")
        return

    with open(EVAL_RESULTS) as f:
        results = json.load(f)

    # Prepare data for Plotting
    model_names = list(results.keys())
    if not model_names: return
    
    benchmarks = list(results[model_names[0]].keys())
    
    # Plotting
    plt.figure(figsize=(12, 6))
    x = np.arange(len(model_names))
    width = 0.8 / len(benchmarks) # Grouped bar width
    
    # Elegant color palette for benchmarks
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    
    for i, bm in enumerate(benchmarks):
        scores = []
        for model in model_names:
            val = results[model].get(bm, 0)
            # Ensure we only plot numeric values
            scores.append(float(val) if isinstance(val, (int, float)) else 0)
            
        plt.bar(x + (i * width), scores, width, label=bm, color=colors[i%len(colors)], alpha=0.85, edgecolor='black', linewidth=0.5)

    plt.xticks(x + (width * (len(benchmarks)-1)/2), model_names, fontsize=10, fontweight='bold', rotation=15)
    plt.ylabel("Accuracy (%)", fontsize=12, fontweight='bold')
    plt.title("Performance Breakdown by Language Model", fontsize=14, fontweight='bold', pad=25)
    plt.ylim(0, 1.05)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
    
    # Legend outside
    plt.legend(title="Benchmark Datasets", loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True, fontsize=10)
    
    output_path = os.path.join(PLOTS_DIR, "model_comparison_bars.png")
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"✅ Comparison Bar Chart Saved: {output_path}")

def plot_size_vs_score():
    """Generates the Size Efficiency Plot (X=Parameters, Y=Accuracy)"""
    print("📊 Generating Efficiency Efficiency Scatter Plot...")
    if not os.path.exists(EVAL_RESULTS):
        return

    with open(EVAL_RESULTS) as f:
        results = json.load(f)

    # Dictionary of Model Sizes (Billion Parameters) - Explicit overrides
    sizes = {
        "OSCToM-8B (Ours)": 8,
        "ExploreToM-8B (Reported)": 8,
        "InternLM2.5-20B": 20
    }

    import re

    x_sizes = []
    y_scores = []
    labels = []

    for model, bm_scores in results.items():
        # Get size from dictionary or extract from name (e.g., "8B", "27B")
        size = sizes.get(model)
        if size is None:
            match = re.search(r'(\d+(?:\.\d+)?)[Bb]', model)
            if match:
                size = float(match.group(1))
        
        if size is None:
            print(f"⚠️ Could not determine size for {model}, skipping from scatter plot.")
            continue
        
        # Calculate Mean Score across all benchmarks
        valid_scores = [float(v) for v in bm_scores.values() if isinstance(v, (int, float))]
        if valid_scores:
            mean_score = sum(valid_scores) / len(valid_scores)
            x_sizes.append(size)
            y_scores.append(mean_score)
            labels.append(model)

    if not x_sizes: return

    plt.figure(figsize=(10, 6))
    
    # Plot points
    plt.scatter(x_sizes, y_scores, s=150, color="#1f77b4", edgecolors="black", alpha=0.8)
    
    # Highlight "Ours"
    for i, label in enumerate(labels):
        color = "red" if "Ours" in label or "OSCToM" in label else "black"
        fontweight = "bold" if "Ours" in label or "OSCToM" in label else "normal"
        plt.annotate(label, (x_sizes[i], y_scores[i]), xytext=(5, 5), textcoords="offset points", 
                     fontsize=9, color=color, fontweight=fontweight)

    plt.xlabel("Model Size (Billion Parameters)", fontsize=12, fontweight='bold')
    plt.ylabel("Average ToM Accuracy (%)", fontsize=12, fontweight='bold')
    plt.title("Model Size vs Reasoning Accuracy (Hardware Efficiency)", fontsize=14, fontweight='bold', pad=25)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
    plt.grid(True, linestyle="--", alpha=0.6)
    
    output_path = os.path.join(PLOTS_DIR, "efficiency_scatter.png")
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"✅ Efficiency Plot Saved: {output_path}")

def plot_latency_comparison():
    """Generates the Real-Time Efficiency comparison (Search vs. Direct)"""
    print("📊 Generating Inference Latency Comparison...")
    
    # Benchmarking Data (Your measured 4090 Result vs. Search-Based Baseline)
    labels = ['ExploreToM-8B\n(Search-Based)', 'OSCToM-8B\n(Direct Inference)']
    latency = [15.0, 2.62] # 2.62s is your actual measured time!
    
    plt.figure(figsize=(8, 6))
    colors = ['#888888', '#1f77b4'] # Grey for baseline, Blue for Ours
    bars = plt.bar(labels, latency, color=colors, alpha=0.8, edgecolor='black', width=0.5)
    
    plt.ylabel('Inference Latency (Seconds per Query)', fontsize=12, fontweight='bold')
    plt.title('Reasoning Latency: Search vs. Direct Neural Inference', fontsize=14, fontweight='bold', pad=25)
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    
    # Add data labels - moved slightly higher to avoid overlap
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.8, f'{yval}s', 
                 ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Add speedup annotation with a boxed callout for maximum readability
    plt.annotate('~6x Faster Efficiency', 
                 xy=(1, 3.5), xytext=(0.1, 12),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=2, headwidth=8, alpha=0.5),
                 fontsize=13, fontweight='bold', color='red',
                 bbox=dict(boxstyle="round4,pad=0.5", fc="white", ec="red", alpha=0.9))

    output_path = os.path.join(PLOTS_DIR, "inference_efficiency.png")
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"✅ Latency Comparison Chart Saved: {output_path}")

def plot_comparison_table():
    """Generates a high-resolution image of the comparison table for the paper"""
    print("📊 Generating Scientific Comparison Table...")
    
    # Table Data
    columns = ('Feature', 'ExploreToM-8B', 'OSCToM-8B (Ours)')
    data = [
        ['Inference Method', 'A* Search + LLM', 'Direct Neural Inference'],
        ['Complexity', 'O(N) (Iterative Search)', 'O(1) (Constant Time)'],
        ['Avg. Latency', '15.0s (Reported)', '2.62s (Measured)'],
        ['Hardware Load', 'High (Multiple Passes)', 'Low (Single Pass)'],
        ['Real-time Use', 'Not Recommended', 'Fully Optimized']
    ]

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis('tight')
    ax.axis('off')

    # Create table with professional formatting
    table = ax.table(cellText=data, colLabels=columns, loc='center', cellLoc='center')
    
    # Styling
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 2.5) # Stretch for readability
    
    # Shade header
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight='bold', color='white')
            cell.set_facecolor('#1f77b4') # Match OSCToM theme color
        if col == 0:
            cell.set_text_props(weight='bold')

    output_path = os.path.join(PLOTS_DIR, "research_comparison_table.png")
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"✅ Comparison Table Image Saved: {output_path}")

if __name__ == "__main__":
    print(f"🚀 Initializing Visualization Script for OSCToM-8B Research...")
    plot_training_loss()
    plot_benchmark_comparison()
    plot_size_vs_score()
    plot_latency_comparison()
    plot_comparison_table()
    print(f"\n✅ All Visualization processing complete. View your paper figures in:\n   {PLOTS_DIR}")
