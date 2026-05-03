# OSCToM: Optimal Surrogate-Guided Theory of Mind

![OSCToM Architecture](./images/osctom_architecture.png)

Optimized pipeline to beat ExploreToM and LLMs (Llama-3.3-70B) on Theory of Mind (ToM) benchmarks using a 2-stage curriculum fine-tuning of Llama-8B (OSCToM-8B) and RL-guided data generation.

## Project Structure

```text
./
├── dsl.py                      # Original DSL from ExploreToM
├── dsl_extended.py             # Extended DSL with advanced ToM actions (Lying, 4th Order)
├── question_generator.py       # Rule-based + LLM question generator (1st-4th Order)
├── workflow.txt                # High-level pipeline summary
├── requirements.txt            # Project dependencies
│
├── train/                      # Data Generation & RL Training
│   ├── distill_data.py         # Label ExploreToM dataset using Llama 3.3 70B
│   ├── train_rl.py             # Multi-algorithm RL training (PPO, A2C, DQN, etc.)
│   ├── rl_environment.py       # RL environment for story complexity optimization
│   ├── bootstrap.py            # Initial dataset bootstrapping
│   ├── generate_stories_osct.py # Story generation using best RL model + Llama 70B
│   ├── hyperparameter_tuning.py # Optuna-based tuning for RL
│   └── rl_randomization.py     # Randomization tests for RL stability
│
├── surrogate/                  # Theory of Mind Surrogate Modules
│   ├── train_modules.py        # Train compositional surrogate modules
│   ├── inference.py            # Inference wrapper for surrogate models
│   ├── judge.py                # LLM-based quality judge for generated stories
│   └── modules/                # Specialized GNN/ML modules (Deception, Social, etc.)
│
├── llm_finetune/               # OSCToM-8B Fine-tuning
│   ├── llm_trainer.py          # 2-stage curriculum fine-tuning (Llama-8B)
│   ├── llm_evaluation.py       # Benchmarking fine-tuned models
│   └── finetune_llama8b.py     # Main Unsloth-based fine-tuning script
│
├── evaluation/                 # Metrics and Analysis
│   ├── results/
│   │   ├── logic_accuracy_comparison.json # Final benchmark results
│   │   └── consolidate_reports.py         # Report generation script
│   └── scripts/
│       ├── benchmark_inference.py  # Inference speed comparison
│       ├── profile_efficiency.py   # Surrogate vs LLM efficiency
│       ├── evaluate_spectrum.py    # Performance across ToM orders
│       └── visualize_research.py   # Research data visualization
│
└── config/                     # Configuration
    └── pipeline_config.yaml    # Global pipeline & model hyperparameters
```

## Key Features

- **Extended DSL**: Includes high-order Theory of Mind actions like `lie_about_location()`, `double_bluff()`, `one_way_mirror_observation()`, and `fake_memory_implant()`.
- **RL-Guided Generation**: Uses Reinforcement Learning (DQN/PPO) to navigate the DSL state space and generate stories that maximize "hardness" according to surrogate models.
- **Compositional Surrogates**: Specialized modules (DistilBERT/GNN) that predict the difficulty of individual ToM components (Deception, False Belief, Social Complexity).
- **Curriculum Fine-tuning**: A 2-stage training process for Llama-3-8B that scales from foundation ToM tasks (5K samples) to complex OSCToM reasoning (15K samples).

## Installation

```bash
# Create virtual environment
python -m venv tom_env
source tom_env/bin/activate  # Windows: .\tom_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Workflow Execution

![OSCToM Workflow](./images/osctom_workflow.png)

Follow the steps in order as defined in the pipeline:

### 1. Data Labeling
Label the baseline dataset for surrogate training.
```bash
python train/distill_data.py --max_samples 100 --workers 4
```

### 2. Train Surrogate Modules
Train the difficulty prediction models.
```bash
python surrogate/train_modules.py --epochs 10 --batch_size 64
```

### 3. RL Model Training
Train the agent that learns to build complex stories.
```bash
python train/train_rl.py --algorithms PPO A2C DQN RecurrentPPO QRDQN
```

### 4. Story Generation
Generate the final OSCToM dataset using the best RL agent.
```bash
python train/generate_stories_osct.py --num-stories 100
```

### 5. Fine-tune OSCToM-8B
Run the 2-stage curriculum fine-tuning.
```bash
python llm_finetune/llm_trainer.py 0
```

### 6. Evaluation
Benchmark performance against state-of-the-art models.
```bash
python evaluation/scripts/benchmark_inference.py
```

## Comparative Results (Accuracy %)

| Model | ToMi | Hi-ToM | BigToM | FANToM |
|-------|------|--------|--------|--------|
| **OSCToM-8B** | **79.50%** | 65.32% | **89.80%** | **76.00%** |
| Llama-3.1-8B-Base | 64.30% | **67.75%** | 86.00% | 66.00% |
| Mistral-Nemo-12B | 66.80% | 25.58% | 90.50% | 37.50% |
| Phi-3-Medium-14B | 76.00% | 65.33% | 85.50% | 51.00% |
| ExploreToM-8B (Reported) | 95.00% | 59.00% | 81.00% | 0.20% |

*Results based on `evaluation/results/logic_accuracy_comparison.json`.*

## License

MIT License
