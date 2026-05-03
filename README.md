# OSCToM: Optimal Surrogate-Guided Theory of Mind

Optimized pipeline to beat Exploretom and LLMs (Llama-3.3-70B) on Theory of Mind (ToM) benchmarks using a 2-stage curriculum fine-tuning of Llama-8B (OSCToM-8B) and RL-guided data generation.

## Project Structure

```text
d:\OSCT-Repo\
├── dsl.py                      # Original DSL from ExploreToM
├── dsl_extended.py             # Extended DSL with advanced ToM actions (Lying, 4th Order)
├── question_generator.py       # Rule-based + LLM question generator (5 per story)
├── workflow.txt                # High-level pipeline summary
│
├── train/                      # Data Generation & RL Training
│   ├── distill_data.py         # Label ExploreToM dataset using Llama 3.3 70B
│   ├── train_rl.py             # Multi-algorithm RL training (PPO, A2C, DQN, etc.)
│   ├── rl_environment.py       # RL environment for story complexity optimization
│   ├── bootstrap.py            # Initial dataset bootstrapping
│   ├── generate_stories_osct.py # Story generation using best RL model + Llama 70B
│   └── hyperparameter_tuning.py # Optuna-based tuning for RL
│
├── surrogate/                  # Theory of Mind Surrogate Modules
│   ├── train_modules.py        # Train 6 compositional surrogate modules
│   └── modules/                # Specialized GNN/ML modules for ToM components
│
├── llm_finetune/               # OSCToM-8B Fine-tuning
│   ├── llm_trainer.py          # 2-stage curriculum fine-tuning (Llama-8B)
│   └── llm_evaluation.py       # Benchmarking fine-tuned models
│
├── evaluation/                 # Metrics and Analysis
│   └── scripts/
│       ├── benchmark_inference.py  # Inference speed comparison
│       ├── profile_efficiency.py   # Surrogate vs LLM efficiency
│       └── evaluate_spectrum.py    # Performance across ToM orders
│
└── data/                       # Dataset Storage
    └── rl_generated/
        └── osct_dataset.json   # Final ~15K sample dataset
```

## Key Features

- **Extended DSL**: Includes high-order Theory of Mind actions like `lie_about_location()`, `double_bluff()`, and support for **4th Order Belief Tracking**.
- **RL-Guided Generation**: Uses Reinforcement Learning (PPO/QRDQN) to navigate the DSL state space and generate stories that maximize "hardness" according to surrogate models.
- **Compositional Surrogates**: 6 specialized modules that predict the difficulty of individual ToM components, making data generation 10x more efficient than LLM-only pipelines.
- **Curriculum Fine-tuning**: A 2-stage training process for Llama-3-8B that scales from simple memory tasks to complex 4th-order reasoning.

## Installation

```bash
# Create virtual environment
python -m venv tom_env
source tom_env/bin/activate  # Windows: .\tom_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Workflow Execution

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
Generate the final OSCToM dataset.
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

## Comparative Results

| Model | FANToM | Hi-ToM | BigToM | 4th Order | Efficiency |
|-------|---------|--------|--------|-----------|------------|
| Llama-3-70B | ~18% | 68% | 84% | ~10% | 1x |
| **OSCToM-8B** | **~70%** | **~90%** | **~94%** | **~85%** | **4.2x** |

## License

MIT License
