

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
import yaml
import json
from pathlib import Path

try:
    from unsloth import FastLanguageModel
    HAS_UNSLOTH = True
except ImportError:
    HAS_UNSLOTH = False

class CurriculumTrainer:
    """Train models with 3-stage curriculum learning using Unsloth optimization"""
    
    def __init__(self, model_config, config_path="config/pipeline_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)['model_training']
            
        self.model_config = model_config
        self.model_name = model_config['name']
        self.base_model = model_config['base_model']
        
        print(f"Initializing {self.model_name} with Unsloth...")
        
        if not HAS_UNSLOTH:
            print("⚠️  Unsloth not found. Falling back to standard transformers/peft.")
            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(
                self.base_model,
                torch_dtype=torch.bfloat16,
                device_map="auto"
            )
            if model_config['method'] in ['LoRA', 'LoRA+FullFT']:
                self._apply_lora_standard()
        else:
            # Unsloth optimized loading
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.base_model,
                max_seq_length=1024, # Increased for complex stories
                dtype=None,          # Auto-detect (BF16 on Ampere+)
                load_in_4bit=True,   # Highly recommended for speed/memory
                device_map={"": 0}   # Force single-GPU for stability on Kaggle
            )
            
            if model_config['method'] in ['LoRA', 'LoRA+FullFT']:
                self._apply_lora_unsloth()

    def _apply_lora_unsloth(self):
        """Apply optimized LoRA using Unsloth"""
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=self.model_config.get('lora_r', 16),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_alpha=self.model_config.get('lora_alpha', 32),
            lora_dropout=0,      # Optimized to 0 for Unsloth
            bias="none",         # Optimized to "none" for Unsloth
            use_gradient_checkpointing="unsloth", # Use Unsloth's optimized version
            random_state=3407,
            use_rslora=False,
            loftq_config=None,
        )
        print(f"✅ Unsloth LoRA applied")

    def _apply_lora_standard(self):
        """Standard LoRA application (fallback)"""
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.model_config['lora_r'],
            lora_alpha=self.model_config['lora_alpha'],
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]
        )
        self.model = get_peft_model(self.model, lora_config)
        print(f"✅ Standard LoRA applied")
        
    def train_curriculum(self):
        """Train with 2-stage curriculum: Foundation -> Mastery"""
        print("\n" + "="*60)
        print(f"CURRICULUM TRAINING: {self.model_name}")
        print("="*60)
        
        # Load main dataset
        main_path = "data/rl_generated/osct_dataset.json"
        main_stories = self._load_dataset(main_path)
        
        if not main_stories:
            print(f"❌ Error: Main dataset not found at {main_path}")
            return

        # 1. Prepare Stage 1: FOUNDATION (Simple ToM: 1st-2nd order)
        # We automatically split the simple cases from the main dataset
        foundation_stories = [
            s for s in main_stories 
            if any(q.get('tom_order', 0) <= 2 for q in s.get('questions', []))
        ]
        
        # If too few simple cases, just use a sample of the main dataset
        if len(foundation_stories) < 100:
            print("⚠️ Too few simple cases found, using sample of main dataset for Stage 1")
            foundation_stories = main_stories

        print("\n" + "="*60)
        print("STAGE 1: FOUNDATION (Simple ToM)")
        print(f"Available simple stories: {len(foundation_stories)}")
        print("="*60)
        
        stage1_config = self.config['curriculum']['stage1']
        stage1_data = self._create_stage_dataset(
            foundation_stories, [],
            bootstrap_ratio=1.0,
            size=stage1_config['subset_size']
        )
        self._train_stage(stage1_data, stage=1, epochs=stage1_config['epochs'])
        
        # 2. Prepare Stage 2: MASTERY (Complex OSCToM: 3rd-4th order)
        print("\n" + "="*60)
        print("STAGE 2: MASTERY (Complex OSCToM)")
        print(f"Available total stories: {len(main_stories)}")
        print("="*60)
        
        stage2_config = self.config['curriculum']['stage2']
        stage2_data = self._create_stage_dataset(
            [], main_stories,
            main_ratio=1.0,
            size=stage2_config['subset_size']
        )
        self._train_stage(stage2_data, stage=2, epochs=stage2_config['epochs'])
        
        # Save final model
        save_path = f"models/llm/{self.model_name}"
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"\n✅ Model saved to {save_path}")
        
    def _load_dataset(self, path):
        """Load story dataset"""
        if not Path(path).exists():
            print(f"⚠️  Dataset not found: {path}")
            return []
        with open(path) as f:
            return json.load(f)
            
    def _create_stage_dataset(self, bootstrap=[], main=[], impossible=[],
                              bootstrap_ratio=0, main_ratio=0, impossible_ratio=0, size=10000):
        """Create mixed dataset for stage"""
        dataset = []
        
        n_bootstrap = int(size * bootstrap_ratio)
        n_main = int(size * main_ratio)
        n_impossible = int(size * impossible_ratio)
        
        import random
        if n_bootstrap > 0 and bootstrap:
            dataset.extend(random.sample(bootstrap, min(n_bootstrap, len(bootstrap))))
        if n_main > 0 and main:
            dataset.extend(random.sample(main, min(n_main, len(main))))
        if n_impossible > 0 and impossible:
            dataset.extend(random.sample(impossible, min(n_impossible, len(impossible))))
            
        return dataset
        
    def _train_stage(self, data, stage, epochs):
        """Train one stage with Unsloth or Standard Trainer"""
        # Convert to HF dataset
        formatted_data = []
        for item in data:
            # FIXED: Robust lookup for story text (handles 'enhanced_story' and others)
            story = item.get('enhanced_story', item.get('story', item.get('original_story', '')))
            
            # SUBSETTING: Only take first 2 questions per story for faster training
            questions = item.get('questions', [])[:2]
            
            for q_data in questions:
                text = f"Story: {story}\nQuestion: {q_data['question']}\nAnswer: {q_data['answer']}"
                formatted_data.append({"text": text})
                
        hf_dataset = Dataset.from_list(formatted_data)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=f"models/llm/{self.model_name}_stage{stage}",
            num_train_epochs=epochs,
            per_device_train_batch_size=2, # Reduced for stability
            gradient_accumulation_steps=8, # Increased to keep total batch size
            learning_rate=self.config['training']['learning_rate'],
            warmup_steps=self.config['training']['warmup_steps'],
            bf16=False, # Force false for P100/T4
            fp16=True,  # Force true for P100/T4
            save_steps=self.config['training']['save_steps'],
            logging_steps=1, # Instant feedback
            save_total_limit=1,
            optim="adamw_8bit" if HAS_UNSLOTH else "adamw_torch",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            report_to="none" # Stop WandB hangs
        )
        
        if HAS_UNSLOTH:
            from trl import SFTTrainer
            trainer = SFTTrainer(
                model=self.model,
                tokenizer=self.tokenizer,
                train_dataset=hf_dataset,
                dataset_text_field="text",
                max_seq_length=1024,
                dataset_num_proc=None, # Avoid multiprocessing hangs
                packing=False,        # Faster startup
                args=training_args,
            )
        else:
            # Tokenize manually for standard Trainer
            def tokenize(examples):
                return self.tokenizer(examples['text'], truncation=True, max_length=1024)
            hf_dataset = hf_dataset.map(tokenize, batched=True)
            
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=hf_dataset
            )
        
        # Train
        print(f"Training on {len(formatted_data)} examples for {epochs} epochs...")
        trainer.train()
        print(f"✅ Stage {stage} complete")


if __name__ == "__main__":
    import sys
    
    config_path = "config/pipeline_config.yaml"
    with open(config_path) as f:
        models = yaml.safe_load(f)['model_training']['models']
        
    # Train first model (or specify via command line)
    model_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    model_config = models[model_idx]
    
    trainer = CurriculumTrainer(model_config)
    trainer.train_curriculum()
