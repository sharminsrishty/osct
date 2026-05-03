"""
OSCToM-8B (Llama 3.1) - Standard QLoRA Training Pipeline
(Optimized for RTX 4090 / WSL2 - WITHOUT Unsloth)
"""

import os
import json
import shutil
import torch
import random
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig, 
    TrainingArguments
)
from peft import (
    LoraConfig, 
    get_peft_model, 
    prepare_model_for_kbit_training,
    TaskType
)
from trl import SFTTrainer, SFTConfig

# ==================================================
# 1. ENVIRONMENT & CACHE SETUP (WSL2 Optimization)
# ==================================================
os.environ["WANDB_DISABLED"]         = "true"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Redirect caches to WSL2 native filesystem (~/) for speed
os.environ["HF_HOME"]                = os.path.expanduser("~/.cache/huggingface")
os.environ["TORCH_HOME"]             = os.path.expanduser("~/.cache/torch")

print(f"✅ Environment initialized (Caches -> ~/.cache/)")

# ==================================================
# 2. CONFIGURATION
# ==================================================

TRAINING_VERSION = "v1_std"  # Version suffix
DATASET_PATH     = "../data/osct_stories/osct_dataset.json"
METADATA_PATH    = f"../models/llm/training_{TRAINING_VERSION}.json"
CHECKPOINT_DIR   = "../models/llm"

# Model Selection: We can still use the 4bit-sharded weights for fast download/loading
MODEL_ID = "unsloth/llama-3.1-8b-instruct-bnb-4bit" 

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

class SessionMetadata:
    def __init__(self, path=METADATA_PATH):
        self.path = Path(path)
        self.state = self._load()

    def _load(self):
        if self.path.exists():
            with open(self.path) as f:
                return json.load(f)
        return {
            "current_level":   1,
            "current_part":    1,
            "last_checkpoint": MODEL_ID,
            "completed":       False
        }

    def save(self, next_checkpoint):
        self.state["last_checkpoint"] = next_checkpoint
        
        # Determine max parts for the current level
        # Level 1 = 3 parts | Level 2 = 1 part (consolidated)
        max_parts = 3 if self.state["current_level"] == 1 else 1

        self.state["current_part"] += 1

        if self.state["current_part"] > max_parts:
            self.state["current_part"] = 1
            self.state["current_level"] += 1
            
        if self.state["current_level"] > 2:
            self.state["completed"] = True
            
        with open(self.path, "w") as f:
            json.dump(self.state, f, indent=2)
        print(f"✅ Metadata updated: Level {self.state['current_level']} Part {self.state['current_part']}")

# ==================================================
# 3. UTILITIES (Evaluation & Loading)
# ==================================================

def perform_evaluation(model, tokenizer, stories, level, part):
    """Calculates real-world accuracy across different ToM orders for the research paper."""
    print(f"🔬 Running Benchmark Evaluation for Level {level} Part {part}...")
    model.eval()
    results = {"session": f"L{level}_P{part}", "accuracy_by_order": {}}
    
    # Test up to 15 random samples for each ToM Order (1, 2, 3, 4)
    for order in [1, 2, 3, 4]:
        test_samples = []
        for s in stories:
            txt = s.get("enhanced_story", s.get("story", ""))
            q_match = [q for q in s.get("questions", []) if q.get("tom_order") == order]
            for q in q_match:
                test_samples.append({"story": txt, "question": q["question"], "answer": q["answer"]})
        
        if not test_samples: continue
        sample_subset = random.sample(test_samples, min(15, len(test_samples)))
        
        correct = 0
        for item in sample_subset:
            prompt = f"Story: {item['story']}\nQuestion: {item['question']}\nAnswer:"
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=20, pad_token_id=tokenizer.eos_token_id)
            
            prediction = tokenizer.decode(outputs[0], skip_special_tokens=True).split("Answer:")[-1].strip().lower()
            if item["answer"].lower() in prediction:
                correct += 1
        
        results["accuracy_by_order"][str(order)] = correct / len(sample_subset)
        print(f"   - ToM Order {order} Accuracy: {correct / len(sample_subset):.2%}")

    # Save to eval_metrics.json
    eval_path = os.path.join(CHECKPOINT_DIR, f"eval_metrics_{TRAINING_VERSION}.json")
    history = []
    if os.path.exists(eval_path):
        with open(eval_path) as f:
            try: history = json.load(f)
            except: pass
    
    history.append(results)
    with open(eval_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"📊 Benchmark data saved to {eval_path}")
    model.train()

def load_qlora_model(last_checkpoint):
    """Robustly loads the model; handles base + adapter if resuming."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    is_adapter = "osct_model" in last_checkpoint.lower()
    base_model_path = MODEL_ID if is_adapter else last_checkpoint

    print(f"🚀 Loading Base Model: {base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    if is_adapter:
        print(f"💡 Resuming from adapter: {last_checkpoint}")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, last_checkpoint, is_trainable=True)
    else:
        print("💡 Preparing fresh model for training...")
        model = prepare_model_for_kbit_training(model)
        peft_config = LoraConfig(
            r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM
        )
        model = get_peft_model(model, peft_config)

    try:
        tokenizer = AutoTokenizer.from_pretrained(last_checkpoint)
    except:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model.config.use_cache = False
    return model, tokenizer

# ==================================================
# 4. MAIN TRAINING EXECUTION
# ==================================================

def run_session():
    metadata = SessionMetadata()
    state = metadata.state
    if state["completed"]:
        print("✅ Training already marked as completed.")
        return

    # 1. Load Model & Data
    model, tokenizer = load_qlora_model(state["last_checkpoint"])

    native_ds_path = os.path.expanduser("~/.osct_dataset_cache.json")
    if not os.path.exists(native_ds_path):
        print("📂 Syncing dataset to native FS...")
        shutil.copy2(DATASET_PATH, native_ds_path)
    
    with open(native_ds_path) as f:
        stories = json.load(f)

    # 2. Sharding Logic
    level  = state["current_level"]
    part   = state["current_part"]
    orders = [1, 2] if level == 1 else [3, 4]
    
    formatted = []
    for s in stories:
        txt = s.get("enhanced_story", s.get("story", ""))
        questions = [q for q in s.get("questions", []) if q.get("tom_order") in orders]
        for q in questions:
            formatted.append({"text": f"Story: {txt}\nQuestion: {q['question']}\nAnswer: {q['answer']}"})

    formatted.sort(key=lambda x: x["text"])
    
    if level == 1:
        shard_size = (len(formatted) + 2) // 3
        start_idx  = (part - 1) * shard_size
        end_idx    = min(len(formatted), start_idx + shard_size)
        shard_data = formatted[start_idx:end_idx]
    else:
        shard_data = formatted
        start_idx, end_idx = 0, len(formatted)

    print(f"📊 Progress: Level {level}, {'Part ' + str(part) if level==1 else 'FULL'} | Data size: {len(shard_data)}")

    # 3. Training Setup
    tmp_dir = os.path.join(CHECKPOINT_DIR, f"tmp_std_{level}_{part}")
    training_args = SFTConfig(
        output_dir=tmp_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        optim="paged_adamw_8bit",
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        max_length=1024,
        packing=True,
        dataset_text_field="text",
        report_to="none"
    )

    trainer = SFTTrainer(
        model=model, args=training_args,
        train_dataset=Dataset.from_list(shard_data),
        processing_class=tokenizer,
    )

    # 4. Train & Save History
    print("🚀 Starting Standard Training Loop...")
    trainer.train()
    
    history_path = os.path.join(CHECKPOINT_DIR, f"training_history_{TRAINING_VERSION}.json")
    new_logs = trainer.state.log_history
    for log in new_logs:
        log["session_level"], log["session_part"] = level, part

    existing_history = []
    if os.path.exists(history_path):
        with open(history_path) as f:
            try: existing_history = json.load(f)
            except: pass
    
    with open(history_path, "w") as f:
        json.dump(existing_history + new_logs, f, indent=2)
    print(f"📊 History saved → {history_path}")

    # 5. Save Model & Cleanup
    final_path = os.path.abspath(os.path.join(CHECKPOINT_DIR, f"osct_model_std_L{level}_P{part}"))
    print(f"💾 Saving to: {final_path}")
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)

    prev = state.get("last_checkpoint")
    if prev and os.path.isdir(prev) and prev != final_path:
        print(f"🗑️ Removing old checkpoint: {prev}")
        shutil.rmtree(prev, ignore_errors=True)
    
    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)

    metadata.save(final_path)

    # 6. Evaluation (For Research Metrics)
    perform_evaluation(model, tokenizer, stories, level, part)
    print(f"\n✅ Session Successfully Finished.")

if __name__ == "__main__":
    run_session()
