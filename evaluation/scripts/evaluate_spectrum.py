import os
import json
import time
import torch
import yaml
import argparse
from pathlib import Path
from tqdm import tqdm
from openai import OpenAI
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import sys

# Add project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

class MultiModelEvaluator:
    def __init__(self, config_path="config/pipeline_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f).get('evaluation', {})
            
        self.api_key = os.getenv("OPENROUTER_API_KEY", "")
        if self.api_key:
            self.api_client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=self.api_key
            )
        else:
            self.api_client = None

    def _predict_api(self, model_name, prompt):
        """Predict using OpenRouter API"""
        if not self.api_client:
            return "API_KEY_MISSING"
        try:
            response = self.api_client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error calling {model_name}: {e}")
            return "ERROR"

    def _predict_local(self, model, tokenizer, prompt):
        """Predict using local Transformers model"""
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=64, temperature=0.0, do_sample=False)
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response[len(prompt):].strip()

def main():
    config_path = 'config/pipeline_config.yaml'
    with open(config_path) as f:
        full_config = yaml.safe_load(f)
        eval_config = full_config['evaluation']
    
    evaluator = MultiModelEvaluator(config_path=config_path)
    
    all_models = [
        {"name": "OSCToM-8B", "type": "local", "path": eval_config.get('osctom_checkpoint', 'models/llm/OSCToM-8B')},
        {"name": "Llama-3.1-8B-Base", "type": "local", "path": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"},
        {"name": "ExploreToM-8B", "type": "local", "path": eval_config.get('exploretom_checkpoint', 'checkpoints/ExploreToM-8B')},
        {"name": "Mistral-Nemo-12B", "type": "local", "path": "unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit"},
        {"name": "Qwen2.5-14B", "type": "local", "path": "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"},
        {"name": "Phi-3-Medium-14B", "type": "local", "path": "unsloth/Phi-3-medium-4k-instruct-bnb-4bit"},
        {"name": "Gemma-2-27B", "type": "local", "path": "unsloth/gemma-2-27b-it-bnb-4bit"},
        {"name": "Qwen2.5-32B", "type": "local", "path": "unsloth/Qwen2.5-32B-Instruct-bnb-4bit"}
    ]
    
    benchmarks = eval_config['benchmarks']
    
    # =======================================================
    # MENU SYSTEM (CHOOSE WHICH MODELS TO RUN)
    # =======================================================
    parser = argparse.ArgumentParser(description="Evaluate models on ToM Benchmarks")
    parser.add_argument('--models', nargs='+', help="List of model indices or names to run. Interactive if omitted.")
    parser.add_argument('--all', action='store_true', help="Run all models")
    args = parser.parse_args()

    models_to_run = []
    if args.all:
        models_to_run = all_models
    elif args.models:
        for val in args.models:
            if val.isdigit() and 1 <= int(val) <= len(all_models):
                models_to_run.append(all_models[int(val)-1])
            else:
                for m in all_models:
                    if val.lower() in m['name'].lower() and m not in models_to_run:
                        models_to_run.append(m)
    else:
        # Interactive menu
        print("\n==================================================")
        print("🤖 MODEL EVALUATION MENU")
        print("==================================================")
        for i, m in enumerate(all_models):
            print(f"[{i+1}] {m['name']}")
        print(f"[{len(all_models)+1}] Run ALL Models")
        
        choices = input("\nEnter the numbers of the models you want to run (e.g. '1 3' or '8' for all): ")
        choices = choices.strip().split()
        
        print("\n--------------------------------------------------")
        print("📁 DATASET SELECTION")
        print("--------------------------------------------------")
        print("[1] Light Benchmarks (ToMi, Hi-ToM, FANToM, BigToM) ~2-3 hours total")
        print("[2] Deep Benchmark (OpenToM ONLY) ~11+ hours per model")
        
        mode_choice = input("\nSelect evaluation mode (1 or 2): ").strip()
        
        if str(len(all_models)+1) in choices or 'all' in [c.lower() for c in choices]:
            models_to_run = all_models
        else:
            for idx in choices:
                if idx.isdigit() and 1 <= int(idx) <= len(all_models):
                    models_to_run.append(all_models[int(idx)-1])

    # Filter benchmarks based on Mode Selection
    active_benchmarks = []
    if mode_choice == "2":
        active_benchmarks = [b for b in benchmarks if "opentom" in b['path'].lower()]
        print("🚀 Mode: Deep Evaluation (OpenToM ONLY)")
    else:
        active_benchmarks = [b for b in benchmarks if "opentom" not in b['path'].lower()]
        print("🚀 Mode: Light Evaluation (Skipping OpenToM)")

    if not models_to_run:
        print("⚠️ No valid models selected. Exiting.")
        return
        
    print(f"\n✅ Selected {len(models_to_run)} models to run:")
    for m in models_to_run:
        print(f"   - {m['name']}")

    # =======================================================
    # 1. READ EXISTING PROGRESS FROM COMMON JSON
    # =======================================================
    # Strictly lock the save path as you requested
    output_path = r"C:\Users\T2520750\Documents\OSCT-Repo\evaluation\results\logic_accuracy_comparison.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    results = {}
    if os.path.exists(output_path):
        print(f"\n🔄 Found existing progress, reading from: \n   {output_path}")
        with open(output_path, 'r') as f:
            try:
                results = json.load(f)
            except:
                pass
                
    # =======================================================
    # 2. EVALUATION LOOP (ATOMIC SAVE LOGIC)
    # =======================================================
    for model_info in models_to_run:
        model_name = model_info['name']
        
        # Check if this model explicitly already ran all 5 benchmarks and is in the JSON
        needs_evaluation = False
        if model_name not in results:
            needs_evaluation = True
        else:
            for bm in benchmarks:
                if bm['name'] not in results[model_name] or not isinstance(results[model_name][bm['name']], float):
                    needs_evaluation = True
                    break
                
        if not needs_evaluation:
            print(f"\n⏩ Skipping [{model_name}] (All benchmarks for this model already in JSON!)")
            continue
            
        print(f"\n==================================================")
        print(f"🚀 Evaluating Model: {model_name}")
        print(f"==================================================")

        is_local_folder = os.path.exists(model_info['path'])
        is_hf_repo = "/" in model_info['path']
        
        if model_info['type'] == 'local' and not (is_local_folder or is_hf_repo):
            print(f"⏩ Skipping {model_name} (Path not found & not valid HF repo: {model_info['path']})")
            continue

        # TEMPORARY DICTIONARY: This holds data in RAM.
        # It guarantees NOTHING is saved to the JSON until ALL data sets are finished successfully.
        temp_model_results = {}
        
        # Load Model ONCE per model
        model, tokenizer = None, None
        if model_info['type'] == 'local':
            print(f"⏳ Loading weights into VRAM from {model_info['path']}...")
            try:
                # 1. Check if this is a LoRA adapter or a full model
                is_lora = os.path.exists(os.path.join(model_info['path'], "adapter_config.json"))
                
                if is_lora:
                    with open(os.path.join(model_info['path'], "adapter_config.json")) as f:
                        adapter_conf = json.load(f)
                    base_model_id = adapter_conf.get("base_model_name_or_path")
                    print(f"   (Detected LoRA. Loading Base Model: {base_model_id})")
                    
                    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
                    model = AutoModelForCausalLM.from_pretrained(
                        base_model_id, 
                        torch_dtype=torch.bfloat16, 
                        device_map="auto"
                    )
                    # Load the adapters on top
                    model = PeftModel.from_pretrained(model, model_info['path'])
                    model.eval() # Switch to evaluation mode
                else:
                    # Regular full model
                    tokenizer = AutoTokenizer.from_pretrained(model_info['path'])
                    model = AutoModelForCausalLM.from_pretrained(
                        model_info['path'], 
                        torch_dtype=torch.bfloat16, 
                        device_map="auto"
                    )
            except Exception as e:
                print(f"❌ Failed to load model {model_name}: {e}")
                import traceback
                traceback.print_exc()
                continue

        # Run through all benchmarks
        eval_failed = False
        for bm in active_benchmarks:
            bm_name = bm['name']
            bm_path = bm['path']
            
            if not os.path.exists(bm_path):
                print(f"⚠️ Missing benchmark file: {bm_path}")
                temp_model_results[bm_name] = "Skipped (Path missing)"
                continue
                
            with open(bm_path) as f:
                data = json.load(f)
                
            print(f"📊 Testing {model_name} on {bm_name} ({len(data)} questions)...")
            correct = 0
            total = 0
            
            try:
                for item in tqdm(data):
                    story = item.get('story', item.get('context', ''))
                    question = item['question']
                    answer = item['answer']
                    
                    prompt = f"Story: {story}\n\nQuestion: {question}\n\nAnswer:"
                    
                    if model_info['type'] == 'api':
                        pred = evaluator._predict_api(model_info['path'], prompt)
                    else:
                        pred = evaluator._predict_local(model, tokenizer, prompt)
                        
                    if answer.lower() in pred.lower():
                        correct += 1
                    total += 1
                    
                acc = correct / total if total > 0 else 0.0
                temp_model_results[bm_name] = acc
                print(f"   -> {bm_name} Result: {acc:.2%}")
                
            except Exception as e:
                print(f"\n❌ CRASH OR INTERRUPTION during evaluation of {bm_name}: {e}")
                print(f"⚠️ Stopping [{model_name}] early. As requested, NOTHING from this run will be saved.")
                eval_failed = True
                break
                
        # Cleanup VRAM Memory
        if model:
            print(f"🧹 Clearing VRAM for next model...")
            del model
            del tokenizer
            torch.cuda.empty_cache()
            
        # =======================================================
        # OFFICIAL ATOMIC SAVE (Runs only if 100% successful)
        # =======================================================
        if not eval_failed:
            print(f"💾 [{model_name}] successfully finished ALL datasets!")
            results[model_name] = temp_model_results
            
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=4)
            print(f"✅ Matrices successfully inserted into the Common JSON file: \n   {output_path}")
            
    print(f"\n🎉 All selected comparisons are officially complete!")

if __name__ == "__main__":
    main()
