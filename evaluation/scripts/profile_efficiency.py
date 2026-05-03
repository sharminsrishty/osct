import torch
import time
import json
import yaml
import os
import sys
from pathlib import Path

# Add project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from surrogate.inference import ToMInference
from transformers import AutoTokenizer, AutoModelForCausalLM

def get_gpu_memory():
    """Returns peak GPU memory used in GB"""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024**3)
    return 0

def profile_surrogate(stories, checkpoint_path='models/surrogate/all_modules.pt'):
    """Profile Surrogate (6x DistilBERT Modules) efficiency"""
    print("\n--- Profiling Surrogate (6x DistilBERT Modules) ---")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    start_time = time.time()
    inference = ToMInference(checkpoint_path, device='cuda' if torch.cuda.is_available() else 'cpu')
    load_time = time.time() - start_time
    
    # Process batch
    torch.cuda.reset_peak_memory_stats()
    inference_start = time.time()
    results = inference.predict_batch(stories)
    inference_time = time.time() - inference_start
    
    peak_vram = get_gpu_memory()
    
    return {
        "load_time": load_time,
        "inference_time": inference_time,
        "peak_vram_gb": peak_vram,
        "throughput_stories_per_sec": len(stories) / inference_time,
        "architecture": "6x DistilBERT"
    }

def profile_llama_8b(stories, model_path="meta-llama/Llama-3.1-8B-Instruct"):
    """Profile Llama 8B efficiency (as local baseline)"""
    print("\n--- Profiling Llama 8B (Local) ---")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    try:
        start_time = time.time()
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            torch_dtype=torch.bfloat16, 
            device_map="auto"
        )
        load_time = time.time() - start_time
        
        # Process 10 stories for latency estimate (LLMs are much slower)
        sub_stories = stories[:10]
        torch.cuda.reset_peak_memory_stats()
        inference_start = time.time()
        
        for story in sub_stories:
            prompt = f"Analyze Theory of Mind in this story: {story}"
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                model.generate(**inputs, max_new_tokens=50)
                
        inference_time = (time.time() - inference_start) * (len(stories) / 10)
        peak_vram = get_gpu_memory()
        
        return {
            "load_time": load_time,
            "inference_time": inference_time,
            "peak_vram_gb": peak_vram,
            "throughput_stories_per_sec": len(stories) / inference_time
        }
    except Exception as e:
        print(f"Skipping Llama 8B profiling: {e}")
        return None

def main():
    config_path = 'config/pipeline_config.yaml'
    with open(config_path) as f:
        config = yaml.safe_load(f)['evaluation']
    
    # Load some sample stories
    dataset_path = config.get('dataset_path', 'data/llm_distillation_dataset.json')
    if os.path.exists(dataset_path):
        with open(dataset_path) as f:
            data = json.load(f)
            stories = [item.get('story', '') for item in data[:100]]
    else:
        print(f"⚠️ Warning: Dataset not found at {dataset_path}. Using dummy stories.")
        stories = ["Maya found the hidden key while Alex was away."] * 100

    results = {}
    
    # 1. Profile Surrogate
    results["Surrogate_DistilBERT"] = profile_surrogate(
        stories, 
        checkpoint_path=config['surrogate_checkpoint']
    )
    
    # 2. Profile Llama 8B (if available)
    # results["Llama_3_1_8B"] = profile_llama_8b(stories, model_path=config['osctom_checkpoint'])
    
    # 3. Reference Data (Llama 70B Estimated from literature)
    results["Llama_3_1_70B_Ref"] = {
        "load_time": 300, # Estimated
        "inference_time": "N/A (API)",
        "peak_vram_gb": 140.0, # FP16 standard
        "throughput_stories_per_sec": 0.05 # General estimate for local run
    }
    
    # Save Results
    output_path = os.path.join(config['results_dir'], 'efficiency_profile.json')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\n✅ Efficiency profiling results saved to {output_path}")
    print("\nSummary Table:")
    print(f"{'Model':<20} | {'VRAM (GB)':<10} | {'Latency (100 stories)':<20}")
    print("-" * 60)
    for model, stats in results.items():
        vram = f"{stats['peak_vram_gb']:.2f}"
        latency = f"{stats['inference_time']}" if isinstance(stats['inference_time'], str) else f"{stats['inference_time']:.2f}s"
        print(f"{model:<20} | {vram:<10} | {latency:<20}")

if __name__ == "__main__":
    main()
