import torch
import time
import json
import yaml
import os
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

def benchmark_model(model_path, num_samples=20):
    print(f"\n--- Benchmarking Inference: {model_path} ---")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        model.eval()
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

    prompts = [
        "In the dimly lit vault, Alex carefully placed the key inside the blue_box. Maya was in the lab. Where does Alex think the key is?",
        "Maya saw Alex hide the toy in the cupboard. Alex thinks Maya didn't see him. Where does Maya think Alex believes the toy is?",
        "Sam told Jo that the map is in the tent. But Sam knows the map is actually in the backpack. Jo told Lou that the map is in the tent. What does Sam think Lou believes?"
    ] * (num_samples // 3 + 1)
    prompts = prompts[:num_samples]

    latencies = []
    tokens_per_sec = []
    
    print(f"Running {num_samples} inference samples...")
    
    with torch.no_grad():
        for prompt in tqdm(prompts):
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            prompt_len = inputs.input_ids.shape[1]
            
            start_time = time.time()
            outputs = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                use_cache=True
            )
            end_time = time.time()
            
            latency = end_time - start_time
            num_new_tokens = outputs.shape[1] - prompt_len
            tps = num_new_tokens / latency if latency > 0 else 0
            
            latencies.append(latency)
            tokens_per_sec.append(tps)

    avg_latency = sum(latencies) / len(latencies)
    avg_tps = sum(tokens_per_sec) / len(tokens_per_sec)
    
    return {
        "avg_latency_sec": avg_latency,
        "avg_tokens_per_sec": avg_tps,
        "p95_latency": sorted(latencies)[int(0.95 * len(latencies))]
    }

def main():
    config_path = 'config/pipeline_config.yaml'
    with open(config_path) as f:
        config = yaml.safe_load(f)['evaluation']
        
    parser = argparse.ArgumentParser()
    parser.add_argument("--osctom", default=config['osctom_checkpoint'], help="Path to OSCToM-8B weights")
    parser.add_argument("--exploretom", default=config['exploretom_checkpoint'], help="Path to ExploreToM-8B weights (optional)")
    args = parser.parse_args()

    results = {}
    
    # 1. Benchmark OSCToM
    if os.path.exists(args.osctom):
        results["OSCToM-8B"] = benchmark_model(args.osctom)
    else:
        results["OSCToM-8B"] = "Skipped (Path not found)"
    
    # 2. Benchmark ExploreToM (if provided)
    if args.exploretom and os.path.exists(args.exploretom):
        results["ExploreToM-8B"] = benchmark_model(args.exploretom)
    else:
        # Placeholder for paper if weights aren't local
        results["ExploreToM-8B (Proxy)"] = {
            "avg_latency_sec": "N/A",
            "avg_tokens_per_sec": "Pending weights",
            "p95_latency": "N/A"
        }

    # Save to results
    output_path = os.path.join(config['results_dir'], 'inference_benchmark.json')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
        
    print(f"\n✅ Inference results saved to {output_path}")

if __name__ == "__main__":
    main()
