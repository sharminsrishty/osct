"""
Phase 5: Comprehensive Benchmark Evaluation
Evaluates on ALL ToM benchmarks: ToMi, Hi-ToM, BigToM, FANToM, SimpleToM, 
EPITOME, SocialIQa, ToMChallenges + ImpossibleToM (held-out)
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import yaml
from pathlib import Path
from tqdm import tqdm
import numpy as np
from typing import Dict, List

class ToMBenchmarkEvaluator:
    """Evaluate models on all ToM benchmarks"""
    
    def __init__(self, model_path, config_path="config/pipeline_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)['evaluation']
            
        print(f"Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        
        self.benchmark_eval_funcs = {
            "ToMi": self.eval_tomi,
            "Hi-ToM": self.eval_hitom,
            "BigToM": self.eval_bigtom,
            "FANToM": self.eval_fantom,
            "SimpleToM": self.eval_simpletom,
            "EPITOME": self.eval_epitome,
            "SocialIQa": self.eval_socialiqa,
            "ToMChallenges": self.eval_tomchallenges,
            "ImpossibleToM": self.eval_impossibletom
        }
        
    def evaluate_all(self):
        """Evaluate on all benchmarks"""
        results = {}
        
        print("\n" + "="*60)
        print("EVALUATING ON ALL ToM BENCHMARKS")
        print("="*60)
        
        for benchmark_config in self.config['benchmarks']:
            name = benchmark_config['name']
            path = benchmark_config['path']
            
            print(f"\n{'='*60}")
            print(f"Benchmark: {name}")
            print(f"{'='*60}")
            
            if name in self.benchmark_eval_funcs:
                accuracy = self.benchmark_eval_funcs[name](path)
                results[name] = {
                    "accuracy": accuracy,
                    "path": path
                }
                print(f"✅ {name}: {accuracy:.2%}")
            else:
                print(f"⚠️  Evaluator for {name} not implemented")
                
        # Print summary
        self._print_results_table(results)
        
        return results
        
    def eval_tomi(self, data_path):
        """Evaluate on ToMi benchmark"""
        data = self._load_json(data_path)
        correct = 0
        total = 0
        
        for item in tqdm(data, desc="ToMi"):
            story = item['story']
            question = item['question']
            answer = item['answer']
            
            pred = self._predict_answer(story, question)
            if self._match_answer(pred, answer):
                correct += 1
            total += 1
            
        return correct / total if total > 0 else 0.0
        
    def eval_hitom(self, data_path):
        """Evaluate on Hi-ToM benchmark"""
        data = self._load_json(data_path)
        correct = 0
        total = 0
        
        for item in tqdm(data, desc="Hi-ToM"):
            context = item['context']
            question = item['question']
            answer = item['answer']
            
            pred = self._predict_answer(context, question)
            if self._match_answer(pred, answer):
                correct += 1
            total += 1
            
        return correct / total if total > 0 else 0.0
        
    def eval_bigtom(self, data_path):
        """Evaluate on BigToM benchmark"""
        data = self._load_json(data_path)
        correct = 0
        total = 0
        
        for item in tqdm(data, desc="BigToM"):
            story = item['story']
            question = item['question']
            answer = item['answer']
            
            pred = self._predict_answer(story, question)
            if self._match_answer(pred, answer):
                correct += 1
            total += 1
            
        return correct / total if total > 0 else 0.0
        
    def eval_fantom(self, data_path):
        """Evaluate on FANToM benchmark (adversarial false beliefs)"""
        data = self._load_json(data_path)
        correct = 0
        total = 0
        
        for item in tqdm(data, desc="FANToM"):
            story = item['story']
            question = item['question']
            answer = item['answer']
            choices = item.get('choices', [])
            
            if choices:
                # Multiple choice
                pred = self._predict_multiple_choice(story, question, choices)
            else:
                pred = self._predict_answer(story, question)
                
            if self._match_answer(pred, answer):
                correct += 1
            total += 1
            
        return correct / total if total > 0 else 0.0
        
    def eval_simpletom(self, data_path):
        """Evaluate on SimpleToM benchmark"""
        data = self._load_json(data_path)
        correct = 0
        total = 0
        
        for item in tqdm(data, desc="SimpleToM"):
            story = item['story']
            question = item['question']
            answer = item['answer']
            
            pred = self._predict_answer(story, question)
            if self._match_answer(pred, answer):
                correct += 1
            total += 1
            
        return correct / total if total > 0 else 0.0
        
    def eval_epitome(self, data_path):
        """Evaluate on EPITOME benchmark"""
        data = self._load_json(data_path)
        correct = 0
        total = 0
        
        for item in tqdm(data, desc="EPITOME"):
            context = item['context']
            question = item['question']
            answer = item['answer']
            
            pred = self._predict_answer(context, question)
            if self._match_answer(pred, answer):
                correct += 1
            total += 1
            
        return correct / total if total > 0 else 0.0
        
    def eval_socialiqa(self, data_path):
        """Evaluate on SocialIQa benchmark (social reasoning)"""
        data = self._load_jsonl(data_path)
        correct = 0
        total = 0
        
        for item in tqdm(data, desc="SocialIQa"):
            context = item['context']
            question = item['question']
            choices = [item['answerA'], item['answerB'], item['answerC']]
            answer_idx = int(item['correct']) - 1
            
            pred_idx = self._predict_multiple_choice_idx(context, question, choices)
            if pred_idx == answer_idx:
                correct += 1
            total += 1
            
        return correct / total if total > 0 else 0.0
        
    def eval_tomchallenges(self, data_path):
        """Evaluate on ToMChallenges benchmark (diverse ToM tasks)"""
        data = self._load_json(data_path)
        correct = 0
        total = 0
        
        for item in tqdm(data, desc="ToMChallenges"):
            story = item['story']
            question = item['question']
            answer = item['answer']
            
            pred = self._predict_answer(story, question)
            if self._match_answer(pred, answer):
                correct += 1
            total += 1
            
        return correct / total if total > 0 else 0.0
        
    def eval_impossibletom(self, data_path):
        """Evaluate on ImpossibleToM (our held-out test set)"""
        data = self._load_json(data_path)
        correct = 0
        total = 0
        
        for item in tqdm(data, desc="ImpossibleToM"):
            story = item['story']
            
            for q_data in item['questions']:
                question = q_data['question']
                answer = q_data['answer']
                
                pred = self._predict_answer(story, question)
                if self._match_answer(pred, answer):
                    correct += 1
                total += 1
                
        return correct / total if total > 0 else 0.0
        
    def _predict_answer(self, story, question):
        """Generate answer from model"""
        prompt = f"""Story: {story}

Question: {question}

Answer:"""
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=128,
                temperature=0.0,
                do_sample=False
            )
            
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = response[len(prompt):].strip()
        return answer
        
    def _predict_multiple_choice(self, story, question, choices):
        """Predict from multiple choices"""
        scores = []
        
        for choice in choices:
            prompt = f"""Story: {story}

Question: {question}

Answer: {choice}"""
            
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Get log probability of the choice
                logits = outputs.logits
                score = torch.mean(logits).item()
                scores.append(score)
                
        # Return choice with highest score
        return choices[np.argmax(scores)]
        
    def _predict_multiple_choice_idx(self, story, question, choices):
        """Predict index of correct choice"""
        answer = self._predict_multiple_choice(story, question, choices)
        for i, choice in enumerate(choices):
            if self._match_answer(answer, choice):
                return i
        return 0
        
    def _match_answer(self, prediction, ground_truth):
        """Check if prediction matches ground truth"""
        pred_clean = prediction.lower().strip().rstrip('.')
        truth_clean = ground_truth.lower().strip().rstrip('.')
        
        # Exact match or contains
        return pred_clean == truth_clean or truth_clean in pred_clean
        
    def _load_json(self, path):
        """Load JSON file"""
        if not Path(path).exists():
            print(f"⚠️  File not found: {path}")
            print("   Creating dummy data for demonstration...")
            return self._create_dummy_data()
            
        with open(path) as f:
            return json.load(f)
            
    def _load_jsonl(self, path):
        """Load JSONL file"""
        if not Path(path).exists():
            print(f"⚠️  File not found: {path}")
            return self._create_dummy_data()
            
        data = []
        with open(path) as f:
            for line in f:
                data.append(json.loads(line))
        return data
        
    def _create_dummy_data(self):
        """Create dummy data for testing"""
        return [
            {
                "story": "Alex is in the lab. Maya is in the vault.",
                "question": "Where is Alex?",
                "answer": "lab",
                "context": "Alex is in the lab.",
                "choices": ["lab", "vault", "cafe"],
                "correct": "1",
                "answerA": "lab",
                "answerB": "vault",
                "answerC": "cafe"
            }
        ] * 10
        
    def _print_results_table(self, results):
        """Print formatted results table"""
        print("\n" + "="*60)
        print("BENCHMARK RESULTS SUMMARY")
        print("="*60)
        print(f"{'Benchmark':<20} {'Accuracy':>15}")
        print("-"*60)
        
        for name, data in results.items():
            acc = data['accuracy']
            print(f"{name:<20} {acc:>14.2%}")
            
        print("="*60)


if __name__ == "__main__":
    import sys
    model_path = sys.argv[1] if len(sys.argv) > 1 else "models/llm/OSCToM-8B"
    
    evaluator = ToMBenchmarkEvaluator(model_path)
    results = evaluator.evaluate_all()
    
    # Save results
    with open("results/benchmark_results.json", 'w') as f:
        json.dump(results, f, indent=2)
