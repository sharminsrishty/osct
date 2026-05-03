"""
Generate knowledge distillation dataset from LLM teacher evaluations using Groq API.
This script uses Groq's free API to provide rich ToM evaluations for training surrogate models.
"""

import os
import sys
import json
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time

from dotenv import load_dotenv
load_dotenv()  # Load from .env file in current directory

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class LLMTeacher:
    """LLM teacher using Groq API for generating rich ToM evaluations."""
    
    
    def __init__(self):
        """
        Initialize LLM teacher with OpenRouter API (FREE Llama 3.3 70B).
        
        Get your free API key at: https://openrouter.ai/
        """
        try:
            from openai import OpenAI
        except ImportError:
            print("[ERROR] Error: openai package not installed")
            print("Install with: pip install openai")
            sys.exit(1)
        
        # Get OpenRouter API key from environment variable
        self.api_key = os.getenv("OPENROUTER_API_KEY", "")
        
        if not self.api_key:
            print("[ERROR] Error: OpenRouter API key not found!")
            print("\nPlease:")
            print("  1. Sign up at: https://openrouter.ai/")
            print("  2. Get your FREE API key from dashboard")
            print("  3. Set environment variable: set OPENROUTER_API_KEY=your_key")
            print("\nOR add your key to the .env file")
            sys.exit(1)
        
        # Initialize OpenRouter client
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key
        )
        
        # Use PAID Llama 3.3 70B model (faster, higher limits)
        self.model_name = "meta-llama/llama-3.3-70b-instruct"
        
        print(f"[OK] Using OpenRouter API with PAID Llama 3.3 70B")
        print(f"   Model: {self.model_name}")
        print(f"   Cost: ~$0.10 per 1M input tokens")
        
    def evaluate_tom(self, story, question, answer):
        """
        Get rich ToM evaluation from LLM via Groq API.
        
        Args:
            story: Story text
            question: Question about the story
            answer: Correct answer
            
        Returns:
            dict with 6 module-specific scores
        """
        prompt = f"""Analyze this Theory of Mind story and score 6 dimensions. Return ONLY valid JSON with complete decimal values.

STORY: {story}
QUESTION: {question}
ANSWER: {answer}

SCORING RULES (use range 0.00-1.00):
1. FALSE_BELIEF: 0.00-0.15=none | 0.20-0.40=weak | 0.50-0.70=clear | 0.75-0.90=strong | 0.95-1.00=extreme
2. TOM_DEPTH: 0.00=none | 0.33=1st-order | 0.67=2nd-order | 1.00=3rd-order+
3. DECEPTION: 0.00-0.15=none | 0.20-0.40=withholding | 0.50-0.70=lying | 0.75-0.90=strategic | 0.95-1.00=complex
4. SOCIAL_COMPLEXITY: 0.00-0.15=0-1 char | 0.25-0.35=2 chars | 0.45-0.60=3 chars | 0.65-0.80=4 chars | 0.85-1.00=5+ chars
5. TEMPORAL_COMPLEXITY: 0.00-0.15=single moment | 0.25-0.40=before/after | 0.50-0.70=multiple events | 0.75-0.90=complex | 0.95-1.00=very complex
6. OSCT_SCORE: 0.00-0.15=same knowledge | 0.25-0.40=slight gap | 0.50-0.70=clear gap | 0.75-0.90=strong gap | 0.95-1.00=extreme gap

CRITICAL: Every value MUST be a complete decimal number (e.g., 0.25, 0.50, 0.75). Never return incomplete values like "0." or empty values.

Return ONLY this exact JSON format (no extra text):
{{"false_belief": 0.00, "tom_depth": 0.00, "deception": 0.00, "social_complexity": 0.00, "temporal_complexity": 0.00, "osct_score": 0.00}}
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a Theory of Mind expert. Analyze carefully, use precise decimals, differentiate between stories. Return ONLY valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.6,
                max_tokens=250
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Extract JSON from response
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            if start_idx != -1 and end_idx > start_idx:
                json_str = response_text[start_idx:end_idx]
                
                # Repair common JSON formatting issues
                import re
                # Fix incomplete decimals like "0." -> "0.0"
                json_str = re.sub(r':\s*(\d+)\.\s*,', r': \1.0,', json_str)
                json_str = re.sub(r':\s*(\d+)\.\s*}', r': \1.0}', json_str)
                # Fix missing values like ": ," -> ": 0.5,"
                json_str = re.sub(r':\s*,', r': 0.5,', json_str)
                json_str = re.sub(r':\s*}', r': 0.5}', json_str)
                
                try:
                    evaluations = json.loads(json_str)
                except json.JSONDecodeError as json_err:
                    # Show what the API actually returned
                    print(f"\n[ERROR] JSON Parse Error!")
                    print(f"   Full API Response: {response_text}")
                    print(f"   Extracted JSON: {json_str}")
                    print(f"   Error: {json_err}")
                    print(f"   Retrying with default values...")
                    
                    # Use default values as fallback
                    evaluations = {
                        'false_belief': 0.5,
                        'tom_depth': 0.33,
                        'deception': 0.5,
                        'social_complexity': 0.5,
                        'temporal_complexity': 0.5,
                        'osct_score': 0.5
                    }

                
                # Ensure all required fields exist and are in valid range
                required_fields = ['false_belief', 'tom_depth', 'deception', 
                                 'social_complexity', 'temporal_complexity', 'osct_score']
                for field in required_fields:
                    if field not in evaluations:
                        evaluations[field] = 0.5  # Default
                    else:
                        # Clamp to [0, 1]
                        evaluations[field] = max(0.0, min(1.0, float(evaluations[field])))
                
                return evaluations
            else:
                print(f"\n[ERROR] No JSON found in response!")
                print(f"   Full API Response: {response_text}")
                raise ValueError("No JSON found in response")
                
        except Exception as e:
            error_msg = str(e)
            
            # Check if it's a rate limit error
            if "rate_limit" in error_msg.lower() or "429" in error_msg:
                # Try to extract reset time from error
                import time
                import re
                
                # Look for reset timestamp in error message
                reset_match = re.search(r"'X-RateLimit-Reset':\s*'(\d+)'", error_msg)
                if reset_match:
                    reset_timestamp = int(reset_match.group(1)) / 1000  # Convert from ms to seconds
                    current_time = time.time()
                    wait_time = max(reset_timestamp - current_time + 5, 65)  # Add 5 second buffer
                else:
                    wait_time = 65  # Default wait time
                
                print(f"\n[WARNING] Rate limit reached (16 requests/min)")
                print(f"   Waiting {int(wait_time)} seconds until rate limit resets...")
                
                # Show countdown
                for remaining in range(int(wait_time), 0, -10):
                    print(f"   {remaining} seconds remaining...", end='\r')
                    time.sleep(min(10, remaining))
                
                print(f"\n   Retrying...")
                return self.evaluate_tom(story, question, answer)
            
            # For other errors, raise to avoid bad data
            print(f"\n[ERROR] API call failed: {e}")
            print(f"Stopping to avoid adding invalid data.")
            raise


def create_distillation_dataset(
    data_path='data/exploretom_data.csv',
    output_path='data/llm_distillation_dataset.json',
    max_samples=None,
    num_workers=4
):
    """
    Create distillation dataset by evaluating stories with OpenRouter LLM (FREE Llama 3.3 70B).
    Uses multi-threading for faster processing.
    
    Args:
        data_path: Path to ExploreTom dataset
        output_path: Where to save distillation dataset
        max_samples: Maximum number of NEW samples to process from last ID (None = all remaining)
        num_workers: Number of parallel threads for API calls (default: 4)
    """
    print("="*80)
    print("Creating Knowledge Distillation Dataset (Multi-threaded)")
    print("="*80)
    
    # Load ExploreTom data
    print(f"\nLoading data from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Total samples in dataset: {len(df)}")
    
    # Create output directory
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Check if file exists and load existing data
    start_idx = 0
    distillation_data = []
    
    if os.path.exists(output_path):
        try:
            with open(output_path, 'r') as f:
                distillation_data = json.load(f)
            if distillation_data:
                # Find the maximum ID in existing data
                max_id = max(entry['id'] for entry in distillation_data)
                start_idx = max_id + 1
                print(f"\n[OK] Found existing data: {len(distillation_data)} samples (max ID: {max_id})")
                print(f"   Resuming from index {start_idx}")
        except (json.JSONDecodeError, FileNotFoundError):
            print("\n[WARNING] Existing file corrupted or empty, starting fresh")
            distillation_data = []
            start_idx = 0
    else:
        # Initialize with empty array
        with open(output_path, 'w') as f:
            json.dump([], f)
        print(f"\n[NOTE] Created new file: {output_path}")
    
    # Determine end index based on max_samples
    if max_samples:
        end_idx = min(start_idx + max_samples, len(df))
        print(f"\n[INFO] Processing {max_samples} samples from ID {start_idx} to {end_idx - 1}")
    else:
        end_idx = len(df)
        print(f"\n[INFO] Processing all remaining samples from ID {start_idx} to {end_idx - 1}")
    
    # Check if there's anything to process
    if start_idx >= len(df):
        print(f"\n[OK] All samples already processed! ({len(distillation_data)} total)")
        return distillation_data
    
    if start_idx >= end_idx:
        print(f"\n[OK] No new samples to process.")
        return distillation_data
    
    # Initialize OpenRouter LLM teacher
    teacher = LLMTeacher()
    
    # Thread-safe lock for writing to file
    file_lock = threading.Lock()
    
    # Progress tracking
    processed_count = 0
    progress_lock = threading.Lock()
    
    def process_sample(idx):
        """Process a single sample with LLM evaluation."""
        nonlocal processed_count
        
        row = df.iloc[idx]
        story = row['infilled_story']
        question = row.get('question', '')
        answer = row.get('answer', '')
        
        # Get LLM evaluation
        llm_eval = teacher.evaluate_tom(story, question, answer)
        
        # Create distillation entry
        entry = {
            "id": idx,
            "story": story,
            "question": question,
            "answer": answer,
            "original_nth_order": int(row['qprop=nth_order']),
            "original_difficulty": float({-1: 0.2, 1: 0.5, 2: 0.8}.get(row['qprop=nth_order'], 0.5)),
            "llm_evaluations": llm_eval
        }
        
        # Thread-safe append and save
        with file_lock:
            distillation_data.append(entry)
            
            # Save to file immediately
            with open(output_path, 'w') as f:
                json.dump(distillation_data, f, indent=2)
        
        # Update progress
        with progress_lock:
            processed_count += 1
            if processed_count % 10 == 0 or processed_count == (end_idx - start_idx):
                percent = processed_count / (end_idx - start_idx) * 100
                total_saved = len(distillation_data)
                print(f"  [{processed_count}/{end_idx - start_idx}] {percent:.1f}% complete - {total_saved} total stories saved")
        
        return entry
    
    print("\nGenerating LLM evaluations with multi-threading...")
    print(f"Workers: {num_workers}")
    print(f"Processing samples {start_idx} to {end_idx - 1}")
    print(f"Output: {output_path}")
    print("="*60)
    
    # Process samples in parallel
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # Submit all tasks
        futures = {executor.submit(process_sample, idx): idx for idx in range(start_idx, end_idx)}
        
        # Wait for completion
        for future in as_completed(futures):
            idx = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"\n[ERROR] Failed to process sample {idx}: {e}")
                # Re-raise to stop processing on error
                raise
    
    elapsed_time = time.time() - start_time
    samples_processed = end_idx - start_idx
    
    print(f"\n[OK] Distillation dataset saved to {output_path}")
    print(f"Total entries: {len(distillation_data)}")
    print(f"New samples processed: {samples_processed}")
    print(f"Time elapsed: {elapsed_time:.1f}s ({samples_processed/elapsed_time:.2f} samples/sec)")
    
    # Print statistics
    print("\n" + "="*80)
    print("Dataset Statistics")
    print("="*80)
    
    false_belief_scores = [d['llm_evaluations']['false_belief'] for d in distillation_data]
    tom_depth_scores = [d['llm_evaluations']['tom_depth'] for d in distillation_data]
    deception_scores = [d['llm_evaluations']['deception'] for d in distillation_data]
    social_scores = [d['llm_evaluations']['social_complexity'] for d in distillation_data]
    temporal_scores = [d['llm_evaluations']['temporal_complexity'] for d in distillation_data]
    osct_scores = [d['llm_evaluations']['osct_score'] for d in distillation_data]
    
    print(f"False Belief:        Mean={sum(false_belief_scores)/len(false_belief_scores):.3f}, "
          f"Min={min(false_belief_scores):.3f}, Max={max(false_belief_scores):.3f}")
    print(f"ToM Depth:           Mean={sum(tom_depth_scores)/len(tom_depth_scores):.3f}, "
          f"Min={min(tom_depth_scores):.3f}, Max={max(tom_depth_scores):.3f}")
    print(f"Deception:           Mean={sum(deception_scores)/len(deception_scores):.3f}, "
          f"Min={min(deception_scores):.3f}, Max={max(deception_scores):.3f}")
    print(f"Social Complexity:   Mean={sum(social_scores)/len(social_scores):.3f}, "
          f"Min={min(social_scores):.3f}, Max={max(social_scores):.3f}")
    print(f"Temporal Complexity: Mean={sum(temporal_scores)/len(temporal_scores):.3f}, "
          f"Min={min(temporal_scores):.3f}, Max={max(temporal_scores):.3f}")
    print(f"OSCT Score:          Mean={sum(osct_scores)/len(osct_scores):.3f}, "
          f"Min={min(osct_scores):.3f}, Max={max(osct_scores):.3f} [STAR]")
    
    return distillation_data


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Create distillation dataset using OpenRouter FREE Llama 3.3 70B (Multi-threaded)')
    parser.add_argument('--data', default='data/exploretom_data.csv', help='Path to ExploreTom data')
    parser.add_argument('--output', default='data/llm_distillation_dataset.json',
                       help='Output path for distillation dataset')
    parser.add_argument('--max_samples', type=int, default=100,
                       help='Maximum NEW samples to process from last ID (default: 100)')
    parser.add_argument('--workers', type=int, default=4,
                       help='Number of parallel worker threads (default: 4)')
    
    args = parser.parse_args()
    
    create_distillation_dataset(
        data_path=args.data,
        output_path=args.output,
        max_samples=args.max_samples,
        num_workers=args.workers
    )
