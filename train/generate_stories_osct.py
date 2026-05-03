import os
import sys
import json
import yaml
import argparse
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import re

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from stable_baselines3 import PPO, A2C, DQN
from sb3_contrib import RecurrentPPO, QRDQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from train.rl_environment import ToMStoryEnv
from dsl_extended import ExtendedToMDSL
from question_generator import ToMQuestionGenerator
from surrogate.inference import ToMInference


class StoryGenerationPipeline:
    """
    Complete pipeline for generating complex ToM stories:
    1. Use RL agent to generate high-complexity DSL states
    2. Extract story and questions from DSL
    3. Enhance story with Llama 70B (via OpenRouter)
    4. Verify complexity with surrogate model
    """
    
    def __init__(self, config_path="config/pipeline_config.yaml"):
        """Initialize pipeline with config"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.config_path = config_path
        
        # Load surrogate model
        surrogate_path = self.config.get('paths', {}).get('surrogate_model', 'models/surrogate/all_modules.pt')
        try:
            self.surrogate = ToMInference.get_instance(checkpoint_path=surrogate_path)
            print(f"[OK] Loaded surrogate model from {surrogate_path}")
        except Exception as e:
            print(f"[ERROR] Failed to load surrogate model: {e}")
            self.surrogate = None
        
        # Load optimized RL model
        self.rl_model = None
        self.algorithm = None
        self.load_rl_model()
        
        # Initialize OpenRouter client for Llama 70B
        self.llm_client = None
        self.setup_llm_client()
    
    
    def load_rl_model(self):
        """Load the optimized RL model"""
        algorithm = self.config.get('hyperparameter_tuning', {}).get('best_algorithm', 'PPO')
        self.algorithm = algorithm
        
        # Check if explicit model path is specified in config
        explicit_path = self.config.get('story_generation', {}).get('rl_model_path', '')
        
        if explicit_path and os.path.exists(explicit_path):
            # Use explicitly specified model
            model_paths = [explicit_path]
            print(f"[INFO] Using explicit model path from config: {explicit_path}")
        else:
            # Auto-detect: Try to load optimized model first, fallback to best model
            model_paths = [
                f"models/rl/{algorithm}/optimized/{algorithm.lower()}_optimized_final.zip",
                f"models/rl/{algorithm}/optimized/best_model.zip",
                f"models/rl/{algorithm}/{algorithm.lower()}_tom_agent_final.zip"
            ]
        
        algo_classes = {
            'PPO': PPO,
            'A2C': A2C,
            'DQN': DQN,
            'RecurrentPPO': RecurrentPPO,
            'QRDQN': QRDQN
        }
        
        model_class = algo_classes.get(algorithm)
        if not model_class:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        for model_path in model_paths:
            if os.path.exists(model_path):
                try:
                    self.rl_model = model_class.load(model_path)
                    print(f"[OK] Loaded RL model from {model_path}")
                    return
                except Exception as e:
                    print(f"[WARN] Failed to load {model_path}: {e}")
                    continue
        
        raise FileNotFoundError(f"Could not find trained RL model for {algorithm}")
    
    def setup_llm_client(self):
        """Setup OpenRouter client for Llama 70B"""
        try:
            from openai import OpenAI
        except ImportError:
            print("[ERROR] openai package not installed")
            print("   Install with: pip install openai")
            return
        
        # Get OpenRouter API key from environment variable
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        
        if not api_key:
            print("[WARN] OPENROUTER_API_KEY not found in environment")
            print("\nPlease:")
            print("  1. Sign up at: https://openrouter.ai/")
            print("  2. Get your API key from dashboard")
            print("  3. Set environment variable: set OPENROUTER_API_KEY=your_key")
            print("\nOR add to .env file in train/ directory")
            print("\n[WARN] Story enhancement will be skipped without API key")
            return
        
        try:
            # Initialize OpenRouter client
            self.llm_client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=api_key
            )
            
            # Use Llama 3.3 70B model from config if available
            self.model_name = self.config.get('story_generation', {}).get('llm_model', "meta-llama/llama-3.3-70b-instruct")
            self.llm_temp = self.config.get('story_generation', {}).get('llm_temperature', 0.7)
            self.llm_max_tokens = self.config.get('story_generation', {}).get('llm_max_tokens', 2000)
            
            print("[OK] OpenRouter client initialized")
            print(f"   Model: {self.model_name}")
            print(f"   Cost: ~$0.10 per 1M input tokens")
        except Exception as e:
            print(f"[ERROR] Failed to initialize OpenRouter client: {e}")
            self.llm_client = None
    
    
    def generate_rl_story(self, env):
        """
        Use RL agent to generate a complex story
        Returns: DSL state with story
        """
        obs = env.reset()
        done = False
        
        while not done:
            action, _ = self.rl_model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
        
        # Get the DSL state from environment
        dsl_state = env.envs[0].dsl
        return dsl_state
    
    def extract_story_and_questions(self, dsl_state):
        """
        Extract story text and questions from DSL state
        Returns: (story_text, questions_list, hardness_features)
        """
        # Get story text
        story_text = "\n".join(dsl_state.story_script)
        
        # Generate questions
        qgen = ToMQuestionGenerator(dsl_state)
        questions = qgen.generate_all_questions(max_per_type=3)
        
        # Extract hardness features
        hardness_features = {}
        if questions:
            # Use first question for overall hardness
            q, a, tom_order = questions[0]
            hardness_features = qgen.get_hardness_features(q, a, tom_order)
        
        return story_text, questions, hardness_features
    
    def evaluate_story_complexity(self, story_text):
        """
        Use surrogate model to evaluate story complexity
        Returns: complexity scores dict
        """
        if not self.surrogate or not story_text.strip():
            return None
        
        try:
            scores = self.surrogate.predict(story_text)
            
            # Calculate overall hardness
            hardness = (
                scores['osct_detector'] * 0.4 +
                scores['tom_depth'] * 0.3 +
                scores['deception'] * 0.15 +
                scores['social_complexity'] * 0.075 +
                scores['temporal_complexity'] * 0.075
            )
            
            scores['overall_hardness'] = hardness
            return scores
        except Exception as e:
            print(f"[WARN] Surrogate evaluation failed: {e}")
            return None
    
    def enhance_story_with_llama(self, story_text, questions, complexity_scores):
        """
        Use Llama 70B (via OpenRouter) to enhance the story for maximum complexity
        Returns: (enhanced_story_text, parsed_questions, parsed_scores)
        """
        if not self.llm_client:
            print("[WARN] LLM client not available, returning original story")
            return story_text, [], None
        
        # Create prompt for Llama 70B
        prompt = self._create_enhancement_prompt(story_text, questions, complexity_scores)
        
        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert at creating complex Theory of Mind scenarios that challenge both humans and AI systems."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.llm_temp,
                max_tokens=self.llm_max_tokens
            )
            
            full_content = response.choices[0].message.content
            
            # Parse story, questions, and scores
            enhanced_story = full_content
            parsed_questions = []
            parsed_scores = {}
            
            if "---STORY---" in full_content:
                # Use regex to find sections reliably even if tags are slightly malformed
                story_match = re.search(r"---STORY---(.*?)---QUESTIONS---", full_content, re.DOTALL | re.IGNORECASE)
                if story_match:
                    enhanced_story = story_match.group(1).strip()
                
                # Parse questions
                q_section = ""
                q_match = re.search(r"---QUESTIONS---(.*?)---SCORES---", full_content, re.DOTALL | re.IGNORECASE)
                if q_match:
                    q_section = q_match.group(1).strip()
                else:
                    # Fallback: everything after ---QUESTIONS---
                    if "---QUESTIONS---" in full_content:
                        q_section = full_content.split("---QUESTIONS---")[1].strip()
                
                if q_section:
                    # Robust question parsing: look for lines with question-like patterns
                    for line in q_section.split("\n"):
                        line = line.strip()
                        if not line: continue
                        
                        # 1. Try Structured Format: Q | A | Order
                        if "|" in line:
                            parts = [p.strip() for p in line.split("|")]
                            if len(parts) >= 2:
                                q_text = parts[0]
                                if ". " in q_text[:5]: q_text = q_text.split(". ", 1)[1]
                                
                                # Find order in the line if not explicitly at index 2
                                order_match = re.search(r"(\d)", line[-10:]) # Check end of line
                                tom_order = int(order_match.group(1)) if order_match else 3
                                
                                parsed_questions.append({
                                    'question': q_text,
                                    'answer': parts[1],
                                    'tom_order': tom_order
                                })
                                continue
                        
                        # 2. Fallback: Question? Answer: X [Order Y]
                        if "?" in line:
                            try:
                                q_text = line.split("?")[0].strip() + "?"
                                if ". " in q_text[:10]: q_text = q_text.split(". ", 1)[1]
                                
                                ans_match = re.search(r"(?:Answer|A):\s*(.*?)(?:\[|\||$)", line, re.IGNORECASE)
                                tom_match = re.search(r"(\d)(?:st|nd|rd|th)?\s*order", line, re.IGNORECASE)
                                
                                parsed_questions.append({
                                    'question': q_text,
                                    'answer': ans_match.group(1).strip() if ans_match else "See story",
                                    'tom_order': int(tom_match.group(1)) if tom_match else 3
                                })
                            except: continue

                # Parse scores
                s_section = ""
                s_match = re.search(r"---SCORES---(.*)", full_content, re.DOTALL | re.IGNORECASE)
                if s_match:
                    s_section = s_match.group(1).strip()
                
                if s_section:
                    scores_found = re.findall(r'(\w+):\s*\[?(0\.\d+)\]?', s_section)
                    for key, val in scores_found:
                        parsed_scores[key] = float(val)
            
            # Final fallback: If questions still empty but we have scores, 
            # we at least succeeded in structured output, just the line-format failed.
            if not parsed_questions and "---QUESTIONS---" in full_content:
                print(f"[WARN] Failed to parse specific items in ---QUESTIONS--- section for a story.")
            
            return enhanced_story, parsed_questions, parsed_scores
            
        except Exception as e:
            # Check if it's a rate limit error
            error_msg = str(e)
            if "rate_limit" in error_msg.lower() or "429" in error_msg:
                import time
                reset_match = re.search(r"'X-RateLimit-Reset':\s*'(\d+)'", error_msg)
                if reset_match:
                    reset_timestamp = int(reset_match.group(1)) / 1000
                    wait_time = max(reset_timestamp - time.time() + 5, 65)
                else: wait_time = 65
                print(f"\n⚠️  Rate limit reached. Waiting {int(wait_time)}s...")
                time.sleep(wait_time)
                return self.enhance_story_with_llama(story_text, questions, complexity_scores)
            
            print(f"[ERROR] Llama 70B enhancement failed: {e}")
            return story_text, [], None
    
    
    def _create_enhancement_prompt(self, story_text, questions, complexity_scores):
        """Create prompt for Llama 70B to enhance the story with OSCT complexity"""
        
        # Format complexity scores
        if complexity_scores:
            scores_text = "\n".join([
                f"- {key}: {value:.3f}"
                for key, value in complexity_scores.items()
            ])
        else:
            scores_text = "Not available"
        
        prompt = f"""Create EXTREME ToM complexity. Current: {complexity_scores.get('overall_hardness', 0.5):.2f}/1.0 → Target: 0.85+

ORIGINAL: {story_text}

MANDATORY (include ALL):
1. Knowledge Gaps (0.9+): Every character believes different things about same facts. 3+ conflicting belief layers.
2. Asymmetric Info (0.8+): A observes B secretly. C knows A watches B, but A/B don't know C knows. Add hidden observations.
3. 4th-Order ToM (1.0): "A thinks B believes C thinks D believes X" - minimum 4 levels deep.
4. Deception (0.9+): Multiple lies, double/triple bluffs, misinformation chains.
5. Social (0.9+): 4-5 characters, each with secret knowledge, hidden agendas.
6. Temporal (0.8+): Non-linear events, conflicting memories.

RULES:
- 2-3x longer (400-600 words)
- Keep same characters/objects
- Logically consistent
- Make tracking who-knows-what nearly impossible

OUTPUT FORMAT (MANDATORY):
---STORY---
[Enhanced story text]

---QUESTIONS---
1. [Question text] | [Answer] | [ToM Order 1-4]
2. [Question text] | [Answer] | [ToM Order 1-4]
... (Generate 5 complex questions)

---SCORES---
- false_belief: [0.0-1.0]
- tom_depth: [0.0-1.0]
- deception: [0.0-1.0]
- social_complexity: [0.0-1.0]
- temporal_complexity: [0.0-1.0]
- osct_detector: [0.0-1.0]
- overall_hardness: [0.0-1.0]
"""

        return prompt

    def get_difficulty_label(self, score):
        """Map complexity score (0-1) to 5-level difficulty label (FIXED thresholds)"""
        if score < 0.2:
            return "Easiest"
        elif score < 0.4:
            return "Easy"
        elif score < 0.6:
            return "Medium"
        elif score < 0.8:
            return "Hard"
        else:
            return "Hardest"
    
    def get_difficulty_label_adaptive(self, score, all_scores):
        """Map complexity score using ADAPTIVE percentile-based thresholds
        
        Args:
            score: The complexity score to label
            all_scores: List of all scores in the dataset (for percentile calculation)
        
        Returns:
            Difficulty label based on percentile ranking
        """
        # Fallback to fixed thresholds if not enough data
        if not all_scores or len(all_scores) < 10:
            return self.get_difficulty_label(score)
        
        # Calculate percentile thresholds
        p20 = np.percentile(all_scores, 20)
        p40 = np.percentile(all_scores, 40)
        p60 = np.percentile(all_scores, 60)
        p80 = np.percentile(all_scores, 80)
        
        # Assign label based on percentile
        if score < p20:
            return "Easiest"
        elif score < p40:
            return "Easy"
        elif score < p60:
            return "Medium"
        elif score < p80:
            return "Hard"
        else:
            return "Hardest"
    
    def generate_stories(self, num_stories=100, output_dir="data/rl_generated", num_workers=4, use_adaptive_labels=True):
        """
        Generate multiple enhanced stories with parallel workers
        Auto-resumes from last story ID in osct_dataset.json
        
        Args:
            num_stories: Number of NEW stories to generate
            output_dir: Directory to save generated stories (defaults to config)
            num_workers: Number of parallel workers for LLM enhancement (default: 4)
            use_adaptive_labels: Use percentile-based adaptive labels (default: True)
        """
        # Load output_dir from config if not provided
        if output_dir == "data/rl_generated":
            output_dir = self.config.get('story_generation', {}).get('output_dir', "data/rl_generation")
            
        os.makedirs(output_dir, exist_ok=True)
        
        # Single dataset file
        dataset_path = os.path.join(output_dir, "osct_dataset.json")
        
        # Load existing stories or create new list
        existing_stories = []
        start_id = 1
        
        if os.path.exists(dataset_path):
            try:
                with open(dataset_path, 'r') as f:
                    existing_stories = json.load(f)
                
                if existing_stories:
                    # Find the maximum story_id
                    max_id = max(story['story_id'] for story in existing_stories)
                    start_id = max_id + 1
                    print(f"[INFO] Found existing dataset: {len(existing_stories)} stories")
                    print(f"   Last story ID: {max_id}")
                    print(f"   Resuming from ID: {start_id}")
                else:
                    print(f"[INFO] Found empty dataset file")
            except (json.JSONDecodeError, KeyError) as e:
                print(f"[WARN] Error reading dataset: {e}")
                print(f"   Starting fresh from ID 1")
                existing_stories = []
                start_id = 1
        else:
            print(f"[INFO] Creating new dataset: {dataset_path}")
        
        print("\n" + "="*70)
        print(f"STORY GENERATION PIPELINE")
        print("="*70)
        print(f"Generating: {num_stories} new stories")
        print(f"Starting from ID: {start_id}")
        print(f"Ending at ID: {start_id + num_stories - 1}")
        print(f"Total after completion: {len(existing_stories) + num_stories} stories")
        print("="*70)
        
        # Create environment
        env = DummyVecEnv([lambda: ToMStoryEnv(config_path=self.config_path)])
        
        # Check if we need VecNormalize
        use_vec_normalize = self.algorithm in ['PPO', 'A2C', 'RecurrentPPO']
        if use_vec_normalize:
            # Try to load normalization stats
            norm_path = f"models/rl/{self.algorithm}/optimized/vec_normalize_final.pkl"
            if os.path.exists(norm_path):
                env = VecNormalize.load(norm_path, env)
                env.training = False
                print(f"[OK] Loaded VecNormalize from {norm_path}")
            else:
                env = VecNormalize(env, norm_obs=True, norm_reward=True, training=False)
                print("[WARN] Using fresh VecNormalize (stats not found)")
        
        # Thread-safe structures
        new_stories = []
        file_lock = threading.Lock()
        progress_lock = threading.Lock()
        processed_count = [0]  # Use list for mutability in nested function
        all_hardness_scores = []  # Track all scores for adaptive labeling
        
        def generate_single_story(i):
            """Generate a single story (called by worker threads)"""
            story_id = start_id + i
            
            try:
                # 1. Generate RL story
                dsl_state = self.generate_rl_story(env)
                
                # 2. Extract story and questions
                story_text, questions, hardness_features = self.extract_story_and_questions(dsl_state)
                
                # 3. Evaluate complexity (optional, for monitoring)
                complexity_before = self.evaluate_story_complexity(story_text)
                
                # 4. Enhance with Llama 70B (this is the slow part - parallelized)
                enhanced_story, parsed_questions, parsed_scores = self.enhance_story_with_llama(story_text, questions, complexity_before)
                
                # 5. Evaluate final complexity of enhanced story
                # Use LLM scores if available (more accurate for long stories), fallback to truncated surrogate
                complexity_after = self.evaluate_story_complexity(enhanced_story)
                
                if parsed_scores:
                    # Update complexity_after with LLM's own high-res evaluation
                    for key, val in parsed_scores.items():
                        if key in complexity_after:
                            complexity_after[key] = val
                    complexity_after['overall_hardness'] = parsed_scores.get('overall_hardness', 
                                                           complexity_after.get('overall_hardness', 0.0))
                
                final_hardness = complexity_after.get('overall_hardness', 0.0) if complexity_after else 0.0
                
                # Store score for adaptive labeling (will label after all stories generated)
                with file_lock:
                    all_hardness_scores.append(final_hardness)
                
                # 6. Create story data (label will be added later if adaptive)
                story_data = {
                    'story_id': story_id,
                    'original_story': story_text,
                    'enhanced_story': enhanced_story,
                    'questions': parsed_questions if parsed_questions else [
                        {'question': q, 'answer': a, 'tom_order': tom_order}
                        for q, a, tom_order in questions
                    ],
                    'complexity_metrics': {
                        'before_enhancement': complexity_before,
                        'after_enhancement': complexity_after,
                        'final_hardness': final_hardness,
                        'difficulty_label': None  # Will be set after all stories generated
                    },
                    'metadata': {
                        'algorithm': self.algorithm,
                        'generation_date': datetime.now().isoformat()
                    }
                }
                
                # Thread-safe append and save
                with file_lock:
                    new_stories.append(story_data)
                    
                    # Save incrementally every 10 stories
                    if len(new_stories) % 10 == 0:
                        all_stories = existing_stories + new_stories
                        with open(dataset_path, 'w') as f:
                            json.dump(all_stories, f, indent=2)
                        print(f"\n[CHECKPOINT] Saved {len(all_stories)} total stories (ID {start_id} to {story_id})")
                
                # Update progress
                with progress_lock:
                    processed_count[0] += 1
                    print(f"  [{processed_count[0]}/{num_stories}] Story {story_id} | Score: {final_hardness:.3f}")
                
                return story_data
                
            except Exception as e:
                print(f"\n[ERROR] Error generating story {story_id}: {e}")
                return None
        
        # Generate stories in parallel using ThreadPoolExecutor
        print(f"\n[INFO] Using {num_workers} parallel workers for LLM enhancement")
        print(f"[INFO] This will speed up generation by ~{num_workers}x")
        print("="*70)
        
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks
            futures = {executor.submit(generate_single_story, i): i for i in range(num_stories)}
            
            # Wait for completion
            for future in as_completed(futures):
                i = futures[future]
                try:
                    result = future.result()
                    if result is None:
                        print(f"[WARN] Story {start_id + i} failed, continuing...")
                except Exception as e:
                    print(f"\n[ERROR] Failed to process story {start_id + i}: {e}")
        
        # Apply adaptive labels if enabled
        if use_adaptive_labels and all_hardness_scores:
            print(f"\n[INFO] Applying adaptive percentile-based labels...")
            print(f"[INFO] Score range: {min(all_hardness_scores):.3f} - {max(all_hardness_scores):.3f}")
            
            # Calculate percentiles
            p20 = np.percentile(all_hardness_scores, 20)
            p40 = np.percentile(all_hardness_scores, 40)
            p60 = np.percentile(all_hardness_scores, 60)
            p80 = np.percentile(all_hardness_scores, 80)
            
            print(f"[INFO] Percentile thresholds:")
            print(f"  Easiest/Easy:   < {p20:.3f}")
            print(f"  Easy/Medium:    < {p40:.3f}")
            print(f"  Medium/Hard:    < {p60:.3f}")
            print(f"  Hard/Hardest:   < {p80:.3f}")
            
            # Apply labels to all new stories
            for story in new_stories:
                score = story['complexity_metrics']['final_hardness']
                label = self.get_difficulty_label_adaptive(score, all_hardness_scores)
                story['complexity_metrics']['difficulty_label'] = label
                print(f"  Story {story['story_id']}: {score:.3f} -> {label}")
        
        # Final save - combine existing and new stories
        all_stories = existing_stories + new_stories
        with open(dataset_path, 'w') as f:
            json.dump(all_stories, f, indent=2)
        
        # Generate summary
        self.generate_summary(all_stories, output_dir)
        
        print("\n" + "="*70)
        print("[OK] STORY GENERATION COMPLETE!")
        print("="*70)
        print(f"New stories generated: {len(new_stories)}")
        print(f"Total stories in dataset: {len(all_stories)}")
        print(f"Dataset saved to: {dataset_path}")
        print("="*70)
        
        return all_stories
    
    def generate_summary(self, stories, output_dir):
        """Generate summary statistics"""
        if not stories:
            return
        
        # Calculate statistics
        total_stories = len(stories)
        
        # ToM order distribution
        tom_orders = []
        for story in stories:
            for q in story['questions']:
                tom_orders.append(q['tom_order'])
        
        tom_distribution = {
            order: tom_orders.count(order)
            for order in range(1, 5)
        }
        
        summary = {
            'total_stories': total_stories,
            'algorithm_used': self.algorithm,
            'tom_order_distribution': tom_distribution,
            'generation_date': datetime.now().isoformat()
        }
        
        summary_path = os.path.join(output_dir, 'generation_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"[STATS] Summary saved to: {summary_path}")
        print(f"\n[STATS] Statistics:")
        print(f"   ToM order distribution: {tom_distribution}")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Generate stories with Llama 70B enhancement")
    parser.add_argument("--num-stories", type=int, default=100,
                        help="Number of stories to generate (default: 100)")
    parser.add_argument("--output-dir", type=str, default="data/llama_generated",
                        help="Output directory for generated stories")
    parser.add_argument("--config", type=str, default="config/pipeline_config.yaml",
                        help="Path to pipeline config file")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of parallel workers for LLM enhancement (default: 4)")
    
    args = parser.parse_args()
    
    # Load config to get defaults
    config_path = args.config
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        gen_config = config.get('story_generation', {})
    except Exception as e:
        print(f"⚠️  Could not load config from {config_path}: {e}")
        gen_config = {}
    
    # Override defaults with config if they weren't explicitly provided
    num_stories = args.num_stories if args.num_stories != 100 else gen_config.get('num_stories', 100)
    output_dir = args.output_dir if args.output_dir != "data/llama_generated" else gen_config.get('output_dir', "data/osct_stories")
    num_workers = args.workers if hasattr(args, 'workers') else 4
    
    # Create pipeline
    pipeline = StoryGenerationPipeline(config_path=args.config)
    
    # Generate stories
    stories = pipeline.generate_stories(
        num_stories=num_stories,
        output_dir=output_dir,
        num_workers=num_workers
    )
    
    print("\n[OK] Pipeline complete!")
    print(f"Generated {len(stories)} enhanced stories")


if __name__ == "__main__":
    main()
