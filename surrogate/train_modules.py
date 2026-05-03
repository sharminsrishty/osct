"""
Unified Training Script for All 5 Compositional ToM Modules
Trains all modules sequentially from one command.
"""

import os
import sys
import json
import argparse
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# Add project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from surrogate.modules.false_belief import FalseBeliefDetector, extract_false_belief_labels
from surrogate.modules.tom_depth import ToMDepthClassifier, extract_tom_depth_labels
from surrogate.modules.deception import DeceptionScorer, extract_deception_labels
from surrogate.modules.social_complexity import SocialComplexityScorer, extract_social_labels
from surrogate.modules.temporal_complexity import TemporalComplexityScorer, extract_temporal_labels
from surrogate.modules.osct_detector import OSCTDetector, extract_osct_labels


def load_data(data_path, max_samples=None):
    """Load LLM distillation dataset."""
    import os
    file_size_mb = os.path.getsize(data_path) / (1024 * 1024)
    print(f"Loading data from {data_path}...")
    print(f"File size: {file_size_mb:.1f} MB - this may take 30-60 seconds...")
    
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    if max_samples and max_samples < len(data):
        print(f"[WARNING] Limiting to first {max_samples} samples (out of {len(data)})")
        data = data[:max_samples]
    
    print(f"[OK] Loaded {len(data)} samples\n")
    return data


def train_all_modules(data_path, output_dir='models', 
                      epochs=5, batch_size=16, max_samples=None):
    """
    Train all 5 compositional ToM modules.
    
    Args:
        data_path: Path to LLM distillation dataset
        output_dir: Directory to save checkpoints
        epochs: Training epochs per module
        batch_size: Batch size
    """
    print("="*80)
    print("TRAINING ALL 5 COMPOSITIONAL TOM MODULES")
    print("="*80)
    
    # Load data
    llm_data = load_data(data_path, max_samples=max_samples)
    
    if len(llm_data) < 200:
        print(f"[WARNING] Only {len(llm_data)} samples. Recommended: 300+")
        print("Models may underfit with limited data.\n")
    
    os.makedirs(output_dir, exist_ok=True)
    results = {}
    all_module_states = {}  # Dictionary to store all module state_dicts
    
    # ========== MODULE 1: FALSE BELIEF ==========
    print("\n" + "="*80)
    print("MODULE 1/5: False Belief Detector")
    print("="*80)
    
    print("Extracting false belief labels from dataset...")
    stories, labels = extract_false_belief_labels(llm_data)
    print(f"[OK] Extracted {len(stories)} stories")
    
    # Split: 80% train, 10% val, 10% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        stories, labels, test_size=0.10, random_state=42, stratify=labels
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.111, random_state=42, stratify=y_temp  # 0.111 of 0.90 = 0.10 of total
    )
    
    print(f"Training: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    module1 = FalseBeliefDetector()
    module1.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
    
    # Evaluate
    y_pred_probs = module1.predict_batch(X_test)
    y_pred = (y_pred_probs > 0.5).astype(int)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n[OK] Module 1 Accuracy: {accuracy:.3f}")
    results['false_belief'] = {'accuracy': float(accuracy)}
    all_module_states['false_belief'] = module1.model.state_dict()
    del module1
    
    # ========== MODULE 2: TOM DEPTH ==========
    print("\n" + "="*80)
    print("MODULE 2/5: ToM Depth Classifier")
    print("="*80)
    
    stories, labels = extract_tom_depth_labels(llm_data)
    X_temp, X_test, y_temp, y_test = train_test_split(
        stories, labels, test_size=0.10, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.111, random_state=42
    )
    
    print(f"Training: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    module2 = ToMDepthClassifier()
    module2.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
    
    # Evaluate
    y_pred = module2.predict_batch(X_test)
    # Convert predictions back to classes for accuracy calculation
    y_pred_classes = np.round(y_pred * 3).astype(int)
    y_pred_classes = np.clip(y_pred_classes, 0, 3)
    accuracy = accuracy_score(y_test, y_pred_classes)
    
    print(f"\n[OK] Module 2 Accuracy: {accuracy:.3f}")
    results['tom_depth'] = {'accuracy': float(accuracy)}
    all_module_states['tom_depth'] = module2.model.state_dict()
    del module2
    
    # ========== MODULE 3: DECEPTION ==========
    print("\n" + "="*80)
    print("MODULE 3/5: Deception Scorer")
    print("="*80)
    
    stories, labels = extract_deception_labels(llm_data)
    X_temp, X_test, y_temp, y_test = train_test_split(
        stories, labels, test_size=0.10, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.111, random_state=42
    )
    
    print(f"Training: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    module3 = DeceptionScorer()
    module3.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
    
    # Evaluate
    y_pred = module3.predict_batch(X_test)
    y_pred_classes = np.round(y_pred * 10 / 2).astype(int)  # Convert 0.1,0.3,0.5,0.7,0.9 back to 0,1,2,3,4
    y_pred_classes = np.clip(y_pred_classes, 0, 4)
    accuracy = accuracy_score(y_test, y_pred_classes)
    
    print(f"\n[OK] Module 3 Accuracy: {accuracy:.3f}")
    results['deception'] = {'accuracy': float(accuracy)}
    all_module_states['deception'] = module3.model.state_dict()
    del module3
    
    # ========== MODULE 4: SOCIAL COMPLEXITY ==========
    print("\n" + "="*80)
    print("MODULE 4/5: Social Complexity Scorer")
    print("="*80)
    
    stories, labels = extract_social_labels(llm_data)
    X_temp, X_test, y_temp, y_test = train_test_split(
        stories, labels, test_size=0.10, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.111, random_state=42
    )
    
    print(f"Training: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    module4 = SocialComplexityScorer()
    module4.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
    
    # Evaluate
    y_pred = module4.predict_batch(X_test)
    y_pred_classes = np.round(y_pred * 10 / 2).astype(int)
    y_pred_classes = np.clip(y_pred_classes, 0, 4)
    accuracy = accuracy_score(y_test, y_pred_classes)
    
    print(f"\n[OK] Module 4 Accuracy: {accuracy:.3f}")
    results['social_complexity'] = {'accuracy': float(accuracy)}
    all_module_states['social_complexity'] = module4.model.state_dict()
    del module4
    
    # ========== MODULE 5: TEMPORAL COMPLEXITY ==========
    print("\n" + "="*80)
    print("MODULE 5/5: Temporal Complexity Scorer")
    print("="*80)
    
    stories, labels = extract_temporal_labels(llm_data)
    X_temp, X_test, y_temp, y_test = train_test_split(
        stories, labels, test_size=0.10, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.111, random_state=42
    )
    
    print(f"Training: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    module5 = TemporalComplexityScorer()
    module5.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
    
    # Evaluate
    y_pred = module5.predict_batch(X_test)
    y_pred_classes = np.round(y_pred * 10 / 2).astype(int)
    y_pred_classes = np.clip(y_pred_classes, 0, 4)
    accuracy = accuracy_score(y_test, y_pred_classes)
    
    print(f"\n[OK] Module 5 Accuracy: {accuracy:.3f}")
    results['temporal_complexity'] = {'accuracy': float(accuracy)}
    all_module_states['temporal_complexity'] = module5.model.state_dict()
    del module5
    
    # ========== MODULE 6: OSCT (OBSERVER-SELF CONFLICT) ==========
    print("\n" + "="*80)
    print("MODULE 6/6: OSCT Detector (Research Focus)")
    print("="*80)
    
    stories, labels = extract_osct_labels(llm_data)
    X_temp, X_test, y_temp, y_test = train_test_split(
        stories, labels, test_size=0.10, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.111, random_state=42
    )
    
    print(f"Training: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    module6 = OSCTDetector()
    module6.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
    
    # Evaluate
    y_pred = module6.predict_batch(X_test)
    y_pred_classes = np.round(y_pred * 10 / 2).astype(int)
    y_pred_classes = np.clip(y_pred_classes, 0, 4)
    accuracy = accuracy_score(y_test, y_pred_classes)
    
    print(f"\n[OK] Module 6 Accuracy: {accuracy:.3f}")
    results['osct_detector'] = {'accuracy': float(accuracy)}
    all_module_states['osct_detector'] = module6.model.state_dict()
    del module6
    
    # ========== SUMMARY ==========
    print("\n" + "="*80)
    print("TRAINING COMPLETE - ALL 6 MODULES")
    print("="*80)
    
    print("\nModule Performance:")
    print(f"  1. False Belief:        Accuracy = {results['false_belief']['accuracy']:.3f}")
    print(f"  2. ToM Depth:           Accuracy = {results['tom_depth']['accuracy']:.3f}")
    print(f"  3. Deception:           Accuracy = {results['deception']['accuracy']:.3f}")
    print(f"  4. Social Complexity:   Accuracy = {results['social_complexity']['accuracy']:.3f}")
    print(f"  5. Temporal Complexity: Accuracy = {results['temporal_complexity']['accuracy']:.3f}")
    print(f"  6. OSCT Detector:       Accuracy = {results['osct_detector']['accuracy']:.3f} [STAR] (Research Focus)")
    
    # Save unified checkpoint with all modules
    import datetime
    unified_checkpoint = {
        'modules': all_module_states,
        'results': results,
        'metadata': {
            'timestamp': datetime.datetime.now().isoformat(),
            'num_samples': len(llm_data),
            'epochs': epochs,
            'batch_size': batch_size
        }
    }
    
    unified_path = os.path.join(output_dir, 'all_modules.pt')
    torch.save(unified_checkpoint, unified_path)
    print(f"\n[OK] Unified checkpoint saved to: {unified_path}")
    
    # Save results JSON
    results_path = os.path.join(output_dir, 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"[OK] Results saved to: {results_path}")
    print(f"\nAll 6 modules saved in unified checkpoint: {unified_path}")
    print("Load with: from surrogate.inference import ToMInference")
    print("           model = ToMInference(checkpoint_path='{}')".format(unified_path))
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train all 5 compositional ToM modules')
    parser.add_argument('--data', default='data/llm_distillation_dataset.json',
                       help='Path to LLM distillation dataset')
    parser.add_argument('--output', default='models',
                       help='Output directory for checkpoints and logs')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Training epochs per module')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum samples to use (for testing)')
    
    args = parser.parse_args()
    
    # Check data exists
    if not os.path.exists(args.data):
        print(f"[ERROR] Error: Data not found at {args.data}")
        print("\nRun first:")
        print("  python data_generation/distill_data.py --max_samples 300")
        sys.exit(1)
    
    train_all_modules(
        data_path=args.data,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_samples=args.max_samples
    )
