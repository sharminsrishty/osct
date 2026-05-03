"""
Inference Script for Compositional ToM Modules
Loads the unified checkpoint and provides prediction functions.
"""

import torch
import sys
import os
import json
from typing import Dict, List, Union

# Add project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from surrogate.modules.false_belief import FalseBeliefDetector
from surrogate.modules.tom_depth import ToMDepthClassifier
from surrogate.modules.deception import DeceptionScorer
from surrogate.modules.social_complexity import SocialComplexityScorer
from surrogate.modules.temporal_complexity import TemporalComplexityScorer
from surrogate.modules.osct_detector import OSCTDetector

# Global instance for Singleton pattern
_inference_instance = None


class ToMInference:
    """
    Unified inference class for all 6 Theory of Mind modules.
    Loads all modules from a single checkpoint and provides prediction methods.
    """
    
    @staticmethod
    def get_instance(checkpoint_path='models/surrogate/all_modules.pt', device=None):
        """Get or create the singleton instance."""
        global _inference_instance
        if _inference_instance is None:
            _inference_instance = ToMInference(checkpoint_path, device)
        return _inference_instance

    @staticmethod
    def clear_instance():
        """Clear the singleton instance from memory."""
        global _inference_instance
        if _inference_instance is not None:
            # Move all modules to CPU before deleting to ensure VRAM is released
            for mod in _inference_instance.modules.values():
                mod.model.to('cpu')
            _inference_instance.modules.clear()
            _inference_instance = None
            import torch
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def __init__(self, checkpoint_path='models/surrogate/all_modules.pt', 
                 device=None):
        """
        Initialize the inference engine.
        
        Args:
            checkpoint_path: Path to the unified checkpoint file
            device: Device to run inference on ('cuda', 'cpu', or None for auto-detect)
        """
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        print(f"Initializing ToM Inference Engine on {self.device}...")
        print(f"Loading checkpoint: {checkpoint_path}")
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Initialize all modules
        self.modules = {}
        
        print("\nLoading modules:")
        # Module 1: False Belief Detector
        print("  [1/6] False Belief Detector...")
        self.modules['false_belief'] = FalseBeliefDetector(device=self.device)
        self.modules['false_belief'].model.load_state_dict(checkpoint['modules']['false_belief'])
        
        # Module 2: ToM Depth Classifier
        print("  [2/6] ToM Depth Classifier...")
        self.modules['tom_depth'] = ToMDepthClassifier(device=self.device)
        self.modules['tom_depth'].model.load_state_dict(checkpoint['modules']['tom_depth'])
        
        # Module 3: Deception Scorer
        print("  [3/6] Deception Scorer...")
        self.modules['deception'] = DeceptionScorer(device=self.device)
        self.modules['deception'].model.load_state_dict(checkpoint['modules']['deception'])
        
        # Module 4: Social Complexity Scorer
        print("  [4/6] Social Complexity Scorer...")
        self.modules['social_complexity'] = SocialComplexityScorer(device=self.device)
        self.modules['social_complexity'].model.load_state_dict(checkpoint['modules']['social_complexity'])
        
        # Module 5: Temporal Complexity Scorer
        print("  [5/6] Temporal Complexity Scorer...")
        self.modules['temporal_complexity'] = TemporalComplexityScorer(device=self.device)
        self.modules['temporal_complexity'].model.load_state_dict(checkpoint['modules']['temporal_complexity'])
        
        # Module 6: OSCT Detector
        print("  [6/6] OSCT Detector...")
        self.modules['osct_detector'] = OSCTDetector(device=self.device)
        self.modules['osct_detector'].model.load_state_dict(checkpoint['modules']['osct_detector'])
        
        # Store metadata
        self.metadata = checkpoint.get('metadata', {})
        self.results = checkpoint.get('results', {})
        
        print(f"\n[SUCCESS] All modules loaded successfully!")
        if self.metadata:
            print(f"   Trained on: {self.metadata.get('timestamp', 'N/A')}")
            print(f"   Samples: {self.metadata.get('num_samples', 'N/A')}")
    
    def predict(self, story: str, module: str = None) -> Union[float, Dict[str, float]]:
        """
        Run inference on a single story.
        
        Args:
            story: The story text to analyze
            module: Specific module to use (None = all modules)
                   Options: 'false_belief', 'tom_depth', 'deception', 
                           'social_complexity', 'temporal_complexity', 'osct_detector'
        
        Returns:
            If module specified: float score
            If module=None: dict of all scores
        """
        if module:
            if module not in self.modules:
                raise ValueError(f"Unknown module: {module}. Choose from: {list(self.modules.keys())}")
            return self.modules[module].predict(story)
        else:
            # Run all modules
            scores = {}
            for name, mod in self.modules.items():
                scores[name] = mod.predict(story)
            return scores
    
    def predict_batch(self, stories: List[str], module: str = None, 
                     batch_size: int = 32) -> Union[List[float], Dict[str, List[float]]]:
        """
        Run inference on multiple stories.
        
        Args:
            stories: List of story texts
            module: Specific module to use (None = all modules)
            batch_size: Batch size for processing
        
        Returns:
            If module specified: list of scores
            If module=None: dict of module_name -> list of scores
        """
        if module:
            if module not in self.modules:
                raise ValueError(f"Unknown module: {module}. Choose from: {list(self.modules.keys())}")
            return self.modules[module].predict_batch(stories, batch_size=batch_size).tolist()
        else:
            # Run all modules
            scores = {}
            for name, mod in self.modules.items():
                scores[name] = mod.predict_batch(stories, batch_size=batch_size).tolist()
            return scores
    
    def analyze_story(self, story: str, verbose: bool = True) -> Dict[str, float]:
        """
        Comprehensive analysis of a story with all modules.
        
        Args:
            story: The story text to analyze
            verbose: Print detailed analysis
        
        Returns:
            Dictionary of all scores
        """
        scores = self.predict(story)
        
        if verbose:
            print(f"\n{'='*70}")
            print("THEORY OF MIND ANALYSIS")
            print(f"{'='*70}")
            print(f"\nStory:\n{story}\n")
            print(f"{'-'*70}")
            print("Scores:")
            print(f"{'-'*70}")
            print(f"  False Belief:        {scores['false_belief']:.3f}  {'✓ Has false belief' if scores['false_belief'] > 0.5 else '✗ No false belief'}")
            print(f"  ToM Depth:           {scores['tom_depth']:.3f}  (0=0th order, 1=3rd order)")
            print(f"  Deception:           {scores['deception']:.3f}  (0=none, 1=high)")
            print(f"  Social Complexity:   {scores['social_complexity']:.3f}  (0=simple, 1=complex)")
            print(f"  Temporal Complexity: {scores['temporal_complexity']:.3f}  (0=simple, 1=complex)")
            print(f"  OSCT (Observer-Self):{scores['osct_detector']:.3f}  (0=none, 1=high conflict)")
            print(f"{'='*70}\n")
        
        return scores
    
    def get_module_info(self):
        """Get information about loaded modules and training."""
        info = {
            'device': self.device,
            'modules_loaded': list(self.modules.keys()),
            'metadata': self.metadata,
            'training_results': self.results
        }
        return info
    
    def print_info(self):
        """Print information about the inference engine."""
        info = self.get_module_info()
        
        print(f"\n{'='*70}")
        print("ToM INFERENCE ENGINE INFO")
        print(f"{'='*70}")
        print(f"Device: {info['device']}")
        print(f"Modules: {len(info['modules_loaded'])}")
        for i, name in enumerate(info['modules_loaded'], 1):
            print(f"  {i}. {name}")
        
        if info['metadata']:
            print(f"\nTraining Info:")
            print(f"  Timestamp: {info['metadata'].get('timestamp', 'N/A')}")
            print(f"  Samples: {info['metadata'].get('num_samples', 'N/A')}")
            print(f"  Epochs: {info['metadata'].get('epochs', 'N/A')}")
            print(f"  Batch Size: {info['metadata'].get('batch_size', 'N/A')}")
        
        if info['training_results']:
            print(f"\nTraining Performance:")
            for module_name, metrics in info['training_results'].items():
                print(f"  {module_name}: {metrics}")
        
        print(f"{'='*70}\n")


def main():
    """Command-line interface for inference."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run inference with ToM modules')
    parser.add_argument('--checkpoint', default='models/all_modules.pt',
                       help='Path to unified checkpoint')
    parser.add_argument('--story', type=str,
                       help='Story text to analyze')
    parser.add_argument('--file', type=str,
                       help='Path to text file containing story')
    parser.add_argument('--module', type=str, default=None,
                       help='Specific module to use (default: all)')
    parser.add_argument('--batch', type=str,
                       help='Path to JSON file with list of stories')
    parser.add_argument('--output', type=str,
                       help='Output file for batch results (JSON)')
    parser.add_argument('--info', action='store_true',
                       help='Show inference engine info')
    
    args = parser.parse_args()
    
    # Check checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        print("\nTrain models first:")
        print("  python surrogate/train_modules.py --data data/llm_distillation_dataset.json")
        sys.exit(1)
    
    # Initialize inference engine
    inference = ToMInference(args.checkpoint)
    
    # Show info if requested
    if args.info:
        inference.print_info()
        return
    
    # Single story from command line
    if args.story:
        scores = inference.analyze_story(args.story, verbose=True)
        return
    
    # Single story from file
    if args.file:
        if not os.path.exists(args.file):
            print(f"❌ File not found: {args.file}")
            sys.exit(1)
        
        with open(args.file, 'r') as f:
            story = f.read()
        
        scores = inference.analyze_story(story, verbose=True)
        return
    
    # Batch processing
    if args.batch:
        if not os.path.exists(args.batch):
            print(f"❌ File not found: {args.batch}")
            sys.exit(1)
        
        with open(args.batch, 'r') as f:
            stories = json.load(f)
        
        if not isinstance(stories, list):
            print(f"❌ Batch file must contain a JSON list of stories")
            sys.exit(1)
        
        print(f"\nProcessing {len(stories)} stories...")
        scores = inference.predict_batch(stories, module=args.module)
        
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(scores, f, indent=2)
            print(f"✅ Results saved to: {args.output}")
        else:
            print(json.dumps(scores, indent=2))
        
        return
    
    # Interactive mode
    print("\n" + "="*70)
    print("INTERACTIVE MODE")
    print("="*70)
    print("Enter a story (or 'quit' to exit):\n")
    
    while True:
        try:
            story = input("> ")
            if story.lower() in ['quit', 'exit', 'q']:
                break
            
            if story.strip():
                scores = inference.analyze_story(story, verbose=True)
        
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break


if __name__ == "__main__":
    main()
