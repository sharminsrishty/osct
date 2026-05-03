"""
Compositional ToM Judge
Combines all 5 specialized modules into one unified evaluator.
"""

import os
import sys
import torch
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from surrogate.modules.false_belief import FalseBeliefDetector
from surrogate.modules.tom_depth import ToMDepthClassifier
from surrogate.modules.deception import DeceptionScorer
from surrogate.modules.social_complexity import SocialComplexityScorer
from surrogate.modules.temporal_complexity import TemporalComplexityScorer
from surrogate.modules.osct_detector import OSCTDetector


class CompositionalToMJudge:
    """
    Ensemble of 6 specialized ToM modules.
    Combines their predictions into a final ToM complexity score.
    
    Module 6 (OSCT Detector) is the research focus and gets highest weight.
    """
    
    def __init__(self, checkpoint_dir='surrogate/checkpoints/modules', device='cuda'):
        """
        Initialize compositional judge with all 5 modules.
        
        Args:
            checkpoint_dir: Directory containing module checkpoints
            device: 'cuda' or 'cpu'
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.checkpoint_dir = checkpoint_dir
        
        print("="*80)
        print("Initializing Compositional ToM Judge")
        print("="*80)
        
        # Initialize all modules
        print("\nLoading modules...")
        self.modules = {}
        
        # Module 1: False Belief
        self.modules['false_belief'] = FalseBeliefDetector(device=self.device)
        fb_path = os.path.join(checkpoint_dir, 'false_belief.pt')
        if os.path.exists(fb_path):
            self.modules['false_belief'].load(fb_path)
            print("✅ Loaded: False Belief Detector")
        else:
            print("⚠️  Missing: false_belief.pt")
        
        # Module 2: ToM Depth
        self.modules['tom_depth'] = ToMDepthClassifier(device=self.device)
        td_path = os.path.join(checkpoint_dir, 'tom_depth.pt')
        if os.path.exists(td_path):
            self.modules['tom_depth'].load(td_path)
            print("✅ Loaded: ToM Depth Classifier")
        else:
            print("⚠️  Missing: tom_depth.pt")
        
        # Module 3: Deception
        self.modules['deception'] = DeceptionScorer(device=self.device)
        dec_path = os.path.join(checkpoint_dir, 'deception.pt')
        if os.path.exists(dec_path):
            self.modules['deception'].load(dec_path)
            print("✅ Loaded: Deception Scorer")
        else:
            print("⚠️  Missing: deception.pt")
        
        # Module 4: Social Complexity
        self.modules['social'] = SocialComplexityScorer(device=self.device)
        soc_path = os.path.join(checkpoint_dir, 'social_complexity.pt')
        if os.path.exists(soc_path):
            self.modules['social'].load(soc_path)
            print("✅ Loaded: Social Complexity Scorer")
        else:
            print("⚠️  Missing: social_complexity.pt")
        
        # Module 5: Temporal Complexity
        self.modules['temporal'] = TemporalComplexityScorer(device=self.device)
        temp_path = os.path.join(checkpoint_dir, 'temporal_complexity.pt')
        if os.path.exists(temp_path):
            self.modules['temporal'].load(temp_path)
            print("✅ Loaded: Temporal Complexity Scorer")
        else:
            print("⚠️  Missing: temporal_complexity.pt")
        
        # Module 6: OSCT Detector (Research Focus)
        self.modules['osct'] = OSCTDetector(device=self.device)
        osct_path = os.path.join(checkpoint_dir, 'osct_detector.pt')
        if os.path.exists(osct_path):
            self.modules['osct'].load(osct_path)
            print("✅ Loaded: OSCT Detector ⭐ (Research Focus)")
        else:
            print("⚠️  Missing: osct_detector.pt")
        
        # Module weights (OSCT gets highest weight - research focus!)
        self.weights = {
            'false_belief': 0.15,
            'tom_depth': 0.20,
            'deception': 0.15,
            'social': 0.10,
            'temporal': 0.10,
            'osct': 0.30  # Highest weight - core research focus
        }
        
        print(f"\n✅ Compositional Judge ready on {self.device}")
        print(f"   Weights: {self.weights}")
        print("="*80)
    
    def evaluate(self, story):
        """
        Evaluate a story with all modules.
        
        Args:
            story: Story text
            
        Returns:
            dict with 'final_score', 'uncertainty', and 'module_scores'
        """
        scores = {}
        
        # Get prediction from each module
        for name, module in self.modules.items():
            scores[name] = module.predict(story)
        
        # Weighted average for final score
        final_score = sum(scores[k] * self.weights[k] for k in scores)
        
        # Uncertainty = standard deviation of module scores
        uncertainty = np.std(list(scores.values()))
        
        return {
            'final_score': final_score,
            'uncertainty': uncertainty,
            'module_scores': scores
        }
    
    def evaluate_batch(self, stories, batch_size=32):
        """
        Evaluate multiple stories.
        
        Args:
            stories: List of story texts
            batch_size: Batch size for each module
            
        Returns:
            List of evaluation dicts
        """
        results = []
        
        # Get batch predictions from all modules
        all_scores = {}
        for name, module in self.modules.items():
            all_scores[name] = module.predict_batch(stories, batch_size=batch_size)
        
        # Combine for each story
        for i in range(len(stories)):
            scores = {name: all_scores[name][i] for name in all_scores}
            final_score = sum(scores[k] * self.weights[k] for k in scores)
            uncertainty = np.std(list(scores.values()))
            
            results.append({
                'final_score': final_score,
                'uncertainty': uncertainty,
                'module_scores': scores
            })
        
        return results


if __name__ == "__main__":
    # Test the compositional judge
    print("\nTesting Compositional ToM Judge...")
    
    judge = CompositionalToMJudge()
    
    # Test stories
    test_stories = [
        "Alice puts the ball in the basket. Then Alice leaves. Bob moves the ball to the box.",
        "The cat is sleeping on the couch.",
        "John thinks Mary believes that the keys are in the drawer, but Sarah moved them."
    ]
    
    print("\n" + "="*80)
    print("TESTING ON SAMPLE STORIES")
    print("="*80)
    
    for i, story in enumerate(test_stories, 1):
        print(f"\nStory {i}: {story[:70]}...")
        result = judge.evaluate(story)
        
        print(f"  Final Score: {result['final_score']:.3f}")
        print(f"  Uncertainty: {result['uncertainty']:.3f}")
        print(f"  Module Scores:")
        for module, score in result['module_scores'].items():
            print(f"    - {module:20s}: {score:.3f}")
