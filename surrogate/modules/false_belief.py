"""
Module 1: False Belief Detector
Detects if a story contains false belief scenarios (key indicator of ToM complexity).
"""

import torch
import torch.nn as nn
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import numpy as np


class FalseBeliefDetector:
    """
    Binary classifier to detect false belief scenarios in ToM stories.
    
    False beliefs occur when a character's belief differs from reality,
    which is a core component of Theory of Mind reasoning.
    """
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.model = DistilBertForSequenceClassification.from_pretrained(
            'distilbert-base-uncased',
            num_labels=2  # Binary: has false belief (1) or not (0)
        ).to(self.device)
        
        print(f"False Belief Detector initialized on {self.device}")
    
    def train(self, stories, labels, val_stories=None, val_labels=None, epochs=3, batch_size=16, learning_rate=2e-5, patience=3):
        """
        Train the false belief detector with early stopping.
        
        Args:
            stories: List of training story texts
            labels: List of training binary labels (0 or 1)
            val_stories: List of validation story texts (optional)
            val_labels: List of validation labels (optional)
            epochs: Maximum number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate
            patience: Number of epochs to wait for improvement before stopping
        """
        print(f"\nTraining False Belief Detector on {len(stories)} samples...")
        
        # Tokenize training data
        encodings = self.tokenizer(
            stories,
            padding=True,
            truncation=True,
            return_tensors='pt',
            max_length=128  # Shorter for speed
        )
        
        # Create training dataset
        dataset = TensorDataset(
            encodings['input_ids'],
            encodings['attention_mask'],
            torch.tensor(labels, dtype=torch.long)
        )
        
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        # Prepare validation data if provided
        val_loader = None
        if val_stories is not None and val_labels is not None:
            val_encodings = self.tokenizer(
                val_stories,
                padding=True,
                truncation=True,
                return_tensors='pt',
                max_length=128
            )
            val_dataset = TensorDataset(
                val_encodings['input_ids'],
                val_encodings['attention_mask'],
                torch.tensor(val_labels, dtype=torch.long)
            )
            val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        # Early stopping variables
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0
            
            pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in pbar:
                input_ids, attention_mask, batch_labels = [b.to(self.device) for b in batch]
                
                optimizer.zero_grad()
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=batch_labels
                )
                
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
                # Calculate accuracy
                predictions = torch.argmax(outputs.logits, dim=1)
                correct += (predictions == batch_labels).sum().item()
                total += batch_labels.size(0)
                
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100*correct/total:.1f}%'
                })
            
            avg_loss = total_loss / len(loader)
            accuracy = 100 * correct / total
            
            # Validation
            val_loss_str = ""
            if val_loader is not None:
                val_loss, val_acc = self._validate(val_loader)
                val_loss_str = f", Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%"
                
                # Early stopping check
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_model_state = self.model.state_dict().copy()
                    print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Accuracy={accuracy:.2f}%{val_loss_str} [BEST]")
                else:
                    patience_counter += 1
                    print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Accuracy={accuracy:.2f}%{val_loss_str} (patience: {patience_counter}/{patience})")
                    
                    if patience_counter >= patience:
                        print(f"Early stopping triggered! No improvement for {patience} epochs.")
                        # Restore best model
                        self.model.load_state_dict(best_model_state)
                        break
            else:
                print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Accuracy={accuracy:.2f}%")
    
    def _validate(self, val_loader):
        """Run validation and return loss and accuracy."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids, attention_mask, batch_labels = [b.to(self.device) for b in batch]
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=batch_labels
                )
                
                total_loss += outputs.loss.item()
                predictions = torch.argmax(outputs.logits, dim=1)
                correct += (predictions == batch_labels).sum().item()
                total += batch_labels.size(0)
        
        self.model.train()
        avg_loss = total_loss / len(val_loader)
        accuracy = 100 * correct / total
        return avg_loss, accuracy
    
    def predict(self, story):
        """
        Predict false belief score for a single story.
        
        Args:
            story: Story text
            
        Returns:
            float: Probability of having false belief (0-1)
        """
        self.model.eval()
        inputs = self.tokenizer(
            story,
            return_tensors='pt',
            truncation=True,
            max_length=128
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            return probs[0][1].item()  # Probability of class 1 (has false belief)
    
    def predict_batch(self, stories, batch_size=32):
        """Batch prediction with dynamic batch sizing."""
        self.model.eval()
        all_probs = []
        
        try:
            for i in range(0, len(stories), batch_size):
                batch = stories[i:i+batch_size]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_tensors='pt',
                    max_length=128
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    probs = torch.softmax(outputs.logits, dim=1)
                    all_probs.extend(probs[:, 1].cpu().numpy())
        except torch.cuda.OutOfMemoryError:
            if batch_size > 1:
                print(f"   [WARNING] False Belief Detector: CUDA OOM with batch_size={batch_size}. Retrying with {batch_size//2}...")
                torch.cuda.empty_cache()
                return self.predict_batch(stories, batch_size=batch_size // 2)
            else:
                raise
        
        return np.array(all_probs)
    
    def save(self, path):
        """Save model checkpoint."""
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load(self, path):
        """Load model checkpoint."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Model loaded from {path}")


def extract_false_belief_labels(llm_data):
    """
    Extract false belief labels from LLM evaluations.
    
    Now uses direct LLM scores instead of heuristics.
    
    Args:
        llm_data: List of dicts with 'story' and 'llm_evaluations'
        
    Returns:
        stories, labels (lists)
    """
    stories = []
    labels = []
    
    for entry in llm_data:
        story = entry['story']
        # Use direct LLM false_belief score
        false_belief_score = entry['llm_evaluations']['false_belief']
        
        # Convert to binary (threshold at 0.5)
        has_false_belief = 1 if false_belief_score > 0.5 else 0
        
        stories.append(story)
        labels.append(has_false_belief)
    
    return stories, labels


if __name__ == "__main__":
    # Test the module
    print("Testing False Belief Detector...")
    
    # Sample data
    test_stories = [
        "Alice puts the ball in the basket. Then Alice leaves. Bob moves the ball to the box.",
        "The cat is sleeping on the couch.",
        "John thinks the keys are in the drawer, but Mary moved them to the table."
    ]
    
    test_labels = [1, 0, 1]  # First and third have false beliefs
    
    detector = FalseBeliefDetector()
    detector.train(test_stories, test_labels, epochs=2)
    
    # Test prediction
    for story in test_stories:
        score = detector.predict(story)
        print(f"Story: {story[:50]}...")
        print(f"False Belief Score: {score:.3f}\n")
