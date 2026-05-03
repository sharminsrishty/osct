"""
Module 6: OSCT (Observer-Self Conflict) Detector
Specialized module for detecting Observer-Self Conflict in Theory of Mind scenarios.

Observer-Self Conflict occurs when the reader's knowledge (self perspective) 
differs from a character's knowledge (observer perspective), creating cognitive conflict.
"""

import torch
import torch.nn as nn
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import numpy as np
import re


class OSCTDetector:
    """
    Detector for Observer-Self Conflict scenarios.
    
    Measures the intensity of perspective conflict between:
    - Self (reader's knowledge)
    - Observer (character's knowledge)
    
    High OSCT = Strong conflict requiring perspective-taking
    """
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.model = DistilBertForSequenceClassification.from_pretrained(
            'distilbert-base-uncased',
            num_labels=5  # 5 classes
        ).to(self.device)
        
        print(f"OSCT Detector initialized on {self.device}")
    
    def train(self, stories, labels, val_stories=None, val_labels=None, epochs=3, batch_size=16, learning_rate=2e-5, patience=3):
        """Train OSCT detector with early stopping."""
        print(f"\nTraining OSCT Detector on {len(stories)} samples...")
        
        encodings = self.tokenizer(stories, padding=True, truncation=True,
                                   return_tensors='pt', max_length=128)
        dataset = TensorDataset(encodings['input_ids'], encodings['attention_mask'],
                               torch.tensor(labels, dtype=torch.long))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        val_loader = None
        if val_stories is not None and val_labels is not None:
            val_encodings = self.tokenizer(val_stories, padding=True, truncation=True,
                                          return_tensors='pt', max_length=128)
            val_dataset = TensorDataset(val_encodings['input_ids'], val_encodings['attention_mask'],
                                        torch.tensor(val_labels, dtype=torch.long))
            val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            
            pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in pbar:
                input_ids, attention_mask, batch_labels = [b.to(self.device) for b in batch]
                
                optimizer.zero_grad()
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=batch_labels)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                predictions = torch.argmax(outputs.logits, dim=1)
                correct = (predictions == batch_labels).sum().item()
                total = batch_labels.size(0)
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.1f}%'})
            
            avg_loss = total_loss/len(loader)
            
            if val_loader is not None:
                val_loss, val_acc = self._validate(val_loader)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_model_state = self.model.state_dict().copy()
                    print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}% [BEST]")
                else:
                    patience_counter += 1
                    print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}% (patience: {patience_counter}/{patience})")
                    if patience_counter >= patience:
                        print("Early stopping triggered!")
                        self.model.load_state_dict(best_model_state)
                        break
            else:
                print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}")
    
    def _validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids, attention_mask, batch_labels = [b.to(self.device) for b in batch]
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=batch_labels)
                total_loss += outputs.loss.item()
                predictions = torch.argmax(outputs.logits, dim=1)
                correct += (predictions == batch_labels).sum().item()
                total += batch_labels.size(0)
        self.model.train()
        return total_loss/len(val_loader), 100*correct/total
    
    def predict(self, story):
        """Predict OSCT class and return normalized score (0-1)."""
        self.model.eval()
        inputs = self.tokenizer(story, return_tensors='pt', truncation=True,
                               max_length=128).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted_class = torch.argmax(outputs.logits, dim=1).item()
            return (predicted_class * 2 + 1) / 10.0
    
    def predict_batch(self, stories, batch_size=32):
        """Batch prediction with dynamic batch sizing."""
        self.model.eval()
        all_scores = []
        
        try:
            for i in range(0, len(stories), batch_size):
                batch = stories[i:i+batch_size]
                inputs = self.tokenizer(batch, padding=True, truncation=True,
                                       return_tensors='pt', max_length=128).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    predicted_classes = torch.argmax(outputs.logits, dim=1).cpu().numpy()
                    scores = (predicted_classes * 2 + 1) / 10.0
                    all_scores.extend(scores.tolist())
        except torch.cuda.OutOfMemoryError:
            if batch_size > 1:
                print(f"   [WARNING] OSCT Detector: CUDA OOM with batch_size={batch_size}. Retrying with {batch_size//2}...")
                torch.cuda.empty_cache()
                return self.predict_batch(stories, batch_size=batch_size // 2)
            else:
                raise
        
        return np.array(all_scores)
    
    def save(self, path):
        torch.save(self.model.state_dict(), path)
    
    def load(self, path):
        self.model.load_state_dict(torch.load(path, map_location=self.device))


def extract_osct_labels(llm_data):
    """Extract OSCT labels from LLM data (converted to 5 classes)."""
    stories = []
    labels = []
    
    for entry in llm_data:
        story = entry['story']
        osct_score = entry['llm_evaluations']['osct_score']
        
        # Convert to 5 classes
        if osct_score < 0.2:
            osct_class = 0
        elif osct_score < 0.4:
            osct_class = 1
        elif osct_score < 0.6:
            osct_class = 2
        elif osct_score < 0.8:
            osct_class = 3
        else:
            osct_class = 4
        
        stories.append(story)
        labels.append(osct_class)
    
    return stories, labels


def analyze_osct_features(story):
    """
    Analyze OSCT features in a story (for debugging/interpretation).
    
    Returns dict with feature counts.
    """
    story_lower = story.lower()
    
    features = {
        'perspective_markers': sum(1 for m in ['you', 'see', 'know', 'watch'] if m in story_lower),
        'belief_markers': sum(1 for m in ['think', 'believe', 'assume'] if m in story_lower),
        'conflict_markers': sum(1 for m in ['but', 'however', 'actually'] if m in story_lower),
        'temporal_markers': sum(1 for m in ['before', 'after', 'then', 'while'] if m in story_lower),
        'characters': len(set(re.findall(r'\b[A-Z][a-z]+\b', story))),
        'has_false_belief': any(m in story_lower for m in ['doesn\'t know', 'didn\'t see', 'wasn\'t there'])
    }
    
    return features


if __name__ == "__main__":
    # Test OSCT detector
    print("Testing OSCT Detector...")
    
    test_stories = [
        # High OSCT: Reader knows ball moved, Alice doesn't
        "You see Alice put the ball in the basket. Then Alice leaves. Bob moves the ball to the box. Alice comes back.",
        
        # Low OSCT: Simple observation
        "The cat is sleeping on the couch.",
        
        # Medium OSCT: Belief conflict
        "John thinks the keys are in the drawer, but you saw Mary move them to the table."
    ]
    
    print("\nAnalyzing OSCT features:")
    for i, story in enumerate(test_stories, 1):
        features = analyze_osct_features(story)
        print(f"\nStory {i}: {story[:60]}...")
        print(f"  Features: {features}")
