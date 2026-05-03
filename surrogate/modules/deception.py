"""
Module 3: Deception Scorer
Scores the level of deception/lying in the story.
"""

import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import numpy as np


class DeceptionScorer:
    """Regression model to score deception complexity (0-1)."""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.model = DistilBertForSequenceClassification.from_pretrained(
            'distilbert-base-uncased',
            num_labels=5  # 5 classes: Very Low, Low, Medium, High, Very High
        ).to(self.device)
        
        print(f"Deception Scorer initialized on {self.device}")
    
    def train(self, stories, labels, val_stories=None, val_labels=None, epochs=3, batch_size=16, learning_rate=2e-5, patience=3):
        """Train deception scorer with early stopping."""
        print(f"\nTraining Deception Scorer on {len(stories)} samples...")
        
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
                
                # Calculate accuracy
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
        """Predict deception class and return normalized score (0-1)."""
        self.model.eval()
        inputs = self.tokenizer(story, return_tensors='pt', truncation=True,
                               max_length=128).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted_class = torch.argmax(outputs.logits, dim=1).item()
            # Convert class to normalized score: 0->0.1, 1->0.3, 2->0.5, 3->0.7, 4->0.9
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
                    # Convert classes to normalized scores
                    scores = (predicted_classes * 2 + 1) / 10.0
                    all_scores.extend(scores.tolist())
        except torch.cuda.OutOfMemoryError:
            if batch_size > 1:
                print(f"   [WARNING] Deception Scorer: CUDA OOM with batch_size={batch_size}. Retrying with {batch_size//2}...")
                torch.cuda.empty_cache()
                return self.predict_batch(stories, batch_size=batch_size // 2)
            else:
                raise
        
        return np.array(all_scores)
    
    def save(self, path):
        torch.save(self.model.state_dict(), path)
    
    def load(self, path):
        self.model.load_state_dict(torch.load(path, map_location=self.device))


def extract_deception_labels(llm_data):
    """Extract deception labels from LLM data (converted to 5 classes)."""
    stories = []
    labels = []
    
    for entry in llm_data:
        story = entry['story']
        deception_score = entry['llm_evaluations']['deception']
        
        # Convert to 5 classes: 0-0.2, 0.2-0.4, 0.4-0.6, 0.6-0.8, 0.8-1.0
        if deception_score < 0.2:
            deception_class = 0
        elif deception_score < 0.4:
            deception_class = 1
        elif deception_score < 0.6:
            deception_class = 2
        elif deception_score < 0.8:
            deception_class = 3
        else:
            deception_class = 4
        
        stories.append(story)
        labels.append(deception_class)
    
    return stories, labels
