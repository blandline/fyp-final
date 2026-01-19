"""Training utilities for win prediction model."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Tuple, Optional
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from tqdm import tqdm
import json
from pathlib import Path


class WinPredictionTrainer:
    """Trainer for win prediction models."""
    
    def __init__(self, model: nn.Module, device: str = "auto"):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        self.model = model.to(self.device)
        self.criterion = nn.BCEWithLogitsLoss()
        self.history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_auc": []}
    
    def train_epoch(self, train_loader: DataLoader, 
                    optimizer: optim.Optimizer) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        for batch in train_loader:
            features, labels = batch
            features = features.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(features)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    @torch.no_grad()
    def evaluate(self, test_loader: DataLoader) -> Dict:
        """Evaluate model on test set."""
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        total_loss = 0
        
        for batch in test_loader:
            features, labels = batch
            features = features.to(self.device)
            labels = labels.to(self.device)
            
            outputs = self.model(features)
            loss = self.criterion(outputs, labels)
            total_loss += loss.item()
            
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        metrics = {
            "loss": total_loss / len(test_loader),
            "accuracy": accuracy_score(all_labels, all_preds),
            "f1_score": f1_score(all_labels, all_preds, average="weighted"),
            "auc_roc": roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.5
        }
        
        return metrics
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              num_epochs: int = 100, learning_rate: float = 0.001,
              early_stopping_patience: int = 10,
              save_path: Optional[str] = None) -> Dict:
        """Full training loop."""
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, 
                                weight_decay=0.01)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        pbar = tqdm(range(num_epochs), desc="Training")
        
        for epoch in pbar:
            train_loss = self.train_epoch(train_loader, optimizer)
            val_metrics = self.evaluate(val_loader)
            
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_acc"].append(val_metrics["accuracy"])
            self.history["val_auc"].append(val_metrics["auc_roc"])
            
            scheduler.step(val_metrics["loss"])
            
            pbar.set_postfix({
                "train_loss": f"{train_loss:.4f}",
                "val_loss": f"{val_metrics['loss']:.4f}",
                "val_acc": f"{val_metrics['accuracy']:.4f}"
            })
            
            # Early stopping
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                patience_counter = 0
                if save_path:
                    self.save_model(save_path)
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f"\nEarly stopping at epoch {epoch}")
                    break
        
        return self.history
    
    def save_model(self, path: str):
        """Save model checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "history": self.history
        }, path)
    
    def load_model(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.history = checkpoint.get("history", self.history)
    
    @torch.no_grad()
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict win probabilities."""
        self.model.eval()
        features_tensor = torch.FloatTensor(features).to(self.device)
        probs = self.model.predict_proba(features_tensor)
        return probs.cpu().numpy()


def print_classification_report(trainer: WinPredictionTrainer, 
                                 test_loader: DataLoader):
    """Print detailed classification report."""
    trainer.model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            features, labels = batch
            features = features.to(trainer.device)
            outputs = trainer.model(features)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, 
                                target_names=["Player 1 Wins", "Player 2 Wins"]))
