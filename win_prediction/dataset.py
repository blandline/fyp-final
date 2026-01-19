"""PyTorch dataset for win prediction."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle


class WinPredictionDataset(Dataset):
    """Dataset for win prediction model."""
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class SequenceDataset(Dataset):
    """Dataset for sequence-based prediction (LSTM/Transformer)."""
    
    def __init__(self, sequences: List[np.ndarray], labels: np.ndarray):
        self.sequences = [torch.FloatTensor(seq) for seq in sequences]
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def collate_sequences(batch):
    """Custom collate function for variable length sequences."""
    sequences, labels = zip(*batch)
    
    # Pad sequences
    max_len = max(seq.shape[0] for seq in sequences)
    padded = torch.zeros(len(sequences), max_len, sequences[0].shape[1])
    
    for i, seq in enumerate(sequences):
        padded[i, :seq.shape[0], :] = seq
    
    return padded, torch.stack(labels)


class DataPreprocessor:
    """Preprocess features for training."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = None
    
    def prepare_data(self, features_list: List[Dict], 
                     test_size: float = 0.2) -> Tuple:
        """Prepare data for training."""
        # Convert to DataFrame
        df = pd.DataFrame(features_list)
        
        # Remove non-feature columns
        meta_cols = ["game_id", "winner"]
        feature_cols = [c for c in df.columns if c not in meta_cols]
        self.feature_names = feature_cols
        
        # Extract features and labels
        X = df[feature_cols].values
        y = df["winner"].values
        
        # Handle missing values
        X = np.nan_to_num(X, nan=0.0)
        
        # Filter out invalid labels
        valid_mask = y >= 0
        X = X[valid_mask]
        y = y[valid_mask]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale features
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        
        return X_train, X_test, y_train, y_test
    
    def create_dataloaders(self, X_train: np.ndarray, X_test: np.ndarray,
                           y_train: np.ndarray, y_test: np.ndarray,
                           batch_size: int = 32) -> Tuple[DataLoader, DataLoader]:
        """Create PyTorch dataloaders."""
        train_dataset = WinPredictionDataset(X_train, y_train)
        test_dataset = WinPredictionDataset(X_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                                  shuffle=True, drop_last=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                                 shuffle=False)
        
        return train_loader, test_loader
    
    def save(self, path: str):
        """Save preprocessor state."""
        with open(path, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'feature_names': self.feature_names
            }, f)
    
    def load(self, path: str):
        """Load preprocessor state."""
        with open(path, 'rb') as f:
            state = pickle.load(f)
            self.scaler = state['scaler']
            self.feature_names = state['feature_names']
