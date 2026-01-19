"""Win prediction models."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class WinPredictionMLP(nn.Module):
    """Multi-layer perceptron for win prediction."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, 
                 num_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        
        layers = []
        current_dim = input_dim
        
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            current_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden_dim, 1)
    
    def forward(self, x):
        features = self.feature_extractor(x)
        logits = self.classifier(features)
        return logits.squeeze(-1)
    
    def predict_proba(self, x):
        logits = self.forward(x)
        return torch.sigmoid(logits)


class WinPredictionLSTM(nn.Module):
    """LSTM model for sequence-based win prediction."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128,
                 num_layers: int = 2, dropout: float = 0.3,
                 bidirectional: bool = True):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        self.attention = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x, lengths: Optional[torch.Tensor] = None):
        # x: (batch, seq_len, input_dim)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)
        
        # Attention pooling
        attn_weights = self.attention(lstm_out)  # (batch, seq_len, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        
        context = torch.sum(lstm_out * attn_weights, dim=1)  # (batch, hidden*2)
        
        logits = self.classifier(context)
        return logits.squeeze(-1)
    
    def predict_proba(self, x, lengths=None):
        logits = self.forward(x, lengths)
        return torch.sigmoid(logits)


class WinPredictionTransformer(nn.Module):
    """Transformer model for sequence-based win prediction."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128,
                 num_heads: int = 4, num_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x, mask: Optional[torch.Tensor] = None):
        # x: (batch, seq_len, input_dim)
        x = self.input_projection(x)  # (batch, seq_len, hidden_dim)
        x = self.transformer(x, src_key_padding_mask=mask)
        
        # Global average pooling
        x = x.mean(dim=1)  # (batch, hidden_dim)
        
        logits = self.classifier(x)
        return logits.squeeze(-1)
    
    def predict_proba(self, x, mask=None):
        logits = self.forward(x, mask)
        return torch.sigmoid(logits)


class EnsembleModel(nn.Module):
    """Ensemble of multiple models."""
    
    def __init__(self, models: list, weights: Optional[list] = None):
        super().__init__()
        self.models = nn.ModuleList(models)
        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        self.weights = weights
    
    def forward(self, x):
        outputs = []
        for model, weight in zip(self.models, self.weights):
            outputs.append(model(x) * weight)
        return sum(outputs)
    
    def predict_proba(self, x):
        logits = self.forward(x)
        return torch.sigmoid(logits)
