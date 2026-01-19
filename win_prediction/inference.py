"""Real-time inference for win prediction."""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque
import time

from .feature_extractor import TTNetFeatureExtractor
from .model import WinPredictionMLP
from .dataset import DataPreprocessor


class RealTimeWinPredictor:
    """Real-time win prediction during a match."""
    
    def __init__(self, model_path: str, preprocessor_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load preprocessor
        self.preprocessor = DataPreprocessor()
        self.preprocessor.load(preprocessor_path)
        
        # Initialize model
        input_dim = len(self.preprocessor.feature_names)
        self.model = WinPredictionMLP(input_dim)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        
        # Feature extractor
        self.feature_extractor = TTNetFeatureExtractor()
        
        # Rolling buffers for streaming data
        self.position_buffer = deque(maxlen=1000)
        self.event_buffer = deque(maxlen=200)
        self.rally_buffer = []
        
        # Prediction history
        self.prediction_history = []
    
    def update(self, ball_position: Optional[Tuple[float, float, float]] = None,
               event: Optional[Dict] = None) -> Optional[float]:
        """
        Update with new frame data and optionally get prediction.
        
        Args:
            ball_position: (x, y, visibility) tuple
            event: Event dictionary with 'type' and optionally 'player'
        
        Returns:
            Win probability for player 2 (0-1) or None if not enough data
        """
        if ball_position is not None:
            self.position_buffer.append(ball_position)
        
        if event is not None:
            event["frame"] = len(self.position_buffer)
            self.event_buffer.append(event)
        
        # Need minimum data for prediction
        if len(self.position_buffer) < 30:
            return None
        
        return self.predict()
    
    def predict(self) -> float:
        """Get current win prediction."""
        # Extract features from current state
        positions = np.array(list(self.position_buffer))
        events = list(self.event_buffer)
        
        features = self.feature_extractor.extract_all_features(
            positions, events, self.rally_buffer
        )
        
        # Convert to array in correct order
        feature_vector = np.array([
            features.get(name, 0) for name in self.preprocessor.feature_names
        ])
        
        # Scale features
        feature_vector = self.preprocessor.scaler.transform(
            feature_vector.reshape(1, -1)
        )
        
        # Predict
        with torch.no_grad():
            tensor = torch.FloatTensor(feature_vector).to(self.device)
            prob = self.model.predict_proba(tensor).item()
        
        self.prediction_history.append({
            "timestamp": time.time(),
            "probability": prob,
            "frame": len(self.position_buffer)
        })
        
        return prob
    
    def get_prediction_stats(self) -> Dict:
        """Get statistics about predictions over time."""
        if not self.prediction_history:
            return {}
        
        probs = [p["probability"] for p in self.prediction_history]
        
        return {
            "current_probability": probs[-1],
            "mean_probability": np.mean(probs),
            "trend": "player2_favored" if probs[-1] > 0.5 else "player1_favored",
            "confidence": abs(probs[-1] - 0.5) * 2,  # 0-1 scale
            "volatility": np.std(probs[-10:]) if len(probs) >= 10 else 0
        }
    
    def reset(self):
        """Reset for new game."""
        self.position_buffer.clear()
        self.event_buffer.clear()
        self.rally_buffer = []
        self.prediction_history = []


class BatchInference:
    """Batch inference for multiple games."""
    
    def __init__(self, model_path: str, preprocessor_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.preprocessor = DataPreprocessor()
        self.preprocessor.load(preprocessor_path)
        
        input_dim = len(self.preprocessor.feature_names)
        self.model = WinPredictionMLP(input_dim)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        
        self.feature_extractor = TTNetFeatureExtractor()
    
    def predict_games(self, games_data: List[Dict]) -> List[Dict]:
        """
        Predict outcomes for multiple games.
        
        Args:
            games_data: List of dicts with 'positions' and 'events' keys
        
        Returns:
            List of prediction results
        """
        results = []
        
        for game in games_data:
            positions = np.array(game.get("positions", []))
            events = game.get("events", [])
            
            features = self.feature_extractor.extract_all_features(
                positions, events
            )
            
            feature_vector = np.array([
                features.get(name, 0) for name in self.preprocessor.feature_names
            ])
            feature_vector = self.preprocessor.scaler.transform(
                feature_vector.reshape(1, -1)
            )
            
            with torch.no_grad():
                tensor = torch.FloatTensor(feature_vector).to(self.device)
                prob = self.model.predict_proba(tensor).item()
            
            results.append({
                "game_id": game.get("game_id", "unknown"),
                "player2_win_probability": prob,
                "predicted_winner": 1 if prob > 0.5 else 0,
                "confidence": abs(prob - 0.5) * 2
            })
        
        return results
