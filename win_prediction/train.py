"""Main training script for win prediction model."""

import argparse
import json
from pathlib import Path
import numpy as np

from data_loader import OpenTTGamesLoader, create_synthetic_data
from feature_extractor import TTNetFeatureExtractor, extract_features_from_game
from dataset import DataPreprocessor
from model import WinPredictionMLP, WinPredictionLSTM
from trainer import WinPredictionTrainer, print_classification_report
from config import *


def main(args):
    print("=" * 60)
    print("Win Prediction Model Training (TTNet Features)")
    print("=" * 60)
    
    # Load data
    print("\n[1/5] Loading data...")
    if args.use_synthetic:
        print("Using synthetic data for demonstration...")
        games_data = create_synthetic_data(num_games=args.num_games)
        
        # Create temporary loader with synthetic data
        class SyntheticLoader:
            def __init__(self, data):
                self.annotations = data
                self.games = list(data.keys())
            
            def parse_ball_positions(self, game_id):
                ann = self.annotations.get(game_id, {})
                if "ball" in ann:
                    return np.array([[p["x"], p["y"], p["visibility"]] 
                                     for p in ann["ball"]])
                return np.array([])
            
            def parse_events(self, game_id):
                return self.annotations.get(game_id, {}).get("events", [])
            
            def parse_score(self, game_id):
                return self.annotations.get(game_id, {}).get("score", {})
            
            def get_rallies(self, game_id):
                events = self.parse_events(game_id)
                rallies = []
                current = {"start": 0, "events": []}
                for e in events:
                    if e.get("type") == "point_end":
                        current["end"] = e["frame"]
                        rallies.append(current)
                        current = {"start": e["frame"], "events": []}
                    else:
                        current["events"].append(e)
                return rallies
        
        loader = SyntheticLoader(games_data)
    else:
        loader = OpenTTGamesLoader(args.data_path)
        loader.load_annotations()
    
    print(f"Loaded {len(loader.games)} games")
    
    # Extract features
    print("\n[2/5] Extracting features...")
    extractor = TTNetFeatureExtractor()
    
    all_features = []
    for game_id in loader.games:
        features = extract_features_from_game(loader, game_id, extractor)
        if features["winner"] >= 0:  # Valid game
            all_features.append(features)
    
    print(f"Extracted features from {len(all_features)} valid games")
    print(f"Feature dimensions: {len([k for k in all_features[0].keys() if k not in ['game_id', 'winner']])}")
    
    # Prepare data
    print("\n[3/5] Preparing datasets...")
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(
        all_features, test_size=0.2
    )
    
    train_loader, test_loader = preprocessor.create_dataloaders(
        X_train, X_test, y_train, y_test, batch_size=BATCH_SIZE
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Class distribution (train): {np.bincount(y_train.astype(int))}")
    
    # Create model
    print("\n[4/5] Training model...")
    input_dim = X_train.shape[1]
    
    if args.model_type == "mlp":
        model = WinPredictionMLP(
            input_dim=input_dim,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT
        )
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
    
    print(f"Model: {args.model_type.upper()}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    trainer = WinPredictionTrainer(model)
    history = trainer.train(
        train_loader, test_loader,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        early_stopping_patience=15,
        save_path=str(MODEL_SAVE_PATH / "best_model.pth")
    )
    
    # Evaluate
    print("\n[5/5] Evaluating model...")
    trainer.load_model(str(MODEL_SAVE_PATH / "best_model.pth"))
    final_metrics = trainer.evaluate(test_loader)
    
    print("\nFinal Test Metrics:")
    print(f"  Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"  F1 Score: {final_metrics['f1_score']:.4f}")
    print(f"  AUC-ROC:  {final_metrics['auc_roc']:.4f}")
    
    print_classification_report(trainer, test_loader)
    
    # Save preprocessor
    preprocessor.save(str(MODEL_SAVE_PATH / "preprocessor.pkl"))
    
    # Save training history
    with open(MODEL_SAVE_PATH / "training_history.json", 'w') as f:
        json.dump(history, f)
    
    print(f"\nModel saved to: {MODEL_SAVE_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train win prediction model")
    parser.add_argument("--data_path", type=str, default="data/openttgames",
                        help="Path to OpenTTGames dataset")
    parser.add_argument("--use_synthetic", action="store_true",
                        help="Use synthetic data for testing")
    parser.add_argument("--num_games", type=int, default=200,
                        help="Number of synthetic games to generate")
    parser.add_argument("--model_type", type=str, default="mlp",
                        choices=["mlp", "lstm", "transformer"],
                        help="Model architecture to use")
    
    args = parser.parse_args()
    main(args)
