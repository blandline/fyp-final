"""Data loader for OpenTTGames dataset."""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import glob


class OpenTTGamesLoader:
    """Load and parse OpenTTGames dataset."""
    
    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.annotations = {}
        self.games = []
        
    def load_annotations(self) -> Dict:
        """Load all annotation files."""
        annotation_files = list(self.dataset_path.glob("**/*.json"))
        
        for ann_file in annotation_files:
            with open(ann_file, 'r') as f:
                data = json.load(f)
                game_id = ann_file.stem
                self.annotations[game_id] = data
                self.games.append(game_id)
        
        print(f"Loaded {len(self.annotations)} game annotations")
        return self.annotations
    
    def parse_ball_positions(self, game_id: str) -> np.ndarray:
        """Extract ball positions from annotations."""
        if game_id not in self.annotations:
            return np.array([])
        
        ann = self.annotations[game_id]
        positions = []
        
        # Handle different annotation formats
        if "ball" in ann:
            for frame in ann["ball"]:
                x = frame.get("x", -1)
                y = frame.get("y", -1)
                visibility = frame.get("visibility", 1)
                positions.append([x, y, visibility])
        elif "frames" in ann:
            for frame in ann["frames"]:
                if "ball" in frame:
                    ball = frame["ball"]
                    positions.append([
                        ball.get("x", -1),
                        ball.get("y", -1),
                        ball.get("visible", 1)
                    ])
        
        return np.array(positions)
    
    def parse_events(self, game_id: str) -> List[Dict]:
        """Extract event annotations (bounce, net, hit)."""
        if game_id not in self.annotations:
            return []
        
        ann = self.annotations[game_id]
        events = []
        
        if "events" in ann:
            events = ann["events"]
        elif "frames" in ann:
            for i, frame in enumerate(ann["frames"]):
                if "event" in frame:
                    events.append({
                        "frame": i,
                        "type": frame["event"],
                        "player": frame.get("player", None)
                    })
        
        return events
    
    def parse_score(self, game_id: str) -> Dict:
        """Extract score information if available."""
        if game_id not in self.annotations:
            return {}
        
        ann = self.annotations[game_id]
        
        if "score" in ann:
            return ann["score"]
        elif "game_info" in ann:
            return ann["game_info"].get("score", {})
        
        return {}
    
    def get_rallies(self, game_id: str) -> List[Dict]:
        """Segment game into rallies based on events."""
        events = self.parse_events(game_id)
        ball_positions = self.parse_ball_positions(game_id)
        
        rallies = []
        current_rally = {"start": 0, "events": [], "positions": []}
        
        for event in events:
            if event.get("type") == "point_end" or event.get("type") == "serve":
                if current_rally["events"]:
                    current_rally["end"] = event["frame"]
                    rallies.append(current_rally)
                current_rally = {
                    "start": event["frame"],
                    "events": [],
                    "positions": []
                }
            else:
                current_rally["events"].append(event)
        
        # Add last rally
        if current_rally["events"]:
            current_rally["end"] = len(ball_positions) - 1
            rallies.append(current_rally)
        
        return rallies


def load_csv_annotations(csv_path: str) -> pd.DataFrame:
    """Load annotations from CSV format."""
    df = pd.read_csv(csv_path)
    return df


def create_synthetic_data(num_games: int = 100) -> Dict:
    """Create synthetic data for testing when real data is unavailable."""
    np.random.seed(42)
    
    games = {}
    for i in range(num_games):
        num_frames = np.random.randint(500, 2000)
        
        # Generate ball trajectory
        ball_x = np.cumsum(np.random.randn(num_frames) * 10) + 960
        ball_y = np.cumsum(np.random.randn(num_frames) * 5) + 540
        ball_x = np.clip(ball_x, 0, 1920)
        ball_y = np.clip(ball_y, 0, 1080)
        visibility = np.random.choice([0, 1], num_frames, p=[0.1, 0.9])
        
        # Generate events
        num_events = np.random.randint(20, 100)
        event_frames = sorted(np.random.choice(num_frames, num_events, replace=False))
        events = []
        for frame in event_frames:
            event_type = np.random.choice(["bounce", "net_hit", "serve", "point_end"])
            events.append({
                "frame": int(frame),
                "type": event_type,
                "player": np.random.randint(0, 2)
            })
        
        # Winner
        winner = np.random.randint(0, 2)
        
        games[f"game_{i}"] = {
            "ball": [{"x": float(x), "y": float(y), "visibility": int(v)} 
                     for x, y, v in zip(ball_x, ball_y, visibility)],
            "events": events,
            "score": {"winner": winner, "player1": np.random.randint(0, 11), 
                      "player2": np.random.randint(0, 11)}
        }
    
    return games
