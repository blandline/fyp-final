"""Feature extraction based on TTNet paper."""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import signal
from scipy.ndimage import gaussian_filter1d
import warnings
warnings.filterwarnings('ignore')


class TTNetFeatureExtractor:
    """Extract features inspired by TTNet for win prediction."""
    
    def __init__(self, frame_rate: int = 120):
        self.frame_rate = frame_rate
        self.table_bounds = {
            "x_min": 200, "x_max": 1720,
            "y_min": 200, "y_max": 880
        }
    
    def extract_ball_trajectory_features(self, positions: np.ndarray) -> Dict:
        """
        Extract ball trajectory features.
        
        Features:
        - Mean/std position
        - Velocity statistics
        - Acceleration statistics
        - Trajectory smoothness
        """
        if len(positions) < 2:
            return self._empty_trajectory_features()
        
        # Filter visible positions
        visible_mask = positions[:, 2] > 0.5 if positions.shape[1] > 2 else np.ones(len(positions), dtype=bool)
        visible_positions = positions[visible_mask][:, :2]
        
        if len(visible_positions) < 2:
            return self._empty_trajectory_features()
        
        # Smooth trajectory
        smoothed = gaussian_filter1d(visible_positions, sigma=2, axis=0)
        
        # Velocity (pixels per frame)
        velocity = np.diff(smoothed, axis=0)
        speed = np.linalg.norm(velocity, axis=1)
        
        # Acceleration
        acceleration = np.diff(velocity, axis=0)
        acc_magnitude = np.linalg.norm(acceleration, axis=1)
        
        # Trajectory features
        features = {
            # Position statistics
            "mean_x": np.mean(smoothed[:, 0]),
            "mean_y": np.mean(smoothed[:, 1]),
            "std_x": np.std(smoothed[:, 0]),
            "std_y": np.std(smoothed[:, 1]),
            
            # Velocity statistics
            "mean_speed": np.mean(speed),
            "max_speed": np.max(speed),
            "std_speed": np.std(speed),
            "mean_velocity_x": np.mean(velocity[:, 0]),
            "mean_velocity_y": np.mean(velocity[:, 1]),
            
            # Acceleration statistics
            "mean_acceleration": np.mean(acc_magnitude) if len(acc_magnitude) > 0 else 0,
            "max_acceleration": np.max(acc_magnitude) if len(acc_magnitude) > 0 else 0,
            
            # Trajectory smoothness (lower = smoother)
            "trajectory_smoothness": np.mean(acc_magnitude) / (np.mean(speed) + 1e-6) if len(acc_magnitude) > 0 else 0,
            
            # Coverage area
            "x_range": np.ptp(smoothed[:, 0]),
            "y_range": np.ptp(smoothed[:, 1]),
        }
        
        return features
    
    def _empty_trajectory_features(self) -> Dict:
        """Return empty trajectory features."""
        return {
            "mean_x": 0, "mean_y": 0, "std_x": 0, "std_y": 0,
            "mean_speed": 0, "max_speed": 0, "std_speed": 0,
            "mean_velocity_x": 0, "mean_velocity_y": 0,
            "mean_acceleration": 0, "max_acceleration": 0,
            "trajectory_smoothness": 0, "x_range": 0, "y_range": 0
        }
    
    def extract_event_features(self, events: List[Dict], total_frames: int) -> Dict:
        """
        Extract event-based features.
        
        Features:
        - Event counts and frequencies
        - Event timing patterns
        - Player-specific event stats
        """
        if not events:
            return self._empty_event_features()
        
        # Count events by type
        event_counts = {"bounce": 0, "net_hit": 0, "serve": 0, "point_end": 0}
        player_events = {0: [], 1: []}
        event_times = []
        
        for event in events:
            event_type = event.get("type", "unknown")
            if event_type in event_counts:
                event_counts[event_type] += 1
            
            player = event.get("player", 0)
            if player in player_events:
                player_events[player].append(event)
            
            event_times.append(event.get("frame", 0))
        
        # Calculate inter-event intervals
        event_times = sorted(event_times)
        intervals = np.diff(event_times) if len(event_times) > 1 else [0]
        
        features = {
            # Event counts
            "bounce_count": event_counts["bounce"],
            "net_hit_count": event_counts["net_hit"],
            "serve_count": event_counts["serve"],
            "total_events": sum(event_counts.values()),
            
            # Event frequencies (per 100 frames)
            "bounce_frequency": event_counts["bounce"] / (total_frames / 100 + 1e-6),
            "event_frequency": sum(event_counts.values()) / (total_frames / 100 + 1e-6),
            
            # Inter-event timing
            "mean_event_interval": np.mean(intervals),
            "std_event_interval": np.std(intervals),
            
            # Player balance
            "player0_events": len(player_events[0]),
            "player1_events": len(player_events[1]),
            "event_balance": len(player_events[0]) / (len(player_events[1]) + 1e-6),
        }
        
        return features
    
    def _empty_event_features(self) -> Dict:
        """Return empty event features."""
        return {
            "bounce_count": 0, "net_hit_count": 0, "serve_count": 0,
            "total_events": 0, "bounce_frequency": 0, "event_frequency": 0,
            "mean_event_interval": 0, "std_event_interval": 0,
            "player0_events": 0, "player1_events": 0, "event_balance": 1
        }
    
    def extract_shot_placement_features(self, positions: np.ndarray, 
                                         events: List[Dict]) -> Dict:
        """
        Extract shot placement features.
        
        Features:
        - Placement distribution across table zones
        - Edge vs center shots
        - Placement variance
        """
        if len(positions) < 1:
            return self._empty_placement_features()
        
        visible_mask = positions[:, 2] > 0.5 if positions.shape[1] > 2 else np.ones(len(positions), dtype=bool)
        visible_positions = positions[visible_mask][:, :2]
        
        if len(visible_positions) < 1:
            return self._empty_placement_features()
        
        # Define table zones (3x3 grid)
        x_bins = np.linspace(self.table_bounds["x_min"], self.table_bounds["x_max"], 4)
        y_bins = np.linspace(self.table_bounds["y_min"], self.table_bounds["y_max"], 4)
        
        # Compute zone distribution
        x_zones = np.digitize(visible_positions[:, 0], x_bins) - 1
        y_zones = np.digitize(visible_positions[:, 1], y_bins) - 1
        
        # Clip to valid range
        x_zones = np.clip(x_zones, 0, 2)
        y_zones = np.clip(y_zones, 0, 2)
        
        zone_counts = np.zeros((3, 3))
        for x, y in zip(x_zones, y_zones):
            zone_counts[y, x] += 1
        
        zone_distribution = zone_counts / (np.sum(zone_counts) + 1e-6)
        
        # Edge vs center
        center_zone = zone_counts[1, 1]
        edge_zones = np.sum(zone_counts) - center_zone
        
        features = {
            # Zone distribution
            "left_zone_pct": np.sum(zone_distribution[:, 0]),
            "center_zone_pct": np.sum(zone_distribution[:, 1]),
            "right_zone_pct": np.sum(zone_distribution[:, 2]),
            "top_zone_pct": np.sum(zone_distribution[0, :]),
            "mid_zone_pct": np.sum(zone_distribution[1, :]),
            "bottom_zone_pct": np.sum(zone_distribution[2, :]),
            
            # Placement variety
            "placement_entropy": -np.sum(zone_distribution * np.log(zone_distribution + 1e-6)),
            "center_preference": center_zone / (np.sum(zone_counts) + 1e-6),
            "edge_preference": edge_zones / (np.sum(zone_counts) + 1e-6),
        }
        
        return features
    
    def _empty_placement_features(self) -> Dict:
        """Return empty placement features."""
        return {
            "left_zone_pct": 0, "center_zone_pct": 0, "right_zone_pct": 0,
            "top_zone_pct": 0, "mid_zone_pct": 0, "bottom_zone_pct": 0,
            "placement_entropy": 0, "center_preference": 0, "edge_preference": 0
        }
    
    def extract_rally_features(self, rallies: List[Dict]) -> Dict:
        """
        Extract rally-level features.
        
        Features:
        - Rally length statistics
        - Rally intensity
        """
        if not rallies:
            return self._empty_rally_features()
        
        rally_lengths = []
        rally_events = []
        
        for rally in rallies:
            length = rally.get("end", 0) - rally.get("start", 0)
            rally_lengths.append(length)
            rally_events.append(len(rally.get("events", [])))
        
        features = {
            "num_rallies": len(rallies),
            "mean_rally_length": np.mean(rally_lengths),
            "max_rally_length": np.max(rally_lengths),
            "std_rally_length": np.std(rally_lengths),
            "mean_rally_events": np.mean(rally_events),
            "rally_intensity": np.mean(rally_events) / (np.mean(rally_lengths) + 1e-6),
        }
        
        return features
    
    def _empty_rally_features(self) -> Dict:
        """Return empty rally features."""
        return {
            "num_rallies": 0, "mean_rally_length": 0, "max_rally_length": 0,
            "std_rally_length": 0, "mean_rally_events": 0, "rally_intensity": 0
        }
    
    def extract_all_features(self, positions: np.ndarray, 
                             events: List[Dict],
                             rallies: List[Dict] = None) -> Dict:
        """Extract all TTNet-inspired features."""
        total_frames = len(positions) if len(positions) > 0 else 1
        
        features = {}
        
        # Trajectory features
        traj_features = self.extract_ball_trajectory_features(positions)
        features.update({f"traj_{k}": v for k, v in traj_features.items()})
        
        # Event features
        event_features = self.extract_event_features(events, total_frames)
        features.update({f"event_{k}": v for k, v in event_features.items()})
        
        # Placement features
        placement_features = self.extract_shot_placement_features(positions, events)
        features.update({f"place_{k}": v for k, v in placement_features.items()})
        
        # Rally features
        if rallies:
            rally_features = self.extract_rally_features(rallies)
            features.update({f"rally_{k}": v for k, v in rally_features.items()})
        
        return features


def extract_features_from_game(loader, game_id: str, 
                                extractor: TTNetFeatureExtractor) -> Dict:
    """Extract all features from a single game."""
    positions = loader.parse_ball_positions(game_id)
    events = loader.parse_events(game_id)
    rallies = loader.get_rallies(game_id)
    
    features = extractor.extract_all_features(positions, events, rallies)
    
    # Add game metadata
    score = loader.parse_score(game_id)
    features["winner"] = score.get("winner", -1)
    features["game_id"] = game_id
    
    return features
