"""Configuration for win prediction model."""

from pathlib import Path

# Dataset paths
OPENTTGAMES_PATH = Path("data/openttgames")
ANNOTATIONS_PATH = OPENTTGAMES_PATH / "annotations"
VIDEOS_PATH = OPENTTGAMES_PATH / "videos"

# Model paths
MODEL_SAVE_PATH = Path("models/win_prediction")
MODEL_SAVE_PATH.mkdir(parents=True, exist_ok=True)

# TTNet-inspired features
FEATURES = {
    "ball_trajectory": True,
    "event_detection": True,
    "ball_speed": True,
    "shot_placement": True,
    "rally_stats": True,
}

# Frame settings (matching TTNet)
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
TABLE_WIDTH = 274  # cm
TABLE_HEIGHT = 152.5  # cm

# Model hyperparameters
SEQUENCE_LENGTH = 30  # frames to consider
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.3
LEARNING_RATE = 0.001
BATCH_SIZE = 32
NUM_EPOCHS = 100

# Event types from TTNet
EVENT_TYPES = {
    0: "no_event",
    1: "bounce",
    2: "net_hit",
    3: "empty_event"
}
