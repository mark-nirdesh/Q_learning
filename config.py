from pathlib import Path


# Modify the lake and slippery setting here. Both training and playback import
# these values, so the Q-table always matches the environment being played.
CUSTOM_MAP = [
    "SFHF",
    "FFFH",
    "HFFH",
    "HFFG",
]

IS_SLIPPERY = False

NUM_TRAINING_EPISODES = 10000
MAX_STEPS_PER_EPISODE = 100

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "q_table.npy"
TRAINING_REWARDS_PATH = PROJECT_ROOT / "training_rewards.npy"
MODEL_CONFIG_PATH = PROJECT_ROOT / "q_table_config.json"
REPORT_DIR = PROJECT_ROOT / "report"
