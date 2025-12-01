import os

# =========================
# Data / image configuration
# =========================

IMAGE_HEIGHT = 50
IMAGE_WIDTH = 50

# Dataset sizes
TRAIN_SIZE = 8000
VAL_SIZE = 1000
TEST_SIZE = 1000

# Dataloader config
BATCH_SIZE = 64
SEED = 42

# =========================
# Training configuration
# =========================

NUM_EPOCHS = 20
LEARNING_RATE = 1e-3

# =========================
# Paths (results, models, plots, logs)
# =========================

# This file is in: <project_root>/src/config.py
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")

# Create folders if they don't exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
