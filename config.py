"""Configuration for river velocity estimation."""

# Target resolution (must be divisible by 8 for RAFT)
TARGET_RESOLUTION = (1280, 720)

# FPS corrections for videos with incorrect metadata
FPS_OVERRIDES = {
    "4_Castor_Canada.mp4": 20.0,  # Metadata reports 120, actually 20
}

# Processing settings
MAX_FRAMES_PER_VIDEO = 100  # None for all frames
CROP_RATIO = 0.6  # Use top 60% of frame
ENHANCE_CONTRAST = True
DEVICE = "cuda"  # or 'cpu'

# Output paths (relative to project root)
RESULTS_DIR = "results"
VISUALIZATIONS_DIR = "results/visualizations"
LOGS_DIR = "results/logs"
