"""
Configuration file for Football YOLO Analysis
"""
import os

# Model Configuration
MODEL_PATH = "Best.pt"  # Path to YOLO model file
DEFAULT_CONFIDENCE = 0.25  # Default confidence threshold for detection

# Video Configuration
DEFAULT_VIDEO_PATH = None  # Set your video path here or pass via command line
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")  # Directory for output files

# Team Classification Configuration
TEAM_CLASSIFICATION_METHOD = "vision"  # Options: "color" or "vision"
MIN_CROP_AREA = 1000  # Minimum area for player crop to be considered

# Color-based Classification
TEAM_A_COLOR = (220, 20, 60)  # Red tone (BGR format)
TEAM_B_COLOR = (30, 144, 255)  # Blue tone (BGR format)

# Vision-based Classification (SigLIP)
SIGLIP_MODEL_PATH = "google/siglip-base-patch16-224"
BATCH_SIZE = 32
UMAP_COMPONENTS = 3
KMEANS_CLUSTERS = 2

# Tracking Configuration
MAX_DISTANCE = 75  # Maximum distance in pixels to match same player across frames
FRAME_MEMORY = 10  # Number of frames to remember for tracking
SMOOTH_WINDOW = 5  # Number of frames for label smoothing

# Analytics Configuration
POSSESSION_THRESHOLD = 50  # Distance threshold in pixels for possession
MIN_PASS_DISTANCE = 20  # Minimum distance for a pass to be considered

# Visualization Configuration
PITCH_TEMPLATE_PATH = None  # Path to 2D pitch template image
TEMPLATE_POINTS = None  # 4 points on template image for homography
FRAME_POINTS = None  # 4 corresponding points on video frame

# Device Configuration
DEVICE = "cuda"  # Options: "cuda" or "cpu"

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

