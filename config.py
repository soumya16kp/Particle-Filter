"""Tunable hyperparameters for YOLOv3 + Particle Filter + Hungarian MOT."""

# Model & I/O paths (excluding models/ folder)
CFG_PATH = "Models/yolov3.cfg"
WEIGHTS_PATH = "Models/yolov3.weights"
NAMES_PATH = "Models/coco.names"
VIDEO_SOURCE = "data/train16.mp4"
GT_PATH = "gt/gt16.txt"  # Optional MOT-format ground truth: frame,id,x,y,w,h,...
OUTPUT_VIDEO_PATH = "output/result10.mp4"
METRICS_LOG_PATH = "output/result16.csv"
COMPARISON_CHART_PATH = "output/result4_comparison.png"

# Component 1: YOLOv3 detector settings (Slide 5 & 16)
CONF_THRESH = 0.5
NMS_THRESH = 0.4
INPUT_SIZE = (416, 416)
TARGET_CLASSES = {0, 2, 3, 5, 7}  # COCO IDs: person, car, motorbike, bus, truck

# Component 2: Particle filter settings (Slides 6, 11, 12, 13, 16)
TRACKER_MODE = "paper_upgraded"  # "baseline" or "paper_upgraded" (3D-HRI + Texture + Choquet + Top-Cluster)
COMPARE_MODES = ["baseline", "paper_upgraded"]  # Modes to benchmark side-by-side in comparison runs
NUM_PARTICLES = 200      # N: trade-off between accuracy and speed
PROCESS_NOISE = 5.0      # Std dev for constant-velocity process noise eps_t
MEAS_NOISE = 15.0        # sigma: measurement noise std dev in pixels (R = sigma^2)
DT = 1.0                 # Time step between frames (in frames or seconds)
USE_VIDEO_FPS = False    # If True and video FPS > 0, sets DT = 1.0 / fps

# Component 3 & 4: Hungarian matching & track life-cycle (Slides 14, 15, 17)
DIST_THRESHOLD = 85.0    # Max Euclidean pixel distance allowed for a valid match
MAX_STRIKES = 10         # Unmatched frames before removing a lost/ghost track
MIN_HITS_TO_DISPLAY = 2  # Minimum detections before showing track on screen

# Visualization & logging
SAVE_VIDEO = True
SHOW_WINDOW = True
SHOW_PARTICLES = True
TRAIL_LENGTH = 30
MAX_FRAMES = 600
