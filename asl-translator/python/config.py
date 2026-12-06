"""
Central configuration for the ASL-to-Speech Translator.
All constants, paths, and tunable parameters live here.
"""
import os

# ─── Paths ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")
DATASET_PATH = os.path.join(DATA_DIR, "asl_landmarks.csv")

# ─── ASL Labels ──────────────────────────────────────────
LABELS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPACE", "DELETE", "NOTHING"]
NUM_CLASSES = len(LABELS)

# ─── J & Z Exception Handling ────────────────────────────
# IMPORTANT: Letters 'J' and 'Z' involve motion trajectories in ASL.
#   - J = traced 'J' shape starting from pinky position
#   - Z = traced 'Z' shape in the air
# Since we use single-frame landmark snapshots (not temporal sequences),
# these are captured as their STARTING static pose only.
# The HMM smoother may help with partial motion capture, but these two
# letters will inherently have lower accuracy than static gestures.
# For academic submission: document this as a known limitation.
MOTION_LETTERS = {"J", "Z"}


# ─── MediaPipe Config (Tasks API — mp.solutions removed in 0.10.33+) ─
HAND_LANDMARKER_MODEL = os.path.join(MODEL_DIR, "hand_landmarker.task")
MEDIAPIPE_CONFIG = {
    "num_hands": 2,                 # Support two-handed signs (e.g. for 'zero')
    "min_hand_detection_confidence": 0.7,
    "min_hand_presence_confidence": 0.6,
    "min_tracking_confidence": 0.6,
}

# ─── Feature Vector ─────────────────────────────────────
NUM_LANDMARKS = 21
FEATURES_PER_LANDMARK = 3           # x, y, z
MAX_HANDS = 2
FEATURE_VECTOR_SIZE = NUM_LANDMARKS * FEATURES_PER_LANDMARK * MAX_HANDS  # 126

# ─── Training Config ────────────────────────────────────
K_FOLDS = 5
RANDOM_STATE = 42

# ─── Inference Config ───────────────────────────────────
DEBOUNCE_BUFFER_SIZE = 10           # Mode of last N frames
CONFIDENCE_THRESHOLD = 0.65         # Minimum prediction confidence

# ─── HMM Config ─────────────────────────────────────────
HMM_SMOOTHING_WINDOW = 5

# ─── Flask Gateway ──────────────────────────────────────
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5001
FLASK_DEBUG = False

# ─── Data Collection ────────────────────────────────────
SAMPLES_PER_LABEL = 200             # Target samples per gesture
CAPTURE_FPS = 30

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
