"""
config.py
Global configuration for JetRacer Autonomous Navigation
"""

# ===========================
# Camera
# ===========================
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
CAMERA_INDEX = 0


# ===========================
# YOLO
# ===========================

MODEL_PATH = "models/best.onnx"

CONFIDENCE_THRESHOLD = 0.4
NMS_THRESHOLD = 0.45

INPUT_WIDTH = 640
INPUT_HEIGHT = 640


# ===========================
# Driving
# ===========================

DEFAULT_SPEED = 0.20
MIN_THROTTLE = 0.10
DEFAULT_THROTTLE = 0.20
MAX_THROTTLE = 0.30
MAX_STEERING = 0.8


STEERING_SMOOTHING = 0.25
THROTTLE_SMOOTHING = 0.20

OBSTACLE_STEERING_GAIN = 0.8


SLOW_THROTTLE = 0.10

# Areas (fraction of image)
SLOW_AREA = 0.04

PERSON_STOP_AREA = 0.05

# ===========================
# Safety
# ===========================

EMERGENCY_STOP_AREA = 0.18


MIN_BOX_AREA = 0.002


# ===========================
# Object priorities
# Larger number = higher importance
# ===========================

CLASS_PRIORITY = {

    "person":10,
    "rider":9,

    "car":8,
    "truck":8,
    "bus":8,
    "motor":7,
    "bike":7,

    "train":5,

    "traffic light":2,
    "traffic sign":1
}


# ===========================
# Free-space detector
# ===========================

ENABLE_FREESPACE = True

BLUR_KERNEL = 5

CANNY_LOW = 60
CANNY_HIGH = 180

FREE_SPACE_SCAN_ROWS = 40


# ===========================
# Debug
# ===========================

SHOW_FPS = True
SHOW_BOXES = True
SHOW_FREE_SPACE = True
SHOW_DECISION = True



STEERING_RESPONSE = 0.25
THROTTLE_RESPONSE = 0.20

COMMAND_TIMEOUT = 0.5

STARTUP_DELAY = 1.0

# ------------------------------------
# Camera
# ------------------------------------

CAMERA_INDEX = 0

CAMERA_WIDTH = 640

CAMERA_HEIGHT = 480

CAMERA_FPS = 30

#--------------------------
# Decision Engine
#--------------------------

STOP_CONFIRM_FRAMES = 2

MAX_STEERING_CHANGE = 0.15