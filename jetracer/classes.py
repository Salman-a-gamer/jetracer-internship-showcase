"""
classes.py

BDD100K class definitions and helper sets.
"""

# ==========================================================
# YOLO Class IDs
# (Must match the order used during training)
# ==========================================================

CLASS_NAMES = {

    0: "bike",
    1: "bus",
    2: "car",
    3: "motor",
    4: "person",
    5: "rider",
    6: "traffic light",
    7: "traffic sign",
    8: "train",
    9: "truck"

}


# ==========================================================
# Objects that should be avoided
# ==========================================================

OBSTACLE_CLASSES = {

    "bike",
    "bus",
    "car",
    "motor",
    "person",
    "rider",
    "train",
    "truck"

}


# ==========================================================
# Objects that DO NOT block driving
# ==========================================================

NON_OBSTACLE_CLASSES = {

    "traffic light",
    "traffic sign"

}


# ==========================================================
# Large / dangerous objects
# ==========================================================

HIGH_PRIORITY_CLASSES = {

    "person",
    "rider",
    "truck",
    "bus"

}


# ==========================================================
# Object colors for visualization
# (BGR because OpenCV uses BGR)
# ==========================================================

CLASS_COLORS = {

    "person": (0,0,255),
    "rider": (0,80,255),

    "car": (0,255,0),
    "truck": (255,0,0),
    "bus": (255,255,0),

    "bike": (255,0,255),
    "motor": (255,120,0),

    "traffic light": (0,255,255),
    "traffic sign": (255,255,255),

    "train": (120,120,255)

}


# ==========================================================
# Relative danger weights
# Used by decision_engine.py
# ==========================================================

CLASS_WEIGHT = {

    "person":1.00,

    "truck":0.95,

    "bus":0.90,

    "car":0.80,

    "rider":0.75,

    "bike":0.65,

    "motor":0.60,

    "train":0.90,

    "traffic light":0.05,

    "traffic sign":0.05

}