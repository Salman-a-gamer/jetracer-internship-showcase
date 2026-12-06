"""Run the internship waypoint ONNX export on one local image, on CPU."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def predict(model_path, image_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = np.ascontiguousarray(((rgb - mean) / std).transpose(2, 0, 1)[None])
    net = cv2.dnn.readNetFromONNX(str(model_path))
    net.setInput(tensor)
    points = net.forward().reshape(6, 2)
    if not np.isfinite(points).all():
        raise ValueError("The model returned non-finite waypoints")
    return points.tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    print(json.dumps({"waypoints_xy_m": predict(args.model, args.image)}, indent=2))
