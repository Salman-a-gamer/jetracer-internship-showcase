"""
yolo_detector.py

Production YOLOv8 ONNX detector for JetRacer.
"""

import os
import time

import cv2
import numpy as np
import onnxruntime as ort

from config import *
from classes import CLASS_NAMES


class YOLODetector:

    def __init__(self):

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        available = ort.get_available_providers()

        if "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            MODEL_PATH,
            providers=providers
        )

        self.input = self.session.get_inputs()[0]
        self.output = self.session.get_outputs()[0]

        self.input_name = self.input.name
        self.output_name = self.output.name

        print("=" * 50)
        print("YOLO Detector")
        print("=" * 50)
        print("Backend :", providers[0])
        print("Input   :", self.input.shape)
        print("Output  :", self.output.shape)
        print("=" * 50)

        self.fps = 0.0
        self.last_time = time.perf_counter()

        self._warmup()

    # ----------------------------------------------------

    def _warmup(self):

        dummy = np.zeros(
            (
                1,
                3,
                INPUT_HEIGHT,
                INPUT_WIDTH
            ),
            dtype=np.float32
        )

        for _ in range(3):

            self.session.run(
                [self.output_name],
                {
                    self.input_name: dummy
                }
            )

    # ----------------------------------------------------

    def preprocess(self, frame):

        image = cv2.resize(
            frame,
            (INPUT_WIDTH, INPUT_HEIGHT)
        )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = image.astype(np.float32)

        image /= 255.0

        image = np.transpose(image, (2, 0, 1))

        image = np.expand_dims(image, axis=0)

        return image

    # ----------------------------------------------------

    def detect(self, frame):

        try:

            start = time.perf_counter()

            input_tensor = self.preprocess(frame)

            output = self.session.run(

                [self.output_name],

                {

                    self.input_name: input_tensor

                }

            )[0]

            detections = self.decode(

                output,

                frame.shape[1],

                frame.shape[0]

            )

            elapsed = time.perf_counter() - start

            if elapsed > 0:

                self.fps = 1.0 / elapsed

            return detections

        except ValueError as e:

            print("[YOLO] ValueError:", e)

        except Exception as e:

            print("[YOLO]", e)

        return []

    # ----------------------------------------------------

    def _prepare_output(self, output):

        output = np.squeeze(output)

        if len(output.shape) != 2:
            raise RuntimeError(
                "Unexpected ONNX output shape"
            )

        if output.shape[0] < output.shape[1]:
            output = output.T

        return output

    # ----------------------------------------------------

    def decode(self, output, img_w, img_h):

        output = self._prepare_output(output)

        boxes = []
        scores = []
        class_ids = []

        for row in output:

            x, y, w, h = row[:4]

            scores_array = row[4:]

            class_id = int(np.argmax(scores_array))
            label = CLASS_NAMES.get(class_id, "unknown")

            confidence = float(scores_array[class_id])

            if np.isnan(confidence):
                continue

            # -----------------------------
            # Class-specific confidence
            # -----------------------------
            required_conf = CONFIDENCE_THRESHOLD

            if label in ["traffic sign", "traffic light"]:
                required_conf = 0.70

            if confidence < required_conf:
                continue

            # -----------------------------
            # Bounding box
            # -----------------------------
            x1 = int((x - w / 2) * img_w / INPUT_WIDTH)
            y1 = int((y - h / 2) * img_h / INPUT_HEIGHT)

            x2 = int((x + w / 2) * img_w / INPUT_WIDTH)
            y2 = int((y + h / 2) * img_h / INPUT_HEIGHT)

            if x2 <= x1 or y2 <= y1:
                continue

            x1 = max(0, min(x1, img_w - 1))
            y1 = max(0, min(y1, img_h - 1))
            x2 = max(0, min(x2, img_w - 1))
            y2 = max(0, min(y2, img_h - 1))

            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(confidence)
            class_ids.append(class_id)

        detections = []

        if len(boxes) == 0:
            return detections

        # -----------------------------
        # Non-Maximum Suppression
        # -----------------------------
        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            0.01,               # confidence already filtered above
            NMS_THRESHOLD
        )

        if len(indices) == 0:
            return detections

        indices = np.array(indices).flatten()

        for i in indices:

            x, y, w, h = boxes[i]

            area = (w * h) / (img_w * img_h)

            if area < MIN_BOX_AREA:
                continue

            detections.append({

                "label": CLASS_NAMES.get(class_ids[i], "unknown"),

                "confidence": float(scores[i]),

                "bbox": (
                    x,
                    y,
                    x + w,
                    y + h
                ),

                "center": (
                    x + w // 2,
                    y + h // 2
                ),

                "area": float(area)

            })

        detections.sort(
            key=lambda d: d["area"],
            reverse=True
        )

        return detections
        # ----------------------------------------------------

    def get_fps(self):
        
        return self.fps