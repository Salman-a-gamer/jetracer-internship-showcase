"""
freespace_detector.py

Robust OpenCV free-space detector.

The detector estimates the safest steering direction
without recognizing object classes.

It is intended to complement YOLO.
"""

import cv2
import numpy as np

from config import *


class FreeSpaceDetector:

    def __init__(self):

        self.previous_steering = 0.0

    # ---------------------------------------------------

    def detect(self, frame):

        h, w = frame.shape[:2]

        roi = frame[int(h * 0.60):, :]

        gray = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.GaussianBlur(
            gray,
            (5,5),
            0
        )

        binary = cv2.adaptiveThreshold(

            gray,

            255,

            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,

            cv2.THRESH_BINARY,

            31,

            -5

        )

        kernel = np.ones((5,5), np.uint8)

        binary = cv2.morphologyEx(

            binary,

            cv2.MORPH_OPEN,

            kernel

        )

        binary = cv2.morphologyEx(

            binary,

            cv2.MORPH_CLOSE,

            kernel

        )

        steering = self.compute_gap(binary)

        steering = (

            (1-STEERING_SMOOTHING) *
            self.previous_steering +

            STEERING_SMOOTHING *
            steering

        )

        self.previous_steering = steering

        return {

            "mask": binary,

            "steering": steering,

            "confidence": self.compute_confidence(binary)

        }

    # ---------------------------------------------------

    def compute_gap(self, binary):

        h, w = binary.shape

        histogram = np.sum(

            binary[-FREE_SPACE_SCAN_ROWS:,:] > 0,

            axis=0

        )

        free = histogram > (FREE_SPACE_SCAN_ROWS * 0.6)

        longest_start = 0
        longest_end = 0

        start = None

        for i, val in enumerate(free):

            if val and start is None:

                start = i

            elif not val and start is not None:

                if (i-start) > (longest_end-longest_start):

                    longest_start = start
                    longest_end = i

                start = None

        if start is not None:

            if (w-start) > (longest_end-longest_start):

                longest_start = start
                longest_end = w

        gap_center = (

            longest_start +

            longest_end

        ) / 2

        steering = (

            gap_center / w

            -0.5

        ) * 2

        return np.clip(

            steering,

            -1,

            1

        )

    # ---------------------------------------------------

    def compute_confidence(self, binary):

        white = np.count_nonzero(binary)

        total = binary.size

        return white / total

    # ---------------------------------------------------

    def visualize(self, frame, mask):

        roi_y = int(frame.shape[0] * 0.60)

        color = cv2.cvtColor(

            mask,

            cv2.COLOR_GRAY2BGR

        )

        overlay = frame.copy()

        overlay[roi_y:, :] = cv2.addWeighted(

            overlay[roi_y:, :],

            0.6,

            color,

            0.4,

            0

        )

        return overlay