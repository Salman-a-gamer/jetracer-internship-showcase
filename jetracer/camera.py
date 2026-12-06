"""
camera.py

Camera interface for JetRacer using the CSI camera.

Features
--------
- CSI camera via GStreamer
- Automatic reconnect
- FPS measurement
- Safe shutdown
"""

import cv2
import time

from config import *


class Camera:

    def __init__(self):

        self.cap = None

        self.frame_count = 0
        self.current_fps = 0
        self.last_time = time.time()

        self.open()

    # --------------------------------------------------

    def _gstreamer_pipeline(self):

        return (
            "nvarguscamerasrc ! "
            "video/x-raw(memory:NVMM), "
            f"width={CAMERA_WIDTH}, "
            f"height={CAMERA_HEIGHT}, "
            "format=(string)NV12, "
            f"framerate={CAMERA_FPS}/1 ! "
            "nvvidconv flip-method=0 ! "
            "video/x-raw, format=(string)BGRx ! "
            "videoconvert ! "
            "video/x-raw, format=(string)BGR ! "
            "appsink drop=true sync=false"
        )

    # --------------------------------------------------

    def open(self):

        print("[Camera] Opening CSI camera...")

        pipeline = self._gstreamer_pipeline()

        self.cap = cv2.VideoCapture(
            pipeline,
            cv2.CAP_GSTREAMER
        )

        if not self.cap.isOpened():

            raise RuntimeError(
                "Unable to open CSI camera."
            )

        print("[Camera] Camera Ready")

    # --------------------------------------------------

    def reconnect(self):

        print("[Camera] Reconnecting...")

        self.release()

        time.sleep(1)

        self.open()

    # --------------------------------------------------

    def read(self):

        if self.cap is None:

            self.reconnect()

        success, frame = self.cap.read()

        if not success:

            self.reconnect()

            success, frame = self.cap.read()

            if not success:

                return None

        self.frame_count += 1

        self._calculate_fps()

        return frame

    # --------------------------------------------------

    def _calculate_fps(self):

        now = time.time()

        elapsed = now - self.last_time

        if elapsed >= 1.0:

            self.current_fps = self.frame_count / elapsed

            self.frame_count = 0

            self.last_time = now

    # --------------------------------------------------

    def get_fps(self):

        return self.current_fps

    # --------------------------------------------------

    def get_resolution(self):

        if self.cap is None:

            return (0, 0)

        return (
            int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        )

    # --------------------------------------------------

    def is_open(self):

        return (
            self.cap is not None
            and self.cap.isOpened()
        )

    # --------------------------------------------------

    def release(self):

        if self.cap is not None:

            self.cap.release()

            self.cap = None

            print("[Camera] Released")

    # --------------------------------------------------

    def __del__(self):

        self.release()