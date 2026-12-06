"""
debug_overlay.py

Draws debugging information on the camera frame.

This module NEVER changes steering or throttle.
It only visualizes the current system state.
"""

import cv2
import math


class DebugOverlay:

    def __init__(self):
        pass

    # ----------------------------------------------------

    def draw_boxes(self, frame, detections):

        for det in detections:

            if det is None:
                continue

            if "bbox" not in det:
                continue

            x1, y1, x2, y2 = det["bbox"]

            h, w = frame.shape[:2]

            x1 = max(0, min(int(x1), w - 1))
            y1 = max(0, min(int(y1), h - 1))
            x2 = max(0, min(int(x2), w - 1))
            y2 = max(0, min(int(y2), h - 1))

            label = det["label"]
            conf = det["confidence"]

            color = (0,255,0)

            if label == "person":
                color = (0,0,255)

            elif label in ["car","truck","bus"]:
                color = (0,255,255)

            cv2.rectangle(
                frame,
                (x1,y1),
                (x2,y2),
                color,
                2
            )

            text = f"{label} {conf:.2f}"

            cv2.putText(
                frame,
                text,
                (x1,max(20,y1-8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        return frame

    # ----------------------------------------------------

    def draw_steering(self, frame, steering):

        h, w = frame.shape[:2]

        center = (w//2, h-40)

        length = 90

        angle = steering * 45

        rad = math.radians(angle)   

        end = (

            int(center[0] + length*math.sin(rad)),

            int(center[1] - length*math.cos(rad))

        )

        cv2.arrowedLine(

            frame,

            center,

            end,

            (255,0,0),

            4,

            tipLength=0.25

        )

        return frame

    # ----------------------------------------------------

    def draw_status(

        self,

        frame,

        vehicle_status,

        command,

        fps,

        yolo_fps=None

    ):

        x = 10
        y = 25

        lines = [

            f"FPS : {fps:.1f}",

            f"YOLO FPS : {yolo_fps:.1f}" if yolo_fps is not None else "",

            f"State : {vehicle_status.get('state','UNKNOWN')}",

            f"Throttle : {vehicle_status.get('throttle',0):.2f}",

            f"Steering : {vehicle_status.get('steering',0):.2f}",

            f"Direction : {command.get('direction','UNKNOWN')}",

            f"Decision : {command.get('reason','None')}",

            f"Nearest : {command.get('nearest_object','None')}",

            f"Objects : {command.get('obstacle_count',0)}"

        ]

        for line in lines:

            if line == "":
                continue

            cv2.putText(

                frame,

                line,

                (x,y),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.55,

                (255,255,255),

                2

            )

            y += 22

        return frame

    # ----------------------------------------------------

    def draw_emergency(self, frame):

        h, w = frame.shape[:2]

        cv2.rectangle(

            frame,

            (0,0),

            (w,60),

            (0,0,255),

            -1

        )

        cv2.putText(

            frame,

            "EMERGENCY STOP",

            (w//2-150,40),

            cv2.FONT_HERSHEY_SIMPLEX,

            1.0,

            (255,255,255),

            3

        )

        return frame

    # ----------------------------------------------------

    def draw_freespace(self, frame, mask):

        roi_y = int(frame.shape[0] * 0.60)

        overlay = frame.copy()

        color_mask = cv2.applyColorMap(mask, cv2.COLORMAP_OCEAN)

        overlay[roi_y:, :] = cv2.addWeighted(
            overlay[roi_y:, :],
            0.75,
            color_mask,
            0.25,
            0
        )

        return overlay

    # ----------------------------------------------------

    def draw(

        self,

        frame,

        detections,

        freespace,

        command,

        vehicle_status,

        fps,

        yolo_fps=None

    ):

        frame = self.draw_boxes(frame, detections)

        frame = self.draw_freespace(

            frame,

            freespace.get("mask",None)

        )

        frame = self.draw_steering(

            frame,

            command["steering"]

        )

        frame = self.draw_status(

            frame,

            vehicle_status,

            command,

            fps,

            yolo_fps

        )

        if command["stop"]:

            frame = self.draw_emergency(frame)

        return frame