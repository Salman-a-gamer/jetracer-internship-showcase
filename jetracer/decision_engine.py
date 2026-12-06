"""
decision_engine.py

Fuses YOLO detections and OpenCV free-space detection
to generate steering and throttle commands.
"""

from config import *
from classes import *


class DecisionEngine:

    def __init__(self):

        self.previous_steering = 0.0
        self.stop_counter = 0

    # ----------------------------------------------------

    def decide(self, detections, freespace):

        # -------------------------------
        # Default behaviour
        # -------------------------------

        steering = freespace["steering"]

        total_weight = 0.0
        weighted_sum = 0.0

        nearest_area = 0.0
        nearest_object = None

        obstacle_count = 0

        stop = False
        reason = "Following free space"

        # -------------------------------
        # Process detections
        # -------------------------------

        for det in detections:

            label = det["label"]

            # Defensive check
            if label in NON_OBSTACLE_CLASSES:
                continue

            if label not in OBSTACLE_CLASSES:
                continue

            area = det["area"]

            if area < MIN_BOX_AREA:
                continue

            cx, cy = det["center"]

            # Ignore distant objects
            if cy < CAMERA_HEIGHT * 0.50:
                continue

            confidence = det["confidence"]

            offset = (
                cx - CAMERA_WIDTH / 2
            ) / (CAMERA_WIDTH / 2)

            class_weight = CLASS_WEIGHT[label]

            influence = (
                confidence *
                area *
                class_weight *
                (1.0 - abs(offset))
            )

            influence = min(influence, 0.80)

            weighted_sum += (-offset) * influence
            total_weight += influence

            obstacle_count += 1

            if area > nearest_area:

                nearest_area = area
                nearest_object = label

            # -----------------------
            # Person handling
            # -----------------------

            if label == "person":

                if area > PERSON_STOP_AREA:

                    stop = True

                    reason = (
                        f"Emergency Stop : Person "
                        f"({area:.2f})"
                    )

            elif area > EMERGENCY_STOP_AREA:

                stop = True

                reason = (
                    f"Emergency Stop : {label} "
                    f"({area:.2f})"
                )

        # -------------------------------
        # Combine YOLO + Free Space
        # -------------------------------

        if total_weight >= 0.05:

            steering += (

                weighted_sum /

                total_weight

            ) * OBSTACLE_STEERING_GAIN

        # -------------------------------
        # Free-space confidence
        # -------------------------------

        if freespace["confidence"] < 0.15:

            steering *= 0.70

        # -------------------------------
        # Clamp steering
        # -------------------------------

        steering = max(

            -MAX_STEERING,

            min(MAX_STEERING, steering)

        )

        # -------------------------------
        # Steering smoothing
        # -------------------------------

        steering = (

            (1.0 - STEERING_SMOOTHING)
            * self.previous_steering +

            STEERING_SMOOTHING
            * steering

        )

        # -------------------------------
        # Deadband
        # -------------------------------

        if abs(steering) < 0.05:

            steering = 0.0

        # -------------------------------
        # Steering rate limiter
        # -------------------------------

        delta = steering - self.previous_steering

        if delta > MAX_STEERING_CHANGE:

            steering = (

                self.previous_steering +

                MAX_STEERING_CHANGE

            )

        elif delta < -MAX_STEERING_CHANGE:

            steering = (

                self.previous_steering -

                MAX_STEERING_CHANGE

            )

        self.previous_steering = steering

        # -------------------------------
        # Throttle logic
        # -------------------------------

        if nearest_area > 0.12:

            throttle = MIN_THROTTLE

        elif nearest_area > 0.06:

            throttle = 0.15

        else:

            throttle = DEFAULT_THROTTLE

        # -------------------------------
        # Stop debounce
        # -------------------------------

        if stop:

            self.stop_counter += 1

        else:

            self.stop_counter = 0

        if self.stop_counter >= STOP_CONFIRM_FRAMES:

            throttle = 0.0

            stop = True

        else:

            stop = False

        # -------------------------------
        # Direction
        # -------------------------------

        if steering < -0.10:

            direction = "LEFT"

        elif steering > 0.10:

            direction = "RIGHT"

        else:

            direction = "STRAIGHT"

        return {

            "steering": steering,

            "throttle": throttle,

            "stop": stop,

            "reason": reason,

            "nearest_object": nearest_object,

            "nearest_area": nearest_area,

            "obstacle_count": obstacle_count,

            "direction": direction

        }