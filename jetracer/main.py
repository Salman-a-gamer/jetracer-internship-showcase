"""
main.py

Main entry point for JetRacer Autonomous Navigation.
"""

import os
import sys
import time
import signal
import cv2
import traceback

from config import *

from camera import Camera
from yolo_detector import YOLODetector
from freespace_detector import FreeSpaceDetector
from decision_engine import DecisionEngine
from vehicle_controller import VehicleController
from debug_overlay import DebugOverlay




running = True


def signal_handler(sig, frame):
    global running
    running = False


signal.signal(signal.SIGINT, signal_handler)


def countdown():

    print("\nStarting in...")

    for i in [3, 2, 1]:

        print(i)

        time.sleep(1)

    print("GO\n")


def warmup_camera(camera):

    print("Warming camera...")

    for _ in range(20):
        camera.read()

    print("Camera Ready")


def main():

    global running

    print("=" * 50)
    print("JetRacer Autonomous Navigation")
    print("=" * 50)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(MODEL_PATH)

    print("Initializing Camera...")
    camera = Camera()

    warmup_camera(camera)

    print("Loading YOLO...")
    detector = YOLODetector()

    print("Loading Free Space Detector...")
    freespace_detector = FreeSpaceDetector()

    print("Loading Decision Engine...")
    decision_engine = DecisionEngine()

    print("Connecting Vehicle...")
    vehicle = VehicleController()
    vehicle.stop()

    overlay = DebugOverlay()

    countdown()

    print("Running...\n")

    try:

        while running:

            frame = camera.read()

            if frame is None:
                continue

            # -----------------------
            # YOLO
            # -----------------------

            try:
                detections = detector.detect(frame)
            except Exception as e:
                print("YOLO ERROR:", e)
                detections = []

            # -----------------------
            # Free Space
            # -----------------------

            try:
                freespace = freespace_detector.detect(frame)
            except Exception as e:
                print("FreeSpace ERROR:", e)
                continue

            # -----------------------
            # Decision
            # -----------------------

            command = decision_engine.decide(
                detections,
                freespace
            )

            # -----------------------
            # Vehicle
            # -----------------------

            if command["stop"]:
                vehicle.emergency_stop()
            else:
                vehicle.reset_emergency()
                vehicle.set_target(
                    command["steering"],
                    command["throttle"]
                )

            vehicle.update()

            status = vehicle.get_status()

            # -----------------------
            # Display
            # -----------------------

            frame = overlay.draw(
                frame,
                detections,
                freespace,
                command,
                status,
                camera.get_fps(),
                detector.get_fps()
            )

            cv2.imshow("JetRacer", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("e"):
                vehicle.emergency_stop()

            elif key == ord("r"):
                vehicle.reset_emergency()

    except KeyboardInterrupt:

        print("\nInterrupted by user.")

    except Exception as e:

        print("\nFATAL ERROR:", e)
        traceback.print_exc()

    finally:

        print("\nStopping Vehicle...")

        try:
            vehicle.emergency_stop()
        except:
            pass

        try:
            vehicle.shutdown()
        except:
            pass

        try:
            camera.release()
        except:
            pass

        cv2.destroyAllWindows()

        print("Shutdown Complete")


if __name__ == "__main__":

    main()