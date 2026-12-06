"""
vehicle_controller.py

Hardware interface for JetRacer.

Only this file directly communicates with NvidiaRacecar.
Everything else sends target steering/throttle values here.
"""

import time
from enum import Enum

from jetracer.nvidia_racecar import NvidiaRacecar

from config import *


# ----------------------------------------------------------
# Vehicle States
# ----------------------------------------------------------

class VehicleState(Enum):
    IDLE = 0
    DRIVING = 1
    EMERGENCY_STOP = 2
    SHUTDOWN = 3


# ----------------------------------------------------------
# Vehicle Controller
# ----------------------------------------------------------

class VehicleController:

    def __init__(self):

        self.car = NvidiaRacecar()

        self.state = VehicleState.IDLE

        self.current_steering = 0.0
        self.current_throttle = 0.0

        self.target_steering = 0.0
        self.target_throttle = 0.0

        self.last_command_time = time.time()

        # Safe startup

        self.car.steering = 0.0
        self.car.throttle = 0.0

        print("[Vehicle] Calibrating...")

        time.sleep(STARTUP_DELAY)

        print("[Vehicle] Ready")

    # ------------------------------------------------------

    def set_target(self, steering, throttle):

        if self.state == VehicleState.EMERGENCY_STOP:
            return

        self.target_steering = max(
            -MAX_STEERING,
            min(MAX_STEERING, steering)
        )

        self.target_throttle = max(
            0.0,
            min(MAX_THROTTLE, throttle)
        )

        self.last_command_time = time.time()

        if throttle > 0:
            self.state = VehicleState.DRIVING
        else:
            self.state = VehicleState.IDLE

    # ------------------------------------------------------

    def update(self):

        # ----------------------------------
        # Command timeout
        # ----------------------------------

        if time.time() - self.last_command_time > COMMAND_TIMEOUT:

            self.stop()

            return

        # ----------------------------------
        # Steering smoothing
        # ----------------------------------

        steering_error = (
            self.target_steering -
            self.current_steering
        )

        self.current_steering += (
            steering_error *
            STEERING_RESPONSE
        )

        # ----------------------------------
        # Throttle
        # ----------------------------------

        if self.target_throttle < self.current_throttle:

            # Brake immediately

            self.current_throttle = self.target_throttle

        else:

            throttle_error = (
                self.target_throttle -
                self.current_throttle
            )

            self.current_throttle += (
                throttle_error *
                THROTTLE_RESPONSE
            )

        # ----------------------------------
        # Safety clamp
        # ----------------------------------

        self.current_steering = max(
            -MAX_STEERING,
            min(MAX_STEERING, self.current_steering)
        )

        self.current_throttle = max(
            0.0,
            min(MAX_THROTTLE, self.current_throttle)
        )
        # ----------------------------------
        # Send to hardware
        # ----------------------------------

        self.car.steering = self.current_steering
        self.car.throttle = self.current_throttle

    # ------------------------------------------------------

    def emergency_stop(self):

        self.state = VehicleState.EMERGENCY_STOP

        self.target_throttle = 0.0
        self.current_throttle = 0.0

        self.car.throttle = 0.0

        print("[Vehicle] EMERGENCY STOP")

    # ------------------------------------------------------

    def reset_emergency(self):

        if self.state == VehicleState.EMERGENCY_STOP:

            self.state = VehicleState.IDLE

            self.last_command_time = time.time()

            print("[Vehicle] Emergency Reset")

    # ------------------------------------------------------

    def stop(self):

        self.state = VehicleState.IDLE

        self.target_throttle = 0.0
        self.current_throttle = 0.0
        self.car.throttle = 0.0
        self.car.steering = 0.0

    # ------------------------------------------------------

    def shutdown(self):

        self.stop()

        self.state = VehicleState.SHUTDOWN

        self.car.steering = 0.0

        print("[Vehicle] Shutdown")
        self.car.throttle = 0.0 

    # ------------------------------------------------------

    def get_status(self):

        return {

            "state": self.state.name,

            "steering": self.current_steering,

            "throttle": self.current_throttle,

            "target_steering": self.target_steering,

            "target_throttle": self.target_throttle,

            "last_command_age":
                time.time() - self.last_command_time

        }
    
    def __del__(self):

        try:
            self.shutdown()
        except:
            pass