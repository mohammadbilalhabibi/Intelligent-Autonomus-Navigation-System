"""
robot.py
========

The robot's STATE and MOTION MODEL.

We model a differential-drive-like robot with a simple unicycle motion model.
Its state is:
    x, y   -> position in the world (continuous)
    theta  -> heading angle (radians), 0 = facing +x
    v      -> current forward speed
    omega  -> current turn rate (angular velocity)

Encapsulating the motion model here means the local planner (DWA) can ask the
robot "if I applied command (v, omega) for dt seconds, where would I end up?"
without duplicating the physics.
"""

import math
from dataclasses import dataclass

import numpy as np

from utils import normalize_angle


@dataclass
class Robot:
    """Holds the robot's continuous state and advances it with a motion model."""

    x: float
    y: float
    theta: float = 0.0     # heading in radians
    v: float = 0.0         # current forward speed
    omega: float = 0.0     # current angular velocity

    @property
    def position(self):
        """Convenience: current (x, y) as a tuple."""
        return (self.x, self.y)

    @staticmethod
    def motion(state, v: float, omega: float, dt: float):
        """
        Unicycle motion model. PURE function (no side effects): given a state
        [x, y, theta, v, omega], apply command (v, omega) for dt seconds and
        return the new state.

            x'     = x + v * cos(theta) * dt
            y'     = y + v * sin(theta) * dt
            theta' = theta + omega * dt

        Used by DWA to roll candidate trajectories forward in time.
        """
        x, y, theta, _, _ = state
        theta = normalize_angle(theta + omega * dt)
        x = x + v * math.cos(theta) * dt
        y = y + v * math.sin(theta) * dt
        return np.array([x, y, theta, v, omega])

    def state_vector(self):
        """Return the robot state as a NumPy array [x, y, theta, v, omega]."""
        return np.array([self.x, self.y, self.theta, self.v, self.omega])

    def apply(self, v: float, omega: float, dt: float) -> None:
        """
        Actually MOVE the robot: commit the chosen (v, omega) command for one
        real timestep, updating the stored state in place.
        """
        new_state = self.motion(self.state_vector(), v, omega, dt)
        self.x, self.y, self.theta, self.v, self.omega = new_state
