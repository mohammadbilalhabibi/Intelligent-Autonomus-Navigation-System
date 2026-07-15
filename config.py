"""
config.py
=========

Central configuration hub for the entire navigation system.

Every tunable parameter lives here so that experiments (a graded requirement)
can be run by editing ONE file instead of hunting through the code base.

The file is intentionally plain data (no logic) grouped into small dataclasses
so the rest of the project can import a single object and read settings from it.
"""

from dataclasses import dataclass, field
from typing import List, Tuple
import math


# ---------------------------------------------------------------------------
# 1. ENVIRONMENT / MAP SETTINGS
# ---------------------------------------------------------------------------
@dataclass
class EnvConfig:
    """Settings that describe the world (the 2D occupancy grid)."""

    width: int = 50          # number of grid cells in the x direction
    height: int = 50         # number of grid cells in the y direction

    # Start and goal are given in continuous (x, y) world coordinates.
    # Because each cell is 1x1 world unit, these also map directly to cells.
    start: Tuple[float, float] = (4.0, 4.0)
    goal: Tuple[float, float] = (45.0, 45.0)

    # Static obstacles are axis-aligned rectangles: (x_min, y_min, x_max, y_max).
    # They are filled into the occupancy grid as "occupied" (value = 1).
    obstacles: List[Tuple[int, int, int, int]] = field(default_factory=lambda: [
        (10, 0, 14, 30),     # vertical wall coming down from the top
        (25, 20, 29, 50),    # vertical wall coming up from the bottom
        (35, 0, 39, 25),     # another partial vertical wall
        (14, 38, 30, 42),    # horizontal wall
    ])

    # DYNAMIC obstacles: circles that patrol back and forth between two points.
    # Each entry is (x1, y1, x2, y2, speed, radius):
    #   (x1, y1) -> (x2, y2) is the patrol segment,
    #   speed    is how fast it moves (world units / s),
    #   radius   is the circle's size.
    # They are NOT part of the occupancy grid: the global A* plan ignores them
    # (they move, so a static plan can't account for them) and the local DWA
    # planner is responsible for dodging them in real time.
    # Each patrol is placed to CROSS the global path roughly perpendicularly in
    # OPEN space, so the robot can stop at a standoff (off the obstacle's track)
    # and wait for it to pass -- rather than sharing a corridor with it, which
    # would make a stationary robot get run over.
    dynamic_obstacles: List[Tuple[float, float, float, float, float, float]] = field(
        default_factory=lambda: [
            (19.0, 20.0, 19.0, 31.0, 0.6, 1.0),   # vertical, crosses path near (19,25)
            (37.0, 26.0, 37.0, 35.0, 0.5, 1.0),   # vertical, crosses path near (37,28)
            (37.0, 40.0, 43.0, 40.0, 0.5, 1.0),   # horizontal, crosses path near (43,40)
        ])


# ---------------------------------------------------------------------------
# 1b. ALTERNATIVE SCENARIOS (selectable from the command line)
# ---------------------------------------------------------------------------
# Each scenario is a set of overrides applied on top of the default EnvConfig.
# "crossing" is a focused demo of the WAITING behaviour: the robot must pass a
# narrow corridor while a "pedestrian" obstacle crosses it. There is no room to
# go around, so the robot stops, waits for the pedestrian to clear, then goes.
SCENARIOS = {
    "default": {},   # the rich map above (obstacle avoidance showcase)
    "crossing": {
        "start": (25.0, 3.0),
        "goal": (25.0, 46.0),
        # Four big quadrant walls leave a PLUS-shaped free space: a NARROW
        # vertical corridor (x in [24,26), just 2 cells wide) for the robot and
        # a wider horizontal corridor (y in [23,27)) for the crossing
        # pedestrian. They meet at the intersection (25,25). The vertical
        # corridor is deliberately only ~2 cells wide so the robot cannot hug a
        # wall and slip past -- it must cross through the middle, so when the
        # pedestrian sits on the intersection there is genuinely no way through
        # and the robot has to stop and WAIT.
        "obstacles": [
            (0, 0, 24, 23),
            (26, 0, 50, 23),
            (0, 27, 24, 50),
            (26, 27, 50, 50),
        ],
        # A single "pedestrian" that STARTS on the intersection (blocking the
        # robot the moment it arrives) and patrols left-right across it. A
        # safety-first robot (cautious_safety) holds its position for ~20 s
        # until there is a large, clear gap, then crosses; a speed-first robot
        # (aggressive_speed / balanced) instead squeezes through the first gap
        # it finds. Same map, different weights -> visibly different behaviour.
        "dynamic_obstacles": [
            (25.0, 25.0, 48.0, 25.0, 1.0, 1.3),
        ],
    },
}


# ---------------------------------------------------------------------------
# 2. ROBOT SETTINGS (kinematics / dynamics)
# ---------------------------------------------------------------------------
@dataclass
class RobotConfig:
    """Physical limits of the robot. DWA must respect these constraints."""

    radius: float = 0.6              # robot body radius (world units) for collision

    max_speed: float = 1.4           # maximum forward speed  v      (units / s)
    min_speed: float = 0.0           # minimum forward speed (no reverse)
    max_yaw_rate: float = math.radians(120.0)   # maximum turn rate omega (rad / s)

    max_accel: float = 0.5           # max linear acceleration   (units / s^2)
    max_delta_yaw_rate: float = math.radians(240.0)  # max angular accel (rad / s^2)

    # Resolution used when sampling the dynamic window.
    v_resolution: float = 0.05       # step size when sampling forward speeds
    yaw_rate_resolution: float = math.radians(2.0)   # step size for turn rates


# ---------------------------------------------------------------------------
# 3. DWA (LOCAL PLANNER) SETTINGS
# ---------------------------------------------------------------------------
@dataclass
class DWAConfig:
    """Parameters that control the Dynamic Window Approach."""

    dt: float = 0.1                  # simulation timestep (s)
    predict_time: float = 2.0        # how far into the future each candidate is rolled out (s)

    # Distance (world units) at which a waypoint on the global path is considered
    # "reached" so the local planner can aim at the next one.
    waypoint_tolerance: float = 2.0

    # How far ahead along the global path to place the local goal (lookahead).
    lookahead: int = 8

    # Distance to the FINAL goal at which we declare success.
    goal_tolerance: float = 1.0

    # Clearance (distance to nearest obstacle) is capped at this value before
    # normalization so that "very far" candidates are not over-rewarded.
    max_clearance: float = 4.0

    # Extra safety buffer (world units) kept from MOVING obstacles only. Static
    # walls use the exact robot radius (so the robot can still fit through the
    # narrow gaps on its A* route), but moving obstacles are less predictable,
    # so the robot keeps this additional cushion and stops a little earlier.
    dynamic_safety_margin: float = 0.5


# ---------------------------------------------------------------------------
# 4. OPTIMIZER / MULTI-OBJECTIVE WEIGHTS  (the optional extension)
# ---------------------------------------------------------------------------
@dataclass
class Weights:
    """
    Weights for the multi-objective scoring function.

    The base score function required by the brief is:

        Score = 0.5 * heading + 0.3 * obstacle_distance + 0.2 * velocity

    The optional extension (Multi-Objective Optimization) adds a smoothness
    term and lets the user re-balance behaviour between:
        - speed      -> 'velocity'
        - safety     -> 'clearance' (obstacle distance)
        - smoothness -> 'smoothness'
    'heading' keeps the robot progressing toward the (local) goal.
    """

    heading: float = 0.5
    clearance: float = 0.3
    velocity: float = 0.2
    smoothness: float = 0.0          # 0 by default -> matches the base brief exactly


# A few ready-made "personalities" for the live demo / experiments.
# Switch PROFILE below to see clearly different robot behaviours.
WEIGHT_PROFILES = {
    "balanced": Weights(heading=0.5, clearance=0.3, velocity=0.2, smoothness=0.1),
    "aggressive_speed": Weights(heading=0.4, clearance=0.1, velocity=0.5, smoothness=0.0),
    "cautious_safety": Weights(heading=0.3, clearance=0.6, velocity=0.1, smoothness=0.1),
    "smooth": Weights(heading=0.45, clearance=0.2, velocity=0.15, smoothness=0.2),
    "base_brief": Weights(heading=0.5, clearance=0.3, velocity=0.2, smoothness=0.0),
    # Deliberate FAILURE-CASE demo: an over-weighted smoothness term makes
    # turning so costly that the robot freezes rather than take a sharp turn
    # around a wall corner. Useful for the report's "failure cases" section.
    "too_smooth": Weights(heading=0.4, clearance=0.2, velocity=0.1, smoothness=0.3),
}


# ---------------------------------------------------------------------------
# 5. TOP-LEVEL CONFIG  (imported by the rest of the project)
# ---------------------------------------------------------------------------
@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    dwa: DWAConfig = field(default_factory=DWAConfig)

    # Choose which weight profile the demo starts with.
    profile: str = "balanced"

    @property
    def weights(self) -> Weights:
        """Return the Weights object for the currently selected profile."""
        return WEIGHT_PROFILES[self.profile]


# A single, ready-to-import instance used across the project.
CONFIG = Config()
