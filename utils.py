"""
utils.py
========

Small, reusable math helpers used across the project.

Keeping these in one place avoids copy-pasted geometry code and keeps the
planners readable. None of these functions hold any state.
"""

import math
from typing import Tuple


def euclidean(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Straight-line distance between two points a=(x1,y1) and b=(x2,y2)."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def octile(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """
    Octile distance: the exact shortest path length on an 8-connected grid
    with no obstacles. It is the ideal (admissible) A* heuristic for grids
    that allow diagonal moves, because it never overestimates the true cost.

        dx, dy = |x1-x2|, |y1-y2|
        octile = (dx + dy) + (sqrt(2) - 2) * min(dx, dy)
    """
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)


def normalize_angle(angle: float) -> float:
    """
    Wrap an angle to the range (-pi, pi].

    Robot heading arithmetic (theta + omega*dt) can drift outside this range;
    normalizing keeps angle comparisons (like heading error) correct.
    """
    return math.atan2(math.sin(angle), math.cos(angle))


def angle_to(from_xy: Tuple[float, float], to_xy: Tuple[float, float]) -> float:
    """Absolute bearing (radians) from one point toward another."""
    return math.atan2(to_xy[1] - from_xy[1], to_xy[0] - from_xy[0])


def world_to_grid(x: float, y: float) -> Tuple[int, int]:
    """
    Convert continuous world coordinates to integer grid indices.

    Our convention: each cell is 1x1 world unit, so the cell containing a
    point is simply the floor of its coordinates. Returned as (col, row) = (x, y).
    """
    return int(math.floor(x)), int(math.floor(y))


def grid_to_world(col: int, row: int) -> Tuple[float, float]:
    """Return the CENTER (in world coordinates) of a given grid cell."""
    return col + 0.5, row + 0.5


def clamp(value: float, low: float, high: float) -> float:
    """Constrain a value to the inclusive range [low, high]."""
    return max(low, min(high, value))
