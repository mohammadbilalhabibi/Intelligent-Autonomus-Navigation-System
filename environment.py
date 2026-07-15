"""
environment.py
==============

The world model: a 2D OCCUPANCY GRID.

The environment is represented as a NumPy array `grid` of shape (height, width)
where:
    0 -> free cell
    1 -> occupied cell (static obstacle)

This class is the single source of truth about the map. Both planners query it:
    - A* asks "is this cell free / walkable?"
    - DWA asks "how far is this point from the nearest obstacle?" and
      "does this trajectory collide?"

It also owns the DYNAMIC obstacles: circles that patrol back and forth along a
line segment. They are deliberately NOT baked into the occupancy grid:
    - the global A* plan ignores them (a one-time plan cannot account for
      something that moves),
    - the local DWA planner avoids them in real time, even PREDICTING where
      they will be during each candidate trajectory.
This split of responsibilities (static -> global, dynamic -> local) is a key
design decision of the two-layer architecture.
"""

import numpy as np
from typing import List, Tuple

from utils import world_to_grid


class DynamicObstacle:
    """
    A circular obstacle that patrols back and forth between two endpoints
    at constant speed (like a person pacing a corridor).
    """

    def __init__(self, x1: float, y1: float, x2: float, y2: float,
                 speed: float, radius: float):
        self.p1 = np.array([x1, y1], dtype=np.float64)
        self.p2 = np.array([x2, y2], dtype=np.float64)
        self.speed = speed
        self.radius = radius

        segment = self.p2 - self.p1
        self.length = float(np.linalg.norm(segment))
        self._unit = segment / self.length   # direction of the patrol line

        # Arc-length position along the segment (0 = at p1, length = at p2)
        # and current travel direction (+1 toward p2, -1 back toward p1).
        self._s = 0.0
        self._dir = 1.0

    @property
    def position(self) -> np.ndarray:
        """Current (x, y) center of the obstacle."""
        return self.p1 + self._unit * self._s

    def update(self, dt: float) -> None:
        """Advance the patrol by dt seconds, bouncing at the endpoints."""
        self._s += self._dir * self.speed * dt
        if self._s >= self.length:
            self._s = self.length
            self._dir = -1.0
        elif self._s <= 0.0:
            self._s = 0.0
            self._dir = 1.0

    def predict(self, t: float) -> np.ndarray:
        """
        Predict the obstacle's (x, y) center `t` seconds in the FUTURE without
        moving it. The back-and-forth patrol is a triangle wave in arc length:
        we advance in 'phase' space of period 2*length and fold it back.
        DWA uses this so the robot anticipates the obstacle instead of only
        reacting to where it is right now.
        """
        # Phase in [0, 2L): 0..L means moving toward p2, L..2L means returning.
        phase = self._s if self._dir > 0 else 2.0 * self.length - self._s
        phase = (phase + self.speed * t) % (2.0 * self.length)
        s = phase if phase <= self.length else 2.0 * self.length - phase
        return self.p1 + self._unit * s


class Environment:
    """A 2D occupancy-grid world with static walls and patrolling obstacles."""

    def __init__(self, width: int, height: int,
                 obstacles: List[Tuple[int, int, int, int]],
                 dynamic_obstacles: List[Tuple[float, float, float,
                                               float, float, float]] = None):
        self.width = width
        self.height = height

        # grid[row, col] -> indexed as grid[y, x]. Start all-free (zeros).
        self.grid = np.zeros((height, width), dtype=np.uint8)

        # Mark each rectangular obstacle region as occupied.
        for (x_min, y_min, x_max, y_max) in obstacles:
            x0 = max(0, x_min)
            y0 = max(0, y_min)
            x1 = min(width, x_max)
            y1 = min(height, y_max)
            self.grid[y0:y1, x0:x1] = 1

        # Pre-compute obstacle cell CENTERS as an (N, 2) array of (x, y) points.
        occupied_rows, occupied_cols = np.where(self.grid == 1)
        self.obstacle_points = np.column_stack(
            (occupied_cols + 0.5, occupied_rows + 0.5)
        ).astype(np.float64)

        # Pre-compute a DISTANCE FIELD (a.k.a. ESDF): for every cell, the
        # Euclidean distance from its center to the nearest obstacle center.
        # The map is static, so we pay this cost ONCE. Afterwards, DWA gets a
        # trajectory's clearance with O(1) array lookups per point instead of
        # scanning all obstacles every timestep -> the simulation stays fast.
        self.dist_field = self._build_distance_field()

        # Moving obstacles (kept OUT of the grid; handled by DWA at runtime).
        self.dynamic_obstacles = [
            DynamicObstacle(*spec) for spec in (dynamic_obstacles or [])
        ]

    def _build_distance_field(self) -> np.ndarray:
        """
        Compute, for each grid cell, the distance to the nearest obstacle.
        Done once via a single vectorized broadcast over all cell centers.
        Returns an array shaped (height, width) in world units.
        """
        # All cell centers as an (H*W, 2) array of (x, y).
        rows, cols = np.mgrid[0:self.height, 0:self.width]
        centers = np.column_stack(
            (cols.ravel() + 0.5, rows.ravel() + 0.5)
        ).astype(np.float64)

        if self.obstacle_points.shape[0] == 0:
            # No obstacles -> effectively infinite clearance everywhere.
            return np.full((self.height, self.width), np.inf)

        # (HW, 1, 2) - (1, N, 2) -> min distance to any obstacle per cell.
        diff = centers[:, None, :] - self.obstacle_points[None, :, :]
        dists = np.sqrt(np.sum(diff ** 2, axis=2))
        field = np.min(dists, axis=1)
        return field.reshape(self.height, self.width)

    # ------------------------------------------------------------------
    # Queries used by A* (grid-cell level)
    # ------------------------------------------------------------------
    def in_bounds(self, col: int, row: int) -> bool:
        """True if the (col, row) cell lies inside the grid."""
        return 0 <= col < self.width and 0 <= row < self.height

    def is_free_cell(self, col: int, row: int) -> bool:
        """True if the cell is inside the map AND not an obstacle."""
        return self.in_bounds(col, row) and self.grid[row, col] == 0

    # ------------------------------------------------------------------
    # Queries used by DWA (continuous / world level)
    # ------------------------------------------------------------------
    def is_free_point(self, x: float, y: float) -> bool:
        """True if a continuous world point falls in a free cell."""
        col, row = world_to_grid(x, y)
        return self.is_free_cell(col, row)

    def min_distance_to_obstacles(self, points: np.ndarray) -> float:
        """
        Given an (M, 2) array of world points (e.g. a predicted trajectory),
        return the smallest clearance (distance to the nearest obstacle) along
        those points, using the precomputed distance field for speed.

        Points that fall OUTSIDE the map are treated as clearance 0 (a
        collision) so the robot is never rewarded for driving off the grid.
        """
        cols = np.floor(points[:, 0]).astype(int)
        rows = np.floor(points[:, 1]).astype(int)

        in_bounds = ((cols >= 0) & (cols < self.width) &
                     (rows >= 0) & (rows < self.height))

        dists = np.zeros(points.shape[0], dtype=np.float64)
        # Out-of-bounds points keep distance 0 -> flagged as collision.
        if np.any(in_bounds):
            dists[in_bounds] = self.dist_field[rows[in_bounds], cols[in_bounds]]
        return float(np.min(dists))

    # ------------------------------------------------------------------
    # Dynamic obstacles
    # ------------------------------------------------------------------
    def update_dynamic(self, dt: float) -> None:
        """Advance every patrolling obstacle by one timestep."""
        for obs in self.dynamic_obstacles:
            obs.update(dt)

    def predict_dynamic(self, times: np.ndarray) -> np.ndarray:
        """
        Predict all dynamic obstacle centers at each future time offset.

        `times` is a (T,) array of seconds from now (e.g. the rollout times of
        a DWA trajectory). Returns a (T, K, 2) array for K obstacles, or an
        empty (T, 0, 2) array if there are none.
        """
        if not self.dynamic_obstacles:
            return np.zeros((len(times), 0, 2))
        return np.array([
            [obs.predict(t) for obs in self.dynamic_obstacles] for t in times
        ])

    @property
    def dynamic_radii(self) -> np.ndarray:
        """Radii of all dynamic obstacles as a (K,) array."""
        return np.array([obs.radius for obs in self.dynamic_obstacles])
