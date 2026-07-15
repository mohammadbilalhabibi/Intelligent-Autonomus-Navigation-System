"""
dwa.py
======

LOCAL PLANNER: a manual implementation of the Dynamic Window Approach (DWA).

While A* plans the whole route once, DWA runs EVERY timestep. It answers:
"given my current speed and the robot's acceleration limits, what velocity
command (v, omega) should I execute right now?"

The algorithm has three stages:
    1. DYNAMIC WINDOW  - the set of (v, omega) the robot can actually reach in
       the next dt, given its current velocity and acceleration limits.
    2. TRAJECTORY ROLL-OUT - for each sampled (v, omega), simulate the motion
       model forward for `predict_time` seconds to get a short trajectory.
    3. SCORING - rate each collision-free trajectory (heading toward goal,
       clearance from obstacles, speed, smoothness) and pick the best.

DWA is what makes the robot *reactive*: it respects real motion constraints and
avoids obstacles that the global path cut close to.
"""

import math

import numpy as np

from config import RobotConfig, DWAConfig
from environment import Environment
from robot import Robot
from optimizer import Candidate, MultiObjectiveOptimizer
from utils import normalize_angle, angle_to


class DWA:
    """Dynamic Window Approach local planner."""

    def __init__(self, environment: Environment, robot_cfg: RobotConfig,
                 dwa_cfg: DWAConfig, optimizer: MultiObjectiveOptimizer):
        self.env = environment
        self.rc = robot_cfg
        self.dc = dwa_cfg
        self.optimizer = optimizer

    # ------------------------------------------------------------------
    # Stage 1: the dynamic window
    # ------------------------------------------------------------------
    def _dynamic_window(self, v: float, omega: float):
        """
        Intersection of two constraint sets:
          Vs = absolute robot limits          [min_speed, max_speed] x [-yaw, +yaw]
          Vd = velocities reachable in one dt  given current (v, omega) & accel
        Returns [v_min, v_max, omega_min, omega_max].
        """
        rc, dt = self.rc, self.dc.dt

        # Absolute limits (Vs).
        vs = [rc.min_speed, rc.max_speed, -rc.max_yaw_rate, rc.max_yaw_rate]

        # Reachable in the next dt (Vd), from the current velocity.
        vd = [
            v - rc.max_accel * dt,
            v + rc.max_accel * dt,
            omega - rc.max_delta_yaw_rate * dt,
            omega + rc.max_delta_yaw_rate * dt,
        ]

        # The dynamic window is the overlap of Vs and Vd.
        return [
            max(vs[0], vd[0]),
            min(vs[1], vd[1]),
            max(vs[2], vd[2]),
            min(vs[3], vd[3]),
        ]

    # ------------------------------------------------------------------
    # Stage 2: roll a candidate trajectory forward
    # ------------------------------------------------------------------
    def _predict_trajectory(self, state, v: float, omega: float) -> np.ndarray:
        """
        Simulate applying constant (v, omega) from `state` for predict_time
        seconds. Returns an (M, 5) array of states along the trajectory.
        """
        traj = [np.array(state, dtype=np.float64)]
        time = 0.0
        s = np.array(state, dtype=np.float64)
        while time <= self.dc.predict_time:
            s = Robot.motion(s, v, omega, self.dc.dt)
            traj.append(s)
            time += self.dc.dt
        return np.array(traj)

    # ------------------------------------------------------------------
    # Stage 3: scoring helpers (raw objective values)
    # ------------------------------------------------------------------
    def _heading_score(self, traj: np.ndarray, local_goal) -> float:
        """
        How well the trajectory's END points toward the local goal.
        We take the angle between the final heading and the direction to the
        goal; smaller error -> higher score. Range roughly [0, pi] -> we return
        (pi - error) so that 'aimed straight at goal' is largest.
        """
        end = traj[-1]
        desired = angle_to((end[0], end[1]), local_goal)
        error = abs(normalize_angle(desired - end[2]))
        return np.pi - error

    def _clearance_score(self, traj: np.ndarray, dyn_pred: np.ndarray) -> float:
        """
        Distance from the trajectory to the nearest obstacle (safety),
        considering BOTH static walls and moving obstacles.

        `dyn_pred` is a (T, K, 2) array of PREDICTED dynamic-obstacle centers,
        one row per rollout timestep: point i of the trajectory is compared
        against where each obstacle will be at that same future moment. This
        makes the robot anticipate crossings instead of merely reacting.

        Returns -inf if the trajectory collides (within robot radius) so the
        optimizer discards it. Far-away clearance is capped so that being
        'extremely far' is not over-rewarded.
        """
        pts = traj[:, 0:2]  # (M, 2) x,y points along the path

        # Static walls: reject if the trajectory comes within the robot radius.
        static_clear = self.env.min_distance_to_obstacles(pts)
        if static_clear <= self.rc.radius:
            return -np.inf  # would hit a wall -> invalid candidate

        min_dist = static_clear

        # Dynamic obstacles: time-aligned distance check, minus their radius
        # (their surface, not their center, is what we must not touch). Moving
        # obstacles get an EXTRA safety margin, so the robot keeps a cushion and
        # stops a little earlier rather than grazing them.
        if dyn_pred.shape[1] > 0:
            n = min(len(pts), len(dyn_pred))
            diff = pts[:n, None, :] - dyn_pred[:n]        # (n, K, 2)
            d = np.sqrt(np.sum(diff ** 2, axis=2)) - self.env.dynamic_radii
            dyn_clear = float(np.min(d))
            if dyn_clear <= self.rc.radius + self.dc.dynamic_safety_margin:
                return -np.inf  # too close to a moving obstacle -> invalid
            min_dist = min(min_dist, dyn_clear)

        return min(min_dist, self.dc.max_clearance)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def plan(self, robot: Robot, local_goal, dist_to_goal=None):
        """
        Compute the best (v, omega) command for the current step.

        `dist_to_goal` (optional) is the distance to the FINAL goal. It is used
        to enforce a braking constraint so the robot can actually stop AT the
        goal instead of orbiting it: the fastest speed from which the robot can
        still decelerate to a halt within `dist_to_goal` is

            v_stop = sqrt(2 * max_accel * dist_to_goal)

        Returns (v, omega, best_trajectory). If NO collision-free motion is
        found, returns (0.0, 0.0, None) so the robot stops safely.
        """
        state = robot.state_vector()
        dw = self._dynamic_window(robot.v, robot.omega)
        v_min, v_max, om_min, om_max = dw

        # Braking constraint near the goal (arrival behaviour).
        if dist_to_goal is not None:
            v_stop = math.sqrt(2.0 * self.rc.max_accel * max(0.0, dist_to_goal))
            v_max = min(v_max, v_stop)
            # Always keep at least one admissible speed (max deceleration).
            v_max = max(v_max, v_min)

        candidates = []

        # Predict where every dynamic obstacle will be at each rollout time.
        # All candidate trajectories share the same time grid, so this is
        # computed ONCE per planning step, not once per candidate.
        n_steps = int(self.dc.predict_time / self.dc.dt) + 2
        rollout_times = np.arange(n_steps) * self.dc.dt
        dyn_pred = self.env.predict_dynamic(rollout_times)

        # Sample the dynamic window on a grid of (v, omega).
        v = v_min
        while v <= v_max:
            omega = om_min
            while omega <= om_max:
                traj = self._predict_trajectory(state, v, omega)

                clearance = self._clearance_score(traj, dyn_pred)
                if clearance == -np.inf:
                    omega += self.rc.yaw_rate_resolution
                    continue  # skip colliding trajectories

                heading = self._heading_score(traj, local_goal)
                velocity = v  # raw speed (faster = better, weighted later)

                # Smoothness: penalize sharp turning. Higher score = smoother.
                smoothness = -abs(omega)

                candidates.append(Candidate(
                    v=v, omega=omega, trajectory=traj,
                    heading=heading, clearance=clearance,
                    velocity=velocity, smoothness=smoothness,
                ))
                omega += self.rc.yaw_rate_resolution
            v += self.rc.v_resolution

        best = self.optimizer.evaluate(candidates)
        if best is None:
            return 0.0, 0.0, None  # stuck: no admissible motion this step
        return best.v, best.omega, best.trajectory
