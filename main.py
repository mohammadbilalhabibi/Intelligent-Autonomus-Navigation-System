"""
main.py
=======

Entry point that WIRES EVERYTHING TOGETHER:

    load config -> build environment -> run global A* -> create robot ->
    drive the robot with DWA + multi-objective optimizer -> visualize.

Run it:
    python main.py                       # default 'balanced' profile, live window
    python main.py --profile cautious_safety
    python main.py --profile aggressive_speed
    python main.py --save run.gif        # render to a GIF (no window needed)

Switching profiles is the live demonstration of the Multi-Objective
Optimization extension: the SAME map produces clearly different behaviour.
"""

import argparse

from config import CONFIG, WEIGHT_PROFILES, SCENARIOS, EnvConfig
from environment import Environment
from astar import AStar
from robot import Robot
from dwa import DWA
from optimizer import MultiObjectiveOptimizer
from visualization import Visualizer
from utils import euclidean, world_to_grid, grid_to_world


class NavigationController:
    """
    Owns the running simulation. Each call to `step()` advances the robot one
    DWA timestep and reports what happened, so the visualizer can draw it.
    """

    def __init__(self, config, environment, global_path, robot, dwa):
        self.cfg = config
        self.env = environment
        self.path = global_path                 # list of (col, row) cells
        self.robot = robot
        self.dwa = dwa

        # Path waypoints as world-space CENTERS the robot can steer toward.
        self.waypoints = [grid_to_world(c, r) for (c, r) in global_path]
        self.idx = 0                            # index of last-reached waypoint
        self.finished = False

    def _has_line_of_sight(self, a, b) -> bool:
        """
        True if the straight segment from point a to point b crosses only free
        cells of the STATIC map (walls). Checked by sampling the segment every
        half cell. Used so the robot never steers toward a waypoint that is
        geometrically near but on the other side of a wall.
        """
        n = max(1, int(euclidean(a, b) / 0.5))
        for k in range(n + 1):
            t = k / n
            x = a[0] + t * (b[0] - a[0])
            y = a[1] + t * (b[1] - a[1])
            if not self.env.is_free_point(x, y):
                return False
        return True

    def _update_local_goal(self):
        """
        Pure-pursuit style local goal selection with a line-of-sight guard.

        1. Advance the progress marker to the closest VISIBLE waypoint within
           a limited window ahead (monotonic progress; dodging a moving
           obstacle can push the robot off the path, and without the
           visibility check the marker could jump to a waypoint behind a wall).
        2. Aim `lookahead` waypoints beyond the marker, walking the target
           back until it is actually visible from the robot. Steering toward a
           visible point a little ahead on the path -- instead of the far-away
           final goal -- is what keeps DWA out of dead ends, and the
           visibility guard keeps this true even after evasive maneuvers.
        """
        last = len(self.waypoints) - 1
        pos = self.robot.position

        # 1. Closest visible waypoint in a window ahead of the marker.
        window_end = min(self.idx + 2 * self.cfg.dwa.lookahead, last)
        best_i, best_d = self.idx, float("inf")
        for i in range(self.idx, window_end + 1):
            d = euclidean(pos, self.waypoints[i])
            if d < best_d and self._has_line_of_sight(pos, self.waypoints[i]):
                best_d, best_i = d, i
        self.idx = best_i

        # 2. Lookahead goal, pulled back until the robot can actually see it.
        goal_idx = min(self.idx + self.cfg.dwa.lookahead, last)
        while goal_idx > self.idx and not self._has_line_of_sight(
                pos, self.waypoints[goal_idx]):
            goal_idx -= 1
        return self.waypoints[goal_idx]

    def step(self):
        """Advance one timestep. Returns a dict for the visualizer."""
        # Success check: close enough to the FINAL goal.
        if euclidean(self.robot.position, self.cfg.env.goal) < self.cfg.dwa.goal_tolerance:
            self.finished = True
            return self._report(prediction=None, done=True, status="GOAL REACHED")

        # Move the dynamic obstacles first: the world changes, THEN the robot
        # observes it and decides. DWA will also predict their future motion.
        self.env.update_dynamic(self.cfg.dwa.dt)

        local_goal = self._update_local_goal()
        dist_to_goal = euclidean(self.robot.position, self.cfg.env.goal)
        v, omega, prediction = self.dwa.plan(self.robot, local_goal, dist_to_goal)

        if prediction is None:
            # No collision-free motion available right now. With MOVING
            # obstacles this is usually temporary (e.g. a patroller is crossing
            # in front of us), so instead of giving up we brake to a stop and
            # try again next step -- the robot 'waits for the pedestrian'.
            brake_v = max(0.0, self.robot.v - self.cfg.robot.max_accel * self.cfg.dwa.dt)
            self.robot.apply(brake_v, 0.0, self.cfg.dwa.dt)
            return self._report(prediction=None, done=False,
                                status="waiting (no safe motion)")

        # Commit the chosen command for one real timestep.
        self.robot.apply(v, omega, self.cfg.dwa.dt)

        # A safe motion WAS found, but if it is essentially "stay put" (the only
        # safe option is to barely move) while we are still far from the goal,
        # the robot is holding its ground for a crossing obstacle. Surface that
        # as an explicit 'waiting' state so the behaviour is visible on the HUD.
        dist_to_goal = euclidean(self.robot.position, self.cfg.env.goal)
        if v < 0.15 and dist_to_goal > self.cfg.dwa.goal_tolerance:
            return self._report(prediction=prediction, done=False,
                                status="waiting (yielding to obstacle)")

        return self._report(prediction=prediction, done=False, status="running")

    def _report(self, prediction, done, status):
        return {
            "x": self.robot.x,
            "y": self.robot.y,
            "theta": self.robot.theta,
            "prediction": prediction,
            "done": done,
            "status": status,
            # Extra telemetry for the on-screen HUD during the live demo.
            "v": self.robot.v,
            "dist_to_goal": euclidean(self.robot.position, self.cfg.env.goal),
            # Current dynamic obstacle positions for the visualizer.
            "dynamic": [(o.position[0], o.position[1], o.radius)
                        for o in self.env.dynamic_obstacles],
        }


def build_simulation(profile: str, scenario: str = "default"):
    """Construct every component from the config and return them."""
    CONFIG.profile = profile

    # Start from a fresh copy of the default map, then apply any scenario
    # overrides (so repeated calls don't leak state between scenarios).
    CONFIG.env = EnvConfig()
    for key, value in SCENARIOS.get(scenario, {}).items():
        setattr(CONFIG.env, key, value)

    cfg = CONFIG

    # 1. World (static walls in the grid + patrolling dynamic obstacles).
    env = Environment(cfg.env.width, cfg.env.height, cfg.env.obstacles,
                      cfg.env.dynamic_obstacles)

    # 2. Global plan (A*), computed once over grid cells.
    start_cell = world_to_grid(*cfg.env.start)
    goal_cell = world_to_grid(*cfg.env.goal)
    planner = AStar(env)
    path = planner.plan(start_cell, goal_cell)
    if path is None:
        raise RuntimeError("A* found no path from start to goal. "
                           "Check obstacle layout in config.py.")

    # 3. Robot at the start pose.
    robot = Robot(x=cfg.env.start[0], y=cfg.env.start[1], theta=0.0)

    # 4. Local planner + multi-objective optimizer.
    optimizer = MultiObjectiveOptimizer(cfg.weights)
    dwa = DWA(env, cfg.robot, cfg.dwa, optimizer)

    # 5. Controller ties robot + planners + path together.
    controller = NavigationController(cfg, env, path, robot, dwa)
    return cfg, env, path, controller


def main():
    parser = argparse.ArgumentParser(description="Intelligent Autonomous Navigation System")
    parser.add_argument("--profile", default="balanced",
                        choices=list(WEIGHT_PROFILES.keys()),
                        help="Multi-objective weight profile (robot personality).")
    parser.add_argument("--scenario", default="default",
                        choices=list(SCENARIOS.keys()),
                        help="Map scenario. 'crossing' is the waiting demo: the "
                             "robot must yield to a pedestrian in a narrow corridor.")
    parser.add_argument("--save", default=None,
                        help="If set, render the run to this file (e.g. run.gif) "
                             "instead of opening a live window.")
    args = parser.parse_args()

    cfg, env, path, controller = build_simulation(args.profile, args.scenario)

    print(f"Profile           : {args.profile}")
    print(f"Weights           : {cfg.weights}")
    print(f"Start -> Goal     : {cfg.env.start} -> {cfg.env.goal}")
    print(f"A* path length    : {len(path)} cells")

    viz = Visualizer(env, path, cfg.env.start, cfg.env.goal,
                     cfg.robot.radius, profile_name=args.profile,
                     dt=cfg.dwa.dt)

    if args.save:
        print(f"Rendering to {args.save} ...")
        viz.save(controller.step, filename=args.save)
        print("Done.")
    else:
        viz.run(controller.step,
                on_finish=lambda status: print(f"Finished: {status}"))


if __name__ == "__main__":
    main()
