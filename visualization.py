"""
visualization.py
================

Real-time VISUALIZATION of the navigation process using matplotlib animation.

It draws:
    - the occupancy grid,
    - obstacles,
    - start and goal markers,
    - the global A* path,
    - the robot body and a heading arrow,
    - the robot's DWA-predicted trajectory for the current step,
    - the trail the robot has actually travelled.

The visualizer is deliberately "dumb": it does not know how the robot decides
where to go. Each animation frame it calls a `step_fn()` supplied by main.py,
which advances the simulation one step and returns what to draw.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import numpy as np


class Visualizer:
    """Animates the simulation. Pulls state from a step function each frame."""

    def __init__(self, environment, global_path, start, goal, robot_radius,
                 profile_name="balanced", dt=0.1):
        self.env = environment
        self.global_path = global_path
        self.start = start
        self.goal = goal
        self.robot_radius = robot_radius
        self.profile_name = profile_name
        self.dt = dt                 # timestep, used to show elapsed time on HUD

        self.trail_x = []
        self.trail_y = []
        self.step_count = 0          # counts simulation steps for the HUD

        self._setup_figure()

    def _setup_figure(self):
        """Create the static parts of the plot (drawn once)."""
        self.fig, self.ax = plt.subplots(figsize=(10.5, 8))
        # Leave a margin on the right so the HUD panel can live OUTSIDE the map
        # and never cover the goal (which sits in the top-right corner).
        self.fig.subplots_adjust(left=0.06, right=0.74, top=0.93, bottom=0.08)
        self.ax.set_xlim(0, self.env.width)
        self.ax.set_ylim(0, self.env.height)
        self.ax.set_aspect("equal")
        self.ax.set_title(f"Autonomous Navigation  (profile: {self.profile_name})")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")

        # Occupancy grid: show obstacles. origin='lower' so y grows upward,
        # matching our world coordinates.
        self.ax.imshow(self.env.grid, cmap="Greys", origin="lower",
                       extent=[0, self.env.width, 0, self.env.height],
                       alpha=0.8, zorder=0)

        # Global A* path (converted from cell corners to cell centers).
        if self.global_path:
            px = [c[0] + 0.5 for c in self.global_path]
            py = [c[1] + 0.5 for c in self.global_path]
            self.ax.plot(px, py, "--", color="tab:blue", linewidth=2,
                         label="Global A* path", zorder=1)

        # Start and goal markers.
        self.ax.plot(self.start[0], self.start[1], "o", color="lime",
                     markersize=12, label="Start", zorder=2)
        self.ax.plot(self.goal[0], self.goal[1], "*", color="red",
                     markersize=18, label="Goal", zorder=2)

        # Dynamic artists (updated every frame).
        self.trail_line, = self.ax.plot([], [], "-", color="orange",
                                        linewidth=1.5, label="Robot trail", zorder=3)
        self.pred_line, = self.ax.plot([], [], "-", color="magenta",
                                       linewidth=2, label="DWA prediction", zorder=4)
        self.robot_patch = patches.Circle((self.start[0], self.start[1]),
                                          self.robot_radius, color="tab:blue",
                                          alpha=0.7, zorder=5)
        self.ax.add_patch(self.robot_patch)
        self.heading_arrow = None

        # Dynamic (patrolling) obstacles: a red circle each, plus a thin dotted
        # line showing the patrol route so the viewer understands the motion.
        self.dyn_patches = []
        for i, obs in enumerate(self.env.dynamic_obstacles):
            self.ax.plot([obs.p1[0], obs.p2[0]], [obs.p1[1], obs.p2[1]],
                         ":", color="tab:red", linewidth=1, alpha=0.5, zorder=2)
            circle = patches.Circle((obs.position[0], obs.position[1]),
                                    obs.radius, color="tab:red", alpha=0.75,
                                    zorder=4,
                                    label="Moving obstacle" if i == 0 else None)
            self.ax.add_patch(circle)
            self.dyn_patches.append(circle)

        self.ax.legend(loc="upper left", fontsize=8)

        # HUD: a small info panel placed in the reserved right-hand margin, so
        # the audience can read the live step count, elapsed time, status,
        # speed and distance to goal without covering any part of the map.
        # Anchored to the FIGURE (not the axes) so it stays put even when the
        # equal-aspect axes box is resized in the interactive window.
        self.hud = self.fig.text(
            0.76, 0.90, "", ha="left", va="top", ma="left",
            fontsize=11, family="monospace", zorder=10,
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#1F2A44",
                      alpha=0.95))

    def _hud_text(self, result):
        """Build the multi-line HUD string from a step result dict."""
        status = result["status"]
        # Show a short, friendly status word.
        if result["done"]:
            short = status
        elif status.startswith("waiting"):
            short = "WAITING (yielding)"
        else:
            short = "running"
        return (f"profile : {self.profile_name}\n"
                f"step    : {self.step_count}\n"
                f"time    : {self.step_count * self.dt:5.1f} s\n"
                f"status  : {short}\n"
                f"speed   : {result.get('v', 0.0):4.2f} u/s\n"
                f"to goal : {result.get('dist_to_goal', 0.0):4.1f} u")

    def _draw_heading(self, x, y, theta):
        """Draw / redraw the arrow showing where the robot is pointing."""
        if self.heading_arrow is not None:
            self.heading_arrow.remove()
        dx = np.cos(theta) * self.robot_radius * 2.0
        dy = np.sin(theta) * self.robot_radius * 2.0
        self.heading_arrow = self.ax.arrow(
            x, y, dx, dy, head_width=0.6, head_length=0.6,
            fc="black", ec="black", zorder=6,
        )

    def run(self, step_fn, max_frames=2000, interval=40, on_finish=None):
        """
        Start the animation.

        step_fn() must return a dict:
            {
              "x": float, "y": float, "theta": float,
              "prediction": (M,5) array or None,
              "done": bool,
              "status": str,   # e.g. "running", "goal reached", "stuck"
            }
        """

        def update(_frame):
            result = step_fn()
            self.step_count += 1

            x, y, theta = result["x"], result["y"], result["theta"]

            # Update the actual travelled trail.
            self.trail_x.append(x)
            self.trail_y.append(y)
            self.trail_line.set_data(self.trail_x, self.trail_y)

            # Update robot body + heading arrow.
            self.robot_patch.center = (x, y)
            self._draw_heading(x, y, theta)

            # Update the moving obstacles.
            for patch, (ox, oy, _r) in zip(self.dyn_patches,
                                           result.get("dynamic", [])):
                patch.center = (ox, oy)

            # Update the DWA predicted trajectory for this step.
            pred = result.get("prediction")
            if pred is not None:
                self.pred_line.set_data(pred[:, 0], pred[:, 1])
            else:
                self.pred_line.set_data([], [])

            # Refresh the live info panel.
            self.hud.set_text(self._hud_text(result))

            # Stop the animation once the robot is done.
            if result["done"]:
                self.ax.set_title(
                    f"Autonomous Navigation  (profile: {self.profile_name})  "
                    f"-- {result['status']}"
                )
                self.anim.event_source.stop()
                if on_finish is not None:
                    on_finish(result["status"])

            return (self.trail_line, self.pred_line, self.robot_patch)

        self.anim = FuncAnimation(self.fig, update, frames=max_frames,
                                  interval=interval, blit=False, repeat=False)
        plt.show()

    def save(self, step_fn, filename, max_frames=1200, fps=20, frame_skip=2,
             dpi=90):
        """
        Render the animation to a file (GIF/MP4) instead of showing a window.
        Useful for the report / demo recording and for headless testing.

        To keep memory reasonable (Pillow holds every GIF frame at once), we
        run the full simulation but only keep every `frame_skip`-th frame for
        the GIF, and render at a modest `dpi`. The live window (run()) is
        unaffected and shows every step. Each kept frame remembers its TRUE
        step number so the HUD still counts real simulation steps.
        """
        frames_data = []          # list of (true_step_number, result)
        step_no = 0
        while step_no < max_frames:
            result = step_fn()
            step_no += 1
            if (step_no % frame_skip == 0) or result["done"]:
                frames_data.append((step_no, result))
            if result["done"]:
                break

        def update(i):
            true_step, result = frames_data[i]
            self.step_count = true_step
            x, y, theta = result["x"], result["y"], result["theta"]
            self.trail_x.append(x)
            self.trail_y.append(y)
            self.trail_line.set_data(self.trail_x, self.trail_y)
            self.robot_patch.center = (x, y)
            self._draw_heading(x, y, theta)
            for patch, (ox, oy, _r) in zip(self.dyn_patches,
                                           result.get("dynamic", [])):
                patch.center = (ox, oy)
            pred = result.get("prediction")
            if pred is not None:
                self.pred_line.set_data(pred[:, 0], pred[:, 1])
            else:
                self.pred_line.set_data([], [])
            self.hud.set_text(self._hud_text(result))
            return (self.trail_line, self.pred_line, self.robot_patch)

        anim = FuncAnimation(self.fig, update, frames=len(frames_data),
                             interval=1000 / fps, blit=False, repeat=False)
        anim.save(filename, writer="pillow", fps=fps, dpi=dpi)
        plt.close(self.fig)
