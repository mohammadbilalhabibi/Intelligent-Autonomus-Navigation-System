"""
astar.py
========

GLOBAL PLANNER: a manual implementation of the A* search algorithm.

A* finds the shortest collision-free path on the occupancy grid from the start
cell to the goal cell BEFORE the robot starts moving. It gives the robot
long-term guidance (the overall route). The local planner (DWA) then follows
this route while reactively avoiding obstacles.

Why A*?
    A* = Dijkstra + a heuristic. It explores cells in order of
        f(n) = g(n) + h(n)
    where:
        g(n) = actual cost from start to n (known so far)
        h(n) = estimated cost from n to goal (the heuristic)
    Because the heuristic guides the search toward the goal, A* expands far
    fewer cells than Dijkstra while still returning the optimal path (as long
    as the heuristic never overestimates -- it is "admissible").
"""

import heapq
import math
from typing import Dict, List, Optional, Tuple

from environment import Environment
from utils import octile

# A grid cell is identified by (col, row) = (x, y) integers.
Cell = Tuple[int, int]

# 8-connected movement: 4 orthogonal + 4 diagonal neighbors.
# Each entry is (dcol, drow, step_cost).
_NEIGHBORS = [
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),           # straight
    (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),                    # diagonal
    (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2)),
]


class AStar:
    """
    A* shortest-path search over a 2D occupancy grid.

    `heuristic` is injectable for experiments: pass octile (default) for real
    A*, or `lambda a, b: 0.0` to turn the search into plain Dijkstra. After
    plan() runs, `self.expanded` holds the set of cells the search finalized,
    so different heuristics can be compared visually and numerically.
    """

    def __init__(self, environment: Environment, heuristic=octile):
        self.env = environment
        self.heuristic = heuristic
        self.expanded = set()   # cells finalized during the last plan() call

    def _reconstruct(self, came_from: Dict[Cell, Cell], current: Cell) -> List[Cell]:
        """Walk the parent pointers backward from goal to start, then reverse."""
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def plan(self, start: Cell, goal: Cell) -> Optional[List[Cell]]:
        """
        Compute the optimal path from `start` to `goal`.

        Returns a list of cells [(x0,y0), (x1,y1), ...] including both ends,
        or None if no path exists (e.g. goal walled off).
        """
        # Guard against invalid start/goal.
        if not self.env.is_free_cell(*start) or not self.env.is_free_cell(*goal):
            return None

        # open_heap holds (f_score, cell). Python's heapq is a min-heap, so the
        # cell with the lowest f is always popped first.
        open_heap: List[Tuple[float, Cell]] = []
        heapq.heappush(open_heap, (0.0, start))

        came_from: Dict[Cell, Cell] = {}          # child -> parent (for path rebuild)
        g_score: Dict[Cell, float] = {start: 0.0}  # best known cost from start
        closed = set()                             # cells already finalized
        self.expanded = closed                     # exposed for experiments

        while open_heap:
            _, current = heapq.heappop(open_heap)

            # A cell can appear multiple times in the heap with different f
            # values; skip it if we've already finalized it.
            if current in closed:
                continue
            closed.add(current)

            # Goal reached -> rebuild and return the path.
            if current == goal:
                return self._reconstruct(came_from, current)

            cx, cy = current
            for dcol, drow, step_cost in _NEIGHBORS:
                nx, ny = cx + dcol, cy + drow
                neighbor = (nx, ny)

                # Skip out-of-bounds or occupied neighbors.
                if not self.env.is_free_cell(nx, ny):
                    continue

                # Prevent diagonal moves that "cut" through the corner of an
                # obstacle (both orthogonal cells must also be free).
                if dcol != 0 and drow != 0:
                    if not (self.env.is_free_cell(cx + dcol, cy) and
                            self.env.is_free_cell(cx, cy + drow)):
                        continue

                tentative_g = g_score[current] + step_cost

                # Only keep this route to `neighbor` if it is the best so far.
                if tentative_g < g_score.get(neighbor, math.inf):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + self.heuristic(neighbor, goal)  # f = g + h
                    heapq.heappush(open_heap, (f, neighbor))

        # Open set exhausted without reaching the goal -> unreachable.
        return None
