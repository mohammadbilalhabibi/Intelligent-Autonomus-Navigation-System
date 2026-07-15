"""
optimizer.py
============

The SCORING logic for the local planner -- and the home of the optional
extension: MULTI-OBJECTIVE OPTIMIZATION.

DWA generates many candidate motions; this module JUDGES them. Separating
"generate" (dwa.py) from "evaluate" (optimizer.py) is a clean design choice
and makes the multi-objective experiment easy: just change the weights.

Base score function required by the brief:

    Score = 0.5 * heading + 0.3 * obstacle_distance + 0.2 * velocity

Extension -- we optimize FOUR objectives and expose their weights so the user
can trade off Speed vs Safety vs Smoothness:

    Score =  w_heading    * heading
           + w_clearance  * clearance     (safety)
           + w_velocity   * velocity      (speed)
           + w_smoothness * smoothness

Each objective is NORMALIZED to roughly [0, 1] across the candidate set before
weighting, so no single term dominates just because of its natural units.
"""

from dataclasses import dataclass
from typing import List

import numpy as np

from config import Weights


@dataclass
class Candidate:
    """
    One candidate motion produced by DWA, together with the RAW (un-normalized)
    values of each objective. The optimizer fills in `score` after normalizing.
    """

    v: float                 # forward speed of this candidate
    omega: float             # turn rate of this candidate
    trajectory: np.ndarray   # (M, 5) rolled-out states [x, y, theta, v, omega]

    heading: float           # raw: alignment with local goal (higher = better)
    clearance: float         # raw: distance to nearest obstacle (higher = safer)
    velocity: float          # raw: forward speed (higher = faster)
    smoothness: float        # raw: motion smoothness (higher = smoother)

    score: float = 0.0       # final weighted score (filled by the optimizer)


class MultiObjectiveOptimizer:
    """Normalizes and weight-combines the objectives to rank candidates."""

    def __init__(self, weights: Weights):
        self.weights = weights

    @staticmethod
    def _normalize(values: np.ndarray) -> np.ndarray:
        """
        Min-max normalize an array to [0, 1].

        If all values are equal (max == min) the term carries no information,
        so we return zeros (that objective does not bias the choice this step).
        """
        vmin = np.min(values)
        vmax = np.max(values)
        span = vmax - vmin
        if span < 1e-9:
            return np.zeros_like(values)
        return (values - vmin) / span

    def evaluate(self, candidates: List[Candidate]) -> Candidate:
        """
        Score every candidate and return the best one.

        Returns None if the candidate list is empty (caller must handle the
        "no admissible motion" case -- e.g. robot is stuck).
        """
        if not candidates:
            return None

        # Gather each raw objective into its own array for vectorized normalization.
        headings = np.array([c.heading for c in candidates])
        clearances = np.array([c.clearance for c in candidates])
        velocities = np.array([c.velocity for c in candidates])
        smoothnesses = np.array([c.smoothness for c in candidates])

        # Normalize each objective across the candidate set (classic DWA step).
        n_heading = self._normalize(headings)
        n_clearance = self._normalize(clearances)
        n_velocity = self._normalize(velocities)
        n_smoothness = self._normalize(smoothnesses)

        w = self.weights
        best = None
        for i, c in enumerate(candidates):
            c.score = (w.heading * n_heading[i]
                       + w.clearance * n_clearance[i]
                       + w.velocity * n_velocity[i]
                       + w.smoothness * n_smoothness[i])
            if best is None or c.score > best.score:
                best = c
        return best
