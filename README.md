# Intelligent Autonomous Navigation System

**AI Programming — University Course Project**

A modular Python system that navigates a robot from a start position to a goal
on a 2D occupancy grid. It combines a **global planner (A\*)**, a **local planner
(Dynamic Window Approach)**, and an optional **Multi-Objective Optimization**
extension. The navigation process is visualized in real time with matplotlib.

---

## Project requirements checklist

| Requirement | How this project meets it |
|-------------|---------------------------|
| Navigate from start to goal | Robot starts at `(4, 4)` and reaches `(45, 45)` (configurable in `config.py`) |
| Avoid static obstacles | Occupancy-grid walls; A\* plans around them; DWA rejects colliding motions |
| Avoid dynamic obstacles *(extension of brief)* | Patrolling circular obstacles; DWA predicts their future positions |
| Global planning | Manual **A\*** search on a 2D occupancy grid |
| Local planning | Manual **Dynamic Window Approach (DWA)** |
| Scoring function | Base: `0.5×heading + 0.3×obstacle_distance + 0.2×velocity` |
| Optional AI extension | **Multi-Objective Optimization** — tunable weights for speed, safety, smoothness |
| Visualization | matplotlib animation: grid, obstacles, start/goal, A\* path, robot, heading, trail |
| OOP + modular code | One class / responsibility per file; well-commented |

---

## Folder structure

```
navigation_project/
├── main.py              # Entry point — wires components and runs the simulation
├── demo.py              # Presentation launcher (menu of weight profiles)
├── run_demo.bat         # One-click Windows launcher for demo.py
├── config.py            # All tunable parameters (map, robot, DWA, weights)
├── utils.py             # Geometry helpers (distance, angles, grid ↔ world)
├── environment.py       # 2D occupancy grid + dynamic obstacles + clearance
├── astar.py             # Manual A* global planner
├── robot.py             # Robot state + unicycle motion model
├── dwa.py               # Manual Dynamic Window Approach local planner
├── optimizer.py         # Multi-objective scoring (optional extension)
├── visualization.py     # matplotlib animation + on-screen HUD
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

---

## Installation

1. Install **Python 3.9+** (3.10–3.12 recommended).
2. Open a terminal in this folder (`navigation_project`).
3. Install dependencies:

```bash
pip install -r requirements.txt
```

Dependencies: `numpy`, `matplotlib`, `pillow`.

---

## How to run

### Option A — Menu (recommended for the demo)

```bash
python demo.py
```

Or on Windows, double-click `run_demo.bat`.

You will see a menu:

| Key | Profile | What to look for |
|-----|---------|------------------|
| `1` | `balanced` | Baseline: follows A\* path, dodges moving obstacles |
| `2` | `aggressive_speed` | Cuts corners, hugs obstacles (speed prioritized) |
| `3` | `cautious_safety` | Wide safety margins (safety prioritized) |
| `4` | `smooth` | Gentle, rounded turns |
| `5` | `too_smooth` | **Failure case**: freezes at a sharp corner |
| `a` | all | Run demos 1–5 in sequence |
| `q` | — | Quit |

Close the animation window to return to the menu.

### Option B — Direct command

```bash
python main.py                              # live window, balanced profile
python main.py --profile aggressive_speed
python main.py --profile cautious_safety
python main.py --profile smooth
python main.py --profile too_smooth         # intentional failure demo
python main.py --profile base_brief         # exact brief score weights
python main.py --save run.gif               # render GIF (no window)
```

---

## System architecture

```
config.py
    │
    ▼
environment.py  ──►  astar.py          (global route, once)
    │                     │
    │                     ▼
    └──►  dwa.py  ◄──  optimizer.py    (local motion every timestep)
              │
              ▼
          robot.py                     (unicycle motion model)
              │
              ▼
      visualization.py                 (matplotlib animation)
```

**Data flow**

1. Build the map (static walls + dynamic obstacles).
2. Run **A\*** once → global path.
3. Each timestep: **DWA** samples reachable velocities → **optimizer** scores them → **robot** moves → **visualizer** draws.

---

## Algorithms

### Global planner — A\* (`astar.py`)

- Environment represented as a **2D occupancy grid**.
- Cost: `f(n) = g(n) + h(n)` with the **octile** heuristic (8-connected grid).
- Returns the shortest collision-free path through free cells.
- Time complexity ≈ `O(E log V)`.

### Local planner — DWA (`dwa.py`)

1. Build the **dynamic window** of reachable `(v, ω)` given current speed and acceleration limits.
2. Roll out each candidate with the unicycle motion model.
3. Discard trajectories that collide with static or (predicted) dynamic obstacles.
4. Score the rest and execute the best command for one timestep.

Base score (brief requirement):

```
Score = 0.5 × heading + 0.3 × obstacle_distance + 0.2 × velocity
```

### Optional extension — Multi-Objective Optimization (`optimizer.py`)

Adds a **smoothness** term and exposes tunable weights:

```
Score = w_heading × heading
      + w_clearance × clearance     (safety)
      + w_velocity × velocity       (speed)
      + w_smoothness × smoothness
```

Changing weights produces different robot “personalities” on the **same map**.

---

## Weight profiles

| Profile | heading | clearance | velocity | smoothness | Behaviour |
|---------|:------:|:---------:|:--------:|:----------:|-----------|
| `base_brief` | 0.5 | 0.3 | 0.2 | 0.0 | Exact brief score (no smoothness) |
| `balanced` | 0.5 | 0.3 | 0.2 | 0.1 | Reliable baseline |
| `aggressive_speed` | 0.4 | 0.1 | 0.5 | 0.0 | Faster path, cuts closer to obstacles |
| `cautious_safety` | 0.3 | 0.6 | 0.1 | 0.1 | Wider margins, longer route |
| `smooth` | 0.45 | 0.2 | 0.15 | 0.2 | Gentle turns, still reaches goal |
| `too_smooth` | 0.4 | 0.2 | 0.1 | 0.3 | **Fails**: freezes at a sharp corner |

Profiles are defined in `config.py` → `WEIGHT_PROFILES`.

**Important:** Profiles mainly change *path shape* and *clearance*, not top speed.
All profiles share the same robot speed limit (`max_speed` in `config.py`).
Aggressive finishes sooner by taking tighter paths; cautious takes longer by swinging wider.

---

## Visualization

The live window shows:

- Occupancy grid and static obstacles  
- Start (green) and goal (red star)  
- Global A\* path (blue dashed)  
- Robot body + heading arrow  
- DWA predicted trajectory (magenta)  
- Actual robot trail (orange)  
- Moving obstacles (red circles + patrol routes)  
- HUD panel: profile, step, time, status, speed, distance to goal
