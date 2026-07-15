"""
demo.py
=======

Run this single file and pick demos from the menu.
Each choice opens a live animated window; close the window to return to the
menu and pick the next one. No need to remember any command-line flags.

    python demo.py

Menu options:
    1  Main map -- balanced            (follows A* path, dodges moving obstacles)
    2  Main map -- aggressive_speed    (fast, cuts corners, hugs obstacles)
    3  Main map -- cautious_safety     (slow, keeps wide safety margins)
    4  Main map -- smooth              (gentle, rounded turns)
    5  Main map -- too_smooth          (FAILURE demo: freezes at a sharp corner)
    a  Run demos 1-5 in sequence
    q  Quit
"""

import matplotlib.pyplot as plt

from main import build_simulation
from visualization import Visualizer

# Each demo is: (label, profile, scenario)
DEMOS = [
    ("Main map  | balanced         (dodges moving obstacles)", "balanced",         "default"),
    ("Main map  | aggressive_speed (fast, cuts corners)",      "aggressive_speed", "default"),
    ("Main map  | cautious_safety  (slow, wide margins)",      "cautious_safety",  "default"),
    ("Main map  | smooth           (gentle, rounded turns)",   "smooth",           "default"),
    ("Main map  | too_smooth       (FAILURE demo: freezes)",   "too_smooth",       "default"),
]


def run_demo(profile: str, scenario: str) -> None:
    """Build and show one live simulation window."""
    print(f"\n>>> Launching: profile='{profile}', scenario='{scenario}'")
    print("    (close the window to return to the menu)\n")
    cfg, env, path, controller = build_simulation(profile, scenario)
    viz = Visualizer(env, path, cfg.env.start, cfg.env.goal,
                     cfg.robot.radius, profile_name=profile, dt=cfg.dwa.dt)
    viz.run(controller.step,
            on_finish=lambda status: print(f"    Finished: {status}"))
    plt.close("all")


def print_menu() -> None:
    print("\n" + "=" * 62)
    print("  INTELLIGENT AUTONOMOUS NAVIGATION -- DEMO MENU")
    print("=" * 62)
    for i, (label, _p, _s) in enumerate(DEMOS, start=1):
        print(f"  {i}  {label}")
    print("  a  Run all of the above in sequence")
    print("  q  Quit")
    print("=" * 62)


def main() -> None:
    while True:
        print_menu()
        choice = input("Select a demo (1-5 / a / q): ").strip().lower()

        if choice == "q":
            print("Goodbye!")
            break
        elif choice == "a":
            for _label, profile, scenario in DEMOS:
                run_demo(profile, scenario)
        elif choice.isdigit() and 1 <= int(choice) <= len(DEMOS):
            _label, profile, scenario = DEMOS[int(choice) - 1]
            run_demo(profile, scenario)
        else:
            print("  Invalid choice -- please type 1-5, 'a', or 'q'.")


if __name__ == "__main__":
    main()
