"""Open the Franka tabletop scene in MuJoCo's interactive viewer.

Usage:
    python scripts/demos/view_scene.py

In the window:
    - Right panel > "Control": sliders for each joint (actuator1..7) and gripper (actuator8).
    - Double-click a body, then Ctrl + right-drag to push it around.
    - Left panel > "Rendering" > Camera: switch between "overhead" and "front".
    - Backspace resets the simulation.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import mujoco.viewer

from sim.robot import load_model


def main():
    model = load_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
