"""Open the scene in MuJoCo's interactive viewer.

Usage (conda activate AI):  python sim\\view_scene.py

In the window:
- Right panel > "Control": sliders that move each joint (actuator1..7) and the gripper (actuator8).
- Double-click a body, then Ctrl + right-drag to push it around.
- Left panel > "Rendering" > Camera: switch to "overhead" (dataset camera) or "front".
- Backspace resets the simulation.
"""
from pathlib import Path

import mujoco
import mujoco.viewer

SCENE = Path(__file__).resolve().parent / "franka_table.xml"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)

mujoco.viewer.launch(model, data)
