SIMULATION - Franka Panda + table (MuJoCo)
==========================================

Setup (once, from the Project folder):
    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

Run (from the Project folder):
    .venv\Scripts\python sim\view_scene.py      -> interactive viewer (move joints with the Control sliders)
    .venv\Scripts\python sim\move_demo.py       -> arm pushes the red block
    .venv\Scripts\python sim\render_cameras.py  -> saves camera images to sim\renders\

Files:
    franka_table.xml   scene: table, aluminium frame, overhead camera, 2 blocks + 1 cup,
                       uses the Panda model from ..\mujoco_menagerie\franka_emika_panda
    view_scene.py      opens the viewer
    move_demo.py       scripted push + small IK solver (move gripper to x, y, z)
    render_cameras.py  offscreen rendering (same images the world model will see)

World frame: robot base at origin, table top at z = 0, x forward, units in meters.
Cameras: "overhead" (dataset camera, looking down) and "front".
Keyframes: "home" (from menagerie) and "ready" (gripper down, pulled back).
