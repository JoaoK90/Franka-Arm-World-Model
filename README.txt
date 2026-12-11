SIMULATION - Franka Panda + table (MuJoCo)
==========================================

Setup (conda env "AI"):
    conda activate AI
    pip install -r requirements.txt   (mujoco + numpy, already installed in AI)

Run (from the Project folder, with "conda activate AI"):
    python sim\view_scene.py      -> interactive viewer (move joints with the Control sliders)
    python sim\move_demo.py       -> arm pushes the red block
    python sim\render_cameras.py  -> saves camera images to sim\renders\

Files:
    franka_table.xml   scene: table, aluminium frame, overhead camera, 2 blocks + 1 cup,
                       uses the Panda model from ..\mujoco_menagerie\franka_emika_panda
    view_scene.py      opens the viewer
    move_demo.py       scripted push + small IK solver (move gripper to x, y, z)
    render_cameras.py  offscreen rendering (same images the world model will see)

World frame: robot base at origin, table top at z = 0, x forward, units in meters.
Cameras: "overhead" (dataset camera, looking down) and "front".
Keyframes: "home" (from menagerie) and "ready" (gripper down, pulled back).
