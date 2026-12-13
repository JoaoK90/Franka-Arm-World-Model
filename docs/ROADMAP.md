# Simulation roadmap

![Roadmap](roadmap.png)

Each colored block is a milestone, and the pills hanging off it are the small steps that lead to it. We take those one at a time, in order.

The first half of the path uses a small world model that works on positions instead of images. We collect states and actions from the simulator, train an MLP to predict the next state and plan with it using CEM. That way the whole loop of data, model and planner runs on something small enough to debug. The second half moves to camera images: an image dataset, DINO-WM on top of a frozen encoder, and the same planner steering the arm toward a goal image.

The dashed hexagons in the middle are side tasks anyone can pick up at any time. Each arrow points to the milestone that needs it. The encoder test and the DINO-WM codebase feed DINO-WM. The planner dry run tests the CEM planner early by using MuJoCo itself as the model. The eval and video tools are for visual MPC and the final report.
