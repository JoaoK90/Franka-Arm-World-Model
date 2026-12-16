# Final run results

Success = block within 2 cm of the goal. Visual rows use the contact cost; goal error = distance between the goal position the cost used and the true goal.

| Controller | Suite | Success | Mean final dist (cm) | Median (cm) | Mean steps | Plan (ms/step) | Goal error (cm) |
|---|---|---|---|---|---|---|---|
| Position MLP, exact positions | hard (100) | 100% | 1.12 | - | 20.3 | 14 | exact |
| Position MLP, exact positions | hard + perturbation (100) | 100% | 0.99 | - | 29.3 | 14 | exact |
| Position MLP, exact positions | standard (50) | 100% | 1.19 | - | 14.9 | 14 | exact |
| Position MLP, exact positions | standard + perturbation (50) | 100% | 1.10 | - | 21.2 | 14 | exact |
| Earlier small DINO-WM, goal and gripper read by its probe | hard (100) | 77% | 2.36 | 1.72 | 42.4 | 218 | 1.04 |
| Earlier small DINO-WM, goal and gripper read by its probe | standard (50) | 90% | 1.63 | 1.65 | 29.9 | 219 | 0.82 |
| Earlier small DINO-WM, goal and gripper read by its probe | hard + perturbation (30) | 77% | 1.85 | 1.73 | 42.2 | 219 | 1.12 |
| Earlier small DINO-WM, goal from red pixels | hard (100) | 61% | 3.43 | 1.85 | 45.2 | 224 | 0.30 |
| Earlier small DINO-WM, goal from red pixels | standard (50) | 90% | 1.59 | 1.33 | 30.9 | 225 | 0.29 |
| Earlier small DINO-WM, goal from red pixels | hard + perturbation (30) | 83% | 1.80 | 1.51 | 39.6 | 225 | 0.32 |
| Earlier small DINO-WM, goal from red pixels, gripper from kinematics | hard (100) | 69% | 3.60 | 1.70 | 43.6 | 224 | 0.30 |
| Earlier small DINO-WM, goal from red pixels, gripper from kinematics | standard (50) | 84% | 2.21 | 1.56 | 30.9 | 224 | 0.29 |
| Earlier small DINO-WM, goal from red pixels, gripper from kinematics | hard + perturbation (30) | 63% | 2.58 | 1.80 | 45.1 | 224 | 0.32 |
| Final DINO-WM | hard (100) | 100% | 1.19 | 1.17 | 25.4 | 224 | 0.30 |
| Final DINO-WM | standard (50) | 100% | 1.27 | 1.19 | 22.8 | 224 | 0.29 |
| Final DINO-WM | hard + perturbation (30) | 97% | 1.38 | 1.49 | 32.5 | 224 | 0.32 |
| Final DINO-WM with the gripper position as input | hard (100) | 100% | 1.16 | 1.16 | 25.3 | 232 | 0.30 |
| Final DINO-WM with the gripper position as input | standard (50) | 96% | 1.45 | 1.39 | 20.3 | 234 | 0.29 |
| Final DINO-WM with the gripper position as input | hard + perturbation (30) | 100% | 1.32 | 1.43 | 32.5 | 234 | 0.32 |
| Final DINO-WM, exact goal | hard (100) | 99% | 1.35 | 1.30 | 26.5 | 224 | 0.00 |
| Final DINO-WM with the gripper position as input, exact goal | hard (100) | 100% | 1.15 | 1.17 | 24.7 | 233 | 0.00 |

Prediction error of the block position read from tokens predicted K steps ahead (cm, pushing test episodes): the world model alone, and on starts where the block stays still (imagined drift a planner could exploit).

| Model | K=1 | K=5 | K=10 | K=10, block moving | K=10 drift, block still |
|---|---|---|---|---|---|
| Earlier small DINO-WM | 0.74 | 1.00 | 1.46 | 2.12 | 0.94 |
| Final DINO-WM | 0.69 | 0.80 | 1.04 | 1.35 | 0.81 |
| Final DINO-WM with the gripper position as input | 0.69 | 0.79 | 1.00 | 1.31 | 0.80 |

Token decoder: 37.7 dB PSNR on validation frames.
