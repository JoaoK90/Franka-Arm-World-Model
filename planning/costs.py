"""CEM costs on imagined DINO-WM token trajectories: cost_fn(traj (S, K+1, N, D), actions (S, K, 2)) -> (S,).

`traj` holds z-scored tokens (TokenPredictor space), the current frame first.

    make_token_goal_cost     token distance to the goal image (pure DINO-WM)
    make_probe_push_cost     read (ee, block) positions out of the tokens with a probe, then
                             the MLP benchmark's position cost (planning.cem.make_position_push_cost)
"""
import torch

from planning.cem import make_position_push_cost


def make_token_goal_cost(goal_z, intermediate_weight=0.25):
    """MSE to the goal image's z-scored tokens `goal_z` (N, D): final frame + a quarter of the mean over the plan."""
    def cost_fn(traj, actions):
        dist = ((traj[:, 1:] - goal_z) ** 2).mean(dim=(-2, -1))  # (S, K)
        return dist[:, -1] + intermediate_weight * dist.mean(dim=-1)

    return cost_fn


def gate_block_motion(positions, contact_radius):
    """Contact prior: the imagined block only moves while the gripper pushes it.

    `positions` is (S, T, 4) [ee_x, ee_y, block_x, block_y]. A step's imagined block motion is
    kept only if, at the start of the step, the gripper is within `contact_radius` of the (gated)
    block and the block moves away from the gripper (a closed gripper pushes, it cannot pull).
    Other imagined block motion is treated as model error, so the planner cannot exploit a
    world model that lets the block drift along with a distant gripper.
    """
    ee, block = positions[..., 0:2], positions[..., 2:4]
    gated = [block[:, 0]]
    for t in range(1, positions.shape[1]):
        offset = gated[-1] - ee[:, t - 1]  # gripper -> block
        step = block[:, t] - block[:, t - 1]
        near = torch.linalg.norm(offset, dim=-1, keepdim=True) < contact_radius
        pushed = (step * offset).sum(dim=-1, keepdim=True) > 0
        gated.append(gated[-1] + (near & pushed).float() * step)
    return torch.cat([ee, torch.stack(gated, dim=1)], dim=-1)


def make_probe_push_cost(probe, predictor, goal_xy, contact_radius=None, **position_cost_kwargs):
    """Position cost on (ee, block) positions that `probe` reads out of the imagined tokens.

    The dynamics stay in token space, but progress is measured in positions, which ignores the
    arm's appearance (the arm changes the tokens far more than the block does). `predictor`
    (TokenPredictor) maps z-scored tokens back to the raw tokens the probe was trained on.
    With `contact_radius` (m), imagined block motion away from the gripper is ignored.
    """
    position_cost = make_position_push_cost(goal_xy, **position_cost_kwargs)

    def cost_fn(traj, actions):
        s, t = traj.shape[:2]
        positions = probe.predict(predictor.denormalize(traj.flatten(0, 1)), batch_size=8192).view(s, t, -1)
        if contact_radius is not None:
            positions = gate_block_motion(positions, contact_radius)
        return position_cost(positions, actions)

    return cost_fn
