"""CEM costs on imagined DINO-WM token trajectories: cost_fn(traj (S, K+1, N, D), actions (S, K, 2)) -> (S,).

`traj` holds z-scored tokens (TokenPredictor space), the current frame first.

    make_token_goal_cost     token distance to the goal image (pure DINO-WM), optionally weighted per
                             token (block_token_weights: toward the block's tokens)
    make_probe_push_cost     read (ee, block) positions out of the tokens with a probe, then
                             the MLP benchmark's position cost (planning.cem.make_position_push_cost);
                             the gripper can come from kinematics instead (gripper_kinematics)
"""
import torch

from planning.cem import make_position_push_cost
from sim.config import X_RANGE, Y_RANGE


def gripper_kinematics(ee0, actions):
    """Gripper (x, y) along each plan as the controller executes it: ee_t = clip(ee_{t-1} + a_t) to the workspace.

    `ee0` (2,) is the current commanded gripper position, which the robot knows from its own joints;
    `actions` (S, K, 2). Returns (S, K+1, 2), the current position first.
    """
    lo = torch.tensor([X_RANGE[0], Y_RANGE[0]], device=actions.device, dtype=actions.dtype)
    hi = torch.tensor([X_RANGE[1], Y_RANGE[1]], device=actions.device, dtype=actions.dtype)
    ee = torch.as_tensor(ee0, device=actions.device, dtype=actions.dtype).expand(actions.shape[0], 2)
    out = [ee]
    for t in range(actions.shape[1]):
        ee = torch.minimum(torch.maximum(ee + actions[:, t], lo), hi)
        out.append(ee)
    return torch.stack(out, dim=1)


def make_token_goal_cost(goal_z, intermediate_weight=0.25, weights=None):
    """MSE to the goal image's z-scored tokens `goal_z` (N, D): final frame + a quarter of the mean over the plan.

    `weights` (N,) optional per-token weights: the MSE becomes their weighted mean over tokens.
    """
    w = None if weights is None else weights / weights.sum()

    def cost_fn(traj, actions):
        per_token = ((traj[:, 1:] - goal_z) ** 2).mean(dim=-1)  # (S, K, N)
        dist = per_token.mean(dim=-1) if w is None else (per_token * w).sum(dim=-1)  # (S, K)
        return dist[:, -1] + intermediate_weight * dist.mean(dim=-1)

    return cost_fn


def block_token_weights(z_start, z_goal_arm_start, floor):
    """Per-token weights (N,) from the start frame and the goal image with the arm left at its start pose.

    Only the block differs between these two images, so the tokens that change are where the block is
    now and where it must go. Every other token keeps the small weight `floor`.
    """
    change = ((z_start - z_goal_arm_start) ** 2).mean(dim=-1)  # (N,)
    return (change / change.max()).clamp(min=floor)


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


def make_probe_push_cost(probe, predictor, goal_xy, contact_radius=None, gripper_source=None,
                         **position_cost_kwargs):
    """Position cost on (ee, block) positions that `probe` reads out of the imagined tokens.

    The dynamics stay in token space, but progress is measured in positions, which ignores the
    arm's appearance (the arm changes the tokens far more than the block does). `predictor`
    (TokenPredictor) maps z-scored tokens back to the raw tokens the probe was trained on.
    With `contact_radius` (m), imagined block motion away from the gripper is ignored.
    With `gripper_source` (callable -> current commanded gripper (x, y)), the gripper positions come
    from kinematics (gripper_kinematics) instead of the probe: exact, and the contact prior then
    judges contact from where the gripper really is.
    """
    position_cost = make_position_push_cost(goal_xy, **position_cost_kwargs)

    def cost_fn(traj, actions):
        s, t = traj.shape[:2]
        positions = probe.predict(predictor.denormalize(traj.flatten(0, 1)), batch_size=8192).view(s, t, -1)
        if gripper_source is not None:
            positions = torch.cat([gripper_kinematics(gripper_source(), actions), positions[..., 2:4]], dim=-1)
        if contact_radius is not None:
            positions = gate_block_motion(positions, contact_radius)
        return position_cost(positions, actions)

    return cost_fn
