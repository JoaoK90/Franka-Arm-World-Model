"""Cross-Entropy Method (CEM) planner for receding-horizon MPC.

Model-agnostic: takes any batched `rollout_fn(state_0, actions)` and `cost_fn(traj)`
so the same optimizer can drive both the position MLP and DINO-WM later.
"""
import torch

from sim.config import MAX_STEP, X_RANGE, Y_RANGE


class CEMPlanner:
    """Vectorized PyTorch Cross-Entropy Method planner with warm-start and reset."""

    def __init__(
        self,
        horizon=10,
        num_samples=512,
        num_elites=32,
        num_iters=5,
        action_dim=2,
        action_low=-MAX_STEP,
        action_high=MAX_STEP,
        min_std=0.002,
        momentum=0.1,
        device="cpu",
    ):
        self.horizon = horizon
        self.num_samples = num_samples
        self.num_elites = num_elites
        self.num_iters = num_iters
        self.action_dim = action_dim
        self.action_low = action_low
        self.action_high = action_high
        self.min_std = min_std
        self.momentum = momentum
        self.device = torch.device(device)
        self._prev_mean = None

    def reset(self):
        """Clear warm-start memory (e.g. on new episode or detected human perturbation)."""
        self._prev_mean = None

    @torch.no_grad()
    def plan(self, state_0, rollout_fn, cost_fn, warm_start=True):
        """Plan an action sequence of shape (H, action_dim) from `state_0`.

        Args:
            state_0:    tensor of any shape S on `self.device`, e.g. (6,) for the MLP
                        or (64, 384) for a DINO token grid
            rollout_fn: callable (states_0 [K, *S], actions [K, H, A]) -> traj [K, H+1, *S]
            cost_fn:    callable (traj [K, H+1, *S], actions [K, H, A]) -> costs [K]
            warm_start: shift previous elite mean by 1 step if available
        Returns:
            best_actions: (H, action_dim) tensor
            best_cost:    float
        """
        h, a_dim = self.horizon, self.action_dim
        if warm_start and self._prev_mean is not None:
            mean = torch.zeros(h, a_dim, device=self.device)
            mean[:-1] = self._prev_mean[1:]
            std = torch.full((h, a_dim), 0.7 * self.action_high, device=self.device)
        else:
            mean = torch.zeros(h, a_dim, device=self.device)
            std = torch.full((h, a_dim), self.action_high, device=self.device)

        s0_batch = state_0.unsqueeze(0).expand(self.num_samples, *state_0.shape)
        best_actions = mean.clone()
        best_cost = float("inf")

        for _ in range(self.num_iters):
            noise = torch.randn(self.num_samples, h, a_dim, device=self.device)
            actions = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * noise, self.action_low, self.action_high)
            # Always include the current mean as candidate 0 so we never lose a good solution
            actions[0] = torch.clamp(mean, self.action_low, self.action_high)

            traj = rollout_fn(s0_batch, actions)
            costs = cost_fn(traj, actions)

            elite_idx = torch.topk(costs, k=self.num_elites, largest=False).indices
            elites = actions[elite_idx]

            min_idx = elite_idx[0]
            if float(costs[min_idx]) < best_cost:
                best_cost = float(costs[min_idx])
                best_actions = actions[min_idx].clone()

            new_mean = elites.mean(dim=0)
            new_std = elites.std(dim=0).clamp(min=self.min_std)
            mean = self.momentum * mean + (1.0 - self.momentum) * new_mean
            std = self.momentum * std + (1.0 - self.momentum) * new_std

        self._prev_mean = mean.detach().clone()
        return best_actions, best_cost


def make_position_push_cost(goal_xy, ee_shaping=0.15, action_reg=0.01):
    """Build a cost function for 2D pushing on 6D states [ee_x, ee_y, bx, by, cos, sin].

    Combines block-to-goal distance, a workspace boundary penalty, action
    regularization, and a small shaping term guiding the gripper behind the block.
    """
    goal_t = torch.as_tensor(goal_xy, dtype=torch.float32)

    def cost_fn(traj, actions):
        g = goal_t.to(traj.device)
        ee_xy = traj[:, :, 0:2]
        block_xy = traj[:, :, 2:4]

        # Primary: block distance to goal
        dist_all = torch.linalg.norm(block_xy[:, 1:, :] - g, dim=-1)
        dist_final = dist_all[:, -1]
        block_cost = dist_final + 0.25 * dist_all.mean(dim=-1)

        # Gentle shaping: pull gripper toward staging point behind the block
        to_goal = g - block_xy[:, -1, :]
        to_goal_norm = torch.linalg.norm(to_goal, dim=-1, keepdim=True).clamp(min=1e-6)
        push_dir = to_goal / to_goal_norm
        behind_block = block_xy[:, -1, :] - 0.045 * push_dir
        ee_dist = torch.linalg.norm(ee_xy[:, -1, :] - behind_block, dim=-1)

        # Keep imagined gripper inside safe workspace bounds
        x_low = torch.clamp(X_RANGE[0] - ee_xy[:, :, 0], min=0.0)
        x_high = torch.clamp(ee_xy[:, :, 0] - X_RANGE[1], min=0.0)
        y_low = torch.clamp(Y_RANGE[0] - ee_xy[:, :, 1], min=0.0)
        y_high = torch.clamp(ee_xy[:, :, 1] - Y_RANGE[1], min=0.0)
        bound_penalty = 5.0 * (x_low + x_high + y_low + y_high).sum(dim=-1)

        # Mild action smoothness / energy regularization
        act_cost = action_reg * (actions ** 2).sum(dim=(-2, -1))

        return block_cost + ee_shaping * ee_dist + bound_penalty + act_cost

    return cost_fn
