"""Receding-horizon control (MPC) and the closed-loop trial runner shared by every controller.

Once per control step:

    observe(env) -> state          e.g. 6D positions (MLP) or a DINO token history (visual)
    agent.act(state) -> action     plan with CEM, keep only the first action
    env.step(action)               execute it in MuJoCo

`MPCAgent` is model-agnostic: it only needs `world_model.rollout` / `predict_next`, a cost
function, and a "surprise" function that compares what the model expected to observe with
what it actually observed (large surprise = someone moved the block, so the old plan is void).
"""
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from sim.config import MAX_STEP

POSITION_SURPRISE_M = 0.025  # block jump (m) that the MLP controller treats as a perturbation


def position_surprise(state, expected):
    """Block jump (m) between the observed and the predicted 6D state."""
    return float(torch.linalg.norm(state[2:4] - expected[2:4]))


class PositionObserver:
    """Observation for the MLP world model: the true 6D tabletop state from MuJoCo."""

    def __init__(self, device):
        self.device = device

    def reset(self):
        pass

    def __call__(self, env):
        return torch.from_numpy(env.state_6d()).to(self.device)


class MPCAgent:
    """Plan an action sequence with CEM, execute the first action, replan at the next step.

    With `open_loop=True` it instead executes a whole plan before replanning (no feedback
    between plans and no perturbation detection): the classic open-loop baseline.
    """

    def __init__(self, planner, world_model, surprise_fn=None, surprise_threshold=float("inf"), open_loop=False):
        self.planner = planner
        self.world_model = world_model
        self.surprise_fn = surprise_fn
        self.surprise_threshold = surprise_threshold
        self.open_loop = open_loop
        self.reset(cost_fn=None)

    def reset(self, cost_fn, seed=None):
        """Start a new task: set its cost and forget all planning memory (torch is seeded by run_trial)."""
        self.cost_fn = cost_fn
        self.planner.reset()
        self._expected = None  # the model's prediction of the next observation
        self._queue = []       # remaining open-loop actions
        self.last_plan = None  # (K, 2) action sequence of the latest plan (visualization)
        self.plan_times_ms = []
        self.n_perturbations = 0

    def act(self, state):
        """Return the next action (numpy, shape (2,)) for the observed `state`."""
        if self.open_loop:
            if not self._queue:
                self._queue = list(self._plan(state, warm_start=False).cpu().numpy())
            return self._queue.pop(0)

        if self._expected is not None and self.surprise_fn is not None:
            if self.surprise_fn(state, self._expected) > self.surprise_threshold:
                self.planner.reset()  # the old plan assumed a world that no longer exists
                self.n_perturbations += 1

        actions = self._plan(state, warm_start=True)
        with torch.no_grad():
            self._expected = self.world_model.predict_next(state, actions[0])
        return actions[0].cpu().numpy()

    def _plan(self, state, warm_start):
        t0 = time.perf_counter()
        actions, _ = self.planner.plan(state, self.world_model.rollout, self.cost_fn, warm_start=warm_start)
        self.plan_times_ms.append(1000.0 * (time.perf_counter() - t0))
        self.last_plan = actions
        return actions


class RandomAgent:
    """Uniformly random actions: the lower-bound baseline."""

    def __init__(self):
        self.reset()

    def reset(self, cost_fn=None, seed=0):
        self.rng = np.random.default_rng(seed=seed)
        self.plan_times_ms = []
        self.n_perturbations = 0

    def act(self, state):
        return self.rng.uniform(-MAX_STEP, MAX_STEP, size=2)


@dataclass
class TrialResult:
    success: bool
    final_dist: float
    steps: int
    plan_times_ms: list
    block_traj: np.ndarray
    n_perturbations: int = 0
    frames: list = field(default_factory=list)
    ee_traj: np.ndarray = None  # commanded gripper tip (x, y) at the start and after each step


def run_trial(env, agent, observe, task, cost_fn, max_steps=60, perturb_step=None, tol=0.020, seed=0,
              record=None, log=None):
    """Run one closed-loop trial; success = true block within `tol` (m) of the goal.

    Args:
        env:          sim.env.PushEnv
        agent:        MPCAgent or RandomAgent
        observe:      observer with reset() and __call__(env) -> state for the agent
        task:         sim.env.PushTask
        cost_fn:      cost for this task's goal (ignored by RandomAgent)
        perturb_step: if set, teleport the block to task.perturb_xy at this step
        seed:         seeds torch (CEM sampling) and the random agent, so each trial is reproducible
        record:       optional callable(env) -> frame, called at the start and after each step
        log:          optional callable(step, dist, agent) for progress output, called each step

    Stops early (counting as not finished) if a viewer attached to `env` is closed.
    """
    torch.manual_seed(seed)
    alive = env.reset(task)
    observe.reset()
    agent.reset(cost_fn, seed=seed)

    block_traj, ee_traj = [env.block_xy()], [env.target[:2].copy()]
    frames = [record(env)] if record else []

    def result(success, dist, steps):
        return TrialResult(success, dist, steps, agent.plan_times_ms, np.asarray(block_traj),
                           agent.n_perturbations, frames, np.asarray(ee_traj))

    step = 0
    while alive and step < max_steps:
        if perturb_step is not None and step == perturb_step:
            env.move_block(task.perturb_xy)

        state = observe(env)
        dist = float(np.linalg.norm(env.block_xy().astype(np.float32) - task.goal_xy))  # 6D-state precision
        if log:
            log(step, dist, agent)
        if dist <= tol:
            return result(True, dist, step)

        alive = env.step(agent.act(state))
        block_traj.append(env.block_xy())
        ee_traj.append(env.target[:2].copy())
        if record:
            frames.append(record(env))
        step += 1

    final_dist = float(np.linalg.norm(env.block_xy() - task.goal_xy))
    return result(final_dist <= tol, final_dist, step)


def summarize_trials(trials):
    """Aggregate a list of TrialResult into the benchmark's summary numbers."""
    plan_ms = [t for r in trials for t in r.plan_times_ms]
    return {
        "success_rate": float(np.mean([r.success for r in trials])),
        "mean_dist_cm": 100.0 * float(np.mean([r.final_dist for r in trials])),
        "mean_steps": float(np.mean([r.steps for r in trials])),
        "mean_plan_ms": float(np.mean(plan_ms)) if plan_ms else 0.0,
        "mean_resets": float(np.mean([r.n_perturbations for r in trials])),
    }


RESULTS_HEADER = (
    f"{'Controller':<30s} | {'Success':>8s} | {'Final dist':>11s} | {'Mean steps':>10s} | {'Plan time':>10s}\n"
    + "-" * 82
)


def format_result_row(label, summary):
    return (
        f"{label:<30s} | {100 * summary['success_rate']:6.1f}%  | "
        f"{summary['mean_dist_cm']:8.2f} cm | {summary['mean_steps']:10.1f} | "
        f"{summary['mean_plan_ms']:7.1f} ms"
    )
