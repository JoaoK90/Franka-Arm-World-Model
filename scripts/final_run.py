"""Final run: data, token probe, two planning models, token decoder, benchmarks and a summary table.

Both planning models follow the shipped small model's recipe (history 1, 0.9M parameters, probe-space
loss, two training stages), trained on 5,000 pushing + 2,000 free-motion episodes with a 5-step
rollout loss:

    final           tokens and actions
    final_proprio   final + the gripper position as input (proprioception)

Benchmark rows (visual rows use the contact cost; each runs hard, standard and hard with a perturbation):

    mlp                          position MLP with the shaped cost: the ceiling
    small                        shipped small model and probe, goal and gripper read by the probe
    small_pixel_goal             small, goal read by the red-pixel detector
    small_pixel_goal_kinematics  small_pixel_goal, gripper from kinematics
    final, final_proprio         the new models and probe, goal from red pixels, gripper from kinematics
    final_exact_goal             final with the exact goal (hard only): how much error the goal reading adds
    final_proprio_exact_goal     the same for final_proprio

Every step skips outputs that already exist, so a failed step can simply be run again. --quick runs
every step on tiny data into separate folders (data/final_quick, checkpoints/final_quick,
results/final_quick, renders/final_quick): a check that the whole pipeline runs, in about 15 minutes.

Usage:
    python scripts/final_run.py --quick all       # end-to-end check
    python scripts/final_run.py data              # one step
    python scripts/final_run.py all               # every step in order
    python scripts/final_run.py --list            # the step names

Steps: data, probe, train-final, train-final_proprio, decoder, model-eval, eval-<row> (one row), evals (every row),
viz, summary, all.
"""
import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

SMALL_RECIPE = ["--history", "1", "--d-model", "128", "--depth", "4", "--heads", "4", "--dropout", "0",
                "--save-every", "0"]

# Planning models: name -> extra training flags. Checkpoints are checkpoints/dino_wm_<name>.pt.
MODELS = {"final": [], "final_proprio": ["--proprio"]}


@dataclass
class Config:
    """Paths and sizes of one run (full or quick)."""
    quick: bool
    data: Path
    ckpt: Path
    results: Path
    renders: Path
    n_push: int
    n_free: int
    probe_steps: int
    epochs: tuple                 # (stage 1, stage 2)
    rollout_steps: int
    decoder: dict
    trials: dict                  # suite -> number of tasks
    perturb_step: int
    max_steps: int
    cem: list
    model_eval: list
    viz_trials: int
    workers: int = 8
    shipped: dict = field(default_factory=lambda: {
        "model": ROOT / "checkpoints" / "dino_wm_small.pt",
        "probe": ROOT / "checkpoints" / "token_probe_2k.pt",
        "mlp": ROOT / "checkpoints" / "mlp_pos5000_e100.pt",
    })

    @property
    def pos(self):
        return self.data / "pos_dataset" if not self.quick else self.push_img

    @property
    def push_img(self):
        return self.data / ("img_dataset_5k" if not self.quick else "img_push")

    @property
    def push_tok(self):
        return self.data / ("token_dataset_5k" if not self.quick else "token_push")

    @property
    def free_img(self):
        return self.data / ("img_dataset_free2k" if not self.quick else "img_free")

    @property
    def free_tok(self):
        return self.data / ("token_dataset_free2k" if not self.quick else "token_free")

    @property
    def probe(self):
        return self.ckpt / "token_probe_final.pt"

    def model(self, name):
        return self.ckpt / f"dino_wm_{name}.pt"

    @property
    def decoder_ckpt(self):
        return self.ckpt / "token_decoder.pt"


def make_config(quick):
    if quick:
        return Config(
            quick=True, data=ROOT / "data" / "final_quick", ckpt=ROOT / "checkpoints" / "final_quick",
            results=ROOT / "results" / "final_quick", renders=ROOT / "renders" / "final_quick",
            n_push=24, n_free=12, probe_steps=100, epochs=(1, 1), rollout_steps=5,
            decoder={"train": 8, "val": 2, "steps": 30}, trials={"hard": 1, "standard": 1, "perturb": 1},
            perturb_step=2, max_steps=4, cem=["--samples", "32", "--elites", "8", "--iters", "1"],
            model_eval=["--probe-frames", "500"], viz_trials=1, workers=4,
        )
    return Config(
        quick=False, data=ROOT / "data", ckpt=ROOT / "checkpoints", results=ROOT / "results" / "final",
        renders=ROOT / "renders" / "final", n_push=5000, n_free=2000, probe_steps=8000, epochs=(20, 20),
        rollout_steps=5, decoder={"train": 1200, "val": 60, "steps": 20000},
        trials={"hard": 100, "standard": 50, "perturb": 30}, perturb_step=15, max_steps=60,
        cem=["--samples", "256", "--elites", "32", "--iters", "4"], model_eval=[], viz_trials=3,
    )


def run(cfg, step, cmd):
    """Run one command, streaming its output to the console and to results/.../logs/<step>.log."""
    log_dir = cfg.results / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(c) for c in cmd]
    t0 = time.time()
    print(f"\n[{step}] $ {' '.join(cmd)}", flush=True)
    with open(log_dir / f"{step}.log", "a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = proc.wait()
    if code != 0:
        sys.exit(f"[{step}] failed (exit {code}) after {time.time() - t0:.0f} s; see {log_dir / f'{step}.log'}")
    print(f"[{step}] done in {(time.time() - t0) / 60:.1f} min", flush=True)


def done(path, what):
    if Path(path).exists():
        print(f"  skip: {what} exists ({path})")
        return True
    return False


def n_episodes(img_dir):
    return len(list(Path(img_dir).glob("ep_*.npz"))) if Path(img_dir).exists() else 0


# ---------------------------------------------------------------------------------------------- steps

def step_data(cfg):
    """Pushing data (5,000 episodes, the split of every model) and 2,000 free-motion episodes."""
    w = ["--workers", cfg.workers]
    if not done(cfg.push_tok / "frames.npz", "pushing tokens"):  # later steps read only the tokens
        if not cfg.quick and n_episodes(cfg.pos) < cfg.n_push:
            run(cfg, "data", [PY, "-u", "scripts/data/collect_positions.py", "--episodes", cfg.n_push,
                              "--out", cfg.pos, *w])
        if n_episodes(cfg.push_img) < cfg.n_push:
            run(cfg, "data", [PY, "-u", "scripts/data/collect_images.py", "--episodes", cfg.n_push,
                              "--out", cfg.push_img, *w])
        run(cfg, "data", [PY, "-u", "scripts/data/encode_tokens.py", "--images", cfg.push_img, "--pos", cfg.pos,
                          "--out", cfg.push_tok])
    # Free motion: fewer scripted pushes, so the gripper is often far from the block. Seeds start after
    # the pushing episodes' seeds, so no start scene repeats.
    if n_episodes(cfg.free_img) < cfg.n_free:
        run(cfg, "data", [PY, "-u", "scripts/data/collect_images.py", "--episodes", cfg.n_free, "--push-prob", 0.3,
                          "--start-seed", 5000, "--out", cfg.free_img, *w])
    if not done(cfg.free_tok / "frames.npz", "free-motion tokens"):
        run(cfg, "data", [PY, "-u", "scripts/data/encode_tokens.py", "--images", cfg.free_img, "--pos", cfg.free_img,
                          "--out", cfg.free_tok])


def step_probe(cfg):
    if done(cfg.probe, "token probe"):
        return
    run(cfg, "probe", [PY, "-u", "scripts/train/train_probe.py", "--data", cfg.push_tok, "--extra-data", cfg.free_tok,
                       "--steps", cfg.probe_steps, "--out", cfg.probe])


def step_train(cfg, name):
    """Two stages, as the shipped small model: then 20 more epochs at a lower learning rate."""
    final, stage1 = cfg.model(name), cfg.ckpt / f"dino_wm_{name}_stage1.pt"
    if done(final, f"model {name}"):
        return
    common = [PY, "-u", "scripts/train/train_dino_wm.py", "--data", cfg.push_tok, "--extra-data", cfg.free_tok,
              "--probe", cfg.probe, "--rollout-steps", cfg.rollout_steps, *SMALL_RECIPE, *MODELS[name]]
    if not done(stage1, f"model {name} stage 1"):
        run(cfg, f"train-{name}", [*common, "--epochs", cfg.epochs[0], "--out", stage1,
                                   "--plot", cfg.renders / f"dino_wm_{name}_stage1_loss.png"])
    run(cfg, f"train-{name}", [*common, "--epochs", cfg.epochs[1], "--init", stage1, "--lr", 1e-4,
                               "--warmup-steps", 200, "--out", final,
                               "--plot", cfg.renders / f"dino_wm_{name}_loss.png"])


def step_decoder(cfg):
    """Decoder on the free-motion data: pushes and free motion, collected in this run."""
    if done(cfg.decoder_ckpt, "token decoder"):
        return
    d = cfg.decoder
    run(cfg, "decoder", [PY, "-u", "scripts/train/train_decoder.py", "--tokens", cfg.free_tok, "--images", cfg.free_img,
                         "--train-episodes", d["train"], "--val-episodes", d["val"], "--steps", d["steps"],
                         "--out", cfg.decoder_ckpt, "--plot", cfg.renders / "token_decoder.png"])


def step_model_eval(cfg):
    """Prediction quality of the shipped model and both new ones on the pushing test episodes."""
    for name, ckpt in (("small", cfg.shipped["model"]), *((m, cfg.model(m)) for m in MODELS)):
        out = cfg.results / f"model_{name}.json"
        if done(out, f"model evaluation {name}"):
            continue
        run(cfg, "model-eval", [PY, "-u", "scripts/eval/eval_dino_wm.py", "--ckpt", ckpt, "--data", cfg.push_tok,
                                "--mlp", cfg.shipped["mlp"], *cfg.model_eval,
                                "--plot", cfg.renders / f"model_{name}_eval.png", "--json", out])


def visual_rows(cfg):
    shipped = (cfg.shipped["model"], cfg.shipped["probe"])
    all_suites = ("hard", "standard", "perturb")
    return {
        "small": (*shipped, "image", "probe", all_suites),
        "small_pixel_goal": (*shipped, "pixels", "probe", all_suites),
        "small_pixel_goal_kinematics": (*shipped, "pixels", "kinematics", all_suites),
        "final": (cfg.model("final"), cfg.probe, "pixels", "kinematics", all_suites),
        "final_proprio": (cfg.model("final_proprio"), cfg.probe, "pixels", "kinematics", all_suites),
        "final_exact_goal": (cfg.model("final"), cfg.probe, "true", "kinematics", ("hard",)),
        "final_proprio_exact_goal": (cfg.model("final_proprio"), cfg.probe, "true", "kinematics", ("hard",)),
    }


# Benchmark rows and their labels in summary.md
ROW_LABELS = {
    "mlp": "Position MLP, exact positions",
    "small": "Earlier small DINO-WM, goal and gripper read by its probe",
    "small_pixel_goal": "Earlier small DINO-WM, goal from red pixels",
    "small_pixel_goal_kinematics": "Earlier small DINO-WM, goal from red pixels, gripper from kinematics",
    "final": "Final DINO-WM",
    "final_proprio": "Final DINO-WM with the gripper position as input",
    "final_exact_goal": "Final DINO-WM, exact goal",
    "final_proprio_exact_goal": "Final DINO-WM with the gripper position as input, exact goal",
}
ROW_NAMES = tuple(ROW_LABELS)
MODEL_LABELS = {"small": "Earlier small DINO-WM", "final": "Final DINO-WM",
                "final_proprio": "Final DINO-WM with the gripper position as input"}


def step_eval(cfg, row):
    if row == "mlp":
        for suite in ("hard", "standard"):
            out = cfg.results / f"mlp_{suite}.json"
            if not done(out, f"MLP {suite}"):
                run(cfg, "eval-mlp", [PY, "-u", "scripts/eval/eval_cem.py", "--ckpt", cfg.shipped["mlp"],
                                      "--suite", suite, "--trials", cfg.trials[suite], "--max-steps", cfg.max_steps,
                                      "--plot", cfg.renders / f"mlp_{suite}.png", "--json", out])
        return
    ckpt, probe, goal_from, gripper_from, suites = visual_rows(cfg)[row]
    for suite in suites:
        out = cfg.results / f"{row}_{suite}.json"
        if done(out, f"{row} {suite}"):
            continue
        task_suite = "hard" if suite == "perturb" else suite
        extra = ["--perturb-step", cfg.perturb_step] if suite == "perturb" else []
        run(cfg, f"eval-{row}", [PY, "-u", "scripts/eval/eval_visual_mpc.py", "--ckpt", ckpt, "--probe", probe,
                                 "--cost", "contact", "--goal-from", goal_from, "--gripper-from", gripper_from,
                                 "--suite", task_suite, "--trials", cfg.trials[suite], "--max-steps", cfg.max_steps,
                                 *extra, *cfg.cem, "--plot", cfg.renders / f"{row}_{suite}.png", "--json", out])


def step_viz(cfg):
    for name in MODELS:
        out_dir = cfg.renders / "imagination" / name
        if done(out_dir, f"imagination GIFs of model {name}"):
            continue
        run(cfg, "viz", [PY, "-u", "scripts/demos/visualize_imagination.py", "--ckpt", cfg.model(name),
                         "--probe", cfg.probe, "--decoder", cfg.decoder_ckpt, "--suite", "hard",
                         "--trials", cfg.viz_trials, "--max-steps", cfg.max_steps, *cfg.cem, "--out-dir", out_dir])


def step_summary(cfg):
    """Markdown tables of every benchmark JSON found, written to results/.../summary.md."""
    def load(name):
        path = cfg.results / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else None

    lines = ["# Final run results", "",
             "Success = block within 2 cm of the goal. Visual rows use the contact cost; "
             "goal error = distance between the goal position the cost used and the true goal.", ""]
    lines += ["| Controller | Suite | Success | Mean final dist (cm) | Median (cm) | Mean steps | Plan (ms/step) | Goal error (cm) |",
              "|---|---|---|---|---|---|---|---|"]
    for row in ROW_NAMES:
        if row == "mlp":
            for suite in ("hard", "standard"):
                d = load(f"mlp_{suite}")
                if d is None:
                    continue
                for label, shown in (("MPC CEM", suite), ("MPC + Perturb", f"{suite} + perturbation")):
                    s = d["results"].get(label)
                    if s:
                        lines.append(f"| {ROW_LABELS['mlp']} | {shown} ({d['trials']}) | {100 * s['success_rate']:.0f}% | "
                                     f"{s['mean_dist_cm']:.2f} | - | {s['mean_steps']:.1f} | {s['mean_plan_ms']:.0f} | exact |")
            continue
        for suite in ("hard", "standard", "perturb"):
            d = load(f"{row}_{suite}")
            if d is None:
                continue
            s, g = d["summary"], d.get("goal_error") or {}
            shown = "hard + perturbation" if suite == "perturb" else suite
            goal = f"{g['mean_cm']:.2f}" if g else "-"
            lines.append(f"| {ROW_LABELS[row]} | {shown} ({d['trials']}) | {100 * s['success_rate']:.0f}% | {s['mean_dist_cm']:.2f} | "
                         f"{s['median_dist_cm']:.2f} | {s['mean_steps']:.1f} | {s['mean_plan_ms']:.0f} | {goal} |")

    model_rows = [(n, load(f"model_{n}")) for n in MODEL_LABELS]
    if any(d for _, d in model_rows):
        lines += ["", "Prediction error of the block position read from tokens predicted K steps ahead (cm, "
                      "pushing test episodes): the world model alone, and on starts where the block stays still "
                      "(imagined drift a planner could exploit).", "",
                  "| Model | K=1 | K=5 | K=10 | K=10, block moving | K=10 drift, block still |",
                  "|---|---|---|---|---|---|"]
        for name, d in model_rows:
            if d is None:
                continue
            t = d["block_error_cm"]
            fmt = lambda v: f"{v:.2f}" if v is not None else "-"
            lines.append(f"| {MODEL_LABELS[name]} | {fmt(t['all']['1']['dino'])} | {fmt(t['all']['5']['dino'])} | "
                         f"{fmt(t['all']['10']['dino'])} | {fmt(t['moving']['10']['dino'])} | "
                         f"{fmt(t['still']['10']['predictor'])} |")

    if cfg.decoder_ckpt.exists():
        import torch
        meta = torch.load(cfg.decoder_ckpt, map_location="cpu", weights_only=False).get("meta", {})
        lines += ["", f"Token decoder: {meta.get('val_psnr_db', float('nan')):.1f} dB PSNR on validation frames."]

    out = cfg.results / "summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved: {out}")


STEPS = ["data", "probe", *[f"train-{m}" for m in MODELS], "decoder", "model-eval", *[f"eval-{r}" for r in ROW_NAMES],
         "evals", "viz", "summary", "all"]


def run_step(cfg, name):
    if name == "data":
        step_data(cfg)
    elif name == "probe":
        step_probe(cfg)
    elif name.startswith("train-"):
        step_train(cfg, name[6:])
    elif name == "decoder":
        step_decoder(cfg)
    elif name == "model-eval":
        step_model_eval(cfg)
    elif name.startswith("eval-"):
        step_eval(cfg, name[5:])
    elif name == "evals":
        for row in ROW_NAMES:
            step_eval(cfg, row)
    elif name == "viz":
        step_viz(cfg)
    elif name == "summary":
        step_summary(cfg)
    elif name == "all":
        for s in ("data", "probe", *[f"train-{m}" for m in MODELS], "decoder", "model-eval", "evals", "viz", "summary"):
            run_step(cfg, s)


def main():
    parser = argparse.ArgumentParser(description="Final run: data, probe, models, decoder, benchmarks, summary.")
    parser.add_argument("steps", nargs="*", help="steps to run, in order (see --list)")
    parser.add_argument("--quick", action="store_true", help="tiny data and settings, separate folders: a pipeline check")
    parser.add_argument("--list", action="store_true", help="print the step names")
    args = parser.parse_args()
    if args.list or not args.steps:
        print("Steps: " + ", ".join(STEPS))
        return
    unknown = [s for s in args.steps if s not in STEPS]
    if unknown:
        parser.error(f"unknown step(s) {unknown}; steps: {', '.join(STEPS)}")
    cfg = make_config(args.quick)
    for d in (cfg.ckpt, cfg.results, cfg.renders):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for s in args.steps:
        run_step(cfg, s)
    print(f"\nFinished {', '.join(args.steps)}{' (quick)' if args.quick else ''} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
