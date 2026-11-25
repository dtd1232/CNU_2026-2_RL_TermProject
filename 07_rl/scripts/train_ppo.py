"""E4 and the PPO part of E5: train every PPO run.

Writes results/models/ppo_runs.pkl (learning histories) and one model file
per run under results/models/ppo/.

Usage: python scripts/train_ppo.py [group ...]     (no argument runs every group)

Environment variables:
  WORKERS      parallel runs (default: all CPU cores)
  TOTAL_STEPS  environment steps per run (default: 1,000,000)
  OUT_DIR      output directory (default: results/models)
"""
import os
import sys
from pathlib import Path

from guidance.sb3_train import run_jobs, train_run

OUT_DIR = Path(os.environ.get("OUT_DIR", Path(__file__).resolve().parents[1] / "results" / "models"))
TOTAL_STEPS = int(os.environ.get("TOTAL_STEPS", 1_000_000))

PPO_KWARGS = dict(n_steps=256, batch_size=1024, n_epochs=10, gamma=0.995, gae_lambda=0.95,
                  learning_rate=3e-4, clip_range=0.2, ent_coef=0.0)
NET_ARCH = [64, 64]

# group -> list of (label, preset, obs_kind, reward_kind, PPO overrides, seeds)
THREE = (0, 1, 2)
GROUPS = {
    "obs": [("obs_pn", "main", "obs_pn", "los_rate", {}, THREE),
            ("obs_hist", "main", "obs_hist", "los_rate", {}, THREE)],
    "reward": [(r, "main", "obs_pn", r, {}, THREE)
               for r in ("hit_only", "terminal", "potential", "effort", "los_effort")],
    "lr": [(f"{lr:g}", "main", "obs_pn", "los_rate", {"learning_rate": lr}, THREE)
           for lr in (3e-5, 1e-4, 1e-3, 3e-3)],
    # PPO with the same seven action levels as Q-learning and DQN. The special
    # key "discrete" is not a PPO argument; job() takes it out.
    "discrete": [(r, "main", "obs_pn", r, {"discrete": True}, THREE)
                 for r in ("los_rate", "terminal", "hit_only")],
}


def job(args):
    group, label, preset, obs_kind, reward_kind, overrides, seed = args
    overrides = dict(overrides)
    discrete = overrides.pop("discrete", False)
    return train_run("ppo", group, label, preset, obs_kind, reward_kind,
                     {**PPO_KWARGS, **overrides}, NET_ARCH, seed, TOTAL_STEPS, OUT_DIR,
                     discrete=discrete)


def main():
    wanted = sys.argv[1:] or list(GROUPS)
    jobs = [(g, label, preset, obs, rew, over, seed)
            for g in wanted for label, preset, obs, rew, over, seeds in GROUPS[g] for seed in seeds]
    workers = int(os.environ.get("WORKERS", os.cpu_count() or 1))
    run_jobs(job, jobs, wanted, OUT_DIR / "ppo_runs.pkl", workers)


if __name__ == "__main__":
    main()
