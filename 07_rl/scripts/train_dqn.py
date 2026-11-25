"""DQN on the intercept problem: the Q-learning table replaced by a neural network.

Actions are the same seven levels as tabular Q-learning. The observation is
obs_pn (LOS rate and closing speed), given to the network as continuous values.

Writes results/models/dqn_runs.pkl (learning histories) and one model file
per run under results/models/dqn/.

Usage: python scripts/train_dqn.py [group ...]     (no argument runs every group)

Environment variables: WORKERS, TOTAL_STEPS, OUT_DIR (as in train_ppo.py).
"""
import os
import sys
from pathlib import Path

from guidance.sb3_train import run_jobs, train_run

OUT_DIR = Path(os.environ.get("OUT_DIR", Path(__file__).resolve().parents[1] / "results" / "models"))
TOTAL_STEPS = int(os.environ.get("TOTAL_STEPS", 1_000_000))

# With 64 parallel environments one "step" collects 64 transitions.
DQN_KWARGS = dict(learning_rate=3e-4, buffer_size=200_000, learning_starts=20_000, batch_size=256,
                  gamma=0.995, train_freq=1, gradient_steps=8, target_update_interval=8_000,
                  exploration_fraction=0.5, exploration_initial_eps=1.0, exploration_final_eps=0.05)
NET_ARCH = [64, 64]

# group -> list of (label, preset, obs_kind, reward_kind, DQN overrides, seeds)
THREE = (0, 1, 2)
GROUPS = {
    "reward": [(r, "main", "obs_pn", r, {}, THREE) for r in ("los_rate", "terminal", "hit_only")],
}


def job(args):
    group, label, preset, obs_kind, reward_kind, overrides, seed = args
    return train_run("dqn", group, label, preset, obs_kind, reward_kind,
                     {**DQN_KWARGS, **overrides}, NET_ARCH, seed, TOTAL_STEPS, OUT_DIR)


def main():
    wanted = sys.argv[1:] or list(GROUPS)
    jobs = [(g, label, preset, obs, rew, over, seed)
            for g in wanted for label, preset, obs, rew, over, seeds in GROUPS[g] for seed in seeds]
    workers = int(os.environ.get("WORKERS", os.cpu_count() or 1))
    run_jobs(job, jobs, wanted, OUT_DIR / "dqn_runs.pkl", workers)


if __name__ == "__main__":
    main()
