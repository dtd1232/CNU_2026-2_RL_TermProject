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
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

OUT_DIR = Path(os.environ.get("OUT_DIR", Path(__file__).resolve().parents[1] / "results" / "models"))
TOTAL_STEPS = int(os.environ.get("TOTAL_STEPS", 1_000_000))

PPO_KWARGS = dict(n_steps=256, batch_size=1024, n_epochs=10, gamma=0.995, gae_lambda=0.95,
                  learning_rate=3e-4, clip_range=0.2, ent_coef=0.0)
N_ENVS = 64
NET_ARCH = [64, 64]
EVAL_EPISODES = 300
EVAL_SEED = 9000          # the same evaluation engagements as the Q-learning curves

# group -> list of (label, preset, obs_kind, reward_kind, PPO overrides, seeds)
THREE = (0, 1, 2)
GROUPS = {
    "obs": [("obs_pn", "main", "obs_pn", "los_rate", {}, THREE),
            ("obs_hist", "main", "obs_hist", "los_rate", {}, THREE)],
    "reward": [(r, "main", "obs_pn", r, {}, THREE)
               for r in ("hit_only", "terminal", "potential", "effort", "los_effort")],
    "lr": [(f"{lr:g}", "main", "obs_pn", "los_rate", {"learning_rate": lr}, THREE)
           for lr in (3e-5, 1e-4, 1e-3, 3e-3)],
}


def job(args):
    group, label, preset, obs_kind, reward_kind, overrides, seed = args
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

    from guidance import scenarios
    from guidance.dynamics import PRESETS
    from guidance.evaluate import run, summarize
    from guidance.vec_env import BatchVecEnv, model_policy

    torch.set_num_threads(1)
    cfg = PRESETS[preset]
    kwargs = {**PPO_KWARGS, **overrides}
    env = BatchVecEnv(N_ENVS, cfg, obs_kind, reward_kind, gamma=kwargs["gamma"], seed=seed)
    # Monitor sees raw rewards; the learner sees rewards scaled to unit variance.
    env = VecMonitor(env, info_keywords=("miss", "hit"))
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=kwargs["gamma"])
    model = PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=NET_ARCH, activation_fn=torch.nn.Tanh),
                seed=seed, device="cpu", verbose=0, **kwargs)
    eval_init = scenarios.sample(np.random.default_rng(EVAL_SEED), EVAL_EPISODES, cfg, scenarios.TRAIN_MIX)
    keys = ("timesteps", "episodes", "hit_rate", "miss_median", "miss_mean", "flight_time",
            "train_hit_rate", "train_return", "train_steps")
    history = {k: [] for k in keys}

    class Evaluate(BaseCallback):
        """Greedy evaluation after every rollout, plus training statistics."""

        def __init__(self):
            super().__init__()
            self.episodes = 0
            self.recent = []

        def record(self):
            res = run(cfg, model_policy(self.model, obs_kind), eval_init)
            stats = summarize(res)
            train = np.mean(self.recent, axis=0) if self.recent else (np.nan,) * 3
            row = (self.num_timesteps, self.episodes, stats["hit_rate"], stats["miss_median"],
                   stats["miss_mean"], float(np.mean(res["t_final"])), *train)
            for k, v in zip(keys, row):
                history[k].append(float(v))
            self.recent = []

        def _on_training_start(self):
            self.record()

        def _on_step(self):
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.episodes += 1
                    self.recent.append((float(info["hit"]), info["episode"]["r"], info["episode"]["l"]))
            return True

        def _on_rollout_end(self):
            self.record()

    model.learn(total_timesteps=TOTAL_STEPS, callback=Evaluate())
    name = f"{group}__{label}__seed{seed}"
    (OUT_DIR / "ppo").mkdir(parents=True, exist_ok=True)
    model.save(OUT_DIR / "ppo" / name)
    return {"group": group, "label": label, "preset": preset, "obs_kind": obs_kind,
            "reward_kind": reward_kind, "seed": seed, "model": f"ppo/{name}.zip",
            "config": {**kwargs, "n_envs": N_ENVS, "net_arch": NET_ARCH, "total_steps": TOTAL_STEPS},
            "history": {k: np.array(v) for k, v in history.items()}}


def main():
    wanted = sys.argv[1:] or list(GROUPS)
    jobs = [(g, label, preset, obs, rew, over, seed)
            for g in wanted for label, preset, obs, rew, over, seeds in GROUPS[g] for seed in seeds]
    out_file = OUT_DIR / "ppo_runs.pkl"
    runs = []
    if out_file.exists():
        with open(out_file, "rb") as fh:
            runs = [r for r in pickle.load(fh) if r["group"] not in wanted]
    workers = min(int(os.environ.get("WORKERS", os.cpu_count() or 1)), len(jobs))
    with get_context("spawn").Pool(workers) as pool:
        for i, out in enumerate(pool.imap_unordered(job, jobs), 1):
            runs.append(out)
            h = out["history"]
            print(f"[{i}/{len(jobs)}] {out['group']:7s} {out['label']:10s} seed {out['seed']} "
                  f"final hit {h['hit_rate'][-1]:.2f}  last-10 mean {h['hit_rate'][-10:].mean():.2f}",
                  flush=True)
            runs.sort(key=lambda r: (r["group"], r["label"], r["seed"]))
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            with open(out_file, "wb") as fh:      # saved after every run, so a stop loses little
                pickle.dump(runs, fh)


if __name__ == "__main__":
    main()
