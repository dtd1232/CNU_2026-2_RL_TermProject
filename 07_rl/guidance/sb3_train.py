"""Shared training loop for the Stable-Baselines3 algorithms (PPO, DQN).

Both use the batch vectorized environment, reward normalization, and the same
greedy evaluation on the fixed engagements that the tabular learning curves use.
"""
from pathlib import Path

import numpy as np

N_ENVS = 64
EVAL_EVERY = 16384        # environment steps between evaluations
EVAL_EPISODES = 300
EVAL_SEED = 9000
HISTORY_KEYS = ("timesteps", "episodes", "hit_rate", "miss_median", "miss_mean", "flight_time",
                "train_hit_rate", "train_return", "train_steps")


def train_run(algo: str, group: str, label: str, preset: str, obs_kind: str, reward_kind: str,
              kwargs: dict, net_arch: list, seed: int, total_steps: int, out_dir: Path,
              discrete: bool | None = None) -> dict:
    """Train one model, save it, and return its learning history.

    `discrete` selects the seven-level action set. It defaults to True for DQN
    (which needs it) and False for PPO.
    """
    import torch
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

    from . import scenarios
    from .dynamics import PRESETS
    from .evaluate import run, summarize
    from .vec_env import BatchVecEnv, model_policy

    torch.set_num_threads(1)
    cfg = PRESETS[preset]
    if discrete is None:
        discrete = algo == "dqn"
    env = BatchVecEnv(N_ENVS, cfg, obs_kind, reward_kind, gamma=kwargs["gamma"], seed=seed,
                      discrete=discrete)
    # Monitor sees raw rewards; the learner sees rewards scaled to unit variance.
    env = VecMonitor(env, info_keywords=("miss", "hit"))
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=kwargs["gamma"])
    policy_kwargs = dict(net_arch=net_arch, activation_fn=torch.nn.Tanh)
    cls = {"ppo": PPO, "dqn": DQN}[algo]
    model = cls("MlpPolicy", env, policy_kwargs=policy_kwargs, seed=seed, device="cpu",
                verbose=0, **kwargs)
    eval_init = scenarios.sample(np.random.default_rng(EVAL_SEED), EVAL_EPISODES, cfg, scenarios.TRAIN_MIX)
    history = {k: [] for k in HISTORY_KEYS}

    class Evaluate(BaseCallback):
        """Greedy evaluation every EVAL_EVERY steps, plus training statistics."""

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
            for k, v in zip(HISTORY_KEYS, row):
                history[k].append(float(v))
            self.recent = []

        def _on_training_start(self):
            self.record()

        def _on_step(self):
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.episodes += 1
                    self.recent.append((float(info["hit"]), info["episode"]["r"], info["episode"]["l"]))
            if self.num_timesteps % EVAL_EVERY == 0:
                self.record()
            return True

    model.learn(total_timesteps=total_steps, callback=Evaluate())
    name = f"{group}__{label}__seed{seed}"
    (out_dir / algo).mkdir(parents=True, exist_ok=True)
    model.save(out_dir / algo / name)
    return {"algo": algo, "group": group, "label": label, "preset": preset, "obs_kind": obs_kind,
            "reward_kind": reward_kind, "seed": seed, "model": f"{algo}/{name}.zip",
            "discrete": discrete,
            "config": {**kwargs, "n_envs": N_ENVS, "net_arch": net_arch, "total_steps": total_steps},
            "history": {k: np.array(v) for k, v in history.items()}}


def run_jobs(job, jobs, wanted_groups, out_file: Path, workers: int):
    """Run jobs in parallel and keep the results file up to date after each one."""
    import pickle
    from multiprocessing import get_context

    runs = []
    if out_file.exists():
        with open(out_file, "rb") as fh:
            runs = [r for r in pickle.load(fh) if r["group"] not in wanted_groups]
    with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for i, out in enumerate(pool.imap_unordered(job, jobs), 1):
            runs.append(out)
            h = out["history"]
            print(f"[{i}/{len(jobs)}] {out['group']:7s} {out['label']:10s} seed {out['seed']} "
                  f"final hit {h['hit_rate'][-1]:.2f}  last-10 mean {h['hit_rate'][-10:].mean():.2f}",
                  flush=True)
            runs.sort(key=lambda r: (r["group"], r["label"], r["seed"]))
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with open(out_file, "wb") as fh:      # saved after every run, so a stop loses little
                pickle.dump(runs, fh)
