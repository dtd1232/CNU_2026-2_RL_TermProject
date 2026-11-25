"""Load any guidance policy by name, for evaluation and trajectory export.

Names:
  none                 no guidance (zero command)
  pn<N>                proportional navigation with navigation constant N, e.g. pn3, pn20
  apn<N>               augmented PN with perfect knowledge of the target acceleration
  q                    tabular Q-learning, base run (los_rate reward), seed 0
  q:<group>/<label>/<seed>
  ppo                  PPO, obs_pn, los_rate reward, seed 0
  ppo_terminal         PPO, obs_pn, terminal reward only, seed 0
  ppo_hist             PPO, obs_hist, los_rate reward, seed 0
  ppo:<group>/<label>/<seed>
  dqn                  DQN, los_rate reward, seed 0
  dqn:<group>/<label>/<seed>

Every call returns a fresh policy function, which matters for policies that
keep state between steps (obs_hist).
"""
import pickle
import re
from pathlib import Path

from .pn import apn_policy, pn_policy, zero_policy

MODELS = Path(__file__).resolve().parents[1] / "results" / "models"
ALIASES = {
    "q": "q:main/base/0",
    "ppo": "ppo:obs/obs_pn/0",
    "ppo_terminal": "ppo:reward/terminal/0",
    "ppo_hist": "ppo:obs/obs_hist/0",
    "dqn": "dqn:reward/los_rate/0",
}


def _find_run(file_name, group, label, seed):
    with open(MODELS / file_name, "rb") as fh:
        for run in pickle.load(fh):
            if (run["group"], run["label"], run["seed"]) == (group, label, int(seed)):
                return run
    raise KeyError(f"no run {group}/{label}/{seed} in {file_name}")


def load_policy(name: str, cfg, models_dir: Path = MODELS):
    name = ALIASES.get(name, name)
    if name == "none":
        return zero_policy
    match = re.fullmatch(r"(a?pn)(\d+(?:\.\d+)?)", name)
    if match:
        make = apn_policy if match.group(1) == "apn" else pn_policy
        return make(cfg, float(match.group(2)))
    kind, _, spec = name.partition(":")
    group, label, seed = spec.split("/")
    if kind == "q":
        from .discretize import greedy_policy
        run = _find_run("q_runs.pkl", group, label, seed)
        return greedy_policy(run["q"], run["config"]["state_kind"], cfg)
    if kind in ("ppo", "dqn"):
        from stable_baselines3 import DQN, PPO
        from .vec_env import model_policy
        run = _find_run(f"{kind}_runs.pkl", group, label, seed)
        model = {"ppo": PPO, "dqn": DQN}[kind].load(models_dir / run["model"], device="cpu")
        return model_policy(model, run["obs_kind"])
    raise ValueError(f"unknown policy name: {name}")
