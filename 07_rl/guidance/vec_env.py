"""Stable-Baselines3 vectorized environment backed by the batch simulator.

All environments advance in one numpy call, which is far faster than running
separate Gymnasium environments. Observations, actions and rewards are the
same as in guidance.env.InterceptEnv.
"""
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from . import rewards, scenarios
from .dynamics import BatchSim, SimConfig
from .env import DISCRETE_LEVELS, OBS_CLIP, OBS_KINDS, make_obs


class BatchVecEnv(VecEnv):
    def __init__(self, n_envs: int, cfg: SimConfig | None = None, obs_kind: str = "obs_pn",
                 reward_kind: str = "terminal", scenario=scenarios.TRAIN_MIX,
                 gamma: float = 0.995, shaping_k: float | None = None, seed: int = 0,
                 discrete: bool = False):
        assert obs_kind in OBS_KINDS and reward_kind in rewards.REWARDS
        self.cfg = cfg or SimConfig()
        self.obs_kind = obs_kind
        self.reward_kind = reward_kind
        self.scenario = scenario
        self.gamma = gamma
        self.shaping_k = shaping_k
        self.discrete = discrete
        self.rng = np.random.default_rng(seed)
        self.render_mode = None
        dim = 2 if obs_kind == "obs_pn" else 6
        super().__init__(n_envs,
                         spaces.Box(-OBS_CLIP, OBS_CLIP, shape=(dim,), dtype=np.float32),
                         spaces.Discrete(len(DISCRETE_LEVELS)) if discrete
                         else spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32))
        self.sim = None
        self._actions = None

    def _obs(self):
        return make_obs(self.obs_kind, self._f, self._prev_lam_dot, self._prev_u).astype(np.float32)

    def reset(self):
        self.sim = BatchSim(self.cfg, scenarios.sample(self.rng, self.num_envs, self.cfg, self.scenario))
        self._f = self.sim.features()
        self._prev_lam_dot = self._f["lam_dot"].copy()
        self._prev_u = np.zeros(self.num_envs)
        return self._obs()

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        sim, cfg = self.sim, self.cfg
        if self.discrete:
            u = DISCRETE_LEVELS[np.asarray(self._actions, dtype=int).reshape(self.num_envs)]
        else:
            u = np.clip(np.asarray(self._actions, dtype=float).reshape(self.num_envs), -1.0, 1.0)
        f_prev = self._f
        sim.step(u)
        f_next = sim.features()
        done = sim.done.copy()
        reward = rewards.step_reward(self.reward_kind, f_prev, f_next, done, sim.init["r0"],
                                     cfg, self.gamma, u=u, k=self.shaping_k)
        miss = np.where(done, sim.miss, 0.0)
        hit = miss < cfg.hit_radius
        reward = reward + np.where(done, rewards.terminal_reward(self.reward_kind, miss, hit), 0.0)

        self._prev_lam_dot = f_prev["lam_dot"]
        self._prev_u = u
        self._f = f_next
        obs = self._obs()
        infos = [{} for _ in range(self.num_envs)]
        if done.any():
            rows = np.flatnonzero(done)
            for i in rows:
                infos[i] = {"terminal_observation": obs[i].copy(),
                            "TimeLimit.truncated": bool(sim.timed_out[i]),
                            "miss": float(sim.miss[i]), "hit": bool(hit[i]),
                            "effort": float(sim.effort[i])}
            sim.reset_rows(rows, scenarios.sample(self.rng, len(rows), cfg, self.scenario))
            self._f = sim.features()
            self._prev_lam_dot[rows] = self._f["lam_dot"][rows]
            self._prev_u[rows] = 0.0
            obs = self._obs()
        return obs, reward.astype(np.float32), done, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))


def model_policy(model, obs_kind: str):
    """Wrap a trained SB3 model as a deterministic policy for guidance.evaluate.run.

    The returned function keeps the previous LOS rate and action that obs_hist
    needs, so create a new one for every evaluation run.
    """
    state = {}

    def policy(f):
        if not state:
            state["lam_dot"] = f["lam_dot"]
            state["u"] = np.zeros_like(f["r"])
        obs = make_obs(obs_kind, f, state["lam_dot"], state["u"]).astype(np.float32)
        action, _ = model.predict(obs, deterministic=True)
        if isinstance(model.action_space, spaces.Discrete):
            u = DISCRETE_LEVELS[action.reshape(-1)]
        else:
            u = np.clip(action.reshape(-1), -1.0, 1.0).astype(float)
        state["lam_dot"] = f["lam_dot"]
        state["u"] = u
        return u
    return policy
