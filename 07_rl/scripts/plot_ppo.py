"""Figures for the PPO experiments (E4, PPO part of E5).

Reads results/models/ppo_runs.pkl and the saved models, and writes
results/figures/ppo_*.png and results/tables/ppo_*.csv.

Environment variables OUT_DIR (models) and FIG_DIR / TABLE_DIR redirect the
inputs and outputs, for testing.
"""
import csv
import os
import pickle
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN, PPO

from guidance import scenarios
from guidance.dynamics import PRESETS
from guidance.evaluate import run
from guidance.rewards import pn_demand
from guidance.vec_env import model_policy
from plot_q import LAST, curve, pn_reference, style

ROOT = Path(__file__).resolve().parents[1] / "results"
MODELS = Path(os.environ.get("OUT_DIR", ROOT / "models"))
FIG = Path(os.environ.get("FIG_DIR", ROOT / "figures"))
TABLES = Path(os.environ.get("TABLE_DIR", ROOT / "tables"))
STEPS = "environment steps"
BASE = ("obs", "obs_pn")      # obs_pn with the los_rate reward and default learning rate


def load():
    with open(MODELS / "ppo_runs.pkl", "rb") as fh:
        runs = pickle.load(fh)
    by = defaultdict(list)
    for r in runs:
        by[(r["group"], r["label"])].append(r)
    return by


def fig_learning_curve(by, ref):
    entries = [(("obs", "obs_pn"), "obs_pn (LOS rate, closing speed)", "C0"),
               (("obs", "obs_hist"), "obs_hist (adds range, lead angle, history)", "C1")]
    entries = [e for e in entries if e[0] in by]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    panels = [("hit_rate", "Hit rate of the deterministic policy", "hit rate"),
              ("miss_median", "Median miss distance", "miss [m]"),
              ("train_return", "Episode return in training (undiscounted)", "return"),
              ("train_steps", "Episode length in training", "guidance steps")]
    for ax, (key, title, ylabel) in zip(axes.flat, panels):
        for group_label, shown, color in entries:
            curve(ax, by[group_label], shown, color, key=key, xkey="timesteps")
        ax.set_title(title)
        ax.set_xlabel(STEPS)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, which="both")
    for (n, hr), ls in zip(ref.items(), ("--", ":")):
        axes[0, 0].axhline(hr, color="k", ls=ls, lw=1, label=f"PN N'={n}")
    axes[0, 0].set_ylim(-0.02, 1.02)
    axes[0, 1].set_yscale("log")
    axes[0, 1].axhline(PRESETS["main"].hit_radius, color="r", lw=1, label="hit radius")
    for ax in axes.flat:
        ax.legend(fontsize=8)
    fig.suptitle("PPO on the main setting (reward: los_rate)")
    fig.tight_layout()
    fig.savefig(FIG / "ppo_learning_curve.png", dpi=150)


def fig_group(by, name, title, entries):
    entries = [e for e in entries if (e[0], e[1]) in by]
    if not entries:
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for group, label, shown in entries:
        curve(ax, by[(group, label)], shown, xkey="timesteps")
    style(ax, title, xlabel=STEPS)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)


def policy_samples(run_info):
    """PN demand and action at every step of the evaluation engagements."""
    cfg = PRESETS[run_info["preset"]]
    cls = {"ppo": PPO, "dqn": DQN}[run_info.get("algo", "ppo")]
    model = cls.load(MODELS / run_info["model"], device="cpu")
    init = scenarios.sample(np.random.default_rng(9000), 300, cfg, scenarios.TRAIN_MIX)
    tr = run(cfg, model_policy(model, run_info["obs_kind"]), init, record=True)["traj"]
    active = tr["active"]
    x = (tr["v_c"] * tr["lam_dot"] / cfg.a_max)[active]
    return x, tr["u"][active]


X_FIT = 0.6     # PN demand beyond this occurs only in the last moments before passing the target


def fit_gain(x, u):
    """Least-squares slope through the origin over unsaturated samples with |x| < X_FIT.

    Returns the slope (an effective navigation constant), R^2, and the share of
    all samples that are saturated.
    """
    saturated = np.abs(u) >= 0.95
    use = ~saturated & (np.abs(x) < X_FIT)
    if use.sum() < 10:
        return np.nan, np.nan, float(np.mean(saturated))
    xs, us = x[use], u[use]
    slope = float(xs @ us / (xs @ xs))
    r2 = 1.0 - float(np.sum((us - slope * xs) ** 2) / np.sum(us ** 2))
    return slope, r2, float(np.mean(saturated))


def fig_policy(by):
    """Action against PN demand for the obs_pn policies, one panel per reward."""
    entries = [(BASE, "los_rate")] + [(("reward", r), r) for r in
                                      ("los_effort", "terminal", "potential", "effort", "hit_only")]
    entries = [e for e in entries if e[0] in by]
    fig, axes = plt.subplots(1, len(entries), figsize=(4.2 * len(entries), 4), sharey=True, squeeze=False)
    xs = np.linspace(-0.6, 0.6, 200)
    rows = []
    for ax, (group_label, shown) in zip(axes[0], entries):
        for r in by[group_label]:
            x, u = policy_samples(r)
            ax.scatter(x, u, s=1, alpha=0.15, color=f"C{r['seed']}", rasterized=True)
            slope, r2, sat = fit_gain(x, u)
            inside = np.abs(x) < X_FIT
            sign_ok = float(np.mean(np.sign(u[inside]) == np.sign(x[inside])))
            rows.append({"reward": shown, "seed": r["seed"], "fit_gain": slope, "fit_r2": r2,
                         "saturated_fraction": sat, "sign_agreement": sign_ok})
            ax.plot([], [], "o", color=f"C{r['seed']}", label=f"seed {r['seed']}: N={slope:.1f}, R2={r2:.2f}")
        for n, ls in ((3, ":"), (5, "--"), (20, "-")):
            ax.plot(xs, np.clip(n * xs, -1, 1), color="k", ls=ls, lw=1, label=f"PN N'={n}")
        ax.set_xlim(-0.6, 0.6)
        ax.set_title(shown)
        ax.set_xlabel("PN demand x = Vc * LOS rate / a_max")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0, 0].set_ylabel("action (fraction of limit)")
    fig.suptitle("PPO policy (obs_pn) by reward: action at every step of 300 evaluation engagements")
    fig.tight_layout()
    fig.savefig(FIG / "ppo_policy.png", dpi=150)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    by = load()
    ref = pn_reference()
    fig_learning_curve(by, ref)
    fig_group(by, "ppo_reward_ablation.png", "PPO reward ablation (main setting, obs_pn)",
              [(*BASE, "los_rate")] + [("reward", r, r) for r in
                                       ("los_effort", "terminal", "potential", "effort", "hit_only")])
    fig_group(by, "ppo_learning_rate.png", "PPO learning rate (main setting, obs_pn, los_rate)",
              [("lr", "3e-05", "3e-5"), ("lr", "0.0001", "1e-4"), (*BASE, "3e-4 (default)"),
               ("lr", "0.001", "1e-3"), ("lr", "0.003", "3e-3")])
    policy_rows = fig_policy(by)
    write_csv(TABLES / "ppo_policy_structure.csv", policy_rows)

    summary = []
    for (group, label), runs in sorted(by.items()):
        final = np.array([r["history"]["hit_rate"][-LAST:].mean() for r in runs])
        summary.append({"group": group, "label": label, "obs_kind": runs[0]["obs_kind"],
                        "reward_kind": runs[0]["reward_kind"], "seeds": len(runs),
                        "final_hit_mean": final.mean(), "final_hit_std": final.std(),
                        "final_hit_min": final.min(), "final_hit_max": final.max()})
    write_csv(TABLES / "ppo_summary.csv", summary)

    print("PN reference on the learning-curve evaluation set:", ref)
    for row in summary:
        print(f"{row['group']:7s} {row['label']:10s} n={row['seeds']} "
              f"final {row['final_hit_mean']:.2f} +- {row['final_hit_std']:.2f} "
              f"[{row['final_hit_min']:.2f}, {row['final_hit_max']:.2f}]")
    for row in policy_rows:
        print(f"policy {row['reward']:10s} seed {row['seed']} gain {row['fit_gain']:.1f} r2 {row['fit_r2']:.2f} "
              f"saturated {row['saturated_fraction']:.2f} sign {row['sign_agreement']:.2f}")


if __name__ == "__main__":
    main()
