"""DQN and discrete-action PPO figures, and the comparison of all algorithms.

Reads results/models/{q_runs,ppo_runs,dqn_runs}.pkl and the saved DQN models.
Writes results/figures/{dqn_policy,ppo_discrete_policy,algo_comparison}.png and
results/tables/{algo_summary,dqn_policy_structure,ppo_discrete_policy_structure}.csv.
"""
import pickle
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_ppo import FIG, MODELS, TABLES, X_FIT, fit_gain, policy_samples, write_csv
from plot_q import LAST, pn_reference

REWARDS = ("los_rate", "terminal", "hit_only")
# algorithm -> reward -> (file, group, label)
SOURCES = {
    "Q-learning (table)": {"los_rate": ("q_runs", "main", "base"),
                           "terminal": ("q_runs", "reward", "terminal"),
                           "hit_only": ("q_runs", "reward", "hit_only")},
    "DQN (network, 7 actions)": {r: ("dqn_runs", "reward", r) for r in REWARDS},
    "PPO (network, 7 actions)": {r: ("ppo_runs", "discrete", r) for r in REWARDS},
    "PPO (network, continuous)": {"los_rate": ("ppo_runs", "obs", "obs_pn"),
                                  "terminal": ("ppo_runs", "reward", "terminal"),
                                  "hit_only": ("ppo_runs", "reward", "hit_only")},
}


def load(name):
    with open(MODELS / f"{name}.pkl", "rb") as fh:
        by = defaultdict(list)
        for r in pickle.load(fh):
            by[(r["group"], r["label"])].append(r)
    return by


def fig_comparison(data, ref):
    fig, axes = plt.subplots(1, len(REWARDS), figsize=(6 * len(REWARDS), 4.2), sharey=True)
    rows = []
    for ax, reward in zip(axes, REWARDS):
        for i, (algo, sources) in enumerate(SOURCES.items()):
            name, group, label = sources[reward]
            runs = data[name][(group, label)]
            n = min(len(r["history"]["hit_rate"]) for r in runs)
            x = np.mean([r["history"]["episodes"][:n] for r in runs], axis=0)
            y = np.stack([r["history"]["hit_rate"][:n] for r in runs])
            mean, std = y.mean(axis=0), y.std(axis=0)
            ax.plot(x[1:], mean[1:], color=f"C{i}", label=f"{algo} (n={len(runs)})")
            ax.fill_between(x[1:], (mean - std)[1:], (mean + std)[1:], color=f"C{i}", alpha=0.2)
            final = np.array([r["history"]["hit_rate"][-LAST:].mean() for r in runs])
            rows.append({"algorithm": algo, "reward": reward, "seeds": len(runs),
                         "episodes": int(x[-1]), "final_hit_mean": final.mean(),
                         "final_hit_std": final.std(), "final_hit_min": final.min(),
                         "final_hit_max": final.max()})
        for (gain, hr), ls in zip(ref.items(), ("--", ":")):
            ax.axhline(hr, color="k", ls=ls, lw=1, label=f"PN N'={gain}")
        ax.set_xscale("log")
        ax.set_title(f"Reward: {reward}")
        ax.set_xlabel("training episodes (log scale)")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("hit rate of the greedy policy")
    axes[0].legend(fontsize=8)
    fig.suptitle("Algorithms on the main setting, evaluated on the same 300 engagements")
    fig.tight_layout()
    fig.savefig(FIG / "algo_comparison.png", dpi=150)
    return rows


def fig_discrete_policy(by, group, name, title):
    """Action against PN demand for policies with the seven-level action set."""
    fig, axes = plt.subplots(1, len(REWARDS), figsize=(4.6 * len(REWARDS), 4), sharey=True)
    xs = np.linspace(-X_FIT, X_FIT, 200)
    rows = []
    for ax, reward in zip(axes, REWARDS):
        for r in by[(group, reward)]:
            x, u = policy_samples(r)
            ax.scatter(x, u, s=2, alpha=0.2, color=f"C{r['seed']}", rasterized=True)
            slope, r2, sat = fit_gain(x, u)
            inside = np.abs(x) < X_FIT
            sign_ok = float(np.mean(np.sign(u[inside]) == np.sign(x[inside])))
            rows.append({"reward": reward, "seed": r["seed"], "fit_gain": slope, "fit_r2": r2,
                         "saturated_fraction": sat, "sign_agreement": sign_ok})
            ax.plot([], [], "o", color=f"C{r['seed']}", label=f"seed {r['seed']}: sign {sign_ok:.2f}")
        for n, ls in ((3, ":"), (5, "--"), (20, "-")):
            ax.plot(xs, np.clip(n * xs, -1, 1), color="k", ls=ls, lw=1, label=f"PN N'={n}")
        ax.set_xlim(-X_FIT, X_FIT)
        ax.set_title(reward)
        ax.set_xlabel("PN demand x = Vc * LOS rate / a_max")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("action (fraction of limit)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    return rows


def main():
    data = {name: load(name) for name in ("q_runs", "ppo_runs", "dqn_runs")}
    summary = fig_comparison(data, pn_reference())
    write_csv(TABLES / "algo_summary.csv", summary)
    steps = "action at every step of 300 evaluation engagements"
    policy = fig_discrete_policy(data["dqn_runs"], "reward", "dqn_policy.png",
                                 f"DQN policy by reward: {steps}")
    write_csv(TABLES / "dqn_policy_structure.csv", policy)
    ppo_policy = fig_discrete_policy(data["ppo_runs"], "discrete", "ppo_discrete_policy.png",
                                     f"PPO policy with seven action levels, by reward: {steps}")
    write_csv(TABLES / "ppo_discrete_policy_structure.csv", ppo_policy)
    for row in ppo_policy:
        print(f"ppo-discrete policy {row['reward']:9s} seed {row['seed']} gain {row['fit_gain']:.1f} "
              f"r2 {row['fit_r2']:.2f} saturated {row['saturated_fraction']:.2f} sign {row['sign_agreement']:.2f}")
    for row in summary:
        print(f"{row['reward']:9s} {row['algorithm']:26s} final {row['final_hit_mean']:.2f} +- "
              f"{row['final_hit_std']:.2f} [{row['final_hit_min']:.2f}, {row['final_hit_max']:.2f}] "
              f"after {row['episodes']} episodes")
    for row in policy:
        print(f"dqn policy {row['reward']:9s} seed {row['seed']} gain {row['fit_gain']:.1f} "
              f"r2 {row['fit_r2']:.2f} saturated {row['saturated_fraction']:.2f} sign {row['sign_agreement']:.2f}")


if __name__ == "__main__":
    main()
