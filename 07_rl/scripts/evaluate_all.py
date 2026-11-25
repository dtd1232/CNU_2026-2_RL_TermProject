"""E6: evaluate every policy on the same fixed engagements.

Each target maneuver gets 500 engagements that no training run has seen
(seeds 9100+). Policies trained on the main setting are also flown on the
hard setting without retraining.

Writes results/tables/e6_comparison.csv (one row per policy, setting and
maneuver, averaged over training seeds) and results/figures/e6_comparison.png.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from guidance import scenarios
from guidance.dynamics import PRESETS
from guidance.evaluate import run, summarize
from guidance.policies import load_policy

ROOT = Path(__file__).resolve().parents[1] / "results"
N_EPISODES = 500
SEED = 9100
SETTINGS = ("main", "hard")

# shown name -> policy names, one per training seed (a single name for PN)
POLICIES = {
    "PN N'=3": ["pn3"],
    "PN N'=5": ["pn5"],
    "PN N'=20": ["pn20"],
    "APN N'=3": ["apn3"],
    "Q-learning": [f"q:main/base/{s}" for s in range(5)],
    "DQN": [f"dqn:reward/los_rate/{s}" for s in range(3)],
    "PPO, 7 actions": [f"ppo:discrete/los_rate/{s}" for s in range(3)],
    "PPO": [f"ppo:obs/obs_pn/{s}" for s in range(3)],
    "PPO, history obs": [f"ppo:obs/obs_hist/{s}" for s in range(3)],
    "PPO, terminal reward": [f"ppo:reward/terminal/{s}" for s in range(3)],
}
METRICS = ("hit_rate", "miss_median", "miss_p95", "effort_mean", "sat_frac_mean")


def main():
    rows = []
    for setting in SETTINGS:
        cfg = PRESETS[setting]
        for i, sc in enumerate(scenarios.KINDS):
            init = scenarios.sample(np.random.default_rng(SEED + i), N_EPISODES, cfg, sc)
            for shown, names in POLICIES.items():
                per_seed = [summarize(run(cfg, load_policy(name, cfg), init)) for name in names]
                row = {"setting": setting, "scenario": sc, "policy": shown, "seeds": len(names)}
                for m in METRICS:
                    row[m] = float(np.mean([s[m] for s in per_seed]))
                hits = [s["hit_rate"] for s in per_seed]
                row["hit_rate_std"] = float(np.std(hits))
                row["hit_rate_min"] = float(np.min(hits))
                row["hit_rate_max"] = float(np.max(hits))
                rows.append(row)
            print(setting, sc, "done", flush=True)

    with open(ROOT / "tables" / "e6_comparison.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(len(SETTINGS), 1, figsize=(13, 4.2 * len(SETTINGS)), sharex=True)
    width = 0.8 / len(POLICIES)
    for ax, setting in zip(axes, SETTINGS):
        cfg = PRESETS[setting]
        for j, shown in enumerate(POLICIES):
            sel = [r for r in rows if r["setting"] == setting and r["policy"] == shown]
            x = np.arange(len(sel)) + (j - (len(POLICIES) - 1) / 2) * width
            lo = [max(r["hit_rate"] - r["hit_rate_min"], 0.0) for r in sel]
            hi = [max(r["hit_rate_max"] - r["hit_rate"], 0.0) for r in sel]
            ax.bar(x, [r["hit_rate"] for r in sel], width, yerr=[lo, hi], capsize=2,
                   label=shown, error_kw={"lw": 0.8})
        ax.set_xticks(range(len(scenarios.KINDS)),
                      [f"{sc}\n(not in training)" if sc == "weave" else sc for sc in scenarios.KINDS])
        ax.set_ylabel(f"hit rate (miss < {cfg.hit_radius:g} m)")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{setting} setting: limit {cfg.a_max_g:g} g, lag {cfg.tau:g} s"
                     + ("" if setting == "main" else "  (policies trained on main, not retrained)"))
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"All policies on the same {N_EPISODES} engagements per maneuver "
                 "(bars: mean over training seeds, whiskers: min and max)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, fontsize=9, loc="lower center")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(ROOT / "figures" / "e6_comparison.png", dpi=150)

    for setting in SETTINGS:
        print(f"\n{setting}: hit rate | median miss [m] | effort")
        print(f"{'':22s}" + "".join(f"{sc:>24s}" for sc in scenarios.KINDS))
        for shown in POLICIES:
            sel = [r for r in rows if r["setting"] == setting and r["policy"] == shown]
            print(f"{shown:22s}" + "".join(
                f"   {r['hit_rate']:.2f} | {r['miss_median']:6.2f} | {r['effort_mean']:6.0f}" for r in sel))


if __name__ == "__main__":
    main()
