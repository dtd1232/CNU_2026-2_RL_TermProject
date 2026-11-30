"""3D extension: fly the 2D-trained policies in the 3D simulator, without retraining.

Each maneuver gets 500 engagements (seeds 9200+). Also reports how closely a
planar 3D engagement reproduces the 2D simulator.

Writes results/tables/sim3d_comparison.csv, results/tables/sim3d_planar_check.csv
and results/figures/sim3d_comparison.png.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from guidance import scenarios, sim3d
from guidance.dynamics import MAIN
from guidance.evaluate import run as run2d
from guidance.policies import load_policy

ROOT = Path(__file__).resolve().parents[1] / "results"
N_EPISODES = 500
SEED = 9200
LABELS = {"straight": "straight", "constant": "constant turn", "bangbang": "bang-bang, two axes",
          "spiral": "spiral\n(not in training)"}

# shown name -> policy names, one per training seed
POLICIES = {
    "PN N'=3": ["pn3"],
    "PN N'=5": ["pn5"],
    "PN N'=20": ["pn20"],
    "Q-learning": [f"q:main/base/{s}" for s in range(5)],
    "DQN": [f"dqn:reward/los_rate/{s}" for s in range(3)],
    "PPO, 7 actions": [f"ppo:discrete/los_rate/{s}" for s in range(3)],
    "PPO": [f"ppo:obs/obs_pn/{s}" for s in range(3)],
    "PPO, terminal reward": [f"ppo:reward/terminal/{s}" for s in range(3)],
}


def planar_check(cfg):
    """Same planar geometry in both simulators; the misses should agree."""
    i3 = sim3d.sample(np.random.default_rng(0), 200, cfg, "straight", planar=True)
    i2 = scenarios.sample(np.random.default_rng(1), 200, cfg, "straight")
    i2["r0"] = i3["pt"][:, 0].copy()
    i2["gamma_t"] = np.arctan2(i3["ut"][:, 1], i3["ut"][:, 0])
    i2["gamma_m"] = np.arctan2(i3["um"][:, 1], i3["um"][:, 0])
    rows = []
    for name in ("pn4", "q", "ppo"):
        a = run2d(cfg, load_policy(name, cfg), i2)["miss"]
        b = sim3d.run(cfg, load_policy(name, cfg), i3)["miss"]
        rows.append({"policy": name, "max_abs_miss_difference_m": float(np.abs(a - b).max()),
                     "hit_rate_2d": float(np.mean(a < cfg.hit_radius)),
                     "hit_rate_3d": float(np.mean(b < cfg.hit_radius))})
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    cfg = MAIN
    check = planar_check(cfg)
    write_csv(ROOT / "tables" / "sim3d_planar_check.csv", check)
    for row in check:
        print(f"planar check {row['policy']:4s}: max difference {row['max_abs_miss_difference_m']:.4f} m")

    rows = []
    for j, kind in enumerate(sim3d.KINDS):
        init = sim3d.sample(np.random.default_rng(SEED + j), N_EPISODES, cfg, kind)
        for shown, names in POLICIES.items():
            res = [sim3d.run(cfg, load_policy(name, cfg), init) for name in names]
            hits = [float(np.mean(r["hit"])) for r in res]
            rows.append({"scenario": kind, "policy": shown, "seeds": len(names),
                         "hit_rate": float(np.mean(hits)), "hit_rate_min": float(np.min(hits)),
                         "hit_rate_max": float(np.max(hits)),
                         "miss_median": float(np.mean([np.median(r["miss"]) for r in res])),
                         "miss_p95": float(np.mean([np.percentile(r["miss"], 95) for r in res])),
                         "effort_mean": float(np.mean([np.mean(r["effort"]) for r in res]))})
        print(kind, "done", flush=True)
    write_csv(ROOT / "tables" / "sim3d_comparison.csv", rows)

    fig, ax = plt.subplots(figsize=(13, 4.6))
    width = 0.8 / len(POLICIES)
    for j, shown in enumerate(POLICIES):
        sel = [r for r in rows if r["policy"] == shown]
        x = np.arange(len(sel)) + (j - (len(POLICIES) - 1) / 2) * width
        lo = [max(r["hit_rate"] - r["hit_rate_min"], 0.0) for r in sel]
        hi = [max(r["hit_rate_max"] - r["hit_rate"], 0.0) for r in sel]
        ax.bar(x, [r["hit_rate"] for r in sel], width, yerr=[lo, hi], capsize=2, label=shown,
               error_kw={"lw": 0.8})
    ax.set_xticks(range(len(sim3d.KINDS)), [LABELS[k] for k in sim3d.KINDS])
    ax.set_ylabel(f"hit rate (miss < {cfg.hit_radius:g} m)")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title(f"3D engagements, policies trained in 2D and applied to two channels "
                 f"({N_EPISODES} per maneuver; whiskers: min and max over training seeds)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=8, fontsize=8, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(ROOT / "figures" / "sim3d_comparison.png", dpi=150)

    print(f"\n{'':22s}" + "".join(f"{k:>22s}" for k in sim3d.KINDS))
    for shown in POLICIES:
        sel = [r for r in rows if r["policy"] == shown]
        print(f"{shown:22s}" + "".join(f"   {r['hit_rate']:.2f} | {r['miss_median']:6.2f} | {r['effort_mean']:6.0f}"
                                       for r in sel))


if __name__ == "__main__":
    main()
