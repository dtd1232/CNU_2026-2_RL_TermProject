"""E7: export one engagement as an Unreal DataTable CSV.

Example:
  python scripts/export_trajectory.py --lp 20000 3000 2000 --gip 0 0 0 \\
      --maneuver bangbang --policy ppo --seed 1

LP and GIP are in metres in Unreal's axes (X forward, Y right, Z up). The CSV
is written in centimetres to results/trajectories/, with a JSON summary and,
with --plot, a PNG of the path.
"""
import argparse
from pathlib import Path

from guidance import scenarios
from guidance.dynamics import PRESETS
from guidance.export import simulate, write
from guidance.policies import load_policy

OUT = Path(__file__).resolve().parents[1] / "results" / "trajectories"


def plot(rows, summary, path, policy_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    pm = np.array([r["pm"] for r in rows if r["active"]]) / 1e3
    pt = np.array([r["pt"] for r in rows]) / 1e3
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (i, j, xl, yl) in zip(axes, ((0, 1, "X [km]", "Y [km]"), (0, 2, "X [km]", "Z [km]"))):
        ax.plot(pt[:, i], pt[:, j], "C3--", label="target")
        ax.plot(pm[:, i], pm[:, j], "C0", label="missile")
        ax.plot(*np.array(summary["lp_m"])[[i, j]] / 1e3, "C3^", label="LP")
        ax.plot(*np.array(summary["gip_m"])[[i, j]] / 1e3, "ks", label="GIP (launcher)")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
    axes[0].set_title("top view")
    axes[1].set_title("side view")
    axes[0].legend()
    fig.suptitle(f"{policy_name}, {summary['maneuver']}, seed {summary['seed']}: "
                 f"miss {summary['miss_distance_m']:.2f} m ({'hit' if summary['hit'] else 'miss'})")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lp", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"),
                        help="target start point [m]")
    parser.add_argument("--gip", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"),
                        help="expected impact point and missile launch point [m]")
    parser.add_argument("--maneuver", choices=scenarios.KINDS, default="bangbang")
    parser.add_argument("--policy", default="ppo", help="see guidance/policies.py for the names")
    parser.add_argument("--seed", type=int, default=0, help="maneuver timing and missile aiming error")
    parser.add_argument("--setting", choices=list(PRESETS), default="main")
    parser.add_argument("--engage-range", type=float, default=10000.0,
                        help="range at which the missile launches when LP is farther than 12 km [m]")
    parser.add_argument("--heading-error", type=float, default=None,
                        help="missile aiming error [deg]; default draws it from the seed")
    parser.add_argument("--name", default=None, help="output file name without extension")
    parser.add_argument("--plot", action="store_true", help="also save a PNG of the path")
    args = parser.parse_args()

    cfg = PRESETS[args.setting]
    rows, summary = simulate(cfg, load_policy(args.policy, cfg), args.lp, args.gip, args.maneuver,
                             args.seed, args.engage_range, args.heading_error)
    name = args.name or f"{args.policy.replace(':', '_').replace('/', '_')}_{args.maneuver}_seed{args.seed}"
    summary = write(rows, summary, OUT / f"{name}.csv", args.policy)
    if args.plot:
        plot(rows, summary, OUT / f"{name}.png", args.policy)
    print(f"{OUT / name}.csv  rows {summary['rows']}  approach {summary['approach_duration_s']:.1f} s  "
          f"engagement {summary['engagement_duration_s']:.2f} s  miss {summary['miss_distance_m']:.2f} m  "
          f"{'HIT' if summary['hit'] else 'MISS'}")


if __name__ == "__main__":
    main()
