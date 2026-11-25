"""Fly one engagement and write its trajectory for playback in Unreal Engine.

The user gives two points in 3D:
  LP   where the target starts
  GIP  the target's expected impact point, which is also where the missile launches

The target flies from LP straight toward GIP. When it comes within the
engagement range the missile launches from GIP and the trained policy guides
it. From then on the target maneuvers, so it does not have to reach GIP.

The simulation itself is planar. Its plane is placed in 3D so that it contains
the LP-GIP line and a horizontal lateral axis; target maneuvers are therefore
horizontal turns. There is no gravity and no launch phase: the missile starts
at full speed, pointed near the collision course.
"""
import csv
import json
from pathlib import Path

import numpy as np

from . import scenarios
from .dynamics import BatchSim, G, XM, YM, GM, AM, XT, YT, GT

M_TO_CM = 100.0
MIN_RANGE, MAX_RANGE = scenarios.R0_RANGE
FIELDS = ("Name", "Time", "Phase", "MissileActive",
          "MissileX", "MissileY", "MissileZ", "MissileYaw", "MissilePitch",
          "TargetX", "TargetY", "TargetZ", "TargetYaw", "TargetPitch",
          "MissileAccelG", "TargetAccelG", "Range")


def plane_axes(lp, gip):
    """Unit vectors of the simulation plane in 3D: e1 from GIP toward LP, e2 horizontal."""
    e1 = lp - gip
    distance = float(np.linalg.norm(e1))
    e1 = e1 / distance
    e2 = np.cross([0.0, 0.0, 1.0], e1)
    if np.linalg.norm(e2) < 1e-9:           # LP directly above GIP
        e2 = np.array([0.0, 1.0, 0.0])
    return e1, e2 / np.linalg.norm(e2), distance


def yaw_pitch(direction):
    """Unreal rotator angles [deg] of a direction vector (X forward, Z up)."""
    x, y, z = direction
    return float(np.degrees(np.arctan2(y, x))), float(np.degrees(np.arctan2(z, np.hypot(x, y))))


def simulate(cfg, policy, lp, gip, maneuver="bangbang", seed=0, engage_range=10000.0,
             heading_error_deg=None):
    """Return the trajectory rows (metres, seconds) and a summary of the engagement."""
    lp, gip = np.asarray(lp, dtype=float), np.asarray(gip, dtype=float)
    e1, e2, distance = plane_axes(lp, gip)
    if distance < MIN_RANGE:
        raise ValueError(f"LP is {distance:.0f} m from GIP; the policies were trained for "
                         f"engagements starting at {MIN_RANGE:.0f} to {MAX_RANGE:.0f} m")
    r0 = distance if distance <= MAX_RANGE else float(np.clip(engage_range, MIN_RANGE, MAX_RANGE))

    # Maneuver timing and the missile's aiming error come from the seed; the
    # geometry is fixed by LP and GIP (the target heads straight for GIP).
    init = scenarios.sample(np.random.default_rng(seed), 1, cfg, maneuver)
    error = init["gamma_m"][0] - np.arcsin(cfg.v_t * np.sin(init["gamma_t"][0]) / cfg.v_m)
    if heading_error_deg is not None:
        error = np.radians(heading_error_deg)
    init["r0"][:] = r0
    init["gamma_t"][:] = np.pi
    init["gamma_m"][:] = error

    def to_3d(x, y):
        return gip + x * e1 + y * e2

    def direction(gamma):
        return np.cos(gamma) * e1 + np.sin(gamma) * e2

    rows = []

    def add(time, phase, active, pm, dm, pt, dt_, a_m, a_t):
        rows.append({"time": time, "phase": phase, "active": active, "pm": pm, "dm": dm,
                     "pt": pt, "dt": dt_, "a_m": a_m, "a_t": a_t,
                     "range": float(np.linalg.norm(pt - pm))})

    # Approach: the target closes from LP to the engagement range; the missile waits at GIP.
    step = cfg.dt_guid
    t_approach = (distance - r0) / cfg.v_t
    for k in range(int(np.floor(t_approach / step - 1e-9)) + 1 if t_approach > 0 else 0):
        t = k * step
        add(t, "Approach", 0, gip, direction(error), to_3d(distance - cfg.v_t * t, 0.0),
            direction(np.pi), 0.0, 0.0)

    # Engagement: the trained policy guides the missile.
    sim = BatchSim(cfg, init)
    while not sim.done[0]:
        f = sim.features()
        s = sim.s[0]
        add(t_approach + sim.t[0], "Engage", 1, to_3d(s[XM], s[YM]), direction(s[GM]),
            to_3d(s[XT], s[YT]), direction(s[GT]), s[AM] / G, f["a_t"][0] / G)
        sim.step(policy(f))
    a_t_end = sim.features()["a_t"][0] / G
    s = sim.s[0]
    xm, ym, xt, yt = sim.cpa[0]
    add(t_approach + sim.t[0], "End", 1, to_3d(xm, ym), direction(s[GM]),
        to_3d(xt, yt), direction(s[GT]), s[AM] / G, a_t_end)

    miss = float(sim.miss[0])
    summary = {
        "lp_m": lp.tolist(), "gip_m": gip.tolist(), "maneuver": maneuver, "seed": seed,
        "engagement_start_range_m": r0, "approach_duration_s": t_approach,
        "engagement_duration_s": float(sim.t[0]), "miss_distance_m": miss,
        "hit": bool(miss < cfg.hit_radius), "hit_radius_m": cfg.hit_radius,
        "missile_speed_mps": cfg.v_m, "target_speed_mps": cfg.v_t,
        "missile_accel_limit_g": cfg.a_max_g, "guidance_lag_s": cfg.tau,
        "sample_period_s": step,
    }
    return rows, summary


def write(rows, summary, csv_path: Path, policy_name: str):
    """Write the Unreal DataTable CSV (centimetres, degrees) and a JSON summary beside it."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(FIELDS)
        for i, r in enumerate(rows):
            m_yaw, m_pitch = yaw_pitch(r["dm"])
            t_yaw, t_pitch = yaw_pitch(r["dt"])
            pm, pt = r["pm"] * M_TO_CM, r["pt"] * M_TO_CM
            writer.writerow([f"{i:05d}", f"{r['time']:.4f}", r["phase"], r["active"],
                             f"{pm[0]:.2f}", f"{pm[1]:.2f}", f"{pm[2]:.2f}", f"{m_yaw:.4f}", f"{m_pitch:.4f}",
                             f"{pt[0]:.2f}", f"{pt[1]:.2f}", f"{pt[2]:.2f}", f"{t_yaw:.4f}", f"{t_pitch:.4f}",
                             f"{r['a_m']:.4f}", f"{r['a_t']:.4f}", f"{r['range'] * M_TO_CM:.2f}"])
    summary = {"policy": policy_name, "rows": len(rows), "units": "CSV positions in cm, angles in degrees, "
               "accelerations in g; this file in metres and seconds", **summary}
    with open(csv_path.with_suffix(".json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary
