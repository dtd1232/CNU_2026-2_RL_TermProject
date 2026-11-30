"""3D point-mass engagement in which a policy trained in the plane is applied
to two perpendicular channels of the missile.

The policies are not retrained. Each guidance step the same planar policy is
called twice, once per channel, and the two commands are combined into one
acceleration vector perpendicular to the missile velocity.

Per-channel inputs. With (u, e_y, e_z) a right-handed frame on the missile
velocity direction u (e_y horizontal, e_z = u x e_y), and
Omega = (r x v) / |r|^2 the LOS rotation vector:
    yaw channel:    lam_dot_y =  Omega . e_z   -> acceleration along e_y
    pitch channel:  lam_dot_z = -Omega . e_y   -> acceleration along e_z
In a planar engagement the yaw channel reduces exactly to the 2D simulator
and the pitch channel is zero.

The commanded acceleration vector is limited in magnitude to a_max, so the
missile has the same total capability as in 2D. There is no gravity.
"""
import numpy as np

G = 9.80665
UP = np.array([0.0, 0.0, 1.0])
KINDS = ("straight", "constant", "bangbang", "spiral")


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def lateral_axes(u):
    """Two unit vectors perpendicular to direction u: e_y horizontal, e_z = u x e_y."""
    ey = np.cross(UP, u)
    bad = np.linalg.norm(ey, axis=-1) < 1e-9
    ey[bad] = np.array([0.0, 1.0, 0.0])
    ey = unit(ey)
    return ey, np.cross(u, ey)


def sample(rng, n, cfg, kind, planar=False):
    """Draw n engagements. The missile launches from the origin (GIP)."""
    r0 = rng.uniform(8000.0, 12000.0, n)
    elev = np.zeros(n) if planar else np.radians(rng.uniform(5.0, 20.0, n))
    pt = r0[:, None] * np.stack([np.cos(elev), np.zeros(n), np.sin(elev)], axis=1)
    los = unit(pt)

    def tilt(direction, max_deg):
        """Rotate each direction by up to max_deg toward a random perpendicular."""
        ey, ez = lateral_axes(direction)
        roll = np.zeros(n) if planar else rng.uniform(0, 2 * np.pi, n)
        ang = np.radians(rng.uniform(-max_deg, max_deg, n))
        perp = np.cos(roll)[:, None] * ey + np.sin(roll)[:, None] * ez
        return unit(np.cos(ang)[:, None] * direction + np.sin(ang)[:, None] * perp)

    ut = tilt(-los, 30.0)                     # target heads roughly for the launch point
    # Collision course against a non-maneuvering target, then an aiming error.
    b = dot(ut, los) * cfg.v_t
    c = -b + np.sqrt(b * b - cfg.v_t ** 2 + cfg.v_m ** 2)
    um = tilt(unit(cfg.v_t * ut + c[:, None] * los), 10.0)

    k = KINDS.index(kind)
    return {
        "pt": pt, "ut": ut, "um": um, "kind": np.full(n, k),
        "roll": np.zeros(n) if planar else rng.uniform(0, 2 * np.pi, n),
        "sign": rng.choice([-1.0, 1.0], (n, 2)),
        "t_start": rng.uniform(0.0, 3.0, n),
        "t_sw": rng.uniform(0.0, 3.0, (n, 2)) + rng.uniform(1.5, 4.0, (n, 2)),
        "t_sw2": rng.uniform(1.5, 4.0, (n, 2)),
        "omega": 2 * np.pi / rng.uniform(2.0, 5.0, n),
        "phase": rng.uniform(0, 2 * np.pi, n),
    }


class Sim3D:
    def __init__(self, cfg, init):
        self.cfg, self.init = cfg, init
        n = len(init["pt"])
        self.n = n
        self.pm = np.zeros((n, 3))
        self.um = init["um"].copy()
        self.am = np.zeros((n, 3))
        self.pt = init["pt"].copy()
        self.ut = init["ut"].copy()
        self.t = np.zeros(n)
        self.done = np.zeros(n, dtype=bool)
        self.miss = np.full(n, np.nan)
        self.cpa = np.full((n, 6), np.nan)
        self.effort = np.zeros(n)

    def target_accel(self, t, ut):
        i, n_t = self.init, self.cfg.n_t
        b1, b2 = lateral_axes(ut)
        started = (t >= i["t_start"]).astype(float)
        cr, sr = np.cos(i["roll"]), np.sin(i["roll"])
        constant = started[:, None] * (cr[:, None] * b1 + sr[:, None] * b2)
        flips = (1 - 2 * (t[:, None] >= i["t_sw"])) * (1 - 2 * (t[:, None] >= i["t_sw"] + i["t_sw2"]))
        s = i["sign"] * flips * started[:, None]
        bang = (s[:, :1] * b1 + s[:, 1:] * b2) / np.sqrt(2.0)
        ang = i["omega"] * t + i["phase"]
        spiral = started[:, None] * (np.cos(ang)[:, None] * b1 + np.sin(ang)[:, None] * b2)
        kind = i["kind"][:, None]
        shape = np.where(kind == 1, constant, np.where(kind == 2, bang, np.where(kind == 3, spiral, 0.0)))
        return n_t * shape

    def features(self):
        cfg = self.cfg
        r = self.pt - self.pm
        v = cfg.v_t * self.ut - cfg.v_m * self.um
        rng_ = np.maximum(np.linalg.norm(r, axis=1), 1e-6)
        omega = np.cross(r, v) / (rng_ ** 2)[:, None]
        ey, ez = lateral_axes(self.um)
        return {"r": rng_, "v_c": -dot(r, v) / rng_, "lam_dot_y": dot(omega, ez),
                "lam_dot_z": -dot(omega, ey), "ey": ey, "ez": ez}

    def _deriv(self, y, a_cmd, t):
        cfg = self.cfg
        pm, um, am, pt, ut = y
        um, ut = unit(um), unit(ut)
        a_perp = am - dot(am, um)[:, None] * um
        d_am = (a_cmd - am) / cfg.tau if cfg.tau > 0 else np.zeros_like(am)
        return (cfg.v_m * um, a_perp / cfg.v_m, d_am, cfg.v_t * ut, self.target_accel(t, ut) / cfg.v_t)

    def step(self, u_y, u_z):
        cfg, dt = self.cfg, self.cfg.dt
        f = self.features()
        vec = u_y[:, None] * f["ey"] + u_z[:, None] * f["ez"]
        norm = np.linalg.norm(vec, axis=1, keepdims=True)
        a_cmd = cfg.a_max * vec / np.maximum(norm, 1.0)
        if cfg.tau <= 0:
            self.am = np.where(self.done[:, None], self.am, a_cmd)
        for _ in range(cfg.substeps):
            active = ~self.done
            if not active.any():
                break
            r = self.pt - self.pm
            v = cfg.v_t * self.ut - cfg.v_m * self.um
            t_star = -dot(r, v) / np.maximum(dot(v, v), 1e-12)
            passing = active & (t_star <= dt)
            if passing.any():
                tc = np.clip(t_star, 0.0, dt)[:, None]
                self.miss[passing] = np.linalg.norm(r + v * tc, axis=1)[passing]
                self.cpa[passing] = np.hstack([self.pm + cfg.v_m * self.um * tc,
                                               self.pt + cfg.v_t * self.ut * tc])[passing]
                self.t[passing] += tc[passing, 0]
                self.done |= passing
                active = ~self.done
            y = (self.pm, self.um, self.am, self.pt, self.ut)
            k1 = self._deriv(y, a_cmd, self.t)
            k2 = self._deriv(tuple(a + 0.5 * dt * b for a, b in zip(y, k1)), a_cmd, self.t + 0.5 * dt)
            k3 = self._deriv(tuple(a + 0.5 * dt * b for a, b in zip(y, k2)), a_cmd, self.t + 0.5 * dt)
            k4 = self._deriv(tuple(a + dt * b for a, b in zip(y, k3)), a_cmd, self.t + dt)
            new = [a + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(y, k1, k2, k3, k4)]
            new[1], new[4] = unit(new[1]), unit(new[4])
            m = active[:, None]
            self.effort += np.where(active, dot(self.am, self.am) * dt, 0.0)
            self.pm, self.um, self.am, self.pt, self.ut = (np.where(m, b, a) for a, b in zip(y, new))
            self.t += np.where(active, dt, 0.0)
            late = ~self.done & (self.t >= cfg.t_max - 1e-9)
            if late.any():
                self.miss[late] = np.linalg.norm(self.pt - self.pm, axis=1)[late]
                self.cpa[late] = np.hstack([self.pm, self.pt])[late]
                self.done |= late


def two_channel(policy):
    """Apply a planar policy to both channels: rows 0..n-1 are channel y, n..2n-1 channel z."""
    def act(f):
        n = len(f["r"])
        z = np.zeros(2 * n)
        f2 = {"lam_dot": np.concatenate([f["lam_dot_y"], f["lam_dot_z"]]),
              "v_c": np.tile(f["v_c"], 2), "r": np.tile(f["r"], 2),
              "lam": z, "lead": z, "a_m": z, "gamma_t": z, "a_t": z, "t": z}
        u = np.asarray(policy(f2), dtype=float)
        return u[:n], u[n:]
    return act


def run(cfg, policy, init, record=False):
    sim = Sim3D(cfg, init)
    act = two_channel(policy)
    traj = []
    for _ in range(int(round(cfg.t_max / cfg.dt_guid)) + 1):
        if sim.done.all():
            break
        if record:
            traj.append({"active": ~sim.done, "pm": sim.pm.copy(), "pt": sim.pt.copy(),
                         "am": np.linalg.norm(sim.am, axis=1) / G,
                         "at": np.linalg.norm(sim.target_accel(sim.t, sim.ut), axis=1) / G})
        sim.step(*act(sim.features()))
    out = {"miss": sim.miss, "hit": sim.miss < cfg.hit_radius, "t_final": sim.t, "cpa": sim.cpa,
           "effort": sim.effort}
    if record:
        out["traj"] = {k: np.stack([s[k] for s in traj]) for k in traj[0]}
    return out
