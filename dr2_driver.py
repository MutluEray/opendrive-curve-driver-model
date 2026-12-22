"""DR2 — driver–vehicle model, vectorised over N virtual drivers on one road.

Lateral: two-point visual steering (form of Salvucci & Gray 2004):
    d(delta)/dt = k_f * d(theta_far)/dt + k_n * d(theta_near)/dt + k_I * theta_near + eta
  near point = lane centre D_n ahead; far point = tangent point of the inner lane edge within the
  preview window, else the lane-centre point T_f seconds ahead; theta_far is low-pass filtered
  (tau_far) so the switch between the two far points does not kick the steering.
  eta = Ornstein-Uhlenbeck noise on steering rate (sigma, tau_noise).
Longitudinal: curve speed from a lateral-acceleration limit a_lim(v) (+ g*superelevation),
  anticipated by a backward pass with comfortable deceleration a_dec, tracked by a P controller.
Vehicle: kinematic bicycle in lane (Frenet) coordinates relative to the lane centre.
"""
from dataclasses import dataclass, field

import numpy as np

G = 9.81
CAR_HALF_WIDTH = 0.9


@dataclass
class LatParams:
    k_f: float = 1.0
    k_n: float = 1.0
    k_I: float = 1.0
    D_n: float = 6.2        # near-point distance (m); design choice
    T_f: float = 2.0        # far-point preview time when no tangent point (s); design choice
    T_tp: float = 4.0       # max preview for tangent-point search (s)
    tau_far: float = 0.3    # low-pass on far angle (s)
    sigma: float = 0.0      # steering-rate noise SD (rad/s)
    tau_noise: float = 0.5  # noise correlation time (s)


@dataclass
class LonParams:
    family: str = "M2"      # M1 constant, M2 a0 - b v, M3 a0 - b v^2
    a0_median: float = 2.0  # PLACEHOLDER until step-4 calibration (m/s^2)
    a0_logsd: float = 0.25  # PLACEHOLDER
    b: float = 0.02         # PLACEHOLDER (1/s for M2, 1/m for M3)
    v_des: float = 33.3     # desired speed on straights (m/s), 120 km/h
    a_dec: float = 1.5      # anticipatory deceleration (m/s^2)
    a_acc: float = 1.0      # max acceleration (m/s^2)
    K_v: float = 1.0        # speed-tracking gain (1/s)


@dataclass
class SimConfig:
    dt: float = 0.05
    wheelbase: float = 2.8
    max_steer: float = 0.5
    max_steer_rate: float = 0.5
    seed: int = 0


def curve_speed(kabs, a0, fam, b, e=0.0, v_des=33.3):
    """Speed at which a_lim(v) + g*e equals v^2*|k|; vectorised. kabs: (P,), a0: (N,1)."""
    k = np.maximum(kabs, 1e-9)[None, :]
    a = a0 + G * e
    if fam == "M1":
        v = np.sqrt(a / k)
    elif fam == "M2":
        v = (-b + np.sqrt(b * b + 4 * k * a)) / (2 * k)
    elif fam == "M3":
        v = np.sqrt(a / (k + b))
    else:
        raise ValueError(fam)
    return np.minimum(v, v_des)


def target_speed_profile(road, a0, lon):
    """Backward pass: v_t[i] = min(v_curve[i], sqrt(v_t[i+1]^2 + 2 a_dec ds)). Returns (N, P)."""
    vc = curve_speed(np.abs(road.kc), a0[:, None], lon.family, lon.b, road.superelevation, lon.v_des)
    ds = road.s[1] - road.s[0]
    vt = vc.copy()
    for i in range(vt.shape[1] - 2, -1, -1):
        vt[:, i] = np.minimum(vt[:, i], np.sqrt(vt[:, i + 1] ** 2 + 2 * lon.a_dec * ds))
    return vt


def simulate(road, lat, lon, cfg, n_drivers=None, a0=None, gains=None, record=False):
    """Simulate N drivers. a0: (N,) per-driver limits (sampled if None).
    gains: optional dict of (N,) arrays for k_f, k_n, k_I (used for gain tuning)."""
    rng = np.random.default_rng(cfg.seed)
    if a0 is None:
        a0 = lon.a0_median * np.exp(lon.a0_logsd * rng.standard_normal(n_drivers))
    N = len(a0)
    kf = np.full(N, lat.k_f) if gains is None else gains["k_f"]
    kn = np.full(N, lat.k_n) if gains is None else gains["k_n"]
    kI = np.full(N, lat.k_I) if gains is None else gains["k_I"]
    sig = np.full(N, lat.sigma) if (gains is None or "sigma" not in gains) else gains["sigma"]
    vt_prof = target_speed_profile(road, a0, lon)
    s_arr, ds = road.s, road.s[1] - road.s[0]
    P = len(s_arr)
    s_end = s_arr[-1] - 250.0
    nwin = int(200 / ds)
    rows = np.arange(N)

    s = np.zeros(N); d = np.zeros(N); psi = np.zeros(N)
    v = vt_prof[:, 0].copy(); delta = np.zeros(N); eta = np.zeros(N)

    def interp_idx(sq):
        return np.clip(np.round(sq / ds).astype(int), 0, P - 1)

    def lerp(arr, sq):
        """Linear interpolation along the road (nearest-sample lookup caused speed-dependent aliasing)."""
        u = np.clip(sq / ds, 0, P - 1.000001)
        i = np.floor(u).astype(int); f = u - i
        return arr[i] * (1 - f) + arr[i + 1] * f

    def angles(s, d, psi, v):
        hc = lerp(road.h, s)
        X = lerp(road.xc, s) - d * np.sin(hc); Y = lerp(road.yc, s) + d * np.cos(hc); H = hc + psi
        cH, sH = np.cos(H), np.sin(H)
        def bearing(px, py):
            rx, ry = px - X[:, None] if px.ndim == 2 else px - X, py - Y[:, None] if py.ndim == 2 else py - Y
            if px.ndim == 2:
                lx = rx * cH[:, None] + ry * sH[:, None]; ly = -rx * sH[:, None] + ry * cH[:, None]
            else:
                lx = rx * cH + ry * sH; ly = -rx * sH + ry * cH
            return np.arctan2(ly, lx)
        sn = s + lat.D_n
        th_n = bearing(lerp(road.xc, sn), lerp(road.yc, sn))
        # tangent point on the inner edge
        j0 = interp_idx(s + lat.D_n + 2.0)
        idx = np.clip(j0[:, None] + np.arange(nwin)[None, :], 0, P - 1)
        b = bearing(road.x_in[idx], road.y_in[idx]) * road.direction
        reach = (np.arange(nwin)[None, :] * ds) <= (np.maximum(v * lat.T_tp, 20.0)[:, None])
        # seen from the car, the tangent point is the inner-edge point with the SMALLEST angle toward the
        # curve: nearer edge points lie further to the inside, points beyond it lie further round the curve
        b = np.where(reach, b, np.inf)
        jm = np.argmin(b, axis=1)
        last = reach.sum(axis=1) - 1
        has_tp = (jm > 2) & (jm < last - 2)
        # refine the minimum between samples (parabola through the three neighbouring bearings)
        jc = np.clip(jm, 1, nwin - 2)
        bl, b0, br = b[rows, jc - 1], b[rows, jc], b[rows, jc + 1]
        den = bl - 2 * b0 + br
        with np.errstate(invalid="ignore", divide="ignore"):
            th_tp = np.where(np.isfinite(den) & (den > 1e-12), b0 - (br - bl) ** 2 / (8 * den), b0) * road.direction
        sf = s + np.maximum(v * lat.T_f, 10.0)
        th_fb = bearing(lerp(road.xc, sf), lerp(road.yc, sf))
        th_f = np.where(has_tp, th_tp, th_fb)
        return th_n, th_f, X, Y, H, has_tp

    th_n, th_f_raw, *_ = angles(s, d, psi, v)
    th_f = th_f_raw.copy()
    dt = cfg.dt
    max_steps = int(1.5 * s_end / max(np.min(v), 5.0) / dt) + 10
    keep = dict(t=[], s=[], d=[], psi=[], v=[], delta=[], ddelta=[], X=[], Y=[], H=[], tp=[])
    alive = np.ones(N, bool)
    for n in range(max_steps):
        th_n_new, th_f_raw, X, Y, H, has_tp = angles(s, d, psi, v)
        th_f_new = th_f + dt / lat.tau_far * (th_f_raw - th_f)
        eta += -eta / lat.tau_noise * dt + sig * np.sqrt(2 * dt / lat.tau_noise) * rng.standard_normal(N)
        ddelta = (kf * (th_f_new - th_f) + kn * (th_n_new - th_n)) / dt + kI * th_n_new + eta
        ddelta = np.clip(ddelta, -cfg.max_steer_rate, cfg.max_steer_rate)
        th_n, th_f = th_n_new, th_f_new
        delta = np.clip(delta + ddelta * dt, -cfg.max_steer, cfg.max_steer)
        kc = lerp(road.kc, s)
        u = np.clip(s / ds, 0, P - 1.000001); i = np.floor(u).astype(int); f = u - i
        vt = vt_prof[rows, i] * (1 - f) + vt_prof[rows, i + 1] * f
        acc = np.clip(lon.K_v * (vt - v), -3.0, lon.a_acc)
        sdot = v * np.cos(psi) / (1 - d * kc)
        if record:
            for key, val in (("t", np.full(N, n * dt)), ("s", s), ("d", d), ("psi", psi), ("v", v),
                             ("delta", delta), ("ddelta", ddelta), ("X", X), ("Y", Y), ("H", H), ("tp", has_tp)):
                keep[key].append(np.where(alive, val, np.nan) if val.dtype.kind == "f" else val.copy())
        s = s + sdot * dt * alive
        d = d + v * np.sin(psi) * dt * alive
        psi = psi + (v * np.tan(delta) / cfg.wheelbase - kc * sdot) * dt * alive
        v = np.maximum(v + acc * dt * alive, 1.0)
        alive &= s < s_end
        if not alive.any():
            break
    out = {k: np.array(vv) for k, vv in keep.items()} if record else {}
    out["a0"] = a0
    return out


def metrics(road, rec, dt):
    """Per-driver metrics on the constant-radius arc (and speeds around the curve)."""
    s, d, v, dd = rec["s"], rec["d"], rec["v"], rec["ddelta"]
    w = road.lane_width
    on_arc = (s >= road.arc_s0) & (s <= road.arc_s1)
    on_curve = (s >= road.curve_s0) & (s <= road.curve_s1)
    margin = w / 2 - CAR_HALF_WIDTH
    ddot = np.gradient(d, dt, axis=0)
    dist = np.where(ddot > 0, margin - d, margin + d)
    with np.errstate(divide="ignore", invalid="ignore"):
        tlc = np.where(np.abs(ddot) > 1e-3, np.maximum(dist, 0) / np.abs(ddot), np.inf)
    res = {}
    with np.errstate(all="ignore"):
        dm = np.where(on_arc, d, np.nan)
        res["sdlp_arc"] = np.nanstd(dm, axis=0)
        res["cut_arc"] = np.nanmean(dm, axis=0) * road.direction  # + = toward the inside
        res["rms_steer_rate_arc"] = np.sqrt(np.nanmean(np.where(on_arc, dd, np.nan) ** 2, axis=0))
        tl = np.where(on_arc, tlc, np.nan)
        res["tlc_p5_arc"] = np.nanpercentile(np.where(np.isinf(tl), 1e3, tl), 5, axis=0)
        res["tlc_below1_arc"] = np.nanmean(np.where(on_arc, tlc < 1.0, np.nan), axis=0)
        res["v_min_curve"] = np.nanmin(np.where(on_curve, v, np.nan), axis=0)
        i0 = np.nanargmin(np.abs(np.where(np.isnan(s), np.inf, s) - road.curve_s0), axis=0)
        res["v_curve_start"] = v[i0, np.arange(v.shape[1])]
        res["boundary_touch"] = np.nanmax(np.abs(d) - margin, axis=0) > 0
        res["out_share_arc"] = np.nanmean(np.where(on_arc, np.abs(d) > margin, np.nan), axis=0)
        res["max_abs_d"] = np.nanmax(np.abs(d), axis=0)
    return res


def ensemble_lat_sd(road, rec, cols, n_pts=60):
    """Between-driver SD of lateral position at common road positions on the arc (m), averaged
    over the arc. Independent of how long the arc lasts, unlike a within-run SD."""
    s_grid = np.linspace(road.arc_s0, road.arc_s1, n_pts)
    prof = []
    for j in cols:
        s, d = rec["s"][:, j], rec["d"][:, j]
        ok = ~np.isnan(s)
        prof.append(np.interp(s_grid, s[ok], d[ok]))
    return float(np.mean(np.std(np.array(prof), axis=0)))
