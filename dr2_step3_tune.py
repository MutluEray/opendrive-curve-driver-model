"""DR2 step 3a — freeze steering gains and noise level, using synthetic roads only (no real data).

Rule (revised 2026-12-21 before any real-data step, after noise-free tuning gave gains that drift
under noise):
1. For every gain combination k_f, k_n, k_I in {0.3, 1, 3, 10}^3 (64), find by bisection the
   steering-noise sigma that gives straight-road SDLP = 0.20 m (2-km straight, 12 drivers each).
   Combinations that cannot reach 0.20 m stably (sigma bracket fails) are dropped.
2. Drive the tuning roads (R = 300 m, A/R = 0.35, lane 3.5 m, left + right; not in the analysis
   grid) with that sigma, 12 drivers per combination.
   Pass: boundary-touch rate <= 5 % and |mean offset on arc| < 0.3 m in both directions.
   Pick: lowest (mean arc SDLP + 0.1 * RMS steering rate), i.e. best curve lane keeping for the same
   straight-road variability. If none passes -> stop and report.
3. For the chosen gains, bisect sigma for S0 in {0.15, 0.20, 0.25} m.
Writes step3_out/model_params.json.

Usage:  python3 dr2_step3_tune.py
"""
import itertools
import json
import os
import time

import numpy as np

from dr2_geometry import make_road
from dr2_driver import LatParams, LonParams, SimConfig, simulate, metrics

OUT = "step3_out"
GRID = [0.3, 1.0, 3.0, 10.0]
S0S = [0.15, 0.20, 0.25]
REP = 12


def sdlp_straight(road, lat, lon, cfg, gains):
    rec = simulate(road, lat, lon, cfg, a0=np.full(len(gains["k_f"]), lon.a0_median), gains=gains, record=True)
    dd = np.where(rec["s"] > 200, rec["d"], np.nan)
    sd = np.nanstd(dd, axis=0)
    return np.where(np.isfinite(sd), sd, 99.0)


def bisect_sigma(road, lat, lon, cfg, kf, kn, kI, target, iters=10):
    """Per-combination bisection on log(sigma); kf.. arrays of length C. Returns sigma (C,), ok (C,)."""
    C = len(kf)
    lo, hi = np.full(C, 1e-4), np.full(C, 0.3)
    rep = lambda a: np.repeat(a, REP)
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        g = dict(k_f=rep(kf), k_n=rep(kn), k_I=rep(kI), sigma=rep(mid))
        sd = sdlp_straight(road, lat, lon, cfg, g).reshape(C, REP).mean(axis=1)
        lo = np.where(sd < target, mid, lo); hi = np.where(sd >= target, mid, hi)
    sig = np.sqrt(lo * hi)
    g = dict(k_f=rep(kf), k_n=rep(kn), k_I=rep(kI), sigma=rep(sig))
    sd = sdlp_straight(road, lat, lon, cfg, g).reshape(C, REP).mean(axis=1)
    return sig, sd, np.abs(sd - target) / target < 0.10


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    lat, lon, cfg = LatParams(), LonParams(), SimConfig()
    rd = os.path.join(OUT, "tuning_roads")
    straight = make_road(1e6, 0.0, 0.001, 3.5, +1, rd, name="straight_2km", L_tan=1100.0)
    combos = np.array(list(itertools.product(GRID, GRID, GRID)))
    kf, kn, kI = combos.T
    sig, sd, reach = bisect_sigma(straight, lat, lon, cfg, kf, kn, kI, 0.20)
    print(f"combos reaching straight SDLP 0.20 m: {reach.sum()}/{len(combos)} ({time.time()-t0:.0f} s)")

    ok = reach.copy()
    score = np.zeros(len(combos)); cut = {}
    rep = lambda a: np.repeat(a, REP)
    for direction in (+1, -1):
        road = make_road(300.0, 0.35, 45.0, 3.5, direction, rd, name=f"tuning_R300_{'L' if direction > 0 else 'R'}")
        g = dict(k_f=rep(kf), k_n=rep(kn), k_I=rep(kI), sigma=rep(sig))
        rec = simulate(road, lat, lon, cfg, a0=np.full(len(g["k_f"]), lon.a0_median), gains=g, record=True)
        m = metrics(road, rec, cfg.dt)
        C = len(combos)
        touch = m["boundary_touch"].reshape(C, REP).mean(axis=1)
        c = np.nanmean(m["cut_arc"].reshape(C, REP), axis=1)
        sdl = np.nanmean(m["sdlp_arc"].reshape(C, REP), axis=1)
        rr = np.nanmean(m["rms_steer_rate_arc"].reshape(C, REP), axis=1)
        ok &= (touch <= 0.05) & (np.abs(c) < 0.3) & np.isfinite(sdl)
        score += np.nan_to_num(sdl, nan=99) + 0.1 * np.nan_to_num(rr, nan=99)
        cut[direction] = c
    print(f"combos passing curves: {ok.sum()}/{len(combos)} ({time.time()-t0:.0f} s)")
    if not ok.any():
        raise SystemExit("No gain combination passes -> report to Claude (grid is not widened silently).")
    order = np.flatnonzero(ok)[np.argsort(score[ok])]
    for j in order[:5]:
        print(f"  k_f={kf[j]:4.1f} k_n={kn[j]:4.1f} k_I={kI[j]:4.1f} sigma={sig[j]:.4f}  score={score[j]:.3f}  "
              f"cut L/R={cut[1][j]:+.2f}/{cut[-1][j]:+.2f} m")
    b = order[0]
    lat.k_f, lat.k_n, lat.k_I = float(kf[b]), float(kn[b]), float(kI[b])
    best_on_edge = any(v in (GRID[0], GRID[-1]) for v in (lat.k_f, lat.k_n, lat.k_I))
    noise = {}
    for S0 in S0S:
        s1, sd1, ok1 = bisect_sigma(straight, lat, lon, cfg, kf[b:b+1], kn[b:b+1], kI[b:b+1], S0)
        noise[str(S0)] = dict(sigma=float(s1[0]), sdlp=float(sd1[0]), accepted=bool(ok1[0]))
        print(f"S0={S0:.2f}: sigma={s1[0]:.4f} rad/s -> straight SDLP {sd1[0]:.3f} m {'OK' if ok1[0] else 'OFF'}")
    params = dict(lat={k: getattr(lat, k) for k in ("k_f", "k_n", "k_I", "D_n", "T_f", "T_tp", "tau_far", "tau_noise")},
                  noise=noise, best_gain_on_grid_edge=best_on_edge, lon_placeholder=lon.__dict__, cfg=cfg.__dict__,
                  note="gains chosen on synthetic tuning roads only; lon params are placeholders until step 4")
    json.dump(params, open(os.path.join(OUT, "model_params.json"), "w"), indent=2)
    print(f"best gain on grid edge: {best_on_edge}")
    print(f"wrote {OUT}/model_params.json ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()
