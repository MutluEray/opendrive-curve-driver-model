"""DR2 step 3b — simulate the geometry grid and draw the behaviour heatmaps.

Grid (fixed in the plan): R in {60,100,150,250,400,600,800} m x A/R in {0, 0.35, 0.7}
x lane width in {2.75, 3.25, 3.75} m x direction {left, right} = 126 roads, arc deflection 45 deg,
300 m straight approach/exit. Each road: 100 virtual drivers x 3 noise levels (S0 = 0.15/0.20/0.25 m).
Gains and noise come from step3_out/model_params.json (dr2_step3_tune.py).

The SPEED MODEL IS STILL THE PLACEHOLDER (M2, a0 ~ lognormal(2.0, 0.25), b = 0.02): these are
pre-calibration behaviour checks. After step 4 the grid is rerun with the calibrated speed model.

Outputs (step3_out/):
  roads/*.xodr + roads/*_playback.xosc   (one median-driver run per road at S0 = 0.20, for esmini)
  grid_results.csv                       one row per road x S0
  fig_step3_heatmaps.png, fig_step3_clothoid_direction.png

Usage:  python3 dr2_step3_grid.py
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dr2_geometry import make_road, write_playback_xosc
from dr2_driver import LatParams, LonParams, SimConfig, simulate, metrics, ensemble_lat_sd

OUT = "step3_out"
RADII = [60, 100, 150, 250, 400, 600, 800]
AR = [0.0, 0.35, 0.7]
WIDTHS = [2.75, 3.25, 3.75]
DIRS = [+1, -1]
N_DRV = 100
CAL = False


def main():
    t0 = time.time()
    P = json.load(open(os.path.join(OUT, "model_params.json")))
    lat = LatParams(**P["lat"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrated", action="store_true", help="use step4_out/lon_calibrated.json")
    args = ap.parse_args()
    global CAL
    CAL = args.calibrated
    if CAL:
        c = json.load(open("step4_out/lon_calibrated.json"))
        lon = LonParams(family=c["family"], a0_median=c["a0_median"], a0_logsd=c["a0_logsd"], b=c["b"], v_des=c["v_des"])
        print("calibrated speed model:", c)
    else:
        lon = LonParams()
    cfg = SimConfig()
    s0s = sorted(P["noise"].keys(), key=float)
    sig = np.repeat([P["noise"][k]["sigma"] for k in s0s], N_DRV)
    rng = np.random.default_rng(7)
    a0_base = lon.a0_median * np.exp(lon.a0_logsd * rng.standard_normal(N_DRV))
    a0 = np.tile(a0_base, len(s0s))                    # same drivers at each noise level
    gains = dict(k_f=np.full(len(a0), lat.k_f), k_n=np.full(len(a0), lat.k_n),
                 k_I=np.full(len(a0), lat.k_I), sigma=sig)
    med = int(np.argmin(np.abs(a0_base - np.median(a0_base))))
    rd = os.path.join(OUT, "roads")
    rows = []
    n_roads = len(RADII) * len(AR) * len(WIDTHS) * len(DIRS)
    k = 0
    for R in RADII:
        for ar in AR:
            for w in WIDTHS:
                for d in DIRS:
                    road = make_road(R, ar, 45.0, w, d, rd)
                    rec = simulate(road, lat, lon, cfg, a0=a0, gains=gains, record=True)
                    m = metrics(road, rec, cfg.dt)
                    # esmini playback: median driver at S0 = 0.20
                    j = s0s.index("0.2") * N_DRV + med if "0.2" in s0s else med
                    ok = ~np.isnan(rec["X"][:, j])
                    write_playback_xosc(road, rec["t"][ok, j], rec["X"][ok, j], rec["Y"][ok, j], rec["H"][ok, j],
                                        os.path.join(rd, road.name + "_playback.xosc"))
                    for i, s0 in enumerate(s0s):
                        sl = slice(i * N_DRV, (i + 1) * N_DRV)
                        rows.append(dict(
                            road=road.name, R=R, A_over_R=ar, lane_width=w, direction="left" if d > 0 else "right",
                            S0=float(s0), lat_sd_between_arc=ensemble_lat_sd(road, rec, range(sl.start, sl.stop)),
                            out_share_arc=np.nanmean(m["out_share_arc"][sl]),
                            sdlp_arc=np.nanmean(m["sdlp_arc"][sl]),
                            cut_arc=np.nanmean(m["cut_arc"][sl]),
                            tlc_p5_arc=np.nanmedian(m["tlc_p5_arc"][sl]),
                            tlc_below1_arc=np.nanmean(m["tlc_below1_arc"][sl]),
                            steer_rate_deg_s=np.degrees(np.nanmean(m["rms_steer_rate_arc"][sl])),
                            touch_rate=np.mean(m["boundary_touch"][sl]),
                            v85_min_kmh=3.6 * np.nanpercentile(m["v_min_curve"][sl], 85),
                            v_start_kmh=3.6 * np.nanmean(m["v_curve_start"][sl])))
                    k += 1
                    if k % 14 == 0:
                        print(f"  {k}/{n_roads} roads ({time.time()-t0:.0f} s)")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "grid_results_calibrated.csv" if CAL else "grid_results.csv"), index=False)
    print(f"wrote {'grid_results_calibrated.csv' if CAL else 'grid_results.csv'} ({time.time()-t0:.0f} s)")
    plot(df)


def plot(df):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    sub = df[(df.S0 == 0.2) & (df.A_over_R == 0.35)].groupby(["R", "lane_width"]).mean(numeric_only=True).reset_index()
    panels = [("lat_sd_between_arc", "Between-driver lateral SD on arc (m)", "viridis"), ("tlc_p5_arc", "TLC, 5th percentile (s)", "viridis_r"),
              ("steer_rate_deg_s", "RMS steering rate (deg/s)", "viridis"), ("cut_arc", "Mean offset to inside (m)", "viridis"),
              ("out_share_arc", "Time share beyond lane margin", "viridis"), ("v85_min_kmh", "V85 of minimum speed (km/h)", "viridis")]
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.6), constrained_layout=True)
    for ax, (col, lab, cm) in zip(axs.flat, panels):
        Z = sub.pivot(index="lane_width", columns="R", values=col)
        im = ax.imshow(Z.values, aspect="auto", origin="lower", cmap=cm)
        ax.set_xticks(range(len(Z.columns)), [str(c) for c in Z.columns])
        ax.set_yticks(range(len(Z.index)), [f"{v:.2f}" for v in Z.index])
        ax.set_xlabel("Radius (m)"); ax.set_ylabel("Lane width (m)")
        for (yy, xx), val in np.ndenumerate(Z.values):
            ax.text(xx, yy, f"{val:.2f}" if abs(val) < 10 else f"{val:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if im.norm(val) < 0.5 else "black")
        fig.colorbar(im, ax=ax, shrink=0.85).set_label(lab)
    fig.suptitle("Model behaviour across curve geometry (A/R = 0.35, straight-road SDLP 0.20 m, left/right averaged)\n"
                 + ("Speed model calibrated on Dutch freeway curves (superelevation 0 on these roads)" if CAL
                    else "Speed model not yet calibrated (placeholder parameters)"), fontsize=9)
    fig.savefig(os.path.join(OUT, "fig_step3_heatmaps" + ("_calibrated" if CAL else "") + ".png"), dpi=200)

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    s2 = df[(df.S0 == 0.2) & (df.lane_width == 3.25)]
    for ax, col, lab in zip(axs, ["lat_sd_between_arc", "cut_arc", "tlc_p5_arc"],
                            ["Between-driver lateral SD on arc (m)", "Mean offset to inside (m)", "TLC, 5th percentile (s)"]):
        for ar, c in zip(AR, ["#1b9e77", "#d95f02", "#7570b3"]):
            for dname, ls in (("left", "-"), ("right", "--")):
                q = s2[(s2.A_over_R == ar) & (s2.direction == dname)].sort_values("R")
                ax.plot(q.R, q[col], ls, color=c, marker="o", ms=3, label=f"A/R {ar:.2f}, {dname}")
        ax.set_xscale("log"); ax.set_xticks(RADII, [str(r) for r in RADII]); ax.minorticks_off()
        ax.set_xlabel("Radius (m)"); ax.set_ylabel(lab)
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Clothoid length and curve direction (lane 3.25 m, straight-road SDLP 0.20 m; speed model "
                 + ("calibrated)" if CAL else "uncalibrated)"), fontsize=9)
    fig.savefig(os.path.join(OUT, "fig_step3_clothoid_direction" + ("_calibrated" if CAL else "") + ".png"), dpi=200)
    print("wrote figures")


if __name__ == "__main__":
    main()
