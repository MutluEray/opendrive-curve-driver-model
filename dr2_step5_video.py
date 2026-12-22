"""DR2 step 5 — simulation video (1920x1080, 30 fps, H.264 mp4), rendered locally.

Scenes (25 virtual drivers each, spread evenly over the calibrated speed distribution,
straight-road SDLP 0.20 m, calibrated speed model M3, superelevation 0):
  1. tight curve      R 60 m,  A/R 0.35, lane 3.25 m, left
  2. medium curve     R 250 m, A/R 0.35, lane 3.25 m, right
  3. wide curve       R 800 m, A/R 0.35, lane 3.50 m, left
Each scene shows: overview of the curve with all cars (colour = speed), a chase view that follows
the median driver at true scale in its own frame, lateral position and speed traces growing along
the road, and live numbers. Long scenes play faster than real time (factor shown on screen).
Intro card (3 s) and an end card with the held-out test (5 s; needs step-4 outputs).

Needs: pip install imageio-ffmpeg   (provides an ffmpeg binary; no Homebrew needed)
Usage:
  python3 dr2_step5_video.py               # full video -> dr2_curves_video.mp4 (a few minutes)
  python3 dr2_step5_video.py --preview     # one PNG frame per scene -> video_preview_*.png (seconds)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd
from scipy.stats import norm

from dr2_geometry import make_road
from dr2_driver import LatParams, LonParams, SimConfig, simulate, CAR_HALF_WIDTH

FPS = 30
N_DRV = 25
SCENE_SECONDS = 11.0
GAP_S = 0.6          # drivers are independent (no car following); shown this far apart in time
GAP = int(round(GAP_S / 0.05))
SCENES = [dict(R=60, A=0.35, w=3.25, d=+1, title="Tight curve"),
          dict(R=250, A=0.35, w=3.25, d=-1, title="Medium curve"),
          dict(R=800, A=0.35, w=3.50, d=+1, title="Wide curve")]
INK, MUTED, LINE = "#1f2328", "#5b636d", "#c9ced4"
CMAP = plt.get_cmap("viridis")
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9aa1a9", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def load_model():
    P = json.load(open("step3_out/model_params.json"))
    c = json.load(open("step4_out/lon_calibrated.json"))
    lat = LatParams(**P["lat"])
    lon = LonParams(family=c["family"], a0_median=c["a0_median"], a0_logsd=c["a0_logsd"], b=c["b"], v_des=c["v_des"])
    sigma = P["noise"]["0.2"]["sigma"]
    return lat, lon, sigma


def run_scene(sc, lat, lon, sigma):
    road = make_road(sc["R"], sc["A"], 45.0, sc["w"], sc["d"], "step5_video_roads")
    a0 = lon.a0_median * np.exp(lon.a0_logsd * norm.ppf((np.arange(N_DRV) + 0.5) / N_DRV))
    g = dict(k_f=np.full(N_DRV, lat.k_f), k_n=np.full(N_DRV, lat.k_n), k_I=np.full(N_DRV, lat.k_I),
             sigma=np.full(N_DRV, sigma))
    rec = simulate(road, lat, lon, SimConfig(seed=3), a0=a0, gains=g, record=True)
    med = N_DRV // 2
    s_med = rec["s"][:, med]
    i0 = int(np.nanargmax(s_med >= road.curve_s0 - 150))
    end_ok = s_med >= road.curve_s1 + 40
    i1 = int(np.nanargmax(end_ok)) if end_ok.any() else int(np.sum(~np.isnan(s_med))) - 1
    dt = 0.05
    factor = max(1.0, (i1 - i0) * dt / SCENE_SECONDS)
    # final-scene numbers (shown as the scene builds up)
    on_curve = (rec["s"] >= road.curve_s0) & (rec["s"] <= road.curve_s1)
    vmin = np.nanmin(np.where(on_curve, rec["v"], np.nan), axis=0)
    on_arc = (rec["s"] >= road.arc_s0) & (rec["s"] <= road.arc_s1)
    cut = np.nanmean(np.where(on_arc, rec["d"], np.nan), axis=0) * road.direction
    return dict(road=road, rec=rec, med=med, i0=i0 + (N_DRV - 1 - med) * GAP, i1=i1 + (N_DRV - 1 - med) * GAP, factor=factor,
                v85=3.6 * np.nanpercentile(vmin, 85), cut=float(np.nanmean(cut)))


def car_poly(x, y, h, L=4.6, W=1.8):
    c, s = np.cos(h), np.sin(h)
    pts = np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]])
    return np.c_[x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c]


def to_frame(px, py, x0, y0, h0):
    """World -> chase frame (x forward, y left) of the followed car."""
    dx, dy = px - x0, py - y0
    c, s = np.cos(h0), np.sin(h0)
    return dx * c + dy * s, -dx * s + dy * c


class SceneView:
    def __init__(self, fig, S, sc):
        self.S, self.sc = S, sc
        road, rec = S["road"], S["rec"]
        self.vlo, self.vhi = np.nanmin(rec["v"]) * 3.6, np.nanmax(rec["v"]) * 3.6
        gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], left=0.05, right=0.97, top=0.86, bottom=0.2,
                              hspace=0.32, wspace=0.14)
        fig.text(0.05, 0.945, f"{sc['title']}: R {sc['R']} m, clothoid A/R {sc['A']:.2f}, lane {sc['w']:.2f} m, "
                 f"{'left' if sc['d'] > 0 else 'right'}", fontsize=22, color=INK, weight="bold")
        fig.text(0.05, 0.905, f"{N_DRV} simulated drivers · two-point steering · speed model calibrated on Dutch freeway curves"
                 f" · playback ×{S['factor']:.1f}", fontsize=14, color=MUTED)
        self.clock = fig.text(0.97, 0.945, "", fontsize=16, color=MUTED, ha="right")
        # overview
        ax = fig.add_subplot(gs[0, 0]); self.ax_over = ax
        s0, s1 = road.curve_s0 - 160, road.curve_s1 + 90
        m = (road.s >= s0) & (road.s <= s1)
        tl, tr = road.lane_width / 2, -road.lane_width / 2
        for t, ls in ((tl, "-"), (tr, "-"), (tl + road.lane_width, "--")):
            ax.plot(road.xc[m] - t * np.sin(road.h[m]), road.yc[m] + t * np.cos(road.h[m]), ls, color=LINE if ls == "--" else "#8a929b", lw=1)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title("Overview (true scale)", loc="left", color=MUTED, fontsize=13)
        self.trail, = ax.plot([], [], color="#d95f02", lw=1.2, alpha=0.8)
        self.dots = ax.scatter(np.zeros(N_DRV), np.zeros(N_DRV), c=np.zeros(N_DRV), cmap=CMAP, vmin=self.vlo, vmax=self.vhi, s=26, zorder=3)
        cax = ax.inset_axes([0.02, 0.06, 0.32, 0.05])
        cb = fig.colorbar(self.dots, cax=cax, orientation="horizontal"); cb.set_label("speed (km/h)", fontsize=11)
        # chase view
        ax = fig.add_subplot(gs[1, 0]); self.ax_chase = ax
        ax.set_xlim(-20, 60); ax.set_ylim(-6, 6); ax.set_aspect("equal")
        ax.set_xlabel("ahead of the followed car (m)"); ax.set_yticks([])
        ax.set_title("Chase view of the median driver (true scale, car frame)", loc="left", color=MUTED, fontsize=13)
        self.edges = [ax.plot([], [], color=col, lw=lw, ls=ls)[0] for col, lw, ls in
                      (("#8a929b", 1.6, "-"), ("#8a929b", 1.6, "-"), (LINE, 1.2, "--"))]
        self.cars = [ax.add_patch(Polygon(np.zeros((4, 2)), closed=True, fc="#9aa1a9", ec="none", alpha=0.6)) for _ in range(N_DRV)]
        self.ego = ax.add_patch(Polygon(car_poly(0, 0, 0), closed=True, fc="#d95f02", ec=INK, lw=0.8))
        # traces
        cs0 = road.curve_s0 - 160; cs1 = road.curve_s1 + 90
        self.ax_lat = fig.add_subplot(gs[0, 1]); self.ax_spd = fig.add_subplot(gs[1, 1])
        for ax in (self.ax_lat, self.ax_spd):
            ax.axvspan(road.curve_s0, road.curve_s1, color="#1b9e77", alpha=0.08, lw=0)
            ax.set_xlim(cs0, cs1); ax.set_xlabel("distance along road (m)")
        mg = road.lane_width / 2 - CAR_HALF_WIDTH
        self.ax_lat.set_ylim(-road.lane_width / 2, road.lane_width / 2); self.ax_lat.set_ylabel("lateral position (m)")
        for y in (mg, -mg):
            self.ax_lat.axhline(y, color="#d95f02", ls="--", lw=1)
        self.ax_lat.set_title("Lateral position in lane (dashed: car side at lane edge)", loc="left", color=MUTED, fontsize=13)
        self.ax_spd.set_ylim(np.floor(self.vlo / 10) * 10 - 5, np.ceil(self.vhi / 10) * 10 + 5); self.ax_spd.set_ylabel("speed (km/h)")
        self.ax_spd.set_title("Speed: braking before the curve, then back up", loc="left", color=MUTED, fontsize=13)
        col = [CMAP(k / (N_DRV - 1)) for k in range(N_DRV)]
        self.lat_l = [self.ax_lat.plot([], [], color=c, lw=0.9, alpha=0.75)[0] for c in col]
        self.spd_l = [self.ax_spd.plot([], [], color=c, lw=0.9, alpha=0.75)[0] for c in col]
        self.info = fig.text(0.05, 0.075, "", fontsize=15, color=INK, va="bottom", family="monospace")
        fig.text(0.05, 0.03, f"Each driver drives alone (no car following); drivers are shown {GAP_S:.1f} s apart, fastest first. "
                 "Lateral behaviour is model behaviour, not validated against real lane positions.", fontsize=11, color=MUTED)

    def update(self, k):
        S, road, rec, med = self.S, self.S["road"], self.S["rec"], self.S["med"]
        T = rec["s"].shape[0]
        kj = k - (N_DRV - 1 - np.arange(N_DRV)) * GAP        # fastest driver starts first -> gaps only grow
        valid = (kj >= 0) & (kj < T)
        kc = np.clip(kj, 0, T - 1)
        cols = np.arange(N_DRV)
        get = lambda key: np.where(valid, rec[key][kc, cols], np.nan)
        X, Y, H, s, d, v = (get(key) for key in ("X", "Y", "H", "s", "d", "v"))
        ok = ~np.isnan(X)
        self.dots.set_offsets(np.c_[X, Y][ok] if ok.any() else np.zeros((0, 2)))
        self.dots.set_array(3.6 * v[ok])
        km = kc[med]
        tr = slice(max(0, km - 200), km + 1)
        self.trail.set_data(rec["X"][tr, med], rec["Y"][tr, med])
        x0, y0, h0 = X[med], Y[med], H[med]
        if np.isfinite(x0):
            sm = s[med]
            m = (road.s > sm - 30) & (road.s < sm + 70)
            for line, tt in zip(self.edges, (road.lane_width / 2, -road.lane_width / 2, 1.5 * road.lane_width)):
                ex, ey = road.xc[m] - tt * np.sin(road.h[m]), road.yc[m] + tt * np.cos(road.h[m])
                line.set_data(*to_frame(ex, ey, x0, y0, h0))
            for j, p in enumerate(self.cars):
                if j == med or not ok[j]:
                    p.set_xy(np.full((4, 2), 1e4)); continue
                pts = car_poly(X[j], Y[j], H[j])
                p.set_xy(np.c_[to_frame(pts[:, 0], pts[:, 1], x0, y0, h0)])
                p.set_facecolor(CMAP((3.6 * v[j] - self.vlo) / (self.vhi - self.vlo + 1e-9)))
        for j in range(N_DRV):
            n = kj[j] + 1 if kj[j] >= 0 else 0
            n = min(n, T)
            self.lat_l[j].set_data(rec["s"][:n, j], rec["d"][:n, j]); self.spd_l[j].set_data(rec["s"][:n, j], 3.6 * rec["v"][:n, j])
        on_arc = (s >= road.arc_s0) & (s <= road.arc_s1)
        sd_now = np.nanstd(d[on_arc]) if on_arc.sum() >= 5 else np.nan
        self.clock.set_text(f"t = {(k - S['i0']) * 0.05:5.1f} s (simulated)")
        self.info.set_text(f"median driver   {3.6 * v[med]:5.0f} km/h   offset {d[med]:+.2f} m        "
                           f"spread on arc now  {'  -  ' if np.isnan(sd_now) else f'{sd_now:.2f}'} m (between drivers)\n"
                           f"scene result    V85 {S['v85']:.0f} km/h   mean offset to inside {S['cut']:+.2f} m")


def card(fig, title, lines):
    fig.clf()
    fig.text(0.5, 0.58, title, fontsize=46, color=INK, weight="bold", ha="center")
    for i, l in enumerate(lines):
        fig.text(0.5, 0.48 - i * 0.055, l, fontsize=22, color=MUTED, ha="center")


def end_card(fig):
    fig.clf()
    try:
        cur = pd.read_csv("step0_out/vos4tu/curves.csv")
        prof = pd.read_parquet("step0_out/vos4tu/profiles.parquet")
        cal = json.load(open("step4_out/calibration.json")); lonj = json.load(open("step4_out/lon_calibrated.json"))
        tr = json.load(open("step4_out/test_results.json"))
    except FileNotFoundError:
        card(fig, "Curves you can test", ["step-4 outputs not found: end card skipped"]); return
    cur["v85"] = cur.curve_id.map(prof.groupby("curve_id").speed_bp2.quantile(0.85))
    ax = fig.add_axes([0.08, 0.14, 0.5, 0.7])
    for sp, mk, c in (("train", "o", "#9aa1a9"), ("test", "s", "#d95f02")):
        q = cur[cur.split == sp]; ax.scatter(q.absolute_horizontal_radius, q.v85, marker=mk, s=40, color=c, label=f"{sp} curves")
    Rg = np.geomspace(55, 850, 200); e = cur.superelevation.abs().median()
    a85 = lonj["a0_median"] * np.exp(lonj["a0_logsd"] * 1.0364) + 9.81 * e
    ax.plot(Rg, np.minimum(3.6 * np.sqrt(a85 / (1 / Rg + lonj["b"])), 3.6 * lonj["v_des"]), color="#1b9e77", lw=3, label="driver model (M3)")
    b = cal["b2_coef"]; ax.plot(Rg, b[0] + b[1] * np.log(Rg) + b[2], "--", color="#7570b3", lw=2, label="log-radius regression")
    ax.set_xscale("log"); ax.set_xticks([60, 100, 200, 400, 800], ["60", "100", "200", "400", "800"]); ax.minorticks_off()
    ax.set_xlabel("curve radius (m)"); ax.set_ylabel("V85 where braking ends (km/h)"); ax.legend(frameon=False)
    mk = next(k for k in tr["models"] if k.startswith("model_")); M, B = tr["models"][mk], tr["models"]["B2"]
    fig.text(0.63, 0.74, "Held-out test, 45 curves (run once)", fontsize=24, color=INK, weight="bold")
    for i, l in enumerate([f"driver model RMSE  {M['rmse']:.1f} km/h",
                           f"log-radius fit RMSE  {B['rmse']:.1f} km/h",
                           f"slope on ln R  {M['slope']:.1f}  (data {tr['data_slope']:.1f},",
                           f"     95 % CI {tr['data_slope_ci'][0]:.1f}–{tr['data_slope_ci'][1]:.1f})",
                           "", "Matches the regression; does not beat it.",
                           "Data: Vos, Farah & Hagenzieker,", "4TU.ResearchData, CC BY 4.0"]):
        fig.text(0.63, 0.66 - i * 0.055, l, fontsize=19, color=MUTED if i < 5 else INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--out", default="dr2_curves_video.mp4")
    a = ap.parse_args()
    lat, lon, sigma = load_model()
    scenes = [run_scene(sc, lat, lon, sigma) for sc in SCENES]
    for sc, S in zip(SCENES, scenes):
        print(f"{sc['title']}: R {sc['R']} m, playback x{S['factor']:.1f}, V85 {S['v85']:.0f} km/h")
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor="white")
    if a.preview:
        for n, (sc, S) in enumerate(zip(SCENES, scenes)):
            fig.clf(); V = SceneView(fig, S, sc); V.update(int((S["i0"] + S["i1"]) / 2))
            fig.savefig(f"video_preview_{n+1}.png", dpi=50)
        end_card(fig); fig.savefig("video_preview_end.png", dpi=50)
        print("wrote video_preview_*.png"); return
    import imageio_ffmpeg
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    w = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20"])
    with w.saving(fig, a.out, dpi=100):
        card(fig, "Curves you can test", ["OpenDRIVE road geometry · two-point steering driver model",
                                          "speed choice calibrated on 153 real freeway curves"])
        for _ in range(3 * FPS): w.grab_frame()
        for sc, S in zip(SCENES, scenes):
            fig.clf(); V = SceneView(fig, S, sc)
            n_frames = int((S["i1"] - S["i0"]) * 0.05 / S["factor"] * FPS)
            for f in range(n_frames):
                V.update(min(S["i1"], S["i0"] + int(round(f / FPS * S["factor"] / 0.05))))
                w.grab_frame()
            for _ in range(FPS): w.grab_frame()   # 1 s hold
            print(f"  rendered {sc['title']} ({n_frames} frames)")
        end_card(fig)
        for _ in range(5 * FPS): w.grab_frame()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
