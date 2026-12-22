"""DR2 step 4 — calibrate curve-speed models on TRAIN curves, then test ONCE on held-out curves.

Data: step0_out/vos4tu/curves.csv + profiles.parquet (dr2_step0b_vos_extract.py).
Target per curve: V85 (and V50) of speed_bp2 = speed where braking ends, inside the curve (km/h).

Models (point mass, superelevation e = |superelevation| added as g*e; driver limit a0 ~ lognormal(mu, s)):
  M1  a_lim = a0                      M2  a_lim = a0 - b v          M3  a_lim = a0 - b v^2
  M4  V = v0 (R/250)^delta (empirical reference, no mechanism; not eligible as the driver model)
  All capped at a common desired speed v_des (fitted).
  Because speed is monotone in a0, V_q = v(a0_q) with a0_q = exp(mu + z_q s): mu and s are fitted on
  V50 and V85 jointly (V85 alone cannot separate them). Amendment made before any fit (plan sec. 2.4).
Selection: 5-fold CV RMSE of V85 over train curves, among M1-M3.
Baselines: B2 = V85 ~ ln R + [lanes >= 2], refit on train.
           B1 = Vos & Farah 2022 published BP2 equation 28 ln R + 7 [lanes >= 2] - 58 (fit on all 153
                curves, so in-sample on our test set; their BP2 definition may differ from this file's).
Test (once): RMSE, MAE, bias by radius bin, share within +-10 km/h, V85-lnR slope vs data slope
(bootstrap 95 % CI over test curves, 2000 draws).
PASS = RMSE(model) <= RMSE(B2) + 2 km/h AND model slope inside the data CI.
The test block refuses to run a second time (step4_out/test_results.json exists) unless --exploratory,
which labels the output as exploratory.

Also: (i) a simulator cross-check on 10 train curves (full driver model vs point-mass V85),
(ii) step4_out/lon_calibrated.json for rerunning the step-3 grid with the calibrated speed model.

Usage:  python3 dr2_step4_calibrate.py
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
from scipy.optimize import least_squares

G = 9.81
Z50, Z85 = 0.0, 1.0364
IN = "step0_out/vos4tu"
OUT = "step4_out"
FAMS = ["M1", "M2", "M3"]


def curve_table():
    cur = pd.read_csv(os.path.join(IN, "curves.csv"))
    prof = pd.read_parquet(os.path.join(IN, "profiles.parquet"))
    q = prof.groupby("curve_id").speed_bp2.quantile([0.5, 0.85]).unstack()
    q.columns = ["v50", "v85"]
    a = prof.groupby("curve_id").speed_bp1.quantile(0.85).rename("v85_approach")
    cur = cur.merge(q, left_on="curve_id", right_index=True).merge(a, left_on="curve_id", right_index=True)
    cur["R"] = cur.absolute_horizontal_radius.astype(float)
    cur["e"] = cur.superelevation.abs().fillna(0.0)
    cur["multi"] = (cur.number_lanes >= 2).astype(float)
    return cur


def speed_kmh(fam, th, R, e, z):
    """Speed (km/h) of the driver at quantile z. th = parameter vector (see unpack)."""
    k = 1.0 / R
    if fam == "M4":
        v0, dl, vdes = th
        return np.minimum(v0 * (R / 250.0) ** dl, vdes)
    mu, ls, lb, vdes = th
    a = np.exp(mu + z * np.exp(ls)) + G * e
    b = np.exp(lb)
    if fam == "M1":
        v = np.sqrt(a / k)
    elif fam == "M2":
        v = (-b + np.sqrt(b * b + 4 * k * a)) / (2 * k)
    else:
        v = np.sqrt(a / (k + b))
    return np.minimum(3.6 * v, vdes)


def x0(fam):
    if fam == "M4":
        return np.array([150.0, 0.3, 140.0])
    b0 = {"M1": 0.02, "M2": 0.02, "M3": 1e-4}[fam]  # M2: 1/s, M3: 1/m (curvature scale ~1e-3)
    return np.array([np.log(2.0), np.log(0.25), np.log(b0), 140.0])


def fit(fam, d):
    def res(th):
        if fam == "M4":
            return speed_kmh(fam, th, d.R.values, d.e.values, Z85) - d.v85.values
        r85 = speed_kmh(fam, th, d.R.values, d.e.values, Z85) - d.v85.values
        r50 = speed_kmh(fam, th, d.R.values, d.e.values, Z50) - d.v50.values
        return np.r_[r85, r50]
    th0 = x0(fam)
    if fam == "M1":  # b unused: hold it fixed by fitting only the other three
        f = lambda t3: res(np.r_[t3[:2], th0[2], t3[2]])
        r = least_squares(f, np.r_[th0[:2], th0[3]], ftol=1e-4, xtol=1e-6, max_nfev=2000)
        th = np.r_[r.x[:2], th0[2], r.x[2]]
    else:
        r = least_squares(res, th0, ftol=1e-4, xtol=1e-6, max_nfev=2000)
        th = r.x
    return th, r.status, r.nfev


def fit_b2(d):
    X = np.c_[np.ones(len(d)), np.log(d.R), d.multi]
    c, *_ = np.linalg.lstsq(X, d.v85.values, rcond=None)
    return c


def pred_b2(c, d):
    return c[0] + c[1] * np.log(d.R) + c[2] * d.multi


def pred_b1(d):
    return 28 * np.log(d.R) + 7 * d.multi - 58


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def cv_rmse(fam, tr, k=5, seed=2026):
    idx = np.random.default_rng(seed).permutation(len(tr))
    errs = []
    for f in range(k):
        te = tr.iloc[idx[f::k]]; trn = tr.drop(te.index)
        if fam == "B2":
            p = pred_b2(fit_b2(trn), te)
        else:
            th, *_ = fit(fam, trn)
            p = speed_kmh(fam, th, te.R.values, te.e.values, Z85)
        errs.append(p - te.v85.values)
    return rmse(np.concatenate(errs))


def slope(R, v):
    return float(np.polyfit(np.log(R), v, 1)[0])


def sim_check(fam, th, tr, n=10):
    from dr2_geometry import make_road
    from dr2_driver import LatParams, LonParams, SimConfig, simulate, metrics
    P = json.load(open("step3_out/model_params.json"))
    lat = LatParams(**P["lat"]); lat.sigma = P["noise"]["0.2"]["sigma"]
    mu, ls, lb, vdes = th
    lon = LonParams(family=fam, a0_median=float(np.exp(mu)), a0_logsd=float(np.exp(ls)), b=float(np.exp(lb)),
                    v_des=float(vdes / 3.6))
    rows = []
    pick = tr.sort_values("R").iloc[np.linspace(0, len(tr) - 1, n).astype(int)]
    for _, c in pick.iterrows():
        ar = float(c.A_R_ratio_entry) if np.isfinite(c.A_R_ratio_entry) else 0.0
        road = make_road(c.R, min(max(ar, 0.0), 1.5), max(abs(float(c.angle)), 3.0), 3.5,
                         1 if c.direction < 0 else -1, os.path.join(OUT, "simcheck_roads"), name=f"curve{int(c.curve_id)}")
        road.superelevation = float(c.e)
        rec = simulate(road, lat, lon, SimConfig(), n_drivers=200, record=True)
        m = metrics(road, rec, 0.05)
        rows.append(dict(curve_id=int(c.curve_id), R=c.R, v85_sim=3.6 * np.nanpercentile(m["v_min_curve"], 85),
                         v85_pointmass=float(speed_kmh(fam, th, np.array([c.R]), np.array([c.e]), Z85)[0])))
    df = pd.DataFrame(rows); df["diff"] = df.v85_sim - df.v85_pointmass
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exploratory", action="store_true")
    ap.add_argument("--no-simcheck", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    cur = curve_table()
    tr, te = cur[cur.split == "train"].copy(), cur[cur.split == "test"].copy()
    print(f"train {len(tr)} curves, test {len(te)} curves")

    # ---------------- train only
    cv = {f: cv_rmse(f, tr) for f in FAMS + ["M4", "B2"]}
    print("5-fold CV RMSE of V85 on train (km/h):", {k: round(v, 2) for k, v in cv.items()})
    best = min(FAMS, key=lambda f: cv[f])
    fits = {f: fit(f, tr) for f in FAMS + ["M4"]}
    for f in FAMS + ["M4"]:
        th, st, nf = fits[f]
        print(f"  {f}: params {np.round(th, 4).tolist()}  (status {st}, {nf} evals)")
    th = fits[best][0]
    c2 = fit_b2(tr)
    mu, ls, lb, vdes = th
    lon_cal = dict(family=best, a0_median=float(np.exp(mu)), a0_logsd=float(np.exp(ls)),
                   b=float(np.exp(lb)) if best != "M1" else 0.0, v_des=float(vdes / 3.6),
                   note="fit on train curves, point-mass with superelevation; grid roads have e = 0")
    json.dump(dict(selected=best, cv_rmse=cv, lon=lon_cal, b2_coef=c2.tolist(),
                   params={f: fits[f][0].tolist() for f in fits}),
              open(os.path.join(OUT, "calibration.json"), "w"), indent=2)
    json.dump(lon_cal, open(os.path.join(OUT, "lon_calibrated.json"), "w"), indent=2)
    print(f"selected driver speed model: {best}  a0 median {lon_cal['a0_median']:.2f} m/s2, "
          f"log-sd {lon_cal['a0_logsd']:.2f}, b {lon_cal['b']:.4f}, v_des {vdes:.0f} km/h")

    if not a.no_simcheck:
        sc = sim_check(best, th, tr)
        sc.to_csv(os.path.join(OUT, "simcheck.csv"), index=False)
        print(f"simulator vs point mass on 10 train curves: mean diff {sc['diff'].mean():+.1f} km/h, "
              f"max |diff| {sc['diff'].abs().max():.1f} km/h")

    # ---------------- test, once
    flag = os.path.join(OUT, "test_results.json")
    if os.path.exists(flag) and not a.exploratory:
        raise SystemExit("test already evaluated once; rerun with --exploratory (output labelled exploratory)")
    label = "EXPLORATORY (test seen before)" if os.path.exists(flag) else "confirmatory (first test evaluation)"
    preds = {"model_" + best: speed_kmh(best, th, te.R.values, te.e.values, Z85),
             "M4": speed_kmh("M4", fits["M4"][0], te.R.values, te.e.values, Z85),
             "B2": pred_b2(c2, te).values, "B1": pred_b1(te).values}
    bins = pd.cut(te.R, [0, 100, 200, 400, 1e9], labels=["<=100", "100-200", "200-400", ">400"])
    rng = np.random.default_rng(2026)
    boots = [slope(te.R.values[i], te.v85.values[i]) for i in
             (rng.integers(0, len(te), len(te)) for _ in range(2000))]
    s_data, ci = slope(te.R.values, te.v85.values), np.percentile(boots, [2.5, 97.5])
    res = dict(label=label, n_test=len(te), data_slope=s_data, data_slope_ci=ci.tolist(), models={})
    for k, p in preds.items():
        e = p - te.v85.values
        res["models"][k] = dict(rmse=rmse(e), mae=float(np.mean(np.abs(e))), bias=float(np.mean(e)),
                                within10=float(np.mean(np.abs(e) <= 10)), slope=slope(te.R.values, p),
                                bias_by_bin=pd.Series(e).groupby(bins.values, observed=True).mean().round(2).to_dict())
    mk = "model_" + best
    passed = (res["models"][mk]["rmse"] <= res["models"]["B2"]["rmse"] + 2.0) and (ci[0] <= res["models"][mk]["slope"] <= ci[1])
    res["PASS"] = bool(passed)
    json.dump(res, open(flag if label.startswith("confirm") else os.path.join(OUT, "test_results_exploratory.json"), "w"),
              indent=2, default=str)
    print(f"\nTEST ({label}), {len(te)} curves; data V85-lnR slope {s_data:.1f} km/h per ln-unit, 95% CI {ci.round(1).tolist()}")
    for k, m in res["models"].items():
        print(f"  {k:10s} RMSE {m['rmse']:5.1f}  MAE {m['mae']:5.1f}  bias {m['bias']:+5.1f}  within10 {m['within10']:.0%}  "
              f"slope {m['slope']:5.1f}  bias by bin {m['bias_by_bin']}")
    print(f"PASS rule (RMSE <= B2 + 2 km/h and slope in CI): {'PASS' if passed else 'FAIL'}")
    plot(cur, best, th, fits["M4"][0], c2, label)
    print(f"done ({time.time()-t0:.0f} s)")


def plot(cur, best, th, th4, c2, label):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4), constrained_layout=True)
    ax = axs[0]
    for sp, mk, col in (("train", "o", "#9e9e9e"), ("test", "s", "#d95f02")):
        q = cur[cur.split == sp]
        ax.scatter(q.R, q.v85, marker=mk, s=16, color=col, alpha=0.8, label=f"data, {sp} curves")
    Rg = np.geomspace(55, 850, 200)
    eg = np.full_like(Rg, cur.e.median())
    ax.plot(Rg, speed_kmh(best, th, Rg, eg, Z85), color="#1b9e77", lw=2, label=f"driver model {best} (median e)")
    ax.plot(Rg, c2[0] + c2[1] * np.log(Rg) + c2[2], color="#7570b3", ls="--", label="B2 refit, >= 2 lanes")
    ax.plot(Rg, c2[0] + c2[1] * np.log(Rg), color="#7570b3", ls=":", label="B2 refit, 1 lane")
    ax.set_xscale("log"); ax.set_xticks([60, 100, 200, 400, 800], ["60", "100", "200", "400", "800"])
    ax.set_xlabel("Curve radius (m)"); ax.set_ylabel("V85 where braking ends (km/h)")
    ax.legend(fontsize=7, frameon=False); ax.set_title(f"Dutch freeway curves (4TU, CC BY 4.0); test: {label}", fontsize=8)
    ax = axs[1]
    te = cur[cur.split == "test"]
    e_m = speed_kmh(best, th, te.R.values, te.e.values, Z85) - te.v85.values
    e_b = pred_b2(c2, te).values - te.v85.values
    ax.axhline(0, color="k", lw=0.6)
    ax.scatter(te.R, e_m, s=18, color="#1b9e77", label=f"driver model {best}")
    ax.scatter(te.R, e_b, s=18, marker="^", color="#7570b3", label="B2 refit")
    ax.set_xscale("log"); ax.set_xticks([60, 100, 200, 400, 800], ["60", "100", "200", "400", "800"])
    ax.set_xlabel("Curve radius (m)"); ax.set_ylabel("Prediction - data, V85 (km/h)")
    ax.legend(fontsize=7, frameon=False); ax.set_title("Held-out curves", fontsize=8)
    fig.savefig(os.path.join(OUT, "fig_step4_v85_radius.png"), dpi=200)


if __name__ == "__main__":
    main()
