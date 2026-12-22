"""DR2 step 5 — build the self-contained browser demo (curve_demo.html) from the project outputs.

Reads: step3_out/model_params.json (gains, noise), step4_out/calibration.json (+ lon_calibrated.json),
       step4_out/test_results.json, step0_out/vos4tu/curves.csv + profiles.parquet (per-curve V85).
Writes: curve_demo.html (open it in a browser; upload it to the site as is; no external libraries).

Usage:  python3 dr2_step5_build_demo.py
"""
import json

import pandas as pd

TEMPLATE = "curve_demo_template.html"
OUT = "curve_demo.html"


def main():
    P = json.load(open("step3_out/model_params.json"))
    cal = json.load(open("step4_out/calibration.json"))
    lon = json.load(open("step4_out/lon_calibrated.json"))
    tr = json.load(open("step4_out/test_results.json"))
    cur = pd.read_csv("step0_out/vos4tu/curves.csv")
    prof = pd.read_parquet("step0_out/vos4tu/profiles.parquet")
    v85 = prof.groupby("curve_id").speed_bp2.quantile(0.85)
    cur["v85"] = cur.curve_id.map(v85)
    mk = next(k for k in tr["models"] if k.startswith("model_"))
    data = dict(
        lat={k: P["lat"][k] for k in ("k_f", "k_n", "k_I", "D_n", "T_f", "T_tp", "tau_far", "tau_noise")},
        noise={k: v["sigma"] for k, v in P["noise"].items()},
        lon={k: lon[k] for k in ("family", "a0_median", "a0_logsd", "b", "v_des")},
        b2=cal["b2_coef"],
        curves=[dict(R=round(float(r.absolute_horizontal_radius), 1), v85=round(float(r.v85), 1), split=r.split)
                for r in cur.itertuples()],
        test=dict(model=tr["models"][mk], b2=tr["models"]["B2"], data_slope=tr["data_slope"], ci=tr["data_slope_ci"]),
    )
    # noise keys in model_params are "0.15", "0.2", "0.25"; the page buttons use the same strings
    html = open(TEMPLATE).read().replace("/*__DATA__*/", json.dumps(data))
    open(OUT, "w").write(html)
    print(f"wrote {OUT} ({len(html)/1e3:.0f} kB); model {lon['family']}, {len(data['curves'])} curves")


if __name__ == "__main__":
    main()
