"""DR2 step 0b — extract the Vos/Farah/Hagenzieker 4TU curve data (CC BY 4.0) into two compact files,
assign the fixed train/test split from GEOMETRY ONLY, then delete the 806 MB raw CSV.

The CSV has one row per driver profile and no curve or section id, so a curve id is rebuilt from
curve-level geometry columns (radius, signed angle, curve length, transition length, superelevation,
total length, lanes). Expected about 153 curves (Vos & Farah 2022); the count is printed.

Split (fixed in the plan before any speeds are looked at): by curve, 70/30, seed 2026,
stratified by radius tertile. Assigned from the geometry table alone. This script prints NO speed
statistics; speeds are only written to disk for step 4.

Outputs (step0_out/vos4tu/):
  curves.csv     one row per curve: geometry + n_profiles + split   (no speeds printed)
  profiles.parquet  per-profile: curve_id, speed_bp1, speed_bp2, bp1/bp2 positions, a_side_bp2,
                    average_deceleration, daytime, precipitation  (float32)

Usage:
  python3 dr2_step0b_vos_extract.py
"""
import os

import numpy as np
import pandas as pd
import requests

URL = "https://data.4tu.nl/file/e298fc48-daa8-436f-a5f7-a12030f6ebed/e989cb0d-af04-4177-b715-f6db88fbe056"
OUT = "step0_out/vos4tu"
RAW = os.path.join(OUT, "aggregated_data.csv")
SEED = 2026

GEOM = ["absolute_horizontal_radius", "angle", "length", "length_entry_transition", "superelevation",
        "total_horizontal_length", "number_lanes", "direction", "A_R_ratio_entry", "a_value_entry_transition",
        "absolute_total_horizontal_angle", "absolute_CCR_curve", "road_width", "v_max", "v_adv",
        "avg_grade", "vertical_radius", "presence_curve_sign", "curve_in_road_sight"]
KEY = ["absolute_horizontal_radius", "angle", "length", "length_entry_transition", "superelevation",
       "total_horizontal_length", "number_lanes"]
PROF = ["speed_bp1", "speed_bp2", "bp1_to_curvestart", "bp2_to_curvestart", "a_side_bp2",
        "average_deceleration", "daytime", "precipitation"]


def download():
    if os.path.exists(RAW):
        return
    with requests.get(URL, stream=True, timeout=600) as r:
        r.raise_for_status()
        done = 0
        with open(RAW, "wb") as fh:
            for ch in r.iter_content(1 << 22):
                fh.write(ch); done += len(ch)
                print(f"\r  downloaded {done/1e6:.0f} MB", end="")
    print()


def main():
    os.makedirs(OUT, exist_ok=True)
    download()
    cols = list(dict.fromkeys(GEOM + PROF))
    keys, geoms, profs = {}, [], []
    for ch in pd.read_csv(RAW, usecols=lambda c: c in cols, chunksize=500_000, low_memory=False):
        k = ch[KEY].round(3).astype(str).agg("|".join, axis=1)
        for kk in k.unique():
            if kk not in keys:
                keys[kk] = len(keys)
                geoms.append(ch.loc[k == kk, GEOM].iloc[0].to_dict() | {"curve_id": keys[kk]})
        p = ch[PROF].astype("float32")
        p.insert(0, "curve_id", k.map(keys).astype("int32").values)
        profs.append(p)
    prof = pd.concat(profs, ignore_index=True)
    cur = pd.DataFrame(geoms)
    cur["n_profiles"] = cur.curve_id.map(prof.curve_id.value_counts()).astype(int)

    # fixed split from geometry only
    rng = np.random.default_rng(SEED)
    cur["radius_tertile"] = pd.qcut(cur.absolute_horizontal_radius.rank(method="first"), 3, labels=False)
    cur["split"] = "train"
    for t, g in cur.groupby("radius_tertile"):
        idx = g.index.to_numpy(); rng.shuffle(idx)
        cur.loc[idx[: int(round(0.3 * len(idx)))], "split"] = "test"

    cur.to_csv(os.path.join(OUT, "curves.csv"), index=False)
    prof.to_parquet(os.path.join(OUT, "profiles.parquet"), index=False)

    r = cur.absolute_horizontal_radius
    print(f"profiles: {len(prof):,}   curves: {len(cur)} (Vos & Farah 2022 report 153)")
    print(f"radius: min {r.min():.0f}  median {r.median():.0f}  max {r.max():.0f} m")
    print("curves per radius bin:\n", pd.cut(r, [0, 100, 200, 400, 800, 1e9]).value_counts().sort_index().to_string())
    print("profiles per curve: min {} median {:.0f} max {}".format(
        cur.n_profiles.min(), cur.n_profiles.median(), cur.n_profiles.max()))
    print("curves with < 100 profiles:", int((cur.n_profiles < 100).sum()))
    print("lanes:", cur.number_lanes.value_counts().to_dict(), "| direction (1=right):", cur.direction.value_counts().to_dict())
    print("split:", cur.split.value_counts().to_dict(),
          "| test radius range", cur.loc[cur.split == "test", "absolute_horizontal_radius"].agg(["min", "max"]).tolist())
    print("missing speed_bp2:", int(prof.speed_bp2.isna().sum()))
    os.remove(RAW)
    print("deleted raw CSV; wrote curves.csv, profiles.parquet")


if __name__ == "__main__":
    main()
