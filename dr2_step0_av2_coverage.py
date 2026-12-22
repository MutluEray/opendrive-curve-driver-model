"""DR2 step 0 — real-data gate, source (a): Argoverse 2 motion forecasting (CC BY-NC-SA 4.0).

Downloads a random subset of validation scenarios from the public S3 bucket (no account),
one at a time, extracts free-flowing vehicle passes over NON-intersection lane segments,
records the lane-centreline radius and the pass speed, then deletes the raw files.

Output (step0_out/av2/):
  passes.csv          one row per (vehicle, lane segment) free-flow pass: city, lane id, radius, speed stats
  lanes.csv           every non-intersection lane segment seen: city, id, length, radius, n scenarios
  coverage.txt        the gate table (curves per radius bin with >= 30 passes, extrapolated to all val)

Gate (fixed before running): AV2 is usable for curve-speed calibration if, extrapolated to the
25k validation scenarios, >= 20 distinct curves (lane segments, 50 m <= R <= 800 m) reach >= 30
free-flow passes each, spread over >= 3 radius bins. Lane ids are treated as curve identities only
if the same id recurs across scenarios (reported).

Usage:
  pip install boto3 pyarrow        (if missing)
  python3 dr2_step0_av2_coverage.py --n 1500
"""
import argparse
import json
import os
import random
import shutil
import tempfile
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import boto3
from botocore import UNSIGNED
from botocore.config import Config

BUCKET, PREFIX = "argoverse", "datasets/av2/motion-forecasting/val/"
OUT = "step0_out/av2"
BINS = [0, 50, 100, 200, 400, 800, 1e9]
LABELS = ["<50", "50-100", "100-200", "200-400", "400-800", ">800"]


def list_scenarios(s3):
    ids, token = [], None
    while True:
        kw = dict(Bucket=BUCKET, Prefix=PREFIX, Delimiter="/")
        if token:
            kw["ContinuationToken"] = token
        r = s3.list_objects_v2(**kw)
        ids += [p["Prefix"][len(PREFIX):-1] for p in r.get("CommonPrefixes", [])]
        if not r.get("IsTruncated"):
            return ids
        token = r["NextContinuationToken"]


def resample(pts, n=40):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if d[-1] < 1e-6:
        return np.repeat(pts[:1], n, 0), 0.0
    u = np.linspace(0, d[-1], n)
    return np.c_[np.interp(u, d, pts[:, 0]), np.interp(u, d, pts[:, 1])], d[-1]


def radius_of(cl):
    """Median radius from three-point circles along the centreline (inf = straight)."""
    a, b, c = cl[:-2], cl[1:-1], cl[2:]
    ab, bc, ca = (np.hypot(*(b - a).T), np.hypot(*(c - b).T), np.hypot(*(a - c).T))
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    k = 2 * cross / np.maximum(ab * bc * ca, 1e-9)
    km = np.median(k[len(k) // 4: 3 * len(k) // 4]) if len(k) >= 4 else np.median(k)
    return 1 / km if km > 1e-6 else np.inf


def lanes_from_map(m, city):
    rows, pts, owner, head = [], [], [], []
    for ls in m["lane_segments"].values():
        if ls.get("is_intersection", False) or ls.get("lane_type", "VEHICLE") != "VEHICLE":
            continue
        L = np.array([[p["x"], p["y"]] for p in ls["left_lane_boundary"]])
        R = np.array([[p["x"], p["y"]] for p in ls["right_lane_boundary"]])
        Lr, _ = resample(L); Rr, _ = resample(R)
        cl = 0.5 * (Lr + Rr)
        cl, length = resample(cl)
        if length < 15:
            continue
        rad = radius_of(cl)
        rows.append(dict(city=city, lane_id=int(ls["id"]), length=length, radius=rad,
                         width=float(np.median(np.hypot(*(Lr - Rr).T)))))
        h = np.arctan2(*np.gradient(cl, axis=0)[:, ::-1].T)
        pts.append(cl); owner += [len(rows) - 1] * len(cl); head.append(h)
    if not rows:
        return rows, None, None, None
    return rows, np.vstack(pts), np.array(owner), np.concatenate(head)


def process(scn_dir, sid):
    sc = pd.read_parquet(os.path.join(scn_dir, f"scenario_{sid}.parquet"))
    m = json.load(open(os.path.join(scn_dir, f"log_map_archive_{sid}.json")))
    city = str(sc["city"].iloc[0]) if "city" in sc else "?"
    lanes, P, own, H = lanes_from_map(m, city)
    if not lanes:
        return [], []
    tree = cKDTree(P)
    v = sc[sc["object_type"] == "vehicle"].copy()
    v["speed"] = np.hypot(v["velocity_x"], v["velocity_y"])
    # free flow: nobody within 60 m ahead, |lateral| < 2 m, in the vehicle frame (per timestep)
    free = np.ones(len(v), bool)
    for t, g in v.groupby("timestep"):
        xy = g[["position_x", "position_y"]].to_numpy(); hd = g["heading"].to_numpy()
        for j, idx in enumerate(g.index):
            d = xy - xy[j]
            lon = d[:, 0] * np.cos(hd[j]) + d[:, 1] * np.sin(hd[j])
            lat = -d[:, 0] * np.sin(hd[j]) + d[:, 1] * np.cos(hd[j])
            if np.any((lon > 0.5) & (lon < 60) & (np.abs(lat) < 2.0)):
                free[v.index.get_loc(idx)] = False
    v["free"] = free
    dist, k = tree.query(v[["position_x", "position_y"]].to_numpy())
    v["lane"] = own[k]
    dh = np.abs((v["heading"].to_numpy() - H[k] + np.pi) % (2 * np.pi) - np.pi)
    v["on"] = (dist < 1.5) & (dh < np.deg2rad(30))
    passes = []
    for (tid, li), g in v[v["on"]].groupby(["track_id", "lane"]):
        if len(g) < 20 or not g["free"].all() or g["speed"].median() < 2.0:
            continue
        ln = lanes[li]
        passes.append(dict(city=city, lane_id=ln["lane_id"], radius=ln["radius"], scenario=sid,
                           track=str(tid), n=len(g), v_mean=g["speed"].mean(),
                           v_min=g["speed"].min(), a_lat_med=float((g["speed"] ** 2).median() / ln["radius"])
                           if np.isfinite(ln["radius"]) else 0.0))
    return lanes, passes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    s3 = boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED))
    t0 = time.time()
    ids = list_scenarios(s3)
    print(f"val scenarios listed: {len(ids)} ({time.time()-t0:.0f} s)")
    random.Random(a.seed).shuffle(ids)
    all_lanes, all_passes, nbytes = [], [], 0
    seen = defaultdict(set)
    tmp = tempfile.mkdtemp(prefix="av2_")
    try:
        for i, sid in enumerate(ids[: a.n]):
            d = os.path.join(tmp, sid); os.makedirs(d, exist_ok=True)
            for obj in s3.list_objects_v2(Bucket=BUCKET, Prefix=PREFIX + sid + "/")["Contents"]:
                fn = os.path.join(d, os.path.basename(obj["Key"]))
                s3.download_file(BUCKET, obj["Key"], fn); nbytes += obj["Size"]
            try:
                lanes, passes = process(d, sid)
            except Exception as e:  # noqa: BLE001
                print(f"  {sid}: skipped ({e})"); lanes, passes = [], []
            for ln in lanes:
                seen[(ln["city"], ln["lane_id"])].add(sid)
            all_lanes += lanes; all_passes += passes
            shutil.rmtree(d)
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{a.n} scenarios, {len(all_passes)} free passes, "
                      f"{nbytes/1e6:.0f} MB streamed, {time.time()-t0:.0f} s")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    lanes = pd.DataFrame(all_lanes).drop_duplicates(["city", "lane_id"])
    lanes["n_scenarios"] = [len(seen[(c, l)]) for c, l in zip(lanes.city, lanes.lane_id)]
    passes = pd.DataFrame(all_passes)
    lanes.to_csv(os.path.join(OUT, "lanes.csv"), index=False)
    passes.to_csv(os.path.join(OUT, "passes.csv"), index=False)

    scale = len(ids) / max(a.n, 1)
    lines = [f"subset {a.n} of {len(ids)} val scenarios; streamed {nbytes/1e6:.0f} MB "
             f"(~{nbytes/max(a.n,1)/1e3:.0f} kB per scenario)",
             f"lane ids recurring in >1 scenario: {(lanes.n_scenarios>1).mean():.1%} of non-intersection lanes"]
    if len(passes):
        passes["bin"] = pd.cut(passes.radius.replace(np.inf, 1e9), BINS, labels=LABELS)
        per = passes.groupby(["bin", "city", "lane_id"], observed=True).size().rename("passes").reset_index()
        tab = per.groupby("bin", observed=True).agg(curves=("lane_id", "size"), passes=("passes", "sum"),
                                                    curves_ge30_extrap=("passes", lambda p: int((p * scale >= 30).sum())))
        lines += ["", tab.to_string(), "", "passes by city:", passes.city.value_counts().to_string()]
        usable = per[(per.bin.isin(["50-100", "100-200", "200-400", "400-800"])) & (per.passes * scale >= 30)]
        ok = len(usable) >= 20 and usable.bin.nunique() >= 3
        lines += ["", f"curves 50-800 m with >=30 passes (extrapolated to all val): {len(usable)} "
                      f"in {usable.bin.nunique()} bins -> AV2 GATE {'PASS' if ok else 'FAIL'}",
                  "NB extrapolation assumes recurring lane ids; check the recurrence line above."]
    txt = "\n".join(lines)
    print("\n" + txt)
    open(os.path.join(OUT, "coverage.txt"), "w").write(txt)


if __name__ == "__main__":
    main()
