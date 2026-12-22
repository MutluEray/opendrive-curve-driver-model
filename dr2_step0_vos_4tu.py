"""DR2 step 0 — real-data gate, source (c): Vos, Farah & Hagenzieker 4TU.ResearchData set
"Speed behaviour upon approaching freeway curves" (doi 10.4121/e298fc48-daa8-436f-a5f7-a12030f6ebed).
Floating-car speed data on 153 Dutch freeway curves (radii about 60-800 m per Vos & Farah 2022).

Stage A (default, ~1 MB): read licence + file list from the 4TU API, download the variable
explanation (.xlsx, 39 kB) and the first ~2 MB of the CSV (HTTP range request), print the
variables and the first rows. Nothing big is downloaded.

Stage B (--full): stream the whole CSV (~806 MB) to disk, then summarise in chunks:
row count, columns, per-column ranges, and (if a radius-like and a curve-id-like column exist)
the number of curves and radius range. Raw CSV is deleted afterwards unless --keep.

Usage:
  python3 dr2_step0_vos_4tu.py            # stage A
  python3 dr2_step0_vos_4tu.py --full     # stage B (only after stage A looks right)
"""
import argparse
import io
import json
import os
import re
import sys

import pandas as pd
import requests

UUID = "e298fc48-daa8-436f-a5f7-a12030f6ebed"
API = f"https://data.4tu.nl/v2/articles/{UUID}"
OUT = "step0_out/vos4tu"
HDRS = {"User-Agent": "dr2-step0 (portfolio project; contact via GitHub)"}


def get_json(url):
    r = requests.get(url, headers=HDRS, timeout=60)
    r.raise_for_status()
    return r.json()


def file_list():
    meta = get_json(API)
    lic = meta.get("license") or {}
    print("Title  :", meta.get("title"))
    print("Licence:", lic.get("name") if isinstance(lic, dict) else lic, "|", lic.get("url") if isinstance(lic, dict) else "")
    files = meta.get("files")
    if not files:
        try:
            files = get_json(API + "/files")
        except Exception as e:  # noqa: BLE001
            print("could not list files:", e)
            files = []
    for f in files:
        print(f"  file: {f.get('name')}  {int(f.get('size', 0))/1e6:.1f} MB  {f.get('download_url')}")
    with open(os.path.join(OUT, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    return files


def pick(files, ext):
    for f in files:
        if str(f.get("name", "")).lower().endswith(ext):
            return f
    return None


def stage_a(files):
    fx = pick(files, ".xlsx")
    if fx:
        r = requests.get(fx["download_url"], headers=HDRS, timeout=120)
        r.raise_for_status()
        p = os.path.join(OUT, fx["name"])
        open(p, "wb").write(r.content)
        xl = pd.read_excel(p, sheet_name=None)
        for sh, df in xl.items():
            print(f"\n=== variables sheet '{sh}' ({len(df)} rows) ===")
            with pd.option_context("display.max_rows", 200, "display.max_colwidth", 120, "display.width", 200):
                print(df.to_string(index=False))
    fc = pick(files, ".csv")
    if fc:
        r = requests.get(fc["download_url"], headers={**HDRS, "Range": "bytes=0-2000000"}, timeout=120)
        txt = r.content.decode("utf-8", errors="replace")
        txt = txt[: txt.rfind("\n")]
        print(f"\nCSV range request status {r.status_code} (206 = partial, good)")
        sep = ";" if txt.count(";") > txt.count(",") else ","
        df = pd.read_csv(io.StringIO(txt), sep=sep, low_memory=False)
        df.head(2000).to_csv(os.path.join(OUT, "csv_head_2000rows.csv"), index=False)
        print(f"separator '{sep}', columns ({len(df.columns)}):", list(df.columns))
        with pd.option_context("display.max_columns", 80, "display.width", 250):
            print(df.head(8).to_string())
            print(df.describe(include="all").T.head(80).to_string())


def stage_b(files, keep):
    fc = pick(files, ".csv")
    p = os.path.join(OUT, fc["name"])
    with requests.get(fc["download_url"], headers=HDRS, stream=True, timeout=600) as r:
        r.raise_for_status()
        done = 0
        with open(p, "wb") as fh:
            for chunk in r.iter_content(1 << 22):
                fh.write(chunk); done += len(chunk)
                print(f"\r  downloaded {done/1e6:.0f} MB", end="")
    print()
    head = open(p, encoding="utf-8", errors="replace").readline()
    sep = ";" if head.count(";") > head.count(",") else ","
    n, mins, maxs, nulls = 0, None, None, None
    rad_col = cid_col = None
    curves = {}
    for ch in pd.read_csv(p, sep=sep, chunksize=500_000, low_memory=False):
        if rad_col is None:
            cols = list(ch.columns)
            rad_col = next((c for c in cols if re.search(r"rad", c, re.I)), None)
            cid_col = next((c for c in cols if re.search(r"curve.?id|bocht|curve_nr|curveid", c, re.I)), None)
            print("radius-like column:", rad_col, "| curve-id-like column:", cid_col)
        num = ch.select_dtypes("number")
        mins = num.min() if mins is None else pd.concat([mins, num.min()], axis=1).min(axis=1)
        maxs = num.max() if maxs is None else pd.concat([maxs, num.max()], axis=1).max(axis=1)
        nulls = ch.isna().sum() if nulls is None else nulls + ch.isna().sum()
        if rad_col and cid_col:
            for cid, g in ch.groupby(cid_col):
                c = curves.setdefault(cid, [0, g[rad_col].iloc[0]])
                c[0] += len(g)
        n += len(ch)
    print("rows:", n)
    print(pd.DataFrame({"min": mins, "max": maxs}).to_string())
    print("nulls:\n", nulls[nulls > 0].to_string())
    if curves:
        cs = pd.DataFrame([(k, v[0], v[1]) for k, v in curves.items()], columns=["curve", "rows", "radius"])
        cs.to_csv(os.path.join(OUT, "per_curve_counts.csv"), index=False)
        print(f"curves: {len(cs)}; radius range {cs.radius.min()}–{cs.radius.max()}; "
              f"rows per curve median {cs.rows.median():.0f}")
    if not keep:
        os.remove(p)
        print("deleted raw CSV")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep the raw CSV after stage B")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = file_list()
    if not files:
        sys.exit("No files listed: open the DOI page in a browser and report the download links.")
    stage_b(files, a.keep) if a.full else stage_a(files)


if __name__ == "__main__":
    main()
