"""DR2 step 0 — tool gate.

1. Builds a line–clothoid–arc–clothoid–line road in OpenDRIVE with scenariogeneration
   (create_road; create_cloth_arc_cloth is deprecated in scenariogeneration >= 0.14 but is
   also exercised once, as the start prompt asked).
2. Writes a minimal OpenSCENARIO file: one car follows the right lane at constant speed
   (esmini's default controller), so you can watch the road in esmini.
3. Samples the road reference line and the right-lane centre with our own pure-Python
   sampler (analytic heading, Simpson-integrated position).
4. If the esmini macOS build is present, loads libesminiRMLib.dylib with ctypes and compares
   esmini RoadManager positions/headings/curvature with our sampler.

Gate (fixed before running):
  PASS if max position error < 0.01 m, max heading error < 1e-3 rad and
  max curvature error < 1e-5 1/m over the whole road (sampled every 1 m),
  for all three test roads (left curve, right curve, tight curve).
  -> then the project simulates offline on our sampler and uses esmini only for
     scenario playback / visual checks (decision rule in the plan).

Usage:
  python3 dr2_step0_tools.py                      # generate files + own sampler only
  python3 dr2_step0_tools.py --esmini esmini      # also compare against esmini RoadManager
"""
import argparse
import ctypes
import json
import os
import sys
import warnings
import xml.etree.ElementTree as ET

import numpy as np
from scenariogeneration import xodr, xosc

OUT = "step0_out"

# ---------------------------------------------------------------- road building
def build_curve_road(R, Lc, arc_deg, lane_width, direction=+1, L_tan=150.0, road_id=0):
    """Line - clothoid(0->k) - arc(k) - clothoid(k->0) - line. direction +1 = left curve."""
    k = direction / R
    eps = 1e-9 * direction
    geoms = [
        xodr.Line(L_tan),
        xodr.Spiral(eps, k, length=Lc),
        xodr.Arc(k, angle=np.deg2rad(arc_deg) * direction),
        xodr.Spiral(k, eps, length=Lc),
        xodr.Line(L_tan),
    ]
    road = xodr.create_road(geoms, id=road_id, left_lanes=1, right_lanes=1, lane_width=lane_width)
    odr = xodr.OpenDrive(f"curve_R{int(R)}")
    odr.add_road(road)
    odr.adjust_roads_and_lanes()
    return odr


def build_scenario(xodr_name, speed_mps, sim_time):
    road = xosc.RoadNetwork(roadfile=xodr_name)
    bb = xosc.BoundingBox(1.9, 4.6, 1.5, 1.4, 0, 0.75)
    fa = xosc.Axle(0.52, 0.65, 1.6, 2.8, 0.33)
    ba = xosc.Axle(0.0, 0.65, 1.6, 0.0, 0.33)
    car = xosc.Vehicle("car", xosc.VehicleCategory.car, bb, fa, ba, 60, 6, 9)
    ents = xosc.Entities()
    ents.add_scenario_object("Ego", car)
    init = xosc.Init()
    init.add_init_action("Ego", xosc.TeleportAction(xosc.LanePosition(5, 0, -1, 0)))
    init.add_init_action("Ego", xosc.AbsoluteSpeedAction(
        speed_mps, xosc.TransitionDynamics(xosc.DynamicsShapes.step, xosc.DynamicsDimension.time, 1)))
    stop = xosc.ValueTrigger("stop_trigger", 0, xosc.ConditionEdge.none,
                             xosc.SimulationTimeCondition(sim_time, xosc.Rule.greaterThan), "stop")
    sb = xosc.StoryBoard(init, stop)
    return xosc.Scenario("dr2_step0", "DR2", xosc.ParameterDeclarations(), ents, sb, road, xosc.Catalog())


# ---------------------------------------------------------------- own sampler
def parse_planview(path):
    root = ET.parse(path).getroot()
    road = root.find("road")
    segs = []
    for g in road.find("planView").findall("geometry"):
        s0, x0, y0, h0, L = (float(g.get(a)) for a in ("s", "x", "y", "hdg", "length"))
        child = list(g)[0]
        if child.tag == "line":
            k0 = k1 = 0.0
        elif child.tag == "arc":
            k0 = k1 = float(child.get("curvature"))
        elif child.tag == "spiral":
            k0, k1 = float(child.get("curvStart")), float(child.get("curvEnd"))
        else:
            raise ValueError(f"unsupported geometry {child.tag}")
        segs.append(dict(s0=s0, x0=x0, y0=y0, h0=h0, L=L, k0=k0, k1=k1))
    lane_w = float(road.find("lanes/laneSection/right/lane/width").get("a"))
    return segs, float(road.get("length")), lane_w


def sample_reference(segs, s_query, n_sub=64):
    """Return x, y, heading, curvature on the reference line at the given s values."""
    out = np.zeros((len(s_query), 4))
    for i, s in enumerate(s_query):
        seg = segs[-1]
        for sg in segs:
            if sg["s0"] <= s <= sg["s0"] + sg["L"] + 1e-9:
                seg = sg
                break
        u = min(max(s - seg["s0"], 0.0), seg["L"])
        dk = (seg["k1"] - seg["k0"]) / seg["L"] if seg["L"] > 0 else 0.0
        head = lambda v: seg["h0"] + seg["k0"] * v + 0.5 * dk * v * v
        if u == 0:
            x, y = seg["x0"], seg["y0"]
        else:
            n = n_sub + (n_sub % 2)
            v = np.linspace(0, u, n + 1)
            w = np.ones(n + 1); w[1:-1:2] = 4; w[2:-1:2] = 2
            h = head(v)
            x = seg["x0"] + u / (3 * n) * np.sum(w * np.cos(h))
            y = seg["y0"] + u / (3 * n) * np.sum(w * np.sin(h))
        out[i] = (x, y, head(u), seg["k0"] + dk * u)
    return out


def lane_centre(ref, t):
    x, y, h, k = ref.T
    return np.c_[x - t * np.sin(h), y + t * np.cos(h), h]


# ---------------------------------------------------------------- esmini RoadManager
class RMPositionData(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double),
                ("h", ctypes.c_double), ("p", ctypes.c_double), ("r", ctypes.c_double),
                ("hRelative", ctypes.c_double), ("roadId", ctypes.c_uint32),
                ("junctionId", ctypes.c_uint32), ("laneId", ctypes.c_int),
                ("laneOffset", ctypes.c_double), ("s", ctypes.c_double)]


class RMPositionXYZ(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


class RMRoadLaneInfo(ctypes.Structure):
    _fields_ = [("pos", RMPositionXYZ), ("heading", ctypes.c_double), ("pitch", ctypes.c_double),
                ("roll", ctypes.c_double), ("width", ctypes.c_double), ("curvature", ctypes.c_double),
                ("speed_limit", ctypes.c_double), ("roadId", ctypes.c_uint32),
                ("junctionId", ctypes.c_uint32), ("laneId", ctypes.c_int),
                ("laneOffset", ctypes.c_double), ("s", ctypes.c_double), ("t", ctypes.c_double),
                ("road_type", ctypes.c_int), ("road_rule", ctypes.c_int), ("lane_type", ctypes.c_int)]


def load_rm(esmini_dir):
    cands = [os.path.join(esmini_dir, "bin", n) for n in
             ("libesminiRMLib.dylib", "libesminiRMLib.so", "esminiRMLib.dll")]
    lib_path = next((c for c in cands if os.path.exists(c)), None)
    if lib_path is None:
        raise FileNotFoundError(f"no esminiRMLib in {esmini_dir}/bin (looked for {cands})")
    rm = ctypes.CDLL(lib_path)
    rm.RM_Init.argtypes = [ctypes.c_char_p]; rm.RM_Init.restype = ctypes.c_int
    rm.RM_SetLogFilePath.argtypes = [ctypes.c_char_p]; rm.RM_SetLogFilePath.restype = None
    rm.RM_CreatePosition.restype = ctypes.c_int
    rm.RM_SetRoadPosition.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.c_double, ctypes.c_double, ctypes.c_bool]
    rm.RM_SetRoadPosition.restype = ctypes.c_int
    rm.RM_GetPositionData.argtypes = [ctypes.c_int, ctypes.POINTER(RMPositionData)]
    rm.RM_GetPositionData.restype = ctypes.c_int
    rm.RM_GetLaneInfo.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.POINTER(RMRoadLaneInfo), ctypes.c_int, ctypes.c_bool]
    rm.RM_GetLaneInfo.restype = ctypes.c_int
    rm.RM_Close.restype = ctypes.c_int
    return rm, lib_path


def rm_sample(rm, xodr_path, road_id, s_query, t):
    rm.RM_SetLogFilePath(b"")
    if rm.RM_Init(xodr_path.encode()) != 0:
        raise RuntimeError(f"RM_Init failed for {xodr_path}")
    hnd = rm.RM_CreatePosition()
    pd, li = RMPositionData(), RMRoadLaneInfo()
    out = np.zeros((len(s_query), 4))
    for i, s in enumerate(s_query):
        rm.RM_SetRoadPosition(hnd, road_id, float(s), float(t), True)
        rm.RM_GetPositionData(hnd, ctypes.byref(pd))
        rm.RM_GetLaneInfo(hnd, 0.0, ctypes.byref(li), 0, True)
        out[i] = (pd.x, pd.y, pd.h, li.curvature)
    rm.RM_Close()
    return out


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esmini", default=None, help="folder of the unzipped esmini-bin_macOS (contains bin/)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    tests = [  # name, R, clothoid length, arc angle (deg), lane width, direction
        ("left_R250", 250.0, 80.0, 40.0, 3.5, +1),
        ("right_R250", 250.0, 80.0, 40.0, 3.5, -1),
        ("left_R60_narrow", 60.0, 30.0, 60.0, 3.0, +1),
    ]

    # the deprecated helper, once, as asked in the start prompt
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r_old = xodr.create_cloth_arc_cloth(1 / 250.0, np.deg2rad(40), np.deg2rad(9.17), 1,
                                            n_lanes=1, lane_offset=3.5)
        o = xodr.OpenDrive("cloth_arc_cloth_helper"); o.add_road(r_old); o.adjust_roads_and_lanes()
        o.write_xml(os.path.join(OUT, "helper_cloth_arc_cloth.xodr"))
        dep = [str(x.message) for x in w if issubclass(x.category, DeprecationWarning)]
    print("create_cloth_arc_cloth:", "deprecated -> using create_road" if dep else "ok")

    rm = None
    if args.esmini:
        rm, lib = load_rm(args.esmini)
        print("loaded", lib)

    report = {}
    for name, R, Lc, arc, lw, d in tests:
        odr = build_curve_road(R, Lc, arc, lw, d)
        xp = os.path.join(OUT, f"{name}.xodr")
        odr.write_xml(xp)
        sc = build_scenario(f"{name}.xodr", speed_mps=min(25.0, np.sqrt(2.0 * R)), sim_time=30)
        sc.write_xml(os.path.join(OUT, f"{name}.xosc"))

        segs, L, lane_w = parse_planview(xp)
        s = np.arange(0.0, L, 1.0)
        ref = sample_reference(segs, s)
        lc = lane_centre(ref, -lane_w / 2)
        kmax = np.abs(ref[:, 3]).max()
        entry = dict(length_m=round(L, 3), lane_width=lane_w, kmax=kmax, R_from_kmax=1 / kmax)
        # internal check: curvature from finite differences of our sampled heading
        dh = np.gradient(np.unwrap(ref[:, 2]), s)
        entry["own_heading_vs_curvature_maxerr"] = float(np.abs(dh - ref[:, 3])[2:-2].max())

        if rm is not None:
            e_ref = rm_sample(rm, xp, 0, s, 0.0)
            e_lc = rm_sample(rm, xp, 0, s, -lane_w / 2)
            pos_err = max(np.hypot(*(e_ref[:, :2] - ref[:, :2]).T).max(),
                          np.hypot(*(e_lc[:, :2] - lc[:, :2]).T).max())
            # Conventions found in the first run:
            #  - at t = 0 esmini aligns heading to the left (opposite) lane -> compare heading in lane -1
            #  - RM_GetLaneInfo curvature is the LANE-CENTRE curvature: k / (1 - t*k), t = -w/2
            h_err = np.abs(wrap(e_lc[:, 2] - ref[:, 2])).max()
            t = -lane_w / 2
            k_lc = ref[:, 3] / (1 - t * ref[:, 3])
            k_dev = np.abs(e_lc[:, 3] - k_lc)
            k_err = k_dev.max()
            entry.update(pos_err_m=float(pos_err), heading_err_rad=float(h_err), curv_err=float(k_err),
                         curv_err_at_s=float(s[k_dev.argmax()]),
                         segment_starts=[round(sg["s0"], 2) for sg in segs],
                         PASS=bool(pos_err < 0.01 and h_err < 1e-3 and k_err < 1e-5))
        report[name] = entry
        print(name, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in entry.items()}))

    if rm is not None:
        ok = all(v.get("PASS") for v in report.values())
        print("\nTOOL GATE:", "PASS" if ok else "FAIL")
    else:
        print("\nesmini not given: own sampler only. Re-run with --esmini <folder> for the gate.")
    with open(os.path.join(OUT, "step0_tools_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
