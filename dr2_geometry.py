"""DR2 — road geometry: build OpenDRIVE curves, sample them, write OpenSCENARIO files.

Road = straight - clothoid - arc - clothoid - straight, one lane each way, right-hand traffic.
The simulated car drives in lane -1 (right lane, +s direction). Left curve = positive curvature.
The sampler is the one validated against esmini RoadManager in step 0 (position error <= 3e-6 m).
"""
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
from scenariogeneration import xodr, xosc

DS = 0.5  # sampling step along the road (m)


def build_odr(R, A_over_R, arc_deg, lane_width, direction, L_tan=300.0, name="curve"):
    k = direction / R
    eps = 1e-9 * direction
    Lc = (A_over_R * R) ** 2 / R  # clothoid length from A = sqrt(R * Lc)
    geoms = [xodr.Line(L_tan)]
    if Lc > 0:
        geoms.append(xodr.Spiral(eps, k, length=Lc))
    geoms.append(xodr.Arc(k, angle=np.deg2rad(arc_deg) * direction))
    if Lc > 0:
        geoms.append(xodr.Spiral(k, eps, length=Lc))
    geoms.append(xodr.Line(L_tan))
    road = xodr.create_road(geoms, id=0, left_lanes=1, right_lanes=1, lane_width=lane_width)
    odr = xodr.OpenDrive(name)
    odr.add_road(road)
    odr.adjust_roads_and_lanes()
    return odr, Lc


def parse_planview(path):
    root = ET.parse(path).getroot()
    road = root.find("road")
    segs = []
    for g in road.find("planView").findall("geometry"):
        s0, x0, y0, h0, L = (float(g.get(a)) for a in ("s", "x", "y", "hdg", "length"))
        c = list(g)[0]
        if c.tag == "line":
            k0 = k1 = 0.0
        elif c.tag == "arc":
            k0 = k1 = float(c.get("curvature"))
        else:
            k0, k1 = float(c.get("curvStart")), float(c.get("curvEnd"))
        segs.append(dict(s0=s0, x0=x0, y0=y0, h0=h0, L=L, k0=k0, k1=k1, kind=c.tag))
    return segs, float(road.get("length"))


def sample_reference(segs, s_query, n_sub=32):
    out = np.zeros((len(s_query), 4))
    j = 0
    for i, s in enumerate(s_query):
        while j < len(segs) - 1 and s > segs[j]["s0"] + segs[j]["L"]:
            j += 1
        sg = segs[j]
        u = min(max(s - sg["s0"], 0.0), sg["L"])
        dk = (sg["k1"] - sg["k0"]) / sg["L"] if sg["L"] > 0 else 0.0
        head = lambda v: sg["h0"] + sg["k0"] * v + 0.5 * dk * v * v
        if u == 0:
            x, y = sg["x0"], sg["y0"]
        else:
            v = np.linspace(0, u, n_sub + 1)
            w = np.ones(n_sub + 1); w[1:-1:2] = 4; w[2:-1:2] = 2
            h = head(v)
            x = sg["x0"] + u / (3 * n_sub) * np.sum(w * np.cos(h))
            y = sg["y0"] + u / (3 * n_sub) * np.sum(w * np.sin(h))
        out[i] = (x, y, head(u), sg["k0"] + dk * u)
    return out


@dataclass
class Road:
    name: str
    R: float
    A_over_R: float
    lane_width: float
    direction: int
    s: np.ndarray          # sample positions (m)
    xc: np.ndarray         # lane-centre x, y (lane -1)
    yc: np.ndarray
    h: np.ndarray          # road heading
    kc: np.ndarray         # lane-centre curvature (1/m, + = left)
    x_in: np.ndarray       # inner edge of the driving lane (toward the curve centre)
    y_in: np.ndarray
    arc_s0: float          # start / end of the constant-radius arc
    arc_s1: float
    curve_s0: float        # start of the first clothoid (or arc)
    curve_s1: float
    superelevation: float = 0.0
    xodr_path: str = ""


def make_road(R, A_over_R, arc_deg, lane_width, direction, out_dir, name=None, L_tan=300.0):
    name = name or f"R{int(R)}_A{int(round(A_over_R*100)):02d}_w{int(round(lane_width*100))}_{'L' if direction > 0 else 'R'}"
    odr, Lc = build_odr(R, A_over_R, arc_deg, lane_width, direction, L_tan, name)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name + ".xodr")
    odr.write_xml(path)
    segs, L = parse_planview(path)
    s = np.arange(0.0, L, DS)
    ref = sample_reference(segs, s)
    x, y, h, k = ref.T
    t_c, t_in = -lane_width / 2, (0.0 if direction > 0 else -lane_width)
    xc, yc = x - t_c * np.sin(h), y + t_c * np.cos(h)
    kc = k / (1 - t_c * k)
    x_in, y_in = x - t_in * np.sin(h), y + t_in * np.cos(h)
    arc = next(sg for sg in segs if sg["kind"] == "arc")
    curve_s0 = segs[1]["s0"]
    curve_s1 = segs[-1]["s0"]
    return Road(name, R, A_over_R, lane_width, direction, s, xc, yc, h, kc, x_in, y_in,
                arc["s0"], arc["s0"] + arc["L"], curve_s0, curve_s1, 0.0, path)


def _vehicle():
    bb = xosc.BoundingBox(1.8, 4.6, 1.5, 1.4, 0, 0.75)
    fa = xosc.Axle(0.52, 0.65, 1.6, 2.8, 0.33)
    ba = xosc.Axle(0.0, 0.65, 1.6, 0.0, 0.33)
    return xosc.Vehicle("car", xosc.VehicleCategory.car, bb, fa, ba, 60, 6, 9)


def write_playback_xosc(road, t, x, y, H, path):
    """OpenSCENARIO that replays one simulated run with a FollowTrajectoryAction (absolute time)."""
    ents = xosc.Entities()
    ents.add_scenario_object("Ego", _vehicle())
    init = xosc.Init()
    init.add_init_action("Ego", xosc.TeleportAction(xosc.WorldPosition(float(x[0]), float(y[0]), 0, float(H[0]))))
    step = max(1, int(round(0.2 / (t[1] - t[0]))))
    poly = xosc.Polyline(time=[float(v) for v in t[::step]],
                         positions=[xosc.WorldPosition(float(a), float(b), 0, float(c))
                                    for a, b, c in zip(x[::step], y[::step], H[::step])])
    traj = xosc.Trajectory("sim_run", False)
    traj.add_shape(poly)
    act_ft = xosc.FollowTrajectoryAction(traj, xosc.FollowingMode.position, xosc.ReferenceContext.absolute, 1, 0)
    ev = xosc.Event("follow", xosc.Priority.override)
    ev.add_action("follow_action", act_ft)
    ev.add_trigger(xosc.ValueTrigger("start", 0, xosc.ConditionEdge.none,
                                     xosc.SimulationTimeCondition(0, xosc.Rule.greaterThan)))
    man = xosc.Maneuver("m"); man.add_event(ev)
    mg = xosc.ManeuverGroup("mg"); mg.add_actor("Ego"); mg.add_maneuver(man)
    act = xosc.Act("act", xosc.ValueTrigger("act_start", 0, xosc.ConditionEdge.none,
                                            xosc.SimulationTimeCondition(0, xosc.Rule.greaterThan)))
    act.add_maneuver_group(mg)
    story = xosc.Story("story"); story.add_act(act)
    stop = xosc.ValueTrigger("stop", 0, xosc.ConditionEdge.none,
                             xosc.SimulationTimeCondition(float(t[-1]), xosc.Rule.greaterThan), "stop")
    sb = xosc.StoryBoard(init, stop); sb.add_story(story)
    sc = xosc.Scenario("dr2_playback", "DR2", xosc.ParameterDeclarations(), ents, sb,
                       xosc.RoadNetwork(roadfile=os.path.basename(road.xodr_path)), xosc.Catalog())
    sc.write_xml(path)
