"""Traffic-light and stop-sign visibility for a camera label run, from its saved depth frames
(rule 1, STAGE4_DESIGN.md section 3).

The label agent counts the camera pixels of the actors that move. Lights and
stop signs don't, so their boxes come from a probe of each town
(scripts/probe_static.py), and their pixels are counted here, after the run,
from each saved frame's depth image and camera pose (camera_visibility):
- a light: the pixels on its heads whose lamps face the camera
  (camera_visibility.faces). A head seen from the side or the back, as when
  the car waits beside the pole, shows no colour;
- a stop sign: what the map says the stop is. Its OpenDRIVE records (the
  probe lists them per stop) name it painted (Stencil_STOP) or a pole sign
  (Sign_Stop), or both. A painted stop counts by the road its STOP is painted
  on (camera_visibility.stop_marking; the paint has no mesh, and depth can't
  tell paint from asphalt, so the record is what says the paint is there). A
  pole sign counts by its own mesh (a level object named stop within SIGN_M of
  the sign actor). A record counts for a stop only if it is on the stop's own
  road and within RECORD_M, so a neighbouring approach's paint can't mark it.
  A stop with neither record stops the script rather than count plain road; a
  pole sign with no mesh stops it only if the sign is in the camera's view
  (within IN_VIEW_M), and is otherwise listed in the route's summary.

Scene ids differ between runs, so a Scene light is matched to the probe's by
its pole and a stop sign by its stop point, within MATCH_M. One that matches
nothing stops the script. Writes <route>/pdm_label/static_visible.json,
{tick: [[id, pixels], ...]} for every tick with a frame; predictor_data uses
it in place of any light and stop-sign entries in the Scene's own record.

    python -m closed_loop.static_visibility <probe_dir> <run_dir>

numpy and Pillow (to read the depth PNGs).
"""

import argparse
import glob
import json
import math
import os

import numpy as np
from PIL import Image

from closed_loop import camera_visibility as V
from closed_loop.scene import read_scene_log

MATCH_M = 0.5           # a Scene light or stop sign is the probe's within this
LANES_AGREE_DEG = 30.0  # a light's controlled lanes must run within this of each other
SIGN_M = 4.0            # a stop sign's own mesh: an object named stop this close to the sign actor
RECORD_M = 3.0          # a stop's OpenDRIVE record: this close to the sign actor or its stop point
PAINTED, POLE = "Stencil_STOP", "Sign_Stop"   # the records' names, from the CARLA survey
IN_VIEW_M = 60.0        # past this a stop sign (~0.75 m) is under MIN_PIXELS in the SimLingo camera
MIN_PIXELS = 20         # for the printed summary only; predictor_data applies its own threshold


def load_probe(probe_dir):
    """{map name: the probe's lights and stop signs}."""
    out = {}
    for path in glob.glob(os.path.join(probe_dir, "static_*.json")):
        with open(path) as f:
            d = json.load(f)
        out[d["map_name"]] = d
    return out


def match(items, x, y, what):
    best = min(items, key=lambda i: math.hypot(i["x"] - x, i["y"] - y))
    if math.hypot(best["x"] - x, best["y"] - y) > MATCH_M:
        raise ValueError("{} at ({:.1f}, {:.1f}) is not in the probe".format(what, x, y))
    return best


def light_yaw(probed):
    """The direction of the lanes a light controls. They should run the same way
    (one approach); a light with none, or with lanes more than LANES_AGREE_DEG
    apart, stops the script rather than guess which way its lamps face."""
    yaws = probed["lane_yaw_deg"]
    if not yaws or not probed["heads"]:
        raise ValueError("light at ({:.1f}, {:.1f}): no stop waypoints or no head boxes in the probe".format(
            probed["x"], probed["y"]))
    spread = max(abs((y - yaws[0] + 180.0) % 360.0 - 180.0) for y in yaws)
    if spread > LANES_AGREE_DEG:
        raise ValueError("light at ({:.1f}, {:.1f}): its lanes run {:.0f} degrees apart".format(
            probed["x"], probed["y"], spread))
    return yaws[0]


def light_boxes(light_id, probed, camera_to_world):
    """The boxes of a light's heads whose lamps face the camera."""
    yaw = light_yaw(probed)
    out = []
    for h in probed["heads"]:
        m = np.array(h["box_to_world"])
        if V.faces(m, camera_to_world, yaw):
            out.append(V.box(light_id, m, h["extent"]))
    return out


def in_view(x, y, z, camera_to_world, fov_deg):
    """Whether a world point is ahead of the camera, within IN_VIEW_M and its
    horizontal field of view (CARLA's camera: x forward, y right)."""
    p = np.linalg.inv(camera_to_world) @ np.array([x, y, z, 1.0])
    return 0.0 < p[0] <= IN_VIEW_M and abs(math.degrees(math.atan2(p[1], p[0]))) <= fov_deg / 2.0


def stop_boxes(sign_id, probed, camera_to_world=None, fov_deg=None):
    """The road a painted stop's STOP is on, and a pole sign's own mesh: whichever
    the stop's records say it has. Second value: whether it is a pole sign with
    no mesh, out of view."""
    kinds = {r["name"] for r in probed["records"] if r["road_id"] == probed["road_id"]
             and min(r["distance_m"], r["from_stop_point_m"]) <= RECORD_M}
    where = "stop sign at ({:.1f}, {:.1f})".format(probed["x"], probed["y"])
    if not kinds & {PAINTED, POLE}:
        raise ValueError("{}: no {} or {} record within {} m (records: {})".format(
            where, PAINTED, POLE, RECORD_M, sorted(kinds)))
    out = []
    if PAINTED in kinds:
        out.append(V.stop_marking(sign_id, probed["x"], probed["y"], probed["z"],
                                  probed["lane_yaw_deg"], probed["lane_width_m"]))
    if POLE in kinds:
        mesh = [V.box(sign_id, np.array(o["box_to_world"]), o["extent"]) for o in probed["nearby"]
                if o["distance_m"] <= SIGN_M and "stop" in o["name"].lower()]
        if not mesh:
            if camera_to_world is None or in_view(*probed["actor"], camera_to_world, fov_deg):
                raise ValueError("{}: a pole sign in view with no mesh named stop within {} m".format(
                    where, SIGN_M))
            return out, True
        out += mesh
    return out, False


def read_depth(path):
    """Meters per pixel from a saved depth PNG (the agent wrote CARLA's B, G, R bytes)."""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    return V.decode_depth(rgb[..., ::-1])


def route(route_dir, probes):
    """{tick: [[id, pixels], ...]} for one route's frames, and a summary dict."""
    log = glob.glob(os.path.join(route_dir, "pdm_label", "scenes_*.jsonl"))
    if len(log) != 1:
        raise ValueError("{}: expected one Scene log, found {}".format(route_dir, len(log)))
    r, scenes = read_scene_log(log[0])
    probed = probes[r.map_name]
    out = {}
    n = {"frames": 0, "light_before": 0, "light_after": 0, "stop_before": 0, "stop_after": 0,
         "pole_without_mesh": set()}
    for s in scenes:
        if not (s.visible and "camera" in s.visible):
            continue
        d = os.path.join(route_dir, "pdm_label", "frames", str(s.tick))
        with open(os.path.join(d, "camera.json")) as f:
            cam = json.load(f)
        camera_to_world = np.array(cam["camera_to_world"])
        boxes = []
        for light in s.lights:
            boxes += light_boxes(light.id, match(probed["lights"], light.x, light.y, "light"), camera_to_world)
        for sign in s.stop_signs:
            b, missing = stop_boxes(sign.id, match(probed["stop_signs"], sign.x, sign.y, "stop sign"),
                                    camera_to_world, cam["fov"])
            boxes += b
            if missing:
                n["pole_without_mesh"].add(sign.id)
        seen = V.visible_pixels(read_depth(os.path.join(d, "simlingo_front_depth.png")),
                                camera_to_world, cam["fov"], boxes)
        out[str(s.tick)] = [[int(k), int(v)] for k, v in sorted(seen.items())]
        before = dict(map(tuple, s.visible["camera"]))
        lights, stops = {l.id for l in s.lights}, {x.id for x in s.stop_signs}
        n["frames"] += 1
        n["light_before"] += any(before.get(i, 0) >= MIN_PIXELS for i in lights)
        n["light_after"] += any(seen.get(i, 0) >= MIN_PIXELS for i in lights)
        n["stop_before"] += any(before.get(i, 0) >= MIN_PIXELS for i in stops)
        n["stop_after"] += any(seen.get(i, 0) >= MIN_PIXELS for i in stops)
    return out, n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("probe_dir")
    p.add_argument("run_dir")
    args = p.parse_args(argv)
    probes = load_probe(args.probe_dir)
    dirs = sorted(d for d in glob.glob(os.path.join(args.run_dir, "*"))
                  if glob.glob(os.path.join(d, "pdm_label", "scenes_*.jsonl")))
    for d in dirs:
        out, n = route(d, probes)
        with open(os.path.join(d, "pdm_label", "static_visible.json"), "w") as f:
            json.dump(out, f)
        print("route {}: {frames} frames; frames with a light seen {light_before} -> {light_after}, "
              "with a stop sign seen {stop_before} -> {stop_after} (agent's record -> here); "
              "pole signs without a mesh, never in view: {pole_without_mesh}".format(
                  os.path.basename(d), **dict(n, pole_without_mesh=sorted(n["pole_without_mesh"]))),
              flush=True)


if __name__ == "__main__":
    main()
