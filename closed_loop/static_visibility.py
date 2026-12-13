"""Traffic-light and stop-sign visibility for a camera label run, from its saved depth frames
(rule 1, STAGE4_DESIGN.md section 3).

The label agent counts the camera pixels of the actors that move. Lights and
stop signs don't, so their boxes come from a probe of each town
(scripts/probe_static.py), and their pixels are counted here, after the run,
from each saved frame's depth image and camera pose (camera_visibility):
- a light: the pixels on its heads whose lamps face the camera
  (camera_visibility.faces). A head seen from the side or the back, as when
  the car waits beside the pole, shows no colour;
- a stop sign: what the world shows of it. CARLA's OpenDRIVE records (the
  probe lists them per stop) say whether a STOP is painted on the road
  (Stencil_STOP); the paint has no mesh, and depth can't tell paint from
  asphalt, so only the record says the paint is there. A painted stop counts
  by the road its STOP is on (camera_visibility.stop_marking). A pole sign
  counts by its own mesh (a level object named stop within SIGN_M of the sign
  actor). A stop's records are those on its own lane (the probe finds them
  along the lane), or, where the lane search finds none, those within OWN_M
  of the sign actor: a neighbouring stop's records are 3.3 m or more away
  (probe of 2026-12-12), so they can't mark it. A stop with neither paint nor
  a mesh (Town05 has two, invisible in the frames that face them) has nothing
  to see and is never seen; each route's summary lists them.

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
PAINTED = "Stencil_STOP"   # the record of a STOP painted on the road (CARLA survey; pole signs are Sign_Stop)
OWN_M = 1.5             # a stop's records, where its lane search finds none: this close to the sign actor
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


def stop_boxes(sign_id, probed):
    """The road a painted stop's STOP is on, and the stop's sign mesh: whichever
    it has. Empty if it has neither."""
    records = probed["lane_records"] or [r for r in probed["records"] if r["distance_m"] <= OWN_M]
    out = []
    if any(r["name"] == PAINTED for r in records):
        out.append(V.stop_marking(sign_id, probed["x"], probed["y"], probed["z"],
                                  probed["lane_yaw_deg"], probed["lane_width_m"]))
    out += [V.box(sign_id, np.array(o["box_to_world"]), o["extent"]) for o in probed["nearby"]
            if o["distance_m"] <= SIGN_M and "stop" in o["name"].lower()]
    return out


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
         "nothing_to_see": set()}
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
            b = stop_boxes(sign.id, match(probed["stop_signs"], sign.x, sign.y, "stop sign"))
            boxes += b
            if not b:
                n["nothing_to_see"].add(sign.id)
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
              "stop signs with no paint and no sign, never seen: {nothing_to_see}".format(
                  os.path.basename(d), **dict(n, nothing_to_see=sorted(n["nothing_to_see"]))),
              flush=True)


if __name__ == "__main__":
    main()
