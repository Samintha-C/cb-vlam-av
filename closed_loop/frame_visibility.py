"""What SimLingo sees on each saved frame of a camera label run: every actor's, light's and stop sign's
pixels, counted again from the frame's depth image, in the rows SimLingo reads (rule 1,
STAGE4_DESIGN.md section 3).

SimLingo cuts off the bottom of the camera image before reading it
(camera_visibility.simlingo_rows: 359 of 512 rows). The label agent counted
pixels on the whole image, so an object seen only in the bottom strip, such
as a STOP painted just in front of the car, was labelled visible though
SimLingo never sees it. This script counts every box again on each saved
frame (its depth image and camera pose, camera_visibility), on the whole image
and in SimLingo's rows:
- vehicles, pedestrians and props: the label agent counted them live, with
  CARLA's own boxes, on the whole image. Their count here is that live count
  minus the pixels below SimLingo's rows, which come from boxes rebuilt from
  the Scene log (actor_boxes). The log keeps each actor's origin, yaw and
  half-sizes, not CARLA's box offset (the agent placed each box at
  bounding_box.location) or tilt, so a rebuilt box is centred half its height
  above the origin (a pedestrian's origin is its centre). That is where
  CARLA's box sits for vehicles and pedestrians, whose rebuilt boxes
  reproduce the live count to the pixel on the camera check frames
  (2026-12-14). A mesh prop's box sits elsewhere, so a matching count can't
  vouch for where its pixels are: props keep the live count, bottom strip
  included. Vehicles and pedestrians are cut where the rebuilt box
  reproduces the live count on that frame (within AGREE_PX or AGREE_SHARE,
  rebuilt_agrees; pitch and roll aren't in the log) and keep it uncut
  elsewhere. The summary counts the (frame, actor) pairs left uncut;
- lights and stop signs don't move, so the agent didn't count them. Their
  boxes come from a probe of each town (scripts/probe_static.py), and their
  count is the recount in SimLingo's rows:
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
nothing stops the script. Writes <route>/pdm_label/frame_visible.json,
{"rows": rows counted, "frames": {tick: [[id, pixels], ...]}} for every tick
with a frame, the counts in SimLingo's rows; predictor_data uses it in place
of the Scene's own record.

    python -m closed_loop.frame_visibility <probe_dir> <run_dir>

numpy and Pillow (to read the depth PNGs).
"""

import argparse
import collections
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
MIN_PIXELS = 20         # for the printed summary only (predictor_data's threshold)
AGREE_PX = 20           # a rebuilt box agrees with the live count within this many pixels
AGREE_SHARE = 0.1       # or this share of the live count (pitch and roll aren't in the log)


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


def actor_boxes(scene):
    """Boxes for the Scene's vehicles, pedestrians and props, as the label agent
    builds them (pdm_label_agent._save_frame), from what the log keeps: the box
    centre half its height above the actor's origin, except a pedestrian's,
    whose origin is its centre."""
    out = []
    for o in scene.objects:
        lift = 0.0 if o.role == "pedestrian" else o.half_height_m
        out.append(V.box(o.id, V.pose(o.x, o.y, o.z + lift, o.yaw_deg),
                         (o.half_length_m, o.half_width_m, o.half_height_m), V.FLOOR_CUT_M))
    return out


def rebuilt_agrees(live, whole):
    """Whether a box rebuilt from the Scene log counts what CARLA's own box did on the whole image."""
    return abs(whole - live) <= max(AGREE_PX, AGREE_SHARE * live)


def route(route_dir, probes):
    """{tick: [[id, pixels], ...]} in SimLingo's rows for one route's frames,
    and a summary dict (counts of frames or of (frame, actor) pairs)."""
    log = glob.glob(os.path.join(route_dir, "pdm_label", "scenes_*.jsonl"))
    if len(log) != 1:
        raise ValueError("{}: expected one Scene log, found {}".format(route_dir, len(log)))
    r, scenes = read_scene_log(log[0])
    probed = probes[r.map_name]
    out = {}
    n = collections.Counter()
    nothing_to_see = set()
    for s in scenes:
        if not (s.visible and "camera" in s.visible):
            continue
        d = os.path.join(route_dir, "pdm_label", "frames", str(s.tick))
        with open(os.path.join(d, "camera.json")) as f:
            cam = json.load(f)
        camera_to_world = np.array(cam["camera_to_world"])
        boxes = actor_boxes(s)
        for light in s.lights:
            boxes += light_boxes(light.id, match(probed["lights"], light.x, light.y, "light"), camera_to_world)
        for sign in s.stop_signs:
            b = stop_boxes(sign.id, match(probed["stop_signs"], sign.x, sign.y, "stop sign"))
            boxes += b
            if not b:
                nothing_to_see.add(sign.id)
        depth = read_depth(os.path.join(d, "simlingo_front_depth.png"))
        whole = V.visible_pixels(depth, camera_to_world, cam["fov"], boxes)
        seen = V.visible_pixels(depth, camera_to_world, cam["fov"], boxes, rows=V.simlingo_rows(cam["height"]))
        live = dict(map(tuple, s.visible["camera"]))       # the agent's count, CARLA's own boxes
        n["frames"] += 1
        for o in s.objects:
            kind = "prop" if o.role == "static_obstacle" else "actor"
            lv, wh = live.get(o.id, 0), whole.get(o.id, 0)
            agrees = kind == "actor" and rebuilt_agrees(lv, wh)
            kept = max(0, lv - (wh - seen.get(o.id, 0))) if agrees else lv
            seen[o.id] = kept
            n[kind + "_live"] += lv >= MIN_PIXELS
            n[kind + "_whole"] += wh >= MIN_PIXELS
            n[kind + "_both"] += lv >= MIN_PIXELS and wh >= MIN_PIXELS
            n[kind + "_rows"] += kept >= MIN_PIXELS
            n[kind + "_uncut"] += lv >= MIN_PIXELS and not agrees
        for kind, ids in (("light", [l.id for l in s.lights]), ("stop", [x.id for x in s.stop_signs])):
            n[kind + "_whole"] += any(whole.get(i, 0) >= MIN_PIXELS for i in ids)
            n[kind + "_rows"] += any(seen.get(i, 0) >= MIN_PIXELS for i in ids)
        out[str(s.tick)] = [[int(k), int(v)] for k, v in sorted(seen.items()) if v]
    return out, n, nothing_to_see


SUMMARY = ("{frames} frames. (frame, actor) pairs seen, vehicles and pedestrians: live {actor_live}, "
           "rebuilt boxes on the whole image {actor_whole}, both {actor_both}, in SimLingo's rows "
           "{actor_rows}, left uncut (rebuilt box disagrees) {actor_uncut}; props (never cut): "
           "{prop_live}, {prop_whole}, {prop_both}, {prop_rows}, {prop_uncut}. Frames with a light seen: whole "
           "image {light_whole}, SimLingo's rows {light_rows}; with a stop sign seen: {stop_whole}, "
           "{stop_rows}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("probe_dir")
    p.add_argument("run_dir")
    args = p.parse_args(argv)
    probes = load_probe(args.probe_dir)
    dirs = sorted(d for d in glob.glob(os.path.join(args.run_dir, "*"))
                  if glob.glob(os.path.join(d, "pdm_label", "scenes_*.jsonl")))
    total = collections.Counter()
    for d in dirs:
        out, n, nothing_to_see = route(d, probes)
        if not out:
            continue
        rows = V.simlingo_rows(json.load(open(os.path.join(
            d, "pdm_label", "frames", next(iter(out)), "camera.json")))["height"])
        with open(os.path.join(d, "pdm_label", "frame_visible.json"), "w") as f:
            json.dump({"rows": rows, "frames": out}, f)
        total.update(n)
        print("route {}: {}. Stop signs with no paint and no sign, never seen: {}".format(
            os.path.basename(d), SUMMARY.format_map(n), sorted(nothing_to_see)), flush=True)
    print("all routes: " + SUMMARY.format_map(total), flush=True)


if __name__ == "__main__":
    main()
