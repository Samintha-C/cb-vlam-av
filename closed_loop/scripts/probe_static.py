"""Probe of each town's traffic lights and stop signs, for the camera label run's visibility
(STAGE4_DESIGN.md section 3; static_visibility.py reads its output).

Lights and stop signs don't move, so their boxes are read once per town
instead of on every tick of the label run. For every map that the given runs'
Scene logs name, it loads the map and writes <out_dir>/static_<town>.json:
- lights: the pole (where the Scene puts Light.x, y), the box around each head
  (TrafficLight.get_light_boxes, in world coordinates), and the direction of
  the lanes the light controls (its stop waypoints, found as
  perceive.light_stop_waypoints finds them; the lamps face against it);
- stop signs: the stop point (where the Scene puts StopSign.x, y, z, found as
  perceive.py finds it), its lane's direction and width, and every level object
  within NEARBY_M of the sign actor or of the stop point, with its name, semantic
  tag and box: the sign's own mesh (BP_Stop*); and the map's own stop records
  that apply to its lane (OpenDRIVE signals of type 206 that
  Waypoint.get_landmarks_of_type finds along the lane, from LANE_BACK_M before
  the stop point to LANE_AHEAD_M past it), whose names say what the stop is:
  Stencil_STOP, painted on the road (the paint has no mesh of its own), or
  Sign_Stop, a sign on a pole. For the log, also every type-206 record within
  NEARBY_M, whatever its lane.

Prints, per town, how many lights have head boxes and which nearby object
names mention "stop": the run's log is the check that the probe found what
static_visibility.py needs.

    python closed_loop/scripts/probe_static.py <out_dir> <run_dir> [<run_dir> ...]

Python 3.7, numpy and carla==0.9.15; any CARLA server (no rendering needed).
"""

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import carla  # noqa: E402

from closed_loop import perceive  # noqa: E402

NEARBY_M = 8.0          # level objects this close to a stop sign actor are listed
LANE_BACK_M = 10.0      # a stop's own records: searched along its lane from this far before the stop point
LANE_AHEAD_M = 20.0     # ... for this far (to 10 m past it)


def matrix(tf):
    return [list(r) for r in tf.get_matrix()]


def box(bb):
    """A box in world coordinates (location and rotation in world space)."""
    return {"box_to_world": matrix(carla.Transform(bb.location, bb.rotation)),
            "extent": [bb.extent.x, bb.extent.y, bb.extent.z]}


def maps_in(run_dirs):
    """The map names the runs' Scene logs were recorded on."""
    names = set()
    for run in run_dirs:
        for log in glob.glob(os.path.join(run, "*", "pdm_label", "scenes_*.jsonl")):
            with open(log) as f:
                names.add(json.loads(f.readline())["map_name"])
    return sorted(names)


def record(lm, a, p):
    return {"name": lm.name, "id": lm.id, "road_id": lm.road_id,
            "x": lm.transform.location.x, "y": lm.transform.location.y,
            "z": lm.transform.location.z, "yaw_deg": lm.transform.rotation.yaw,
            "width_m": lm.width, "height_m": lm.height,
            "distance_m": lm.transform.location.distance(a),
            "from_stop_point_m": lm.transform.location.distance(p)}


def lane_records(wp, a, p):
    """The type-206 records that apply to the stop point's lane, near the stop point."""
    found = {}
    for start in wp.previous(LANE_BACK_M) or [wp]:
        for lm in start.get_landmarks_of_type(LANE_AHEAD_M, "206", False):
            r = record(lm, a, p)
            found[(r["id"], r["name"], round(r["x"], 1), round(r["y"], 1))] = r
    return sorted(found.values(), key=lambda r: r["from_stop_point_m"])


def probe(world):
    cmap = world.get_map()
    lights = []
    for tl in world.get_actors().filter("*traffic_light*"):
        loc = tl.get_location()
        lights.append({"id": tl.id, "x": loc.x, "y": loc.y, "z": loc.z,
                       "lane_yaw_deg": [w.transform.rotation.yaw
                                        for w in perceive.light_stop_waypoints(tl, cmap)],
                       "heads": [box(bb) for bb in tl.get_light_boxes()]})
    objects = world.get_environment_objects()
    records = [lm for lm in cmap.get_all_landmarks() if lm.type == "206"]
    stops = []
    for s in world.get_actors().filter("traffic.stop"):
        a = s.get_location()
        wp = cmap.get_waypoint(s.get_transform().transform(s.trigger_volume.location))
        p = wp.transform.location
        near = [dict(box(o.bounding_box), name=o.name, type=str(o.type), id=o.id,
                     distance_m=o.bounding_box.location.distance(a),
                     from_stop_point_m=o.bounding_box.location.distance(p))
                for o in objects if min(o.bounding_box.location.distance(a),
                                        o.bounding_box.location.distance(p)) <= NEARBY_M]
        recs = [record(lm, a, p) for lm in records
                if min(lm.transform.location.distance(a), lm.transform.location.distance(p)) <= NEARBY_M]
        stops.append({"id": s.id, "actor": [a.x, a.y, a.z], "x": p.x, "y": p.y, "z": p.z,
                      "lane_yaw_deg": wp.transform.rotation.yaw, "lane_width_m": wp.lane_width,
                      "road_id": wp.road_id,
                      "nearby": sorted(near, key=lambda o: o["distance_m"]),
                      "records": sorted(recs, key=lambda r: r["distance_m"]),
                      "lane_records": lane_records(wp, a, p)})
    return {"lights": lights, "stop_signs": stops}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out_dir")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--wait_s", type=float, default=900.0)
    args = p.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    names = maps_in(args.run_dirs)
    print("maps:", " ".join(names), flush=True)

    t0 = time.time()
    while True:
        try:
            client = carla.Client(args.host, args.port)
            client.set_timeout(20.0)
            client.get_server_version()
            client.set_timeout(600.0)
            break
        except RuntimeError as exc:
            if time.time() - t0 > args.wait_s:
                raise
            print("waiting for the server ({:.0f} s): {}".format(time.time() - t0, exc), flush=True)
            time.sleep(15)

    for name in names:
        town = name.split("/")[-1]
        world = client.load_world(town)
        out = dict(probe(world), map_name=name)
        with open(os.path.join(args.out_dir, "static_{}.json".format(town)), "w") as f:
            json.dump(out, f)
        lights, stops = out["lights"], out["stop_signs"]
        names_near = sorted({o["name"] for s in stops for o in s["nearby"] if "stop" in o["name"].lower()})
        print("{}: {} lights ({} without head boxes, {} without stop waypoints); {} stop signs, "
              "{} with a nearby object named stop: {}".format(
                  town, len(lights), sum(not l["heads"] for l in lights),
                  sum(not l["lane_yaw_deg"] for l in lights), len(stops),
                  sum(any("stop" in o["name"].lower() for o in s["nearby"]) for s in stops),
                  names_near[:10]), flush=True)
        for s in stops:
            print("  stop {}: its lane's records {}; all records near {}; stop meshes {}".format(s["id"], [
                (r["name"], round(r["distance_m"], 1), round(r["from_stop_point_m"], 1))
                for r in s["lane_records"]], [
                (r["name"], round(r["distance_m"], 1), round(r["from_stop_point_m"], 1)) for r in s["records"]], [
                (o["name"], round(o["distance_m"], 1)) for o in s["nearby"] if "stop" in o["name"].lower()]),
                flush=True)


if __name__ == "__main__":
    main()
