"""Survey of what CARLA can give deterministically, for choosing concept labels beyond the current ones
(STAGE4_DESIGN.md section 4).

For every map the given runs' Scene logs name, it loads the map and records,
without rendering and without traffic:
- level objects: how many of each semantic tag (World.get_environment_objects;
  the tags are the semantic camera's classes), and the most common names per
  tag, with the names' trailing numbers stripped;
- OpenDRIVE landmarks (Map.get_all_landmarks): signs and signals by type and
  name, with example values, units and texts (stop, yield, speed limit, ...);
- crosswalks (Map.get_crosswalks): how many polygon points;
- lanes, every WAYPOINT_M along the map (Map.generate_waypoints): lane types,
  lane-change permissions, left and right lane markings (type and colour),
  lane widths, and junctions;
- traffic lights: how many, group sizes, and their green, yellow and red times.
Once for the server, the vehicle and walker blueprints: every attribute's
values and how many blueprints have each (body type, wheels, lights, age, ...),
and the names of the vehicle light states and semantic tags.

What it can't see: anything that only exists while a route runs (other
vehicles' brake and indicator lights, walkers' paths, the route's weather);
those are read per tick in the label agent if a concept needs them.

Writes <out_dir>/survey_<town>.json and survey_blueprints.json, and prints a
digest.

    python closed_loop/scripts/survey_carla.py <out_dir> <run_dir> [<run_dir> ...]

Python 3.7 and carla==0.9.15; any CARLA server (no rendering needed).
"""

import argparse
import collections
import glob
import json
import os
import re
import time

import carla

WAYPOINT_M = 2.0        # lane statistics from a waypoint every this many meters
TOP_NAMES = 15          # most common names kept per semantic tag


def maps_in(run_dirs):
    """The map names the runs' Scene logs were recorded on (as probe_static.py)."""
    names = set()
    for run in run_dirs:
        for log in glob.glob(os.path.join(run, "*", "pdm_label", "scenes_*.jsonl")):
            with open(log) as f:
                names.add(json.loads(f.readline())["map_name"])
    return sorted(names)


def stem(name):
    """A level object's name without its trailing instance numbers."""
    return re.sub(r"[_\d]+$", "", re.sub(r"_\d+(_|$)", "_", name)).rstrip("_")


def counts(values):
    return dict(collections.Counter(values).most_common())


def town(world):
    cmap = world.get_map()
    objects = world.get_environment_objects()
    by_tag = collections.defaultdict(list)
    for o in objects:
        by_tag[str(o.type)].append(stem(o.name))
    landmarks = cmap.get_all_landmarks()
    signs = collections.defaultdict(list)
    for lm in landmarks:
        signs[(lm.type, lm.name)].append(lm)
    wps = cmap.generate_waypoints(WAYPOINT_M)
    junctions = {w.junction_id for w in wps if w.is_junction}
    lights = world.get_actors().filter("*traffic_light*")
    return {
        "objects_per_tag": {t: len(v) for t, v in sorted(by_tag.items())},
        "object_names_per_tag": {t: dict(collections.Counter(v).most_common(TOP_NAMES))
                                 for t, v in sorted(by_tag.items())},
        "landmarks": [{"type": t, "name": n, "count": len(v),
                       "values": sorted({round(lm.value, 1) for lm in v})[:10],
                       "units": sorted({str(lm.unit) for lm in v}), "texts": sorted({lm.text for lm in v})[:10],
                       "sub_types": sorted({lm.sub_type for lm in v})[:10],
                       "dynamic": sorted({lm.is_dynamic for lm in v})}
                      for (t, n), v in sorted(signs.items(), key=lambda kv: -len(kv[1]))],
        "crosswalk_points": len(cmap.get_crosswalks()),
        "waypoints": len(wps),
        "lane_type": counts(str(w.lane_type) for w in wps),
        "lane_change": counts(str(w.lane_change) for w in wps),
        "left_marking": counts("{} {}".format(w.left_lane_marking.type, w.left_lane_marking.color) for w in wps),
        "right_marking": counts("{} {}".format(w.right_lane_marking.type, w.right_lane_marking.color) for w in wps),
        "lane_width_m": counts(round(w.lane_width, 1) for w in wps),
        "in_junction_share": round(sum(w.is_junction for w in wps) / max(1, len(wps)), 3),
        "junctions": len(junctions),
        "traffic_lights": len(lights),
        "light_group_sizes": counts(len(tl.get_group_traffic_lights()) for tl in lights),
        "light_times_s": counts("green {:.0f} yellow {:.0f} red {:.0f}".format(
            tl.get_green_time(), tl.get_yellow_time(), tl.get_red_time()) for tl in lights),
    }


def value(attribute):
    """A blueprint attribute's value; as_str() refuses bool, int and float attributes."""
    for cast in (attribute.as_str, attribute.as_bool, attribute.as_int, attribute.as_float):
        try:
            return cast()
        except RuntimeError:
            pass
    return str(attribute)


def blueprints(world):
    out = {}
    for kind in ("vehicle", "walker", "static.prop"):
        attrs = collections.defaultdict(collections.Counter)
        bps = world.get_blueprint_library().filter(kind + ".*")
        for bp in bps:
            for a in bp:
                if a.id in ("role_name", "color", "driver_id"):
                    continue
                attrs[a.id][str(a.recommended_values or value(a))] += 1
        out[kind] = {"blueprints": len(bps), "attributes": {k: dict(v.most_common(20)) for k, v in attrs.items()}}
    out["vehicle_light_states"] = [n for n in dir(carla.VehicleLightState) if not n.startswith("_")]
    out["semantic_tags"] = [n for n in dir(carla.CityObjectLabel) if not n.startswith("_")]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out_dir")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--wait_s", type=float, default=900.0)
    args = p.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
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

    bp = blueprints(client.get_world())
    with open(os.path.join(args.out_dir, "survey_blueprints.json"), "w") as f:
        json.dump(bp, f, indent=1)
    for kind in ("vehicle", "walker"):
        print("{}: {} blueprints; attributes {}".format(kind, bp[kind]["blueprints"], {
            k: v for k, v in bp[kind]["attributes"].items()
            if k in ("base_type", "special_type", "number_of_wheels", "has_lights", "age", "generation")}),
            flush=True)
    for name in maps_in(args.run_dirs):
        t = name.split("/")[-1]
        s = dict(town(client.load_world(t)), map_name=name)
        with open(os.path.join(args.out_dir, "survey_{}.json".format(t)), "w") as f:
            json.dump(s, f, indent=1)
        print("{}: objects per tag {}".format(t, s["objects_per_tag"]), flush=True)
        print("  RoadLines names {}".format(s["object_names_per_tag"].get("RoadLines", {})), flush=True)
        print("  landmarks {}".format([(lm["type"], lm["name"], lm["count"]) for lm in s["landmarks"]]), flush=True)
        print("  crosswalk points {}, junctions {}, lights {} (groups {}), markings left {}".format(
            s["crosswalk_points"], s["junctions"], s["traffic_lights"], s["light_group_sizes"],
            s["left_marking"]), flush=True)


if __name__ == "__main__":
    main()
