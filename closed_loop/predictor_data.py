"""The concept predictor's table: per tick, labels on the full and the visible Scene (rule 1), PDM-Lite's labels, distances, odometry and folds.

STAGE4_DESIGN.md, sections 3 and 7. The concept predictor reads only what the
car has: its cameras (later perhaps lidar), speedometer and odometry. So it
learns labels a sensor could support (rule 1): the 15 concepts computed on the
visible Scene, the Scene with every object, light and stop sign removed that
no sensor hit. The ego's own state, its odometry history and the map facts
stay, because the car has them without seeing anything.

    Scene --keep what a sensor hit (visible_scene)--> visible Scene --named_rules--> 53 slots

The labels use named_rules' definitions (concepts_on), the only ones that can
be recomputed on a changed Scene. The four PDM-sourced concepts come from
PDM-Lite's internals, which see everything; rule 2 decides about them, so the
table keeps named_pdm's labels too (pdm), for rule 2's check. That check isn't
built, so the trainer doesn't learn them yet.

Navigation is not an input of the learned concepts (section 7: the route could
tell the predictor which scenario script it is in). So the labels here are
computed without the route's own lane changes: lane_change_required is the
side to pass an obstacle on, and target_lane_free applies only to a bypass.
The deployed side adds the route's lane changes from navigation. Whether the
lane the route changes into is free is not learned yet (open). The pdm labels
leave them out the same way: labels.derive as if the route had no lane change
(pdm_labels). The Scene-log rerun has route lane changes only in its PDM-Lite
labels (from PDM-Lite's planner, on 812 of its 18,730 kept ticks); the camera
label run will log the route's own (Route.lanes).

Visibility. In the camera label run each Scene with saved frames carries
`visible`: per sensor, [id, count] pairs. The camera's are the pixels that show
the object, light or stop sign, from the depth camera (camera_visibility.py).
The label agent counts the actors; the lights' and stop signs' counts come from
<route>/pdm_label/static_visible.json (static_visibility.py, after the run),
which replaces any the agent recorded, and a route with camera frames but no
such file stops the build. A lidar's would be the semantic-lidar points that hit it. An actor is seen
with at least MIN_PIXELS pixels or MIN_POINTS points (rule 1's thresholds,
open; these are the render smoke test's). A run records only the sensors it
had: the first camera run has SimLingo's front camera and no lidar, so its
lidar and both labels stay NaN. The predictor sees a
short clip: the tick's frame and CLIP - 1 earlier ones, CLIP_STEP_S apart
(clip_frames); the table stores each tick's clip (clip_ticks), and the
predictor reads exactly those frames. An actor counts as visible on a tick if
the tick's own frame shows it. The earlier frames give the predictor motion,
not extra objects: an actor seen only in an earlier frame would bring its
current position and speed, which no frame shows, into the label (Codex
review, 2026-12-12; the first version counted any frame of the clip). There are three
modalities: camera, lidar, and both (seen by either). Each predictor learns
the labels of its own inputs.

The visibility ids must be the Scene's ids. The render smoke test checks that
for vehicles and pedestrians only, so the build counts, per sensor and kind
(objects, lights, stop signs), the Scene's ids that a sensor ever saw
(coverage), and stops if a kind is present but never seen on any route: its
ids don't match. A route where a kind is present but never seen is only
listed (never_seen), since an object can also just stay out of view.

Rows are the kept ticks (dataset.load_route: the 5 m end trim and the cut 2 s
before a collision), with the taxonomy experiment's three fold assignments, so
the predictor's held-out routes are the heads'. Ticks without a visibility
record have NaN visible labels; the trainer uses only the rows where its label
set is defined.

Unknown. Computed on the visible Scene alone, a concept whose evidence is out
of view claims its absence: "no light" while the car waits beside a red one,
"lane free" with a car alongside (label audit, 2026-12-12). So a visible label
that differs from the full Scene's is unknown (NaN slots for that concept),
and the camera's target_lane_free=True always is, since the front camera never
sees the passing lane behind the car (unknown_where_hidden). The trainer skips
unknown concepts tick by tick. Deciding which ticks are unknown uses the full
Scene, which is fine for building training labels; it is never an input.

Distances, all on the full Scene, split the predictor's accuracy into bands:
each concept by the distance to what it is about (concept_predictor.DISTANCE_OF).

Output (out_dir): table.npz (see ARRAYS) and manifest.json. The manifest
counts, per modality, the ticks where a concept is unknown: how much the car
can't know.

No CARLA here.
"""

import argparse
import collections
import dataclasses
import glob
import json
import os

import numpy as np

from closed_loop import dataset, extract, labels, schema, taxonomies, taxonomy_data
from closed_loop.geometry import wrap180
from closed_loop.scene import read_scene_log

MODALITIES = ("camera", "lidar", "both")
MIN_PIXELS = 20             # an actor is seen by the cameras with this many pixels (open)
MIN_POINTS = 3              # or by the lidar with this many points (open)
CLIP = 2                    # frames the predictor sees on a tick: its own and CLIP - 1 earlier ones,
CLIP_STEP_S = 0.5           # this far apart; an actor is visible if any of them shows it
DISTANCES = ("binding_gap_m", "dist_to_stop_line_m", "stop_sign_gap_m", "lead_gap_m",
             "vru_gap_m", "obstacle_gap_m")
KINDS = ("objects", "lights", "stop_signs")
HISTORY_SAMPLES = 15        # perceive.HISTORY_S / perceive.HISTORY_STEP_S
SPEED_SCALE, ACCEL_SCALE, YAW_SCALE = 10.0, 5.0, 45.0

ARRAYS = {
    "route": "int64 (N,)", "tick": "int64 (N,)",
    "clip_ticks": "int64 (N, CLIP) the frames the predictor sees on the tick, newest first, "
                  "which its visible labels are computed from; -1: no frame",
    "full": "float32 (N, 53) named_rules slots on the full Scene, without the route's lane changes",
    "visible_camera": "float32 (N, 53) the same on the camera-visible Scene; NaN rows: no visibility record; "
                      "NaN slots of one concept: unknown, what decides it is out of view (unknown_where_hidden)",
    "visible_lidar": "float32 (N, 53) the same on the lidar-visible Scene",
    "visible_both": "float32 (N, 53) the same on the Scene seen by either",
    "pdm": "float32 (N, 53) named_pdm slots (stage 3's labels, 4 concepts from PDM-Lite), "
           "without the route's lane changes",
    "binding_gap_m": "float32 (N,) on the full Scene, NaN if nothing binds",
    "dist_to_stop_line_m": "float32 (N,) NaN if no light", "stop_sign_gap_m": "float32 (N,)",
    "lead_gap_m": "float32 (N,)",
    "vru_gap_m": "float32 (N,) the nearest pedestrian or cyclist in the conflict zone",
    "obstacle_gap_m": "float32 (N,) the obstacle named_rules' bypass_required finds",
    "odometry": "float32 (N, 32) ego speed, acceleration, each history sample's speed and heading change",
    "speed_class": "int64 (N,) PDM-Lite's target", "lateral_action": "int64 (N,) index into labels.LATERAL_ACTIONS",
    "fold_route": "int64 (N,)", "fold_family": "int64 (N,)", "fold_town": "int64 (N,)",
    "family": "str (N,)", "town": "str (N,)",
}


# ---- rule 1 --------------------------------------------------------------------------
def seen_ids(scene, modality):
    """Ids a modality saw on this tick, or None if the tick has no record from its sensors."""
    sensors = ("camera", "lidar") if modality == "both" else (modality,)
    if scene.visible is None or any(s not in scene.visible for s in sensors):
        return None
    camera = {int(i) for i, n in scene.visible.get("camera", []) if n >= MIN_PIXELS}
    lidar = {int(i) for i, n in scene.visible.get("lidar", []) if n >= MIN_POINTS}
    return {"camera": camera, "lidar": lidar, "both": camera | lidar}[modality]


def clip_frames(frame_ticks, ticks, clip=CLIP, step_s=CLIP_STEP_S):
    """(len(ticks), clip) positions in frame_ticks (sorted) of the frames the
    predictor sees on each tick: the latest frame at or before the tick, then at
    or before step_s, 2 step_s, ... earlier (the route's first frame if none)."""
    step = int(round(step_s * dataset.TICK_HZ))
    t = np.asarray(ticks)
    return np.stack([np.maximum(np.searchsorted(frame_ticks, t - k * step, side="right") - 1, 0)
                     for k in range(clip)], 1)


def visible_scene(scene, ids):
    """The Scene with only the objects, lights and stop signs whose id is in ids."""
    return dataclasses.replace(
        scene, objects=[o for o in scene.objects if o.id in ids],
        lights=[l for l in scene.lights if l.id in ids],
        stop_signs=[s for s in scene.stop_signs if s.id in ids])


def unknown_where_hidden(full, vis, modality):
    """The visible Scene's concepts in slot layout, with NaN slots (unknown) for
    each concept whose value differs from the full Scene's: what decides it is
    out of view, and the visible value would claim an absence the sensors never
    checked ("no light" while the car waits beside a red one, "lane free" with
    a car alongside). The camera's target_lane_free=True is unknown too: it
    needs the passing lane up to FREE_BEHIND_M behind the car, which the front
    camera never sees (label audit, 2026-12-12)."""
    x = schema.encode(vis)
    for c in schema.CONCEPTS:
        n = c["name"]
        if vis[n] != full[n] or (modality == "camera" and n == "target_lane_free" and vis[n] is True):
            o = schema._OFFSETS[n]
            x[o:o + len(schema._slot_names(c))] = np.nan
    return x


def concepts_on(scene, path):
    """(concept values, raw values) of named_rules on a Scene, without the route's
    own lane changes (see the module docstring)."""
    raw = extract.concepts_from_scene(scene, path)
    raw, _ = taxonomies.fallback_raw(scene, path, raw, ("none", None))
    return schema.discretize(raw), raw


def pdm_labels(raw, pdm):
    """named_pdm's concept values for a logged tick (dataset.label_tick), as if the
    route had no lane change of its own."""
    concepts, _, _ = dataset.label_tick(raw, dict(pdm, lane_change_dir="none"))
    return concepts


def referent_gaps(scene, path, light_state):
    """(gap to the nearest pedestrian or cyclist in the conflict zone, gap to the
    obstacle to bypass), None where there is none. The first is the extractor's
    own: the binding gap of the Scene with only the pedestrians and cyclists in
    it. The second is the obstacle named_rules' bypass_required finds."""
    vrus = [o for o in scene.objects if o.role in ("pedestrian", "cyclist")]
    raw = extract.concepts_from_scene(dataclasses.replace(scene, objects=vrus, lights=[], stop_signs=[]), path)
    ob = taxonomies.blocking_obstacle(scene, taxonomies.Frame(scene, path), light_state)
    obstacle = None if ob is None else ob[2] - scene.ego.half_length_m - ob[0].half_length_m
    return raw["binding_gap_m"], obstacle


def coverage(scenes, seen):
    """Per sensor the run recorded, and kind: [Scene ids it ever saw, Scene ids
    present], over the ticks with that sensor's records."""
    out = {}
    for m in ("camera", "lidar"):
        if not seen[m]:
            continue
        ever = set().union(*seen[m].values())
        out[m] = {}
        for kind in KINDS:
            present = {e.id for s in scenes if s.tick in seen[m] for e in getattr(s, kind)}
            out[m][kind] = [len(present & ever), len(present)]
    return out


# ---- predictor inputs besides the frames -------------------------------------------
def odometry(scene):
    """The predictor's own-motion inputs (2 + 2 x HISTORY_SAMPLES): ego speed and
    acceleration, then each history sample's speed and the heading change since
    it, newest first. Where the run is younger than the history, the oldest
    sample repeats."""
    ego = scene.ego
    samples = scene.history.samples or [[0.0, ego.x, ego.y, ego.yaw_deg, ego.speed_mps]]
    samples = samples + [samples[-1]] * (HISTORY_SAMPLES - len(samples))
    v = [ego.speed_mps / SPEED_SCALE, ego.accel_mps2 / ACCEL_SCALE]
    for _, _, _, yaw, speed in samples[:HISTORY_SAMPLES]:
        v += [speed / SPEED_SCALE, wrap180(ego.yaw_deg - yaw) / YAW_SCALE]
    return v


# ---- build ---------------------------------------------------------------------------
def route_rows(route_dir):
    """(rows, info) for one route: a dict per kept tick."""
    kept, info = dataset.load_route(route_dir)
    log = glob.glob(os.path.join(route_dir, "pdm_label", "scenes_*.jsonl"))
    if len(log) != 1:
        raise ValueError("{}: expected one Scene log, found {}".format(route_dir, len(log)))
    route, scenes = read_scene_log(log[0])
    framed = [s for s in scenes if s.visible and "camera" in s.visible]
    if framed:
        static = os.path.join(route_dir, "pdm_label", "static_visible.json")
        if not os.path.exists(static):
            raise ValueError("{}: camera frames but no static_visible.json; run "
                             "closed_loop.static_visibility first".format(route_dir))
        with open(static) as f:
            fixed = json.load(f)
        for s in framed:          # the lights' and stop signs' pixels: static_visibility's, not the agent's
            mine = {l.id for l in s.lights} | {x.id for x in s.stop_signs}
            s.visible["camera"] = [e for e in s.visible["camera"] if e[0] not in mine] + fixed[str(s.tick)]
    path = route.path()
    by_tick = {s.tick: s for s in scenes}
    logged = {t: (raw, pdm) for t, raw, pdm in
              dataset.tick_rows(glob.glob(os.path.join(route_dir, "pdm_label", "ticks_*.csv"))[0])}
    seen = {m: {s.tick: seen_ids(s, m) for s in scenes if seen_ids(s, m) is not None} for m in MODALITIES}
    info["coverage"] = coverage(scenes, seen)
    frames = np.array(sorted(seen["camera"]), np.int64)      # the ticks with saved frames
    res = json.load(open(os.path.join(route_dir, "pdm_label", "results.json")))
    rec = res["_checkpoint"]["records"][0]
    info["family"] = taxonomy_data.family_of(rec["scenario_name"])
    info["town"] = rec["town_name"]
    rows = []
    for r in kept:
        scene = by_tick[r["tick"]]
        full, raw = concepts_on(scene, path)
        row = {"tick": r["tick"], "full": schema.encode(full),
               "pdm": schema.encode(pdm_labels(*logged[r["tick"]])),
               "odometry": odometry(scene), "speed_class": r["targets"]["speed_class"],
               "lateral_action": labels.LATERAL_ACTIONS.index(r["targets"]["lateral_action"])}
        raw["vru_gap_m"], raw["obstacle_gap_m"] = referent_gaps(scene, path, raw["light_state"])
        for k in DISTANCES:
            row[k] = np.nan if raw[k] is None else raw[k]
        row["clip_ticks"] = [-1] * CLIP
        if r["tick"] in seen["camera"]:          # the tick has a frame
            row["clip_ticks"] = [int(t) for t in frames[clip_frames(frames, [r["tick"]])[0]]]
            for m in MODALITIES:
                if not all(t in seen[m] for t in row["clip_ticks"]):
                    continue
                ids = seen[m][r["tick"]]         # what the tick's own frame shows
                vis, _ = concepts_on(visible_scene(scene, ids), path)
                row["visible_" + m] = unknown_where_hidden(full, vis, m)
        rows.append(row)
    return rows, info


def unknowns(visible):
    """Per concept, the ticks with visible labels where it is unknown (its slots
    NaN, unknown_where_hidden), over the rows that have visible labels."""
    has = ~np.isnan(visible).all(1)
    v = visible[has]
    return {"ticks": int(has.sum()),
            "unknown": {c["name"]: int(np.isnan(v[:, schema._OFFSETS[c["name"]]]).sum())
                        for c in schema.CONCEPTS}}


def build(run_dir, out_dir, seed=taxonomy_data.SEED, log=print):
    route_dirs = sorted(d for d in glob.glob(os.path.join(run_dir, "*"))
                        if glob.glob(os.path.join(d, "pdm_label", "scenes_*.jsonl")))
    if not route_dirs:
        raise ValueError("no <route>/pdm_label/scenes_*.jsonl under " + run_dir)
    routes, infos = {}, {}
    for d in route_dirs:
        rid = int(os.path.basename(d))
        routes[rid], infos[rid] = route_rows(d)
        log("route {} {} {}: {} ticks, {} with visibility".format(
            rid, infos[rid]["town"], infos[rid]["family"], len(routes[rid]),
            sum("visible_camera" in r for r in routes[rid])))
    # the taxonomy experiment's folds (taxonomy_data.build)
    f_route = dataset.assign_folds(infos, dataset.N_FOLDS, seed)
    f_family = taxonomy_data.assign_groups({i["family"] for i in infos.values()},
                                           taxonomy_data.N_FAMILY_FOLDS, seed)
    towns = sorted({i["town"] for i in infos.values()})
    # sensor ids must be Scene ids: a kind present but never seen means they aren't
    recorded = sorted({m for i in infos.values() for m in i["coverage"]})
    cover = {m: {k: [sum(i["coverage"][m][k][j] for i in infos.values() if m in i["coverage"])
                     for j in (0, 1)] for k in KINDS} for m in recorded}
    never = ["{} {}".format(m, k) for m in cover for k, (n_seen, n) in cover[m].items() if n and not n_seen]
    if never:
        raise ValueError("no sensor id ever matched these Scene ids, so the sensors' ids "
                         "aren't the Scene's: " + ", ".join(never))
    never_seen = ["route {} {} {}".format(r, m, k) for r in sorted(infos)
                  for m, c in infos[r]["coverage"].items() for k, (n_seen, n) in c.items() if n and not n_seen]
    if never_seen:
        log("present on frames but never seen (out of view, or ids that don't match): " + ", ".join(never_seen))
    for rid, i in infos.items():
        i.update({"fold_route": f_route[rid], "fold_family": f_family[i["family"]],
                  "fold_town": towns.index(i["town"])})

    cols = collections.defaultdict(list)
    no_label = np.full(schema.N_SLOTS, np.nan, np.float32)
    for rid in sorted(routes):
        i = infos[rid]
        for r in routes[rid]:
            cols["route"].append(rid)
            for k in ("tick", "clip_ticks", "full", "pdm", "odometry", "speed_class", "lateral_action") + DISTANCES:
                cols[k].append(r[k])
            for m in MODALITIES:
                cols["visible_" + m].append(r.get("visible_" + m, no_label))
            for k in ("fold_route", "fold_family", "fold_town", "family", "town"):
                cols[k].append(i[k])
    a = {}
    for k in ARRAYS:
        if k in ("family", "town"):
            a[k] = np.asarray(cols[k], dtype=str)
        elif ARRAYS[k].startswith("int64"):
            a[k] = np.asarray(cols[k], np.int64)
        else:
            a[k] = np.asarray(cols[k], np.float32)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "table.npz"), **a)
    manifest = {
        "run_dir": os.path.abspath(run_dir), "seed": seed, "schema_hash": dataset.schema_hash(),
        "arrays": ARRAYS, "ticks": int(len(a["route"])),
        "visibility": {"min_pixels": MIN_PIXELS, "min_points": MIN_POINTS, "clip": CLIP,
                       "clip_step_s": CLIP_STEP_S, "coverage": cover, "never_seen": never_seen},
        "hidden": {m: unknowns(a["visible_" + m]) for m in MODALITIES},
        "routes": {str(r): infos[r] for r in sorted(infos)},
        "folds": {k: {str(f): sorted(int(r) for r, i in infos.items() if i[k] == f)
                      for f in sorted({i[k] for i in infos.values()})}
                  for k in ("fold_route", "fold_family", "fold_town")},
        "towns": towns,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    return a, manifest


def summary(m):
    lines = ["{} ticks".format(m["ticks"])]
    for mod, h in m["hidden"].items():
        if not h["ticks"]:
            lines.append("{}: no visibility records".format(mod))
            continue
        unknown = ", ".join("{} {}".format(c, n) for c, n in h["unknown"].items() if n)
        lines.append("{}: {} ticks with visibility; unknown (what decides it out of view): {}".format(
            mod, h["ticks"], unknown or "none"))
    for mod, c in m["visibility"]["coverage"].items():
        lines.append("{} saw, of the Scene's ids: {}".format(
            mod, ", ".join("{} {}/{}".format(k, a, b) for k, (a, b) in c.items())))
    if m["visibility"]["never_seen"]:
        lines.append("present but never seen: " + ", ".join(m["visibility"]["never_seen"]))
    for fold in ("fold_route", "fold_family", "fold_town"):
        lines.append("{}: {}".format(fold, {f: len(r) for f, r in m["folds"][fold].items()}))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir")
    p.add_argument("out_dir")
    p.add_argument("--seed", type=int, default=taxonomy_data.SEED)
    args = p.parse_args(argv)
    _, m = build(args.run_dir, args.out_dir, args.seed)
    print(summary(m))


if __name__ == "__main__":
    main()
