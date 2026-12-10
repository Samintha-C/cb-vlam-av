"""Training set for the learned concept head (stage 3), from PDM-Lite label runs.

Input: one label run (naut/closed-loop-labels.yaml), i.e.
    <run>/<route_id>/pdm_label/ticks_*.csv   (pdm_label_agent.py)
    <run>/<route_id>/pdm_label/results.json  (the Bench2Drive evaluator)

Per tick:
    raw (the extractor's measurements) + PDM-Lite's state
      -> labels.derive  -> expert concepts + targets
      -> schema.discretize -> schema.encode -> 53-slot concept vector
The head's inputs are the concept vector, plus ego speed and acceleration for
the with-speed ablation. Its targets are a speed class (labels.SPEED_EDGES_KMH)
and a lateral action (labels.LATERAL_ACTIONS).

Ticks dropped:
- the last END_TRIM_M of each route. Many Bench2Drive routes end just before
  a junction, and PDM-Lite waits there behind a car or a red light until the
  route is scored complete. The extractor only looks along the route, so
  nothing past its end shows up in the concepts: in the 2026-12-09 run, 4,800
  of 5,837 stop ticks with binding none were in the last 5 m.
- from PRE_COLLISION_S before a collision to the end of the route. PDM-Lite's
  labels there led into the crash, and after it the car often sits braking
  until the route times out (route 28099: 3,800 ticks of "brake").

Stop audit: for every tick where PDM-Lite stops (speed class 0), the
manifest crosses PDM-Lite's reason (pdm_stop_reason) with our
binding_constraint. A stop with binding none is one the head cannot explain
from the concepts; the extractor, not the head, has to fix those.

Splits are by route, never by tick: neighbouring ticks are near-duplicates.
Routes are assigned to N_FOLDS folds, stratified so lateral routes (any lane
change or route shift) are spread across folds; fold 0 is test, fold 1 val,
the rest train. A training script can instead rotate folds for
cross-validation, since 44 routes make one test split noisy.

Output (out_dir):
    dataset.npz    arrays, one row per kept tick (see ARRAYS)
    ticks.csv      the same rows, human-readable, for inspection
    manifest.json  per-route info, class counts per split, constants, schema
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np

from closed_loop import labels, schema

csv.field_size_limit(sys.maxsize)

TICK_HZ = 20.0
PRE_COLLISION_S = 2.0
END_TRIM_M = 5.0
COLLISION_KEYS = ("collisions_vehicle", "collisions_pedestrian", "collisions_layout")
COLLISION_MATCH_M = 1.0      # a collision is placed at the first tick this close
                             # (ticks are < 1 m apart below 72 km/h)
N_FOLDS = 5
SEED = 1234

ARRAYS = {
    "concepts": "float32 (N, schema.N_SLOTS) encoded concept slots",
    "ego_speed_mps": "float32 (N,)",
    "ego_accel_mps2": "float32 (N,)",
    "speed_class": "int64 (N,) labels.SPEED_EDGES_KMH class",
    "target_speed_kmh": "float32 (N,) PDM-Lite target, 0 when braking",
    "lateral_action": "int64 (N,) index into labels.LATERAL_ACTIONS",
    "route": "int64 (N,) route id",
    "tick": "int64 (N,) tick within the route",
    "split": "U5 (N,) train | val | test",
    "fold": "int64 (N,) route fold",
}


def schema_hash():
    blob = json.dumps({"concepts": schema.CONCEPTS, "slots": schema.SLOT_NAMES,
                       "speed_edges": labels.SPEED_EDGES_KMH,
                       "lateral": labels.LATERAL_ACTIONS}, sort_keys=True)
    return "sha256:" + hashlib.sha256(blob.encode()).hexdigest()


# ---- one route ---------------------------------------------------------------
def collisions(results):
    """[(kind, x, y)] for every collision in a results.json record."""
    out = []
    for rec in results.get("_checkpoint", {}).get("records", []):
        inf = rec.get("infractions", {})
        for k in COLLISION_KEYS:
            for msg in inf.get(k, []):
                m = re.search(r"x=(-?[\d.]+), y=(-?[\d.]+)", msg)
                if m:
                    out.append((k, float(m.group(1)), float(m.group(2))))
    return out


def route_info(results):
    recs = results.get("_checkpoint", {}).get("records", [])
    if not recs:
        return {"status": "missing", "driving_score": None, "scenario": ""}
    r = recs[0]
    return {"status": r.get("status", ""),
            "driving_score": r.get("scores", {}).get("score_composed"),
            "scenario": r.get("scenario_name", "")}


def collision_tick(xy, hits):
    """First tick at a collision location (None if no collision)."""
    first = None
    for _, cx, cy in hits:
        d = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
        near = np.flatnonzero(d <= COLLISION_MATCH_M)
        t = int(near[0]) if len(near) else int(np.argmin(d))
        first = t if first is None else min(first, t)
    return first


def pdm_stop_reason(pdm):
    """Why PDM-Lite cut its speed this tick, in binding_constraint's terms."""
    def on(k):
        return str(pdm.get(k)) in ("1", "True", "true")
    if on("light_hazard"):
        return "red_light"
    if on("stop_sign_hazard"):
        return "stop_sign"
    if on("walker_hazard"):
        return "vru"
    if on("vehicle_hazard"):
        return "vehicle_hazard"
    t = pdm.get("reduced_type") or ""
    for prefix, kind in (("traffic.traffic_light", "red_light"), ("traffic.stop", "stop_sign"),
                         ("walker.", "vru"), ("vehicle.", "lead_vehicle"),
                         ("static.", "static_obstacle")):
        if t.startswith(prefix):
            return kind
    return "other" if t else "none"


def tick_rows(csv_path):
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            raw = json.loads(row["raw_json"])
            pdm = {k[4:]: v for k, v in row.items() if k.startswith("pdm_")}
            yield int(row["tick"]), raw, pdm


def label_tick(raw, pdm):
    """(concept values, targets, notes) for one logged tick."""
    expert, targets, notes = labels.derive(raw, pdm)
    raw = dict(raw)
    raw.update(expert)
    return schema.discretize(raw), targets, notes


def load_route(route_dir, pre_collision_s=PRE_COLLISION_S, end_trim_m=END_TRIM_M):
    paths = glob.glob(os.path.join(route_dir, "pdm_label", "ticks_*.csv"))
    if len(paths) != 1:
        raise ValueError("{}: expected one ticks CSV, found {}".format(route_dir, len(paths)))
    res_path = os.path.join(route_dir, "pdm_label", "results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}

    rows = []
    for tick, raw, pdm in tick_rows(paths[0]):
        c, t, notes = label_tick(raw, pdm)
        rows.append({"tick": tick, "concepts": c, "targets": t, "notes": notes,
                     "pdm_stop_reason": pdm_stop_reason(pdm),
                     "ego_speed_mps": float(raw["ego_speed_mps"]),
                     "ego_accel_mps2": float(raw["ego_accel_mps2"]),
                     "xy": (float(raw["x"]), float(raw["y"])),
                     "to_end_m": float(raw["route_length_m"]) - float(raw["route_progress_m"])})

    info = route_info(results)
    hits = collisions(results)
    n = len(rows)
    keep, t = n, None
    if hits and n:
        t = collision_tick(np.array([r["xy"] for r in rows]), hits)
        keep = max(0, t - int(round(pre_collision_s * TICK_HZ)))
    kept = [r for r in rows[:keep] if r["to_end_m"] > end_trim_m]
    info.update({"ticks": n, "kept": len(kept), "collisions": len(hits), "collision_tick": t,
                 "end_trimmed": sum(r["to_end_m"] <= end_trim_m for r in rows[:keep])})
    info["lateral"] = any(r["targets"]["lateral_action"] != "keep"
                          or r["concepts"]["lane_change_required"] != "none"
                          for r in kept)
    return kept, info


# ---- splits ------------------------------------------------------------------
def assign_folds(infos, n_folds=N_FOLDS, seed=SEED):
    """Route id -> fold, stratified on the lateral flag (seeded, round robin)."""
    rng = np.random.RandomState(seed)
    folds = {}
    for flag in (True, False):
        ids = sorted(r for r, i in infos.items() if i["lateral"] == flag)
        rng.shuffle(ids)
        start = len(folds) % n_folds     # keep fold sizes balanced across strata
        for k, r in enumerate(ids):
            folds[r] = (start + k) % n_folds
    return folds


def split_of(fold):
    return "test" if fold == 0 else "val" if fold == 1 else "train"


# ---- build -------------------------------------------------------------------
def build(run_dir, out_dir, pre_collision_s=PRE_COLLISION_S, end_trim_m=END_TRIM_M,
          n_folds=N_FOLDS, seed=SEED):
    route_dirs = sorted(d for d in glob.glob(os.path.join(run_dir, "*"))
                        if os.path.isdir(os.path.join(d, "pdm_label")))
    if not route_dirs:
        raise ValueError("no <route>/pdm_label directories under " + run_dir)

    routes, infos = {}, {}
    for d in route_dirs:
        rid = int(os.path.basename(d))
        routes[rid], infos[rid] = load_route(d, pre_collision_s, end_trim_m)
    folds = assign_folds(infos, n_folds, seed)
    for rid in infos:
        infos[rid]["fold"] = folds[rid]
        infos[rid]["split"] = split_of(folds[rid])

    cols = {k: [] for k in ARRAYS}
    table = []
    for rid in sorted(routes):
        for r in routes[rid]:
            c, t = r["concepts"], r["targets"]
            cols["concepts"].append(schema.encode(c))
            cols["ego_speed_mps"].append(r["ego_speed_mps"])
            cols["ego_accel_mps2"].append(r["ego_accel_mps2"])
            cols["speed_class"].append(t["speed_class"])
            cols["target_speed_kmh"].append(t["target_speed_kmh"])
            cols["lateral_action"].append(labels.LATERAL_ACTIONS.index(t["lateral_action"]))
            cols["route"].append(rid)
            cols["tick"].append(r["tick"])
            cols["split"].append(infos[rid]["split"])
            cols["fold"].append(infos[rid]["fold"])
            row = {"route": rid, "tick": r["tick"], "split": infos[rid]["split"],
                   "ego_speed_mps": "{:.3f}".format(r["ego_speed_mps"]),
                   "target_speed_kmh": "{:.2f}".format(t["target_speed_kmh"]),
                   "speed_class": t["speed_class"], "lateral_action": t["lateral_action"],
                   "pdm_stop_reason": r["pdm_stop_reason"]}
            row.update(schema.labels(c))
            row.update({"src_" + k: v for k, v in r["notes"].items() if v})
            table.append(row)

    arrays = {
        "concepts": np.stack(cols["concepts"]).astype(np.float32),
        "ego_speed_mps": np.asarray(cols["ego_speed_mps"], np.float32),
        "ego_accel_mps2": np.asarray(cols["ego_accel_mps2"], np.float32),
        "speed_class": np.asarray(cols["speed_class"], np.int64),
        "target_speed_kmh": np.asarray(cols["target_speed_kmh"], np.float32),
        "lateral_action": np.asarray(cols["lateral_action"], np.int64),
        "route": np.asarray(cols["route"], np.int64),
        "tick": np.asarray(cols["tick"], np.int64),
        "split": np.asarray(cols["split"], dtype="U5"),
        "fold": np.asarray(cols["fold"], np.int64),
    }

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "dataset.npz"), **arrays)
    _write_table(os.path.join(out_dir, "ticks.csv"), table)
    manifest = _manifest(run_dir, arrays, infos, pre_collision_s, n_folds, seed)
    manifest["end_trim_m"] = end_trim_m
    manifest["stop_audit"] = stop_audit(table)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return arrays, manifest


def stop_audit(table):
    """Stop ticks: PDM-Lite's reason x our binding_constraint, and the unexplained ones."""
    cross, unexplained = {}, {}
    n = 0
    for row in table:
        if row["speed_class"] != 0:
            continue
        n += 1
        why, ours = row["pdm_stop_reason"], row["binding_constraint"]
        cross.setdefault(why, {})
        cross[why][ours] = cross[why].get(ours, 0) + 1
        if ours == "none":
            key = "{} route {}".format(why, row["route"])
            unexplained[key] = unexplained.get(key, 0) + 1
    return {"stop_ticks": n,
            "unexplained_ticks": sum(unexplained.values()),
            "pdm_reason_x_binding": cross,
            "unexplained_by_reason_route": dict(sorted(unexplained.items(),
                                                       key=lambda kv: -kv[1]))}


def _write_table(path, table):
    keys = []
    for row in table:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)


def _counts(values, names):
    v = np.asarray(values)
    return {str(names[k]): int((v == k).sum()) for k in range(len(names))}


def _manifest(run_dir, a, infos, pre_collision_s, n_folds, seed):
    speed_names = ["stop"] + ["{:g}+".format(e) for e in labels.SPEED_EDGES_KMH]
    per_split = {}
    for s in ("train", "val", "test"):
        m = a["split"] == s
        per_split[s] = {
            "routes": sorted(int(r) for r in np.unique(a["route"][m])),
            "ticks": int(m.sum()),
            "speed_class": _counts(a["speed_class"][m], speed_names),
            "lateral_action": _counts(a["lateral_action"][m], labels.LATERAL_ACTIONS),
            "slot_mean": {n: round(float(x), 4) for n, x in
                          zip(schema.SLOT_NAMES, a["concepts"][m].mean(0))} if m.any() else {},
        }
    return {
        "run_dir": os.path.abspath(run_dir),
        "schema_hash": schema_hash(),
        "n_slots": schema.N_SLOTS,
        "slot_names": schema.SLOT_NAMES,
        "speed_edges_kmh": labels.SPEED_EDGES_KMH,
        "speed_class_names": speed_names,
        "lateral_actions": labels.LATERAL_ACTIONS,
        "arrays": ARRAYS,
        "pre_collision_s": pre_collision_s,
        "n_folds": n_folds,
        "seed": seed,
        "ticks_total": int(sum(i["ticks"] for i in infos.values())),
        "ticks_kept": int(len(a["split"])),
        "splits": per_split,
        "routes": {str(r): infos[r] for r in sorted(infos)},
    }


def _summary(manifest):
    lines = ["schema {}  ({} slots)".format(manifest["schema_hash"][:19], manifest["n_slots"]),
             "ticks kept {} of {}".format(manifest["ticks_kept"], manifest["ticks_total"])]
    for rid, i in manifest["routes"].items():
        if i["collisions"] or i["status"] != "Completed":
            lines.append("  route {} {} DS {}: {} collision(s), kept {}/{} ticks".format(
                rid, i["status"], i["driving_score"], i["collisions"], i["kept"], i["ticks"]))
    lines.append("  end trim ({:g} m): {} ticks".format(
        manifest["end_trim_m"], sum(i["end_trimmed"] for i in manifest["routes"].values())))
    a = manifest.get("stop_audit")
    if a:
        lines.append("stops: {} ticks, {} with binding none (unexplained by the concepts)".format(
            a["stop_ticks"], a["unexplained_ticks"]))
        for why, ours in sorted(a["pdm_reason_x_binding"].items()):
            lines.append("  PDM-Lite {:15s} -> ours {}".format(why, ", ".join(
                "{} {}".format(k, v) for k, v in sorted(ours.items(), key=lambda kv: -kv[1]))))
    for s, d in manifest["splits"].items():
        n = max(1, d["ticks"])
        lines.append("{:5s} {:2d} routes {:6d} ticks".format(s, len(d["routes"]), d["ticks"]))
        lines.append("      speed   " + ", ".join(
            "{} {:.0%}".format(k, v / n) for k, v in d["speed_class"].items() if v))
        lines.append("      lateral " + ", ".join(
            "{} {}".format(k, v) for k, v in d["lateral_action"].items() if v))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir", help="a label run: <run>/<route_id>/pdm_label/")
    p.add_argument("out_dir")
    p.add_argument("--pre_collision_s", type=float, default=PRE_COLLISION_S)
    p.add_argument("--end_trim_m", type=float, default=END_TRIM_M)
    p.add_argument("--n_folds", type=int, default=N_FOLDS)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)
    _, manifest = build(args.run_dir, args.out_dir, args.pre_collision_s,
                        args.end_trim_m, args.n_folds, args.seed)
    print(_summary(manifest))


if __name__ == "__main__":
    main()
