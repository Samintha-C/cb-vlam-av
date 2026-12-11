"""The taxonomy experiment's dataset: every taxonomy arm's features for every kept tick of a label run.

Input: a label run that logs Scenes (the Scene-log rerun, labels/20261210_154123_PST):
    <run>/<route>/pdm_label/ticks_*.csv     PDM-Lite's state per tick
    <run>/<route>/pdm_label/scenes_*.jsonl  the Scene per tick
    <run>/<route>/pdm_label/results.json    scores, scenario name, town

Per kept tick (dataset.load_route's filtering: the 5 m end trim and the cut
2 s before a collision, as stage 3):
    Scene --extract.concepts_from_scene--> raw
    Scene, raw, PDM row --taxonomies.tick_features--> every arm, the targets

named_pdm here must equal stage 3's concept vector for the same tick (dataset.py,
from the CSV's raw); the build counts ticks where it does not.

Three ways to hold out routes (STAGE4_DESIGN.md, section 6), each a whole
route at a time:
    fold_route   stage 3's 5 folds, stratified on lateral content
    fold_family  the 24 scenario families in 6 seeded groups of 4
    fold_town    one town per fold (6)

It also measures how often each fallback definition agrees with PDM-Lite's
label (section 4), overall and per scenario family.

Output (out_dir): taxonomy.npz (see ARRAYS), manifest.json.
"""

import argparse
import collections
import glob
import json
import os

import numpy as np

from closed_loop import dataset, extract, labels, schema, taxonomies
from closed_loop.scene import read_scene_log

ARRAYS = {
    "nav": "float32 (N, 19) the shared navigation block",
    "named_pdm": "float32 (N, 53)", "named_rules": "float32 (N, 53)", "objects": "float32 (N, 308)",
    "objects_pdm": "float32 (N, 314)", "attributes": "float32 (N, 400)", "objects_pdm_internals": "float32 (N, 325)",
    "ego_speed_mps": "float32 (N,)", "ego_accel_mps2": "float32 (N,)",
    "speed_class": "int64 (N,)", "target_speed_kmh": "float32 (N,)",
    "lateral_action": "int64 (N,) index into labels.LATERAL_ACTIONS",
    "route": "int64 (N,)", "tick": "int64 (N,)",
    "fold_route": "int64 (N,)", "fold_family": "int64 (N,)", "fold_town": "int64 (N,)",
    "family": "str (N,) scenario family", "town": "str (N,)",
    "binding_pdm": "str (N,) binding_constraint under named_pdm, for situation breakdowns",
    "junction_phase": "str (N,)",
}
N_FAMILY_FOLDS = 6
SEED = 1234


def family_of(scenario_name):
    """'ParkingCrossingPedestrian_1' -> 'ParkingCrossingPedestrian'."""
    return scenario_name.rsplit("_", 1)[0] if "_" in scenario_name else scenario_name


def route_features(route_dir):
    """(rows, info) for one route: rows are tick_features dicts plus targets."""
    kept, info = dataset.load_route(route_dir)
    csv_path = glob.glob(os.path.join(route_dir, "pdm_label", "ticks_*.csv"))[0]
    pdm_by_tick = {t: pdm for t, _, pdm in dataset.tick_rows(csv_path)}
    log = glob.glob(os.path.join(route_dir, "pdm_label", "scenes_*.jsonl"))
    if len(log) != 1:
        raise ValueError("{}: expected one Scene log, found {}".format(route_dir, len(log)))
    route, scenes = read_scene_log(log[0])
    path = route.path()
    by_tick = {s.tick: s for s in scenes}
    changes = taxonomies.route_lane_changes(route)
    res = json.load(open(os.path.join(route_dir, "pdm_label", "results.json")))
    rec = res["_checkpoint"]["records"][0]
    info["family"] = family_of(rec["scenario_name"])
    info["town"] = rec["town_name"]
    rows, a0_mismatch = [], 0
    for r in kept:
        scene = by_tick[r["tick"]]
        raw = extract.concepts_from_scene(scene, path)
        f = taxonomies.tick_features(scene, path, route.commands, changes, raw,
                                     pdm_by_tick[r["tick"]])
        a0_mismatch += int(not np.array_equal(f["named_pdm"], schema.encode(r["concepts"])))
        f.update({"tick": r["tick"], "ego_speed_mps": r["ego_speed_mps"],
                  "ego_accel_mps2": r["ego_accel_mps2"]})
        rows.append(f)
    info["a0_mismatch_ticks"] = a0_mismatch
    return rows, info


def assign_groups(keys, n_groups, seed):
    """Seeded shuffle of the sorted keys into n_groups groups, round robin."""
    keys = sorted(keys)
    np.random.RandomState(seed).shuffle(keys)
    return {k: i % n_groups for i, k in enumerate(keys)}


# ---- fallback agreement ------------------------------------------------------------
def _pdm_side(concepts, notes):
    return concepts["lane_change_required"] if notes.get("lane_change_required") == "bypass" else "none"


def agreement(rows, families):
    """named_pdm (PDM-Lite) vs named_rules (fallback) on the 4 PDM-sourced concepts.

    For each: a confusion table {"pdm value -> fallback value": ticks}, and
    for bypass_required and junction_yield also precision and recall of the
    fallback against PDM-Lite, and the per-family table.
    """
    def table(pairs):
        c = collections.Counter("{} -> {}".format(a, b) for a, b in pairs)
        return dict(sorted(c.items()))

    def pr(pairs):
        tp = sum(1 for a, b in pairs if a and b)
        fp = sum(1 for a, b in pairs if b and not a)
        fn = sum(1 for a, b in pairs if a and not b)
        return {"pdm_true": tp + fn, "fallback_true": tp + fp,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None}

    bypass = [(f["concepts_pdm"]["bypass_required"], f["concepts_rules"]["bypass_required"]) for f in rows]
    yield_ = [(f["concepts_pdm"]["binding_constraint"] == "junction_yield",
               f["concepts_rules"]["binding_constraint"] == "junction_yield") for f in rows]
    side = [(_pdm_side(f["concepts_pdm"], f["notes_pdm"]), _pdm_side(f["concepts_rules"], f["notes_rules"])) for f in rows]
    free = [(f["concepts_pdm"]["target_lane_free"], f["concepts_rules"]["target_lane_free"]) for f in rows
            if f["notes_pdm"].get("target_lane_free") == "pdm_path_clear"]
    by_family = collections.defaultdict(lambda: {"bypass": [], "junction_yield": []})
    for f, fam, b, y in zip(rows, families, bypass, yield_):
        by_family[fam]["bypass"].append(b)
        by_family[fam]["junction_yield"].append(y)
    return {
        "ticks": len(rows),
        "bypass_required": dict(pr(bypass), table=table(bypass)),
        "junction_yield": dict(pr(yield_), table=table(yield_)),
        "bypass_side": table(side),
        "target_lane_free_two_way_bypass": table(free),
        "by_family": {fam: {k: pr(v) for k, v in d.items()} for fam, d in sorted(by_family.items())},
    }


# ---- build -------------------------------------------------------------------------
def build(run_dir, out_dir, seed=SEED, log=print):
    route_dirs = sorted(d for d in glob.glob(os.path.join(run_dir, "*"))
                        if glob.glob(os.path.join(d, "pdm_label", "scenes_*.jsonl")))
    if not route_dirs:
        raise ValueError("no <route>/pdm_label/scenes_*.jsonl under " + run_dir)
    routes, infos = {}, {}
    for d in route_dirs:
        rid = int(os.path.basename(d))
        routes[rid], infos[rid] = route_features(d)
        log("route {} {} {}: {} ticks{}".format(
            rid, infos[rid]["town"], infos[rid]["family"], len(routes[rid]),
            "" if not infos[rid]["a0_mismatch_ticks"] else
            ", named_pdm differs from stage 3 on {}".format(infos[rid]["a0_mismatch_ticks"])))
    f_route = dataset.assign_folds(infos, dataset.N_FOLDS, seed)
    f_family = assign_groups({i["family"] for i in infos.values()}, N_FAMILY_FOLDS, seed)
    towns = sorted({i["town"] for i in infos.values()})
    for rid, i in infos.items():
        i.update({"fold_route": f_route[rid], "fold_family": f_family[i["family"]],
                  "fold_town": towns.index(i["town"])})

    cols = collections.defaultdict(list)
    all_rows, families = [], []
    for rid in sorted(routes):
        i = infos[rid]
        for f in routes[rid]:
            for k in ("nav", "named_pdm", "named_rules", "objects", "objects_pdm", "attributes", "objects_pdm_internals"):
                cols[k].append(np.asarray(f[k], np.float32))
            t = f["targets"]
            cols["ego_speed_mps"].append(f["ego_speed_mps"])
            cols["ego_accel_mps2"].append(f["ego_accel_mps2"])
            cols["speed_class"].append(t["speed_class"])
            cols["target_speed_kmh"].append(t["target_speed_kmh"])
            cols["lateral_action"].append(labels.LATERAL_ACTIONS.index(t["lateral_action"]))
            cols["route"].append(rid)
            cols["tick"].append(f["tick"])
            for k in ("fold_route", "fold_family", "fold_town", "family", "town"):
                cols[k].append(i[k])
            cols["binding_pdm"].append(f["concepts_pdm"]["binding_constraint"])
            cols["junction_phase"].append(f["concepts_pdm"]["junction_phase"])
            all_rows.append(f)
            families.append(i["family"])
    a = {}
    for k in ARRAYS:
        if k in ("nav", "named_pdm", "named_rules", "objects", "objects_pdm", "attributes", "objects_pdm_internals"):
            a[k] = np.stack(cols[k]).astype(np.float32)
        elif k in ("family", "town", "binding_pdm", "junction_phase"):
            a[k] = np.asarray(cols[k], dtype=str)
        elif k in ("ego_speed_mps", "ego_accel_mps2", "target_speed_kmh"):
            a[k] = np.asarray(cols[k], np.float32)
        else:
            a[k] = np.asarray(cols[k], np.int64)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "taxonomy.npz"), **a)
    manifest = {
        "run_dir": os.path.abspath(run_dir), "seed": seed,
        "schema_hash": dataset.schema_hash(), "arrays": ARRAYS,
        "ticks": int(len(a["route"])),
        "nav_names": taxonomies.NAV_NAMES,
        "arms": {arm: {"columns": len(taxonomies.arm_layout(arm)[0]),
                       "groups": len(taxonomies.arm_layout(arm)[1])} for arm in taxonomies.ARMS},
        "a0_mismatch_ticks": sum(i["a0_mismatch_ticks"] for i in infos.values()),
        "fallback_agreement": agreement(all_rows, families),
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
    g = m["fallback_agreement"]
    lines = ["{} ticks; named_pdm differs from stage 3 on {} ticks".format(m["ticks"], m["a0_mismatch_ticks"])]
    for k in ("bypass_required", "junction_yield"):
        lines.append("{}: PDM-Lite {} ticks, fallback {}, precision {}, recall {}".format(
            k, g[k]["pdm_true"], g[k]["fallback_true"],
            *("-" if x is None else "{:.2f}".format(x) for x in (g[k]["precision"], g[k]["recall"]))))
    lines.append("bypass side (PDM -> fallback): {}".format(g["bypass_side"]))
    lines.append("target lane free, two-way bypass: {}".format(g["target_lane_free_two_way_bypass"]))
    for fold in ("fold_route", "fold_family", "fold_town"):
        lines.append("{}: {}".format(fold, {f: len(r) for f, r in m["folds"][fold].items()}))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir")
    p.add_argument("out_dir")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)
    _, m = build(args.run_dir, args.out_dir, args.seed)
    print(summary(m))


if __name__ == "__main__":
    main()
