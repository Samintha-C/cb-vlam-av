"""Would fold-local calibration of named_rules' junction_yield constants change them?

taxonomies.py's three junction_yield constants (YIELD_GAP_S, EGO_GO_MPS,
YIELD_HORIZON_S) were picked on all 44 routes of the Scene-log rerun, by agreement
with PDM-Lite. The taxonomy experiment tests on those routes, so the choice saw every test fold.
This script repeats the choice with a stated criterion (F1 of the fallback's
junction_yield against PDM-Lite's, over GRID) on the training routes of
every fold of every split, as fold-local calibration would. If every fold
picks the constants taxonomies.py uses, fold-local calibration gives the same
named_rules features, and the global choice leaks nothing into the taxonomy experiment.

    python -m closed_loop.scripts.calibration_check <label run> <taxonomy build>
"""

import argparse
import glob
import itertools
import json
import os

import numpy as np

from closed_loop import dataset, taxonomy_train, extract, labels, taxonomies
from closed_loop.scene import read_scene_log

GRID = {"YIELD_GAP_S": (0.5, 1.0, 1.5, 2.0), "EGO_GO_MPS": (4.0, 6.0, 8.0),
        "YIELD_HORIZON_S": (3.0, 4.0, 5.0)}


def fallback_yield(label_run, a):
    """{grid point: bool array over taxonomy.npz's ticks}: the fallback's junction_yield."""
    names = sorted(GRID)
    points = list(itertools.product(*(GRID[n] for n in names)))
    out = {p: np.zeros(len(a["route"]), bool) for p in points}
    for d in sorted(glob.glob(os.path.join(label_run, "*", "pdm_label"))):
        rid = int(os.path.basename(os.path.dirname(d)))
        rows = np.flatnonzero(a["route"] == rid)
        if not len(rows):
            continue
        route, scenes = read_scene_log(glob.glob(os.path.join(d, "scenes_*.jsonl"))[0])
        path = route.path()
        by_tick = {s.tick: s for s in scenes}
        changes = taxonomies.route_lane_changes(route)
        for i in rows:
            scene = by_tick[int(a["tick"][i])]
            raw = extract.concepts_from_scene(scene, path)
            if raw["junction_phase"] not in ("approaching", "inside"):
                continue          # the fallback sets junction_yield only here
            lc = taxonomies.route_lane_change(scene, path, changes)
            for p in points:
                for n, v in zip(names, p):
                    setattr(taxonomies, n, v)
                out[p][i] = taxonomies.fallback_raw(scene, path, dict(raw), lc)[0]["binding_kind"] == "junction_yield"
    return names, out


def f1(pdm, fb):
    tp = np.sum(pdm & fb)
    return 2 * tp / max(pdm.sum() + fb.sum(), 1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("label_run")
    p.add_argument("data_dir")
    args = p.parse_args(argv)
    a = taxonomy_train.load(args.data_dir)
    used = tuple(getattr(taxonomies, n) for n in sorted(GRID))
    names, fb = fallback_yield(args.label_run, a)
    pdm = a["binding_pdm"] == "junction_yield"
    report = {"names": names, "used": used,
              "all_routes": {str(k): round(f1(pdm, v), 4) for k, v in fb.items()}, "folds": {}}
    for split, key in taxonomy_train.SPLITS.items():
        folds = a[key]
        ids = sorted(int(f) for f in np.unique(folds))
        for k in ids:
            tr = taxonomy_train.fold_sets(folds, k, ids)[0]
            best = max(fb, key=lambda q: f1(pdm[tr], fb[q][tr]))
            report["folds"]["{} {}".format(split, k)] = {"best": best, "f1": round(f1(pdm[tr], fb[best][tr]), 4),
                                                         "same_as_used": best == used}
    best_all = max(fb, key=lambda q: f1(pdm, fb[q]))
    report["best_all_routes"] = best_all
    print("constants", names, "used", used, "best on all routes", best_all)
    for f, r in report["folds"].items():
        print(f, r)
    print("every fold picks the used constants:", all(r["same_as_used"] for r in report["folds"].values()))
    with open(os.path.join(args.data_dir, "calibration_check.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
