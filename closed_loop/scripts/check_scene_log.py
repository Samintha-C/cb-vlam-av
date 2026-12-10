"""Check an M0 label run's Scene logs (STAGE4_DESIGN.md, section 8).

For every expected route of a label run (<run>/<route>/pdm_label/):
0. the route folder exists and the evaluator exited 0 (exit_code, written by
   run_routes.sh); the expected routes are --routes, else the routes of
   --reference, so a run cut short cannot pass by having fewer folders;
1. live split check: scene_check_*.json, written by pdm_label_agent.py, which
   compared the frozen old extractor with perceive + concepts_from_scene on
   every tick;
2. offline replay: recompute concepts_from_scene from each logged Scene and
   compare with the raw_json the CSV holds for that tick. This proves the log
   alone reproduces the concepts, which is what E1's taxonomies rely on;
3. size: bytes per Scene and per route;
4. with --reference <older label run>: how many ticks have the same raw values
   as that run, route by route, and the first tick where they part. CARLA and
   PDM-Lite need not be deterministic across runs, so this is reported, not
   required.

    python closed_loop/scripts/check_scene_log.py runs/closed_loop/labels/<new run> \
        --reference runs/closed_loop/labels/20261209_210812_PST

Exit status 1 if any expected route fails (0), (1) or (2).
"""

import argparse
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from closed_loop import extract  # noqa: E402
from closed_loop.scene import read_scene_log  # noqa: E402

csv.field_size_limit(sys.maxsize)


def _raw_by_tick(csv_path):
    with open(csv_path, newline="") as f:
        return {int(r["tick"]): json.loads(r["raw_json"]) for r in csv.DictReader(f)}


def route_ids(run):
    """Route ids with a pdm_label folder in a label run."""
    return sorted(os.path.basename(os.path.dirname(d))
                  for d in glob.glob(os.path.join(run, "*", "pdm_label")) if os.path.isdir(d))


def route_ok(r):
    """A route passes when it ran to the end and both checks found nothing."""
    live, rep = r.get("live"), r.get("replay")
    return (r.get("exit_code") == 0 and live is not None and rep is not None
            and live["mismatched_ticks"] == 0 and live["errors"] == 0
            and rep["mismatched"] == 0 and rep["missing"] == 0
            and rep["extra"] == 0 and rep["duplicate"] == 0)


def check_route(d, ref_dir=None):
    out = {"route": os.path.basename(os.path.dirname(d))}
    if not os.path.isdir(d):
        out["status"] = "no route folder"
        return out
    try:
        with open(os.path.join(d, "exit_code")) as f:
            out["exit_code"] = int(f.read().strip())
    except (IOError, ValueError):
        out["exit_code"] = None
    csvs = glob.glob(os.path.join(d, "ticks_*.csv"))
    scenes = glob.glob(os.path.join(d, "scenes_*.jsonl"))
    checks = glob.glob(os.path.join(d, "scene_check_*.json"))
    if not csvs:
        out["status"] = "no ticks CSV"
        return out
    raw = _raw_by_tick(csvs[0])
    out["ticks"] = len(raw)

    if checks:
        with open(checks[0]) as f:
            c = json.load(f)
        out["live"] = {k: c[k] for k in ("ticks", "mismatched_ticks", "errors",
                                         "mismatches_by_key")}
    else:
        out["live"] = None

    if scenes:
        route, scs = read_scene_log(scenes[0])
        path = route.path()
        ticks = [sc.tick for sc in scs]
        bad, keys = 0, {}
        for sc in scs:
            if sc.tick not in raw:
                continue
            diff = extract.raw_diff(extract.concepts_from_scene(sc, path), raw[sc.tick])
            if diff:
                bad += 1
                for k in diff:
                    keys[k] = keys.get(k, 0) + 1
        # every CSV tick has exactly one Scene and every Scene a CSV row
        out["replay"] = {"scenes": len(scs), "missing": len(set(raw) - set(ticks)),
                         "extra": len(set(ticks) - set(raw)),
                         "duplicate": len(ticks) - len(set(ticks)),
                         "mismatched": bad, "by_key": keys}
        size = os.path.getsize(scenes[0])
        out["scene_mb"] = size / 1e6
        out["bytes_per_scene"] = size / max(1, len(scs))
    else:
        out["replay"] = None

    if ref_dir is not None:
        ref_csv = glob.glob(os.path.join(ref_dir, "ticks_*.csv"))
        if ref_csv:
            ref = _raw_by_tick(ref_csv[0])
            common = sorted(set(raw) & set(ref))
            same = [not extract.raw_diff(raw[t], ref[t]) for t in common]
            first = next((t for t, s in zip(common, same) if not s), None)
            out["reference"] = {"ticks": len(ref), "common": len(common),
                                "identical": int(sum(same)), "first_difference": first}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--routes", default=None,
                    help="expected route ids, comma or space separated (default: the reference's)")
    ap.add_argument("--json", default=None, help="write the per-route results here")
    args = ap.parse_args()

    if args.routes:
        expected = sorted(args.routes.replace(",", " ").split())
    elif args.reference:
        expected = route_ids(args.reference)
    else:
        ap.error("pass --routes or --reference, so missing routes are caught")
    extra_routes = sorted(set(route_ids(args.run)) - set(expected))

    results, failed = [], not expected
    for rid in expected:
        d = os.path.join(args.run, rid, "pdm_label")
        ref_dir = os.path.join(args.reference, rid, "pdm_label") if args.reference else None
        r = check_route(d, ref_dir)
        results.append(r)
        live, rep = r.get("live"), r.get("replay")
        ok = route_ok(r)
        failed |= not ok
        if "status" in r:
            print("FAIL {:>6} {}".format(rid, r["status"]))
            continue
        line = "{:>6} exit {}  {:>6} ticks  live: {}  replay: {}  {:.1f} MB".format(
            r["route"], r.get("exit_code"), r.get("ticks", 0),
            "-" if live is None else "{mismatched_ticks} differ, {errors} errors".format(**live),
            "-" if rep is None else
            "{mismatched} differ, {missing} missing, {extra} extra, {duplicate} duplicate".format(**rep),
            r.get("scene_mb", 0.0))
        if "reference" in r:
            line += "  vs reference: {identical}/{common} identical, first difference at {first_difference}".format(
                **r["reference"])
        print(("ok   " if ok else "FAIL ") + line)

    if extra_routes:
        print("note: routes in the run but not expected: " + " ".join(extra_routes))
    total_mb = sum(r.get("scene_mb", 0.0) for r in results)
    n_scenes = sum((r.get("replay") or {}).get("scenes", 0) for r in results)
    print("{} of {} expected routes pass; {} Scenes, {:.0f} MB of Scene logs ({:.1f} KB per Scene)".format(
        sum(route_ok(r) for r in results), len(expected), n_scenes, total_mb,
        1e3 * total_mb / max(1, n_scenes)))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
