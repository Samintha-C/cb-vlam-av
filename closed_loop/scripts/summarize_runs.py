"""Summarize a closed-loop run directory (written by run_routes.sh).

Usage: python summarize_runs.py <run_dir> [--reference <dir or json>]

Layout: <run_dir>/<route>/<run>/ (or, for runs before 2026-12-09,
<run_dir>/<run>/). A run directory holds results.json and, for the concept
concept agent and the PDM-Lite label agent, ticks_*.csv.

For each route it prints, per run, the Leaderboard status, scores and
infractions; how the concepts and head branches were distributed over the ticks;
and, for a run with an edit:
- where the car was when the edit fired, and where it stopped relative to the
  edit's point (the stop line, or the phantom obstacle);
- a paired comparison with the route's baseline run at the same ticks: whether
  the two runs were identical before the edit, and how much the edit delayed
  the car.
--reference takes PDM-Lite's published Bench2Drive results (eval_*.json, as in
carla_garage's Bench2Drive/pdm_lite_b2d_traj/) and shows them next to each
route. The overview table at the end has one row per route and run.
Standard library only, so it also runs on a Mac.
"""

from __future__ import print_function

import argparse
import collections
import csv
import glob
import json
import os
import re

TICK_HZ = 20.0
ABOUT_STOPPED_MPS = 0.2
# Bench2Drive records these but gives them penalty type 'unused' (never scored).
UNSCORED = {"min_speed_infractions"}


def _float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _num(x, fmt="{:.1f}"):
    return "n/a" if x is None else fmt.format(x)


def _route_number(route_id):
    m = re.search(r"RouteScenario_(\d+)", route_id or "")
    return m.group(1) if m else route_id


def scored_infractions(record):
    inf = record.get("infractions") or {}
    return {k: v for k, v in inf.items() if isinstance(v, list) and v and k not in UNSCORED}


def load_reference(path):
    """Route number -> record, from one results JSON or a folder of them."""
    if not path:
        return {}
    files = sorted(glob.glob(os.path.join(path, "eval_*.json"))) if os.path.isdir(path) else [path]
    ref = {}
    for f in files:
        with open(f) as fh:
            for r in (json.load(fh).get("_checkpoint") or {}).get("records") or []:
                ref[_route_number(r.get("route_id"))] = r
    return ref


def load_ticks(run_path):
    paths = sorted(glob.glob(os.path.join(run_path, "ticks_*.csv")))
    if not paths:
        return None, None
    with open(paths[-1]) as f:
        return paths[-1], list(csv.DictReader(f))


def load_records(path):
    if not os.path.exists(path):
        return None, []
    with open(path) as f:
        data = json.load(f)
    return data, (data.get("_checkpoint") or {}).get("records") or []


def print_record(r, indent="    "):
    s = r.get("scores", {})
    print("{}driving score {}  route completion {}  penalty {}".format(
        indent, _num(s.get("score_composed")), _num(s.get("score_route")),
        _num(s.get("score_penalty"), "{:.2f}")))
    meta = r.get("meta", {})
    if meta:
        print("{}route {} m, game time {} s, wall time {} s".format(
            indent, _num(meta.get("route_length"), "{:.0f}"), _num(meta.get("duration_game"), "{:.0f}"),
            _num(meta.get("duration_system"), "{:.0f}")))
    scored = scored_infractions(r)
    print("{}infractions: {}".format(indent, {k: len(v) for k, v in scored.items()} or "none"))
    for k, v in scored.items():
        for msg in v[:3]:
            print("{}  - {}: {}".format(indent, k, msg))
    for k in UNSCORED:
        if (r.get("infractions") or {}).get(k):
            print("{}{} records (not scored by Bench2Drive): {}".format(indent, k, len(r["infractions"][k])))


def summarize_results(path):
    data, records = load_records(path)
    if data is None:
        print("  results.json: missing")
        return
    print("  entry status: {}".format(data.get("entry_status")))
    if not records:
        print("  no route record (the route did not finish loading or running)")
    for r in records:
        print("  {}: status {!r}".format(r.get("route_id"), r.get("status")))
        print_record(r)


def summarize_ticks(path, rows):
    if not rows:
        print("  {}: empty".format(os.path.basename(path)))
        return
    speeds = [_float(r["speed_mps"]) or 0.0 for r in rows]
    prog = [_float(r["route_progress_m"]) or 0.0 for r in rows]
    print("  {}: {} ticks ({:.0f} s game time), progress {:.0f}/{} m, max speed {:.1f} m/s".format(
        os.path.basename(path), len(rows), len(rows) / TICK_HZ, max(prog),
        rows[-1].get("route_length_m", "?"), max(speeds)))

    def share(col):
        c = collections.Counter(r.get(col, "?") for r in rows)
        return ", ".join("{} {:.0%}".format(k, v / float(len(rows))) for k, v in c.most_common())

    cols = ["head_branch", "binding_constraint", "light_state_ego_lane",
            "gap_to_binding_object", "junction_phase", "vru_in_conflict_zone",
            "stop_sign_pending", "speed_limit_class"]
    if "pdm_target_speed_mps" in rows[0]:
        # label run (pdm_label_agent.py): what PDM-Lite reacted to, next to our concepts
        for r in rows:
            r["pdm_reduced_kind"] = (r.get("pdm_reduced_type") or "none").split(".")[0]
            r["pdm_target_kmh_10"] = "0 (brake)" if r.get("pdm_brake") == "1" else \
                "{:.0f}".format(10 * ((_float(r.get("pdm_target_speed_mps")) or 0.0) * 0.36 // 1))
        cols = ["pdm_target_kmh_10", "pdm_reduced_kind", "pdm_vehicle_hazard",
                "pdm_lane_change_dir", "pdm_changed_route", "pdm_scen_type"] + cols[1:]
    for col in cols:
        print("    {:<22} {}".format(col, share(col)))


def _gap(row):
    g = _float(row.get("override_gap_m"))
    return g if g is not None else _float(row.get("raw_dist_to_stop_line_m"))


def summarize_override(run, rows, base_rows):
    active = [i for i, r in enumerate(rows) if r.get("override_active") == "1"]
    if not active:
        if run.startswith("override"):
            print("  override: configured but never triggered (no tick matched the trigger)")
        return
    a, b = active[0], active[-1]
    window = rows[a:b + 1]
    k = min(range(len(window)), key=lambda i: _float(window[i]["speed_mps"]) or 0.0)
    slow = window[k]
    v_min = _float(slow["speed_mps"])
    g_trig, g_min = _gap(rows[a]), _gap(slow)
    print("  override: ticks {}-{} ({:.1f} s), applied on {} ticks".format(
        a, b, (b - a + 1) / TICK_HZ, len(active)))
    print("    at trigger: speed {} m/s, {} m to the edit's point".format(
        _num(_float(rows[a]["speed_mps"])), _num(g_trig)))
    print("    slowest:    speed {} m/s, {} m to the edit's point".format(
        _num(v_min, "{:.2f}"), _num(g_min)))
    stopped = v_min is not None and v_min < ABOUT_STOPPED_MPS
    before = g_min is not None and g_min >= 0.0
    print("    verdict: {}".format(
        "stopped before the point" if stopped and before else
        "did not stop" if not stopped else "stopped, but past the point"))
    after = rows[b + 1:b + 1 + int(10 * TICK_HZ)]
    if after:
        print("    10 s after release: max speed {:.1f} m/s".format(
            max(_float(r["speed_mps"]) or 0.0 for r in after)))

    if not base_rows:
        return
    n_pre = min(a, len(base_rows))
    diffs = [max(abs((_float(rows[i]["x"]) or 0) - (_float(base_rows[i]["x"]) or 0)),
                 abs((_float(rows[i]["y"]) or 0) - (_float(base_rows[i]["y"]) or 0)))
             for i in range(n_pre)]
    print("    paired with baseline: before the edit (ticks 0-{}) max position difference {} m".format(
        n_pre - 1, _num(max(diffs) if diffs else None, "{:.3f}")))
    if b < len(base_rows):
        p_edit = _float(rows[b]["route_progress_m"]) or 0.0
        p_base = _float(base_rows[b]["route_progress_m"]) or 0.0
        v_base = max(_float(r["speed_mps"]) or 0.0 for r in base_rows[a:b + 1])
        print("    at the end of the edit (tick {}): {:.1f} m behind the baseline; "
              "baseline max speed in the window {:.1f} m/s".format(b, p_base - p_edit, v_base))
    else:
        print("    baseline ended at tick {}, before the edit did".format(len(base_rows) - 1))
    print("    route took {:+.1f} s of game time against the baseline".format(
        (len(rows) - len(base_rows)) / TICK_HZ))


def find_groups(run_dir):
    """[(route label, path)]: directories whose subdirectories are runs."""
    def is_run(d):
        return (os.path.exists(os.path.join(d, "results.json"))
                or os.path.exists(os.path.join(d, "exit_code"))
                or glob.glob(os.path.join(d, "ticks_*.csv")))

    subdirs = sorted(d for d in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, d)))
    if any(is_run(os.path.join(run_dir, d)) for d in subdirs):
        return [("", run_dir)]                     # old layout: <run_dir>/<run>/
    groups = []
    for d in subdirs:
        p = os.path.join(run_dir, d)
        if any(is_run(os.path.join(p, r)) for r in os.listdir(p) if os.path.isdir(os.path.join(p, r))):
            groups.append((d, p))
    return groups


def summarize_group(label, path, reference, table):
    runs = sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))
    _, base_rows = load_ticks(os.path.join(path, "baseline"))
    if label:
        print("#" * 72)
        print("# route {}".format(label))
        ref = reference.get(label)
        if ref:
            print("# published PDM-Lite (carla_garage pdm_lite_b2d_traj): status {!r}, {}".format(
                ref.get("status"), ref.get("scenario_name") or ""))
            print_record(ref, indent="#   ")
        print("#" * 72)
    for run in runs:
        d = os.path.join(path, run)
        tpath, rows = load_ticks(d)
        if not (os.path.exists(os.path.join(d, "results.json")) or tpath
                or os.path.exists(os.path.join(d, "exit_code"))):
            continue
        print("== {} ==".format(run))
        rc = None
        if os.path.exists(os.path.join(d, "exit_code")):
            with open(os.path.join(d, "exit_code")) as f:
                rc = f.read().strip()
            print("  evaluator exit code {}".format(rc))
        summarize_results(os.path.join(d, "results.json"))
        if tpath:
            summarize_ticks(tpath, rows)
            summarize_override(run, rows, base_rows if run != "baseline" else None)
        _, records = load_records(os.path.join(d, "results.json"))
        rec = records[0] if records else None
        route = label or (_route_number(rec.get("route_id")) if rec else "?")
        table.append((route, run, rec, rc, reference.get(route)))


def print_table(table):
    if not table:
        return
    print("=" * 72)
    print("{:<7} {:<28} {:>6} {:>6} {:>7}  {:<18} {:>8}".format(
        "route", "run", "DS", "RC", "game s", "scored infractions", "pub. DS"))
    for route, run, rec, rc, ref in table:
        if rec:
            s, meta = rec.get("scores", {}), rec.get("meta", {})
            inf = scored_infractions(rec)
            inf_s = ",".join("{}{}".format(k.replace("collisions_", "coll_")[:12], len(v)) for k, v in inf.items()) or "-"
            row = (_num(s.get("score_composed")), _num(s.get("score_route")),
                   _num(meta.get("duration_game"), "{:.0f}"), inf_s)
        else:
            row = ("n/a", "n/a", "n/a", "no record (exit {})".format(rc))
        pub = _num(ref["scores"].get("score_composed")) if ref else ""
        print("{:<7} {:<28} {:>6} {:>6} {:>7}  {:<18} {:>8}".format(route, run, *(row + (pub,))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", nargs="?", default=".")
    ap.add_argument("--reference", default=None,
                    help="published results: a results JSON, or a folder of eval_*.json")
    args = ap.parse_args(argv)
    reference = load_reference(args.reference)
    table = []
    for label, path in find_groups(args.run_dir):
        summarize_group(label, path, reference, table)
    print_table(table)


if __name__ == "__main__":
    main()
