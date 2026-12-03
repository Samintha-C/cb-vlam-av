"""Summarize a smoke-test run directory.

Usage: python summarize_smoke.py <run_dir>

For each run (subdirectory with results.json and/or ticks_*.csv) it prints the
Leaderboard status, scores and infractions, how the concepts and head branches
were distributed over the ticks, and, for a run with an override, what the car
did while the edit was active. Standard library only, so it also runs on a Mac.
"""

from __future__ import print_function

import collections
import csv
import glob
import json
import os
import sys

TICK_HZ = 20.0
ABOUT_STOPPED_MPS = 0.2


def _float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def summarize_results(path):
    if not os.path.exists(path):
        print("  results.json: missing")
        return
    with open(path) as f:
        data = json.load(f)
    records = (data.get("_checkpoint") or {}).get("records") or []
    print("  entry status: {}".format(data.get("entry_status")))
    if not records:
        print("  no route record (the route did not finish loading or running)")
    for r in records:
        s = r.get("scores", {})
        print("  {}: status {!r}".format(r.get("route_id"), r.get("status")))
        print("    driving score {:.1f}  route completion {:.1f}  penalty {:.2f}".format(
            s.get("score_composed", float("nan")), s.get("score_route", float("nan")),
            s.get("score_penalty", float("nan"))))
        meta = r.get("meta", {})
        if meta:
            print("    route {:.0f} m, game time {:.0f} s, wall time {:.0f} s".format(
                meta.get("route_length", float("nan")), meta.get("duration_game", float("nan")),
                meta.get("duration_system", float("nan"))))
        inf = {k: len(v) for k, v in (r.get("infractions") or {}).items()
               if isinstance(v, list) and v}
        print("    infractions: {}".format(inf or "none"))
        for k, v in (r.get("infractions") or {}).items():
            for msg in (v if isinstance(v, list) else [])[:3]:
                print("      - {}: {}".format(k, msg))


def summarize_ticks(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("  {}: empty".format(os.path.basename(path)))
        return
    speeds = [_float(r["speed_mps"]) or 0.0 for r in rows]
    prog = [_float(r["route_progress_m"]) or 0.0 for r in rows]
    print("  {}: {} ticks ({:.0f} s game time), progress {:.0f}/{} m, max speed {:.1f} m/s".format(
        os.path.basename(path), len(rows), len(rows) / TICK_HZ, max(prog),
        rows[-1].get("route_length_m", "?"), max(speeds)))

    def share(col):
        c = collections.Counter(r[col] for r in rows)
        return ", ".join("{} {:.0%}".format(k, v / float(len(rows))) for k, v in c.most_common())

    for col in ["head_branch", "binding_constraint", "light_state_ego_lane",
                "gap_to_binding_object", "junction_phase", "vru_in_conflict_zone",
                "stop_sign_pending", "speed_limit_class"]:
        print("    {:<22} {}".format(col, share(col)))

    active = [i for i, r in enumerate(rows) if r["override_active"] == "1"]
    if not active:
        return
    a, b = active[0], active[-1]
    window = rows[a:b + 1]
    min_i = min(range(len(window)), key=lambda k: _float(window[k]["speed_mps"]) or 0.0)
    m = window[min_i]
    d_trigger = _float(rows[a]["raw_dist_to_stop_line_m"])
    d_min = _float(m["raw_dist_to_stop_line_m"])
    v_min = _float(m["speed_mps"])
    print("  override: ticks {}-{} ({:.1f} s), applied on {} ticks".format(
        a, b, (b - a + 1) / TICK_HZ, len(active)))
    print("    at trigger: speed {:.1f} m/s, stop line {} m".format(
        _float(rows[a]["speed_mps"]) or 0.0, "n/a" if d_trigger is None else "{:.1f}".format(d_trigger)))
    print("    slowest:    speed {:.2f} m/s, stop line {} m".format(
        v_min, "n/a" if d_min is None else "{:.1f}".format(d_min)))
    stopped = v_min is not None and v_min < ABOUT_STOPPED_MPS
    before = d_min is not None and d_min >= 0.0
    print("    verdict: {}".format(
        "stopped before the line" if stopped and before else
        "did not stop" if not stopped else "stopped, but past the line"))
    after = rows[b + 1:b + 1 + int(10 * TICK_HZ)]
    if after:
        print("    10 s after release: max speed {:.1f} m/s".format(
            max(_float(r["speed_mps"]) or 0.0 for r in after)))


def main(run_dir):
    runs = sorted(d for d in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, d)))
    for run in runs:
        d = os.path.join(run_dir, run)
        if not (os.path.exists(os.path.join(d, "results.json")) or glob.glob(os.path.join(d, "ticks_*.csv"))):
            continue
        print("== {} ==".format(run))
        if os.path.exists(os.path.join(d, "exit_code")):
            print("  evaluator exit code {}".format(open(os.path.join(d, "exit_code")).read().strip()))
        summarize_results(os.path.join(d, "results.json"))
        for p in sorted(glob.glob(os.path.join(d, "ticks_*.csv"))):
            summarize_ticks(p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
