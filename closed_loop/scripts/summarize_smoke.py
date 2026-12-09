"""Summarize a smoke-test run directory.

Usage: python summarize_smoke.py <run_dir>

For each run (subdirectory with results.json and/or ticks_*.csv) it prints the
Leaderboard status, scores and infractions, how the concepts and head branches
were distributed over the ticks, and, for a run with an edit:
- where the car was when the edit fired, and where it stopped relative to the
  edit's point (the stop line, or the phantom obstacle);
- a paired comparison with the baseline run at the same ticks: whether the two
  runs were identical before the edit, and how far behind the baseline the edit
  left the car.
Standard library only, so it also runs on a Mac.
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
# Bench2Drive records these but gives them penalty type 'unused' (never scored).
UNSCORED = {"min_speed_infractions"}


def _float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _num(x, fmt="{:.1f}"):
    return "n/a" if x is None else fmt.format(x)


def load_ticks(run_path):
    paths = sorted(glob.glob(os.path.join(run_path, "ticks_*.csv")))
    if not paths:
        return None, None
    with open(paths[-1]) as f:
        return paths[-1], list(csv.DictReader(f))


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
        print("    driving score {}  route completion {}  penalty {}".format(
            _num(s.get("score_composed")), _num(s.get("score_route")),
            _num(s.get("score_penalty"), "{:.2f}")))
        meta = r.get("meta", {})
        if meta:
            print("    route {} m, game time {} s, wall time {} s".format(
                _num(meta.get("route_length"), "{:.0f}"), _num(meta.get("duration_game"), "{:.0f}"),
                _num(meta.get("duration_system"), "{:.0f}")))
        inf = r.get("infractions") or {}
        scored = {k: v for k, v in inf.items() if isinstance(v, list) and v and k not in UNSCORED}
        print("    infractions: {}".format({k: len(v) for k, v in scored.items()} or "none"))
        for k, v in scored.items():
            for msg in v[:3]:
                print("      - {}: {}".format(k, msg))
        for k in UNSCORED:
            if inf.get(k):
                print("    {} records (not scored by Bench2Drive): {}".format(k, len(inf[k])))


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

    for col in ["head_branch", "binding_constraint", "light_state_ego_lane",
                "gap_to_binding_object", "junction_phase", "vru_in_conflict_zone",
                "stop_sign_pending", "speed_limit_class"]:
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


def main(run_dir):
    runs = sorted(d for d in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, d)))
    _, base_rows = load_ticks(os.path.join(run_dir, "baseline"))
    for run in runs:
        d = os.path.join(run_dir, run)
        path, rows = load_ticks(d)
        if not (os.path.exists(os.path.join(d, "results.json")) or path):
            continue
        print("== {} ==".format(run))
        if os.path.exists(os.path.join(d, "exit_code")):
            with open(os.path.join(d, "exit_code")) as f:
                print("  evaluator exit code {}".format(f.read().strip()))
        summarize_results(os.path.join(d, "results.json"))
        if path:
            summarize_ticks(path, rows)
            summarize_override(run, rows, base_rows if run != "baseline" else None)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
