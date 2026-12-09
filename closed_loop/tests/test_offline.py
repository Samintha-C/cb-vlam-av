"""Offline checks for the parts of the smoke-test agent that don't need CARLA.

Run from the repo root:  python closed_loop/tests/test_offline.py   (or pytest)
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from closed_loop import head, schema  # noqa: E402
from closed_loop.geometry import RoutePath, resolve_binding, wrap180  # noqa: E402
from closed_loop.interventions import (  # noqa: E402
    OverrideSchedule, edit_phantom_obstacle, edit_red_light)


def _raw(**kw):
    r = {
        "binding_kind": "none", "binding_gap_m": None, "time_to_conflict_s": None,
        "light_state": "none", "dist_to_stop_line_m": None,
        "stop_sign_pending": False, "vru_in_conflict_zone": False,
        "lateral_offset_m": 0.0, "heading_error_deg": 0.0,
        "lead_closing_mps": None, "junction_phase": "none", "speed_limit_kmh": 30.0,
        "ego_speed_mps": 8.0, "route_progress_m": 10.0, "route_length_m": 100.0,
    }
    r.update(kw)
    return r


def test_slot_count_and_names():
    assert len(schema.CONCEPTS) == 15
    assert schema.N_SLOTS == 53, schema.N_SLOTS
    assert len(set(schema.SLOT_NAMES)) == schema.N_SLOTS
    assert {c["group"] for c in schema.CONCEPTS} == set(schema.GROUPS)
    for c in schema.CONCEPTS:
        if c["type"] == "ordinal":
            assert len(c["levels"]) == len(c["edges"]) + 1, c["name"]
            assert list(c["edges"]) == sorted(c["edges"]), c["name"]


def test_discretize_encode_empty_road():
    c = schema.discretize(_raw())
    x = schema.encode(c)
    assert x.shape == (53,)
    on = {schema.SLOT_NAMES[i] for i in np.flatnonzero(x)}
    assert "binding_constraint=none" in on
    assert "gap_to_binding_object:na" in on
    assert "dist_to_stop_line:na" in on
    assert "target_lane_free:na" in on
    assert "lead_closing_rate:na" in on
    assert "time_to_conflict:na" in on
    # lateral 0.0 is the middle bin (2 of 0..4): two thermometer slots on
    assert "lateral_offset_to_route>=-1" in on and "lateral_offset_to_route>=-0.3" in on
    assert "lateral_offset_to_route>=0.3" not in on


def test_thermometer_moves_one_slot_per_bin():
    prev = None
    for gap in [0.5, 3.0, 7.0, 15.0, 30.0, 55.0]:
        c = schema.discretize(_raw(binding_kind="lead_vehicle", binding_gap_m=gap,
                                   time_to_conflict_s=3.0, lead_closing_mps=1.0))
        x = schema.encode(c)
        if prev is not None:
            assert np.abs(x - prev).sum() == 1.0, gap
        prev = x


def test_na_rules_enforced():
    c = schema.discretize(_raw())
    bad = dict(c, gap_to_binding_object=2)          # gap without a binding constraint
    try:
        schema.encode(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("gap without binding should fail")
    bad = dict(c, lateral_offset_to_route=None)     # not allowed to be n/a
    try:
        schema.encode(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("n/a lateral offset should fail")


def test_light_beyond_40m_is_none():
    c = schema.discretize(_raw(light_state="green", dist_to_stop_line_m=45.0))
    assert c["light_state_ego_lane"] == "none" and c["dist_to_stop_line"] is None


def test_speed_head_monotone_and_zero_only_in_bottom_bin():
    speeds = []
    for b in range(6):
        c = schema.discretize(_raw(speed_limit_kmh=90.0))
        c.update(binding_constraint="red_light", gap_to_binding_object=b, time_to_conflict=2)
        speeds.append(head.speed_head(c)[0])
    assert speeds[0] == 0.0 and all(s > 0 for s in speeds[1:]), speeds
    assert all(a < b for a, b in zip(speeds, speeds[1:])), speeds
    c = schema.discretize(_raw(speed_limit_kmh=50.0))
    assert head.speed_head(c) == (40.0, "cruise")
    c["junction_phase"] = "inside"
    assert head.speed_head(c) == (20.0, "junction")


def test_red_light_edit_is_consistent():
    # the stop-line bins must line up with the first five gap bins
    assert schema.spec("dist_to_stop_line")["edges"] == schema.spec("gap_to_binding_object")["edges"][:4]
    raw = _raw(light_state="green", dist_to_stop_line_m=12.0, ego_speed_mps=8.0)
    c = schema.discretize(raw)
    e, gap = edit_red_light(c, raw, {}, {})
    assert gap == 12.0
    assert e["light_state_ego_lane"] == "red" and e["binding_constraint"] == "red_light"
    assert e["gap_to_binding_object"] == c["dist_to_stop_line"] == 3   # 10-20 m
    assert e["time_to_conflict"] == schema.bin_index("time_to_conflict", 12.0 / 8.0)
    assert head.speed_head(e)[0] < head.speed_head(c)[0]
    # a nearer lead vehicle stays binding
    raw2 = _raw(light_state="green", dist_to_stop_line_m=12.0, binding_kind="lead_vehicle",
                binding_gap_m=4.0, time_to_conflict_s=1.5, lead_closing_mps=2.0)
    e2, _ = edit_red_light(schema.discretize(raw2), raw2, {}, {})
    assert e2["binding_constraint"] == "lead_vehicle" and e2["light_state_ego_lane"] == "red"
    # no light ahead: no-op
    assert edit_red_light(schema.discretize(_raw()), _raw(), {}, {}) == (None, None)


def test_phantom_obstacle_brakes_monotonically_to_zero():
    state, speeds, gaps = {}, [], []
    for progress in range(10, 26):          # ego advances 15 m after the edit fires
        raw = _raw(route_progress_m=float(progress))
        e, gap = edit_phantom_obstacle(schema.discretize(raw), raw, state, {"distance_m": 15.0})
        assert e["binding_constraint"] == "static_obstacle"
        gaps.append(gap)
        speeds.append(head.speed_head(e)[0])
    assert gaps[0] == 15.0 and gaps[-1] == 0.0
    assert all(a >= b for a, b in zip(speeds, speeds[1:])), speeds
    assert speeds[-1] == 0.0 and speeds[0] > 0.0
    # a nearer real constraint stays binding
    raw = _raw(binding_kind="lead_vehicle", binding_gap_m=3.0, time_to_conflict_s=1.0,
               lead_closing_mps=1.0)
    e, _ = edit_phantom_obstacle(schema.discretize(raw), raw, {}, {"distance_m": 15.0})
    assert e["binding_constraint"] == "lead_vehicle"


def test_override_schedule_fires_once_for_duration():
    sched = OverrideSchedule({"edit": "red_light", "duration_s": 1.0,
                              "trigger": {"concepts": {"light_state_ego_lane": "green"},
                                          "max_dist_to_stop_line_m": 25.0,
                                          "min_ego_speed_mps": 1.0}}, tick_hz=20)
    far = _raw(light_state="green", dist_to_stop_line_m=35.0)
    near = _raw(light_state="green", dist_to_stop_line_m=20.0)
    applied = []
    for t in range(60):
        raw = far if t < 10 else near
        _, on = sched.apply(t, schema.discretize(raw), raw)
        applied.append(on)
        if t == 10:
            assert sched.last_gap_m == 20.0
    assert applied.index(True) == 10 and sum(applied) == 20 and sched.done
    assert sched.last_gap_m is None
    off = OverrideSchedule(None)
    assert off.apply(0, schema.discretize(_raw()), _raw()) == (schema.discretize(_raw()), False)


def test_trigger_ranges_and_lists():
    cfg = {"edit": "phantom_obstacle", "params": {"distance_m": 15.0},
           "trigger": {"concepts": {"binding_constraint": "none",
                                    "junction_phase": ["none", "exiting"]},
                       "min_ego_speed_mps": 4.0, "min_route_remaining_m": 30.0}}
    s = OverrideSchedule(cfg)
    assert not s._triggered(0, schema.discretize(_raw(ego_speed_mps=3.0)), _raw(ego_speed_mps=3.0))
    r = _raw(junction_phase="inside")
    assert not s._triggered(0, schema.discretize(r), r)
    r = _raw(route_progress_m=80.0)                     # only 20 m left
    assert not s._triggered(0, schema.discretize(r), r)
    r = _raw(junction_phase="exiting")
    assert s._triggered(0, schema.discretize(r), r)
    s3 = OverrideSchedule({"edit": "phantom_obstacle", "trigger": {"min_binding_gap_m": 20.0}})
    for kind, gap, ok in [("none", None, True), ("lead_vehicle", 12.0, False),
                          ("lead_vehicle", 25.0, True)]:
        r = _raw(binding_kind=kind, binding_gap_m=gap, time_to_conflict_s=None if gap is None else 5.0,
                 lead_closing_mps=None if gap is None else 0.0)
        assert s3._triggered(0, schema.discretize(r), r) == ok, (kind, gap)
    s2 = OverrideSchedule({"edit": "red_light", "trigger": {"min_dist_to_stop_line_m": 8.0,
                                                            "max_dist_to_stop_line_m": 25.0}})
    for d, ok in [(None, False), (5.0, False), (12.0, True), (30.0, False)]:
        r = _raw(light_state="green" if d else "none", dist_to_stop_line_m=d)
        assert s2._triggered(0, schema.discretize(r), r) == ok, d


def test_route_projection():
    # L-shaped route: 30 m east, then 30 m north, 1 m spacing
    xy = [(float(i), 0.0) for i in range(31)] + [(30.0, float(j)) for j in range(1, 31)]
    yaw = [0.0] * 31 + [90.0] * 30
    p = RoutePath(xy, yaw, [False] * len(xy))
    assert p.locate(np.array([10.2, 0.4])) == 10
    i0, i1 = p.window(60.0)
    lat, signed, along, u = p.project(np.array([20.0, 1.0]), i0, i1)
    assert abs(lat - 1.0) < 1e-9 and abs(along - 20.0) < 1e-9 and np.allclose(u, [1, 0])
    lat, signed, along, u = p.project(np.array([31.5, 10.0]), i0, i1)
    assert abs(lat - 1.5) < 1e-9 and abs(along - 40.0) < 1e-9 and np.allclose(u, [0, 1])
    assert signed * -1 > 0   # right of a north-going segment is the -normal side
    assert resolve_binding([]) == ("none", None, None)
    assert resolve_binding([("lead_vehicle", 8.0, 3.0), ("red_light", 5.0, 0.0)])[0] == "red_light"
    assert wrap180(190.0) == -170.0 and wrap180(-180.0) == -180.0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("{} tests passed".format(len(fns)))
