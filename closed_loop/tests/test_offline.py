"""Offline checks for the parts of the smoke-test agent that don't need CARLA.

Run from the repo root:  python closed_loop/tests/test_offline.py   (or pytest)
"""

import fnmatch
import math
import os
import sys
import types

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
        c = schema.discretize(_raw(speed_limit_kmh=100.0))
        c.update(binding_constraint="red_light", gap_to_binding_object=b, time_to_conflict=2)
        speeds.append(head.speed_head(c)[0])
    assert speeds[0] == 0.0 and all(s > 0 for s in speeds[1:]), speeds
    assert all(a < b for a, b in zip(speeds, speeds[1:])), speeds
    c = schema.discretize(_raw(speed_limit_kmh=50.0))
    assert head.speed_head(c) == (36.0, "cruise")       # PDM-Lite's 0.72 x limit
    assert head.SPEED_CLASS_KMH["100"] == head.SPEED_CLASS_KMH["120"] == 72.0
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


def test_route_height():
    p = RoutePath([(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)], [0.0] * 3, [False] * 3)
    assert p.z_at(5.0) == 0.0                      # no z given: flat
    p = RoutePath([(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)], [0.0] * 3, [False] * 3,
                  [0.0, 1.0, 3.0])
    assert abs(p.z_at(15.0) - 2.0) < 1e-9
    assert p.z_at(-5.0) == 0.0 and p.z_at(99.0) == 3.0   # clamped at the ends


# --- perceive + extract against stand-in CARLA objects -----------------------

def _stub_carla():
    """perceive.py needs carla only for the light-state enum and Location;
    stub it offline."""
    try:
        import carla  # noqa: F401
    except ImportError:
        stub = types.ModuleType("carla")
        stub.TrafficLightState = types.SimpleNamespace(Red="Red", Yellow="Yellow",
                                                       Green="Green", Off="Off")
        stub.Location = lambda x=0.0, y=0.0, z=0.0: _V(x, y, z)
        sys.modules["carla"] = stub


def _import_perceive():
    _stub_carla()
    from closed_loop import perceive
    return perceive


class _Measure(object):
    """The split path with the old extractor's interface: perceive, then extract."""

    def __init__(self, world, cmap, hero, route, dt):
        from closed_loop import extract
        self._extract = extract
        self.perceiver = _import_perceive().TruthPerceiver(world, cmap, hero, route, dt)
        self.scenes = []

    def measure(self, tick=0):
        scene = self.perceiver.perceive(tick)
        self.scenes.append(scene)
        return self._extract.concepts_from_scene(scene, self.perceiver.path)


class _V(object):
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z


class _Actors(list):
    def filter(self, pattern):
        return [a for a in self if fnmatch.fnmatch(a.type_id, pattern)]


class _Actor(object):
    def __init__(self, aid, type_id, xyz, half_len=2.0, vel=(0.0, 0.0, 0.0)):
        self.id, self.type_id = aid, type_id
        self._loc = _V(*xyz)
        self._vel = _V(*vel)
        self.bounding_box = types.SimpleNamespace(extent=_V(half_len, 1.0, 0.8))
        self.attributes = {}

    def get_location(self):
        return self._loc

    def get_velocity(self):
        return self._vel

    def get_acceleration(self):
        return _V()

    def get_angular_velocity(self):
        return _V(0.0, 0.0, 0.0)

    def get_control(self):
        return types.SimpleNamespace(steer=0.1, throttle=0.5, brake=0.0)

    def get_transform(self):
        return types.SimpleNamespace(location=self._loc, rotation=types.SimpleNamespace(yaw=0.0),
                                     get_forward_vector=lambda: _V(1.0, 0.0, 0.0))

    def get_speed_limit(self):
        return 30.0


def _measure(others, grade=0.0, ego_x=10.0, cmap=None):
    """Ego stopped at ego_x on a 100 m straight road heading east, rising at `grade`."""
    route = [types.SimpleNamespace(
        transform=types.SimpleNamespace(location=_V(float(i), 0.0, grade * i),
                                        rotation=types.SimpleNamespace(yaw=0.0)),
        is_junction=False) for i in range(101)]
    hero = _Actor(1, "vehicle.lincoln.mkz", (ego_x, 0.0, grade * ego_x))
    world = types.SimpleNamespace(get_actors=lambda: _Actors([hero] + others))
    if cmap is None:
        cmap = types.SimpleNamespace(get_waypoint=lambda loc: types.SimpleNamespace(lane_width=3.5))
    return _Measure(world, cmap, hero, route, 0.05).measure()


class _Lane(object):
    """A waypoint on an east-west road with lanes 3.5 m wide; a junction from x=JUNCTION_X."""
    JUNCTION_X = 60.0

    def __init__(self, x, lane_id):
        self.road_id, self.lane_id, self.lane_width = 1, lane_id, 3.5
        self.transform = types.SimpleNamespace(location=_V(x, 3.5 * lane_id, 0.0),
                                               rotation=types.SimpleNamespace(yaw=0.0))
        self.is_junction = x >= self.JUNCTION_X

    def next(self, d):
        return [_Lane(self.transform.location.x + d, self.lane_id)]


class _Light(_Actor):
    """A light whose trigger volume spans lanes 0 and 1 at x=trigger_x."""

    def __init__(self, state, trigger_x=40.0, aid=99):
        _Actor.__init__(self, aid, "traffic.traffic_light", (trigger_x, 0.0, 0.0))
        self.state = state
        # local x runs across the road: centred between lanes 0 and 1, 3.2 m each way
        self.trigger_volume = types.SimpleNamespace(location=_V(1.75, 0.0, 0.0),
                                                    extent=_V(3.2, 1.0, 1.0))
        self.old_stop = [_Lane(trigger_x, 0)]      # where get_stop_waypoints() would put it

    def get_state(self):
        return self.state

    def get_transform(self):
        loc = self._loc
        # yaw 90: the trigger volume's x axis runs across the road (+y)
        return types.SimpleNamespace(
            location=loc, rotation=types.SimpleNamespace(yaw=90.0),
            transform=lambda v: _V(loc.x - v.y, loc.y + v.x, loc.z + v.z))

    def get_stop_waypoints(self):
        return self.old_stop


def _lane_map():
    def get_waypoint(loc):
        return _Lane(loc.x, int(round(loc.y / 3.5)))
    return types.SimpleNamespace(get_waypoint=get_waypoint)


def test_light_stop_line_is_at_the_junction_edge():
    perceive = _import_perceive()
    tl = _Light("Red")
    wps = perceive.light_stop_waypoints(tl, _lane_map())
    # one waypoint per controlled lane, each 0.5 m short of the junction
    assert [(w.lane_id, w.transform.location.x) for w in wps] == [(0, 59.5), (1, 59.5)], \
        [(w.lane_id, w.transform.location.x) for w in wps]
    # an ego stopped past the trigger (where CARLA's stop waypoint is) still sees the red
    r = _measure([_Light("Red")], ego_x=50.0, cmap=_lane_map())
    assert r["light_state"] == "red" and r["binding_kind"] == "red_light", r
    assert abs(r["dist_to_stop_line_m"] - (59.5 - 50.0 - 2.0)) < 1e-6, r["dist_to_stop_line_m"]
    # once the front bumper is over the line, the light no longer binds
    r = _measure([_Light("Red")], ego_x=58.5, cmap=_lane_map())
    assert r["light_state"] == "none", r


def test_hidden_scenario_walkers_under_ego_are_ignored():
    # Route 27529: PedestrianCrossing parks its walkers 100 m below the ego's own
    # x, y (MovePedestrianWithEgo). In 2D they sit a hair ahead: a VRU at gap 0.
    hidden = [_Actor(10 + k, "walker.pedestrian.0001", (10.0 + d, 0.0, -100.0))
              for k, d in enumerate((1e-3, 0.0, 2e-3))]
    m = _measure(hidden)
    assert m["binding_kind"] == "none" and not m["vru_in_conflict_zone"], m
    assert m["n_candidates"] == 0
    # the same walker at road level (origin ~1 m up) is a VRU at gap 0
    m = _measure([_Actor(10, "walker.pedestrian.0001", (10.001, 0.0, 1.0))])
    assert m["binding_kind"] == "vru" and m["binding_gap_m"] == 0.0, m


def test_overpass_traffic_is_ignored():
    m = _measure([_Actor(20, "vehicle.audi.tt", (30.0, 0.0, 8.0)),    # on an overpass
                  _Actor(21, "vehicle.audi.tt", (40.0, 0.0, 0.0))])   # on our road
    assert m["binding_kind"] == "lead_vehicle" and m["n_candidates"] == 1, m
    assert abs(m["binding_gap_m"] - (30.0 - 2.0 - 2.0)) < 1e-6


def test_height_is_measured_from_the_road_not_the_ego():
    # 10% grade: a car 50 m ahead is 5 m above the ego but on the road surface.
    m = _measure([_Actor(20, "vehicle.audi.tt", (60.0, 0.0, 6.0)),
                  _Actor(30, "walker.pedestrian.0001", (10.001, 0.0, 1.0 - 100.0))], grade=0.1)
    assert m["binding_kind"] == "lead_vehicle" and m["n_candidates"] == 1, m
    assert abs(m["binding_gap_m"] - (50.0 - 2.0 - 2.0)) < 1e-6


# ---- stage 4 split: perceive -> Scene -> extract (Scene logging) -------------------

class _Hero(_Actor):
    """An ego that moves: pose, velocity and acceleration set per tick."""

    def __init__(self):
        _Actor.__init__(self, 1, "vehicle.lincoln.mkz", (0.0, 0.0, 0.0), half_len=2.4)
        self.yaw = 0.0
        self._acc = _V()

    def set(self, x, y, z, yaw, speed, accel):
        r = math.radians(yaw)
        self._loc = _V(x, y, z)
        self._vel = _V(speed * math.cos(r), speed * math.sin(r), 0.0)
        self._acc = _V(accel * math.cos(r), accel * math.sin(r), 0.0)
        self.yaw = yaw

    def get_acceleration(self):
        return self._acc

    def get_transform(self):
        r = math.radians(self.yaw)
        return types.SimpleNamespace(
            location=self._loc, rotation=types.SimpleNamespace(yaw=self.yaw),
            get_forward_vector=lambda: _V(math.cos(r), math.sin(r), 0.0))


class _StopSign(_Actor):
    def __init__(self, aid, x, y):
        _Actor.__init__(self, aid, "traffic.stop", (x, y, 0.0))
        self.trigger_volume = types.SimpleNamespace(location=_V(0.0, 0.0, 0.0))

    def get_transform(self):
        loc = self._loc
        return types.SimpleNamespace(location=loc, rotation=types.SimpleNamespace(yaw=0.0),
                                     transform=lambda v: _V(loc.x + v.x, loc.y + v.y, loc.z + v.z))


def _random_world(rng, n_ticks=420):
    """A winding 160 m route with two junction stretches, random traffic, lights
    and stop signs, and an ego that drives and stops twice. Yields once per tick
    after moving everything; returns (world, cmap, hero, route, ticker)."""
    grade = rng.uniform(0.0, 0.02)
    amp = rng.uniform(0.0, 1.5)

    def route_y(x):
        return amp * math.sin(x / 20.0)

    route = []
    for i in range(161):
        x = float(i)
        yaw = math.degrees(math.atan2(amp / 20.0 * math.cos(x / 20.0), 1.0))
        route.append(types.SimpleNamespace(
            transform=types.SimpleNamespace(location=_V(x, route_y(x), grade * x),
                                            rotation=types.SimpleNamespace(yaw=yaw)),
            is_junction=(60.0 <= x < 75.0) or (125.0 <= x < 135.0)))
    hero = _Hero()
    others = []
    aid = 100
    for _ in range(rng.randint(8, 25)):           # vehicles, some bicycles / emergency
        x = rng.uniform(-20.0, 160.0)
        a = _Actor(aid, "vehicle.audi.tt",
                   (x, route_y(x) + rng.choice([-7.0, -3.5, 0.0, 0.0, 3.5, 7.0]) + rng.normal(0, 0.6),
                    grade * x + rng.choice([0.0, 0.0, 0.0, 8.0, -100.0])),
                   half_len=rng.uniform(0.8, 3.0),
                   vel=(rng.uniform(-3.0, 10.0), rng.normal(0.0, 0.5), 0.0))
        a.attributes = {"base_type": rng.choice(["car", "car", "bicycle", "motorcycle", "truck"]),
                        "special_type": rng.choice(["", "", "", "emergency"])}
        others.append(a)
        aid += 1
    for _ in range(rng.randint(3, 12)):           # pedestrians crossing or standing
        x = rng.uniform(0.0, 160.0)
        side = rng.choice([-1.0, 1.0])
        others.append(_Actor(aid, "walker.pedestrian.0001",
                             (x, route_y(x) + side * rng.uniform(0.0, 9.0),
                              grade * x + 1.0 + rng.choice([0.0, 0.0, -100.0])),
                             vel=(rng.normal(0.0, 0.5), -side * rng.uniform(0.0, 2.0), 0.0)))
        aid += 1
    for _ in range(rng.randint(0, 4)):            # props
        x = rng.uniform(0.0, 160.0)
        others.append(_Actor(aid, "static.prop.trafficcone01",
                             (x, route_y(x) + rng.uniform(-3.0, 3.0), grade * x),
                             half_len=rng.uniform(0.2, 1.0)))
        aid += 1
    lights = [_Light(rng.choice(["Red", "Yellow", "Green"]), trigger_x=tx, aid=900 + k)
              for k, tx in enumerate(sorted(rng.uniform(20.0, 150.0, size=rng.randint(1, 4))))]
    sign_x = sorted(rng.uniform(25.0, 55.0, size=2))
    signs = [_StopSign(950 + k, sx, 0.0) for k, sx in enumerate(sign_x)]
    world = types.SimpleNamespace(get_actors=lambda: _Actors([hero] + others + lights + signs))
    cmap = _lane_map()

    # Ego plan: drive at a varying speed; stop for 1.5 s just before each stop sign.
    plan = []
    x, wait = 2.0, 0
    stops = [sx - hero.bounding_box.extent.x - 1.0 for sx in sign_x]
    for _ in range(n_ticks):
        if wait > 0:
            v, wait = 0.0, wait - 1
        else:
            v = 6.0 + 3.0 * math.sin(len(plan) / 15.0)
            if stops and x + v * 0.05 >= stops[0]:
                x, v, wait = stops.pop(0), 0.0, 30
        x += v * 0.05
        plan.append((x, v))

    def tick(t):
        x, v = plan[t]
        hero.set(x, route_y(x) + 0.3 * math.sin(t / 7.0), grade * x,
                 route[min(160, int(x))].transform.rotation.yaw + 4.0 * math.sin(t / 11.0),
                 v, rng.normal(0.0, 1.0))
        for a in others:
            a._loc = _V(a._loc.x + a._vel.x * 0.05, a._loc.y + a._vel.y * 0.05, a._loc.z)
        if t % 40 == 0:
            for tl in lights:
                tl.state = rng.choice(["Red", "Yellow", "Green", "Off"])
    return world, cmap, hero, route, tick, len(plan)


def test_random_worlds_reach_every_branch_and_round_trip():
    """Every logged Scene gives back its live concepts, on worlds that reach every branch.

    Until 2026-12-10 this test also compared each tick with the pre-split
    extractor (extract_legacy.py, in git at ed8d1f6): identical on all 25
    worlds, as on every tick of the Scene-log rerun.
    """
    import json
    _stub_carla()
    from closed_loop import extract, scene as scene_mod
    rng = np.random.RandomState(0)
    seen = {"kind": set(), "phase": set(), "light": set(), "served": False, "adj": False}
    for trial in range(25):
        world, cmap, hero, route, tick, n = _random_world(rng)
        tick(0)
        new = _Measure(world, cmap, hero, route, 0.05)
        path = scene_mod.route_from_dict(json.loads(scene_mod.dumps(new.perceiver.route))).path()
        for t in range(n):
            tick(t)
            a = new.measure(t)
            logged = scene_mod.scene_from_dict(json.loads(scene_mod.dumps(new.scenes[-1])))
            b = extract.concepts_from_scene(logged, path)
            diff = extract.raw_diff(a, b)
            assert not diff, (trial, t, {k: (a.get(k), b.get(k)) for k in diff})
            seen["kind"].add(a["binding_kind"])
            seen["phase"].add(a["junction_phase"])
            seen["light"].add(a["light_state"])
            seen["served"] |= any(s.stopped_for for s in new.scenes[-1].stop_signs)
            seen["adj"] |= any(a[k] is not None for k in a if k.startswith("adj_"))
    # the random worlds reach every branch the concepts have
    assert seen["kind"] == {"none", "lead_vehicle", "vru", "static_obstacle", "red_light",
                            "stop_sign"}, seen
    assert seen["phase"] == {"none", "approaching", "inside", "exiting"}, seen
    assert {"red", "yellow", "green", "none"} <= seen["light"], seen
    assert seen["served"] and seen["adj"], seen


def test_scene_log_round_trip_reproduces_the_concepts():
    import shutil
    import tempfile
    _stub_carla()
    from closed_loop import extract, scene as scene_mod
    world, cmap, hero, route, tick, n = _random_world(np.random.RandomState(7), n_ticks=120)
    tick(0)
    m = _Measure(world, cmap, hero, route, 0.05)
    live = []
    for t in range(n):
        tick(t)
        live.append(m.measure(t))
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "scenes_test.jsonl")
        log = scene_mod.SceneLog(path, m.perceiver.route)
        for sc in m.scenes:
            log.write(sc)
        log.close()
        with open(path, "a") as f:
            f.write('{"kind": "scene", "tick": 9')        # a run killed mid-line
        r, scenes = scene_mod.read_scene_log(path)
        assert len(scenes) == n and r.xy == m.perceiver.route.xy
        assert scenes[5] == m.scenes[5]
        p = r.path()
        for sc, raw in zip(scenes, live):
            assert not extract.raw_diff(extract.concepts_from_scene(sc, p), raw)
    finally:
        shutil.rmtree(tmp)


def test_scene_history():
    _stub_carla()
    world, cmap, hero, route, tick, n = _random_world(np.random.RandomState(3))
    tick(0)
    m = _Measure(world, cmap, hero, route, 0.05)
    since = []
    for t in range(n):
        tick(t)
        m.measure(t)
        since.append(m.scenes[-1].history.since_junction_m)
    h0, h10, hn = (m.scenes[k].history.samples for k in (0, 10, -1))
    assert h0 == [] and len(h10) == 2 and len(hn) == 15
    ages = [round(s[0], 6) for s in hn]
    assert ages == [round(0.2 * k, 6) for k in range(1, 16)], ages
    # the sample 0.2 s back is the ego of 4 ticks ago
    assert hn[0][1:3] == [m.scenes[-5].ego.x, m.scenes[-5].ego.y]
    # None until the route reaches a junction, then 0 inside it, then growing
    first = next(k for k, v in enumerate(since) if v is not None)
    assert all(v is None for v in since[:first]) and since[first] == 0.0
    assert route[m.scenes[first].route_index].is_junction


def test_check_scene_log_script_replays_a_run():
    """scripts/check_scene_log.py on a fake label run written the way the agent writes it."""
    import csv
    import json
    import shutil
    import tempfile
    _stub_carla()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
    import check_scene_log
    from closed_loop import scene as scene_mod
    world, cmap, hero, route, tick, n = _random_world(np.random.RandomState(11), n_ticks=80)
    tick(0)
    m = _Measure(world, cmap, hero, route, 0.05)
    tmp = tempfile.mkdtemp()
    try:
        d = os.path.join(tmp, "run", "24211", "pdm_label")
        os.makedirs(d)
        log = scene_mod.SceneLog(os.path.join(d, "scenes_x.jsonl"), m.perceiver.route)
        with open(os.path.join(d, "ticks_x.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tick", "raw_json"])
            for t in range(n):
                tick(t)
                raw = m.measure(t)
                log.write(m.scenes[-1])
                w.writerow([t, json.dumps(raw, default=str)])
        log.close()
        r = check_scene_log.check_route(d, ref_dir=d)
        assert r["replay"] == {"scenes": n, "missing": 0, "extra": 0, "duplicate": 0,
                               "mismatched": 0, "slots_mismatched": 0, "float_noise": 0,
                               "by_key": {}}, r
        assert r["reference"]["identical"] == n, r
        # last-bit float noise (another machine's numpy) is counted but passes;
        # a real change is a mismatch, and here it also moves a slot
        rows = list(csv.reader(open(os.path.join(d, "ticks_x.csv"))))
        noisy = [row[:] for row in rows]
        for t, shift in ((1, 1e-15), (2, 2.0)):
            raw = json.loads(noisy[t + 1][1])
            raw["lateral_offset_m"] += shift
            noisy[t + 1][1] = json.dumps(raw)
        with open(os.path.join(d, "ticks_x.csv"), "w", newline="") as f:
            csv.writer(f).writerows(noisy)
        rep = check_scene_log.check_route(d)["replay"]
        assert (rep["float_noise"], rep["mismatched"], rep["slots_mismatched"]) == (1, 1, 1), rep
        with open(os.path.join(d, "ticks_x.csv"), "w", newline="") as f:
            csv.writer(f).writerows(rows)
        # the route only passes once the evaluator's exit code says it finished
        assert r["exit_code"] is None and not check_scene_log.route_ok(r)
        with open(os.path.join(d, "exit_code"), "w") as f:
            f.write("0\n")
        assert check_scene_log.route_ok(check_scene_log.check_route(d))
        # an expected route with no folder fails
        r = check_scene_log.check_route(os.path.join(tmp, "run", "99999", "pdm_label"))
        assert r["status"] == "no route folder" and not check_scene_log.route_ok(r)
        # a Scene with no CSV row (a run cut between the two writes) is caught
        with open(os.path.join(d, "scenes_x.jsonl"), "a") as f:
            f.write(scene_mod.dumps(m.scenes[-1]).replace('"tick":{}'.format(n - 1),
                                                         '"tick":{}'.format(n)) + "\n")
        r = check_scene_log.check_route(d)
        assert r["replay"]["extra"] == 1, r
    finally:
        shutil.rmtree(tmp)


def test_raw_diff_tolerance():
    """raw_diff is exact by default; tol relaxes only the finite floats it names."""
    from closed_loop import extract
    inf, nan = float("inf"), float("nan")
    a = {"x": 1.0, "y": 2.0, "inf": inf, "nan": nan, "b": True, "s": "red", "i": 0}
    assert extract.raw_diff(a, dict(a)) == []
    assert extract.raw_diff(a, dict(a, x=1.0 + 1e-15)) == ["x"]
    assert extract.raw_diff(a, dict(a, x=1.0 + 1e-15), tol={"x": 1e-9}) == []
    assert extract.raw_diff(a, dict(a, y=2.0 + 1e-15), tol={"x": 1e-9}) == ["y"]
    assert extract.raw_diff(a, dict(a, x=1.1), tol={"x": 1e-9}) == ["x"]
    assert extract.raw_diff(a, dict(a, nan=0.0), tol={"nan": 1e9}) == ["nan"]
    assert extract.raw_diff(a, dict(a, b=1), tol={"b": 1e9}) == ["b"]


def test_scene_object_fields():
    """Lane, junction, tracking and (sim-only) control fields of logged objects."""
    _stub_carla()
    walker = _Actor(30, "walker.pedestrian.0001", (20.0, 3.0, 1.0), vel=(0.0, -1.0, 0.0))
    car = _Actor(31, "vehicle.audi.tt", (65.0, 0.0, 0.0))        # past the junction edge
    m = _Measure(types.SimpleNamespace(get_actors=lambda: _Actors([_Actor(1, "vehicle.lincoln.mkz",
                                                                          (10.0, 0.0, 0.0)),
                                                                   walker, car])),
                 _lane_map(),
                 _Actor(1, "vehicle.lincoln.mkz", (10.0, 0.0, 0.0)),
                 [types.SimpleNamespace(
                     transform=types.SimpleNamespace(location=_V(float(i), 0.0, 0.0),
                                                     rotation=types.SimpleNamespace(yaw=0.0)),
                     is_junction=False) for i in range(101)], 0.05)
    m.measure()
    sc = m.scenes[-1]
    objs = {o.id: o for o in sc.objects}
    assert set(objs) == {30, 31}, objs                      # the hero is not an object
    assert objs[31].control == [0.1, 0.5, 0.0] and objs[30].control is None
    assert objs[31].in_junction is True and objs[30].in_junction is False
    assert (objs[30].road_id, objs[30].lane_id) == (1, 1) and abs(objs[30].lane_dist_m - math.hypot(0.5, 1.0)) < 1e-9   # 0.5 m off centre, 1 m up
    assert objs[30].role == "pedestrian" and objs[31].role == "vehicle"
    assert (sc.ego.road_id, sc.ego.lane_id, sc.ego.in_junction) == (1, 0, False)


def test_role_table():
    from closed_loop.scene import role_of
    assert role_of("walker.pedestrian.0012") == "pedestrian"
    assert role_of("static.prop.constructioncone") == "static_obstacle"
    assert role_of("vehicle.diamondback.century", "bicycle") == "cyclist"
    assert role_of("vehicle.dodge.charger_police_2020", "car", "emergency") == "emergency_vehicle"
    assert role_of("vehicle.yamaha.yzf", "motorcycle") == "vehicle"
    assert role_of("vehicle.audi.tt") == "vehicle"
    assert role_of("traffic.stop") == "unknown"


# ---- stage 3 labels (pdm_label_agent.py, labels.py) ------------------------
def test_adjacent_lane_gaps():
    # ego at x=10 heading east; CARLA's +y is the driver's right
    m = _measure([_Actor(40, "vehicle.audi.tt", (25.0, -3.5, 0.0)),            # left, ahead
                  _Actor(41, "vehicle.audi.tt", (0.0, -3.5, 0.0), vel=(6.0, 0, 0)),  # left, behind
                  _Actor(42, "vehicle.audi.tt", (11.0, 3.5, 0.0)),            # right, alongside
                  _Actor(43, "vehicle.audi.tt", (30.0, 7.5, 0.0))])           # two lanes over
    assert abs(m["adj_left_ahead_m"] - (15.0 - 4.0)) < 1e-6, m
    assert abs(m["adj_left_behind_m"] - (10.0 - 4.0)) < 1e-6, m
    assert abs(m["adj_left_behind_closing_mps"] - 6.0) < 1e-6, m
    assert m["adj_right_ahead_m"] == 0.0 and m["adj_right_behind_m"] == 0.0, m
    # none of them is in the ego lane
    assert m["binding_kind"] == "none" and m["n_candidates"] == 0, m
    m = _measure([])
    assert all(m[k] is None for k in m if k.startswith("adj_")), m


def test_route_shift_sign_and_lane_change_scan():
    from closed_loop import labels
    orig = np.array([[float(i), 0.0, 0.0] for i in range(50)])
    right = orig + np.array([0.0, 1.5, 0.0])        # +y: the driver's right heading east
    assert abs(labels.route_shift_m(right, orig, 10) - 1.5) < 1e-9
    assert abs(labels.route_shift_m(orig - [0.0, 1.5, 0.0], orig, 10) + 1.5) < 1e-9
    assert labels.route_shift_m(orig, orig, 10, 100) == 0.0      # clamped at the end
    opt = types.SimpleNamespace
    cmds = [opt(value=4)] * 20 + [opt(value=6)] * 5 + [opt(value=5)] * 5
    assert labels.lane_change_ahead(cmds, 0, 30, 5, 6) == ("right", 20)
    assert labels.lane_change_ahead(cmds, 0, 20, 5, 6) == ("none", None)
    assert labels.lane_change_ahead(cmds, 26, 10, 5, 6) == ("left", 0)


def test_speed_classes():
    from closed_loop import labels
    assert labels.speed_class(0.0) == 0 and labels.speed_class(0.99) == 0
    assert labels.speed_class(1.0) == 1
    # PDM-Lite's cruise speeds land in distinct classes
    cruise = [labels.speed_class(0.72 * v) for v in (30, 40, 60, 90)]
    assert len(set(cruise)) == 4, cruise


def _pdm(**kw):
    p = {"target_speed_mps": 6.0, "brake": "0", "lane_change_dir": "none",
         "lane_change_dist_m": "", "shift_now_m": "0", "shift_ahead_m": "0",
         "scen_type": "", "scen_dist_m": "", "scen_direction": "", "scen_path_clear": "",
         "last_obstacle": "", "vehicle_hazard": "0", "reduced_type": "", "reduced_dist_m": ""}
    p.update(kw)
    return p


def _concepts(raw, expert):
    r = dict(raw)
    r.update(expert)
    return schema.discretize(r)


def test_two_way_bypass_labels_situation_not_action():
    from closed_loop import labels
    raw = _raw()
    # waiting behind a parked car (obstacle on the right) for the oncoming lane
    exp, tgt, notes = labels.derive(raw, _pdm(
        scen_type="ParkedObstacleTwoWays", scen_dist_m="18", scen_direction="right",
        scen_path_clear="0", target_speed_mps="0.5", last_obstacle="ParkedObstacleTwoWays"))
    assert exp["bypass_required"] and exp["lane_change_required"] == "left", exp
    assert exp["target_lane_free"] is False and notes["target_lane_free"] == "pdm_path_clear"
    assert tgt["lateral_action"] == "keep" and tgt["speed_class"] == 1, tgt
    c = _concepts(raw, exp)
    assert c["target_lane_free"] is False and c["bypass_required"] is True
    # the lane clears and PDM-Lite has shifted its route left
    exp, tgt, _ = labels.derive(raw, _pdm(
        scen_type="ParkedObstacleTwoWays", scen_dist_m="12", scen_direction="right",
        scen_path_clear="1", shift_ahead_m="-3.2", last_obstacle="ParkedObstacleTwoWays",
        target_speed_mps=str(50 / 3.6)))
    assert exp["target_lane_free"] is True and tgt["lateral_action"] == "shift_left", (exp, tgt)
    # the route ahead is already shifted but the oncoming lane isn't clear: PDM-Lite
    # waits at the start of the shift, so the car is not shifting yet
    exp, tgt, _ = labels.derive(raw, _pdm(
        scen_type="ParkedObstacleTwoWays", scen_dist_m="12", scen_direction="right",
        scen_path_clear="0", shift_ahead_m="-3.2", last_obstacle="ParkedObstacleTwoWays",
        target_speed_mps="0.0", brake="0"))
    assert exp["lane_change_required"] == "left" and exp["target_lane_free"] is False
    assert tgt["lateral_action"] == "keep" and tgt["speed_class"] == 0, tgt
    # a stopped car does not start a shift on a one-way road either
    exp, tgt, _ = labels.derive(_raw(ego_speed_mps=0.0), _pdm(
        scen_type="ParkedObstacle", scen_dist_m="12", scen_direction="right",
        shift_ahead_m="-3.2", last_obstacle="ParkedObstacle"))
    assert tgt["lateral_action"] == "keep" and exp["lane_change_required"] == "left"
    # past the obstacle, the scenario has left PDM-Lite's list but the route is still
    # shifted at the ego: committed, so the bypass's lane change is under way
    exp, tgt, notes = labels.derive(raw, _pdm(shift_now_m="-3.0",
                                              last_obstacle="ParkedObstacleTwoWays"))
    assert exp["bypass_required"] and exp["lane_change_required"] == "none"
    assert exp["target_lane_free"] is None and notes["lane_change_required"] == "bypass_underway"
    assert tgt["lateral_action"] == "shift_left"
    _concepts(raw, exp)
    # an emergency-vehicle shift is an action with no bypass behind it
    exp, tgt, _ = labels.derive(raw, _pdm(shift_now_m="2.0", last_obstacle=""))
    assert not exp["bypass_required"] and exp["lane_change_required"] == "none"
    assert tgt["lateral_action"] == "shift_right"


def test_route_lane_change_uses_adjacent_gaps():
    from closed_loop import labels
    busy = _raw(adj_left_ahead_m=2.0)
    exp, tgt, notes = labels.derive(busy, _pdm(lane_change_dir="left", lane_change_dist_m="25"))
    assert exp["lane_change_required"] == "left" and exp["target_lane_free"] is False
    assert notes["target_lane_free"] == "adjacent_gaps" and tgt["lateral_action"] == "keep"
    _concepts(busy, exp)
    # a fast car 8 m behind is not a free lane either; a slow one is
    assert labels.derive(_raw(adj_left_behind_m=8.0, adj_left_behind_closing_mps=5.0),
                         _pdm(lane_change_dir="left", lane_change_dist_m="3"))[0]["target_lane_free"] is False
    exp, tgt, _ = labels.derive(_raw(adj_left_behind_m=8.0, adj_left_behind_closing_mps=1.0),
                                _pdm(lane_change_dir="left", lane_change_dist_m="3"))
    assert exp["target_lane_free"] is True and tgt["lateral_action"] == "change_left"
    # beyond the lookahead it is not required yet
    exp, _, _ = labels.derive(_raw(), _pdm(lane_change_dir="right", lane_change_dist_m="55"))
    assert exp["lane_change_required"] == "none" and exp["target_lane_free"] is None
    _concepts(_raw(), exp)


def test_junction_yield_and_brake():
    from closed_loop import labels
    raw = _raw(junction_phase="approaching", ego_speed_mps=4.0)
    exp, tgt, notes = labels.derive(raw, _pdm(
        vehicle_hazard="1", reduced_type="vehicle.tesla.model3", reduced_dist_m="12.5",
        brake="1", target_speed_mps="5.0"))
    assert exp["binding_kind"] == "junction_yield" and exp["binding_gap_m"] == 10.0, exp
    assert tgt["target_speed_kmh"] == 0.0 and tgt["speed_class"] == 0
    c = _concepts(raw, exp)
    assert c["binding_constraint"] == "junction_yield" and c["gap_to_binding_object"] == 3
    assert c["time_to_conflict"] is not None
    # nor at a red light: the light binds
    exp, _, _ = labels.derive(dict(raw, light_state="red"), _pdm(
        vehicle_hazard="1", reduced_type="vehicle.tesla.model3", reduced_dist_m="12.5"))
    assert exp.get("binding_kind") != "junction_yield", exp
    # a yellow binds only while the ego can still stop: 4 m/s needs 2.7 m
    for gap, yields in ((10.0, False), (1.0, True)):
        exp, _, _ = labels.derive(dict(raw, light_state="yellow", dist_to_stop_line_m=gap), _pdm(
            vehicle_hazard="1", reduced_type="vehicle.tesla.model3", reduced_dist_m="12.5"))
        assert (exp.get("binding_kind") == "junction_yield") == yields, (gap, exp)
    # the same hazard on open road is not a junction yield
    exp, _, _ = labels.derive(_raw(), _pdm(vehicle_hazard="1", reduced_type="vehicle.tesla.model3",
                                           reduced_dist_m="12.5"))
    assert "binding_kind" not in exp


def test_speed_limit_from_pdm_for_old_logs_only():
    from closed_loop import labels
    old = _raw(speed_limit_kmh=30.0)                     # get_speed_limit()'s default
    exp, _, notes = labels.derive(old, _pdm(speed_limit_mps=str(80 / 3.6)))
    assert abs(exp["speed_limit_kmh"] - 80.0) < 1e-6 and notes["speed_limit_class"]
    assert _concepts(old, exp)["speed_limit_class"] == "80"
    new = _raw(speed_limit_kmh=100.0, speed_limit_source="map")
    exp, _, _ = labels.derive(new, _pdm(speed_limit_mps=str(80 / 3.6)))
    assert "speed_limit_kmh" not in exp                  # the extractor's own value stands
    assert [schema.speed_limit_class(k) for k in (30, 50, 80, 100, 120)] == \
        ["50", "50", "80", "100", "120"]


def test_route_speed_limits_carry_forward_like_pdm_lite():
    perceive = _import_perceive()
    # a straight route along x; the map says 50 before x=12 and 80 from there
    route = np.array([(float(x), 0.0, 0.0) for x in range(31)])
    S = route[:, 0].copy()
    locs = np.array([(float(x), 0.0, 0.0) for x in range(31)])
    lim = np.where(locs[:, 0] < 12.0, 50.0, 80.0)
    out = perceive.route_speed_limits(route, S, locs, lim, spacing_m=5.0)
    # looked up at 0, 5, 10, 15, ...: the 50 from x=10 is carried to x=14
    assert list(out[10:16]) == [50.0] * 5 + [80.0], out
    assert out[0] == 50.0 and out[-1] == 80.0
    # without a limit file the extractor falls back to the ego's limit, and says so
    r = _measure([])
    assert r["speed_limit_source"] == "ego" and r["speed_limit_kmh"] == 30.0


# ---- dataset builder (dataset.py) --------------------------------------------
def _write_route(run, rid, n, shift_from=None, collide_at=None, stop_from=None):
    """A fake label-run route: n ticks along +x at 1 m/tick, route 100 m long."""
    import csv
    import json
    d = os.path.join(run, str(rid), "pdm_label")
    os.makedirs(d)
    pdm_cols = ["pdm_" + c for c in sorted(_pdm(light_hazard="0"))]
    with open(os.path.join(d, "ticks_RouteScenario_{}.csv".format(rid)), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tick"] + pdm_cols + ["raw_json"])
        for t in range(n):
            raw = _raw(x=float(t), y=0.0, ego_accel_mps2=0.0, route_progress_m=float(t),
                       route_length_m=100.0)
            stop = stop_from is not None and t >= stop_from
            pdm = _pdm(target_speed_mps="0.0" if stop else "8.0", brake="1" if stop else "0",
                       light_hazard="1" if stop else "0",
                       shift_now_m="-3.0" if shift_from is not None and t >= shift_from else "0",
                       last_obstacle="ParkedObstacle" if shift_from is not None else "")
            w.writerow([t] + [pdm.get(c[4:], "") for c in pdm_cols] + [json.dumps(raw)])
    inf = {"collisions_vehicle": [], "collisions_pedestrian": [], "collisions_layout": []}
    if collide_at is not None:
        inf["collisions_vehicle"].append(
            "Agent collided against object with type=vehicle.x and id=1 at "
            "(x={:.3f}, y=0.0, z=0.0)".format(float(collide_at)))
    res = {"_checkpoint": {"records": [{"status": "Completed", "scenario_name": "S",
                                        "scores": {"score_composed": 100.0},
                                        "infractions": inf}]}}
    with open(os.path.join(d, "results.json"), "w") as f:
        json.dump(res, f)


def test_dataset_build_cuts_and_splits():
    import shutil
    import tempfile
    from closed_loop import dataset, labels
    tmp = tempfile.mkdtemp()
    try:
        run = os.path.join(tmp, "run")
        for rid in range(10):
            _write_route(run, 100 + rid, 40,
                         shift_from=20 if rid < 3 else None,     # 3 lateral routes
                         collide_at=30 if rid == 5 else None,
                         stop_from=35 if rid == 6 else None)
        _write_route(run, 200, 100)                             # reaches the route end
        a, m = dataset.build(run, os.path.join(tmp, "out"))
        r = m["routes"]
        # collision at tick 30: drop from 2 s (40 ticks) before it, i.e. everything
        assert r["105"]["collision_tick"] in (29, 30) and r["105"]["kept"] == 0, r["105"]
        # the last 5 m of a route are trimmed
        assert r["200"]["kept"] == 95 and r["200"]["end_trimmed"] == 5, r["200"]
        assert r["100"]["kept"] == 40 and r["100"]["lateral"] and not r["104"]["lateral"]
        # every route sits in exactly one split, and lateral routes are spread out
        splits = {k: set(v["routes"]) for k, v in m["splits"].items()}
        assert not (splits["train"] & splits["val"]) and not (splits["train"] & splits["test"])
        assert len({r[str(k)]["fold"] for k in (100, 101, 102)}) == 3
        assert a["concepts"].shape == (len(a["route"]), schema.N_SLOTS)
        assert set(a["route"]) == {int(k) for k, v in r.items() if v["kept"]}
        # targets: shifted ticks are shift_left, light stops are class 0
        sh = (a["route"] == 100) & (a["tick"] >= 20)
        assert (a["lateral_action"][sh] == labels.LATERAL_ACTIONS.index("shift_left")).all()
        st = (a["route"] == 106) & (a["tick"] >= 35)
        assert (a["speed_class"][st] == 0).all() and st.sum() == 5
        # the stop audit sees the light stops our concepts don't explain
        au = m["stop_audit"]
        assert au["pdm_reason_x_binding"]["red_light"] == {"none": 5}, au
        assert os.path.exists(os.path.join(tmp, "out", "ticks.csv"))
        # same seed, same folds
        _, m2 = dataset.build(run, os.path.join(tmp, "out2"))
        assert {k: v["fold"] for k, v in m2["routes"].items()} == \
            {k: v["fold"] for k, v in r.items()}
    finally:
        shutil.rmtree(tmp)


# ---- learned head (learned_head.py, train_head.py) --------------------------
def test_decode_inverts_encode():
    c = schema.discretize(_raw(binding_kind="red_light", binding_gap_m=3.0,
                               time_to_conflict_s=0.5, light_state="red",
                               dist_to_stop_line_m=3.0, junction_phase="approaching"))
    assert schema.decode(schema.encode(c)) == c
    c = schema.discretize(_raw())
    assert schema.decode(schema.encode(c)) == c


def test_learned_head_shapes_save_load_and_predict():
    import shutil
    import tempfile
    import torch
    from closed_loop import labels, learned_head
    x = torch.as_tensor(np.stack([schema.encode(schema.discretize(_raw()))] * 3))
    v = torch.tensor([0.0, 5.0, 10.0])
    for kind in learned_head.KINDS:
        for use_speed in (False, True):
            h = learned_head.ConceptHead(kind, use_speed).eval()
            s, l = h(x, v)
            assert s.shape == (3, learned_head.N_SPEED) and l.shape == (3, learned_head.N_LATERAL)
    assert learned_head.N_SPEED == 11 and learned_head.CLASS_KMH[0] == 0.0
    assert list(learned_head.CLASS_KMH) == sorted(learned_head.CLASS_KMH)
    tmp = tempfile.mkdtemp()
    try:
        h = learned_head.ConceptHead("mlp", True).eval()
        p = os.path.join(tmp, "head.pt")
        learned_head.save(h, p)
        h2 = learned_head.load(p)
        assert torch.allclose(h(x, v)[0], h2(x, v)[0])
        kmh, lat, probs = learned_head.predict(h2, schema.discretize(_raw()), 5.0)
        assert kmh in learned_head.CLASS_KMH and lat in labels.LATERAL_ACTIONS
        assert abs(probs["speed"].sum() - 1.0) < 1e-5
    finally:
        shutil.rmtree(tmp)


def test_concept_edits_stay_valid():
    from closed_loop import train_head
    free = schema.discretize(_raw(ego_speed_mps=8.0))
    lead = schema.discretize(_raw(binding_kind="lead_vehicle", binding_gap_m=12.0,
                                  time_to_conflict_s=3.0))
    red = schema.discretize(_raw(binding_kind="red_light", binding_gap_m=1.0,
                                 time_to_conflict_s=float("inf"), light_state="red",
                                 dist_to_stop_line_m=1.0))
    cases = {"gap_closer": lead, "red_at_line": free, "red_to_green": red,
             "limit_50_to_80": free, "bypass_blocked": free}
    for name, (fn, _) in train_head.EDITS.items():
        c = fn(dict(cases[name]), 8.0)
        assert c is not None, name
        schema.validate(c)           # every edit leaves a valid concept vector
        schema.encode(c)
    for fn in train_head.CONTRASTS["bypass_contrast"]:
        schema.validate(fn(dict(free), 8.0))
    c = train_head.EDITS["gap_closer"][0](dict(lead), 8.0)
    assert c["gap_to_binding_object"] == lead["gap_to_binding_object"] - 1
    assert train_head.EDITS["gap_closer"][0](dict(free), 8.0) is None
    assert train_head.EDITS["red_to_green"][0](dict(red), 0.0)["binding_constraint"] == "none"


def test_train_head_runs_on_a_tiny_dataset():
    import shutil
    import tempfile
    from closed_loop import dataset, train_head
    tmp = tempfile.mkdtemp()
    try:
        run = os.path.join(tmp, "run")
        for rid in range(10):
            _write_route(run, 100 + rid, 40, shift_from=20 if rid < 3 else None,
                         stop_from=30 if rid % 2 else None)
        dataset.build(run, os.path.join(tmp, "ds"))
        res = train_head.run(os.path.join(tmp, "ds"), os.path.join(tmp, "heads"),
                             variants=["linear", "mlp+speed"], folds=[0], log=lambda *a: None)
        for name in ("linear", "mlp+speed"):
            assert "test.speed_acc" in res["variants"][name], res["variants"][name]
        # with one fold, pooled and fold mean coincide
        r = res["variants"]["linear"]["test.speed_acc"]
        assert abs(r["pooled"] - r["mean"]) < 1e-9, r
        # pooling over folds weights ticks, not folds
        from closed_loop.train_head import metrics_from
        ys = np.array([0, 0, 0, 1]); ps = np.array([0, 0, 0, 0])
        lat = np.zeros(4, dtype=np.int64); kmh = np.zeros(4, dtype=np.float32)
        assert metrics_from(ps, lat, ys, lat, kmh)["speed_acc"] == 0.75
        m = metrics_from(ps, np.array([0, 3, 1, 0]), ys, np.array([0, 3, 3, 3]), kmh)
        assert m["lateral_acc_non_keep"] == 1 / 3 and m["lateral_detect_non_keep"] == 2 / 3
        for name in ("linear", "mlp+speed"):
            assert os.path.exists(os.path.join(tmp, "heads", name, "fold0", "head.pt"))
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("{} tests passed".format(len(fns)))
