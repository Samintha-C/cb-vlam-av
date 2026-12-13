"""Offline checks for stage 4's taxonomy experiment code: taxonomies, fallbacks, budgets, gates, edits.

Run from the repo root:  python closed_loop/tests/test_taxonomy.py

Scenes are built by hand on a straight route along +x (1 m spacing, yaw 0),
so in CARLA's left-handed frame +y is to the right of the route.
"""

import os
import shutil
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from closed_loop import taxonomy_gates, taxonomy_train, extract, schema, taxonomies as T, world_edits  # noqa: E402
from closed_loop.scene import Ego, Light, Obj, Route, Scene  # noqa: E402

EGO_X = 20.0


def _scene(objects=(), lights=(), junction=None, speed=8.0, n=200):
    isj = [junction is not None and junction[0] <= i < junction[1] for i in range(n)]
    route = Route(xy=[[float(i), 0.0] for i in range(n)], z=[0.0] * n, yaw_deg=[0.0] * n,
                  is_junction=isj, commands=["LANEFOLLOW"] * n)
    ego = Ego(x=EGO_X, y=0.0, z=0.0, yaw_deg=0.0, speed_mps=speed, accel_mps2=0.0, vx=speed, vy=0.0,
              half_length_m=2.4, half_width_m=0.9, road_id=1, lane_id=-1, in_junction=False)
    sc = Scene(tick=0, time_s=0.0, route_index=int(EGO_X), ego=ego, lane_width_m=3.5,
               speed_limit_kmh=50.0, speed_limit_source="map", objects=list(objects),
               lights=list(lights))
    return route, route.path(), sc


def _obj(x, y, role="vehicle", vx=0.0, vy=0.0, yaw=0.0, hh=0.8, lane_dist=0.1, oid=7):
    type_id = {"vehicle": "vehicle.audi.tt", "cyclist": "vehicle.bh.crossbike",
               "static_obstacle": "static.prop.box", "pedestrian": "walker.pedestrian.0001"}[role]
    return Obj(id=oid, type_id=type_id, role=role, x=x, y=y, z=0.0, yaw_deg=yaw, vx=vx, vy=vy,
               half_length_m=2.3 if role == "vehicle" else 0.5, half_width_m=0.9, half_height_m=hh,
               road_id=1, lane_id=-1, lane_dist_m=lane_dist, in_junction=False)


def _rules(sc, path):
    raw = extract.concepts_from_scene(sc, path)
    return T.fallback_raw(sc, path, raw, ("none", None))[0]


def test_bypass_fallback_rules():
    _, path, sc = _scene([_obj(40.0, 0.0, "static_obstacle", hh=0.5)])
    r = _rules(sc, path)
    assert r["bypass_required"] and r["lane_change_required"] == "left", r
    _, path, sc = _scene([_obj(40.0, 0.0, "static_obstacle", hh=0.07)])        # flat debris
    assert not _rules(sc, path)["bypass_required"]
    _, path, sc = _scene([_obj(40.0, 0.8, "cyclist", vx=2.0)])                  # slow cyclist
    assert _rules(sc, path)["bypass_required"]
    _, path, sc = _scene([_obj(40.0, -0.8, "cyclist", vx=6.0)])                 # fast cyclist
    assert not _rules(sc, path)["bypass_required"]
    _, path, sc = _scene([_obj(40.0, 0.0)])                                     # stopped traffic
    assert not _rules(sc, path)["bypass_required"]
    _, path, sc = _scene([_obj(40.0, -0.5, yaw=40.0)])                          # crashed, angled
    r = _rules(sc, path)
    assert r["bypass_required"] and r["lane_change_required"] == "right", r
    red = Light(id=1, state="red", x=55.0, y=3.0, z=0.0, stop_points=[[50.0, 0.0, 0.0, 1, -1]])
    _, path, sc = _scene([_obj(40.0, -0.5, yaw=40.0)], lights=[red])            # queued at a red
    assert not _rules(sc, path)["bypass_required"]
    # the ego already beside the obstacle: still a bypass, no lane change left to make
    _, path, sc = _scene([_obj(40.0, 0.0, "static_obstacle", hh=0.5)])
    sc.ego.y = -3.0
    r = _rules(sc, path)
    assert r["bypass_required"] and r["lane_change_required"] == "none", r


def test_passing_lane_free():
    obstacle = _obj(40.0, 0.0, "static_obstacle", hh=0.5, oid=1)
    _, path, sc = _scene([obstacle])
    assert _rules(sc, path)["target_lane_free"] is True
    oncoming = _obj(90.0, -3.5, vx=-10.0, yaw=180.0, oid=2)    # reaches the window within 4 s
    _, path, sc = _scene([obstacle, oncoming])
    assert _rules(sc, path)["target_lane_free"] is False
    far = _obj(150.0, -3.5, vx=-10.0, yaw=180.0, oid=2)
    _, path, sc = _scene([_obj(40.0, 0.0, "static_obstacle", hh=0.5, oid=1), far])
    assert _rules(sc, path)["target_lane_free"] is True


def test_junction_yield_fallback():
    crossing = _obj(40.0, 23.0, vy=-8.0, yaw=-90.0)
    _, path, sc = _scene([crossing], junction=(30, 50), speed=5.0)
    r = _rules(sc, path)
    assert r["binding_kind"] == "junction_yield", r
    assert schema.discretize(r)["binding_constraint"] == "junction_yield"
    # green light, straight on: the ego has priority
    green = Light(id=1, state="green", x=31.0, y=5.0, z=0.0, stop_points=[[29.0, 0.0, 0.0, 1, -1]])
    _, path, sc = _scene([_obj(40.0, 23.0, vy=-8.0, yaw=-90.0)], lights=[green], junction=(30, 50), speed=5.0)
    assert _rules(sc, path)["binding_kind"] != "junction_yield"
    # far too late to conflict
    _, path, sc = _scene([_obj(40.0, 60.0, vy=-8.0, yaw=-90.0)], junction=(30, 50), speed=5.0)
    assert _rules(sc, path)["binding_kind"] != "junction_yield"
    # a red light: the light binds, not the crossing traffic (which has the green)
    red = Light(id=1, state="red", x=31.0, y=5.0, z=0.0, stop_points=[[29.0, 0.0, 0.0, 1, -1]])
    _, path, sc = _scene([_obj(40.0, 23.0, vy=-8.0, yaw=-90.0)], lights=[red], junction=(30, 50), speed=5.0)
    r = _rules(sc, path)
    assert r["binding_kind"] == "red_light", r
    # a yellow the ego can still stop for binds as a red does
    yellow = Light(id=1, state="yellow", x=31.0, y=5.0, z=0.0, stop_points=[[29.0, 0.0, 0.0, 1, -1]])
    _, path, sc = _scene([_obj(40.0, 23.0, vy=-8.0, yaw=-90.0)], lights=[yellow], junction=(30, 50), speed=5.0)
    assert _rules(sc, path)["binding_kind"] == "red_light"


def test_lane_relation_and_route_lane_changes():
    ego = Ego(0, 0, 0, 0, 0, 0, 0, 0, 2, 1, road_id=5, lane_id=-2)
    rel = {lid: T.lane_relation(ego, Obj(1, "v", "vehicle", 0, 0, 0, 0, 0, 0, 1, 1, 1,
                                         road_id=5, lane_id=lid))
           for lid in (-2, -1, -3, 1, -5)}
    assert rel == {-2: "same", -1: "left", -3: "right", 1: "oncoming", -5: "other"}, rel
    route, _, _ = _scene(n=10)
    route.lanes = [[3, -1]] * 4 + [[3, -2]] * 3 + [[4, -2]] * 3
    assert T.route_lane_changes(route) == {4: "right"}


def test_every_arm_matches_its_layout():
    objs = [_obj(40.0 + 3 * k, 0.5 * k, "vehicle" if k % 2 else "pedestrian", vx=1.0, oid=k)
            for k in range(20)]
    route, path, sc = _scene(objs, junction=(60, 70))
    raw = extract.concepts_from_scene(sc, path)
    f = T.tick_features(sc, path, route.commands, {}, raw, {})
    assert len(f["nav"]) == len(T.NAV_NAMES)
    for arm in ("named_pdm", "named_rules", "objects", "objects_pdm", "attributes", "objects_pdm_internals"):
        assert len(f[arm]) == len(T.arm_layout(arm)[0]), arm
        assert np.all(np.isfinite(f[arm])), arm
    assert set(np.unique(f["attributes"])) <= {0.0, 1.0} and f["attributes"].sum() > 0
    assert len(T.random_features(np.array([f["objects"]]), 0)[0]) == T.RANDOM_DIM
    for arm in T.ARMS:
        names, groups = T.arm_layout(arm)
        cols = sorted(c for _, cs in groups for c in cs)
        assert cols == list(range(len(names))), arm       # every column in exactly one group
    # named_pdm equals stage 3's concepts when PDM-Lite flags nothing
    assert np.array_equal(f["named_pdm"], schema.encode(schema.discretize(dict(raw))))


def test_group_lasso_orders_the_informative_group_first():
    rng = np.random.RandomState(0)
    n = 600
    X = rng.normal(size=(n, 6)).astype(np.float32)
    ys = (X[:, 2] > 0).astype(np.int64)                   # speed class from group 1 only
    yl = (X[:, 5] > 0).astype(np.int64)                   # lateral from group 2 only
    groups = [("g0", [0, 1]), ("g1", [2, 3]), ("g2", [4, 5])]
    mu, sd = taxonomy_train.standardise(X)
    order = taxonomy_train.entry_order(torch.as_tensor(X), torch.as_tensor(ys), torch.as_tensor(yl),
                                 groups, torch.as_tensor(mu), torch.as_tensor(sd))
    assert order[0][0] == 1 and order[1][0] == 1, order[:2]
    n_speed = taxonomy_train.N_SPEED
    assert order[n_speed][0] == 2 and order[n_speed + 1][0] == 2, order[n_speed:n_speed + 2]
    ms, ml = taxonomy_train.budget_masks(order, groups, [], 6, 1)
    assert ms[0].tolist() == [0, 0, 1, 1, 0, 0] and ml[0].tolist() == [0, 0, 0, 0, 1, 1]


def test_comparer_verdicts():
    rng = np.random.RandomState(1)
    n = 2000
    a = {"route": np.repeat(np.arange(40), n // 40), "speed_class": rng.randint(0, 11, n),
         "lateral_action": rng.randint(0, 5, n)}
    a["target_speed_kmh"] = taxonomy_gates.CLASS_KMH[a["speed_class"]]
    perfect = (a["speed_class"], a["lateral_action"], 1)
    c = taxonomy_gates.Comparer(a, n_boot=200)
    same = c.compare(perfect, perfect)
    assert same["verdict"] == "non-inferior" and same["equivalent"]
    wrong = ((a["speed_class"] + 3) % 11, (a["lateral_action"] + 1) % 5, 1)
    r = c.compare(perfect, wrong)
    assert r["verdict"] == "worse" and r["speed_acc"]["lo"] > 0.5, r["speed_acc"]
    assert c.compare(wrong, perfect)["verdict"] == "non-inferior"


def test_obeyed_reads_each_expectation():
    p_slow = (np.eye(11)[[2]], np.eye(5)[[0]])
    p_fast = (np.eye(11)[[8]], np.eye(5)[[0]])
    p_stop = (np.eye(11)[[0]], np.eye(5)[[0]])
    ob = world_edits.obeyed
    assert ob("slower", p_fast, p_slow)[0] and not ob("slower", p_slow, p_slow)[0]
    assert ob("not_faster", p_slow, p_slow)[0] and not ob("not_faster", p_slow, p_fast)[0]
    assert ob("not_slower", p_fast, p_fast)[0] and not ob("not_slower", p_fast, p_slow)[0]
    assert ob("faster", p_slow, p_fast)[0] and ob("stop", p_fast, p_stop)[0]
    assert ob("keep", p_fast, p_fast)[0] == (world_edits.train_head.LAT["keep"] == 0)


def test_bootstrap_keeps_every_action_and_partial_runs_never_pass():
    rng = np.random.RandomState(3)
    n = 2000
    a = {"route": np.repeat(np.arange(40), n // 40), "speed_class": rng.randint(0, 11, n),
         "lateral_action": np.zeros(n, np.int64)}
    a["lateral_action"][a["route"] == 7] = 1                 # a rare action, on one route
    a["target_speed_kmh"] = taxonomy_gates.CLASS_KMH[a["speed_class"]]
    c = taxonomy_gates.Comparer(a, n_boot=300)
    assert 0 < len(c.W) < 300 and np.all(c.W[:, 7] > 0)      # resamples without route 7 dropped
    p = (a["speed_class"], a["lateral_action"], 1)
    preds = {(arm, "route", h): p for arm in T.ARMS for h in taxonomy_gates.BUDGETS + ("linear",)}
    g = taxonomy_gates.gates(a, preds, ["route"])
    assert g["summary"]["sufficiency"] == "missing" and g["summary"]["attribute_bank"] == "missing", g["summary"]
    ok = {"obedience": {"status": "pass"}, "slot_world": {"status": "pass"}}
    town = {"split": "town", "variant": "", "attribute_bank_edits": {h: ok for h in taxonomy_gates.BUDGETS}}
    g = taxonomy_gates.gates(a, preds, ["route"], town)            # edits from the wrong split
    assert {r["status"] for r in g["attribute_bank_edits"]} == {"missing"}
    tmp = tempfile.mkdtemp()
    try:                                                     # one of C's three seeds: incomplete
        os.makedirs(os.path.join(tmp, "oof", "random", "route"))
        np.savez(os.path.join(tmp, "oof", "random", "route", "linear_seed0.npz"),
                 ps=np.eye(11)[a["speed_class"]], pl=np.eye(5)[a["lateral_action"]])
        assert taxonomy_gates.load_preds(tmp, "random", "route", "linear") is None
        assert taxonomy_gates.collect(tmp) == {}
        os.makedirs(os.path.join(tmp, "oof", "named_rules", "route"))        # a stale extra seed
        for seed in (0, 5):
            np.savez(os.path.join(tmp, "oof", "named_rules", "route", "linear_seed{}.npz".format(seed)),
                     ps=np.eye(11)[a["speed_class"]], pl=np.eye(5)[a["lateral_action"]])
        assert taxonomy_gates.load_preds(tmp, "named_rules", "route", "linear") is None
    finally:
        shutil.rmtree(tmp)


def test_d_slot_edits_change_one_attribute():
    _, path, sc = _scene([_obj(50.0, 0.0, vx=5.0)])
    raw = extract.concepts_from_scene(sc, path)
    d = T.attributes(sc, path, raw)
    on = {T.ATTRIBUTE_NAMES[k] for k in np.flatnonzero(d)}
    assert "vehicle same 20-40 approaching" in on, on
    v = world_edits.attribute_slot_edit("gap_closer", sc, path, raw, d)
    changed = {T.ATTRIBUTE_NAMES[k]: v[k] for k in np.flatnonzero(v != d)}
    assert changed == {"vehicle same 20-40 approaching": 0.0, "vehicle same 10-20 approaching": 1.0}, changed
    v = world_edits.attribute_slot_edit("red_at_line", sc, path, raw, d)
    assert {T.ATTRIBUTE_NAMES[k] for k in np.flatnonzero(v != d)} == {"light_ahead=red"}


def test_world_edits_change_the_scene_as_named():
    route, path, sc = _scene()
    raw = extract.concepts_from_scene(sc, path)
    ed = world_edits.edit_scene("red_at_line", sc, path, raw)
    r = extract.concepts_from_scene(ed, path)
    assert r["binding_kind"] == "red_light" and abs(r["dist_to_stop_line_m"] - 1.5) < 1.01, r
    assert sc.lights == []                                # the original is untouched
    r = extract.concepts_from_scene(world_edits.edit_scene("pedestrian_12m", sc, path, raw), path)
    assert r["vru_in_conflict_zone"] and r["binding_kind"] == "vru", r
    ed = world_edits.edit_scene("obstacle_15m", sc, path, raw)
    frame = T.Frame(ed, path)
    assert [rec["lane"] for rec in T.scene_objects(ed, frame)] == ["same"]
    assert "static_obstacle same 10-20 stationary" in {
        T.ATTRIBUTE_NAMES[k] for k in np.flatnonzero(T.attributes(ed, path, extract.concepts_from_scene(ed, path)))}
    r = extract.concepts_from_scene(ed, path)
    assert r["binding_kind"] == "static_obstacle" and abs(r["binding_gap_m"] - 15.0) < 1.01, r
    assert T.fallback_raw(ed, path, r, ("none", None))[0]["bypass_required"]
    assert world_edits.edit_scene("lead_closer", sc, path, raw) is None
    _, jpath, jsc = _scene(junction=(30, 40))                # a junction before 15 m: no insert
    assert world_edits.edit_scene("obstacle_15m", jsc, jpath, extract.concepts_from_scene(jsc, jpath)) is None
    route, path, sc = _scene([_obj(50.0, 0.0, vx=5.0)])
    raw = extract.concepts_from_scene(sc, path)
    assert raw["binding_kind"] == "lead_vehicle" and 20.0 <= raw["lead_gap_m"] < 40.0
    r = extract.concepts_from_scene(world_edits.edit_scene("lead_closer", sc, path, raw), path)
    assert 10.0 <= r["lead_gap_m"] < 20.0, r["lead_gap_m"]
    r = extract.concepts_from_scene(world_edits.edit_scene("remove_lead", sc, path, raw), path)
    assert r["binding_kind"] == "none"


def test_taxonomy_train_runs_every_head_on_a_tiny_dataset():
    rng = np.random.RandomState(2)
    n = 400
    red = Light(id=1, state="red", x=45.0, y=3.0, z=0.0, stop_points=[[40.0, 0.0, 0.0, 1, -1]])
    worlds = [_scene(), _scene([_obj(50.0, 0.0, vx=5.0)]), _scene(lights=[red]),
              _scene([_obj(40.0, 0.0, "static_obstacle", hh=0.5)])]
    valid = np.array([schema.encode(schema.discretize(_rules(sc, path))) for _, path, sc in worlds], np.float32)
    which = rng.randint(0, len(valid), n)
    concepts_rules = valid[which]
    a = {"nav": rng.normal(size=(n, len(T.NAV_NAMES))).astype(np.float32), "named_rules": concepts_rules,
         "ego_speed_mps": rng.uniform(0, 10, n).astype(np.float32),
         "ego_accel_mps2": rng.normal(size=n).astype(np.float32),
         "speed_class": np.array([8, 4, 0, 2])[which], "lateral_action": (which == 3).astype(np.int64),
         "route": np.repeat(np.arange(8), n // 8), "fold_route": np.repeat(np.arange(4), n // 4)}
    tmp = tempfile.mkdtemp()
    old = taxonomy_train.MLP_EPOCHS, taxonomy_train.PATH_ITERS
    taxonomy_train.MLP_EPOCHS, taxonomy_train.PATH_ITERS = 3, 10
    try:
        taxonomy_train.run_arm(a, "named_rules", "route", ["linear", "group", "scalar", "mlp"], tmp,
                         seeds=(0,), variants=("", "+speed"), log=lambda *x: None)
        files = sorted(os.listdir(os.path.join(tmp, "oof", "named_rules", "route")))
        assert "linear_seed0.npz" in files and "group15+speed_seed0.npz" in files, files
        assert len(files) == 2 * 8, files
        o = np.load(os.path.join(tmp, "oof", "named_rules", "route", "linear_seed0.npz"))
        assert np.allclose(o["ps"].sum(1), 1.0, atol=1e-5)      # every tick predicted once
        h = world_edits.load_head(os.path.join(tmp, "heads", "named_rules", "route", "group5_seed0_fold0.pt"))
        assert int(h.mask_s[0].sum()) <= len(T.NAV_NAMES) + 5 * 7      # 5 groups of at most 7 slots
        # a saved fold head reproduces its out-of-fold predictions
        heads = world_edits.load_fold_heads(tmp, "named_rules", "route", "linear")
        rows = np.flatnonzero(a["fold_route"] == 2)
        ps, _ = world_edits.predict(heads[2], world_edits.rows_of(a, rows), "named_rules", "")
        assert np.allclose(ps, o["ps"][rows], atol=1e-5)
        slot = world_edits.slot_edits(a, "route", heads, "named_rules", "")
        assert set(slot) == set(world_edits.train_head.EDITS)
    finally:
        taxonomy_train.MLP_EPOCHS, taxonomy_train.PATH_ITERS = old
        shutil.rmtree(tmp)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("{} tests passed".format(len(fns)))
