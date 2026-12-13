"""Offline checks for the concept predictor: visible-Scene labels (rule 1), the table builder, the trainer, the encoder's pooling.

Run from the repo root:  python closed_loop/tests/test_predictor.py

Scenes are built by hand on a straight route along +x (1 m spacing, yaw 0),
so in CARLA's left-handed frame +y is to the right of the route.
"""

import argparse
import csv
import glob
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from closed_loop import camera_visibility as V, concept_predictor as P, dataset, encode_frames, extract, predictor_data as D, schema, static_visibility as S  # noqa: E402
from closed_loop.scene import Ego, History, Light, Obj, Route, Scene, StopSign, dumps, scene_from_dict  # noqa: E402

N_ROUTE = 200


def _route():
    return Route(xy=[[float(i), 0.0] for i in range(N_ROUTE)], z=[0.0] * N_ROUTE,
                 yaw_deg=[0.0] * N_ROUTE, is_junction=[False] * N_ROUTE,
                 commands=["LANEFOLLOW"] * N_ROUTE, map_name="Town03")


def _scene(x=20.0, objects=(), lights=(), signs=(), tick=0, visible=None, history=None):
    ego = Ego(x=x, y=0.0, z=0.0, yaw_deg=0.0, speed_mps=8.0, accel_mps2=0.0, vx=8.0, vy=0.0,
              half_length_m=2.4, half_width_m=0.9, road_id=1, lane_id=-1, in_junction=False)
    return Scene(tick=tick, time_s=tick / 20.0, route_index=int(x), ego=ego, lane_width_m=3.5,
                 speed_limit_kmh=50.0, speed_limit_source="map", objects=list(objects),
                 lights=list(lights), stop_signs=list(signs), history=history or History(),
                 visible=visible)


def _ped(x, oid=5):
    return Obj(id=oid, type_id="walker.pedestrian.0001", role="pedestrian", x=x, y=0.5, z=1.0,
               yaw_deg=90.0, vx=0.0, vy=0.0, half_length_m=0.3, half_width_m=0.3, half_height_m=0.9)


CAR = Obj(id=6, type_id="vehicle.audi.tt", role="vehicle", x=50.0, y=0.0, z=0.0, yaw_deg=0.0,
          vx=5.0, vy=0.0, half_length_m=2.3, half_width_m=0.9, half_height_m=0.8,
          road_id=1, lane_id=-1, lane_dist_m=0.1, in_junction=False)
RED = Light(id=7, state="red", x=42.0, y=3.0, z=5.0, stop_points=[[40.0, 0.0, 0.0, 1, -1]])
SIGN = StopSign(id=8, x=45.0, y=0.0, z=0.0)


def test_visible_scene_drops_what_no_sensor_saw():
    path = _route().path()
    sc = _scene(objects=[_ped(35.0), CAR], lights=[RED], signs=[SIGN])
    full, _ = D.concepts_on(sc, path)
    assert full["binding_constraint"] == "vru" and full["light_state_ego_lane"] == "red", full
    assert full["stop_sign_pending"] and full["lead_closing_rate"] is not None, full
    assert D.concepts_on(D.visible_scene(sc, {5, 6, 7, 8}), path)[0] == full
    c = D.concepts_on(D.visible_scene(sc, {6, 7, 8}), path)[0]          # the pedestrian is hidden
    assert not c["vru_in_conflict_zone"] and c["binding_constraint"] == "red_light", c
    c = D.concepts_on(D.visible_scene(sc, {6, 8}), path)[0]             # and the light
    assert c["light_state_ego_lane"] == "none" and c["binding_constraint"] == "stop_sign", c
    c = D.concepts_on(D.visible_scene(sc, set()), path)[0]              # nothing seen
    assert c["binding_constraint"] == "none" and not c["stop_sign_pending"], c
    assert c["lead_closing_rate"] is None and c["speed_limit_class"] == full["speed_limit_class"], c
    v = D.visible_scene(sc, set())
    assert v.ego is sc.ego and v.history is sc.history and len(sc.objects) == 2   # the original is untouched


def test_seen_ids_thresholds_and_the_clip_window():
    sc = _scene(visible={"camera": [[7, 25], [8, 5]], "lidar": [[8, 3], [9, 2]]})
    assert D.seen_ids(sc, "camera") == {7} and D.seen_ids(sc, "lidar") == {8}
    assert D.seen_ids(sc, "both") == {7, 8}
    assert D.seen_ids(_scene(), "camera") is None
    frames = np.array([0, 5, 10, 15, 20])
    # the tick's frame, then the latest frame at or before 0.5 s (10 ticks) earlier
    assert D.clip_frames(frames, [20, 15, 5]).tolist() == [[4, 2], [3, 1], [1, 0]]
    assert frames[D.clip_frames(frames, [17], clip=3)[0]].tolist() == [15, 5, 0]   # none that early: the first


def test_scene_log_keeps_visibility():
    sc = _scene(visible={"camera": [[7, 25]], "lidar": []})
    back = scene_from_dict(json.loads(dumps(sc)))
    assert back.visible == sc.visible and back == sc
    old = json.loads(dumps(_scene()))
    del old["visible"]                                  # a log from before the field
    assert scene_from_dict(old).visible is None


def test_odometry_pads_the_history():
    h = History(samples=[[0.2, 19.0, 0.0, -10.0, 6.0], [0.4, 18.0, 0.0, -20.0, 4.0]])
    v = D.odometry(_scene(history=h))
    assert len(v) == 2 + 2 * D.HISTORY_SAMPLES
    assert v[:2] == [0.8, 0.0] and v[2:6] == [0.6, 10.0 / 45.0, 0.4, 20.0 / 45.0], v[:6]
    assert v[-2:] == [0.4, 20.0 / 45.0]                 # the oldest sample repeats
    assert len(D.odometry(_scene())) == 2 + 2 * D.HISTORY_SAMPLES


def _write_run(run, rid, n_ticks, seen_at, lights=(), sensors=("camera", "lidar"), static=None):
    """A fake camera label run: one route, the ego 1 m per tick along +x from 20 m,
    a pedestrian standing in its path at 60 m, and PDM-Lite's planner reporting a
    lane change to the left 20 m ahead. Ticks that are multiples of 5 carry
    visibility records from the sensors given; the camera sees the pedestrian
    only on the ticks in seen_at, the lidar always; no sensor sees the lights.
    static: static_visibility's light and stop-sign pixels per frame tick
    ({tick: [[id, n], ...]}; none seen by default); False writes no file."""
    d = os.path.join(run, str(rid), "pdm_label")
    os.makedirs(d)
    route = _route()
    path = route.path()
    name = "RouteScenario_{}".format(rid)
    with open(os.path.join(d, "scenes_{}.jsonl".format(name)), "w") as fs, \
            open(os.path.join(d, "ticks_{}.csv".format(name)), "w", newline="") as fc:
        fs.write(dumps(route) + "\n")
        w = csv.writer(fc)
        w.writerow(["tick", "pdm_target_speed_mps", "pdm_brake", "pdm_lane_change_dir",
                    "pdm_lane_change_dist_m", "raw_json"])
        for t in range(n_ticks):
            vis = None
            if t % 5 == 0:
                vis = {"camera": [[5, 30]] if t in seen_at else [], "lidar": [[5, 10]]}
                vis = {k: v for k, v in vis.items() if k in sensors}
            sc = _scene(x=20.0 + t, objects=[_ped(60.0)], lights=lights, tick=t, visible=vis)
            fs.write(dumps(sc) + "\n")
            w.writerow([t, "8.0", "0", "left", "20.0", json.dumps(extract.concepts_from_scene(sc, path))])
    res = {"_checkpoint": {"records": [{"status": "Completed", "scenario_name": "PedestrianCrossing_1",
                                        "town_name": "Town03", "scores": {"score_composed": 100.0},
                                        "infractions": {}}]}}
    with open(os.path.join(d, "results.json"), "w") as f:
        json.dump(res, f)
    if "camera" in sensors and static is not False:
        with open(os.path.join(d, "static_visible.json"), "w") as f:
            json.dump({str(t): (static or {}).get(t, []) for t in range(0, n_ticks, 5)}, f)


def test_table_build_labels_what_the_clip_saw():
    tmp = tempfile.mkdtemp()
    try:
        _write_run(os.path.join(tmp, "run"), 101, 30, seen_at={10})
        a, m = D.build(os.path.join(tmp, "run"), os.path.join(tmp, "out"), log=lambda *x: None)
        assert len(a["tick"]) == 30 and a["family"][0] == "PedestrianCrossing" and a["town"][0] == "Town03"
        vru = schema._OFFSETS["vru_in_conflict_zone"]
        assert (a["full"][:, vru] == 1.0).all()             # the pedestrian is always in the path
        by_tick = {int(t): i for i, t in enumerate(a["tick"])}
        cam = a["visible_camera"]
        # seen at 10: visible on tick 10 only, not on 20, whose clip holds frame 10 as
        # its earlier frame (that frame shows where the pedestrian was, not where it is).
        # Unseen, the pedestrian is unknown (NaN), not absent: the full Scene has it
        for t in (0, 5, 15, 20, 25):
            assert np.isnan(cam[by_tick[t], vru]), (t, cam[by_tick[t], vru])
        assert cam[by_tick[10], vru] == 1.0
        assert cam[by_tick[15], schema._OFFSETS["junction_phase"]] == a["full"][by_tick[15], schema._OFFSETS["junction_phase"]]
        assert a["clip_ticks"][by_tick[15]].tolist() == [15, 5] and a["clip_ticks"][by_tick[5]].tolist() == [5, 0]
        assert np.isnan(cam[by_tick[11]]).all() and a["clip_ticks"][by_tick[11]].tolist() == [-1, -1]
        assert (a["visible_lidar"][[by_tick[t] for t in range(0, 30, 5)], vru] == 1.0).all()
        h = m["hidden"]["camera"]
        assert h["ticks"] == 6 and h["unknown"]["vru_in_conflict_zone"] == 5, h
        assert h["unknown"]["binding_constraint"] == 5 and h["unknown"]["junction_phase"] == 0, h
        assert m["hidden"]["lidar"]["unknown"]["vru_in_conflict_zone"] == 0
        assert m["visibility"]["coverage"]["camera"] == {"objects": [1, 1], "lights": [0, 0],
                                                         "stop_signs": [0, 0]}
        # the pedestrian binds, so its gap is the binding gap; a pedestrian is no obstacle
        assert np.allclose(a["vru_gap_m"], a["binding_gap_m"]) and np.isnan(a["obstacle_gap_m"]).all()
        # stage 3's labels carry the route's lane change; the table's PDM-Lite labels don't
        kept, _ = dataset.load_route(os.path.join(tmp, "run", "101"))
        assert {r["concepts"]["lane_change_required"] for r in kept} == {"left"}
        assert {schema.decode(v)["lane_change_required"] for v in a["pdm"]} == {"none"}
        assert {schema.decode(v)["target_lane_free"] for v in a["pdm"]} == {None}
        assert os.path.exists(os.path.join(tmp, "out", "table.npz"))
    finally:
        shutil.rmtree(tmp)


def test_table_build_stops_when_sensor_ids_are_not_scene_ids():
    tmp = tempfile.mkdtemp()
    try:
        _write_run(os.path.join(tmp, "run"), 101, 10, seen_at={0}, lights=[RED])
        try:
            D.build(os.path.join(tmp, "run"), os.path.join(tmp, "out"), log=lambda *x: None)
        except ValueError as e:
            assert "camera lights" in str(e) and "lidar lights" in str(e) and "objects" not in str(e), e
        else:
            raise AssertionError("a light no sensor ever saw should stop the build")
    finally:
        shutil.rmtree(tmp)


def test_table_build_with_a_camera_only_run():
    """The first camera run has no lidar: its lidar and both labels stay NaN, and
    only the camera's ids are checked."""
    tmp = tempfile.mkdtemp()
    try:
        _write_run(os.path.join(tmp, "run"), 101, 30, seen_at={10}, sensors=("camera",))
        a, m = D.build(os.path.join(tmp, "run"), os.path.join(tmp, "out"), log=lambda *x: None)
        vru = schema._OFFSETS["vru_in_conflict_zone"]
        by_tick = {int(t): i for i, t in enumerate(a["tick"])}
        assert a["visible_camera"][by_tick[10], vru] == 1.0 and np.isnan(a["visible_camera"][by_tick[15], vru])
        assert np.isnan(a["visible_lidar"]).all() and np.isnan(a["visible_both"]).all()
        assert list(m["visibility"]["coverage"]) == ["camera"], m["visibility"]["coverage"]
        assert m["hidden"]["lidar"]["ticks"] == 0 and m["hidden"]["camera"]["ticks"] == 6
    finally:
        shutil.rmtree(tmp)


def test_table_build_takes_light_pixels_from_static_visibility():
    """The agent's own light record is replaced by static_visibility's; a camera
    route without static_visible.json stops the build."""
    tmp = tempfile.mkdtemp()
    try:
        # the light is red at the ego's lane from tick 0; static_visibility sees it on ticks 0 and 5 only
        _write_run(os.path.join(tmp, "run"), 101, 10, seen_at={0}, lights=[RED], sensors=("camera",),
                   static={0: [[RED.id, 50]], 5: [[RED.id, 5]]})
        sc = os.path.join(tmp, "run", "101", "pdm_label")
        log = glob.glob(os.path.join(sc, "scenes_*.jsonl"))[0]
        lines = open(log).read().splitlines()
        lines = [l.replace('"camera": [', '"camera": [[%d, 900], ' % RED.id, 1) if '"camera": [' in l else l
                 for l in lines]    # the agent claimed the light on every frame
        open(log, "w").write("\n".join(lines) + "\n")
        a, m = D.build(os.path.join(tmp, "run"), os.path.join(tmp, "out"), log=lambda *x: None)
        light = schema._OFFSETS["light_state_ego_lane"]
        by_tick = {int(t): i for i, t in enumerate(a["tick"])}
        full, cam = a["full"][by_tick[5]], a["visible_camera"]
        assert not np.array_equal(cam[by_tick[0]], cam[by_tick[5]])      # 50 px seen, 5 px not
        assert np.array_equal(cam[by_tick[0], light:light + 4], full[light:light + 4])
        os.remove(os.path.join(sc, "static_visible.json"))
        try:
            D.build(os.path.join(tmp, "run"), os.path.join(tmp, "out2"), log=lambda *x: None)
        except ValueError as e:
            assert "static_visible.json" in str(e), e
        else:
            raise AssertionError("a camera route without static_visible.json should stop the build")
    finally:
        shutil.rmtree(tmp)


def test_stop_marking_and_lamp_facing():
    # a flat road (z = 0) seen from 2 m up, looking along +x and tilted down by its own height
    cam = _camera_at(0.0, 0.0, 0.0)
    cam[2, 3] = 2.0
    w, h, fov = 200, 100, 90.0
    f = V.focal(w, fov)
    rows = np.arange(h) - h / 2.0
    depth = np.where(rows[:, None] > 0, 2.0 * f / np.maximum(rows[:, None], 1e-9), V.FAR_M) * np.ones((1, w))
    def road(x0, x1, half_width):      # pixels on the road from x0 to x1 m ahead, |y| <= half_width
        return sum(int(np.sum(np.abs((np.arange(w) - w / 2.0) * 2.0 / r) <= half_width))
                   for r in rows if r > 0 and x0 <= 2.0 * f / r <= x1)
    # the stop point 10 m ahead in the ego's lane: the road 7 to 13 m ahead, 3.5 m wide
    along = V.visible_pixels(depth, cam, fov, [V.stop_marking(9, 10.0, 0.0, 0.0, 0.0, 3.5)])[9]
    assert abs(along - road(7.0, 13.0, 1.75)) <= 0.05 * along, (along, road(7.0, 13.0, 1.75))
    # turned 90 degrees, the same box lies across the road: 8.25 to 11.75 m ahead, 6 m wide
    across = V.visible_pixels(depth, cam, fov, [V.stop_marking(9, 10.0, 0.0, 0.0, 90.0, 3.5)])[9]
    assert abs(across - road(8.25, 11.75, 3.0)) <= 0.05 * across, (across, road(8.25, 11.75, 3.0))
    # a head 10 m ahead, 3 m up, for a lane running +x: its lamps face -x, at the camera
    head = V.pose(10.0, 0.0, 5.0, 0.0)
    assert V.faces(head, cam, 0.0)
    assert not V.faces(head, cam, 180.0)                      # a light for the other direction: its back
    assert not V.faces(V.pose(1.0, 2.5, 5.0, 0.0), cam, 0.0)  # beside the camera: 60+ degrees off its lamps
    assert V.faces(V.pose(6.0, 2.5, 3.0, 0.0), cam, 0.0)      # ahead and to the side: 25 degrees


def test_static_visibility_counts_a_light_that_faces_the_camera():
    """End to end on a fake run: depth PNGs as the agent writes them (CARLA's B, G, R
    bytes through OpenCV), a probe file, the Scene light matched by its pole."""
    tmp = tempfile.mkdtemp()
    try:
        run = os.path.join(tmp, "run")
        _write_run(run, 101, 10, seen_at=set(), lights=[RED], sensors=("camera",), static=False)
        d = os.path.join(run, "101", "pdm_label")
        for t in (0, 5):                     # a wall at x = 42, the light's pole, seen from 2 m up
            os.makedirs(os.path.join(d, "frames", str(t)))
            cam = _camera_at(20.0 + t, 0.0, 0.0)
            cam[2, 3] = 2.0
            v = np.round((42.0 - cam[0, 3]) / V.FAR_M * (256.0 ** 3 - 1)) * np.ones((100, 200))
            low, mid, high = v % 256, (v // 256) % 256, v // 65536
            Image.fromarray(np.stack([low, mid, high], -1).astype(np.uint8)).save(   # PNG R = CARLA's R
                os.path.join(d, "frames", str(t), "simlingo_front_depth.png"))
            with open(os.path.join(d, "frames", str(t), "camera.json"), "w") as f:
                json.dump({"camera_to_world": cam.tolist(), "width": 200, "height": 100, "fov": 90}, f)
        route_name = json.loads(open(glob.glob(os.path.join(d, "scenes_*.jsonl"))[0]).readline())["map_name"]
        head = {"box_to_world": V.pose(42.0, 3.0, 5.0, 0.0).tolist(), "extent": [0.3, 0.3, 0.6]}

        def probe(lane_yaw, x=42.0):
            os.makedirs(os.path.join(tmp, "probe"), exist_ok=True)
            with open(os.path.join(tmp, "probe", "static_Town.json"), "w") as f:
                json.dump({"map_name": route_name, "stop_signs": [], "lights": [
                    {"id": 1, "x": x, "y": 3.0, "z": 5.0, "lane_yaw_deg": [lane_yaw], "heads": [head]}]}, f)
            return S.load_probe(os.path.join(tmp, "probe"))

        out, n = S.route(os.path.join(run, "101"), probe(0.0))      # lamps face -x: the camera
        assert set(out) == {"0", "5"} and out["0"][0][0] == RED.id and out["0"][0][1] > 20, out
        assert n["frames"] == 2 and n["light_after"] == 2, n
        out, n = S.route(os.path.join(run, "101"), probe(180.0))    # the same head, facing away
        assert out == {"0": [], "5": []} and n["light_after"] == 0, out
        try:
            S.route(os.path.join(run, "101"), probe(0.0, x=50.0))
        except ValueError as e:
            assert "not in the probe" in str(e)
        else:
            raise AssertionError("a Scene light the probe doesn't have should stop the script")
    finally:
        shutil.rmtree(tmp)


def test_stop_boxes_follow_the_maps_stop_records():
    """A painted stop counts by its road box, a pole sign by its mesh, a stop with
    both by both. The lane's records decide; without any, records within OWN_M of
    the sign actor do; another lane's paint farther away doesn't; a stop with no
    paint and no mesh has nothing to see."""
    mesh = {"box_to_world": V.pose(12.0, 4.0, 1.5, 0.0).tolist(), "extent": [0.1, 0.4, 0.4],
            "name": "BP_Stop2_SM_0", "distance_m": 0.5}
    road = {"box_to_world": V.pose(12.0, 0.0, 0.0, 0.0).tolist(), "extent": [1.0, 1.0, 0.1],
            "name": "Road_Marking_Town05_12_SM_0", "distance_m": 2.0}
    neighbour = {"name": S.PAINTED, "distance_m": 3.4}

    def stop(lane, nearby=(road,), records=(neighbour,)):
        return {"x": 10.0, "y": 0.0, "z": 0.0, "actor": [12.0, 4.0, 0.0],
                "lane_yaw_deg": 0.0, "lane_width_m": 3.5, "nearby": list(nearby),
                "lane_records": [{"name": n} for n in lane], "records": list(records)}

    painted = S.stop_boxes(7, stop([S.PAINTED]))
    assert len(painted) == 1 and np.allclose(painted[0][1][:3, 3], [10.0, 0.0, 0.0]), painted
    pole = S.stop_boxes(7, stop(["Sign_Stop"], nearby=[mesh, road]))
    assert len(pole) == 1 and np.allclose(pole[0][1][:3, 3], [12.0, 4.0, 1.5]), pole
    assert len(S.stop_boxes(7, stop([S.PAINTED, "Sign_Stop"], nearby=[mesh, road]))) == 2
    assert len(S.stop_boxes(7, stop([], records=[{"name": S.PAINTED, "distance_m": 0.5}]))) == 1
    assert S.stop_boxes(7, stop([])) == []                  # the neighbour's paint, 3.4 m away
    assert S.stop_boxes(7, stop(["Sign_Stop"])) == []       # a sign record but no sign in the world


def _camera_at(x, y, yaw_deg):
    """4 x 4 camera-to-world for a camera at (x, y, 0) turned yaw_deg about z (CARLA's matrix)."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def _at(x, y, z):
    m = np.eye(4)
    m[:3, 3] = [x, y, z]
    return m


def test_camera_visibility_counts_the_pixels_on_each_box():
    """A wall 10 m in front of a 200 x 100 camera with a 90 degree field of view
    (f = 100 px, so a pixel is 0.1 m on the wall): a box at the wall gets the
    pixels whose wall point is inside it; a box behind the wall or out of view
    gets none. Box faces sit between pixels, so rounding can't move a pixel."""
    depth = np.full((100, 200), 10.0)

    def wall(lo_right, hi_right, lo_up, hi_up):
        """Pixels whose wall point is within these bounds (meters right and up)."""
        cols = [i for i in range(200) if lo_right <= (i - 100) / 10.0 <= hi_right]
        rows = [i for i in range(100) if lo_up <= -(i - 50) / 10.0 <= hi_up]
        return len(cols) * len(rows)

    e = (0.5, 1.03, 1.03)                       # 1.13 m with the margin
    expect = wall(-1.13, 1.13, -1.13, 1.13)
    boxes = [V.box("wall_box", _at(10.0, 0.0, 0.0), e),
             V.box("behind", _at(20.0, 0.0, 0.0), e),
             V.box("out_of_view", _at(10.0, 100.0, 0.0), e),
             V.box("around_camera", _at(0.0, 0.0, 0.0), (2.0, 2.0, 2.0))]
    assert V.visible_pixels(depth, np.eye(4), 90.0, boxes) == {"wall_box": expect}
    # the same scene seen from a camera elsewhere, turned to the left: same pixels
    cam = _camera_at(5.0, 5.0, 90.0)              # looks along +y
    moved = [V.box("wall_box", _at(5.0, 15.0, 0.0) @ _camera_at(0, 0, 90.0), e)]
    assert V.visible_pixels(depth, cam, 90.0, moved) == {"wall_box": expect}
    # the floor cut drops the box's bottom: only from 1.5 m above it up
    cut = V.visible_pixels(depth, np.eye(4), 90.0, [V.box("cut", _at(10.0, 0.0, 0.0), e, 1.5)])
    assert cut == {"cut": wall(-1.13, 1.13, -1.03 + 1.5, 1.13)}, cut
    # two boxes with one key (a light's heads) add up
    two = [V.box(7, _at(10.0, -0.55, 0.05), (0.1, 0.2, 0.2)), V.box(7, _at(10.0, 0.55, 0.05), (0.1, 0.2, 0.2))]
    heads = wall(-0.85, -0.25, -0.25, 0.35) + wall(0.25, 0.85, -0.25, 0.35)
    assert V.visible_pixels(depth, np.eye(4), 90.0, two) == {7: heads}


def test_depth_decoding():
    """CARLA packs depth/1000 m into R + 256 G + 65536 B over 2^24 - 1; images arrive as B, G, R, A."""
    meters = np.array([[0.0, 12.345, 999.9]])
    n = np.round(meters / 1000.0 * (256 ** 3 - 1)).astype(np.int64)
    bgra = np.stack([n // 65536, (n // 256) % 256, n % 256, np.full_like(n, 255)], -1).astype(np.uint8)
    assert np.allclose(V.decode_depth(bgra), meters, atol=1e-3)


def _random_concepts(rng):
    kinds = schema.spec("binding_constraint")["values"]
    raw = {"binding_kind": kinds[rng.randint(len(kinds))], "binding_gap_m": rng.uniform(0, 60),
           "time_to_conflict_s": rng.uniform(0, 6),
           "light_state": ["none", "green", "yellow", "red"][rng.randint(4)],
           "dist_to_stop_line_m": rng.uniform(0, 39), "stop_sign_pending": rng.rand() < 0.3,
           "vru_in_conflict_zone": rng.rand() < 0.3,
           "lane_change_required": ["none", "left", "right"][rng.randint(3)],
           "target_lane_free": rng.rand() < 0.5, "bypass_required": rng.rand() < 0.3,
           "lateral_offset_m": rng.uniform(-2, 2), "heading_error_deg": rng.uniform(-30, 30),
           "lead_closing_mps": rng.uniform(-2, 2) if rng.rand() < 0.5 else None,
           "junction_phase": ["none", "approaching", "inside", "exiting"][rng.randint(4)],
           "speed_limit_kmh": [50.0, 80.0, 100.0][rng.randint(3)]}
    return schema.discretize(raw)


def test_unknown_where_hidden():
    """A concept whose visible value differs from the full Scene's is unknown;
    the others keep their value. The camera's lane-free is always unknown (it
    can't see behind the car); a lidar's isn't."""
    v = _random_concepts(np.random.RandomState(1))
    v.update(binding_constraint="lead_vehicle", vru_in_conflict_zone=False,
             lane_change_required="left", target_lane_free=True, bypass_required=True)
    full = dict(v, vru_in_conflict_zone=True)
    x = D.unknown_where_hidden(full, v, "camera")
    for name, unknown in (("vru_in_conflict_zone", True), ("target_lane_free", True),
                          ("binding_constraint", False), ("junction_phase", False)):
        c = schema.spec(name)
        o, w = schema._OFFSETS[name], len(schema._slot_names(c))
        assert np.isnan(x[o:o + w]).all() == unknown and np.isnan(x[o:o + w]).any() == unknown, name
    lidar = D.unknown_where_hidden(full, v, "lidar")
    assert not np.isnan(lidar[schema._OFFSETS["target_lane_free"]])


def test_concept_loss_skips_unknown_ticks():
    c = schema.spec("vru_in_conflict_zone")
    z = torch.tensor([[5.0], [5.0]])
    y = torch.tensor([[1.0], [float("nan")]])
    assert abs(float(P.concept_loss(c, z, y)) - float(torch.nn.functional.binary_cross_entropy_with_logits(
        z[:1], y[:1]))) < 1e-6
    assert float(P.concept_loss(c, z, torch.full((2, 1), float("nan")))) == 0.0
    true = np.stack([schema.encode(_random_concepts(np.random.RandomState(k))) for k in range(4)])
    true[1:, schema._OFFSETS["vru_in_conflict_zone"]] = np.nan
    m = P.concept_metrics(true, np.nan_to_num(true), {k: np.full(4, 5.0) for k in set(P.DISTANCE_OF.values())})
    assert m["vru_in_conflict_zone"]["n"] == 1 and m["binding_constraint"]["n"] == 4, m["vru_in_conflict_zone"]


def test_concept_loss_masks_na_values():
    c = schema.spec("gap_to_binding_object")
    v = _random_concepts(np.random.RandomState(0))
    v.update(binding_constraint="none", gap_to_binding_object=None, time_to_conflict=None)
    y = torch.as_tensor(schema.encode(v))
    o, w = schema._OFFSETS[c["name"]], len(schema._slot_names(c))
    y = y[o:o + w][None]
    z = torch.zeros(1, w)
    z[0, :-1] = 50.0                                    # value logits are ignored when n/a
    loss = P.concept_loss(c, z, y)
    assert abs(float(loss) - float(torch.nn.functional.binary_cross_entropy_with_logits(z[0, -1], y[0, -1]))) < 1e-6


def test_slot_probs_decode_back():
    rng = np.random.RandomState(1)
    for _ in range(20):
        c = _random_concepts(rng)
        x = torch.as_tensor(schema.encode(c))[None]
        zs = [20.0 * (2.0 * x[:, o:o + w] - 1.0) for o, w in zip(P.OFFSETS, P.WIDTHS)]
        assert schema.decode(P.slot_probs(zs)[0]) == c


def test_predictor_learns_what_its_features_show():
    """Features that are the label slots plus noise: every concept is predictable,
    every tick is predicted once, by heads that never saw its route."""
    rng = np.random.RandomState(0)
    tmp = tempfile.mkdtemp()
    old = P.LR, P.EPOCHS, P.PATIENCE
    P.LR, P.EPOCHS, P.PATIENCE = 0.05, 150, 30
    try:
        t = {k: [] for k in ("route", "tick", "clip_ticks", "full", "fold_route", "odometry")}
        for r in range(15):                                     # 5 routes per fold; fewer leave too few to fit
            ticks = np.arange(0, 600, 10)                       # a frame every 0.5 s
            slots = np.stack([schema.encode(_random_concepts(rng)) for _ in ticks])
            tokens = (slots + 0.1 * rng.randn(*slots.shape))[:, None, None, :]
            np.savez(os.path.join(tmp, "{}.npz".format(r)), tick=ticks, tokens=tokens.astype(np.float16),
                     cameras=np.asarray(["CAM_FRONT"]), token_names=np.asarray(["cls"]),
                     key=json.dumps({"model": "test", "frames": str(r)}))
            t["route"] += [r] * len(ticks)
            t["tick"] += list(ticks)
            t["clip_ticks"] += list(ticks[D.clip_frames(ticks, ticks)])
            t["full"] += list(slots)
            t["fold_route"] += [r % 3] * len(ticks)
            t["odometry"] += [np.zeros(2 + 2 * D.HISTORY_SAMPLES, np.float32)] * len(ticks)
        table = {k: np.asarray(v) for k, v in t.items()}
        table["full"] = table["full"].astype(np.float32)
        for k in D.DISTANCES:
            table[k] = rng.uniform(0, 60, len(table["tick"])).astype(np.float32)
        feats = P.load_features(tmp)
        rows = P.scored_rows(table, feats, table["full"])
        assert len(rows) == len(table["tick"])
        X = P.design(table, feats, rows)
        d = feats[0][1].shape[1]
        assert X.shape == (len(rows), 2 * d + 2 + 2 * D.HISTORY_SAMPLES)
        i0, i1 = np.flatnonzero((table["route"] == 0) & (table["tick"] <= 10))
        assert np.array_equal(X[i1, d:2 * d], X[i0, :d])        # the earlier frame of tick 10 is tick 0's
        assert np.array_equal(X[i0, d:2 * d], X[i0, :d])        # the first frame has none: itself
        args = argparse.Namespace(seed=0)
        m = P.run(table, feats, "full", "route", "linear", os.path.join(tmp, "out"), args,
                  torch.device("cpu"), log=lambda *x: None)
        o = np.load(os.path.join(tmp, "out", "full", "route", "linear.npz"))
        assert o["probs"].shape == (len(rows), schema.N_SLOTS) and (o["probs"].sum(1) > 0).all()
        for c in schema.NAMES:
            assert m["against"]["full"][c]["accuracy"] > 0.9, (c, m["against"]["full"][c])   # majority ~0.3
        assert m["invalid_share"] < 0.05, m["invalid_share"]
        assert set(m["against"]["full"]["dist_to_stop_line"]["bands"]) == set(P.BANDS)
        assert "within_one" in m["against"]["full"]["gap_to_binding_object"]
        assert m["against"]["full"]["speed_limit_class"]["computed"]
        picked = json.loads(str(o["picked"]))
        assert set(picked) == {"0", "1", "2"} and set(picked["0"]) == set(schema.NAMES)
    finally:
        P.LR, P.EPOCHS, P.PATIENCE = old
        shutil.rmtree(tmp)


def test_pool_tokens_averages_each_region():
    h, w, dim = 4, 8, 5
    for registers in (0, 4):
        hidden = torch.randn(2, 1 + registers + h * w, dim)
        out = encode_frames.pool_tokens(hidden, (h, w), grid=(2, 4))
        assert out.shape == (2, 1 + 8, dim)
        patches = hidden[:, 1 + registers:].reshape(2, h, w, dim)
        assert torch.allclose(out[:, 0], hidden[:, 0])
        assert torch.allclose(out[:, 1], patches[:, :2, :2].mean((1, 2)), atol=1e-6)      # region r0c0
        assert torch.allclose(out[:, 8], patches[:, 2:, 6:].mean((1, 2)), atol=1e-6)      # region r1c3
    assert encode_frames.token_names((2, 4))[1:3] == ["r0c0", "r0c1"]


def test_caches_record_what_they_were_made_from():
    tmp = tempfile.mkdtemp()
    try:
        frame = os.path.join(tmp, "101", "pdm_label", "frames", "0", "CAM_FRONT.jpg")
        os.makedirs(os.path.dirname(frame))
        with open(frame, "wb") as f:
            f.write(b"x" * 10)
        key = encode_frames.cache_key(os.path.join(tmp, "101"), "m", "main", ["CAM_FRONT"])
        with open(frame, "wb") as f:                            # the frame rendered again
            f.write(b"x" * 11)
        again = encode_frames.cache_key(os.path.join(tmp, "101"), "m", "main", ["CAM_FRONT"])
        assert key["frames"] != again["frames"] and dict(key, frames=0) == dict(again, frames=0)
        feats = os.path.join(tmp, "feats")
        os.makedirs(feats)
        for r, model in ((1, "m"), (2, "other")):
            np.savez(os.path.join(feats, "{}.npz".format(r)), tick=np.arange(2), tokens=np.zeros((2, 1, 1, 3)),
                     cameras=np.asarray(["CAM_FRONT"]), token_names=np.asarray(["cls"]),
                     key=json.dumps(dict(key, model=model)))
        try:
            P.load_features(feats)
        except ValueError:
            pass
        else:
            raise AssertionError("caches from two encoders should not load together")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("{} tests passed".format(len(fns)))
