"""Offline checks for the concept predictor: visible-Scene labels (rule 1), the camera recount, the table builder, SimLingo's target points and feature caches, the trainer.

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

from closed_loop import camera_visibility as V, concept_predictor as P, dataset, encode_simlingo, extract, frame_visibility as S, predictor_data as D, schema, target_points as TP  # noqa: E402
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


def _write_run(run, rid, n_ticks, seen_at, lights=(), sensors=("camera", "lidar"), recount=None):
    """A fake camera label run: one route, the ego 1 m per tick along +x from 20 m,
    a pedestrian standing in its path at 60 m, and PDM-Lite's planner reporting a
    lane change to the left 20 m ahead. Ticks that are multiples of 5 carry
    visibility records from the sensors given; the camera sees the pedestrian
    only on the ticks in seen_at, the lidar always; no sensor sees the lights.
    recount: frame_visibility's camera record, the pedestrian as the camera saw
    it plus these light and stop-sign pixels per frame tick ({tick: [[id, n],
    ...]}; none by default); False writes no frame_visible.json."""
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
    if "camera" in sensors and recount is not False:
        frames = {str(t): ([[5, 30]] if t in seen_at else []) + (recount or {}).get(t, [])
                  for t in range(0, n_ticks, 5)}
        with open(os.path.join(d, "frame_visible.json"), "w") as f:
            json.dump({"rows": 359, "frames": frames}, f)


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


def _edit_camera_record(log, edit):
    """Rewrite the agent's own camera record in a Scene log: edit(tick, record) gives the new one."""
    lines = [json.loads(l) for l in open(log)]
    for l in lines:
        if l.get("visible") and "camera" in l["visible"]:
            l["visible"]["camera"] = edit(l["tick"], l["visible"]["camera"])
    with open(log, "w") as f:
        f.write("".join(json.dumps(l) + "\n" for l in lines))


def test_table_build_takes_camera_pixels_from_frame_visibility():
    """The agent's own camera record is replaced by frame_visibility's recount; a
    camera route without frame_visible.json stops the build."""
    tmp = tempfile.mkdtemp()
    try:
        # the light is red at the ego's lane from tick 0; the recount sees it on ticks 0 and 5 only
        _write_run(os.path.join(tmp, "run"), 101, 10, seen_at={0}, lights=[RED], sensors=("camera",),
                   recount={0: [[RED.id, 50]], 5: [[RED.id, 5]]})
        sc = os.path.join(tmp, "run", "101", "pdm_label")
        log = glob.glob(os.path.join(sc, "scenes_*.jsonl"))[0]
        _edit_camera_record(log, lambda t, rec: [[RED.id, 900]] + rec)   # the agent claimed the light on every frame
        a, m = D.build(os.path.join(tmp, "run"), os.path.join(tmp, "out"), log=lambda *x: None)
        light = schema._OFFSETS["light_state_ego_lane"]
        by_tick = {int(t): i for i, t in enumerate(a["tick"])}
        full, cam = a["full"][by_tick[5]], a["visible_camera"]
        assert not np.array_equal(cam[by_tick[0]], cam[by_tick[5]])      # 50 px seen, 5 px not
        assert np.array_equal(cam[by_tick[0], light:light + 4], full[light:light + 4])
        os.remove(os.path.join(sc, "frame_visible.json"))
        try:
            D.build(os.path.join(tmp, "run"), os.path.join(tmp, "out2"), log=lambda *x: None)
        except ValueError as e:
            assert "frame_visible.json" in str(e), e
        else:
            raise AssertionError("a camera route without frame_visible.json should stop the build")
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


def _write_frame(d, t, cam, wall_x):
    """A saved frame as the label agent writes it: a 200 x 100 depth PNG of a wall
    at x = wall_x (CARLA's B, G, R bytes through OpenCV) and camera.json."""
    os.makedirs(os.path.join(d, "frames", str(t)))
    v = np.round((wall_x - cam[0, 3]) / V.FAR_M * (256.0 ** 3 - 1)) * np.ones((100, 200))
    low, mid, high = v % 256, (v // 256) % 256, v // 65536
    Image.fromarray(np.stack([low, mid, high], -1).astype(np.uint8)).save(   # PNG R = CARLA's R
        os.path.join(d, "frames", str(t), "simlingo_front_depth.png"))
    with open(os.path.join(d, "frames", str(t), "camera.json"), "w") as f:
        json.dump({"camera_to_world": cam.tolist(), "width": 200, "height": 100, "fov": 90}, f)


def _write_probe(tmp, map_name, lights=()):
    os.makedirs(os.path.join(tmp, "probe"), exist_ok=True)
    with open(os.path.join(tmp, "probe", "static_Town.json"), "w") as f:
        json.dump({"map_name": map_name, "stop_signs": [], "lights": list(lights)}, f)
    return S.load_probe(os.path.join(tmp, "probe"))


def test_frame_visibility_counts_a_light_that_faces_the_camera():
    """End to end on a fake run: depth PNGs, a probe file, the Scene light matched by its pole."""
    tmp = tempfile.mkdtemp()
    try:
        run = os.path.join(tmp, "run")
        _write_run(run, 101, 10, seen_at=set(), lights=[RED], sensors=("camera",), recount=False)
        d = os.path.join(run, "101", "pdm_label")
        for t in (0, 5):                     # a wall at x = 42, the light's pole, seen from 2 m up
            cam = _camera_at(20.0 + t, 0.0, 0.0)
            cam[2, 3] = 2.0
            _write_frame(d, t, cam, 42.0)
        head = {"box_to_world": V.pose(42.0, 3.0, 5.0, 0.0).tolist(), "extent": [0.3, 0.3, 0.6]}

        def probe(lane_yaw, x=42.0):
            return _write_probe(tmp, _route().map_name, [
                {"id": 1, "x": x, "y": 3.0, "z": 5.0, "lane_yaw_deg": [lane_yaw], "heads": [head]}])

        out, n, _ = S.route(os.path.join(run, "101"), probe(0.0))      # lamps face -x: the camera
        assert set(out) == {"0", "5"} and out["0"][0][0] == RED.id and out["0"][0][1] > 20, out
        assert n["frames"] == 2 and n["light_rows"] == 2, n
        out, n, _ = S.route(os.path.join(run, "101"), probe(180.0))    # the same head, facing away
        assert out == {"0": [], "5": []} and n["light_rows"] == 0, out
        try:
            S.route(os.path.join(run, "101"), probe(0.0, x=50.0))
        except ValueError as e:
            assert "not in the probe" in str(e)
        else:
            raise AssertionError("a Scene light the probe doesn't have should stop the script")
    finally:
        shutil.rmtree(tmp)


def test_frame_visibility_drops_an_actors_pixels_below_simlingos_rows():
    """An actor keeps the agent's own count minus the pixels the rebuilt box puts
    below SimLingo's rows: the pedestrian 3 m ahead of a camera 2 m up reaches
    the image's bottom rows. Where the rebuilt box doesn't reproduce the
    agent's count (a mesh prop's offset box), the count stays uncut."""
    tmp = tempfile.mkdtemp()
    try:
        run = os.path.join(tmp, "run")
        _write_run(run, 101, 10, seen_at={0, 5}, sensors=("camera",), recount=False)
        d = os.path.join(run, "101", "pdm_label")
        cam = _camera_at(57.0, 0.0, 0.0)
        cam[2, 3] = 2.0
        for t in (0, 5):                     # a wall at x = 60, through the pedestrian
            _write_frame(d, t, cam, 60.0)
        depth = S.read_depth(os.path.join(d, "frames", "0", "simlingo_front_depth.png"))
        ped = S.actor_boxes(_scene(objects=[_ped(60.0)]))
        whole = V.visible_pixels(depth, cam, 90.0, ped)[5]
        seen = V.visible_pixels(depth, cam, 90.0, ped, rows=V.simlingo_rows(100))[5]
        assert 0 < seen < whole and whole > 30 + S.AGREE_PX, (seen, whole)
        log = glob.glob(os.path.join(d, "scenes_*.jsonl"))[0]
        # the agent's count: tick 0, 4 px more than the rebuilt box (it agrees); tick 5, 30 px (it doesn't)
        _edit_camera_record(log, lambda t, rec: [[5, whole + 4]] if t == 0 else rec)
        out, n, _ = S.route(os.path.join(run, "101"), _write_probe(tmp, _route().map_name))
        assert out == {"0": [[5, seen + 4]], "5": [[5, 30]]}, out
        assert n["actor_live"] == 2 and n["actor_uncut"] == 1, n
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


def _write_cache(path, ticks, image, key):
    """An encode_simlingo cache whose whole-image features are image (M, D); the
    other features hold their position (layer, region) in every value."""
    m, dim = image.shape
    regions = np.broadcast_to(np.arange(1, 9, dtype=np.float32)[None, :, None], (m, 8, dim))
    layers = np.broadcast_to(np.arange(4, dtype=np.float32)[None, :, None], (m, 4, dim))
    np.savez(path, tick=ticks, image=np.concatenate([np.asarray(image, np.float32)[:, None], regions], 1),
             prompt_end=layers, route_queries=layers + 10, speed_queries=layers + 20,
             token_names=np.asarray(encode_simlingo.token_names()), layers=np.asarray(encode_simlingo.LAYERS),
             key=json.dumps(key))


def test_predictor_learns_what_its_features_show():
    """Features that are the label slots plus noise: every concept is predictable,
    every tick is predicted once, by heads that never saw its route. Trained
    with the job's own settings, so a budget too small to learn shows here."""
    rng = np.random.RandomState(0)
    tmp = tempfile.mkdtemp()
    try:
        t = {k: [] for k in ("route", "tick", "clip_ticks", "full", "fold_route", "odometry")}
        for r in range(15):                                     # 5 routes per fold; fewer leave too few to fit
            ticks = np.arange(0, 600, 10)                       # a frame every 0.5 s
            slots = np.stack([schema.encode(_random_concepts(rng)) for _ in ticks])
            _write_cache(os.path.join(tmp, "{}.npz".format(r)), ticks, slots + 0.1 * rng.randn(*slots.shape),
                         {"checkpoint": "test", "frames": str(r), "scene_log": str(r)})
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
        feats = P.load_features(tmp, "image")
        rows = P.scored_rows(table, feats, table["full"])
        assert len(rows) == len(table["tick"])
        X = P.design(table, feats, rows)
        d = feats[0][1].shape[1]
        assert X.shape == (len(rows), 2 * d + 2 + 2 * D.HISTORY_SAMPLES)
        i0, i1 = np.flatnonzero((table["route"] == 0) & (table["tick"] <= 10))
        assert np.array_equal(X[i1, d:2 * d], X[i0, :d])        # the earlier frame of tick 10 is tick 0's
        assert np.array_equal(X[i0, d:2 * d], X[i0, :d])        # the first frame has none: itself
        args = argparse.Namespace(seed=0)
        for head in ("linear", "shared"):                       # per-concept heads and VLG-CBM's shared layer
            m = P.run(table, feats, "full", "image", "route", head, os.path.join(tmp, "out"), args,
                      torch.device("cpu"), log=lambda *x: None)
            o = np.load(os.path.join(tmp, "out", "full", "image", "route", head + ".npz"))
            assert o["probs"].shape == (len(rows), schema.N_SLOTS) and (o["probs"].sum(1) > 0).all()
            for c in schema.NAMES:
                assert m["against"]["full"][c]["accuracy"] > 0.8, (head, c, m["against"]["full"][c])   # majority ~0.3
            assert m["invalid_share"] < 0.05, (head, m["invalid_share"])
            assert set(m["against"]["full"]["dist_to_stop_line"]["bands"]) == set(P.BANDS)
            assert "within_one" in m["against"]["full"]["gap_to_binding_object"]
            assert m["against"]["full"]["speed_limit_class"]["computed"]
            picked = json.loads(str(o["picked"]))
            assert set(picked) == {"0", "1", "2"} and set(picked["0"]) == set(schema.NAMES)
            for k in picked.values():                           # the kept epoch is recorded, inside the budget
                assert all(1 <= v["epoch"] <= P.EPOCHS for v in k.values()), k
                if head == "shared":                            # one layer: one config and epoch for every concept
                    assert len({(v["hidden"], v["wd"], v["epoch"]) for v in k.values()}) == 1, k
    finally:
        shutil.rmtree(tmp)


def test_shared_layer_splits_its_output_by_concept():
    """The shared layer's 53 outputs are cut into the concepts' slots in schema order."""
    torch.manual_seed(0)
    m = P.SharedConceptLayer(6, np.zeros(6), np.ones(6))
    x = torch.randn(4, 6)
    zs = m(x)
    assert [z.shape for z in zs] == [(4, w) for w in P.WIDTHS]
    assert torch.equal(torch.cat(zs, 1), m.layer(x))
    assert P.WIDTHS[-1] + P.OFFSETS[-1] == schema.N_SLOTS


def test_feature_sets_by_name():
    tmp = tempfile.mkdtemp()
    try:
        _write_cache(os.path.join(tmp, "1.npz"), np.arange(3), np.ones((3, 5)), {"checkpoint": "a", "frames": "1", "scene_log": "1"})
        z = np.load(os.path.join(tmp, "1.npz"))
        assert P.feature_set(z, "none").shape == (3, 0)
        assert np.array_equal(P.feature_set(z, "image"), np.ones((3, 5)))
        assert P.feature_set(z, "image_regions").shape == (3, 45)
        assert (P.feature_set(z, "prompt_end@12") == 1).all()          # LAYERS[1]
        assert (P.feature_set(z, "speed_queries@24") == 23).all()      # LAYERS[3], speed_queries = layer + 20
        both = P.feature_set(z, "image+route_queries@6")
        assert both.shape == (3, 10) and (both[:, 5:] == 10).all()
        _write_cache(os.path.join(tmp, "2.npz"), np.arange(3), np.ones((3, 5)), {"checkpoint": "b", "frames": "2", "scene_log": "2"})
        try:
            P.load_features(tmp, "image")
        except ValueError:
            pass
        else:
            raise AssertionError("caches from two SimLingo checkpoints should not load together")
    finally:
        shutil.rmtree(tmp)


def test_simlingo_image_tokens_pool_by_region():
    """The 512 tokens are two 16 x 16 tiles, each row by row, the left tile first:
    region r0c2 is the right tile's top-left quarter."""
    tile, row, col = np.meshgrid(np.arange(2), np.arange(16), np.arange(16), indexing="ij")
    tokens = np.stack([tile, row, col], -1).reshape(512, 3).astype(np.float32)
    out = encode_simlingo.pool_image(tokens)
    assert out.shape == (9, 3) and np.allclose(out[0], [0.5, 7.5, 7.5])
    names = encode_simlingo.token_names()
    assert np.allclose(out[names.index("r0c0")], [0, 3.5, 3.5])
    assert np.allclose(out[names.index("r0c2")], [1, 3.5, 3.5])
    assert np.allclose(out[names.index("r1c3")], [1, 11.5, 11.5])


def test_simlingo_prompt_and_cache_key():
    sc = _scene(x=20.0)                                        # yaw 0, velocity (8, 0)
    assert encode_simlingo.forward_speed(sc.ego) == 8.0
    sc.ego.yaw_deg = 180.0                                     # the same velocity, the car facing back
    assert np.isclose(encode_simlingo.forward_speed(sc.ego), -8.0)
    assert encode_simlingo.prompt(8.04) == ("Current speed: 8.0 m/s. Target waypoint: <TARGET_POINT><TARGET_POINT>. "
                                           "What should the ego do next?")
    tmp = tempfile.mkdtemp()
    try:
        d = os.path.join(tmp, "101", "pdm_label")
        os.makedirs(os.path.join(d, "frames", "0"))
        frame = os.path.join(d, "frames", "0", "simlingo_front.jpg")
        for path in (frame, os.path.join(d, "scenes_R.jsonl"), os.path.join(tmp, "ckpt.pt")):
            with open(path, "wb") as f:
                f.write(b"x" * 10)
        shared = encode_simlingo.settings(os.path.join(tmp, "ckpt.pt"), "abc", "def")
        key = encode_simlingo.cache_key(os.path.join(tmp, "101"), shared)
        with open(frame, "wb") as f:                            # the frame rendered again, same size
            f.write(b"y" * 10)
        again = encode_simlingo.cache_key(os.path.join(tmp, "101"), shared)
        assert key["frames"] != again["frames"] and dict(key, frames=0) == dict(again, frames=0)
        assert len(shared["code"]) == 40 and shared["checkpoint"][1] == encode_simlingo.digest(os.path.join(tmp, "ckpt.pt"))
    finally:
        shutil.rmtree(tmp)


def test_simlingos_rows():
    """SimLingo reads the top 359 of 512 rows; visible_pixels can count only those.
    The wall of test_camera_visibility: rows 0-49 are the wall's upper half."""
    assert V.simlingo_rows(512) == 359 and V.simlingo_rows(100) == 70
    depth = np.full((100, 200), 10.0)
    e = (0.5, 1.03, 1.03)
    whole = V.visible_pixels(depth, np.eye(4), 90.0, [V.box("b", _at(10.0, 0.0, 0.0), e)])["b"]
    top = V.visible_pixels(depth, np.eye(4), 90.0, [V.box("b", _at(10.0, 0.0, 0.0), e)], rows=50)["b"]
    assert top == 23 * 11 and whole == 23 * 23, (top, whole)       # 23 columns; 11 rows above the centre
    assert V.visible_pixels(depth, np.eye(4), 90.0, [V.box("low", _at(10.0, 0.0, -3.0), e)], rows=50) == {}


def test_downsample_keeps_simlingos_route_points():
    """downsample_route's branches: the first point, every 50+ m, into and out of a
    junction, each lane-change point (but not the point after one), the last."""
    xyz = [[float(i), 0.0, 0.0] for i in range(200)]
    commands = ["LANEFOLLOW"] * 120 + ["LEFT"] * 20 + ["LANEFOLLOW"] * 30 + ["CHANGELANELEFT"] * 3 + ["LANEFOLLOW"] * 27
    assert TP.downsample(xyz, commands) == [0, 52, 104, 120, 140, 170, 171, 172, 199]


def test_planner_drops_reached_points():
    """It drops up to the farthest point within 7.5 m and always keeps two; the
    target points are its second and third, in the car's frame (x forward, y right)."""
    pl = TP.Planner([[0.0, 0, 0], [10.0, 0, 0], [20.0, 0, 0], [30.0, 0, 0], [100.0, 0, 0]])
    first = lambda r: [p[0] for p in TP.targets(r)]
    assert first(pl.step(0.0, 0.0)) == [10.0, 20.0]
    assert first(pl.step(4.0, 0.0)) == [20.0, 30.0]          # 10 m is 6 m away
    assert first(pl.step(26.0, 0.0)) == [30.0, 100.0]        # 20 m (6 away) goes, though 30 m is nearer
    assert first(pl.step(29.0, 0.0)) == [100.0, 100.0] and len(pl.route) == 2
    assert np.allclose(TP.ego_frame([10.0, 15.0], 10.0, 5.0, 90.0), [10.0, 0.0])   # facing +y: 10 m ahead
    assert np.allclose(TP.ego_frame([0.0, 5.0], 10.0, 5.0, 90.0), [0.0, 10.0])     # -x is to its right


def test_target_points_on_a_scene_log_and_the_check():
    """A straight 200 m route keeps points 0, 52, 104, 156 and 199; from 20 m the
    targets are 52 and 104. check() on a log of the same drive finds no error;
    a SimLingo whose position runs 3 m behind still passes (only the gap shows);
    a far point 5 m off fails."""
    scenes = [_scene(x=20.0 + 2 * t, tick=t) for t in range(20)]
    tps = TP.for_scenes(_route(), scenes)
    assert np.allclose(tps[0], [[32.0, 0.0], [84.0, 0.0]])
    assert np.allclose(tps[19], [[104.0 - 58.0, 0.0], [156.0 - 58.0, 0.0]])    # 52 m was 6 m away at tick 15
    r = _route()
    xyz = [[x, y, 0.0] for x, y in r.xy]
    keep = TP.downsample(xyz, r.commands)
    behind = TP.replay(xyz, r.commands, [(s.ego.x - 3.0, s.ego.y, 0.0) for s in scenes])
    assert np.allclose(tps[13][0], [104.0 - 46.0, 0.0])     # at 46 m the car has dropped 52 m (6 m away);
    assert np.allclose(behind[13][0], [52.0 - 43.0, 0.0])   # 3 m behind, at 43 m, it is 9 m away: kept

    def write(log, simlingo_tps):
        with open(log, "w") as f:
            f.write(json.dumps({"kind": "route", "points": [[x, y, 0.0, c] for (x, y), c in zip(r.xy, r.commands)]}) + "\n")
            f.write(json.dumps({"kind": "plan", "points": [[r.xy[i][0], r.xy[i][1], 0.0, "LANEFOLLOW"] for i in keep]}) + "\n")
            for s in scenes:
                f.write(json.dumps({"kind": "tick", "tick": s.tick, "x": s.ego.x, "y": s.ego.y, "yaw_deg": 0.0,
                                    "target_points": [list(p) for p in simlingo_tps[s.tick]], "prompt": ""}) + "\n")

    tmp = tempfile.mkdtemp()
    try:
        log = os.path.join(tmp, "simlingo_log.jsonl")
        write(log, tps)
        same_plan, err, gap, true_err = TP.check(log)
        assert same_plan and len(err) == 20 and err.max() < 1e-9 and gap.max() < 1e-9 and true_err.max() < 1e-9
        TP.main([log])                                          # passes: no exit
        write(log, behind)
        same_plan, err, gap, true_err = TP.check(log)
        assert same_plan and err.max() < 1e-9 and np.allclose(gap, 3.0) and true_err.max() > 40, (err, gap, true_err)
        TP.main([log])                                          # still passes
        write(log, {k: [a, [b[0] + 5.0, b[1]]] for k, (a, b) in tps.items()})    # the far point 5 m off
        try:
            TP.main([log])
        except SystemExit as e:
            assert e.code == 1
        else:
            raise AssertionError("a route whose far target point is 5 m off should fail the check")
    finally:
        shutil.rmtree(tmp)

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("{} tests passed".format(len(fns)))
