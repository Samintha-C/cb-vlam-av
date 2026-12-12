"""PDM-Lite, unchanged, plus a per-tick log of our concepts and its decisions.

Stage 3 labels: PDM-Lite drives; on every tick this agent also computes our
concepts (perceive.TruthPerceiver, then extract.concepts_from_scene) and logs
their raw measurements next to what PDM-Lite decided and why. labels.derive turns a logged tick into the expert concepts and
the learned head's targets offline, so the derivation can change without
rerunning CARLA.

PDM-Lite's control is returned untouched: the perceiver only reads the world.
The log is one CSV row per tick in $CL_LOG_DIR, ticks_<save name>.csv:
- the same leading columns as concept_rule_agent (pose, speed, control)
- PDM_COLUMNS, prefixed "pdm_" (see below)
- the extractor's concepts (labels), with the three PDM-only concepts still at
  their fixed values; derive() fills them
- raw_json: the extractor's full raw dict, for re-discretizing offline

Stage 4's Scene logging adds, per route, scenes_<save name>.jsonl: the Scene of every
tick (scene.py), the same Scene the concepts were computed from. The route is
the first line. Taxonomies are computed from these offline, and
scripts/check_scene_log.py checks that the log reproduces the CSV's concepts.
(The Scene-log rerun, labels/20261210_154123_PST, also computed every tick with the
pre-split extractor and found no difference on any tick; that extractor,
extract_legacy.py, was deleted afterwards and is in git at ed8d1f6.)

The camera label run (CL_CAMERAS=1, naut/closed-loop-labels-camera.yaml) adds
SimLingo's front camera (FRONT: its mount, image size and field of view, from
team_code/config_simlingo.py) and a depth camera at the same pose. Every
SAVE_EVERY-th tick it saves, in $CL_LOG_DIR/frames/<tick>/:
- simlingo_front.jpg, the image the concept predictor reads;
- simlingo_front_depth.png, the depth camera's packed depth (lossless);
- camera.json, the camera's pose in the world and its image size and field of view;
and fills that tick's Scene.visible with the pixels the camera gives each
object, light and stop sign (camera_visibility.py), so the labels can be
computed on what the camera sees (rule 1, STAGE4_DESIGN.md section 3).

Needs PDM-Lite's team_code on sys.path (run_routes.sh adds it) and
IS_BENCH2DRIVE=1, as for the plain pdm_lite runs.
"""

from __future__ import print_function

import csv
import json
import math
import os
import sys

import carla
import cv2
import numpy as np

_TEAM_CODE = os.path.join(os.environ.get("LEADERBOARD_ROOT", ""), "team_code")
if _TEAM_CODE not in sys.path:
    sys.path.insert(0, _TEAM_CODE)

from agents.navigation.local_planner import RoadOption  # noqa: E402
from autopilot import AutoPilot  # noqa: E402
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider  # noqa: E402

from closed_loop import camera_visibility, extract, labels, schema  # noqa: E402
from closed_loop.perceive import TruthPerceiver  # noqa: E402
from closed_loop.scene import SceneLog  # noqa: E402

TICK_HZ = 20.0
CAMERAS = os.environ.get("CL_CAMERAS") == "1"
CAMERA_ID = "simlingo_front"
FRONT = dict(x=-1.5, y=0.0, z=2.0, roll=0.0, pitch=0.0, yaw=0.0, width=1024, height=512, fov=110)
SAVE_EVERY = 5              # ticks: 4 Hz, SimLingo's own data_save_freq
SIGN_MATCH_M = 4.0          # a stop sign's mesh: a level object named stop, within this of its actor

PDM_COLUMNS = [
    "target_speed_mps",   # PDM-Lite's target after every reduction
    "brake",              # its hazard brake (target speed is then moot)
    "speed_limit_mps",
    "reduced_type",       # type_id of the object that cut the target speed most
    "reduced_id",
    "reduced_dist_m",     # PDM-Lite's distance to it (centre to centre, or along the route)
    "vehicle_hazard",     # forecast collision with a vehicle (not the IDM lead)
    "vehicle_affecting_id",
    "light_hazard", "walker_hazard", "stop_sign_hazard",
    "junction",           # ego waypoint is in a junction
    "near_lane_change",   # PDM-Lite's own check: lane change within braking distance
    "lane_change_dir",    # first lane-change command on the route ahead (left/right/none)
    "lane_change_dist_m",
    "changed_route",      # route at the ego index differs from the original
    "shift_now_m",        # signed route shift at the ego (right positive)
    "shift_ahead_m",      # same, labels.SHIFT_AHEAD_M ahead
    "scen_type",          # nearest active scenario PDM-Lite handles, before this tick
    "scen_dist_m",        # ego to its first actor
    "scen_direction",     # obstacle side, where the scenario has one
    "scen_path_clear",    # two-way obstacles: PDM-Lite's verdict on the passing lane
    "last_obstacle",      # last route-obstacle scenario seen (they leave the list once handled)
]


def get_entry_point():
    return "PDMLabelAgent"


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return "inf" if math.isinf(v) else "{:.3f}".format(v)
    return v


class PDMLabelAgent(AutoPilot):

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super(PDMLabelAgent, self).setup(path_to_conf_file, route_index, traffic_manager)
        _, _, save_name = (path_to_conf_file or "").partition("+")
        self._save_name = save_name or "route"
        self._log_dir = os.environ.get("CL_LOG_DIR", ".")
        os.makedirs(self._log_dir, exist_ok=True)
        self._perceiver = None
        self._scene_log = None
        self._log_file = None
        self._writer = None
        self._tick = 0
        self._timestamp = None
        self._last_obstacle = ""
        self._input = None
        self._mount = np.array(carla.Transform(
            carla.Location(x=FRONT["x"], y=FRONT["y"], z=FRONT["z"]),
            carla.Rotation(roll=FRONT["roll"], pitch=FRONT["pitch"], yaw=FRONT["yaw"])).get_matrix())
        self._light_boxes = {}          # light id -> its heads' boxes (lights don't move)
        self._light_offset_m = 0.0      # farthest head from its light actor, a check on the boxes
        self._level_signs = None        # every level object tagged as a traffic sign
        self._sign_boxes = {}           # stop sign id -> its sign's box, or none
        self._used_signs = set()        # level objects already given to a stop sign

    def sensors(self):
        specs = super(PDMLabelAgent, self).sensors()
        if CAMERAS:
            specs += [dict(FRONT, type="sensor.camera.rgb", id=CAMERA_ID),
                      dict(FRONT, type="sensor.camera.depth", id=CAMERA_ID + "_depth")]
        return specs

    def run_step(self, input_data, timestamp, sensors=None, plant=False):
        self._timestamp = timestamp
        self._input = input_data
        return super(PDMLabelAgent, self).run_step(input_data, timestamp, sensors, plant)

    # ------------------------------------------------------------------
    def _init_log(self):
        cmap = CarlaDataProvider.get_map()
        world = CarlaDataProvider.get_world()
        route_wps = [cmap.get_waypoint(t.location) for t, _ in self.org_dense_route_world_coord]
        commands = [opt for _, opt in self.org_dense_route_world_coord]
        self._perceiver = TruthPerceiver(world, cmap, self._vehicle, route_wps, 1.0 / TICK_HZ,
                                         commands=commands)
        self._scene_log = SceneLog(
            os.path.join(self._log_dir, "scenes_{}.jsonl".format(self._save_name)),
            self._perceiver.route)
        path = os.path.join(self._log_dir, "ticks_{}.csv".format(self._save_name))
        self._log_file = open(path, "w", newline="")
        self._writer = csv.writer(self._log_file)
        self._writer.writerow(
            ["tick", "game_time_s", "x", "y", "yaw_deg", "speed_mps", "accel_mps2",
             "route_progress_m", "route_length_m", "throttle", "steer", "brake_control"]
            + ["pdm_" + c for c in PDM_COLUMNS] + schema.NAMES + ["raw_json"])
        print("[PDMLabelAgent] route {:.0f} m, log {}".format(self._perceiver.path.S[-1], path),
              flush=True)

    def _nearest_scenario(self):
        """(type, data list, distance) of the nearest active scenario, or Nones.

        The data list is PDM-Lite's own, so flags it sets during the tick
        (changed_route, path_clear) can be read from it afterwards.
        """
        best = (None, None, None)
        ego = self._vehicle.get_location()
        for scen_type, data in list(CarlaDataProvider.active_scenarios):
            try:
                if not data[0].is_alive:
                    continue
                d = ego.distance(data[0].get_location())
            except Exception:   # actor destroyed between the check and the read
                continue
            if best[2] is None or d < best[2]:
                best = (scen_type, data, d)
        return best

    def _get_control(self, input_data, plant):
        scen_type, scen_data, scen_dist = (None, None, None)
        if self.initialized:
            scen_type, scen_data, scen_dist = self._nearest_scenario()

        control, data = super(PDMLabelAgent, self)._get_control(input_data, plant)

        if self._perceiver is None:
            self._init_log()
        self._log(control, data, scen_type, scen_data, scen_dist)
        return control, data

    def _scenario_fields(self, scen_type, scen_data):
        direction, path_clear = None, None
        if scen_type in ("Accident", "ConstructionObstacle", "ParkedObstacle"):
            direction = scen_data[2]
        elif scen_type in ("AccidentTwoWays", "ConstructionObstacleTwoWays",
                           "ParkedObstacleTwoWays", "VehicleOpensDoorTwoWays"):
            direction, path_clear = scen_data[2], scen_data[6]
        elif scen_type in ("HazardAtSideLaneTwoWays", "HazardAtSideLane"):
            path_clear = scen_data[5]
            direction = "right"
        elif scen_type == "YieldToEmergencyVehicle":
            direction = None if not scen_data[2] else ("right" if scen_data[5] else "left")
        return direction, path_clear

    def _heads(self, light_id):
        """The boxes around a traffic light's heads, as camera_visibility boxes."""
        if light_id not in self._light_boxes:
            tl = CarlaDataProvider.get_world().get_actor(light_id)
            heads = tl.get_light_boxes()       # in world coordinates
            self._light_boxes[light_id] = [camera_visibility.box(
                light_id, np.array(carla.Transform(bb.location, bb.rotation).get_matrix()),
                (bb.extent.x, bb.extent.y, bb.extent.z)) for bb in heads]
            loc = tl.get_location()
            self._light_offset_m = max([self._light_offset_m] + [bb.location.distance(loc) for bb in heads])
        return self._light_boxes[light_id]

    def _sign(self, sign_id):
        """The box of a stop sign's own mesh: the nearest level object tagged as a
        traffic sign whose name says stop, within SIGN_MATCH_M of the sign actor
        and not already given to another stop sign (the tag alone also covers
        speed-limit and yield signs). None if there is no such object (a sign
        painted on the road, or mesh names without "stop"), and then the sign is
        never seen. Prints the match, or the nearest sign objects, once per sign."""
        if sign_id not in self._sign_boxes:
            world = CarlaDataProvider.get_world()
            if self._level_signs is None:
                self._level_signs = world.get_environment_objects(carla.CityObjectLabel.TrafficSigns)
            loc = world.get_actor(sign_id).get_location()
            near = sorted((math.hypot(o.bounding_box.location.x - loc.x, o.bounding_box.location.y - loc.y), k)
                          for k, o in enumerate(self._level_signs))
            match = [(d, k) for d, k in near if d <= SIGN_MATCH_M
                     and "stop" in self._level_signs[k].name.lower()
                     and self._level_signs[k].id not in self._used_signs]
            boxes = []
            if match:
                o = self._level_signs[match[0][1]]
                self._used_signs.add(o.id)
                bb = o.bounding_box                # in world coordinates
                boxes = [camera_visibility.box(
                    sign_id, np.array(carla.Transform(bb.location, bb.rotation).get_matrix()),
                    (bb.extent.x, bb.extent.y, bb.extent.z))]
                print("[PDMLabelAgent] stop sign {}: {} at {:.1f} m".format(sign_id, o.name, match[0][0]),
                      flush=True)
            else:
                print("[PDMLabelAgent] stop sign {}: no sign object named stop within {} m, never seen "
                      "(nearest: {})".format(sign_id, SIGN_MATCH_M, ", ".join(
                          "{} at {:.1f} m".format(self._level_signs[k].name, d) for d, k in near[:3])),
                      flush=True)
            self._sign_boxes[sign_id] = boxes
        return self._sign_boxes[sign_id]

    def _save_frame(self, scene):
        """Save this tick's camera images and return its Scene's visibility record:
        the camera pixels each object, light and stop sign got."""
        rgb = self._input[CAMERA_ID][1]
        depth = self._input[CAMERA_ID + "_depth"][1]
        camera_to_world = np.array(self._vehicle.get_transform().get_matrix()) @ self._mount
        boxes = []
        for a in CarlaDataProvider.get_world().get_actors([o.id for o in scene.objects]):
            bb = a.bounding_box
            m = np.array(a.get_transform().get_matrix()) @ np.array(
                carla.Transform(bb.location, bb.rotation).get_matrix())
            boxes.append(camera_visibility.box(a.id, m, (bb.extent.x, bb.extent.y, bb.extent.z),
                                               camera_visibility.FLOOR_CUT_M))
        for light in scene.lights:
            boxes += self._heads(light.id)
        for sign in scene.stop_signs:
            boxes += self._sign(sign.id)
        seen = camera_visibility.visible_pixels(camera_visibility.decode_depth(depth), camera_to_world,
                                                FRONT["fov"], boxes)
        d = os.path.join(self._log_dir, "frames", str(self._tick))
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, CAMERA_ID + ".jpg"), np.ascontiguousarray(rgb[..., :3]))   # BGRA -> BGR
        cv2.imwrite(os.path.join(d, CAMERA_ID + "_depth.png"), np.ascontiguousarray(depth[..., :3]))
        with open(os.path.join(d, "camera.json"), "w") as f:
            json.dump({"camera_to_world": camera_to_world.tolist(), "width": FRONT["width"],
                       "height": FRONT["height"], "fov": FRONT["fov"]}, f)
        return {"camera": [[int(k), int(n)] for k, n in sorted(seen.items())]}

    def _log(self, control, data, scen_type, scen_data, scen_dist):
        scene = self._perceiver.perceive(self._tick, self._timestamp)
        if CAMERAS and self._tick % SAVE_EVERY == 0:
            scene.visible = self._save_frame(scene)
        self._scene_log.write(scene)
        raw = extract.concepts_from_scene(scene, self._perceiver.path)
        wp = self._waypoint_planner
        i = wp.route_index
        ppm = self.config.points_per_meter
        lc_dir, lc_pts = labels.lane_change_ahead(
            wp.commands, i, int(labels.LANE_CHANGE_LOOKAHEAD_M * ppm) + 1,
            RoadOption.CHANGELANELEFT.value, RoadOption.CHANGELANERIGHT.value)
        if scen_type in labels.ROUTE_OBSTACLES:
            self._last_obstacle = scen_type
        direction, path_clear = (None, None)
        if scen_type is not None:
            direction, path_clear = self._scenario_fields(scen_type, scen_data)

        pdm = {
            "target_speed_mps": data["target_speed"],
            "brake": data["brake"],
            "speed_limit_mps": data["speed_limit"],
            "reduced_type": data["speed_reduced_by_obj_type"],
            "reduced_id": data["speed_reduced_by_obj_id"],
            "reduced_dist_m": data["speed_reduced_by_obj_distance"],
            "vehicle_hazard": data["vehicle_hazard"],
            "vehicle_affecting_id": data["vehicle_affecting_id"],
            "light_hazard": data["light_hazard"],
            "walker_hazard": data["walker_hazard"],
            "stop_sign_hazard": data["stop_sign_hazard"],
            "junction": data["junction"],
            "near_lane_change": self.is_near_lane_change(data["speed"], wp.route_points[i:]),
            "lane_change_dir": lc_dir,
            "lane_change_dist_m": None if lc_pts is None else lc_pts / float(ppm),
            "changed_route": data["changed_route"],
            "shift_now_m": labels.route_shift_m(wp.route_points, wp.original_route_points, i),
            "shift_ahead_m": labels.route_shift_m(wp.route_points, wp.original_route_points, i,
                                                  int(labels.SHIFT_AHEAD_M * ppm)),
            "scen_type": scen_type,
            "scen_dist_m": scen_dist,
            "scen_direction": direction,
            "scen_path_clear": path_clear,
            "last_obstacle": self._last_obstacle,
        }
        lab = schema.labels(schema.discretize(raw))
        self._writer.writerow(
            [self._tick, _fmt(self._timestamp), _fmt(raw["x"]), _fmt(raw["y"]),
             _fmt(raw["yaw_deg"]), _fmt(raw["ego_speed_mps"]), _fmt(raw["ego_accel_mps2"]),
             _fmt(raw["route_progress_m"]), _fmt(raw["route_length_m"]),
             _fmt(control.throttle), _fmt(control.steer), _fmt(control.brake)]
            + [_fmt(pdm[c]) for c in PDM_COLUMNS]
            + [lab[n] for n in schema.NAMES]
            + [json.dumps(raw, default=str)])
        if self._tick % 100 == 0:
            self._log_file.flush()
        self._tick += 1

    def destroy(self, results=None):
        if CAMERAS:
            print("[PDMLabelAgent] light boxes: {} lights, heads within {:.1f} m of their light "
                  "(more than ~15 m would mean the boxes aren't in world coordinates)".format(
                      len(self._light_boxes), self._light_offset_m), flush=True)
            print("[PDMLabelAgent] stop signs: {} with a sign box, {} without (never seen)".format(
                sum(1 for b in self._sign_boxes.values() if b),
                sum(1 for b in self._sign_boxes.values() if not b)), flush=True)
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        if self._scene_log is not None:
            self._scene_log.close()
            self._scene_log = None
        self._perceiver = None
        return super(PDMLabelAgent, self).destroy(results)
