"""PDM-Lite, unchanged, plus a per-tick log of our concepts and its decisions.

Stage 3 labels: PDM-Lite drives; on every tick this agent also runs our
extractor (extract.py) and logs its raw measurements next to what PDM-Lite
decided and why. labels.derive turns a logged tick into the expert concepts and
the learned head's targets offline, so the derivation can change without
rerunning CARLA.

PDM-Lite's control is returned untouched: the extractor only reads the world.
The log is one CSV row per tick in $CL_LOG_DIR, ticks_<save name>.csv:
- the same leading columns as concept_rule_agent (pose, speed, control)
- PDM_COLUMNS, prefixed "pdm_" (see below)
- the extractor's concepts (labels), with the three PDM-only concepts still at
  their fixed values; derive() fills them
- raw_json: the extractor's full raw dict, for re-discretizing offline

Stage 4 (M0) adds, per route:
- scenes_<save name>.jsonl: the Scene of every tick (scene.py), from
  perceive.TruthPerceiver. The route is the first line. Taxonomies are
  computed from these offline.
- scene_check_<save name>.json: the split check. Every tick computes the
  concepts twice, with the frozen old extractor (extract_legacy.py) and with
  extract.concepts_from_scene on the Scene, and counts the ticks where any
  value differs, by key, with the first examples. For this rerun the CSV keeps
  the old extractor's values, and an error in the new path is recorded there,
  never raised, so the labels cannot be lost to it.

Needs PDM-Lite's team_code on sys.path (run_routes.sh adds it) and
IS_BENCH2DRIVE=1, as for the plain pdm_lite runs.
"""

from __future__ import print_function

import collections
import csv
import json
import math
import os
import sys
import traceback

_TEAM_CODE = os.path.join(os.environ.get("LEADERBOARD_ROOT", ""), "team_code")
if _TEAM_CODE not in sys.path:
    sys.path.insert(0, _TEAM_CODE)

from agents.navigation.local_planner import RoadOption  # noqa: E402
from autopilot import AutoPilot  # noqa: E402
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider  # noqa: E402

from closed_loop import extract, labels, schema  # noqa: E402
from closed_loop.extract_legacy import ConceptExtractor as LegacyExtractor  # noqa: E402
from closed_loop.perceive import TruthPerceiver  # noqa: E402
from closed_loop.scene import SceneLog  # noqa: E402

TICK_HZ = 20.0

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


class SplitCheck(object):
    """The old extractor against perceive + concepts_from_scene, tick by tick (M0)."""

    MAX_EXAMPLES = 20

    def __init__(self, path):
        self.path = path
        self.ticks = 0
        self.mismatched_ticks = 0
        self.by_key = collections.Counter()
        self.examples = []
        self.errors = 0
        self.error_examples = []
        self.scene_bytes = 0

    def compare(self, tick, new, old):
        self.ticks += 1
        bad = extract.raw_diff(new, old)
        if not bad:
            return
        self.mismatched_ticks += 1
        self.by_key.update(bad)
        if len(self.examples) < self.MAX_EXAMPLES:
            self.examples.append({"tick": tick, "keys": {
                k: [repr(new.get(k, "<missing>")), repr(old.get(k, "<missing>"))] for k in bad}})
            print("[SplitCheck] tick {} differs in {}".format(tick, bad), flush=True)

    def error(self, tick, exc):
        self.ticks += 1
        self.errors += 1
        if len(self.error_examples) < self.MAX_EXAMPLES:
            self.error_examples.append({"tick": tick, "error": repr(exc),
                                        "traceback": traceback.format_exc()})
            print("[SplitCheck] tick {}: {!r}".format(tick, exc), flush=True)

    def write(self):
        with open(self.path, "w") as f:
            json.dump({"ticks": self.ticks, "mismatched_ticks": self.mismatched_ticks,
                       "errors": self.errors, "mismatches_by_key": dict(self.by_key),
                       "mean_scene_bytes": self.scene_bytes / max(1, self.ticks - self.errors),
                       "examples": self.examples, "error_examples": self.error_examples},
                      f, indent=1)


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
        self._extractor = None
        self._perceiver = None
        self._scene_log = None
        self._check = None
        self._log_file = None
        self._writer = None
        self._tick = 0
        self._timestamp = None
        self._last_obstacle = ""

    def run_step(self, input_data, timestamp, sensors=None, plant=False):
        self._timestamp = timestamp
        return super(PDMLabelAgent, self).run_step(input_data, timestamp, sensors, plant)

    # ------------------------------------------------------------------
    def _init_log(self):
        cmap = CarlaDataProvider.get_map()
        world = CarlaDataProvider.get_world()
        route_wps = [cmap.get_waypoint(t.location) for t, _ in self.org_dense_route_world_coord]
        commands = [opt for _, opt in self.org_dense_route_world_coord]
        self._extractor = LegacyExtractor(world, cmap, self._vehicle, route_wps, 1.0 / TICK_HZ)
        self._check = SplitCheck(
            os.path.join(self._log_dir, "scene_check_{}.json".format(self._save_name)))
        try:
            self._perceiver = TruthPerceiver(world, cmap, self._vehicle, route_wps, 1.0 / TICK_HZ,
                                             commands=commands)
            self._scene_log = SceneLog(
                os.path.join(self._log_dir, "scenes_{}.jsonl".format(self._save_name)),
                self._perceiver.route)
        except Exception as exc:          # the labels go on without the Scene log
            self._perceiver = None
            self._check.error(-1, exc)
        path = os.path.join(self._log_dir, "ticks_{}.csv".format(self._save_name))
        self._log_file = open(path, "w", newline="")
        self._writer = csv.writer(self._log_file)
        self._writer.writerow(
            ["tick", "game_time_s", "x", "y", "yaw_deg", "speed_mps", "accel_mps2",
             "route_progress_m", "route_length_m", "throttle", "steer", "brake_control"]
            + ["pdm_" + c for c in PDM_COLUMNS] + schema.NAMES + ["raw_json"])
        print("[PDMLabelAgent] route {:.0f} m, log {}".format(self._extractor.path.S[-1], path),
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

        if self._extractor is None:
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

    def _scene_tick(self, raw):
        """The split path for this tick: log the Scene, compare its concepts with raw."""
        if self._perceiver is None:
            return
        try:
            scene = self._perceiver.perceive(self._tick, self._timestamp)
            self._scene_log.write(scene)
            self._check.compare(self._tick,
                                extract.concepts_from_scene(scene, self._perceiver.path), raw)
        except Exception as exc:
            self._check.error(self._tick, exc)

    def _log(self, control, data, scen_type, scen_data, scen_dist):
        raw = self._extractor.measure()
        self._scene_tick(raw)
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
        if self._tick % 1000 == 0:
            self._write_check()
        self._tick += 1

    def _write_check(self):
        if self._check is None:
            return
        if self._scene_log is not None:
            self._check.scene_bytes = self._scene_log.scene_bytes
        try:
            self._check.write()
        except Exception as exc:
            print("[SplitCheck] could not write {}: {!r}".format(self._check.path, exc), flush=True)

    def destroy(self, results=None):
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        self._write_check()
        if self._check is not None:
            print("[SplitCheck] {} ticks, {} differ, {} errors".format(
                self._check.ticks, self._check.mismatched_ticks, self._check.errors), flush=True)
        if self._scene_log is not None:
            self._scene_log.close()
            self._scene_log = None
        self._extractor = None
        self._perceiver = None
        return super(PDMLabelAgent, self).destroy(results)
