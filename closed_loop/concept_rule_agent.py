"""Leaderboard agent for the closed-loop smoke test: a fully transparent CBM.

Each tick:
  CARLA state --perceive.py--> Scene --extract.py--> raw measurements
  --schema.discretize--> concepts
  --interventions (off unless configured)--> concepts --head.speed_head--> v*
  BasicAgent's local planner follows the dense route at v* (its PID controller).

Nothing but the concepts can stop the car: BasicAgent's own hazard checks
(vehicle ahead, red light) are bypassed by calling the local planner directly.
There is no residual. The head reads only concept values.

Config (--agent-config, JSON; Bench2Drive appends "+<save_name>"):
  {"override": {...}}   see interventions.OverrideSchedule; omit for none
Logs: override_gap_m is the distance the active edit is about (stop line or
phantom obstacle), so the summary can check where the car stopped.
Logs: one CSV row per tick in $CL_LOG_DIR (default "."), named after the route.

Only a speedometer is requested, so the server never renders anything.
"""

from __future__ import print_function

import csv
import json
import math
import os

import carla
from agents.navigation.basic_agent import BasicAgent
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from closed_loop import extract, head, schema
from closed_loop.perceive import TruthPerceiver
from closed_loop.interventions import OverrideSchedule

TICK_HZ = 20.0
STOP_BRAKE = 0.6          # brake held whenever the head says v* = 0
CONTROLLER_OPTS = {"max_brake": 0.6, "max_throttle": 0.75, "dt": 1.0 / TICK_HZ}

RAW_COLUMNS = [
    "binding_gap_m", "dist_to_stop_line_m", "stop_sign_gap_m", "lead_gap_m",
    "lead_closing_mps", "time_to_conflict_s", "lateral_offset_m",
    "heading_error_deg", "speed_limit_kmh", "n_candidates",
]


def get_entry_point():
    return "ConceptRuleAgent"


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "inf" if math.isinf(v) else "{:.3f}".format(v)
    return v


class ConceptRuleAgent(AutonomousAgent):

    def setup(self, path_to_conf_file):
        self.track = Track.SENSORS
        conf_path, _, save_name = (path_to_conf_file or "").partition("+")
        self._cfg = {}
        if conf_path:
            with open(conf_path) as f:
                self._cfg = json.load(f)
        self._save_name = save_name or "route"
        self._log_dir = os.environ.get("CL_LOG_DIR", ".")
        os.makedirs(self._log_dir, exist_ok=True)
        self._override = OverrideSchedule(self._cfg.get("override"), TICK_HZ)

        self._agent = None
        self._perceiver = None
        self._tick = 0
        self._log_file = None
        self._writer = None

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        super(ConceptRuleAgent, self).set_global_plan(global_plan_gps, global_plan_world_coord)
        # The base class keeps only a 50 m downsample; keep the dense route too.
        self._dense_route = list(global_plan_world_coord)

    def sensors(self):
        return [{"type": "sensor.speedometer", "reading_frequency": TICK_HZ, "id": "speed"}]

    # ------------------------------------------------------------------
    def _find_hero(self):
        hero = getattr(self, "hero_actor", None)
        if hero is not None:
            return hero
        for actor in CarlaDataProvider.get_world().get_actors():
            if actor.attributes.get("role_name") == "hero":
                return actor
        return None

    def _init(self):
        hero = self._find_hero()
        if hero is None:
            return False
        cmap = CarlaDataProvider.get_map()
        world = CarlaDataProvider.get_world()
        route_wps = [cmap.get_waypoint(t.location) for t, _ in self._dense_route]

        self._agent = BasicAgent(hero, target_speed=30.0, opt_dict=dict(CONTROLLER_OPTS),
                                 map_inst=cmap)
        self._agent.set_global_plan([(w, opt) for w, (_, opt) in zip(route_wps, self._dense_route)])
        self._perceiver = TruthPerceiver(world, cmap, hero, route_wps, 1.0 / TICK_HZ,
                                         commands=[opt for _, opt in self._dense_route])

        path = os.path.join(self._log_dir, "ticks_{}.csv".format(self._save_name))
        self._log_file = open(path, "w", newline="")
        self._writer = csv.writer(self._log_file)
        self._writer.writerow(
            ["tick", "game_time_s", "x", "y", "yaw_deg", "speed_mps", "accel_mps2",
             "route_progress_m", "route_length_m", "throttle", "steer", "brake",
             "v_target_kmh", "head_branch", "override_active", "override_gap_m"]
            + schema.NAMES + ["raw_" + c for c in RAW_COLUMNS] + ["slots"])
        print("[ConceptRuleAgent] {} concepts, {} slots, route {:.0f} m, log {}".format(
            len(schema.NAMES), schema.N_SLOTS, self._perceiver.path.S[-1], path), flush=True)
        return True

    def run_step(self, input_data, timestamp):
        if self._agent is None:
            self._init()
            return carla.VehicleControl()   # one idle tick while setting up

        scene = self._perceiver.perceive(self._tick, timestamp)
        raw = extract.concepts_from_scene(scene, self._perceiver.path)
        concepts = schema.discretize(raw)
        concepts, edited = self._override.apply(self._tick, concepts, raw)
        slots = schema.encode(concepts)
        v_kmh, branch = head.speed_head(concepts)

        self._agent.set_target_speed(v_kmh)
        control = self._agent.get_local_planner().run_step()
        if v_kmh <= 0.0:
            control.throttle = 0.0
            control.brake = max(control.brake, STOP_BRAKE)

        lab = schema.labels(concepts)
        self._writer.writerow(
            [self._tick, _fmt(timestamp), _fmt(raw["x"]), _fmt(raw["y"]),
             _fmt(raw["yaw_deg"]), _fmt(raw["ego_speed_mps"]), _fmt(raw["ego_accel_mps2"]),
             _fmt(raw["route_progress_m"]), _fmt(raw["route_length_m"]),
             _fmt(control.throttle), _fmt(control.steer), _fmt(control.brake),
             _fmt(v_kmh), branch, int(edited), _fmt(self._override.last_gap_m)]
            + [lab[n] for n in schema.NAMES]
            + [_fmt(raw[c]) for c in RAW_COLUMNS]
            + ["".join("1" if s else "0" for s in slots)])
        if self._tick % 100 == 0:
            self._log_file.flush()
        self._tick += 1
        return control

    def destroy(self):
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        self._agent = None
        self._perceiver = None
