"""SimLingo, unchanged, plus a per-tick log of the target points in its prompt (for target_points.check).

SimLingo drives exactly as team_code/agent_simlingo.py does; this subclass
only writes $CL_LOG_DIR/simlingo_log.jsonl:
- {"kind": "route", "points": [[x, y, z, command], ...]}: the dense route the
  harness gave the agent;
- {"kind": "plan", "points": [...]}: the thinned route its planner starts from
  (the harness's downsample_route);
- one {"kind": "tick", ...} per tick: the car's true position and yaw before
  SimLingo acts, the two target points SimLingo put in its prompt (in its own
  frame, LingoAgent.tick's self.target_points) and the prompt itself.

Runs in SimLingo's environment (run_routes.sh, agent "simlingo_log"): Python
3.8, with its team_code on sys.path.
"""

import json
import os

import numpy as np
from agent_simlingo import LingoAgent
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider


def get_entry_point():
    return "SimLingoLogAgent"


def _points(plan):
    return [[t.location.x, t.location.y, t.location.z, getattr(c, "name", str(c))] for t, c in plan]


class SimLingoLogAgent(LingoAgent):

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        super().set_global_plan(global_plan_gps, global_plan_world_coord)
        self._log = open(os.path.join(os.environ.get("CL_LOG_DIR", "."), "simlingo_log.jsonl"), "w")
        self._write(kind="route", points=_points(global_plan_world_coord))
        self._write(kind="plan", points=_points(self._global_plan_world_coord))
        self._tick = 0

    def _write(self, **d):
        self._log.write(json.dumps(d) + "\n")

    def run_step(self, input_data, timestamp, sensors=None):
        tf = CarlaDataProvider.get_hero_actor().get_transform()
        control = super().run_step(input_data, timestamp, sensors)
        self._write(kind="tick", tick=self._tick, x=tf.location.x, y=tf.location.y, yaw_deg=tf.rotation.yaw,
                    target_points=np.asarray(self.target_points).tolist(), prompt=self.prompt)
        self._tick += 1
        return control

    def destroy(self, *args, **kwargs):
        if getattr(self, "_log", None) is not None:
            self._log.close()
        return super().destroy(*args, **kwargs)
