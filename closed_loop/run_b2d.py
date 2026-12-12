"""Bench2Drive's Leaderboard evaluator, pointed at a CARLA server that is already running.

Bench2Drive's `LeaderboardEvaluator._setup_simulation` launches CarlaUE4.sh
itself, from $CARLA_ROOT, then sleeps (30 s upstream, 60 s in carla_garage's
fork, which scripts/run_routes.sh uses). On the cluster the server runs in its
own container (naut/closed-loop-*.yaml), so this wrapper replaces that one
method: connect to --host/--port, set synchronous mode at 20 Hz with rendering
off, start the Traffic Manager. Everything else (routes, scenarios, scoring, the
results JSON, the recorder) is the harness's code unchanged.

With CL_CAMERAS=1 (the camera label run, closed_loop/pdm_label_agent.py) the
world renders, and the harness accepts one depth camera, set up like its RGB
cameras: its sensor check allows only the challenge's sensors, and the label
agent needs depth at its camera to tell what the camera sees.

Usage: same arguments as leaderboard/leaderboard/leaderboard_evaluator.py.
"""

from __future__ import print_function

import os
import time

import carla
import leaderboard.autoagents.agent_wrapper as aw
import leaderboard.leaderboard_evaluator as lbe

CONNECT_DEADLINE_S = 300.0
CAMERAS = os.environ.get("CL_CAMERAS") == "1"


def _connect_to_running_server(self, args):
    client_timeout = args.timeout or self.client_timeout
    deadline = time.time() + CONNECT_DEADLINE_S
    while True:
        try:
            client = carla.Client(args.host, args.port)
            client.set_timeout(client_timeout)
            settings = carla.WorldSettings(
                synchronous_mode=True,
                no_rendering_mode=not CAMERAS,
                fixed_delta_seconds=1.0 / self.frame_rate,
                deterministic_ragdolls=True,
                spectator_as_ego=False)
            client.get_world().apply_settings(settings)
            print("[run_b2d] connected to {}:{} (server {})".format(
                args.host, args.port, client.get_server_version()), flush=True)
            break
        except Exception as e:  # noqa: BLE001  (CARLA raises plain RuntimeError)
            if time.time() > deadline:
                raise
            print("[run_b2d] server not ready: {}".format(e), flush=True)
            time.sleep(5)

    args.traffic_manager_port = lbe.find_free_port(args.traffic_manager_port)
    traffic_manager = client.get_trafficmanager(args.traffic_manager_port)
    traffic_manager.set_synchronous_mode(True)
    traffic_manager.set_hybrid_physics_mode(True)
    return client, client_timeout, traffic_manager


lbe.LeaderboardEvaluator._setup_simulation = _connect_to_running_server

if CAMERAS:
    _preprocess = aw.AgentWrapper._preprocess_sensor_spec

    def _preprocess_depth_too(self, sensor_spec):
        if sensor_spec["type"] != "sensor.camera.depth":
            return _preprocess(self, sensor_spec)
        _, id_, transform, attributes = _preprocess(self, dict(sensor_spec, type="sensor.camera.rgb"))
        return sensor_spec["type"], id_, transform, attributes

    aw.SENSORS_LIMITS["sensor.camera.depth"] = 1     # ALLOWED_SENSORS is a view of its keys
    lbe.sensors_to_icons["sensor.camera.depth"] = "carla_camera"
    aw.AgentWrapper._preprocess_sensor_spec = _preprocess_depth_too

if __name__ == "__main__":
    lbe.main()
