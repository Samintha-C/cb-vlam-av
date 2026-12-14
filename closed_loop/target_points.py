"""SimLingo's two target points on every tick of a label run, rebuilt from the run's Scene log.

SimLingo's prompt gives it its route as two points ahead ("Target waypoint:
<TARGET_POINT><TARGET_POINT>."). Its agent picks them as it drives
(agent_simlingo.py and the harness, read at simlingo 743b243 and
carla_garage 48e6a6d):
1. the harness gives the agent the dense route thinned by downsample_route
   (leaderboard/utils/route_manipulation.py, called with 50 in
   AutonomousAgent.set_global_plan): the first and last points, every lane
   change, every change of command (into or out of a junction), and
   otherwise a point every 50 m (downsample);
2. its RoutePlanner(7.5, 50) (team_code/nav_planner.py) holds those points
   and, every tick, drops the ones the car has reached: up to the farthest
   point within 7.5 m of it, looking along at most 50 m of route, always
   keeping two (Planner.step);
3. the target points are the planner's second and third points, in the
   car's frame, x forward and y right (targets, ego_frame).
Here the same steps run over the Scene log, tick by tick, on the logged dense
route and the car's true position and yaw (for_scenes). SimLingo reads its
route points from the GPS plan, converted back with a GPS reference it
estimates (LingoAgent._init), and its own position from its GNSS and compass
through a Kalman filter: close to the truth but not equal. check() measures the difference on a run of the logging
SimLingo agent (simlingo_log_agent.py), which logs the route, the car's true
pose and SimLingo's own target points. It passes a route when the plan
matches and the farther rebuilt point lies within MAX_ERR_M of SimLingo's on
at least MIN_SHARE of its ticks, and exits with status 1 unless every route
given passes (encode_simlingo's job runs it first):

    python -m closed_loop.target_points <run>/<route>/simlingo_log/simlingo_log.jsonl ...

numpy only.
"""

import argparse
import json
import math
import sys

import numpy as np

SAMPLE_M = 50.0         # downsample_route's sample factor, as the harness calls it
MIN_M = 7.5             # RoutePlanner(min_distance, max_distance), as the agent sets them
MAX_M = 50.0
LANE_CHANGES = ("CHANGELANELEFT", "CHANGELANERIGHT")
MAX_ERR_M = 1.0         # check: a tick's rebuilt target points within this of SimLingo's
MIN_SHARE = 0.95        # on at least this share of a route's ticks


def downsample(xyz, commands, sample_m=SAMPLE_M):
    """The indices downsample_route keeps: its branches, in its order. xyz: the
    dense route's points; commands: their RoadOption names."""
    ids, prev, dist = [], None, 0.0
    for i, cur in enumerate(commands):
        if prev is None:                                        # the first point
            ids.append(i)
            dist = 0.0
        elif cur in LANE_CHANGES:
            ids.append(i)
            dist = 0.0
        elif prev != cur and prev not in LANE_CHANGES:          # into or out of a junction
            ids.append(i)
            dist = 0.0
        elif dist > sample_m:
            ids.append(i)
            dist = 0.0
        elif i == len(commands) - 1:                            # the last point
            ids.append(i)
            dist = 0.0
        else:
            dist += float(np.linalg.norm(np.subtract(xyz[i], xyz[i - 1])))
        prev = cur
    return ids


class Planner(object):
    """RoutePlanner's set_route and run_step (nav_planner.py), on (x, y, z) points."""

    def __init__(self, points, min_m=MIN_M, max_m=MAX_M):
        self.route = [np.asarray(p, dtype=float) for p in points]
        self.gaps = [0.0] + [math.hypot(*(self.route[i][:2] - self.route[i - 1][:2]))
                             for i in range(1, len(self.route))]
        self.min_m, self.max_m = min_m, max_m

    def step(self, x, y):
        """Drop the points the car at (x, y) has reached; return the points left."""
        if len(self.route) <= 2:
            return self.route
        to_pop, farthest, along = 0, -math.inf, 0.0
        for i in range(1, len(self.route)):
            if along > self.max_m:
                break
            along += self.gaps[i]
            d = math.hypot(self.route[i][0] - x, self.route[i][1] - y)
            if farthest < d <= self.min_m:
                farthest, to_pop = d, i
        for _ in range(to_pop):
            if len(self.route) > 2:
                self.route.pop(0)
                self.gaps.pop(0)
        return self.route


def targets(route):
    """The planner's second and third points, as LingoAgent.tick picks them near the route's end too."""
    if len(route) > 2:
        return route[1], route[2]
    if len(route) > 1:
        return route[1], route[1]
    return route[0], route[0]


def ego_frame(p, x, y, yaw_deg):
    """inverse_conversion_2d (transfuser_utils.py): world point p in the frame of a
    car at (x, y) heading yaw_deg, x forward and y right."""
    a = math.radians(yaw_deg)
    dx, dy = p[0] - x, p[1] - y
    return [math.cos(a) * dx + math.sin(a) * dy, -math.sin(a) * dx + math.cos(a) * dy]


def replay(xyz, commands, poses):
    """[[[x, y], [x, y]] per pose]: the target points along a drive. poses: (x, y,
    yaw_deg) on every tick, in order (the planner drops points as it goes)."""
    planner = Planner([xyz[i] for i in downsample(xyz, commands)])
    return [[ego_frame(p, x, y, yaw) for p in targets(planner.step(x, y))] for x, y, yaw in poses]


def for_scenes(route, scenes):
    """{tick: [[x, y], [x, y]]} on every tick of a Scene log (route: scene.Route)."""
    if route.commands is None:
        raise ValueError("the Scene log's route has no commands; it predates Route.commands")
    scenes = sorted(scenes, key=lambda s: s.tick)
    xyz = [[x, y, z] for (x, y), z in zip(route.xy, route.z)]
    tps = replay(xyz, route.commands, [(s.ego.x, s.ego.y, s.ego.yaw_deg) for s in scenes])
    return {s.tick: tp for s, tp in zip(scenes, tps)}


def check(path):
    """On a logging SimLingo run: (whether downsample keeps the plan the harness gave
    the agent, the per-tick distance in metres from the rebuilt target points to
    SimLingo's own, the farther of the two points)."""
    lines = [json.loads(l) for l in open(path)]
    route = next(l for l in lines if l["kind"] == "route")["points"]
    plan = next(l for l in lines if l["kind"] == "plan")["points"]
    ticks = [l for l in lines if l["kind"] == "tick"]
    xyz, commands = [p[:3] for p in route], [p[3] for p in route]
    same_plan = [xyz[i] for i in downsample(xyz, commands)] == [p[:3] for p in plan]
    mine = replay(xyz, commands, [(t["x"], t["y"], t["yaw_deg"]) for t in ticks])
    err = [max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(m, t["target_points"]))
           for m, t in zip(mine, ticks)]
    return same_plan, np.array(err)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("logs", nargs="+", help="simlingo_log.jsonl files (simlingo_log_agent.py)")
    args = p.parse_args(argv)
    failed = 0
    for path in args.logs:
        same_plan, err = check(path)
        ok = same_plan and len(err) > 0 and np.mean(err <= MAX_ERR_M) >= MIN_SHARE
        failed += not ok
        print("{} {}: plan {}; {} ticks, target point error median {:.2f} m, 95th percentile {:.2f} m, "
              "max {:.2f} m, within {} m on {:.1%}".format(
                  "PASS" if ok else "FAIL", path, "matches" if same_plan else "DIFFERS", len(err),
                  np.median(err), np.percentile(err, 95), err.max(), MAX_ERR_M, np.mean(err <= MAX_ERR_M)),
              flush=True)
    print("target point check: {} of {} routes pass".format(len(args.logs) - failed, len(args.logs)), flush=True)
    if failed or not args.logs:
        sys.exit(1)


if __name__ == "__main__":
    main()
