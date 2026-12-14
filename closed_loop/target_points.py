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
route and the car's true position and yaw (for_scenes).

So the points follow SimLingo's driving agent in everything but the
position. While driving, its position comes from GNSS, to which the harness
adds noise (about 0.55 m), through a Kalman filter: random from run to run,
so it can't be replayed on a label run's frames; the true position is its
noise-free value. On the logging run (2026-12-14) that estimate was within a
few tenths of a metre most of the time, but on about 5% of moving ticks it
fell 3 to 4 m behind the car, and it then dropped route points later. Its
heading is the compass, which has no noise. (The expert that recorded
SimLingo's training data, team_code/autopilot.py, also used the true
position, but under leaderboard_autopilot, whose plan keeps a point every
200 m rather than 50, so its points aren't these.)

check() tests the rebuild on a run of the logging SimLingo agent
(simlingo_log_agent.py), which logs the route, the car's true pose and
SimLingo's own target points. Each tick it recovers SimLingo's position from
its near point (put in the world with the true yaw, the nearest plan point is
the one SimLingo used) and runs the rebuild from that position. A route
passes when the plan matches and both rebuilt points lie within MAX_ERR_M of
SimLingo's on every tick: the planner, the pick of the two points and the
frame are then SimLingo's, and only the position differs. That difference is
printed, as is how often the true-position points lie within 1 m of
SimLingo's. Exits with status 1 unless every route given passes
(encode_simlingo's job runs it first):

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
MAX_ERR_M = 0.1         # check: rebuilt target points within this of SimLingo's, on every tick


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


def simlingo_position(tick, plan_xy):
    """SimLingo's own position on a logged tick: its near target point, put in the
    world with the car's true pose, lies nearest the plan point it was made from;
    that point minus the near point turned by the true yaw."""
    a = math.radians(tick["yaw_deg"])
    c, s = math.cos(a), math.sin(a)
    nx, ny = tick["target_points"][0]
    offset = np.array([c * nx - s * ny, s * nx + c * ny])
    k = np.argmin(np.linalg.norm(plan_xy - (np.array([tick["x"], tick["y"]]) + offset), axis=1))
    return plan_xy[k] - offset


def _far(mine, theirs):
    return max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(mine, theirs))


def check(path):
    """On a logging SimLingo run: whether downsample keeps the plan the harness gave
    the agent, and per tick, in metres: the rebuild from SimLingo's own position
    against SimLingo's target points (err), SimLingo's position against the
    true one (gap), and the rebuild from the true position against SimLingo's
    target points (true_err); err and true_err take the farther of the two points."""
    lines = [json.loads(l) for l in open(path)]
    route = next(l for l in lines if l["kind"] == "route")["points"]
    plan = next(l for l in lines if l["kind"] == "plan")["points"]
    ticks = [l for l in lines if l["kind"] == "tick"]
    xyz, commands = [p[:3] for p in route], [p[3] for p in route]
    same_plan = [xyz[i] for i in downsample(xyz, commands)] == [p[:3] for p in plan]
    plan_xy = np.array([p[:2] for p in plan])
    planner = Planner([xyz[i] for i in downsample(xyz, commands)])
    err, gap = [], []
    for t in ticks:
        x, y = simlingo_position(t, plan_xy)
        mine = [ego_frame(p, x, y, t["yaw_deg"]) for p in targets(planner.step(x, y))]
        err.append(_far(mine, t["target_points"]))
        gap.append(math.hypot(x - t["x"], y - t["y"]))
    true_pos = replay(xyz, commands, [(t["x"], t["y"], t["yaw_deg"]) for t in ticks])
    true_err = [_far(m, t["target_points"]) for m, t in zip(true_pos, ticks)]
    return same_plan, np.array(err), np.array(gap), np.array(true_err)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("logs", nargs="+", help="simlingo_log.jsonl files (simlingo_log_agent.py)")
    args = p.parse_args(argv)
    failed = 0
    for path in args.logs:
        same_plan, err, gap, true_err = check(path)
        ok = same_plan and len(err) > 0 and err.max() <= MAX_ERR_M
        failed += not ok
        print("{} {}: plan {}; {} ticks; from SimLingo's position, target points within {:.3f} m of its own "
              "(pass: {} m on every tick). For information: SimLingo's position from the true one median "
              "{:.2f} m, 95th percentile {:.2f} m, max {:.2f} m; from the true position, target points within "
              "1 m of SimLingo's on {:.1%} of ticks".format(
                  "PASS" if ok else "FAIL", path, "matches" if same_plan else "DIFFERS", len(err), err.max(),
                  MAX_ERR_M, np.median(gap), np.percentile(gap, 95), gap.max(), np.mean(true_err <= 1.0)),
              flush=True)
    print("target point check: {} of {} routes pass".format(len(args.logs) - failed, len(args.logs)), flush=True)
    if failed or not args.logs:
        sys.exit(1)


if __name__ == "__main__":
    main()
