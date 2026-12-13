"""The 15 concepts' raw measurements, computed from a Scene (the named-PDM arm).

    CARLA world --perceive.TruthPerceiver--> Scene --concepts_from_scene--> raw dict
    raw dict --schema.discretize--> 15 concepts

Until stage 4 this module read the CARLA world directly (ConceptExtractor).
The split (STAGE4_DESIGN.md, section 2) moved every simulator read into
perceive.py; what is left here is a pure function of a Scene and the route,
so it runs the same live and on logged Scenes. It reproduces the old
extractor exactly: same rules, same arithmetic, same order of objects, so ties
break the same way. The Scene-log rerun checked that on every tick before the
old extractor was deleted (it is in git at ed8d1f6, as extract_legacy.py).

These are approximate geometric rules, measured against the scenario's dense
route, not the local planner's queue, so the concepts don't depend on how the
controller pops waypoints.

Not measured here (need PDM-Lite's decision logic): lane_change_required,
target_lane_free, bypass_required, and the junction_yield value of
binding_constraint. labels.py derives them from an instrumented PDM-Lite run
(pdm_label_agent.py), partly from the adjacent-lane gaps measured here (adj_*),
which nothing in the concept agent reads.

Known simplifications:
- every vehicle in the ego lane corridor is a lead_vehicle (parked or crossing
  ones included); bicycles count as vru; static props as static_obstacle
- a yellow light binds only if the ego can still stop comfortably before it
- stop points are lane-centre waypoints: for a light, where Bench2Drive's
  red-light test draws its line (perceive.light_stop_waypoints); for a stop
  sign, the lane waypoint at its trigger volume

Light stop line: until 2026-12-09 this used CARLA's get_stop_waypoints(),
which sit up to ~8 m before the junction. PDM-Lite stops nearer the junction,
past that point, and a light was dropped once its stop point was behind the
ego, so the concepts said "no constraint" while PDM-Lite waited at a red
(953 ticks on routes 26990, 28035, 28048, 28099 of the first label run).

Objects and stop points more than LEVEL_TOL_M above or below the route's road
surface are ignored. Projection is 2D, and without this check two things land
on the route: overpasses and the roads under them, and scenario actors that
Bench2Drive hides under the map until their trigger fires. PedestrianCrossing,
DynamicObjectCrossing, ParkingCrossingPedestrian and
VehicleTurningRoutePedestrian keep their walkers 100 m below the ego's own x, y
(MovePedestrianWithEgo); seen in 2D they are a VRU at gap 0, the agent never
moves, and the trigger never fires (route 27529, 2026-12-09).
"""

import math

import numpy as np

from closed_loop.geometry import resolve_binding, wrap180
from closed_loop.scene import VEHICLE_ROLES

LOOKAHEAD_M = 60.0          # objects beyond this along the route are ignored
STOP_LINE_RANGE_M = 40.0    # lights and stop signs beyond this are ignored
JUNCTION_LOOKAHEAD_M = 30.0
JUNCTION_EXIT_M = 10.0
YELLOW_DECEL_MPS2 = 3.0     # a yellow binds only if stoppable at this decel
VRU_ENTRY_HORIZON_S = 2.0
STOPPED_MPS = 0.1           # ScenarioRunner's stop-sign speed threshold
STOP_SIGN_SERVED_M = 2.0    # stopped this close to the stop point: the sign is served
ADJ_AHEAD_M = 30.0          # adjacent-lane window along the route, for
ADJ_BEHIND_M = 30.0         # target_lane_free (labels.py)
LEVEL_TOL_M = 4.0           # max height off the route's road surface. Walker
                            # origins sit ~1 m up; hidden actors are 50-500 m
                            # down; overpasses clear by more than 5 m

LIGHT_STATES = ("red", "yellow", "green")


class RouteFrame(object):
    """The route around the ego on one tick.

    Projects points onto the route window ahead of the ego: lateral distance,
    signed lateral distance, distance along the route relative to the ego, and
    the unit direction of the segment it lands on.
    """

    def __init__(self, path, route_index, ego_xy):
        self.path = path
        self.i = route_index
        self.i0, self.i1 = path.window(LOOKAHEAD_M + 5.0, i=route_index)
        _, _, self.ego_along, _ = path.project(ego_xy, self.i0, self.i1)

    def rel(self, q, i0=None):
        lat, signed, along, u = self.path.project(q, self.i0 if i0 is None else i0, self.i1)
        return lat, signed, along - self.ego_along, u

    def off_level(self, z, along):
        """True if height z is off the route's road surface at `along` (relative)."""
        return abs(z - self.path.z_at(along + self.ego_along)) > LEVEL_TOL_M


def light_binds(state, gap, speed):
    """The ego must stop for its light: red, or yellow while it can still stop
    comfortably before the line (YELLOW_DECEL_MPS2)."""
    return state == "red" or (state == "yellow" and gap is not None
                              and gap >= speed ** 2 / (2.0 * YELLOW_DECEL_MPS2))


def stop_sign_ahead(frame, stop_signs, ego_xy, lane_width, half_len):
    """(sign, gap m) of the nearest stop sign on the route ahead, or (None, None).

    perceive.py calls this too, to remember which signs the ego has stopped for.
    """
    best, best_gap = None, None
    for s in stop_signs:
        q = np.array([s.x, s.y], dtype=float)
        if np.abs(q - ego_xy).max() > STOP_LINE_RANGE_M + 10.0:
            continue
        lat, _, along, _ = frame.rel(q)
        gap = along - half_len
        if lat > 0.4 * lane_width or gap < -0.5 or gap >= STOP_LINE_RANGE_M:
            continue
        if frame.off_level(s.z, along):
            continue
        if best_gap is None or gap < best_gap:
            best, best_gap = s, max(0.0, gap)
    return best, best_gap


def _adjacent(frame, o, ib, lane_width, half_len, ego_speed, adj):
    """Nearest vehicle ahead of / behind the ego in each lane beside the route.

    Gaps are bumper to bumper along the route (0 when alongside); the
    closing speed is the vehicle behind's speed along the route minus the
    ego's. Updates adj in place.
    """
    lat, signed, along, u = frame.rel(np.array([o.x, o.y], dtype=float), i0=ib)
    if not (0.5 * lane_width + 0.3 < lat <= 1.5 * lane_width + 0.5):
        return
    if not (-ADJ_BEHIND_M <= along <= ADJ_AHEAD_M) or frame.off_level(o.z, along):
        return
    side = "right" if signed > 0 else "left"
    reach = half_len + o.half_length_m
    if along >= 0.0:
        gap = max(0.0, along - reach)
        k = "adj_{}_ahead_m".format(side)
        if adj[k] is None or gap < adj[k]:
            adj[k] = gap
    if along <= 0.0 or along < reach:
        gap = max(0.0, -along - reach)
        k = "adj_{}_behind_m".format(side)
        if adj[k] is None or gap < adj[k]:
            adj[k] = gap
            adj["adj_{}_behind_closing_mps".format(side)] = o.vx * u[0] + o.vy * u[1] - ego_speed


def concepts_from_scene(scene, path):
    """Raw concept measurements for one Scene. path: the run's RoutePath."""
    ego = scene.ego
    e = np.array([ego.x, ego.y], dtype=float)
    speed = ego.speed_mps
    half_len = ego.half_length_m
    lane_width = scene.lane_width_m
    i = scene.route_index
    frame = RouteFrame(path, i, e)
    ego_along = frame.ego_along

    # Lateral offset and heading error against the nearest route point.
    yaw_r = math.radians(path.yaw[i])
    right = np.array([-math.sin(yaw_r), math.cos(yaw_r)])
    lateral = float((e - path.xy[i]) @ right)
    heading = wrap180(ego.yaw_deg - path.yaw[i])

    ib = int(np.searchsorted(path.S, path.S[i] - ADJ_BEHIND_M - 5.0))
    adj = {"adj_{}_{}".format(side, k): None for side in ("left", "right")
           for k in ("ahead_m", "behind_m", "behind_closing_mps")}

    cands = []
    lead_gap, lead_closing = None, None
    vru = False

    def near(o, r):
        return abs(o.x - e[0]) < r and abs(o.y - e[1]) < r

    for o in scene.objects:
        if o.role not in VEHICLE_ROLES or not near(o, LOOKAHEAD_M + 10.0):
            continue
        _adjacent(frame, o, ib, lane_width, half_len, speed, adj)
        lat, _, along, u = frame.rel(np.array([o.x, o.y], dtype=float))
        if along <= 0.0 or along > LOOKAHEAD_M:
            continue
        if lat > 0.5 * lane_width + 0.3 or frame.off_level(o.z, along):
            continue
        s_along = o.vx * u[0] + o.vy * u[1]
        gap = max(0.0, along - half_len - o.half_length_m)
        if o.role == "cyclist":
            cands.append(("vru", gap, s_along))
            vru = True
            continue
        cands.append(("lead_vehicle", gap, s_along))
        if lead_gap is None or gap < lead_gap:
            lead_gap, lead_closing = gap, speed - s_along

    corridor = 0.5 * lane_width + 1.0
    for o in scene.objects:
        if o.role != "pedestrian" or not near(o, LOOKAHEAD_M + 10.0):
            continue
        lat, signed, along, u = frame.rel(np.array([o.x, o.y], dtype=float))
        if along <= 0.0 or along > LOOKAHEAD_M:
            continue
        if frame.off_level(o.z, along):
            continue
        v_n = -o.vx * u[1] + o.vy * u[0]         # velocity along the left normal
        toward = -math.copysign(1.0, signed) * v_n
        inside = lat <= corridor
        entering = (not inside and lat < 6.0 and toward > 0.5
                    and (lat - corridor) / toward < VRU_ENTRY_HORIZON_S)
        if inside or entering:
            vru = True
            cands.append(("vru", max(0.0, along - half_len), o.vx * u[0] + o.vy * u[1]))

    for o in scene.objects:
        if o.role != "static_obstacle" or not near(o, LOOKAHEAD_M + 10.0):
            continue
        lat, _, along, _ = frame.rel(np.array([o.x, o.y], dtype=float))
        if (0.0 < along <= LOOKAHEAD_M and lat <= 0.5 * lane_width + 0.5
                and not frame.off_level(o.z, along)):
            cands.append(("static_obstacle", max(0.0, along - half_len - o.half_length_m), 0.0))

    # Traffic light whose stop line is on the route ahead.
    light_state, light_gap = "none", None
    for light in scene.lights:
        if light.state not in LIGHT_STATES or not light.stop_points:
            continue
        stops = np.array([p[:2] for p in light.stop_points], dtype=float)
        if np.abs(stops - e).max(axis=1).min() > STOP_LINE_RANGE_M + 10.0:
            continue
        for q, p in zip(stops, light.stop_points):
            lat, _, along, _ = frame.rel(q)
            gap = along - half_len
            if lat > 0.4 * lane_width or gap < -0.5 or gap >= STOP_LINE_RANGE_M:
                continue
            if frame.off_level(p[2], along):
                continue
            gap = max(0.0, gap)
            if light_gap is None or gap < light_gap:
                light_state, light_gap = light.state, gap
    if light_binds(light_state, light_gap, speed):
        cands.append(("red_light", light_gap, 0.0))

    # Stop sign on the route ahead that the ego has not stopped for yet.
    sign, stop_gap = stop_sign_ahead(frame, scene.stop_signs, e, lane_width, half_len)
    pending = sign is not None and not sign.stopped_for
    if pending:
        cands.append(("stop_sign", stop_gap, 0.0))

    # Junction phase from the route's own waypoints and the ego's history.
    since = scene.history.since_junction_m
    if path.is_junction[i]:
        phase = "inside"
    else:
        ahead = (path.S > path.S[i]) & (path.S <= path.S[i] + JUNCTION_LOOKAHEAD_M)
        if path.is_junction[ahead].any():
            phase = "approaching"
        elif since is not None and since < JUNCTION_EXIT_M:
            phase = "exiting"
        else:
            phase = "none"

    kind, gap, obj_speed = resolve_binding(cands)
    if kind == "none":
        closing, ttc = None, None
    else:
        closing = speed - obj_speed
        ttc = gap / closing if closing > 0.1 else float("inf")

    return {
        "x": float(e[0]), "y": float(e[1]), "yaw_deg": ego.yaw_deg,
        "ego_speed_mps": speed, "ego_accel_mps2": ego.accel_mps2,
        "route_index": i, "route_progress_m": float(ego_along),
        "route_length_m": float(path.S[-1]),
        "binding_kind": kind, "binding_gap_m": gap,
        "binding_closing_mps": closing, "time_to_conflict_s": ttc,
        "n_candidates": len(cands),
        "light_state": light_state, "dist_to_stop_line_m": light_gap,
        "stop_sign_pending": pending, "stop_sign_gap_m": stop_gap,
        "vru_in_conflict_zone": vru,
        "lateral_offset_m": lateral, "heading_error_deg": heading,
        "lead_gap_m": lead_gap, "lead_closing_mps": lead_closing,
        "junction_phase": phase,
        "speed_limit_kmh": scene.speed_limit_kmh,
        "speed_limit_source": scene.speed_limit_source,
        **adj,
        # derived from PDM-Lite by labels.py, not measured here
        "lane_change_required": "none", "target_lane_free": None,
        "bypass_required": False,
    }


def raw_diff(a, b, tol=None):
    """Keys whose values differ between two raw dicts, sorted.

    NaN equals NaN, and a bool never equals a number. By default every value
    must be identical, which is right whenever both sides ran on the same
    machine. tol maps a key to the largest float difference allowed for
    it; the offline replay allows one key, because the cluster's numpy and a
    laptop's round the same dot product differently in the last bits.
    """
    tol = tol or {}

    def same(k, x, y):
        if isinstance(x, bool) or isinstance(y, bool):
            return type(x) is type(y) and x == y
        if isinstance(x, float) and isinstance(y, float):
            if math.isnan(x) or math.isnan(y):
                return math.isnan(x) and math.isnan(y)
            return x == y or abs(x - y) <= tol.get(k, 0.0)
        return x == y
    missing = object()
    return sorted(k for k in set(a) | set(b) if not same(k, a.get(k, missing), b.get(k, missing)))
