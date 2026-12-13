"""The taxonomy experiment's arms: each turns one Scene into a fixed-size feature vector.

STAGE4_DESIGN.md, section 5. Every arm reads the same Scene (scene.py), so
arms differ only in how they describe it:

    nav_only               the shared navigation block alone (every arm also gets it)
    named_pdm              the 15 named concepts as labelled today: 4 of them from
                           PDM-Lite (53 slots)
    named_rules            the same 15 with the 4 PDM-sourced ones replaced by
                           fallback rules computed from the Scene (53 slots)
    objects                the object list: the 16 nearest objects, the light and stop
                           sign ahead, route shape, junction and history fields (308)
    objects_pdm            objects plus named_pdm's 4 PDM-sourced concepts (6 columns)
    random                 a fixed random projection of objects with ReLU, to 53
                           (one per seed)
    attributes             the attribute bank: 400 yes/no attributes ("a pedestrian in
                           the ego lane 5-10 m away, approaching"), templated from the Scene
    objects_pdm_internals  objects plus PDM-Lite's internal flags: how much of the
                           target is explainable at all

The 4 PDM-sourced concepts and their fallbacks (section 4):

    concept                           named_pdm (PDM-Lite)             named_rules (fallback, from the Scene)
    bypass_required                   scenario list            a stationary obstacle in the ego's path
    binding_constraint=junction_yield forecast collision       a vehicle whose straight-line path reaches
                      (not when the light binds)               the junction part of the route within
                                                               YIELD_GAP_S of the ego, the ego without
                                                               priority (not when the light binds)
    lane_change_required, bypass side route shift              the side away from the obstacle
    target_lane_free, bypass          path_clear (two-way)     no vehicle in the passing lane over the
                                                               next FREE_WINDOW_S

Navigation, which every arm uses, is not one of the four: the route's own
lane changes (labels.derive, note "route"). They come only from the map
(Route.lanes, route_lane_changes). The Scene-log rerun logged no lanes and its dense
route has no lane-change commands (only LANEFOLLOW, LEFT, RIGHT, STRAIGHT),
so on that run no arm sees the route's lane changes except through the
PDM-Lite columns of named_pdm, objects_pdm and objects_pdm_internals. Reading them from PDM-Lite's planner instead
would hand every arm the rule labels.derive uses for the change_left /
change_right targets (Codex review, 2026-12-10).

An arm's columns are grouped for the group-lasso budget (section 5): a
concept's slots, a one-hot, or one field of one object slot form a group.
Arm(...).groups lists them.

No CARLA here: arms run on logged Scenes and, later, live in the agent.
"""

import math

import numpy as np

from closed_loop import extract, labels, schema
from closed_loop.scene import ROLES, VEHICLE_ROLES

# ---- shared geometry ------------------------------------------------------------
AHEAD_M = 85.0          # route window for projecting objects (the Scene holds 80 m)
BEHIND_M = 30.0
LANE_RELATIONS = ("same", "left", "right", "oncoming", "other")


class Frame(object):
    """The route around the ego, from BEHIND_M behind to AHEAD_M ahead.

    rel(x, y) -> (d, s, u): d the signed lateral offset from the route (m,
    right positive, as lateral_offset_to_route), s the distance along the
    route from the ego (m, negative behind), u the route direction there.
    """

    def __init__(self, scene, path):
        self.path = path
        self.i = scene.route_index
        self.i0, self.i1 = path.window(AHEAD_M, back=int(BEHIND_M), i=self.i)
        _, _, self.ego_along, _ = path.project(
            np.array([scene.ego.x, scene.ego.y], dtype=float), self.i0, self.i1)

    def rel(self, x, y):
        _, signed, along, u = self.path.project(np.array([x, y], dtype=float), self.i0, self.i1)
        return signed, along - self.ego_along, u

    def on_level(self, z, s):
        return abs(z - self.path.z_at(s + self.ego_along)) <= extract.LEVEL_TOL_M


def lane_relation(ego, o):
    """Where an object's HD-map lane sits relative to the ego's (LANE_RELATIONS).

    CARLA lane ids: the sign gives the direction of travel along the road, and
    |id| grows outwards, to the right of the travel direction.
    """
    if ego.road_id is None or o.road_id is None or ego.road_id != o.road_id:
        return "other"
    if o.lane_id == ego.lane_id:
        return "same"
    if (o.lane_id > 0) != (ego.lane_id > 0):
        return "oncoming"
    step = abs(o.lane_id) - abs(ego.lane_id)
    if step == 1:
        return "right"
    if step == -1:
        return "left"
    return "other"


def speed_along(o, u):
    return o.vx * u[0] + o.vy * u[1], -o.vx * u[1] + o.vy * u[0]   # (along, toward +d)


# ---- navigation block (every arm) ----------------------------------------------
COMMANDS = ("LANEFOLLOW", "LEFT", "RIGHT", "STRAIGHT", "CHANGELANELEFT", "CHANGELANERIGHT")
NEXT_COMMAND_M = 100.0
TARGET_AHEAD_M = 20.0


def route_lane_changes(route):
    """Route index -> "left" | "right" where the route moves to the next lane.

    Needs route.lanes ([road_id, lane_id] per point, logged from 2026-12-10 on);
    {} without it. A lane change is two consecutive points on the same road,
    outside a junction, whose lane ids have the same sign and |id| one apart.
    """
    out = {}
    lanes = getattr(route, "lanes", None)
    if not lanes:
        return out
    for k in range(1, len(lanes)):
        (r0, l0), (r1, l1) = lanes[k - 1], lanes[k]
        if None in (r0, l0, r1, l1) or r0 != r1 or route.is_junction[k] or (l0 > 0) != (l1 > 0):
            continue
        if abs(l1) - abs(l0) == 1:
            out[k] = "right"
        elif abs(l1) - abs(l0) == -1:
            out[k] = "left"
    return out


def route_lane_change(scene, path, route_changes):
    """(direction, distance m) of the route's next lane change within
    labels.LANE_CHANGE_LOOKAHEAD_M, or ("none", None), from the map
    (route_lane_changes). Never from PDM-Lite: its planner's lane_change_dir
    and distance are exactly what labels.derive turns into the change_left /
    change_right targets, and its shift state would tell every arm when
    PDM-Lite is bypassing. Label runs before Route.lanes (the Scene-log rerun) have
    no route lane changes here, for any arm."""
    i = scene.route_index
    for k in sorted(route_changes):
        if k > i:
            d = float(path.S[k] - path.S[i])
            if d <= labels.LANE_CHANGE_LOOKAHEAD_M:
                return route_changes[k], d
            break
    return "none", None


def nav_block(scene, path, commands, route_changes):
    """The shared navigation inputs (section 5): current and next route
    command, the next lane change and its distance, a target point ahead."""
    i = scene.route_index
    cur = commands[i] if commands else "LANEFOLLOW"
    nxt, nxt_d = None, None
    if commands:
        for k in range(i + 1, len(commands)):
            d = path.S[k] - path.S[i]
            if d > NEXT_COMMAND_M:
                break
            if commands[k] != cur:
                nxt, nxt_d = commands[k], d
                break
    lc, lc_d = route_lane_change(scene, path, route_changes)
    k = int(min(len(path.S) - 1, np.searchsorted(path.S, path.S[i] + TARGET_AHEAD_M)))
    dx, dy = path.xy[k, 0] - scene.ego.x, path.xy[k, 1] - scene.ego.y
    yaw = math.radians(scene.ego.yaw_deg)
    fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
    right = -dx * math.sin(yaw) + dy * math.cos(yaw)
    v = [float(cur == c) for c in COMMANDS]
    v += [float(nxt == c) for c in COMMANDS] + [float(nxt is None)]
    v += [1.0 if nxt_d is None else nxt_d / NEXT_COMMAND_M]
    v += [float(lc == "left"), float(lc == "right"),
          1.0 if lc_d is None else lc_d / labels.LANE_CHANGE_LOOKAHEAD_M]
    v += [fwd / TARGET_AHEAD_M, right / TARGET_AHEAD_M]
    return v


NAV_NAMES = (["cmd=" + c for c in COMMANDS] + ["next_cmd=" + c for c in COMMANDS]
             + ["next_cmd=none", "next_cmd_dist", "route_lc=left", "route_lc=right",
                "route_lc_dist", "target_fwd", "target_right"])
NAV_GROUPS = [("cmd", list(range(0, 6))), ("next_cmd", list(range(6, 13))),
              ("next_cmd_dist", [13]), ("route_lc", [14, 15]), ("route_lc_dist", [16]),
              ("target_point", [17, 18])]


# ---- fallback definitions (named_rules) ----------------------------------------------------
BYPASS_RANGE_M = labels.BYPASS_RANGE_M   # 50 m, as PDM-Lite
STATIONARY_MPS = 0.5
PATH_MARGIN_M = 0.3          # clearance beside the ego's body
QUEUE_M = 20.0               # a stopped vehicle this far before a red light or stop line is queued
MIN_OBSTACLE_HALF_HEIGHT_M = 0.15   # flatter props (road debris) are driven over
SLOW_CYCLIST_MPS = 4.0       # a cyclist slower than this in the ego's path is passed
TRAFFIC_ALIGN_DEG = 20.0     # a stopped vehicle aligned with the lane and centred in it ...
TRAFFIC_CENTRED_M = 0.5      # ... is traffic, not an obstacle
YIELD_LOOKAHEAD_M = 40.0     # junction route points this far ahead can be a conflict
YIELD_HORIZON_S = 4.0
YIELD_STEP_S = 0.25
YIELD_GAP_S = 1.0            # arrival times closer than this conflict (T in section 4)
EGO_GO_MPS = 6.0             # ego arrival times assume at least this speed (~PDM-Lite's
                             # junction speed), so a car waiting at the line still yields
# YIELD_GAP_S and EGO_GO_MPS were picked from a small grid (gap 1-2 s, speed
# 3-6 m/s, horizon 3-4 s) by agreement with PDM-Lite's junction_yield on the
# Scene-log rerun (taxonomy_data.agreement): precision 0.40, recall 0.85 on the ticks
# approaching or inside a junction. Straight-line prediction can't do much
# better: PDM-Lite rolls other cars forward with their steering and throttle.
LEFT_TURN_DEG = 30.0
MOVING_MPS = 0.5
FREE_WINDOW_S = 4.0
FREE_BEHIND_M = 10.0
PASS_CLEAR_M = 10.0          # the passing lane must be free this far past the obstacle


def _queued(frame, scene, s_obj, light_state):
    """A stopped vehicle is queued if a red/yellow light's stop point or an
    unserved stop sign is on the route within QUEUE_M ahead of it."""
    if light_state in ("red", "yellow"):
        for light in scene.lights:
            if light.state not in ("red", "yellow"):
                continue
            for p in light.stop_points:
                d, s, _ = frame.rel(p[0], p[1])
                if abs(d) < 0.6 * scene.lane_width_m and 0.0 <= s - s_obj <= QUEUE_M:
                    return True
    for sign in scene.stop_signs:
        d, s, _ = frame.rel(sign.x, sign.y)
        if abs(d) < 0.6 * scene.lane_width_m and 0.0 <= s - s_obj <= QUEUE_M:
            return True
    return False


def blocking_obstacle(scene, frame, light_state):
    """The nearest stationary obstacle in the ego's path within BYPASS_RANGE_M,
    as (obj, d, s), or None.

    In the path: the object reaches within the ego's half width (plus
    PATH_MARGIN_M) of the route centreline. An obstacle is one of:
    - a static prop at least 2 x MIN_OBSTACLE_HALF_HEIGHT_M tall (flat debris
      is driven over, as in ControlLoss);
    - a cyclist slower than SLOW_CYCLIST_MPS (HazardAtSideLane);
    - a stopped vehicle that is not traffic: not both aligned with and centred
      in its lane, not inside a junction, and not queued before a red light
      or stop line.
    """
    ego = scene.ego
    best = None
    for o in scene.objects:
        if o.role == "pedestrian":
            continue
        d, s, u = frame.rel(o.x, o.y)
        if not (0.0 < s - ego.half_length_m - o.half_length_m <= BYPASS_RANGE_M):
            continue
        if not frame.on_level(o.z, s):
            continue
        if abs(d) - o.half_width_m > ego.half_width_m + PATH_MARGIN_M:
            continue
        if o.role == "static_obstacle":
            if o.half_height_m < MIN_OBSTACLE_HALF_HEIGHT_M:
                continue
        elif o.role == "cyclist":
            if math.hypot(o.vx, o.vy) >= SLOW_CYCLIST_MPS:
                continue
        else:
            if math.hypot(o.vx, o.vy) > STATIONARY_MPS or o.in_junction:
                continue
            yaw_err = abs(((o.yaw_deg - math.degrees(math.atan2(u[1], u[0]))) + 90.0) % 180.0 - 90.0)
            centred = o.lane_dist_m is not None and o.lane_dist_m < TRAFFIC_CENTRED_M
            if yaw_err < TRAFFIC_ALIGN_DEG and centred:
                continue
            if _queued(frame, scene, s, light_state):
                continue
        if best is None or s < best[2]:
            best = (o, d, s)
    return best


def junction_conflict(scene, frame, light_state):
    """(gap m, object) of the nearest predicted crossing conflict in the
    junction ahead, or None. Straight-line prediction for each moving vehicle
    that is not in the ego's lane; a conflict when it comes within reach of a
    junction route point at a time within YIELD_GAP_S of the ego's arrival.

    The ego has priority, and yields to no one, when its light is green and
    the route does not turn left at the junction (heading change across the
    junction below -LEFT_TURN_DEG; CARLA's yaw grows clockwise).
    """
    path, i, ego = frame.path, frame.i, scene.ego
    S = path.S
    k1 = int(np.searchsorted(S, S[i] + YIELD_LOOKAHEAD_M, side="right"))
    ks = [k for k in range(i, min(len(S), k1)) if path.is_junction[k]]
    if not ks:
        return None
    turn = ((path.yaw[ks[-1]] - path.yaw[ks[0]]) + 180.0) % 360.0 - 180.0
    if light_state == "green" and turn > -LEFT_TURN_DEG:
        return None
    pts = path.xy[ks]
    s_pts = S[ks] - S[i]
    v_ego = max(ego.speed_mps, EGO_GO_MPS)
    ts = np.arange(0.0, YIELD_HORIZON_S + 1e-9, YIELD_STEP_S)
    best = None
    for o in scene.objects:
        if o.role not in VEHICLE_ROLES or math.hypot(o.vx, o.vy) < MOVING_MPS:
            continue
        d, s, u = frame.rel(o.x, o.y)
        if not frame.on_level(o.z, s):
            continue
        v_s, _ = speed_along(o, u)
        if abs(d) < 0.5 * scene.lane_width_m + 0.3 and v_s > 0.0:
            continue                      # in the ego's lane, same way: a lead vehicle
        traj = np.stack([o.x + o.vx * ts, o.y + o.vy * ts], axis=1)        # (T, 2)
        dist = np.hypot(traj[:, None, 0] - pts[None, :, 0], traj[:, None, 1] - pts[None, :, 1])
        reach = ego.half_width_m + o.half_width_m + 0.5
        hit = np.argwhere(dist < reach)
        if not len(hit):
            continue
        t_obj, k = ts[hit[0, 0]], hit[0, 1]
        t_ego = max(0.0, s_pts[k] - ego.half_length_m) / v_ego
        if abs(t_obj - t_ego) >= YIELD_GAP_S:
            continue
        gap = max(0.0, s_pts[k] - ego.half_length_m - o.half_width_m)
        if best is None or gap < best[0]:
            best = (gap, o)
    return best


def passing_lane_free(scene, frame, side, s_obstacle):
    """No vehicle, oncoming ones included, in the lane on `side` between
    FREE_BEHIND_M behind the ego and PASS_CLEAR_M past the obstacle, now or
    at any point of the next FREE_WINDOW_S (straight-line prediction)."""
    w = scene.lane_width_m
    sign = 1.0 if side == "right" else -1.0
    ts = np.arange(0.0, FREE_WINDOW_S + 1e-9, YIELD_STEP_S)
    for o in scene.objects:
        if o.role not in VEHICLE_ROLES:
            continue
        d, s, u = frame.rel(o.x, o.y)
        if not frame.on_level(o.z, s):
            continue
        if not (0.5 * w + 0.3 < sign * d <= 1.5 * w + 0.5):
            continue
        v_s, _ = speed_along(o, u)
        reach = scene.ego.half_length_m + o.half_length_m
        s_t = s + v_s * ts
        if np.any((s_t >= -FREE_BEHIND_M - reach) & (s_t <= s_obstacle + PASS_CLEAR_M + reach)):
            return False
    return True


def fallback_raw(scene, path, raw, route_lc):
    """named_rules' raw values: the extractor's raw dict with the 4 PDM-sourced concepts
    replaced by their fallbacks. route_lc: (direction, distance) of the route's
    own lane change (navigation). Returns (raw, notes)."""
    raw = dict(raw)
    notes = {}
    frame = Frame(scene, path)
    light = raw["light_state"]
    ob = blocking_obstacle(scene, frame, light)
    raw["bypass_required"] = ob is not None
    lc = "none"
    if route_lc[0] != "none":
        lc = route_lc[0]
        notes["lane_change_required"] = "route"
        raw["target_lane_free"] = labels._lane_free(raw, lc)
    elif ob is not None:
        o, d, s = ob
        ego_d = raw["lateral_offset_m"]
        # still to move over: the ego's body overlaps the obstacle sideways
        overlap = abs(ego_d - d) < scene.ego.half_width_m + o.half_width_m + PATH_MARGIN_M
        if overlap:
            lc = "right" if d < -0.3 else "left"
            notes["lane_change_required"] = "bypass"
            raw["target_lane_free"] = passing_lane_free(scene, frame, lc, s)
    raw["lane_change_required"] = lc
    if lc == "none":
        raw["target_lane_free"] = None
    # as labels.derive does for PDM-Lite's flag: a conflict approaching or
    # inside a junction binds, whatever else is nearer, unless the ego must
    # stop for its light (the crossing traffic has the green). Without that
    # exception the yield outranked a red light on 691 ticks of the camera
    # run (label audit, 2026-12-12)
    jc = junction_conflict(scene, frame, light)
    if (jc is not None and raw["junction_phase"] in ("approaching", "inside")
            and not extract.light_binds(light, raw["dist_to_stop_line_m"], raw["ego_speed_mps"])):
        gap = jc[0]
        v = raw["ego_speed_mps"]
        raw["binding_kind"] = "junction_yield"
        raw["binding_gap_m"] = gap
        raw["binding_closing_mps"] = v
        raw["time_to_conflict_s"] = gap / v if v > 0.1 else float("inf")
        notes["binding_constraint"] = "fallback_junction_yield"
    return raw, notes


# ---- the object list (objects) -----------------------------------------------------------
K_OBJECTS = 16
OBJ_FIELDS = (["present"] + ["role=" + r for r in ROLES] + ["s", "d", "v_s", "v_d", "length", "width"]
              + ["lane=" + r for r in LANE_RELATIONS] + ["in_junction"])
OBJ_FIELD_GROUPS = [("present", [0]), ("role", list(range(1, 6))), ("s", [6]), ("d", [7]),
                    ("v_s", [8]), ("v_d", [9]), ("length", [10]), ("width", [11]),
                    ("lane", list(range(12, 17))), ("in_junction", [17])]
LIGHT_STATES = ("red", "yellow", "green", "off")
LIGHT_RANGE_M = 60.0
CURVE_AT_M = (10.0, 20.0, 40.0)
JUNCTION_RANGE_M = 100.0


def scene_objects(scene, frame):
    """Every on-level object with its route-frame values, nearest first."""
    out = []
    ego = scene.ego
    for o in scene.objects:
        d, s, u = frame.rel(o.x, o.y)
        if not frame.on_level(o.z, s):
            continue
        v_s, v_d = speed_along(o, u)
        dist = math.hypot(o.x - ego.x, o.y - ego.y)
        out.append({"obj": o, "d": d, "s": s, "v_s": v_s, "v_d": v_d, "dist": dist,
                    "lane": lane_relation(ego, o)})
    out.sort(key=lambda r: r["dist"])
    return out


def _light_ahead(scene, frame):
    """(state, gap m) of the nearest light whose stop point is on the route
    within LIGHT_RANGE_M, or (None, None)."""
    best = (None, None)
    for light in scene.lights:
        for p in light.stop_points:
            d, s, _ = frame.rel(p[0], p[1])
            gap = s - scene.ego.half_length_m
            if abs(d) > 0.4 * scene.lane_width_m or not (-0.5 <= gap < LIGHT_RANGE_M):
                continue
            if best[1] is None or gap < best[1]:
                best = (light.state, max(0.0, gap))
    return best


def _sign_ahead(scene, frame):
    best = (None, None)
    for sign in scene.stop_signs:
        d, s, _ = frame.rel(sign.x, sign.y)
        gap = s - scene.ego.half_length_m
        if abs(d) > 0.4 * scene.lane_width_m or not (-0.5 <= gap < LIGHT_RANGE_M):
            continue
        if best[1] is None or gap < best[1]:
            best = (sign, max(0.0, gap))
    return best


def _junction_ahead(scene, path):
    i = scene.route_index
    S = path.S
    k1 = int(np.searchsorted(S, S[i] + JUNCTION_RANGE_M, side="right"))
    ahead = np.flatnonzero(path.is_junction[i:k1])
    return None if not len(ahead) else float(S[i + ahead[0]] - S[i])


def _curve(path, i, s):
    k = int(min(len(path.S) - 1, np.searchsorted(path.S, path.S[i] + s)))
    return ((path.yaw[k] - path.yaw[i]) + 180.0) % 360.0 - 180.0


def object_features(scene, path, raw):
    """The object list: the K_OBJECTS nearest objects plus scene-level fields."""
    frame = Frame(scene, path)
    objs = scene_objects(scene, frame)[:K_OBJECTS]
    v = []
    for k in range(K_OBJECTS):
        if k >= len(objs):
            v += [0.0] * len(OBJ_FIELDS)
            continue
        r = objs[k]
        o = r["obj"]
        v += [1.0] + [float(o.role == x) for x in ROLES]
        v += [r["s"] / 50.0, r["d"] / 10.0, r["v_s"] / 10.0, r["v_d"] / 10.0,
              o.half_length_m / 2.5, o.half_width_m / 1.25]
        v += [float(r["lane"] == x) for x in LANE_RELATIONS] + [float(bool(o.in_junction))]
    state, gap = _light_ahead(scene, frame)
    v += [float(state == x) for x in LIGHT_STATES] + [float(state is None),
                                                      1.0 if gap is None else gap / 40.0]
    sign, sgap = _sign_ahead(scene, frame)
    v += [float(sign is not None), 1.0 if sgap is None else sgap / 40.0,
          float(sign is not None and sign.stopped_for)]
    i = scene.route_index
    v += [_curve(path, i, s) / 90.0 for s in CURVE_AT_M]
    j = _junction_ahead(scene, path)
    since = scene.history.since_junction_m
    v += [float(bool(path.is_junction[i])), 1.0 if j is None else j / 50.0,
          float(since is not None), 1.0 if since is None else min(since, 50.0) / 50.0]
    v += [scene.speed_limit_kmh / 100.0, raw["lateral_offset_m"] / 2.0,
          raw["heading_error_deg"] / 30.0, scene.lane_width_m / 3.5]
    return v


def _object_layout():
    names, groups = [], []
    for k in range(K_OBJECTS):
        base = len(names)
        names += ["obj{}.{}".format(k, f) for f in OBJ_FIELDS]
        groups += [("obj{}.{}".format(k, g), [base + c for c in cols]) for g, cols in OBJ_FIELD_GROUPS]
    rest = (["light=" + s for s in LIGHT_STATES] + ["light=none", "light_gap"]
            + ["sign", "sign_gap", "sign_stopped_for"]
            + ["curve_{:g}m".format(s) for s in CURVE_AT_M]
            + ["in_junction", "junction_dist", "since_junction_valid", "since_junction_m",
               "speed_limit", "lateral_offset", "heading_error", "lane_width"])
    base = len(names)
    names += rest
    groups.append(("light", [base + c for c in range(6)]))
    for c in range(6, len(rest)):
        groups.append((rest[c], [base + c]))
    return names, groups


OBJECT_NAMES, OBJECT_GROUPS = _object_layout()


# ---- objects_pdm, objects_pdm_internals: objects plus PDM-Lite's signals ---------------------------------------------
PDM_CONCEPT_NAMES = ["pdm.bypass_required", "pdm.junction_yield", "pdm.bypass_side=left",
            "pdm.bypass_side=right", "pdm.path_clear", "pdm.path_clear=na"]


def pdm_concepts(concepts_pdm, notes_pdm):
    """named_pdm's 4 PDM-sourced concept values, as objects_pdm's 6 extra columns."""
    bypass_side = concepts_pdm["lane_change_required"] if notes_pdm.get("lane_change_required") == "bypass" else "none"
    pc = notes_pdm.get("target_lane_free") == "pdm_path_clear"
    return [float(concepts_pdm["bypass_required"]),
            float(concepts_pdm["binding_constraint"] == "junction_yield"),
            float(bypass_side == "left"), float(bypass_side == "right"),
            float(pc and bool(concepts_pdm["target_lane_free"])), float(not pc)]


REDUCED_TYPES = ("vehicle.", "walker.", "traffic.traffic_light", "traffic.stop", "static.")
PDM_INTERNAL_NAMES = (["pdm.vehicle_hazard", "pdm.light_hazard", "pdm.walker_hazard", "pdm.stop_sign_hazard"]
           + ["pdm.reduced=" + t for t in REDUCED_TYPES] + ["pdm.reduced=none", "pdm.reduced_dist",
              "pdm.path_clear=yes", "pdm.path_clear=no", "pdm.shift_now", "pdm.shift_ahead",
              "pdm.junction", "pdm.near_lane_change"])


def pdm_internals(pdm):
    """objects_pdm_internals' extra columns: PDM-Lite's own flags, never its brake or target."""
    t = pdm.get("reduced_type") or ""
    dist = labels._f(pdm.get("reduced_dist_m"))
    pc = pdm.get("scen_path_clear")
    v = [float(labels._true(pdm.get(k))) for k in
         ("vehicle_hazard", "light_hazard", "walker_hazard", "stop_sign_hazard")]
    v += [float(t.startswith(p)) for p in REDUCED_TYPES] + [float(not t)]
    v += [1.0 if dist is None else min(dist, 50.0) / 50.0]
    v += [float(pc not in (None, "") and labels._true(pc)),
          float(pc not in (None, "") and not labels._true(pc))]
    v += [(labels._f(pdm.get("shift_now_m")) or 0.0) / 3.5,
          (labels._f(pdm.get("shift_ahead_m")) or 0.0) / 3.5,
          float(labels._true(pdm.get("junction"))), float(labels._true(pdm.get("near_lane_change")))]
    return v


# ---- random: random features ---------------------------------------------------------------
RANDOM_DIM = schema.N_SLOTS


def random_projection(seed, n_in=len(OBJECT_NAMES), n_out=RANDOM_DIM):
    """(W, b) of the random arm's fixed map: relu(W @ objects + b). The object columns are already
    on unit-ish scales, so no data statistics are used."""
    rng = np.random.RandomState(seed)
    return (rng.normal(0.0, 1.0 / math.sqrt(n_in), (n_out, n_in)).astype(np.float32),
            rng.normal(0.0, 0.5, n_out).astype(np.float32))


def random_features(b, seed):
    W, c = random_projection(seed)
    return np.maximum(0.0, np.asarray(b, np.float32) @ W.T + c)


# ---- attributes: the attribute bank ----------------------------------------------------------
DIST_BANDS = (5.0, 10.0, 20.0, 40.0, 80.0)
DIST_LEVELS = ("0-5", "5-10", "10-20", "20-40", "40-80")
MOTIONS = ("stationary", "approaching", "moving_away")
ATTRIBUTE_CONTEXT = ["light_ahead=red", "light_ahead=yellow", "light_ahead=green",
             "light_within_10m", "light_within_20m", "light_within_40m",
             "sign_within_10m", "sign_within_20m", "sign_within_40m", "sign_served",
             "in_junction", "junction_within_10m", "junction_within_30m", "left_junction_10m",
             "limit=50", "limit=80", "limit=100",
             "route_curves_left", "route_curves_right",
             "ego_left_of_route", "ego_right_of_route",
             "ego_heading_left", "ego_heading_right", "ego_stopped", "lane_narrow"]
ATTRIBUTE_NAMES = (["{} {} {} {}".format(r, l, b, m) for r in ROLES for l in LANE_RELATIONS
            for b in DIST_LEVELS for m in MOTIONS] + ATTRIBUTE_CONTEXT)
ATTRIBUTE_INDEX = {n: k for k, n in enumerate(ATTRIBUTE_NAMES)}


def _motion(r, ego):
    o = r["obj"]
    if math.hypot(o.vx, o.vy) < STATIONARY_MPS:
        return "stationary"
    px, py = o.x - ego.x, o.y - ego.y
    rate = (px * (o.vx - ego.vx) + py * (o.vy - ego.vy)) / max(r["dist"], 1e-3)
    return "approaching" if rate < -0.5 else "moving_away"


def object_attribute(r, ego):
    """The object attribute a scene_objects record turns on in the attribute bank, or None."""
    if r["dist"] >= DIST_BANDS[-1] or r["obj"].role not in ROLES:
        return None
    band = DIST_LEVELS[int(np.searchsorted(DIST_BANDS, r["dist"], side="right"))]
    return "{} {} {} {}".format(r["obj"].role, r["lane"], band, _motion(r, ego))


def attributes(scene, path, raw):
    """The attribute bank: which of the 400 templated attributes hold in this Scene (0/1)."""
    frame = Frame(scene, path)
    ego = scene.ego
    v = np.zeros(len(ATTRIBUTE_NAMES), np.float32)
    for r in scene_objects(scene, frame):
        name = object_attribute(r, ego)
        if name is not None:
            v[ATTRIBUTE_INDEX[name]] = 1.0
    on = set()
    state, gap = _light_ahead(scene, frame)
    if state in ("red", "yellow", "green"):
        on.add("light_ahead=" + state)
    for m in (10, 20, 40):
        if gap is not None and gap < m:
            on.add("light_within_{}m".format(m))
    sign, sgap = _sign_ahead(scene, frame)
    for m in (10, 20, 40):
        if sgap is not None and sgap < m:
            on.add("sign_within_{}m".format(m))
    if sign is not None and sign.stopped_for:
        on.add("sign_served")
    i = scene.route_index
    j = _junction_ahead(scene, path)
    if path.is_junction[i]:
        on.add("in_junction")
    for m in (10, 30):
        if j is not None and j < m:
            on.add("junction_within_{}m".format(m))
    since = scene.history.since_junction_m
    if since is not None and 0.0 < since < 10.0 and not path.is_junction[i]:
        on.add("left_junction_10m")
    limit = schema.speed_limit_class(scene.speed_limit_kmh)
    on.add("limit=" + (limit if limit in ("50", "80") else "100"))
    c = _curve(path, i, 20.0)
    if c < -15.0:
        on.add("route_curves_left")
    if c > 15.0:
        on.add("route_curves_right")
    if raw["lateral_offset_m"] < -0.5:
        on.add("ego_left_of_route")
    if raw["lateral_offset_m"] > 0.5:
        on.add("ego_right_of_route")
    if raw["heading_error_deg"] < -5.0:
        on.add("ego_heading_left")
    if raw["heading_error_deg"] > 5.0:
        on.add("ego_heading_right")
    if ego.speed_mps < 0.1:
        on.add("ego_stopped")
    if scene.lane_width_m < 3.0:
        on.add("lane_narrow")
    for n in on:
        v[ATTRIBUTE_INDEX[n]] = 1.0
    return v


# ---- all arms for one tick --------------------------------------------------------
ARMS = ("nav_only", "named_pdm", "named_rules", "objects", "objects_pdm", "random", "attributes", "objects_pdm_internals")
RANDOM_SEEDS = (0, 1, 2)


def arm_layout(arm):
    """(column names, groups) of an arm's taxonomy part (the nav block is
    separate and always on). Groups are (name, [column, ...])."""
    if arm == "nav_only":
        return [], []
    if arm in ("named_pdm", "named_rules"):
        names = list(schema.SLOT_NAMES)
        groups, k = [], 0
        for c in schema.CONCEPTS:
            n = len(schema._slot_names(c))
            groups.append((c["name"], list(range(k, k + n))))
            k += n
        return names, groups
    if arm == "objects":
        return list(OBJECT_NAMES), list(OBJECT_GROUPS)
    if arm == "objects_pdm":
        n = len(OBJECT_NAMES)
        return list(OBJECT_NAMES) + PDM_CONCEPT_NAMES, list(OBJECT_GROUPS) + [
            ("pdm.bypass_required", [n]), ("pdm.junction_yield", [n + 1]),
            ("pdm.bypass_side", [n + 2, n + 3]), ("pdm.path_clear", [n + 4, n + 5])]
    if arm == "random":
        return ["rand{}".format(k) for k in range(RANDOM_DIM)], [("rand{}".format(k), [k]) for k in range(RANDOM_DIM)]
    if arm == "attributes":
        return list(ATTRIBUTE_NAMES), [(n, [k]) for k, n in enumerate(ATTRIBUTE_NAMES)]
    if arm == "objects_pdm_internals":
        n = len(OBJECT_NAMES)
        return list(OBJECT_NAMES) + PDM_INTERNAL_NAMES, list(OBJECT_GROUPS) + [(z, [n + k]) for k, z in enumerate(PDM_INTERNAL_NAMES)]
    raise ValueError(arm)


def tick_features(scene, path, commands, route_changes, raw, pdm):
    """Every arm's features for one tick, plus what the labels need.

    raw: extract.concepts_from_scene(scene, path). pdm: the tick's PDM-Lite
    row (pdm_label_agent.PDM_COLUMNS without the prefix).
    Returns {"nav", "named_pdm", "named_rules", "objects", "objects_pdm", "attributes", "objects_pdm_internals", "targets", "concepts_pdm", "concepts_rules",
    "notes_pdm", "notes_rules", "raw_rules"}; random is computed from objects per seed.
    """
    expert, targets, notes_pdm = labels.derive(raw, pdm)
    raw_pdm = dict(raw)
    raw_pdm.update(expert)
    concepts_pdm = schema.discretize(raw_pdm)
    # named_rules starts from the extractor's own values (plus derive's speed-limit fix
    # for old logs), never from PDM-Lite's 4 concepts
    raw_base = dict(raw)
    if "speed_limit_kmh" in expert:
        raw_base["speed_limit_kmh"] = expert["speed_limit_kmh"]
    route_lc = route_lane_change(scene, path, route_changes)
    raw_rules, notes_rules = fallback_raw(scene, path, raw_base, route_lc)
    concepts_rules = schema.discretize(raw_rules)
    b = object_features(scene, path, raw)
    return {
        "nav": nav_block(scene, path, commands, route_changes),
        "named_pdm": schema.encode(concepts_pdm), "named_rules": schema.encode(concepts_rules), "objects": b,
        "objects_pdm": b + pdm_concepts(concepts_pdm, notes_pdm), "attributes": attributes(scene, path, raw),
        "objects_pdm_internals": b + pdm_internals(pdm), "targets": targets,
        "concepts_pdm": concepts_pdm, "concepts_rules": concepts_rules, "notes_pdm": notes_pdm, "notes_rules": notes_rules, "raw_rules": raw_rules,
    }
