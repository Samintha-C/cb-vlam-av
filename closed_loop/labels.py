"""Expert labels for the learned concept head (stage 3), from PDM-Lite.

pdm_label_agent.py drives with PDM-Lite and logs, per tick, our extractor's raw
measurements next to PDM-Lite's own state. This module has the two halves of
turning that into training data:

- route_shift_m and lane_change_ahead: helpers the agent calls on PDM-Lite's
  planner arrays every tick (they need the arrays, which aren't logged).
- derive(raw, pdm): run offline on a logged tick. It fills the concepts the
  extractor can't measure (lane_change_required, target_lane_free,
  bypass_required, the junction_yield value of binding_constraint) and computes
  the head's two targets: a speed class and a lateral action. Derivations can
  change here without rerunning CARLA.

Concepts describe the situation, targets the action; the two must not be the
same fact twice. "A static obstacle blocks the lane" (bypass_required) plus
"the lane to pass in is free" (target_lane_free) is the situation; whether
PDM-Lite has shifted its route (lateral_action) is the action. On a two-way
road PDM-Lite waits behind the obstacle until the oncoming lane is clear, so
the head has a real decision to learn.

How PDM-Lite bypasses (autopilot.py, 2026-12-09 reading): within 50 m of a
route obstacle it shifts its route around it at once. On a one-way road it
then just drives the shifted route. On a two-way road it also checks the
oncoming lane (path_clear) and, while that is not clear, stops at the start of
the shift; the route is already shifted, so the decision is in the speed and in
not yet moving sideways. Hence the lateral target below: shift when the route
is shifted at the ego (committed), or when the ego is moving and the shift
starts within SHIFT_AHEAD_M and, on a two-way road, the path is clear.
Otherwise keep: a car waiting behind the obstacle is not shifting.

Once committed, the lane change is under way, so the bypass no longer asks for
one: lane_change_required drops to none (and target_lane_free to n/a) unless
the route itself has a lane change ahead. Measured against the original route
after the ego has moved over, the adjacent-lane gaps described the wrong lane
(2026-12-09 labels: "not free" on 242 committed ticks).

Speed limit: logs written before extract.py read PDM-Lite's map files carry
the ego's get_speed_limit(), stuck at 30. derive() replaces it with PDM-Lite's
own limit for the tick (logged as speed_limit_mps), which is what the fixed
extractor computes from the same files.

Known gaps, to look at once data exists:
- target_lane_free for a lane change on the route comes from our adjacent-lane
  gaps (extract.py adj_*), not from PDM-Lite, which never checks the target
  lane: it follows the route and brakes for forecast collisions. Oncoming
  traffic in the adjacent lane is not told apart from same-direction traffic.
- No concept explains YieldToEmergencyVehicle's shift or InvadingTurn's
  offset; those ticks get a lateral action the head can't attribute.
- junction_yield needs PDM-Lite's forecast-collision flag (vehicle_hazard),
  which also fires outside junctions; it is only taken inside or approaching one.
- On one-way roads PDM-Lite never checks the lane it moves into, so ticks with
  target_lane_free 0 still get shift_*; on two-way roads it waits. No concept
  says which kind of road it is, so the head sees both.
- All constants are first guesses; refit them on the collected data.
"""

import math

import numpy as np

from closed_loop import extract

# RoadOption values (agents.navigation.local_planner), passed in by the agent
LANE_CHANGE_LOOKAHEAD_M = 40.0     # lane_change_required: "soon"
LANE_CHANGE_NOW_M = 5.0            # lateral action change_*: within this
SHIFT_AHEAD_M = 10.0               # route-shift sample ahead of the ego
SHIFT_ACTIVE_M = 0.5               # |shift| above this is a shift action
MOVING_MPS = 1.0                   # a shift can start only if the ego is moving
BYPASS_RANGE_M = 50.0              # PDM-Lite processes route obstacles within 50 m
FREE_AHEAD_M = 5.0                 # target lane free: no vehicle this close ahead
FREE_BEHIND_M = 5.0                #   or behind,
FREE_BEHIND_HEADWAY_S = 2.0        #   or closing within this time

ROUTE_OBSTACLES = {
    "Accident", "ConstructionObstacle", "ParkedObstacle", "HazardAtSideLane",
    "AccidentTwoWays", "ConstructionObstacleTwoWays", "ParkedObstacleTwoWays",
    "VehicleOpensDoorTwoWays", "HazardAtSideLaneTwoWays",
}

# Target speed classes (km/h): class k covers [edges[k-1], edges[k]).
# Class 0 is "stop" (PDM-Lite brakes or targets under 1 km/h). PDM-Lite's
# cruise speeds are 0.72 x the limit, capped at 72 km/h: 21.6, 28.8, 43.2, 64.8.
SPEED_EDGES_KMH = [1.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0]
LATERAL_ACTIONS = ["keep", "change_left", "change_right", "shift_left", "shift_right"]


# ---- helpers on PDM-Lite's planner arrays (called live) --------------------
def route_shift_m(route, original, i, ahead_pts=0):
    """Signed lateral offset of PDM-Lite's current route from the original one.

    route, original: (N, >=2) arrays of route points (CARLA world x, y), as in
    PrivilegedRoutePlanner.route_points / original_route_points. Measured at
    index i + ahead_pts against the original route's direction there.
    Positive is to the driver's right, as lateral_offset_to_route.
    """
    n = len(original)
    if n < 2:
        return 0.0
    j = min(max(0, i + ahead_pts), n - 2)
    d = np.asarray(original[j + 1][:2], float) - np.asarray(original[j][:2], float)
    norm = math.hypot(d[0], d[1])
    if norm < 1e-9:
        return 0.0
    right = np.array([-d[1], d[0]]) / norm     # CARLA's y points right of +x
    shift = np.asarray(route[j][:2], float) - np.asarray(original[j][:2], float)
    return float(shift @ right)


def lane_change_ahead(commands, i, ahead_pts, left_value, right_value):
    """First lane-change command in commands[i : i + ahead_pts].

    Returns ("left" | "right" | "none", points ahead or None).
    """
    for k in range(max(0, i), min(len(commands), i + ahead_pts)):
        c = getattr(commands[k], "value", commands[k])
        if c == left_value:
            return "left", k - i
        if c == right_value:
            return "right", k - i
    return "none", None


# ---- offline derivation ----------------------------------------------------
def speed_class(kmh):
    return int(np.searchsorted(SPEED_EDGES_KMH, kmh, side="right"))


def _f(x):
    """Logged value -> float or None."""
    if x is None or x == "":
        return None
    return float(x)


def _true(x):
    return str(x) in ("1", "True", "true")


def _lane_free(raw, side):
    ahead = _f(raw.get("adj_{}_ahead_m".format(side)))
    behind = _f(raw.get("adj_{}_behind_m".format(side)))
    closing = _f(raw.get("adj_{}_behind_closing_mps".format(side))) or 0.0
    if ahead is not None and ahead < FREE_AHEAD_M:
        return False
    if behind is not None and (behind < FREE_BEHIND_M
                               or behind < closing * FREE_BEHIND_HEADWAY_S):
        return False
    return True


def _pass_side(scen_type, direction):
    """Side PDM-Lite passes a route obstacle on. direction is the obstacle's side."""
    if scen_type == "HazardAtSideLaneTwoWays":
        return "left"
    if direction in ("left", "right"):
        return "left" if direction == "right" else "right"
    return None


def derive(raw, pdm):
    """One logged tick -> (expert concept raw values, targets, notes).

    raw: the extractor's measurements (extract.concepts_from_scene).
    pdm: PDM-Lite's state for the tick, keys as pdm_label_agent.PDM_COLUMNS
         without the "pdm_" prefix (strings from the CSV are fine).

    The first dict updates raw before schema.discretize; targets has
    target_speed_kmh, speed_class and lateral_action; notes says where each
    expert value came from.
    """
    notes = {}
    scen = pdm.get("scen_type") or ""
    scen_dist = _f(pdm.get("scen_dist_m"))
    shift_now = _f(pdm.get("shift_now_m")) or 0.0
    shift_ahead = _f(pdm.get("shift_ahead_m")) or 0.0
    shift = shift_ahead if abs(shift_ahead) >= abs(shift_now) else shift_now
    shifted = abs(shift) > SHIFT_ACTIVE_M
    committed = abs(shift_now) > SHIFT_ACTIVE_M        # the route is shifted at the ego
    last_obstacle = pdm.get("last_obstacle") or ""
    ego_v = _f(raw.get("ego_speed_mps")) or 0.0
    pc = pdm.get("scen_path_clear")
    two_way_blocked = (scen.endswith("TwoWays") and pc not in (None, "")
                       and not _true(pc))

    # bypass_required: a route obstacle is close, or the route is shifted around one
    near_obstacle = scen in ROUTE_OBSTACLES and scen_dist is not None and scen_dist <= BYPASS_RANGE_M
    bypass = near_obstacle or (shifted and last_obstacle in ROUTE_OBSTACLES)

    # lane_change_required: from the route's own lane changes, else the pass side
    # A route shifted around an obstacle carries its own lane-change commands
    # (into the shift and back); those belong to the bypass, not the route.
    # Once committed, the bypass's lane change is under way: none.
    bypass_shift = bypass and shifted
    lc = pdm.get("lane_change_dir") or "none"
    lc_dist = _f(pdm.get("lane_change_dist_m"))
    if bypass_shift or (lc != "none" and (lc_dist is None or lc_dist > LANE_CHANGE_LOOKAHEAD_M)):
        lc = "none"
    notes["lane_change_required"] = "route" if lc != "none" else ""
    if lc == "none" and bypass and not committed:
        if shifted:
            lc = "right" if shift > 0 else "left"
        else:
            lc = _pass_side(scen, pdm.get("scen_direction")) or "none"
        notes["lane_change_required"] = "bypass" if lc != "none" else ""
    elif lc == "none" and bypass:
        notes["lane_change_required"] = "bypass_underway"

    # target_lane_free: PDM-Lite's own verdict where it has one (two-way
    # obstacles), else our adjacent-lane gaps
    free = None
    if lc != "none":
        if bypass and scen.endswith("TwoWays") and pc not in (None, ""):
            free = _true(pc)
            notes["target_lane_free"] = "pdm_path_clear"
        else:
            free = _lane_free(raw, lc)
            notes["target_lane_free"] = "adjacent_gaps"

    expert = {
        "lane_change_required": lc,
        "target_lane_free": free,
        "bypass_required": bool(bypass),
    }

    # junction_yield: PDM-Lite stopped for a forecast collision with a vehicle
    # at a junction. Not when the ego must stop for its light (red, or a
    # stoppable yellow): the light binds (as taxonomies.fallback_raw; label
    # audit, 2026-12-12)
    rtype = pdm.get("reduced_type") or ""
    if (str(pdm.get("vehicle_hazard")) in ("1", "True", "true")
            and rtype.startswith("vehicle.")
            and raw.get("junction_phase") in ("approaching", "inside")
            and not extract.light_binds(raw.get("light_state"), _f(raw.get("dist_to_stop_line_m")),
                                        _f(raw.get("ego_speed_mps")) or 0.0)):
        # PDM-Lite's distance is centre to centre; take off about two half-lengths
        d = _f(pdm.get("reduced_dist_m"))
        gap = max(0.0, d - 2.5) if d is not None else 0.0
        ego_v = _f(raw.get("ego_speed_mps")) or 0.0
        expert["binding_kind"] = "junction_yield"
        expert["binding_gap_m"] = gap
        # the crossing car's speed along the route is ~0: closing = ego speed
        expert["time_to_conflict_s"] = gap / ego_v if ego_v > 0.1 else float("inf")
        notes["binding_constraint"] = "pdm_vehicle_hazard"

    # speed limit from PDM-Lite's map files, for logs whose extractor didn't read them
    limit = _f(pdm.get("speed_limit_mps"))
    if raw.get("speed_limit_source") != "map" and limit is not None:
        expert["speed_limit_kmh"] = 3.6 * limit
        notes["speed_limit_class"] = "pdm_speed_limit"

    # targets
    brake = _true(pdm.get("brake"))
    v = 0.0 if brake else 3.6 * (_f(pdm.get("target_speed_mps")) or 0.0)
    starting = (abs(shift_ahead) > SHIFT_ACTIVE_M and ego_v > MOVING_MPS
                and not two_way_blocked)
    if committed:
        lateral = "shift_right" if shift_now > 0 else "shift_left"
    elif starting:
        lateral = "shift_right" if shift_ahead > 0 else "shift_left"
    elif bypass_shift:
        lateral = "keep"          # waiting behind the obstacle, or not moving yet
    else:
        lc_now = pdm.get("lane_change_dir") or "none"
        if lc_now != "none" and lc_dist is not None and lc_dist <= LANE_CHANGE_NOW_M:
            lateral = "change_" + lc_now
        else:
            lateral = "keep"
    targets = {"target_speed_kmh": v, "speed_class": speed_class(v),
               "lateral_action": lateral}
    return expert, targets, notes
