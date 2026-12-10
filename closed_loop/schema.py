"""Concept schema for the closed-loop (CARLA / Bench2Drive) bottleneck.

Fifteen concepts in four groups, encoded into N_SLOTS (= 53) activation slots:

- categorical -> one-hot
- binary      -> one slot
- ordinal     -> thermometer over the bins (len(edges) slots; slot j is on when
                 the bin index is above j, so moving one bin flips one slot)
- na=True     -> one extra "not applicable" slot. This replaces sentinel values,
                 which in CB-VLAM-AV made "no lane" (0.0) collide with
                 "centred in the lane" (0.0).

Fields of each entry
--------------------
name, desc
group         decision | geometry | projection | context. Lets a run train
              bottlenecks on one group at a time and compare them.
type          categorical | binary | ordinal
values        categorical only
edges, levels ordinal only: bin edges (np.searchsorted, side="right") and one
              label per bin, len(levels) == len(edges) + 1
na            True if the concept can be undefined (see applies_when)
applies_when  when the concept is defined; discretize() enforces it
source        where the label comes from once PDM-Lite is instrumented:
              sim_gt | map | expert | derived
time          instant | history | projected
smoke         computed | fixed: whether closed_loop/extract.py measures it in
              the smoke test, or holds it at none / n/a until PDM-Lite labels
              exist
edit_test     the intervention check the concept must pass

The head (head.py now, a learned head later) reads only these slots plus
INPUTS. AUX_TARGETS are trained but never fed to the head: "it braked because
target speed = low" would be circular.

Bin edges and class lists are first guesses; refit them to the distribution of
the collected data.
"""

import numpy as np

GROUPS = ("decision", "geometry", "projection", "context")

CONCEPTS = [
    # ---- decision: what a rule-based planner actually branches on ----------
    {"name": "binding_constraint", "group": "decision", "type": "categorical",
     "values": ["none", "lead_vehicle", "red_light", "stop_sign", "vru",
                "junction_yield", "static_obstacle"],
     "na": False, "source": "expert", "time": "instant", "smoke": "computed",
     "desc": "The constraint limiting speed now: the candidate whose stopping "
             "point is nearest along the route. junction_yield needs PDM-Lite "
             "and is never set in the smoke test.",
     "edit_test": "set red_light (with the stop-line gap) in a green scene -> "
                  "stops before the line"},
    {"name": "light_state_ego_lane", "group": "decision", "type": "categorical",
     "values": ["none", "green", "yellow", "red"],
     "na": False, "source": "sim_gt", "time": "instant", "smoke": "computed",
     "desc": "State of the traffic light whose stop line is on the route within "
             "40 m; none if there is no such light.",
     "edit_test": "set red approaching a green light -> stops"},
    {"name": "stop_sign_pending", "group": "decision", "type": "binary",
     "na": False, "source": "derived", "time": "history", "smoke": "computed",
     "desc": "A stop sign on the route within 40 m that the ego has not yet "
             "stopped for.",
     "edit_test": "set 1 on an empty road -> stops once, then continues"},
    {"name": "vru_in_conflict_zone", "group": "decision", "type": "binary",
     "na": False, "source": "sim_gt", "time": "instant", "smoke": "computed",
     "desc": "A pedestrian or cyclist in the route corridor ahead, or about to "
             "enter it within 2 s.",
     "edit_test": "set 1 -> slows or stops"},
    {"name": "lane_change_required", "group": "decision", "type": "categorical",
     "values": ["none", "left", "right"],
     "na": False, "source": "expert", "time": "instant", "smoke": "fixed",
     "desc": "The route requires leaving the current lane soon.",
     "edit_test": "set left on a multi-lane road -> changes lane left when the "
                  "target lane is free"},
    {"name": "target_lane_free", "group": "decision", "type": "binary",
     "na": True, "applies_when": "lane_change_required != none",
     "source": "sim_gt", "time": "instant", "smoke": "fixed",
     "desc": "The lane the ego must move into has a large enough gap.",
     "edit_test": "set 0 during a lane change -> waits or aborts"},
    {"name": "bypass_required", "group": "decision", "type": "binary",
     "na": False, "source": "expert", "time": "instant", "smoke": "fixed",
     "desc": "A static obstacle blocks the ego lane and must be passed.",
     "edit_test": "set 1 -> offsets around the obstacle"},

    # ---- geometry: ego-relative, log-binned ---------------------------------
    {"name": "gap_to_binding_object", "group": "geometry", "type": "ordinal",
     "edges": [2.0, 5.0, 10.0, 20.0, 40.0],
     "levels": ["0-2", "2-5", "5-10", "10-20", "20-40", ">40"],
     "na": True, "applies_when": "binding_constraint != none",
     "source": "sim_gt", "time": "instant", "smoke": "computed",
     "desc": "Distance (m) from the front bumper to the binding constraint's "
             "stopping point, within the 60 m lookahead.",
     "edit_test": "one bin closer -> lower target speed, monotonically"},
    {"name": "dist_to_stop_line", "group": "geometry", "type": "ordinal",
     "edges": [2.0, 5.0, 10.0, 20.0],
     "levels": ["0-2", "2-5", "5-10", "10-20", "20-40"],
     "na": True, "applies_when": "light_state_ego_lane != none",
     "source": "map", "time": "instant", "smoke": "computed",
     "desc": "Distance (m) from the front bumper to the stop line of the light "
             "in light_state_ego_lane. Its bins match the first five gap bins, "
             "so a red-light edit can copy it into gap_to_binding_object.",
     "edit_test": "one bin closer under red -> lower target speed"},
    {"name": "lateral_offset_to_route", "group": "geometry", "type": "ordinal",
     "edges": [-1.0, -0.3, 0.3, 1.0],
     "levels": ["<-1", "-1..-0.3", "+-0.3", "0.3..1", ">1"],
     "na": False, "source": "map", "time": "instant", "smoke": "computed",
     "desc": "Signed offset (m) of the ego from the route centreline; positive "
             "is to the right.",
     "edit_test": "shift one bin -> steers back toward the route"},
    {"name": "heading_error_to_route", "group": "geometry", "type": "ordinal",
     "edges": [-15.0, -5.0, 5.0, 15.0],
     "levels": ["<-15", "-15..-5", "+-5", "5..15", ">15"],
     "na": False, "source": "map", "time": "instant", "smoke": "computed",
     "desc": "Ego yaw minus route yaw (degrees), wrapped to [-180, 180).",
     "edit_test": "shift one bin -> steering correction changes sign"},

    # ---- projection: what is about to happen --------------------------------
    {"name": "lead_closing_rate", "group": "projection", "type": "ordinal",
     "edges": [-0.5, 0.5],
     "levels": ["opening", "steady", "closing"],
     "na": True, "applies_when": "a vehicle in the ego lane within 60 m ahead",
     "source": "sim_gt", "time": "history", "smoke": "computed",
     "desc": "Ego speed minus the lead vehicle's speed along the route (m/s).",
     "edit_test": "set closing -> lower target speed than steady"},
    {"name": "time_to_conflict", "group": "projection", "type": "ordinal",
     "edges": [1.0, 2.0, 4.0],
     "levels": ["<1", "1-2", "2-4", ">4"],
     "na": True, "applies_when": "binding_constraint != none",
     "source": "derived", "time": "projected", "smoke": "computed",
     "desc": "Gap to the binding constraint divided by the closing speed (s); "
             ">4 when not closing.",
     "edit_test": "one bin sooner -> brakes harder"},

    # ---- context: for splitting results; may or may not steer ---------------
    {"name": "junction_phase", "group": "context", "type": "categorical",
     "values": ["none", "approaching", "inside", "exiting"],
     "na": False, "source": "map", "time": "history", "smoke": "computed",
     "desc": "approaching = junction on the route within 30 m; exiting = "
             "within 10 m after leaving one.",
     "edit_test": "set approaching on a straight road -> slows to the junction cap"},
    {"name": "speed_limit_class", "group": "context", "type": "categorical",
     "values": ["50", "80", "100", "120"],
     "na": False, "source": "map", "time": "instant", "smoke": "computed",
     "desc": "Speed limit (km/h) from the per-map limit files PDM-Lite uses "
             "(perceive.route_speed_limits), bucketed at 65 / 90 / 110. "
             "Town01-05 and 10HD have 50, 80 and 100; Town12/13 add 120. "
             "Until 2026-12-09 this read the ego's get_speed_limit(), which "
             "stays at CARLA's default 30 until a sign is passed.",
     "edit_test": "one class up on an empty road -> cruises faster"},
]

# Measured, named inputs that go around the bottleneck on purpose. Ego speed
# and route command may feed the speed head; route geometry feeds only the path
# head. The smoke test's rule head reads none of them.
INPUTS = ["route_command", "target_point_ego", "ego_speed", "ego_accel"]

# Trained as auxiliary targets, never fed to the head.
AUX_TARGETS = ["target_speed_class"]

_BY_NAME = {c["name"]: c for c in CONCEPTS}
NAMES = [c["name"] for c in CONCEPTS]


def spec(name):
    return _BY_NAME[name]


def _slot_names(c):
    name = c["name"]
    if c["type"] == "categorical":
        out = ["{}={}".format(name, v) for v in c["values"]]
    elif c["type"] == "binary":
        out = [name]
    else:
        out = ["{}>={:g}".format(name, e) for e in c["edges"]]
    if c["na"]:
        out.append(name + ":na")
    return out


SLOT_NAMES = [s for c in CONCEPTS for s in _slot_names(c)]
N_SLOTS = len(SLOT_NAMES)

_OFFSETS = {}
_o = 0
for _c in CONCEPTS:
    _OFFSETS[_c["name"]] = _o
    _o += len(_slot_names(_c))
del _o, _c


def bin_index(name, x):
    """Bin of a raw value for an ordinal concept (None stays None)."""
    if x is None:
        return None
    return int(np.searchsorted(spec(name)["edges"], x, side="right"))


def speed_limit_class(kmh):
    if kmh <= 65.0:
        return "50"
    if kmh <= 90.0:
        return "80"
    if kmh <= 110.0:
        return "100"
    return "120"


def discretize(raw):
    """Map raw measurements (extract.py) to concept values.

    Values: categorical -> str, binary -> bool, ordinal -> int bin index,
    and None for "not applicable" where the concept allows it.
    """
    binding = raw["binding_kind"]
    light = raw["light_state"]
    stop_d = raw.get("dist_to_stop_line_m")
    if light == "none" or stop_d is None or stop_d >= 40.0:
        light, stop_d = "none", None
    lane_change = raw.get("lane_change_required", "none")

    c = {
        "binding_constraint": binding,
        "light_state_ego_lane": light,
        "stop_sign_pending": bool(raw["stop_sign_pending"]),
        "vru_in_conflict_zone": bool(raw["vru_in_conflict_zone"]),
        "lane_change_required": lane_change,
        "target_lane_free": (None if lane_change == "none"
                             else bool(raw.get("target_lane_free"))),
        "bypass_required": bool(raw.get("bypass_required", False)),
        "gap_to_binding_object": (None if binding == "none" else
                                  bin_index("gap_to_binding_object",
                                            raw["binding_gap_m"])),
        "dist_to_stop_line": bin_index("dist_to_stop_line", stop_d),
        "lateral_offset_to_route": bin_index("lateral_offset_to_route",
                                             raw["lateral_offset_m"]),
        "heading_error_to_route": bin_index("heading_error_to_route",
                                            raw["heading_error_deg"]),
        "lead_closing_rate": bin_index("lead_closing_rate",
                                       raw.get("lead_closing_mps")),
        "time_to_conflict": (None if binding == "none" else
                             bin_index("time_to_conflict",
                                       raw["time_to_conflict_s"])),
        "junction_phase": raw["junction_phase"],
        "speed_limit_class": speed_limit_class(raw["speed_limit_kmh"]),
    }
    validate(c)
    return c


def validate(concepts):
    if set(concepts) != set(NAMES):
        missing = set(NAMES) - set(concepts)
        extra = set(concepts) - set(NAMES)
        raise ValueError("concept keys differ: missing {} extra {}".format(
            sorted(missing), sorted(extra)))
    for c in CONCEPTS:
        v = concepts[c["name"]]
        if v is None:
            if not c["na"]:
                raise ValueError("{} cannot be n/a".format(c["name"]))
            continue
        if c["type"] == "categorical" and v not in c["values"]:
            raise ValueError("{}={!r} not in {}".format(c["name"], v, c["values"]))
        if c["type"] == "binary" and not isinstance(v, (bool, np.bool_)):
            raise ValueError("{} must be bool, got {!r}".format(c["name"], v))
        if c["type"] == "ordinal" and not (0 <= int(v) <= len(c["edges"])):
            raise ValueError("{} bin {} out of range".format(c["name"], v))
    for name in NAMES:
        aw = spec(name).get("applies_when", "")
        if aw.startswith("binding_constraint != none"):
            if (concepts[name] is None) != (concepts["binding_constraint"] == "none"):
                raise ValueError("{} must be n/a exactly when binding is none".format(name))
        if aw.startswith("light_state_ego_lane != none"):
            if (concepts[name] is None) != (concepts["light_state_ego_lane"] == "none"):
                raise ValueError("{} must be n/a exactly when there is no light".format(name))
        if aw.startswith("lane_change_required != none"):
            if (concepts[name] is None) != (concepts["lane_change_required"] == "none"):
                raise ValueError("{} must be n/a exactly when no lane change".format(name))


def encode(concepts):
    """Concept values -> float32 vector of N_SLOTS."""
    validate(concepts)
    x = np.zeros(N_SLOTS, dtype=np.float32)
    for c in CONCEPTS:
        o = _OFFSETS[c["name"]]
        v = concepts[c["name"]]
        width = len(_slot_names(c))
        if v is None:
            x[o + width - 1] = 1.0
        elif c["type"] == "categorical":
            x[o + c["values"].index(v)] = 1.0
        elif c["type"] == "binary":
            x[o] = 1.0 if v else 0.0
        else:
            x[o:o + int(v)] = 1.0
    return x


def decode(x):
    """Inverse of encode: float vector of N_SLOTS -> concept values.

    Categorical takes the largest slot, binary thresholds at 0.5, ordinal
    counts the thermometer's lit slots, and a lit n/a slot gives None.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (N_SLOTS,):
        raise ValueError("expected {} slots, got {}".format(N_SLOTS, x.shape))
    out = {}
    for c in CONCEPTS:
        o = _OFFSETS[c["name"]]
        width = len(_slot_names(c))
        if c["na"] and x[o + width - 1] > 0.5:
            out[c["name"]] = None
        elif c["type"] == "categorical":
            out[c["name"]] = c["values"][int(np.argmax(x[o:o + len(c["values"])]))]
        elif c["type"] == "binary":
            out[c["name"]] = bool(x[o] > 0.5)
        else:
            out[c["name"]] = int((x[o:o + len(c["edges"])] > 0.5).sum())
    return out


def labels(concepts):
    """Human-readable value per concept, for logs."""
    out = {}
    for c in CONCEPTS:
        v = concepts[c["name"]]
        if v is None:
            out[c["name"]] = "n/a"
        elif c["type"] == "ordinal":
            out[c["name"]] = c["levels"][int(v)]
        elif c["type"] == "binary":
            out[c["name"]] = "1" if v else "0"
        else:
            out[c["name"]] = v
    return out
