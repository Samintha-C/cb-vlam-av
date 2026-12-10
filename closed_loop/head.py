"""Hand-written speed head for the smoke test.

It reads only concept values (schema.py), never raw measurements, so anything
that stops the car has to pass through the bottleneck. The path is left to
BasicAgent's local planner following the route; the lane-change concepts are
held fixed in the smoke test, so nothing lateral reads concepts yet.

Rule:
- cruise at PDM-Lite's cruise speed for the speed-limit class: 0.72 x the
  limit, capped at 72 km/h (before 2026-12-09 the class was always "30" and
  the head cruised at 30 km/h; see schema.speed_limit_class)
- cap at JUNCTION_CAP_KMH when approaching or inside a junction
- if a constraint binds, cap at a stopping profile sqrt(2 a (d - m)), where d is
  the LOWER edge of the gap bin. Using the lower edge keeps the rule
  conservative and monotone by construction: one bin closer is never faster.
  With m = 1 m the speed is 0 only in the bottom bin (0-2 m), so the car creeps
  up and stops about 1 m short of the line. That also leaves the ego centre
  within ScenarioRunner's 4 m stop-sign check.
"""

import math

from closed_loop import schema

A_COMF_MPS2 = 3.0
STOP_MARGIN_M = 1.0
JUNCTION_CAP_KMH = 20.0
CRUISE_RATIO = 0.72          # PDM-Lite's ratio_target_speed_limit
CRUISE_CAP_KMH = 72.0
SPEED_CLASS_KMH = {k: min(CRUISE_RATIO * float(k), CRUISE_CAP_KMH)
                   for k in schema.spec("speed_limit_class")["values"]}
GAP_LOWER_EDGES_M = (0.0,) + tuple(schema.spec("gap_to_binding_object")["edges"])


def stop_profile_kmh(gap_bin):
    d = GAP_LOWER_EDGES_M[int(gap_bin)]
    return 3.6 * math.sqrt(2.0 * A_COMF_MPS2 * max(0.0, d - STOP_MARGIN_M))


def speed_head(c):
    """Concepts -> (target speed km/h, which rule set it)."""
    v = SPEED_CLASS_KMH[c["speed_limit_class"]]
    branch = "cruise"
    if c["junction_phase"] in ("approaching", "inside") and JUNCTION_CAP_KMH < v:
        v, branch = JUNCTION_CAP_KMH, "junction"
    if c["binding_constraint"] != "none":
        v_stop = stop_profile_kmh(c["gap_to_binding_object"])
        if v_stop < v:
            v, branch = v_stop, "constraint:" + c["binding_constraint"]
    return v, branch
