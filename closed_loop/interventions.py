"""Concept edits and the schedule that applies them in closed loop.

An edit is a consistent set of concept values, not a single concept. Forcing
red_light without also setting the gap would give the head a combination it can
never see (a binding constraint with an n/a gap).

Edits
-----
red_light        turn the light ahead red. Tests holding at a real green light.
phantom_obstacle a static obstacle placed `distance_m` ahead along the route when
                 the edit fires; its gap shrinks as the ego advances. Works on any
                 route, so it tests braking from speed wherever the road is free.

Each edit is f(concepts, raw, state, params) -> (edited concepts or None, gap_m).
`state` is a dict that lives for one activation (filled on the first call);
`gap_m` is the distance the edit is about (stop line or phantom), logged per tick
so the summary can check where the car stopped.

The schedule fires once: on the first tick that matches its trigger, it applies
the edit for duration_s, then switches off. Configs live in closed_loop/configs/.
"""

from closed_loop import schema


def _ttc(gap_m, ego_speed_mps):
    return gap_m / ego_speed_mps if ego_speed_mps > 0.1 else float("inf")


def _bind(c, kind, gap_m, ego_speed_mps):
    """Make `kind` the binding constraint at gap_m if it is nearer than the current one."""
    out = dict(c)
    gap_bin = schema.bin_index("gap_to_binding_object", max(0.0, gap_m))
    if c["binding_constraint"] == "none" or c["gap_to_binding_object"] > gap_bin:
        out["binding_constraint"] = kind
        out["gap_to_binding_object"] = gap_bin
        out["time_to_conflict"] = schema.bin_index(
            "time_to_conflict", _ttc(max(0.0, gap_m), ego_speed_mps))
    return out


def edit_red_light(c, raw, state, params):
    """No-op (None) if there is no light within 40 m."""
    if c["dist_to_stop_line"] is None:
        return None, None
    out = _bind(c, "red_light", raw["dist_to_stop_line_m"], raw["ego_speed_mps"])
    out["light_state_ego_lane"] = "red"
    schema.validate(out)
    return out, raw["dist_to_stop_line_m"]


def edit_phantom_obstacle(c, raw, state, params):
    """Gap = distance_m minus how far the ego has advanced since the edit fired."""
    if "progress0" not in state:
        state["progress0"] = raw["route_progress_m"]
    gap = float(params.get("distance_m", 15.0)) - (raw["route_progress_m"] - state["progress0"])
    out = _bind(c, "static_obstacle", gap, raw["ego_speed_mps"])
    schema.validate(out)
    return out, gap


EDITS = {"red_light": edit_red_light, "phantom_obstacle": edit_phantom_obstacle}


def _matches(value, wanted):
    return value in wanted if isinstance(wanted, (list, tuple)) else value == wanted


class OverrideSchedule(object):
    """cfg: {"edit": name, "duration_s": float, "params": {...}, "trigger": {...}}, or None.

    trigger keys (all optional, all must hold):
      concepts                  {concept name: value or list of values}
      min_ego_speed_mps         ego at least this fast
      min_dist_to_stop_line_m / max_dist_to_stop_line_m
                                raw stop-line distance in this range (needs a light)
      min_binding_gap_m         nothing real binding nearer than this (or nothing binding)
      min_route_remaining_m     at least this much route left
      after_tick                not before this tick
    """

    def __init__(self, cfg, tick_hz=20.0):
        self.enabled = bool(cfg)
        self.start_tick = None
        self.done = False
        self.state = {}
        self.last_gap_m = None
        if not self.enabled:
            return
        self.name = cfg["edit"]
        self.edit = EDITS[self.name]
        self.params = cfg.get("params", {})
        self.trigger = cfg.get("trigger", {})
        self.duration_ticks = int(round(float(cfg.get("duration_s", 10.0)) * tick_hz))

    def _triggered(self, tick, c, raw):
        t = self.trigger
        if tick < t.get("after_tick", 0):
            return False
        for name, wanted in t.get("concepts", {}).items():
            if not _matches(c[name], wanted):
                return False
        if raw.get("ego_speed_mps", 0.0) < t.get("min_ego_speed_mps", 0.0):
            return False
        if "min_dist_to_stop_line_m" in t or "max_dist_to_stop_line_m" in t:
            d = raw.get("dist_to_stop_line_m")
            if d is None or not (t.get("min_dist_to_stop_line_m", 0.0) <= d
                                 <= t.get("max_dist_to_stop_line_m", float("inf"))):
                return False
        if "min_binding_gap_m" in t:
            g = raw.get("binding_gap_m")
            if g is not None and g < t["min_binding_gap_m"]:
                return False
        if "min_route_remaining_m" in t:
            left = raw.get("route_length_m", 0.0) - raw.get("route_progress_m", 0.0)
            if left < t["min_route_remaining_m"]:
                return False
        return True

    def apply(self, tick, c, raw):
        """Returns (concepts to feed the head, whether an edit was applied)."""
        self.last_gap_m = None
        if not self.enabled or self.done:
            return c, False
        if self.start_tick is None:
            if not self._triggered(tick, c, raw):
                return c, False
            self.start_tick = tick
        if tick - self.start_tick >= self.duration_ticks:
            self.done = True
            return c, False
        edited, gap = self.edit(c, raw, self.state, self.params)
        if edited is None:
            return c, False
        self.last_gap_m = gap
        return edited, True
