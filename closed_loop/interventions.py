"""Concept edits and the schedule that applies them in closed loop.

An edit is a consistent set of concept values, not a single concept. Forcing
red_light without also setting the gap would give the head a combination it can
never see (a binding constraint with an n/a gap).

The schedule fires once: on the first tick that matches its trigger, it applies
the edit for duration_s, then switches off. Configs live in closed_loop/configs/.
"""

from closed_loop import schema


def _ttc(gap_m, ego_speed_mps):
    return gap_m / ego_speed_mps if ego_speed_mps > 0.1 else float("inf")


def edit_red_light(c, raw):
    """Turn the light ahead red. A no-op (None) if there is no light within 40 m."""
    if c["dist_to_stop_line"] is None:
        return None
    out = dict(c)
    out["light_state_ego_lane"] = "red"
    stop_bin = c["dist_to_stop_line"]  # same edges as gap bins 0-4
    if c["binding_constraint"] == "none" or c["gap_to_binding_object"] > stop_bin:
        out["binding_constraint"] = "red_light"
        out["gap_to_binding_object"] = stop_bin
        out["time_to_conflict"] = schema.bin_index(
            "time_to_conflict",
            _ttc(raw["dist_to_stop_line_m"], raw["ego_speed_mps"]))
    schema.validate(out)
    return out


EDITS = {"red_light": edit_red_light}


class OverrideSchedule(object):
    """cfg: {"edit": name, "duration_s": float, "trigger": {...}} or None.

    trigger keys (all optional, all must hold):
      light_state_ego_lane      required concept value
      max_dist_to_stop_line_m   raw stop-line distance at most this
      min_ego_speed_mps         ego moving at least this fast
      after_tick                not before this tick
    """

    def __init__(self, cfg, tick_hz=20.0):
        self.enabled = bool(cfg)
        self.start_tick = None
        self.done = False
        if not self.enabled:
            return
        self.name = cfg["edit"]
        self.edit = EDITS[self.name]
        self.trigger = cfg.get("trigger", {})
        self.duration_ticks = int(round(float(cfg.get("duration_s", 10.0)) * tick_hz))

    def _triggered(self, tick, c, raw):
        t = self.trigger
        if tick < t.get("after_tick", 0):
            return False
        if "light_state_ego_lane" in t and c["light_state_ego_lane"] != t["light_state_ego_lane"]:
            return False
        if "max_dist_to_stop_line_m" in t:
            d = raw.get("dist_to_stop_line_m")
            if d is None or d > t["max_dist_to_stop_line_m"]:
                return False
        if raw.get("ego_speed_mps", 0.0) < t.get("min_ego_speed_mps", 0.0):
            return False
        return True

    def apply(self, tick, c, raw):
        """Returns (concepts to feed the head, whether an edit was applied)."""
        if not self.enabled or self.done:
            return c, False
        if self.start_tick is None:
            if not self._triggered(tick, c, raw):
                return c, False
            self.start_tick = tick
        if tick - self.start_tick >= self.duration_ticks:
            self.done = True
            return c, False
        edited = self.edit(c, raw)
        if edited is None:
            return c, False
        return edited, True
