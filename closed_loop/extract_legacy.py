"""FROZEN copy of extract.py at commit adc6a77, before the stage-4 split.

Used only by pdm_label_agent.py, which runs it next to the split path
(perceive.py -> Scene -> extract.concepts_from_scene) on every tick of the M0
label rerun and records any difference (scene_check_<route>.json). Delete it,
and the check, once a rerun shows none. Do not edit it.

Original docstring:

Concept measurements from the CARLA API, for the smoke test.

These are approximate geometric rules, good enough to exercise the pipeline.
The real labels come from an instrumented PDM-Lite later. Everything here is
measured against the scenario's dense route, not the local planner's queue, so
the concepts don't depend on how the controller pops waypoints.

Held fixed in the smoke test (need PDM-Lite's decision logic):
lane_change_required, target_lane_free, bypass_required, and the
junction_yield value of binding_constraint. labels.py derives them from an
instrumented PDM-Lite run (pdm_label_agent.py), partly from the adjacent-lane
gaps measured here (adj_*), which nothing in the concept agent reads.

Known simplifications:
- every vehicle in the ego lane corridor is a lead_vehicle (parked or crossing
  ones included); bicycles count as vru; static props as static_obstacle
- a yellow light binds only if the ego can still stop comfortably before it
- stop points are lane-centre waypoints: for a light, where Bench2Drive's
  red-light test draws its line (light_stop_waypoints); for a stop sign, the
  lane waypoint at its trigger volume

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
import os

import numpy as np

import carla

from closed_loop.geometry import RoutePath, resolve_binding, wrap180

LOOKAHEAD_M = 60.0          # objects beyond this along the route are ignored
STOP_LINE_RANGE_M = 40.0    # lights and stop signs beyond this are ignored
JUNCTION_LOOKAHEAD_M = 30.0
JUNCTION_EXIT_M = 10.0
YELLOW_DECEL_MPS2 = 3.0     # a yellow binds only if stoppable at this decel
VRU_ENTRY_HORIZON_S = 2.0
STOPPED_MPS = 0.1           # ScenarioRunner's stop-sign speed threshold
ADJ_AHEAD_M = 30.0          # adjacent-lane window along the route, for
ADJ_BEHIND_M = 30.0         # target_lane_free (labels.py)
SPEED_LIMIT_SPACING_M = 5.0  # as PDM-Lite: look the limit up every 5 m of route
LEVEL_TOL_M = 4.0           # max height off the route's road surface. Walker
                            # origins sit ~1 m up; hidden actors are 50-500 m
                            # down; overpasses clear by more than 5 m

_LIGHT = {
    carla.TrafficLightState.Red: "red",
    carla.TrafficLightState.Yellow: "yellow",
    carla.TrafficLightState.Green: "green",
}


def _xy(loc):
    return np.array([loc.x, loc.y], dtype=float)


def speed_limit_file(map_name):
    """PDM-Lite's per-map limit file: $CL_SPEED_LIMITS_DIR, else team_code/speed_limits."""
    d = os.environ.get("CL_SPEED_LIMITS_DIR") or os.path.join(
        os.environ.get("LEADERBOARD_ROOT", ""), "team_code", "speed_limits")
    return os.path.join(d, "{}_speed_limits.npy".format(map_name.split("/")[-1]))


def route_speed_limits(route_xyz, S, locations, limits_kmh, spacing_m=SPEED_LIMIT_SPACING_M):
    """Speed limit (km/h) at each route point, the way PDM-Lite's planner computes it.

    PrivilegedRoutePlanner.compute_speed_limits: at every spacing_m of route,
    take the limit of the nearest point (3D) in the map's limit file, and
    carry it forward to the next lookup. So a car stopped just before a road
    boundary keeps the limit of the road it is on.
    """
    route_xyz = np.asarray(route_xyz, dtype=float)
    locations = np.asarray(locations, dtype=float)
    limits_kmh = np.asarray(limits_kmh, dtype=float)
    out = np.empty(len(route_xyz))
    current, last_bucket = None, None
    for i, (q, s) in enumerate(zip(route_xyz, S)):
        bucket = int(s // spacing_m)
        if bucket != last_bucket:
            current = float(limits_kmh[int(np.argmin(((locations - q) ** 2).sum(axis=1)))])
            last_bucket = bucket
        out[i] = current
    return out


def light_stop_waypoints(tl, cmap, step_m=0.5, max_steps=400):
    """A light's stop line, one waypoint per lane it controls.

    The same construction as ScenarioRunner's RunningRedLightTest
    (get_traffic_light_waypoints), which scores red-light infractions in
    Bench2Drive: sample the trigger volume across the road, take each lane's
    waypoint, and walk it forward until the next step would enter the junction.
    Falls back to CARLA's get_stop_waypoints() if that finds nothing.
    """
    tf = tl.get_transform()
    yaw = math.radians(tf.rotation.yaw)
    c = tf.transform(tl.trigger_volume.location)
    ext = tl.trigger_volume.extent
    lanes = []
    for x in np.arange(-0.9 * ext.x, 0.9 * ext.x, 1.0):  # 0.9: stay off the next lane
        wp = cmap.get_waypoint(carla.Location(x=c.x + x * math.cos(yaw),
                                              y=c.y + x * math.sin(yaw), z=c.z))
        if wp is None:
            continue
        if not lanes or (lanes[-1].road_id, lanes[-1].lane_id) != (wp.road_id, wp.lane_id):
            lanes.append(wp)
    out = []
    for wp in lanes:
        for _ in range(max_steps):
            if wp.is_junction:
                break
            nxt = wp.next(step_m)
            if not nxt or nxt[0].is_junction:
                break
            wp = nxt[0]
        out.append(wp)
    return out or list(tl.get_stop_waypoints())


class ConceptExtractor(object):

    def __init__(self, world, cmap, hero, route_waypoints, dt):
        """route_waypoints: the dense route as carla.Waypoint list."""
        self._world = world
        self._map = cmap
        self._hero = hero
        self._dt = dt
        self._half_len = hero.bounding_box.extent.x
        self.path = RoutePath(
            [(w.transform.location.x, w.transform.location.y) for w in route_waypoints],
            [w.transform.rotation.yaw for w in route_waypoints],
            [w.is_junction for w in route_waypoints],
            [w.transform.location.z for w in route_waypoints])

        # Static scene elements, read once.
        self._lights = []
        for tl in world.get_actors().filter("*traffic_light*"):
            wps = light_stop_waypoints(tl, cmap)
            if wps:
                self._lights.append((
                    tl,
                    np.array([(w.transform.location.x, w.transform.location.y) for w in wps],
                             dtype=float),
                    np.array([w.transform.location.z for w in wps], dtype=float)))
        self._stops = []
        for s in world.get_actors().filter("traffic.stop"):
            loc = s.get_transform().transform(s.trigger_volume.location)
            wp = cmap.get_waypoint(loc)
            self._stops.append((s.id, _xy(wp.transform.location), wp.transform.location.z))
        self._served_stops = set()
        self._since_junction_m = math.inf

        # Speed limits along the route, from PDM-Lite's map files; the ego's
        # get_speed_limit() only if the file is missing.
        self._limits, self.speed_limit_source = None, "ego"
        path_ = speed_limit_file(cmap.name) if hasattr(cmap, "name") else ""
        if path_ and os.path.exists(path_):
            data = np.load(path_, allow_pickle=True).item()
            xyz = np.column_stack([self.path.xy, self.path.z])
            self._limits = route_speed_limits(xyz, self.path.S, data["locations"],
                                              data["speed_limits"])
            self.speed_limit_source = "map"
        else:
            print("[ConceptExtractor] no speed-limit file at {!r}; using the ego's "
                  "get_speed_limit()".format(path_), flush=True)

    # ------------------------------------------------------------------
    def _rel(self, q, i0, i1, ego_along):
        lat, signed, along, u = self.path.project(q, i0, i1)
        return lat, signed, along - ego_along, u

    def _off_level(self, z, along, ego_along):
        """True if height z is off the route's road surface at `along` (relative)."""
        return abs(z - self.path.z_at(along + ego_along)) > LEVEL_TOL_M

    def _adjacent(self, a, loc, ib, i1, ego_along, lane_width, ego_speed, adj):
        """Nearest vehicle ahead of / behind the ego in each lane beside the route.

        Gaps are bumper to bumper along the route (0 when alongside); the
        closing speed is the vehicle behind's speed along the route minus the
        ego's. Updates adj in place.
        """
        lat, signed, along, u = self._rel(_xy(loc), ib, i1, ego_along)
        if not (0.5 * lane_width + 0.3 < lat <= 1.5 * lane_width + 0.5):
            return
        if not (-ADJ_BEHIND_M <= along <= ADJ_AHEAD_M) or self._off_level(loc.z, along, ego_along):
            return
        side = "right" if signed > 0 else "left"
        reach = self._half_len + a.bounding_box.extent.x
        if along >= 0.0:
            gap = max(0.0, along - reach)
            k = "adj_{}_ahead_m".format(side)
            if adj[k] is None or gap < adj[k]:
                adj[k] = gap
        if along <= 0.0 or along < reach:
            gap = max(0.0, -along - reach)
            k = "adj_{}_behind_m".format(side)
            if adj[k] is None or gap < adj[k]:
                v = a.get_velocity()
                adj[k] = gap
                adj["adj_{}_behind_closing_mps".format(side)] = v.x * u[0] + v.y * u[1] - ego_speed

    def measure(self, lane_width=None):
        hero = self._hero
        tf = hero.get_transform()
        ego = _xy(tf.location)
        vel = hero.get_velocity()
        speed = math.hypot(vel.x, vel.y)
        f = tf.get_forward_vector()
        fwd = np.array([f.x, f.y])
        fwd = fwd / (np.linalg.norm(fwd) or 1.0)
        acc = hero.get_acceleration()
        accel = acc.x * fwd[0] + acc.y * fwd[1]
        half_len = self._half_len

        path = self.path
        i = path.locate(ego)
        i0, i1 = path.window(LOOKAHEAD_M + 5.0)
        _, _, ego_along, _ = path.project(ego, i0, i1)
        if lane_width is None:
            lane_width = self._map.get_waypoint(tf.location).lane_width or 3.5

        # Lateral offset and heading error against the nearest route point.
        yaw_r = math.radians(path.yaw[i])
        right = np.array([-math.sin(yaw_r), math.cos(yaw_r)])
        lateral = float((ego - path.xy[i]) @ right)
        heading = wrap180(tf.rotation.yaw - path.yaw[i])

        ib = int(np.searchsorted(path.S, path.S[i] - ADJ_BEHIND_M - 5.0))
        adj = {"adj_{}_{}".format(side, k): None for side in ("left", "right")
               for k in ("ahead_m", "behind_m", "behind_closing_mps")}

        cands = []
        lead_gap, lead_closing = None, None
        vru = False
        actors = self._world.get_actors()

        def near(loc, r):
            return abs(loc.x - ego[0]) < r and abs(loc.y - ego[1]) < r

        for a in actors.filter("vehicle.*"):
            if a.id == hero.id:
                continue
            loc = a.get_location()
            if not near(loc, LOOKAHEAD_M + 10.0):
                continue
            self._adjacent(a, loc, ib, i1, ego_along, lane_width, speed, adj)
            lat, _, along, u = self._rel(_xy(loc), i0, i1, ego_along)
            if along <= 0.0 or along > LOOKAHEAD_M:
                continue
            if lat > 0.5 * lane_width + 0.3 or self._off_level(loc.z, along, ego_along):
                continue
            v = a.get_velocity()
            s_along = v.x * u[0] + v.y * u[1]
            gap = max(0.0, along - half_len - a.bounding_box.extent.x)
            if a.attributes.get("base_type") == "bicycle":
                cands.append(("vru", gap, s_along))
                vru = True
                continue
            cands.append(("lead_vehicle", gap, s_along))
            if lead_gap is None or gap < lead_gap:
                lead_gap, lead_closing = gap, speed - s_along

        corridor = 0.5 * lane_width + 1.0
        for w in actors.filter("walker.pedestrian.*"):
            loc = w.get_location()
            if not near(loc, LOOKAHEAD_M + 10.0):
                continue
            lat, signed, along, u = self._rel(_xy(loc), i0, i1, ego_along)
            if along <= 0.0 or along > LOOKAHEAD_M:
                continue
            if self._off_level(loc.z, along, ego_along):
                continue
            v = w.get_velocity()
            v_n = -v.x * u[1] + v.y * u[0]          # velocity along the left normal
            toward = -math.copysign(1.0, signed) * v_n
            inside = lat <= corridor
            entering = (not inside and lat < 6.0 and toward > 0.5
                        and (lat - corridor) / toward < VRU_ENTRY_HORIZON_S)
            if inside or entering:
                vru = True
                cands.append(("vru", max(0.0, along - half_len),
                              v.x * u[0] + v.y * u[1]))

        for p in actors.filter("static.prop.*"):
            loc = p.get_location()
            if not near(loc, LOOKAHEAD_M + 10.0):
                continue
            lat, _, along, _ = self._rel(_xy(loc), i0, i1, ego_along)
            if (0.0 < along <= LOOKAHEAD_M and lat <= 0.5 * lane_width + 0.5
                    and not self._off_level(loc.z, along, ego_along)):
                cands.append(("static_obstacle",
                              max(0.0, along - half_len - p.bounding_box.extent.x), 0.0))

        # Traffic light whose stop line is on the route ahead.
        light_state, light_gap = "none", None
        for tl, stops, stops_z in self._lights:
            if np.abs(stops - ego).max(axis=1).min() > STOP_LINE_RANGE_M + 10.0:
                continue
            state = _LIGHT.get(tl.get_state())
            if state is None:
                continue
            for q, qz in zip(stops, stops_z):
                lat, _, along, _ = self._rel(q, i0, i1, ego_along)
                gap = along - half_len
                if lat > 0.4 * lane_width or gap < -0.5 or gap >= STOP_LINE_RANGE_M:
                    continue
                if self._off_level(qz, along, ego_along):
                    continue
                gap = max(0.0, gap)
                if light_gap is None or gap < light_gap:
                    light_state, light_gap = state, gap
        if light_state == "red" or (
                light_state == "yellow"
                and light_gap >= speed ** 2 / (2.0 * YELLOW_DECEL_MPS2)):
            cands.append(("red_light", light_gap, 0.0))

        # Stop sign on the route ahead that the ego has not stopped for yet.
        stop_id, stop_gap = None, None
        for sid, q, qz in self._stops:
            if np.abs(q - ego).max() > STOP_LINE_RANGE_M + 10.0:
                continue
            lat, _, along, _ = self._rel(q, i0, i1, ego_along)
            gap = along - half_len
            if lat > 0.4 * lane_width or gap < -0.5 or gap >= STOP_LINE_RANGE_M:
                continue
            if self._off_level(qz, along, ego_along):
                continue
            if stop_gap is None or gap < stop_gap:
                stop_id, stop_gap = sid, max(0.0, gap)
        if stop_id is not None and stop_gap < 2.0 and speed < STOPPED_MPS:
            self._served_stops.add(stop_id)
        pending = stop_id is not None and stop_id not in self._served_stops
        if pending:
            cands.append(("stop_sign", stop_gap, 0.0))

        # Junction phase from the route's own waypoints.
        if path.is_junction[i]:
            phase = "inside"
            self._since_junction_m = 0.0
        else:
            self._since_junction_m += speed * self._dt
            ahead = (path.S > path.S[i]) & (path.S <= path.S[i] + JUNCTION_LOOKAHEAD_M)
            if path.is_junction[ahead].any():
                phase = "approaching"
            elif self._since_junction_m < JUNCTION_EXIT_M:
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
            "x": float(ego[0]), "y": float(ego[1]), "yaw_deg": tf.rotation.yaw,
            "ego_speed_mps": speed, "ego_accel_mps2": accel,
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
            "speed_limit_kmh": (float(self._limits[i]) if self._limits is not None
                                else hero.get_speed_limit()),
            "speed_limit_source": self.speed_limit_source,
            **adj,
            # fixed until PDM-Lite labels exist
            "lane_change_required": "none", "target_lane_free": None,
            "bypass_required": False,
        }
