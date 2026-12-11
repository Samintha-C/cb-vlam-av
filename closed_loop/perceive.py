"""Rung R1 of the extraction ladder: a Scene from CARLA's ground truth.

TruthPerceiver reads the simulator once per tick and writes down a Scene
(scene.py): the ego's state, every vehicle, pedestrian and static prop within
SCENE_RANGE_M of it (in x and in y), the traffic lights and stop signs within
that range, map facts at the ego, and the ego's history. It decides nothing;
the taxonomies (extract.concepts_from_scene for the 15 concepts) do.

History is the only state a perceiver keeps, and a real car keeps it too, from
its own odometry:
- the ego's recent poses and speeds (scene.History.samples);
- the distance driven since the route last left a junction;
- which stop signs the ego has already stopped for. "Stopped for" uses the
  same rule the old extractor did: the nearest stop sign ahead on the route is
  within STOP_SIGN_SERVED_M and the ego is below STOPPED_MPS. It needs the
  route geometry, so it calls extract.stop_sign_ahead.

Later rungs (visible truth, noisy, learned perception) are other perceivers
that produce the same Scene.

Everything here was moved out of extract.py's old ConceptExtractor without
changing what it reads or computes (checked on every tick of the Scene-log
rerun; the old code is in git at ed8d1f6).
"""

import collections
import math
import os

import numpy as np

import carla

from closed_loop import extract
from closed_loop.scene import Ego, History, Light, Obj, Route, Scene, StopSign, role_of

SCENE_RANGE_M = 80.0         # actors, lights and signs within this in x and in y
                             # (extract.py looks at most 70 m out the same way)
HISTORY_S = 3.0
HISTORY_STEP_S = 0.2
SPEED_LIMIT_SPACING_M = 5.0  # as PDM-Lite: look the limit up every 5 m of route
ACTOR_FILTERS = ("vehicle.*", "walker.pedestrian.*", "static.prop.*")

_LIGHT = {
    carla.TrafficLightState.Red: "red",
    carla.TrafficLightState.Yellow: "yellow",
    carla.TrafficLightState.Green: "green",
}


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


def _lane_ids(wp):
    """[road_id, lane_id] of a waypoint, or None (stand-in maps in the tests lack them)."""
    if wp is None or getattr(wp, "road_id", None) is None:
        return None
    return [int(wp.road_id), int(wp.lane_id)]


def _lane_fields(wp, loc=None):
    """road_id, lane_id, in_junction (and lane_dist_m if loc is given) of a waypoint."""
    ids = _lane_ids(wp)
    if ids is None:
        return {}
    out = {"road_id": ids[0], "lane_id": ids[1], "in_junction": bool(wp.is_junction)}
    if loc is not None:
        c = wp.transform.location
        out["lane_dist_m"] = math.sqrt((loc.x - c.x) ** 2 + (loc.y - c.y) ** 2
                                       + (loc.z - c.z) ** 2)
    return out


def _f(v):
    return float(v)


class TruthPerceiver(object):

    def __init__(self, world, cmap, hero, route_waypoints, dt, commands=None):
        """route_waypoints: the dense route as carla.Waypoint list.
        commands: the route's RoadOption per point (navigation), if known."""
        self._world = world
        self._map = cmap
        self._hero = hero
        self._dt = dt
        self.route = Route(
            xy=[[_f(w.transform.location.x), _f(w.transform.location.y)] for w in route_waypoints],
            z=[_f(w.transform.location.z) for w in route_waypoints],
            yaw_deg=[_f(w.transform.rotation.yaw) for w in route_waypoints],
            is_junction=[bool(w.is_junction) for w in route_waypoints],
            commands=(None if commands is None
                      else [getattr(c, "name", str(c)) for c in commands]),
            lanes=[_lane_ids(w) or [None, None] for w in route_waypoints],
            map_name=str(getattr(cmap, "name", "")))
        self.path = self.route.path()

        # Static scene elements, read once: each light's stop points, each
        # stop sign's stop point.
        self._lights = []
        for tl in world.get_actors().filter("*traffic_light*"):
            wps = light_stop_waypoints(tl, cmap)
            if wps:
                pts = [[_f(w.transform.location.x), _f(w.transform.location.y),
                        _f(w.transform.location.z)] + (_lane_ids(w) or [None, None])
                       for w in wps]
                self._lights.append((tl, pts, np.array([p[:2] for p in pts], dtype=float)))
        self._stops = []
        for s in world.get_actors().filter("traffic.stop"):
            loc = s.get_transform().transform(s.trigger_volume.location)
            wp = cmap.get_waypoint(loc)
            loc = wp.transform.location
            self._stops.append((int(s.id), _f(loc.x), _f(loc.y), _f(loc.z)))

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
            print("[TruthPerceiver] no speed-limit file at {!r}; using the ego's "
                  "get_speed_limit()".format(path_), flush=True)

        # History.
        self._served_stops = set()
        self._since_junction_m = None
        self._step = max(1, int(round(HISTORY_STEP_S / dt)))
        n_samples = int(round(HISTORY_S / HISTORY_STEP_S))
        self._trail = collections.deque(maxlen=n_samples * self._step + 1)

    # ------------------------------------------------------------------
    def _objects(self, ex, ey):
        out = []
        actors = self._world.get_actors()
        for pattern in ACTOR_FILTERS:
            for a in actors.filter(pattern):
                if a.id == self._hero.id:
                    continue
                loc = a.get_location()
                if not (abs(loc.x - ex) < SCENE_RANGE_M and abs(loc.y - ey) < SCENE_RANGE_M):
                    continue
                v = a.get_velocity()
                w = a.get_angular_velocity()
                acc = a.get_acceleration()
                bb = a.bounding_box.extent
                attrs = getattr(a, "attributes", {}) or {}
                role = role_of(a.type_id, attrs.get("base_type", ""),
                               attrs.get("special_type", ""))
                control = None
                if pattern == "vehicle.*":
                    c = a.get_control()
                    control = [_f(c.steer), _f(c.throttle), _f(c.brake)]
                out.append(Obj(
                    id=int(a.id), type_id=a.type_id, role=role,
                    x=_f(loc.x), y=_f(loc.y), z=_f(loc.z),
                    yaw_deg=_f(a.get_transform().rotation.yaw),
                    vx=_f(v.x), vy=_f(v.y),
                    half_length_m=_f(bb.x), half_width_m=_f(bb.y), half_height_m=_f(bb.z),
                    yaw_rate_dps=_f(w.z), ax=_f(acc.x), ay=_f(acc.y), control=control,
                    **_lane_fields(self._map.get_waypoint(loc), loc)))
        return out

    def perceive(self, tick=0, time_s=None):
        hero = self._hero
        tf = hero.get_transform()
        e = np.array([tf.location.x, tf.location.y], dtype=float)
        vel = hero.get_velocity()
        speed = math.hypot(vel.x, vel.y)
        f = tf.get_forward_vector()
        fwd = np.array([f.x, f.y])
        fwd = fwd / (np.linalg.norm(fwd) or 1.0)
        acc = hero.get_acceleration()
        accel = acc.x * fwd[0] + acc.y * fwd[1]
        bb = hero.bounding_box.extent

        path = self.path
        i = path.locate(e)
        ego_wp = self._map.get_waypoint(tf.location)
        lane_width = ego_wp.lane_width or 3.5
        lane = _lane_fields(ego_wp)
        lane.pop("lane_dist_m", None)
        ego = Ego(x=_f(e[0]), y=_f(e[1]), z=_f(tf.location.z), yaw_deg=_f(tf.rotation.yaw),
                  speed_mps=_f(speed), accel_mps2=_f(accel), vx=_f(vel.x), vy=_f(vel.y),
                  half_length_m=_f(bb.x), half_width_m=_f(bb.y), **lane)

        lights = []
        for tl, pts, xy in self._lights:
            if np.abs(xy - e).max(axis=1).min() >= SCENE_RANGE_M:
                continue
            loc = tl.get_location()
            lights.append(Light(id=int(tl.id), state=_LIGHT.get(tl.get_state(), "off"),
                                x=_f(loc.x), y=_f(loc.y), z=_f(loc.z),
                                stop_points=[list(p) for p in pts]))
        signs = [StopSign(id=sid, x=x, y=y, z=z) for sid, x, y, z in self._stops
                 if max(abs(x - e[0]), abs(y - e[1])) < SCENE_RANGE_M]

        # History, updated before the Scene is taken, as the old extractor did.
        frame = extract.RouteFrame(path, i, e)
        sign, gap = extract.stop_sign_ahead(frame, signs, e, lane_width, ego.half_length_m)
        if sign is not None and gap < extract.STOP_SIGN_SERVED_M and speed < extract.STOPPED_MPS:
            self._served_stops.add(sign.id)
        for s in signs:
            s.stopped_for = s.id in self._served_stops
        if path.is_junction[i]:
            self._since_junction_m = 0.0
        elif self._since_junction_m is not None:
            self._since_junction_m += speed * self._dt
        samples = []
        n = len(self._trail)
        for k in range(1, (self._trail.maxlen - 1) // self._step + 1):
            j = n - k * self._step
            if j < 0:
                break
            x, y, yaw, v = self._trail[j]
            samples.append([k * self._step * self._dt, x, y, yaw, v])
        self._trail.append((ego.x, ego.y, ego.yaw_deg, ego.speed_mps))

        speed_limit = (float(self._limits[i]) if self._limits is not None
                       else _f(hero.get_speed_limit()))
        return Scene(
            tick=int(tick), time_s=None if time_s is None else _f(time_s), route_index=int(i),
            ego=ego, lane_width_m=_f(lane_width),
            speed_limit_kmh=speed_limit, speed_limit_source=self.speed_limit_source,
            objects=self._objects(e[0], e[1]), lights=lights, stop_signs=signs,
            history=History(samples=samples, since_junction_m=self._since_junction_m))
