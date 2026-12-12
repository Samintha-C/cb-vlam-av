"""The Scene: what the car knows about one tick, at the level of objects.

Stage 4 (STAGE4_DESIGN.md, section 2) splits concept extraction in two:

    CARLA world --perceive.py--> Scene --taxonomy--> features --head--> decision

A Scene records the ego's own state and recent history, the objects around it,
traffic lights and stop signs, and a few map facts. It records facts, not
decisions: which object binds, what counts as "in the lane" or "pending" is
left to the taxonomies. extract.concepts_from_scene (the 15 concepts) is the
first taxonomy; the object features, attribute bank and random control of the taxonomy experiment
come next. Taxonomies read a Scene and the route, never the CARLA world, so:
- the same code runs live in an agent and offline on logged Scenes;
- a world edit (a red light at the line, a pedestrian on the crossing path) is
  an edit of a Scene, after which every taxonomy is recomputed.

The route is fixed for a whole run, so a log stores it once (Route, the first
line) and each Scene stores only the ego's index on it.

Which source each field needs, for the realism ladder (section 6): ego state,
speed and history come from the vehicle bus and odometry; objects, lights and
signs from perception (here: simulator truth within perceive.SCENE_RANGE_M);
the fields marked "HD map" need one. Fields marked "SIM ONLY" no car could
have; they are logged so PDM-Lite's own rules can be reimplemented on the
Scene (arm A0s). Rung R1 logs everything; a taxonomy for a tier must use only
the fields that tier allows.

Coordinates are CARLA world coordinates: metres, yaw in degrees. CARLA is
left-handed, so seen from above +y is 90 degrees clockwise from +x.

No CARLA import here: offline code reads logs with this module alone.
"""

import json
from dataclasses import asdict, dataclass, field
from typing import List, Optional

from closed_loop.geometry import RoutePath

SCENE_VERSION = 1

# What a detector would call an actor. The 15 concepts treat the three vehicle
# roles alike; the role table is where open-vocabulary detection plugs in
# later (an unknown obstacle, a stroller, an animal).
ROLES = ("vehicle", "emergency_vehicle", "cyclist", "pedestrian", "static_obstacle")
VEHICLE_ROLES = ("vehicle", "emergency_vehicle", "cyclist")


def role_of(type_id, base_type="", special_type=""):
    """Role of a CARLA actor from its blueprint id and attributes.

    base_type and special_type are CARLA 0.9.14+ blueprint attributes
    ("bicycle", "motorcycle", ...; "emergency", "taxi", ...). Motorcycles stay
    vehicles, as extract.py has always treated them.
    """
    if type_id.startswith("walker."):
        return "pedestrian"
    if type_id.startswith("static."):
        return "static_obstacle"
    if type_id.startswith("vehicle."):
        if base_type == "bicycle":
            return "cyclist"
        if special_type == "emergency":
            return "emergency_vehicle"
        return "vehicle"
    return "unknown"


@dataclass
class Ego:
    x: float
    y: float
    z: float
    yaw_deg: float
    speed_mps: float          # speedometer: horizontal speed
    accel_mps2: float         # IMU: acceleration along the heading
    vx: float
    vy: float
    half_length_m: float      # bounding-box half extents
    half_width_m: float
    road_id: Optional[int] = None     # HD map: the ego's lane
    lane_id: Optional[int] = None
    in_junction: Optional[bool] = None


@dataclass
class Obj:
    """A vehicle, pedestrian or static prop."""
    id: int
    type_id: str              # CARLA blueprint, kept for tracing; taxonomies use role
    role: str                 # see ROLES
    x: float
    y: float
    z: float                  # actor origin: walkers ~1 m up, props and vehicles at the road
    yaw_deg: float
    vx: float
    vy: float
    half_length_m: float
    half_width_m: float
    half_height_m: float
    yaw_rate_dps: float = 0.0     # tracking: turn rate, degrees per second
    ax: float = 0.0               # tracking: acceleration
    ay: float = 0.0
    # HD map: the nearest driving lane, how far the actor is from its centre
    # line (m), and whether that lane point is in a junction
    road_id: Optional[int] = None
    lane_id: Optional[int] = None
    lane_dist_m: Optional[float] = None
    in_junction: Optional[bool] = None
    # SIM ONLY, vehicles: [steer, throttle, brake]. PDM-Lite's collision
    # forecast rolls other vehicles forward with these (kinematic bicycle model)
    control: Optional[list] = None


@dataclass
class Light:
    id: int
    state: str                # "red", "yellow", "green" or "off"
    x: float                  # the light actor (its pole)
    y: float
    z: float
    stop_points: list = field(default_factory=list)
    # HD map: [[x, y, z, road_id, lane_id], ...], one stop point per lane the
    # light controls, where Bench2Drive's red-light test draws its line


@dataclass
class StopSign:
    id: int
    x: float                  # HD map: the stop point, the lane waypoint at the
    y: float                  # sign's trigger volume
    z: float
    stopped_for: bool = False  # ego history: the ego has already stopped for it


@dataclass
class History:
    """What a car keeps from its own odometry."""
    samples: list = field(default_factory=list)
    # [[age_s, x, y, yaw_deg, speed_mps], ...], every HISTORY_STEP_S back to
    # HISTORY_S (perceive.py), newest first; fewer at the start of a run
    since_junction_m: Optional[float] = None
    # distance driven since the ego's route point was last in a junction;
    # None if it has not been in one this run


@dataclass
class Scene:
    tick: int
    time_s: Optional[float]
    route_index: int          # the route point nearest the ego (RoutePath.locate)
    ego: Ego
    lane_width_m: float       # HD map: width of the ego's lane
    speed_limit_kmh: float    # map: limit at route_index
    speed_limit_source: str   # "map" (PDM-Lite's per-map file) or "ego" (CARLA's get_speed_limit)
    objects: List[Obj] = field(default_factory=list)
    # vehicles first, then pedestrians, then props, each in CARLA's actor order;
    # extract.py breaks ties between equal gaps by this order
    lights: List[Light] = field(default_factory=list)
    stop_signs: List[StopSign] = field(default_factory=list)
    history: History = field(default_factory=History)
    version: int = SCENE_VERSION
    visible: Optional[dict] = None
    # rendered sensors, camera label run only (rule 1, predictor_data.py):
    # {"camera": [[actor id, pixels], ...], "lidar": [[actor id, points], ...]};
    # None on ticks without saved frames and in every earlier log


@dataclass
class Route:
    """The scenario's dense route (about 1 m spacing), fixed for a run."""
    xy: list                  # [[x, y], ...]
    z: list                   # road-surface height of each point
    yaw_deg: list
    is_junction: list         # HD map
    commands: Optional[list] = None   # navigation: RoadOption name per point
    lanes: Optional[list] = None      # HD map: [road_id, lane_id] per point, for the
                                      # route's own lane changes (logged from 2026-12-10)
    map_name: str = ""
    version: int = SCENE_VERSION

    def path(self):
        return RoutePath(self.xy, self.yaw_deg, self.is_junction, self.z)


# --- JSON --------------------------------------------------------------------

def scene_from_dict(d):
    return Scene(
        tick=d["tick"], time_s=d["time_s"], route_index=d["route_index"],
        ego=Ego(**d["ego"]), lane_width_m=d["lane_width_m"],
        speed_limit_kmh=d["speed_limit_kmh"], speed_limit_source=d["speed_limit_source"],
        objects=[Obj(**o) for o in d["objects"]],
        lights=[Light(**l) for l in d["lights"]],
        stop_signs=[StopSign(**s) for s in d["stop_signs"]],
        history=History(**d["history"]), version=d.get("version", SCENE_VERSION),
        visible=d.get("visible"))


def route_from_dict(d):
    return Route(**{k: v for k, v in d.items() if k != "kind"})


def dumps(obj):
    """One JSON line for a Scene or Route.

    Python floats round-trip exactly, so offline recomputation from a log
    matches the live values bit for bit. A NaN or inf from the simulator is
    written as NaN/Infinity, which Python's json reads back.
    """
    d = asdict(obj)
    d["kind"] = "scene" if isinstance(obj, Scene) else "route"
    return json.dumps(d, separators=(",", ":"))


class SceneLog(object):
    """JSONL: the route on the first line, then one Scene per line."""

    def __init__(self, path, route, flush_every=100):
        self.path = path
        self._f = open(path, "w")
        self._f.write(dumps(route) + "\n")
        self._n = 0
        self._flush_every = flush_every
        self.scene_bytes = 0      # total size of the Scene lines written

    def write(self, scene):
        line = dumps(scene) + "\n"
        self._f.write(line)
        self.scene_bytes += len(line)
        self._n += 1
        if self._n % self._flush_every == 0:
            self._f.flush()

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None


def read_scene_log(path):
    """(Route, [Scene, ...]) from a log. A cut-off last line (a killed run) is dropped."""
    route, scenes = None, []
    with open(path) as f:
        lines = f.readlines()
    for k, line in enumerate(lines):
        try:
            d = json.loads(line)
        except ValueError:
            if k == len(lines) - 1:
                break
            raise
        if d["kind"] == "route":
            route = route_from_dict(d)
        else:
            scenes.append(scene_from_dict(d))
    if route is None:
        raise ValueError("{}: no route line".format(path))
    return route, scenes
