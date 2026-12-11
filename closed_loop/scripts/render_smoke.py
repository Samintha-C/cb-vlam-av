"""Render smoke test (for the camera label run): can a cluster GPU render CARLA's sensors, at what cost, and
do the sensors' object ids equal actor ids? (STAGE4_DESIGN.md, sections 3, 7, 9)

Runs against a CARLA 0.9.15 server started with -RenderOffScreen on a GPU
(naut/closed-loop-render-smoke.yaml). No Leaderboard: it loads a map, spawns
traffic and pedestrians, puts an ego on autopilot with roughly Bench2Drive's
sensor rig, and ticks in synchronous mode. It answers three questions:

1. Does rendering work at all in the pod? (any camera image arrives, and it is
   not all one colour)
2. What does a tick cost? Wall time per tick with no sensors, then with the
   full rig; bytes per frame per sensor, raw and compressed (PNG, JPEG).
3. Do the visibility ids name actors? Rule 1 needs, per tick, the actors each
   sensor hit:
   - instance-segmentation camera: semantic tag in R, an instance id in G and
     B. The docs don't say whether that id is the actor id, nor the byte
     order, so both orders are decoded and compared with the world's actor ids;
   - semantic lidar: each point carries object_idx and object_tag.
   For each, the share of ids seen on vehicle and pedestrian tags that are
   actor ids. Near 1 means the id is the actor id; near 0 means it is not,
   and camera visibility falls back to projecting 3D boxes against the depth
   camera (rule 1's fallback).

Writes to <out_dir>/: summary.json and frames/ (one saved tick per
--save_every, so file sizes can be checked by hand).

Python 3.7 (the client image), numpy and carla==0.9.15 only.
"""

import argparse
import json
import os
import queue
import random
import time

import numpy as np

import carla

# Roughly Bench2Drive's six cameras (1600 x 900). Exact poses don't matter for
# cost or id checks.
CAMERAS = {
    "CAM_FRONT": dict(x=0.80, y=0.0, yaw=0.0, fov=70),
    "CAM_FRONT_LEFT": dict(x=0.27, y=-0.55, yaw=-55.0, fov=70),
    "CAM_FRONT_RIGHT": dict(x=0.27, y=0.55, yaw=55.0, fov=70),
    "CAM_BACK": dict(x=-2.0, y=0.0, yaw=180.0, fov=110),
    "CAM_BACK_LEFT": dict(x=-0.32, y=-0.55, yaw=-110.0, fov=70),
    "CAM_BACK_RIGHT": dict(x=-0.32, y=0.55, yaw=110.0, fov=70),
}
CAM_Z = 1.60
WIDTH, HEIGHT = 1600, 900
LIDAR = dict(channels=64, range=85.0, points_per_second=1200000, rotation_frequency=20.0,
             upper_fov=10.0, lower_fov=-30.0)
DT = 0.05
# CARLA 0.9.14+ semantic tags (CityScapes palette): pedestrian, rider, car,
# truck, bus, train, motorcycle, bicycle
ACTOR_TAGS = (12, 13, 14, 15, 16, 17, 18, 19)
MIN_PIXELS = 20         # an id counts as seen with at least this many pixels
MIN_POINTS = 3          # or lidar points


def connect(host, port, wait_s):
    t0 = time.time()
    while True:
        try:
            client = carla.Client(host, port)
            client.set_timeout(20.0)
            client.get_server_version()
            client.set_timeout(300.0)
            return client
        except RuntimeError as exc:
            if time.time() - t0 > wait_s:
                raise
            print("waiting for the server ({:.0f} s): {}".format(time.time() - t0, exc), flush=True)
            time.sleep(10)


def spawn_traffic(client, world, n_vehicles, n_walkers, tm_port, rng):
    bp = world.get_blueprint_library()
    spawns = world.get_map().get_spawn_points()
    rng.shuffle(spawns)
    ego = None
    for sp in spawns:
        ego = world.try_spawn_actor(bp.find("vehicle.lincoln.mkz_2020"), sp)
        if ego is not None:
            break
    ego.set_autopilot(True, tm_port)
    vehicles = []
    car_bps = [b for b in bp.filter("vehicle.*")]
    for sp in spawns[1:]:
        if len(vehicles) >= n_vehicles:
            break
        v = world.try_spawn_actor(rng.choice(car_bps), sp)
        if v is not None:
            v.set_autopilot(True, tm_port)
            vehicles.append(v)
    walkers, controllers = [], []
    walker_bps = list(bp.filter("walker.pedestrian.*"))
    ctrl_bp = bp.find("controller.ai.walker")
    for _ in range(n_walkers * 3):
        if len(walkers) >= n_walkers:
            break
        loc = world.get_random_location_from_navigation()
        if loc is None:
            continue
        w = world.try_spawn_actor(rng.choice(walker_bps), carla.Transform(loc))
        if w is not None:
            walkers.append(w)
    world.tick()
    for w in walkers:
        c = world.spawn_actor(ctrl_bp, carla.Transform(), attach_to=w)
        controllers.append(c)
    world.tick()
    for c in controllers:
        c.start()
        c.go_to_location(world.get_random_location_from_navigation())
        c.set_max_speed(1.4)
    return ego, vehicles, walkers, controllers


def attach_sensors(world, ego):
    """name -> (sensor, queue). Six RGB cameras, an instance-segmentation and a
    depth camera at CAM_FRONT, and a semantic lidar on the roof."""
    bp = world.get_blueprint_library()
    out = {}

    def add(name, blueprint, tf):
        s = world.spawn_actor(blueprint, tf, attach_to=ego)
        q = queue.Queue()
        s.listen(q.put)
        out[name] = (s, q)

    def camera(kind, pose):
        b = bp.find(kind)
        b.set_attribute("image_size_x", str(WIDTH))
        b.set_attribute("image_size_y", str(HEIGHT))
        b.set_attribute("fov", str(pose["fov"]))
        tf = carla.Transform(carla.Location(x=pose["x"], y=pose["y"], z=CAM_Z),
                             carla.Rotation(yaw=pose["yaw"]))
        return b, tf

    for name, pose in CAMERAS.items():
        add(name, *camera("sensor.camera.rgb", pose))
    add("CAM_FRONT_instance", *camera("sensor.camera.instance_segmentation", CAMERAS["CAM_FRONT"]))
    add("CAM_FRONT_depth", *camera("sensor.camera.depth", CAMERAS["CAM_FRONT"]))
    lb = bp.find("sensor.lidar.ray_cast_semantic")
    for k, v in LIDAR.items():
        lb.set_attribute(k, str(v))
    add("LIDAR_semantic", lb, carla.Transform(carla.Location(x=0.0, z=2.5)))
    return out


def collect(sensors, frame, timeout=30.0):
    """The data of every sensor for this frame (older items are discarded)."""
    out = {}
    for name, (_, q) in sensors.items():
        while True:
            d = q.get(timeout=timeout)
            if d.frame >= frame:
                out[name] = d
                break
    return out


def image_array(img):
    return np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)


def instance_ids(img):
    """(ids with G low byte, ids with B low byte): {id: pixels} on actor tags."""
    a = image_array(img)               # BGRA
    b, g, r = a[..., 0].astype(np.int64), a[..., 1].astype(np.int64), a[..., 2]
    m = np.isin(r, ACTOR_TAGS)
    out = []
    for ids in (g[m] + 256 * b[m], b[m] + 256 * g[m]):
        u, n = np.unique(ids, return_counts=True)
        out.append({int(i): int(c) for i, c in zip(u, n) if c >= MIN_PIXELS})
    return out


def lidar_ids(meas):
    pts = np.frombuffer(meas.raw_data, dtype=np.dtype([
        ("x", "f4"), ("y", "f4"), ("z", "f4"), ("cos", "f4"), ("idx", "u4"), ("tag", "u4")]))
    m = np.isin(pts["tag"], ACTOR_TAGS)
    u, n = np.unique(pts["idx"][m], return_counts=True)
    return {int(i): int(c) for i, c in zip(u, n) if c >= MIN_POINTS}, int(len(pts))


def file_size(path):
    return os.path.getsize(path) if os.path.exists(path) else None


def run(args):
    os.makedirs(os.path.join(args.out_dir, "frames"), exist_ok=True)
    rng = random.Random(args.seed)
    client = connect(args.host, args.port, args.wait_s)
    summary = {"server_version": client.get_server_version(),
               "client_version": client.get_client_version(), "map": args.map,
               "camera_size": [WIDTH, HEIGHT], "lidar": LIDAR, "dt": DT}
    print("server {server_version}, client {client_version}".format(**summary), flush=True)

    t0 = time.time()
    world = client.load_world(args.map)
    summary["load_world_s"] = round(time.time() - t0, 1)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    world.apply_settings(settings)
    tm = client.get_trafficmanager(args.tm_port)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.seed)

    ego, vehicles, walkers, controllers = spawn_traffic(
        client, world, args.vehicles, args.walkers, args.tm_port, rng)
    summary["spawned"] = {"vehicles": len(vehicles), "walkers": len(walkers)}
    print("spawned ego {} + {} vehicles + {} walkers".format(
        ego.id, len(vehicles), len(walkers)), flush=True)

    # 1. ticks without sensors
    times = []
    for _ in range(args.ticks_bare):
        t = time.time()
        world.tick()
        times.append(time.time() - t)
    summary["tick_s_no_sensors"] = {"mean": float(np.mean(times)), "p95": float(np.percentile(times, 95))}

    # 2. ticks with the rig
    sensors = attach_sensors(world, ego)
    for _ in range(args.warmup):
        collect(sensors, world.tick())
    actor_ids = set()
    seen = {"instance_g_low": {}, "instance_b_low": {}, "lidar": {}}   # id -> ticks seen
    matched = {k: 0 for k in seen}      # (id, tick) pairs whose id is an actor id
    sizes = {}
    times, collect_times, lidar_points = [], [], []
    nonblank = None
    for k in range(args.ticks):
        t = time.time()
        frame = world.tick()
        data = collect(sensors, frame)
        times.append(time.time() - t)
        t = time.time()
        actor_ids = {a.id for a in world.get_actors().filter("vehicle.*")} | \
                    {a.id for a in world.get_actors().filter("walker.*")}
        for name, ids in zip(("instance_g_low", "instance_b_low"),
                             instance_ids(data["CAM_FRONT_instance"])):
            for i in ids:
                seen[name][i] = seen[name].get(i, 0) + 1
                matched[name] += i in actor_ids
        ids, n_pts = lidar_ids(data["LIDAR_semantic"])
        lidar_points.append(n_pts)
        for i in ids:
            seen["lidar"][i] = seen["lidar"].get(i, 0) + 1
            matched["lidar"] += i in actor_ids
        if nonblank is None:
            a = image_array(data["CAM_FRONT"])[..., :3]
            nonblank = bool(a.std() > 1.0)
        if k % args.save_every == 0:
            d = os.path.join(args.out_dir, "frames", "{:05d}".format(frame))
            os.makedirs(d, exist_ok=True)
            for name, meas in data.items():
                s = sizes.setdefault(name, {"raw": [], "png": [], "jpg": []})
                s["raw"].append(len(meas.raw_data))
                if name.startswith("LIDAR"):
                    p = os.path.join(d, name + ".npy")
                    np.save(p, np.frombuffer(meas.raw_data, dtype=np.uint8))
                    continue
                for ext in ("png", "jpg"):
                    if ext == "jpg" and name not in CAMERAS:
                        continue      # ids and depth must stay lossless
                    p = os.path.join(d, "{}.{}".format(name, ext))
                    meas.save_to_disk(p)
                    s[ext].append(file_size(p))
        collect_times.append(time.time() - t)

    def stats(xs):
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else None

    summary["tick_s_with_rig"] = {"mean": float(np.mean(times)), "p95": float(np.percentile(times, 95)),
                                  "ticks": len(times)}
    summary["check_s_per_tick"] = float(np.mean(collect_times))
    summary["camera_rendered"] = nonblank
    summary["lidar_points_per_tick"] = float(np.mean(lidar_points))
    summary["bytes_per_frame"] = {n: {k: stats(v) for k, v in s.items()} for n, s in sizes.items()}
    summary["ids"] = {}
    for name in ("instance_g_low", "instance_b_low", "lidar"):
        n = sum(seen[name].values())
        summary["ids"][name] = {
            "distinct_ids": len(seen[name]), "id_ticks": n,
            "share_that_are_actor_ids": matched[name] / n if n else None,
            "examples": sorted(seen[name])[:20]}
    summary["actor_id_examples"] = sorted(actor_ids)[:20]

    for s, _ in sensors.values():
        s.stop()
        s.destroy()
    for c in controllers:
        c.stop()
    client.apply_batch([carla.command.DestroyActor(a) for a in
                        controllers + walkers + vehicles + [ego]])
    settings.synchronous_mode = False
    world.apply_settings(settings)

    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out_dir")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--tm_port", type=int, default=8000)
    p.add_argument("--wait_s", type=float, default=900.0)
    p.add_argument("--map", default="Town10HD_Opt")
    p.add_argument("--vehicles", type=int, default=40)
    p.add_argument("--walkers", type=int, default=40)
    p.add_argument("--ticks_bare", type=int, default=100)
    p.add_argument("--warmup", type=int, default=40)
    p.add_argument("--ticks", type=int, default=400)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=1234)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
