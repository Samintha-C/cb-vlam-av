"""Which actors, lights and stop signs a camera sees, from its depth image (rule 1, STAGE4_DESIGN.md section 3).

The render smoke test (2026-12-11) found that the instance-segmentation
camera's ids are not actor ids, so the camera label run uses rule 1's
fallback: a depth camera at the RGB camera's pose. A pixel's depth places the
surface it shows at a point in the world, and the pixel counts for a box if
that point lies inside the box. An actor hidden behind a wall or another car
gets no pixels: the depth there belongs to the nearer surface, which is outside
its box.

    depth image --each pixel to a world point--> points --inside the box?--> pixels per id

The boxes (built by the label agent, which has the CARLA actors):
- vehicles, pedestrians and props: the actor's bounding box grown by MARGIN_M,
  without its bottom FLOOR_CUT_M, so the road under it doesn't count;
- traffic lights: the boxes around the light heads (TrafficLight.get_light_boxes),
  only for heads whose lamps face the camera (faces): a head seen from its
  side or back shows no colour;
- stop signs: the road its STOP marking is painted on (stop_marking), and
  the sign's own mesh where it has one. Some stops are painted only.

Lights and stop signs don't move, so their boxes come from a probe of each
town (scripts/probe_static.py). After the run, frame_visibility.py counts
every box again on the saved frames, keeping only the rows SimLingo sees
(simlingo_rows: it cuts off the bottom of the image before reading it).

Only the pixels inside a box's outline in the image are tested (pixel_rect),
which keeps a frame to a fraction of a second.

Camera axes are CARLA's: x forward, y right, z up. A pixel at column u and row
v, at depth d (meters along x), shows the point d * (1, (u - cx) / f, -(v - cy) / f).

Python 3.7 and numpy only: the label agent imports it.
"""

import itertools

import numpy as np

MARGIN_M = 0.1            # boxes grow by this, for the depth's and the box's own errors
FLOOR_CUT_M = 0.15        # an actor's box starts this far above its bottom: not the road
FAR_M = 1000.0            # the depth camera's far plane
NEAR_M = 0.1              # box corners closer than this to the camera plane (or behind it)
LAMP_VIEW_DEG = 45.0      # a light head counts only if the camera is within this of the way its lamps face
MARKING_ALONG_M = 3.0     # a stop's painted marking: the road this far before and after its stop point,
MARKING_Z_M = 0.3         # across its lane, and this far above and below the stop point


def simlingo_rows(height):
    """The image rows SimLingo reads: it drops the bottom 4.8/16 of the image
    (359 of 512 rows), with this expression (agent_simlingo.py, LingoAgent.tick)."""
    return int(height - (height * 4.8) // 16)


def decode_depth(bgr):
    """Meters per pixel from a depth camera image (rows, columns, B G R [A], uint8).
    CARLA packs the depth into R, G and B, least significant byte first."""
    a = np.asarray(bgr, dtype=np.float64)
    return (a[..., 2] + a[..., 1] * 256.0 + a[..., 0] * 65536.0) / (256.0 ** 3 - 1) * FAR_M


def focal(width, fov_deg):
    """Focal length in pixels for a horizontal field of view."""
    return width / (2.0 * np.tan(np.radians(fov_deg) / 2.0))


def box(key, box_to_world, extent, floor_cut=0.0):
    """(key, box_to_world, lo, hi): a box of half-sizes extent (x, y, z) around the
    origin of box_to_world (4 x 4), grown by MARGIN_M, its bottom raised by floor_cut."""
    e = np.asarray(extent, dtype=np.float64)
    lo = -e - MARGIN_M
    if floor_cut:
        lo[2] = -e[2] + floor_cut
    return key, np.asarray(box_to_world, dtype=np.float64), lo, e + MARGIN_M


def pose(x, y, z, yaw_deg):
    """4 x 4 box_to_world for a box centred at (x, y, z), turned yaw_deg about z."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.array([[c, -s, 0.0, x], [s, c, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]])


def stop_marking(key, x, y, z, yaw_deg, lane_width_m):
    """The road a stop's marking is painted on: its lane, MARKING_ALONG_M before and
    after the stop point (x, y, z), along the lane's direction yaw_deg."""
    e = np.array([MARKING_ALONG_M, lane_width_m / 2.0, MARKING_Z_M])
    return key, pose(x, y, z, yaw_deg), -e, e


def faces(head_to_world, camera_to_world, lane_yaw_deg, max_deg=LAMP_VIEW_DEG):
    """Whether a light head's lamps face the camera: the camera is within max_deg of
    the way they point, which is against the traffic the light controls (its
    lane's direction, lane_yaw_deg)."""
    v = np.asarray(camera_to_world)[:3, 3] - np.asarray(head_to_world)[:3, 3]
    a = np.radians(lane_yaw_deg)
    lamps = -np.array([np.cos(a), np.sin(a), 0.0])
    return float(v @ lamps) >= np.cos(np.radians(max_deg)) * float(np.linalg.norm(v))


def pixel_rect(world_to_camera, box_to_world, lo, hi, f, width, height):
    """(row0, row1, col0, col1): the image rectangle around a box's outline, None if
    the box is behind the camera or outside the image. A box that crosses the
    camera plane gets the whole image."""
    corners = np.array([[x, y, z, 1.0] for x, y, z in itertools.product(*zip(lo, hi))])
    cam = corners @ (world_to_camera @ box_to_world).T
    ahead = cam[:, 0] > NEAR_M
    if not ahead.any():
        return None
    if not ahead.all():
        return 0, height, 0, width
    u = width / 2.0 + f * cam[:, 1] / cam[:, 0]
    v = height / 2.0 - f * cam[:, 2] / cam[:, 0]
    c0, c1 = max(0, int(np.floor(u.min()))), min(width, int(np.ceil(u.max())) + 1)
    r0, r1 = max(0, int(np.floor(v.min()))), min(height, int(np.ceil(v.max())) + 1)
    if c0 >= c1 or r0 >= r1:
        return None
    return r0, r1, c0, c1


def visible_pixels(depth_m, camera_to_world, fov_deg, boxes, rows=None):
    """{key: pixels}: per key, the pixels whose surface point lies inside one of its
    boxes (keys with none are left out). depth_m: (rows, columns) meters along
    the camera's x; camera_to_world: 4 x 4; boxes: from box(); rows: count only
    the image's top rows rows (simlingo_rows), None for the whole image."""
    h, w = depth_m.shape
    f = focal(w, fov_deg)
    right = (np.arange(w) - w / 2.0) / f
    up = -(np.arange(h) - h / 2.0) / f
    d = np.asarray(depth_m, dtype=np.float64)
    points = np.stack([d, d * right[None, :], d * up[:, None], np.ones_like(d)], -1)
    camera_to_world = np.asarray(camera_to_world, dtype=np.float64)
    world_to_camera = np.linalg.inv(camera_to_world)
    out = {}
    for key, box_to_world, lo, hi in boxes:
        rect = pixel_rect(world_to_camera, box_to_world, lo, hi, f, w, h)
        if rect is None:
            continue
        r0, r1, c0, c1 = rect
        if rows is not None:
            r1 = min(r1, rows)
            if r0 >= r1:
                continue
        p = points[r0:r1, c0:c1] @ (np.linalg.inv(box_to_world) @ camera_to_world).T
        n = int(np.all((p[..., :3] >= lo) & (p[..., :3] <= hi), -1).sum())
        if n:
            out[key] = out.get(key, 0) + n
    return out
