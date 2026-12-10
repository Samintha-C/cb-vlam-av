"""Route geometry with numpy only, so it can be tested without CARLA.

The route is the scenario's dense route (1 m spacing, from Leaderboard's
interpolate_trajectory). Objects are projected onto a window of its segments to
get their distance along the route and their lateral distance from it.
"""

import math

import numpy as np


def wrap180(deg):
    return (deg + 180.0) % 360.0 - 180.0


class RoutePath(object):

    def __init__(self, xy, yaw_deg, is_junction, z=None):
        self.xy = np.asarray(xy, dtype=float)
        if len(self.xy) < 2:
            raise ValueError("route needs at least two points")
        self.yaw = np.asarray(yaw_deg, dtype=float)
        self.is_junction = np.asarray(is_junction, dtype=bool)
        # Road-surface height of each route point. Projection stays 2D; z only
        # tells objects on the route's level from ones above or below it.
        self.z = np.zeros(len(self.xy)) if z is None else np.asarray(z, dtype=float)
        seg = np.diff(self.xy, axis=0)
        self.seg_len = np.hypot(seg[:, 0], seg[:, 1])
        self.S = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.n = len(self.xy)
        self.i = 0  # index of the route point nearest the ego, kept between ticks

    def z_at(self, along):
        """Route height at an along-route position (m), clamped to the ends."""
        return float(np.interp(along, self.S, self.z))

    def locate(self, q, back=5, ahead=80):
        """Nearest route point to q, searched around the previous one."""
        lo = max(0, self.i - back)
        hi = min(self.n, self.i + ahead)
        d = np.hypot(*(self.xy[lo:hi] - q).T)
        self.i = lo + int(np.argmin(d))
        return self.i

    def window(self, length_m, back=3, i=None):
        """Index range [i0, i1] covering `back` points behind to length_m ahead.

        Around route point i, or the last located one if i is None.
        """
        i = self.i if i is None else i
        i0 = max(0, i - back)
        i1 = int(np.searchsorted(self.S, self.S[i] + length_m, side="right"))
        return i0, min(self.n - 1, max(i1, i0 + 1))

    def project(self, q, i0, i1):
        """Project q onto segments i0..i1-1.

        Returns (abs lateral m, signed lateral m (left positive in the xy
        plane's own orientation), along-route position m, unit segment direction).
        """
        a = self.xy[i0:i1]
        b = self.xy[i0 + 1:i1 + 1]
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(axis=1), 1e-9)
        t = np.clip(((q - a) * ab).sum(axis=1) / L2, 0.0, 1.0)
        p = a + t[:, None] * ab
        d = np.hypot(*(q - p).T)
        k = int(np.argmin(d))
        L = math.sqrt(L2[k])
        u = ab[k] / L
        normal = np.array([-u[1], u[0]])
        signed = float((q - p[k]) @ normal)
        along = float(self.S[i0 + k] + t[k] * L)
        return float(d[k]), signed, along, u


def resolve_binding(candidates):
    """candidates: list of (kind, gap_m, object speed along route m/s).

    The binding constraint is the one whose stopping point is nearest.
    Returns (kind, gap_m, object_speed) or ("none", None, None).
    """
    if not candidates:
        return "none", None, None
    return min(candidates, key=lambda c: c[1])
