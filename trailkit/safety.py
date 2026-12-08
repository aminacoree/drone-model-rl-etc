"""Independent speed gate between any guidance law (follower, follower + RL) and the autopilot.

Guidance decides where to go; this layer only decides how fast it is still allowed to go there.
It uses nothing but depth: every return inside the height band the vehicle sweeps (plus a vertical
margin) is an obstacle. No segmentation and no learned weights, so a wrong trail mask or a bad
policy output cannot switch it off.

Rule: along the commanded direction of travel, find the nearest obstacle point inside the corridor
the hull sweeps. The speed is capped so that the vehicle can still stop `margin_m` short of it:

    v * t_react + v^2 / (2 a) <= d        ->   v_safe = -a t + sqrt((a t)^2 + 2 a d)

with t_react = latency + velocity response time and a = a usable fraction of max acceleration.
A sideways command is checked separately, so guidance can still step around what blocks the way.
If the vehicle is already faster than the cap along its current velocity, the command is a full stop.
Inside a small keep-out ring it drifts away from the obstacle (wind, overshoot).

Obstacle memory: points are kept in the vehicle frame and moved exactly with the ego motion, so
an obstacle that left the camera view while the vehicle passes it is still there. The space hidden
behind a visible surface is treated as occupied (`shadow_m`). A remembered point is dropped only
when the camera repeatedly looks straight through its whole height band, or when it is left behind.

Limits: it sees only what the cameras see (thin branches and wires may give no depth return),
and the memory needs odometry. Keep the PX4 failsafes and a pilot on the sticks.
"""
from dataclasses import dataclass
import os
import numpy as np
from .core import rays, camera_rotation
from .follow import OCCUPIED, VX, VY, RADIUS, HALF, VMAX, AMAX, RESP
from .memory import ego_delta


@dataclass
class SafetyParams:
    margin_m: float = 0.20        # gap left between the hull radius and the obstacle after a full stop
    side_pad_m: float = 0.10      # corridor half-width beyond the hull radius
    band_pad_m: float = 0.15      # extra height above / below the hull that still counts as obstacle
    min_points: int = 1           # depth pixels needed in a cell (raise for a noisy real camera)
    brake_frac: float = 0.7       # fraction of max acceleration assumed available for braking
    latency_s: float = 0.15       # perception + link delay, added to the velocity response time
    shadow_m: float = 0.6         # unknown space behind a visible surface treated as occupied
    clear_after: int = 8          # looks through an empty place before a remembered point is dropped
    memory_s: float = 60.0        # hard limit on remembering a point that is never looked at again
    keepout_m: float = 0.20       # closer than this to the hull: drift away from it
    retreat: float = 0.3          # normalized speed of that retreat


def depth_points(frames, cfg, band, min_points=1):
    """frames: (depth_m, _, K, cam) as passed to bev.fuse. Returns obstacle points (k, 2) in the vehicle
    frame: for every map cell with enough depth returns within +-band of the vehicle height, the mean
    position of those returns (so the accuracy is that of the depth, not of the grid)."""
    m = cfg['map']; n = m['size']; maxd = cfg['image']['max_depth_m']
    count = np.zeros(n * n); sx = np.zeros(n * n); sy = np.zeros(n * n)
    for depth, _, K, cam in frames:
        h, w = depth.shape
        q = (rays(w, h, K) * depth[..., None]) @ camera_rotation(cam['pitch_down_deg']).T + np.asarray(cam['offset_m'])
        x, y, z = q.transpose(2, 0, 1)
        valid = np.isfinite(depth) & (depth > 0) & (depth <= maxd) & (x >= m['x_min']) & (x < m['x_max']) & (y >= m['y_min']) & (y < m['y_max']) & (np.abs(z) <= band)
        x, y = x[valid], y[valid]
        idx = np.floor((x - m['x_min']) / (m['x_max'] - m['x_min']) * n).astype(int) * n + np.floor((y - m['y_min']) / (m['y_max'] - m['y_min']) * n).astype(int)
        np.add.at(count, idx, 1); np.add.at(sx, idx, x); np.add.at(sy, idx, y)
    k = count >= max(min_points, 1)
    return np.stack([sx[k] / count[k], sy[k] / count[k]], 1)


def seen_through(frames, pts, band, tol=.3):
    """True for points (vehicle frame x, y) whose whole height band is inside a camera image and has
    valid depth clearly behind it, i.e. the camera looks through that place. A column that is partly
    outside the image (an obstacle too close, above or below the view) is never called empty, and a
    pixel without depth is unknown, not free."""
    out = np.zeros(len(pts), bool)
    for depth, _, K, cam in frames:
        h, w = depth.shape; fx, fy, cx, cy = K
        C = camera_rotation(cam['pitch_down_deg']); off = np.asarray(cam['offset_m'])
        ok = np.ones(len(pts), bool)
        for z in np.linspace(-band, band, 5):
            c = (np.column_stack([pts, np.full(len(pts), z)]) - off) @ C      # optical right, down, forward
            zc = np.maximum(c[:, 2], 1e-6)
            u = np.round(fx * c[:, 0] / zc + cx); v = np.round(fy * c[:, 1] / zc + cy)
            inside = (c[:, 2] > .2) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            d = depth[np.clip(v, 0, h - 1).astype(int), np.clip(u, 0, w - 1).astype(int)]
            ok &= inside & (d > c[:, 2] + tol)
        out |= ok
    return out


class SafetyGate:
    """Wraps a controller: gate(obs) -> gated [forward, lateral, yaw_rate]. Yaw is never limited."""
    uses_pose = True

    def __init__(self, cfg, controller=None, params=None, use_memory=True):
        if params is None and os.environ.get('TRAIL_SAFETY'):      # tuning runs: TRAIL_SAFETY=margin_m=0.2,clear_after=8
            kv = dict(item.split('=') for item in os.environ['TRAIL_SAFETY'].split(','))
            params = SafetyParams(**{k: type(getattr(SafetyParams, k))(float(v)) for k, v in kv.items()})
        g = cfg['map']
        self.cfg = cfg
        self.n = n = g['size']
        self.g = g
        self.p = params or SafetyParams()
        self.controller = controller
        self.xs = g['x_min'] + (np.arange(n) + .5) * (g['x_max'] - g['x_min']) / n
        self.ys = g['y_min'] + (np.arange(n) + .5) * (g['y_max'] - g['y_min']) / n
        self.cell = max((g['x_max'] - g['x_min']) / n, (g['y_max'] - g['y_min']) / n)
        self.use_memory = use_memory
        self.ttl = max(1, int(round(self.p.memory_s / cfg['drone']['dt_s'])))
        self.bounds = (g['x_min'] - 1., g['x_max'], g['y_min'], g['y_max'])
        self.origin = np.asarray(next(iter(cfg['cameras'].values()))['offset_m'][:2], float)
        self.reset(inner=False)

    @property
    def follower(self):
        return getattr(self.controller, 'follower', self.controller)

    def reset(self, inner=True):
        if inner and self.controller is not None:
            self.controller.reset()
        self.pts = np.zeros((0, 2))       # obstacle points, vehicle frame [m]
        self.age = np.zeros(0, int)
        self.miss = np.zeros(0, int)
        self.pose = None
        self.scale = 1.           # last speed scale applied (1 = untouched, 0 = stopped)
        self.distance = np.inf    # free distance along the commanded direction [m]
        self.interventions = 0
        self.slack = 0.

    # ---------------------------------------------------------------- obstacle points
    def remember(self, now, delta, frames=None, band=0.):
        if len(now) and self.p.shadow_m > 0:          # hidden space behind each visible surface
            ray = now - self.origin
            ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-6)
            steps = np.arange(1, int(np.ceil(self.p.shadow_m / self.cell)) + 1) * self.cell
            now = np.concatenate([now] + [now + ray * k for k in steps])
        if not self.use_memory or delta is None:
            self.pts, self.age, self.miss = now, np.zeros(len(now), int), np.zeros(len(now), int)
            return self.pts
        dx, dy, dpsi = delta
        c, s = np.cos(dpsi), np.sin(dpsi)
        old = (self.pts - [dx, dy]) @ np.array([[c, -s], [s, c]])     # R(dpsi)^T (p - t)
        age, miss = self.age + 1, self.miss.copy()
        if frames is not None and len(old):               # camera looks through that place: not there
            miss[seen_through(frames, old, band)] += 1
        x0, x1, y0, y1 = self.bounds
        keep = (age <= self.ttl) & (miss <= self.p.clear_after) & (old[:, 0] > x0) & (old[:, 0] < x1) & (old[:, 1] > y0) & (old[:, 1] < y1)
        pts = np.concatenate([now, old[keep]])
        age = np.concatenate([np.zeros(len(now), int), age[keep]])
        miss = np.concatenate([np.zeros(len(now), int), miss[keep]])
        key = np.round(pts / (.5 * self.cell)).astype(np.int64)        # one point per half cell, the freshest
        _, first = np.unique(key[:, 0] * 100003 + key[:, 1], return_index=True)
        self.pts, self.age, self.miss = pts[first], age[first], miss[first]
        return self.pts

    def _free(self, pts, u, radius):
        """Distance the hull centre can still travel along unit direction u before a disc of the hull
        radius (+ side pad) touches an obstacle point, minus the stop margin."""
        if not len(pts):
            return np.inf
        r = radius + self.p.side_pad_m + self.slack
        along = pts @ u
        across = np.abs(pts[:, 0] * u[1] - pts[:, 1] * u[0])
        hit = (along > 0) & (across < r)
        if not hit.any():
            return np.inf
        return float((along[hit] - np.sqrt(r * r - across[hit] ** 2)).min() - self.p.margin_m)

    @staticmethod
    def _vsafe(d, a, t):
        if not np.isfinite(d):
            return np.inf
        return 0. if d <= 0 else float(-a * t + np.sqrt((a * t) ** 2 + 2 * a * d))

    def raster(self):
        """Obstacle points as an NxN map channel (1 = obstacle point in the cell), for the RL policy."""
        g, n = self.g, self.n
        grid = np.zeros((n, n), np.float32)
        if len(self.pts):
            i = np.floor((self.pts[:, 0] - g['x_min']) / (g['x_max'] - g['x_min']) * n).astype(int)
            j = np.floor((self.pts[:, 1] - g['y_min']) / (g['y_max'] - g['y_min']) * n).astype(int)
            k = (i >= 0) & (i < n) & (j >= 0) & (j < n)
            grid[i[k], j[k]] = 1.
        return grid

    # ---------------------------------------------------------------- gate
    def update(self, obs, delta=None, frames=None):
        """Refresh the obstacle points from a new observation (call once per frame)."""
        p, s = self.p, obs['state']
        band = float(s[HALF]) + p.band_pad_m
        if frames is not None:
            now, slack = depth_points(frames, self.cfg, band, p.min_points), 0.
        else:                              # grid fallback: a cell centre can be half a cell off
            ii, jj = np.nonzero(obs['map'][OCCUPIED] > .5)
            now, slack = np.stack([self.xs[ii], self.ys[jj]], 1), .5 * self.cell
        self.slack = slack
        return self.remember(now, delta, frames, band)

    def filter(self, obs, cmd, delta=None, frames=None, update=True):
        """Gate one command. frames: raw (depth, _, K, cam) tuples; if given, obstacles come straight from
        depth with the padded height band, otherwise from the occupied channel of the BEV.
        update=False: the points were already refreshed for this frame with update()."""
        p, s = self.p, obs['state']
        pts = self.update(obs, delta, frames) if update else self.pts
        vmax = max(float(s[VMAX]), 1e-3)
        radius = float(s[RADIUS])
        a = max(p.brake_frac * float(s[AMAX]), 1e-3)
        t = p.latency_s + float(s[RESP])
        out = np.array(cmd, np.float32)
        v = out[:2].astype(float) * vmax
        speed = float(np.hypot(*v))
        self.scale, self.distance = 1., np.inf
        if speed > 1e-3:
            self.distance = self._free(pts, v / speed, radius)
            self.scale = min(1., self._vsafe(self.distance, a, t) / speed)
            if self.scale < 1.:
                side = 0.
                if abs(v[1]) > 1e-3:      # is a pure sidestep in the commanded direction still clear?
                    lat = self._vsafe(self._free(pts, np.array([0., np.sign(v[1])]), radius), a, t)
                    side = min(1., lat / abs(v[1]))
                out[0] *= self.scale
                out[1] *= max(self.scale, side)
        now = np.array([float(s[VX]), float(s[VY])])
        now_speed = float(np.hypot(*now))
        if now_speed > .2:                 # already too fast for what is ahead of the actual motion: brake
            if now_speed > self._vsafe(self._free(pts, now / now_speed, radius), a, t) + .15:
                out[:2] = 0.
                self.scale = 0.
        if len(pts) and p.keepout_m > 0:   # something is inside the keep-out ring: move away from it
            dist = np.hypot(*pts.T)
            i = int(dist.argmin())
            if dist[i] - radius - self.slack < p.keepout_m and dist[i] > 1e-3:
                n_ = pts[i] / dist[i]
                toward = float(out[:2] @ n_)
                if toward > -p.retreat:
                    out[:2] = out[:2] - max(toward, 0.) * n_ - p.retreat * n_
                    self.scale = min(self.scale, .5)
        if self.scale < .999:
            self.interventions += 1
        return out

    def __call__(self, obs, pose=None, env=None, frames=None):
        if env is not None:                # simulator: its pose stands in for odometry
            pose = (env.pos.copy(), float(env.yaw))
            frames = getattr(env, 'last_frames', None)
        delta = ego_delta(*self.pose, *pose) if (pose is not None and self.pose is not None) else None
        self.pose = pose
        c = self.controller
        cmd = c(obs, pose=pose) if getattr(c, 'uses_pose', False) else c(obs)
        return self.filter(obs, cmd, delta, frames)
