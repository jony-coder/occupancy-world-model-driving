"""Draw oriented vehicle boxes into a bird's-eye occupancy grid (ego-motion-compensated frame)."""
import numpy as np
from . import config as C

XC = C.X_RANGE[0] + (np.arange(C.NX) + 0.5) * C.RES_X   # cell centres
YC = C.Y_RANGE[0] + (np.arange(C.NY) + 0.5) * C.RES_Y


def rasterize(boxes, origin, grid=None):
    """boxes: (N, >=6) rows x, y, heading, speed, length, width in world metres.
    origin: (x0, y0) of the ego at t0. Returns uint8 grid (NX, NY)."""
    if grid is None:
        grid = np.zeros((C.NX, C.NY), np.uint8)
    ox, oy = float(origin[0]), float(origin[1])
    for x, y, h, _s, L, W in np.asarray(boxes)[:, :6]:
        rx, ry = x - ox, y - oy
        r = 0.5 * np.hypot(L, W)
        i0 = int(np.floor((rx - r - C.X_RANGE[0]) / C.RES_X)); i1 = int(np.ceil((rx + r - C.X_RANGE[0]) / C.RES_X))
        j0 = int(np.floor((ry - r - C.Y_RANGE[0]) / C.RES_Y)); j1 = int(np.ceil((ry + r - C.Y_RANGE[0]) / C.RES_Y))
        i0, j0 = max(i0, 0), max(j0, 0)
        i1, j1 = min(i1, C.NX), min(j1, C.NY)
        if i0 >= i1 or j0 >= j1:
            continue
        dx = XC[i0:i1, None] - rx
        dy = YC[None, j0:j1] - ry
        c, s = np.cos(h), np.sin(h)
        inside = (np.abs(dx * c + dy * s) <= L / 2) & (np.abs(-dx * s + dy * c) <= W / 2)
        grid[i0:i1, j0:j1] |= inside.astype(np.uint8)
    return grid


def origin_at(ego, k):
    """Grid origin for frame k (k < 0: past, 0: now, k > 0: future), from ego state
    (x, y, heading, speed, ...) at t0: the ego position moved on at its current velocity."""
    t = k * C.DT
    return (float(ego[0] + ego[3] * np.cos(ego[2]) * t), float(ego[1]))


def road_mask(ego_y):
    """Drivable area for a straight multi-lane highway (lane centres at 0, 4, 8, ...)."""
    lo, hi = -C.LANE_WIDTH / 2, C.LANE_WIDTH * (C.LANES - 0.5)
    y = YC + ego_y
    row = ((y >= lo) & (y <= hi)).astype(np.uint8)
    return np.broadcast_to(row, (C.NX, C.NY)).copy()


def constant_velocity(boxes, ego, steps=C.FUTURE, dt=C.DT):
    """Physics baseline: every car keeps its current speed and heading. Returns (steps, NX, NY)."""
    b = np.asarray(boxes, np.float32).copy()
    out = np.zeros((steps, C.NX, C.NY), np.uint8)
    for k in range(steps):
        t = (k + 1) * dt
        moved = b.copy()
        moved[:, 0] += b[:, 3] * np.cos(b[:, 2]) * t
        moved[:, 1] += b[:, 3] * np.sin(b[:, 2]) * t
        rasterize(moved, origin_at(ego, k + 1), out[k])
    return out


def frozen(boxes, ego, steps=C.FUTURE):
    """Reactive baseline: the other cars stay exactly where they are now."""
    return np.stack([rasterize(boxes, origin_at(ego, k + 1)) for k in range(steps)])
