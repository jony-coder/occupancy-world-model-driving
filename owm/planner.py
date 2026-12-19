"""Sampling planner on predicted occupancy.

For each meta-action (keep lane, left, right, faster, slower) we roll a copy of the ego car
forward for 2 s, draw its (slightly inflated) footprint at every forecast step, and read the
predicted occupancy under it. Risk at step k = expected number of occupied cells under the
footprint / OVERLAP_CELLS, capped at 1, so a sharp forecast and a spread-out one with the same
probability mass give the same risk. Cost = collision risk - progress + small lane-change cost.
"""
import copy
import numpy as np
from . import config as C
from .env import ego_state
from .raster import origin_at, rasterize

CANDIDATES = ["IDLE", "LANE_LEFT", "LANE_RIGHT", "FASTER", "SLOWER"]


def rollout(ego, action, steps=C.FUTURE):
    """Future ego boxes (steps, 6) in world coordinates, simulating the ego alone."""
    v = copy.copy(ego)
    v.position = ego.position.copy()
    v.action = dict(ego.action)
    v.act(action)
    sub = C.SIM_FREQ // C.POLICY_FREQ
    out = []
    for _ in range(steps):
        for _ in range(sub):
            v.act()
            v.step(1.0 / C.SIM_FREQ)
        out.append([v.position[0], v.position[1], v.heading, v.speed,
                     v.LENGTH + C.EGO_MARGIN[0], v.WIDTH + C.EGO_MARGIN[1]])
    return np.array(out, np.float32)


def plan(env, P):
    """P: (FUTURE, NX, NY) occupancy probabilities. Returns (action index, info dict)."""
    u = env.unwrapped
    ego, idx = u.vehicle, u.action_type.actions_indexes
    e0 = ego_state(env)
    origin = ego.position.copy()
    disc = C.RISK_DISCOUNT ** np.arange(C.FUTURE)
    best, info = None, {}
    for name in CANDIDATES:
        traj = rollout(ego, name)
        risk_k = np.zeros(C.FUTURE, np.float32)
        for k in range(C.FUTURE):
            foot = rasterize(traj[k:k + 1], origin_at(e0, k + 1)).astype(bool)
            risk_k[k] = min(1.0, float(P[k][foot].sum()) / C.OVERLAP_CELLS)
        risk = float((risk_k * disc).max())
        progress = float((traj[-1, 0] - origin[0]) / (C.TARGET_SPEED * C.FUTURE * C.DT))
        cost = C.RISK_WEIGHT * risk - progress + (C.LANE_CHANGE_COST if "LANE" in name else 0.0)
        info[name] = {"risk": risk, "progress": progress, "cost": cost, "traj": traj}
        if best is None or cost < info[best]["cost"]:
            best = name
    return idx[best], best, info
