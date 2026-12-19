"""Occupancy predictors the planner can use. Each returns P (FUTURE, NX, NY) in [0, 1],
the probability that another car occupies each cell, in the motion-compensated frames of t0."""
import copy
import time
from collections import deque
import numpy as np
import torch
from . import config as C
from .data import model_input, past_frames
from .env import ego_state, others_state
from .raster import constant_velocity, frozen, origin_at, rasterize


class History:
    """Keeps the last PAST states of the other cars (world frame)."""
    def __init__(self):
        self.buf = deque(maxlen=C.PAST)

    def push(self, env):
        self.buf.append(others_state(env))

    def ready(self):
        return len(self.buf) == C.PAST


class NoPrediction:
    """Reactive baseline: assumes the world stays frozen as it is now."""
    name = "no_prediction"

    def __call__(self, env, hist):
        return frozen(hist.buf[-1], ego_state(env)).astype(np.float32)


class ConstantVelocity:
    """Physics baseline: every car keeps its true current speed and heading (privileged velocity)."""
    name = "constant_velocity"

    def __call__(self, env, hist):
        return constant_velocity(hist.buf[-1], ego_state(env)).astype(np.float32)


class Learned:
    """The occupancy world model (sees only the past occupancy frames, no velocities)."""
    name = "world_model"

    def __init__(self, model, dev="cpu"):
        self.model, self.dev = model, dev

    @torch.no_grad()
    def __call__(self, env, hist):
        ego = ego_state(env)
        past = past_frames(list(hist.buf), ego)[None]
        x = model_input(past, ego[1]).to(self.dev)
        return torch.sigmoid(self.model(x))[0].cpu().numpy()


class Oracle:
    """Upper bound: copies the simulator and plays the true future (ego keeps its lane and speed)."""
    name = "oracle"

    def __call__(self, env, hist):
        u = env.unwrapped
        sim = copy.deepcopy(u)
        idle = u.action_type.actions_indexes["IDLE"]
        ego = ego_state(env)
        out = np.zeros((C.FUTURE, C.NX, C.NY), np.float32)
        for k in range(C.FUTURE):
            sim._simulate(idle)
            st = np.array([[v.position[0], v.position[1], v.heading, v.speed, v.LENGTH, v.WIDTH]
                           for v in sim.road.vehicles if v is not sim.vehicle], np.float32)
            out[k] = rasterize(st, origin_at(ego, k + 1))
        return out


def timed(pred, env, hist):
    t = time.perf_counter()
    P = pred(env, hist)
    return P, (time.perf_counter() - t) * 1e3
