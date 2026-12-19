import gymnasium as gym
import highway_env  # noqa: F401  (registers the environments)
import numpy as np
from . import config as C


def make_env(density=1.0, render_mode=None):
    cfg = {
        "observation": {"type": "Kinematics"},     # unused: the predictors read vehicle states
        "action": {"type": "DiscreteMetaAction", "target_speeds": list(C.EGO_SPEEDS)},
        "simulation_frequency": C.SIM_FREQ,
        "policy_frequency": C.POLICY_FREQ,
        "duration": C.EPISODE_SECONDS,
        "lanes_count": C.LANES,
        "vehicles_count": C.VEHICLES,
        "vehicles_density": density,
        "offscreen_rendering": True,
    }
    if render_mode:
        cfg.update({"screen_width": 900, "screen_height": 220, "scaling": 5.0,
                    "centering_position": [0.3, 0.5]})
    return gym.make("highway-v0", config=cfg, render_mode=render_mode)


def ACTIONS(env):
    """Meta-action name -> index, e.g. {'LANE_LEFT': 0, 'IDLE': 1, ...}."""
    return dict(env.unwrapped.action_type.actions_indexes)


def others_state(env):
    """(N, 6) array of the other vehicles: x, y, heading, speed, length, width (world frame)."""
    u = env.unwrapped
    return np.array([[v.position[0], v.position[1], v.heading, v.speed, v.LENGTH, v.WIDTH]
                     for v in u.road.vehicles if v is not u.vehicle], dtype=np.float32)


def ego_state(env):
    v = env.unwrapped.vehicle
    return np.array([v.position[0], v.position[1], v.heading, v.speed, v.LENGTH, v.WIDTH], dtype=np.float32)
