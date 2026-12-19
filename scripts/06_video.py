"""Step 6: demo GIF. Top: the simulator. Bottom: what the world model predicts for the next
2 s (brighter = sooner), the planner's chosen 2 s path (cyan) and the rejected options (grey)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E402
import argparse
import imageio.v2 as imageio
import matplotlib
import numpy as np
from owm import config as C
from owm.env import ACTIONS, ego_state, make_env
from owm.model import load
from owm.planner import plan
from owm.predictors import ConstantVelocity, History, Learned, NoPrediction, Oracle
from owm.raster import origin_at

SX, SY = 6, 4                       # pixels per cell in the occupancy panel
CMAP = matplotlib.colormaps["magma"]


def cell(x, y):
    """Metres (frame coordinates) -> pixel (col, row); y grows downwards, as in the simulator view."""
    return int((x - C.X_RANGE[0]) / C.RES_X * SX), int((y - C.Y_RANGE[0]) / C.RES_Y * SY)


def panel(P, info, best, e0, road):
    w = (np.arange(C.FUTURE, 0, -1) / C.FUTURE)[:, None, None]          # sooner = brighter
    heat = (P * w).max(0)
    img = (CMAP(np.clip(heat.T, 0, 1))[..., :3] * 255).astype(np.uint8)
    img[(road.T == 0) & (heat.T < 0.05)] = (25, 25, 25)
    img = np.repeat(np.repeat(img, SY, 0), SX, 1)
    for name, d in info.items():
        col = (0, 220, 255) if name == best else (120, 120, 120)
        for k, (x, y) in enumerate(d["traj"][:, :2]):
            o = origin_at(e0, k + 1)
            c, r = cell(x - o[0], y - o[1])
            r0, c0 = max(r - 2, 0), max(c - 2, 0)
            img[r0:r + 3, c0:c + 3] = col
    c, r = cell(0, 0)
    img[r - 4:r + 5, c - 10:c + 11] = (0, 255, 120)                    # ego now
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3007)
    ap.add_argument("--density", default="dense")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--predictor", default="world_model",
                    choices=["world_model", "constant_velocity", "no_prediction", "oracle"])
    ap.add_argument("--out", default=None, help="output GIF path (default results/demo_<predictor>_<density>.gif)")
    args = ap.parse_args()
    from owm.raster import road_mask
    env = make_env(density=C.DENSITIES[args.density], render_mode="rgb_array")
    env.reset(seed=args.seed)
    pred = {"world_model": lambda: Learned(load()), "constant_velocity": ConstantVelocity,
            "no_prediction": NoPrediction, "oracle": Oracle}[args.predictor]()
    hist = History(); hist.push(env)
    frames = []
    for _ in range(int(args.seconds * C.POLICY_FREQ)):
        if hist.ready():
            P = pred(env, hist)
            e0 = ego_state(env)
            a, best, info = plan(env, P)
            sim = env.render()
            pan = panel(P, info, best, e0, road_mask(e0[1]))
            W = max(sim.shape[1], pan.shape[1])
            pad = lambda im: np.pad(im, ((0, 0), (0, W - im.shape[1]), (0, 0)))
            frames.append(np.concatenate([pad(sim), np.full((6, W, 3), 255, np.uint8), pad(pan)], 0))
        else:
            a = ACTIONS(env)["IDLE"]
        _, _, term, trunc, info_env = env.step(a)
        hist.push(env)
        if term or trunc:
            break
    C.RESULTS_DIR.mkdir(exist_ok=True)
    out = pathlib.Path(args.out) if args.out else C.RESULTS_DIR / f"demo_{args.predictor}_{args.density}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, duration=1000 / C.POLICY_FREQ, loop=0)
    print(f"{len(frames)} frames -> {out}, crashed={info_env.get('crashed')}")


if __name__ == "__main__":
    main()
