"""Step 1: drive highway-env with a random-ish ego and record every vehicle's state.

We only learn how the *other* cars move, so the ego just needs to create varied situations.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E402
import argparse
import pickle
import numpy as np
from tqdm import tqdm
from owm import config as C
from owm.data import build
from owm.env import ACTIONS, ego_state, make_env, others_state


def gap(ego, others, lane_y, behind=8.0):
    """Free distance ahead of the ego in the lane centred at lane_y (inf if empty).
    Returns -1 if a car sits beside / just behind the ego in that lane."""
    same = np.abs(others[:, 1] - lane_y) < 2.0
    dx = others[same, 0] - ego[0]
    if np.any((dx > -behind) & (dx < 6.0)):
        return -1.0
    ahead = dx[dx >= 6.0]
    return float(ahead.min()) if len(ahead) else np.inf


def safe_random(env, rng, names, probs):
    """Random meta-actions, vetoed when they would obviously crash."""
    idx = ACTIONS(env)
    ego, oth = ego_state(env), others_state(env)
    lane_y = round(ego[1] / C.LANE_WIDTH) * C.LANE_WIDTH
    a = rng.choice(names, p=probs)
    if a in ("LANE_LEFT", "LANE_RIGHT"):
        ty = lane_y + (-C.LANE_WIDTH if a == "LANE_LEFT" else C.LANE_WIDTH)
        if not (0 <= ty <= C.LANE_WIDTH * (C.LANES - 1)) or gap(ego, oth, ty) < 2.0 * ego[3] * 0.5:
            a = "IDLE"
    ahead = gap(ego, oth, lane_y, behind=0.0)
    if 0 <= ahead < 1.2 * ego[3]:   # closer than ~1.2 s headway: brake
        a = "SLOWER"
    return idx[a]


def run_episode(env, seed, rng):
    env.reset(seed=seed)
    idx = ACTIONS(env)
    names, probs = zip(*C.COLLECT_PROBS.items())
    ego, others = [ego_state(env)], [others_state(env)]
    while True:
        a = safe_random(env, rng, names, probs)
        _, _, term, trunc, _ = env.step(a)
        ego.append(ego_state(env)); others.append(others_state(env))
        if term or trunc:
            break
    return {"seed": seed, "ego": np.stack(ego), "others": np.stack(others)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny run to check everything works")
    ap.add_argument("--rebuild", action="store_true", help="re-make samples from saved episodes (no driving)")
    ap.add_argument("--train-eps", type=int, default=None, help="use only the first N training seeds")
    args = ap.parse_args()
    splits = {"train": C.TRAIN_SEEDS, "val": C.VAL_SEEDS, "test": C.TEST_SEEDS}
    if args.quick:
        splits = {k: list(v)[:3] for k, v in splits.items()}
    if args.train_eps:
        splits["train"] = list(C.TRAIN_SEEDS)[:args.train_eps]
    C.DATA_DIR.mkdir(exist_ok=True)
    env = make_env(density=C.DENSITIES["normal"])
    for name, seeds in splits.items():
        if args.rebuild:
            eps = pickle.load(open(C.DATA_DIR / f"episodes_{name}.pkl", "rb"))
        else:
            rng = np.random.default_rng(list(seeds)[0])
            eps = [run_episode(env, s, rng) for s in tqdm(seeds, desc=name)]
            with open(C.DATA_DIR / f"episodes_{name}.pkl", "wb") as f:
                pickle.dump(eps, f)
        d = build(eps)
        np.savez_compressed(C.DATA_DIR / f"samples_{name}.npz", **d)
        steps = sum(len(e["ego"]) for e in eps)
        print(f"{name}: {len(eps)} episodes, {steps} steps, {len(d['ego_y'])} samples, "
              f"occupied cells {np.unpackbits(d['future'][:200]).mean():.3%}")


if __name__ == "__main__":
    main()
