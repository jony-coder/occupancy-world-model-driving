"""Step 4: let the planner drive with each occupancy predictor on unseen scenarios.

Same seeds -> same traffic for every predictor, so differences come from the predictor alone.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E402
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from owm import config as C
from owm.env import ACTIONS, make_env
from owm.model import load
from owm.planner import plan
from owm.predictors import ConstantVelocity, History, Learned, NoPrediction, Oracle, timed


def episode(env, seed, predictor):
    env.reset(seed=seed)
    idle = ACTIONS(env)["IDLE"]
    hist = History(); hist.push(env)
    speeds, lanes, choices, pred_ms = [], [], [], []
    info = {"crashed": False}
    while True:
        v = env.unwrapped.vehicle
        lanes.append(v.lane_index[2])
        if hist.ready():
            P, ms = timed(predictor, env, hist)
            a, name, _ = plan(env, P)
            pred_ms.append(ms); choices.append(name)
        else:                                   # first 0.6 s: fill the history
            a = idle
        _, _, term, trunc, info = env.step(a)
        hist.push(env)
        speeds.append(info["speed"])
        if term or trunc:
            break
    sp = np.array(speeds)
    acc = np.diff(sp) / C.DT
    jerk = np.diff(acc) / C.DT
    v = env.unwrapped.vehicle
    return {"seed": seed, "crashed": bool(info["crashed"]), "survival_s": len(sp) * C.DT,
            "success": (not info["crashed"]) and v.on_road and len(sp) * C.DT >= C.EPISODE_SECONDS - 1e-6,
            "mean_speed": float(sp.mean()), "jerk_rms": float(np.sqrt((jerk ** 2).mean())) if len(jerk) else 0.0,
            "lane_changes": int(np.sum(np.diff(lanes) != 0)), "predict_ms": float(np.mean(pred_ms)) if pred_ms else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=len(C.CLOSED_LOOP_SEEDS))
    ap.add_argument("--predictors", nargs="+",
                    default=["no_prediction", "constant_velocity", "world_model", "oracle"])
    ap.add_argument("--densities", nargs="+", default=list(C.DENSITIES))
    args = ap.parse_args()
    torch.set_num_threads(1)                     # fair, deployment-style latency
    seeds = list(C.CLOSED_LOOP_SEEDS)[:args.episodes]
    makers = {"no_prediction": NoPrediction, "constant_velocity": ConstantVelocity,
              "world_model": lambda: Learned(load()), "oracle": Oracle}
    C.RESULTS_DIR.mkdir(exist_ok=True)
    out = C.RESULTS_DIR / "closed_loop.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["predictor"], r["density"], r["seed"]) for r in rows}
    for dens in args.densities:
        env = make_env(density=C.DENSITIES[dens])
        for name in args.predictors:
            pred = makers[name]()
            for s in tqdm(seeds, desc=f"{dens}/{name}"):
                if (name, dens, s) in done:
                    continue
                r = episode(env, s, pred); r.update(predictor=name, density=dens)
                rows.append(r)
                pd.DataFrame(rows).to_csv(out, index=False)   # save as we go (safe to stop and resume)
    df = pd.DataFrame(rows)
    summary = df.groupby(["density", "predictor"]).agg(
        episodes=("seed", "count"), success=("success", "mean"), crash_rate=("crashed", "mean"),
        mean_speed=("mean_speed", "mean"), jerk_rms=("jerk_rms", "mean"),
        lane_changes=("lane_changes", "mean"), predict_ms=("predict_ms", "mean")).round(3)
    summary.to_csv(C.RESULTS_DIR / "closed_loop_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
