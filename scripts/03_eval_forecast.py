"""Step 3: open-loop forecast quality on unseen test episodes.

Compares the learned world model with two physics baselines at every horizon (0.2 s ... 2.0 s):
  no_prediction     : the other cars stay where they are now (frozen world)
  constant_velocity : each car keeps its *true* current speed and heading (privileged)
  world_model       : learned, sees only the last 4 occupancy frames
Metrics: IoU at threshold 0.5 and soft IoU (uses the probabilities directly).
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E402
import pickle
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from owm import config as C
from owm.data import model_input, sample_at
from owm.model import load
from owm.raster import constant_velocity, frozen


def main():
    eps = pickle.load(open(C.DATA_DIR / "episodes_test.pkl", "rb"))
    model = load()
    acc = {k: {"i": np.zeros(C.FUTURE), "u": np.zeros(C.FUTURE), "si": np.zeros(C.FUTURE), "su": np.zeros(C.FUTURE)}
           for k in ["no_prediction", "constant_velocity", "world_model"]}

    def add(name, p, t):
        a = acc[name]
        a["i"] += ((p > 0.5) & t).sum((1, 2)); a["u"] += ((p > 0.5) | t).sum((1, 2))
        a["si"] += (p * t).sum((1, 2)); a["su"] += (p + t - p * t).sum((1, 2))

    with torch.no_grad():
        for ep in tqdm(eps):
            for t in range(C.PAST - 1, len(ep["ego"]) - C.FUTURE, C.SAMPLE_STRIDE):
                past, fut, ego_y = sample_at(ep, t)
                truth = fut.astype(bool)
                add("no_prediction", frozen(ep["others"][t], ep["ego"][t]).astype(np.float32), truth)
                add("constant_velocity", constant_velocity(ep["others"][t], ep["ego"][t]).astype(np.float32), truth)
                p = torch.sigmoid(model(model_input(past[None], ego_y)))[0].numpy()
                add("world_model", p, truth)
    rows = []
    for name, a in acc.items():
        for k in range(C.FUTURE):
            rows.append({"predictor": name, "horizon_s": round((k + 1) * C.DT, 1),
                         "iou": a["i"][k] / a["u"][k], "soft_iou": a["si"][k] / a["su"][k]})
    df = pd.DataFrame(rows)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(C.RESULTS_DIR / "forecast_iou.csv", index=False)
    wide = df.pivot(index="horizon_s", columns="predictor", values="iou").round(3)
    print("IoU@0.5 by horizon\n", wide.to_string())
    print("\nmean IoU:", df.groupby("predictor")["iou"].mean().round(3).to_dict())
    print("mean soft IoU:", df.groupby("predictor")["soft_iou"].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
