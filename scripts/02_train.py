"""Step 2: train the occupancy world model (binary cross-entropy per cell and per future frame)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E402
import argparse
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from owm import config as C
from owm.data import Batches
from owm.model import OccupancyWorldModel, count_params, device


def load_split(name):
    return dict(np.load(C.DATA_DIR / f"samples_{name}.npz"))


@torch.no_grad()
def iou_per_horizon(model, d, dev):
    model.eval()
    inter = np.zeros(C.FUTURE); union = np.zeros(C.FUTURE)
    for x, y in Batches(d, batch=64, shuffle=False):
        p = torch.sigmoid(model(x.to(dev))).cpu() > 0.5
        t = y > 0.5
        inter += (p & t).sum((0, 2, 3)).numpy(); union += (p | t).sum((0, 2, 3)).numpy()
    return inter / np.maximum(union, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = device()
    train, val = load_split("train"), load_split("val")
    model = OccupancyWorldModel().to(dev)
    print(f"device {dev}, params {count_params(model):,}, train {len(train['ego_y'])}, val {len(val['ego_y'])}")
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=1e-4)
    batches = Batches(train)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, C.LR, total_steps=args.epochs * len(batches))
    pw = torch.tensor(C.POS_WEIGHT, device=dev)
    C.MODEL_DIR.mkdir(exist_ok=True); C.RESULTS_DIR.mkdir(exist_ok=True)
    best, log = -1.0, []
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in batches:
            x, y = x.to(dev), y.to(dev)
            loss = F.binary_cross_entropy_with_logits(model(x), y, pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        iou = iou_per_horizon(model, val, dev)
        log.append({"epoch": ep + 1, "loss": tot / len(batches), "val_iou_mean": float(iou.mean()),
                    "val_iou_1s": float(iou[4]), "val_iou_2s": float(iou[-1]), "sec": time.time() - t0})
        print(json.dumps(log[-1]))
        if iou.mean() > best:
            best = iou.mean()
            torch.save(model.state_dict(), C.MODEL_DIR / "world_model.pt")
    json.dump(log, open(C.RESULTS_DIR / "train_log.json", "w"), indent=1)
    print(f"best val mean IoU {best:.3f} -> models/world_model.pt")


if __name__ == "__main__": 
    main()
