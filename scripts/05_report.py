"""Step 5: statistics, figures and a markdown summary from results/*.csv.

Closed-loop differences are tested with a paired bootstrap over the shared scenarios
(same seed = same traffic for every predictor), 95% confidence intervals.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E402
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from owm import config as C
from owm.data import model_input, sample_at
from owm.model import load
from owm.raster import constant_velocity

ORDER = ["no_prediction", "constant_velocity", "world_model", "oracle"]
LABEL = {"no_prediction": "No prediction", "constant_velocity": "Constant velocity",
         "world_model": "World model (learned)", "oracle": "Oracle (true future, ego keeps lane)"}
COLOR = {"no_prediction": "#9aa0a6", "constant_velocity": "#e8a33d", "world_model": "#3b6fd6", "oracle": "#2f9e6e"}
METRICS = ["success", "crashed", "mean_speed", "jerk_rms", "lane_changes"]


def paired_bootstrap(a, b, n=10000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return d.mean(), lo, hi


def stats(df, ref="constant_velocity"):
    rows = []
    for dens, g in df.groupby("density"):
        base = g[g.predictor == ref].set_index("seed")
        for name in [p for p in ORDER if p in set(g.predictor) and p != ref]:
            other = g[g.predictor == name].set_index("seed")
            seeds = base.index.intersection(other.index)
            for m in METRICS:
                d, lo, hi = paired_bootstrap(other.loc[seeds, m], base.loc[seeds, m])
                rows.append({"density": dens, "predictor": name, "vs": ref, "metric": m, "n": len(seeds),
                             "diff": d, "ci_low": lo, "ci_high": hi, "significant": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def fig_iou(fc, out):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for name in [p for p in ORDER if p in set(fc.predictor)]:
        g = fc[fc.predictor == name]
        ax.plot(g.horizon_s, g.iou, "o-", ms=3.5, color=COLOR[name], label=LABEL[name])
    ax.set_xlabel("Forecast horizon (s)"); ax.set_ylabel("IoU (threshold 0.5)")
    ax.set_title("Occupancy forecast quality, unseen test episodes"); ax.grid(alpha=0.3); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_closed_loop(summary, out):
    dens = list(summary.index.get_level_values(0).unique())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (col, title) in zip(axes, [("crash_rate", "Crash rate (lower is better)"),
                                       ("mean_speed", "Mean speed, m/s"),
                                       ("jerk_rms", "Jerk RMS, m/s³ (lower is smoother)")]):
        names = [p for p in ORDER if p in set(summary.index.get_level_values(1))]
        w = 0.8 / len(names)
        for i, name in enumerate(names):
            vals = [summary.loc[(d, name), col] if (d, name) in summary.index else np.nan for d in dens]
            ax.bar(np.arange(len(dens)) + i * w, vals, w, color=COLOR[name], label=LABEL[name])
        ax.set_xticks(np.arange(len(dens)) + w * (len(names) - 1) / 2, [f"{d} traffic" for d in dens])
        ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_examples(out, n=3):
    eps = pickle.load(open(C.DATA_DIR / "episodes_test.pkl", "rb"))
    model = load()
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(n, 4, figsize=(11, 1.9 * n))
    ext = [C.X_RANGE[0], C.X_RANGE[1], C.Y_RANGE[1], C.Y_RANGE[0]]   # y grows downwards, as in the simulator
    for r in range(n):
        ep = eps[rng.integers(len(eps))]
        t = int(rng.integers(C.PAST - 1, len(ep["ego"]) - C.FUTURE))
        past, fut, y = sample_at(ep, t)
        with torch.no_grad():
            p = torch.sigmoid(model(model_input(past[None], y)))[0].numpy()
        cv = constant_velocity(ep["others"][t], ep["ego"][t])
        k = C.FUTURE - 1
        panels = [(past.max(0) * 0.5 + past[-1] * 0.5, "Input: last 0.6 s"), (fut[k], "Truth at +2.0 s"),
                  (cv[k], "Constant velocity +2.0 s"), (p[k], "World model +2.0 s (probability)")]
        for c, (img, title) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img.T, origin="upper", extent=ext, cmap="magma", vmin=0, vmax=1, aspect="auto")
            ax.plot(0, 0, "c>", ms=6)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def main():
    R = C.RESULTS_DIR
    lines = ["# Results\n"]
    if (R / "forecast_iou.csv").exists():
        fc = pd.read_csv(R / "forecast_iou.csv")
        fig_iou(fc, R / "forecast_iou.png")
        t = fc[fc.horizon_s.isin([0.4, 1.0, 2.0])].pivot(index="predictor", columns="horizon_s", values="iou")
        t["mean_iou"] = fc.groupby("predictor")["iou"].mean()
        t["mean_soft_iou"] = fc.groupby("predictor")["soft_iou"].mean()
        lines += ["## Open-loop forecast (IoU)\n", t.round(3).to_markdown(), "\n"]
        if (C.DATA_DIR / "episodes_test.pkl").exists():
            fig_examples(R / "forecast_examples.png")
    if (R / "closed_loop.csv").exists():
        df = pd.read_csv(R / "closed_loop.csv")
        summary = pd.read_csv(R / "closed_loop_summary.csv", index_col=[0, 1])
        fig_closed_loop(summary, R / "closed_loop.png")
        st = stats(df)
        st.to_csv(R / "closed_loop_stats.csv", index=False)
        lines += ["## Closed loop\n", summary.to_markdown(), "\n",
                  "## Paired bootstrap vs constant velocity (95% CI)\n",
                  st.round(3).to_markdown(index=False), "\n"]
    (R / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
