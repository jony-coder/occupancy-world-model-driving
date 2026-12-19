"""Dashboard: results, a forecast explorer, and videos of the planner driving with each predictor.

Run:  streamlit run app.py
"""
import importlib.util
import pickle
import subprocess
import sys
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from owm import config as C
from owm.data import model_input, sample_at
from owm.model import load
from owm.raster import constant_velocity, frozen

st.set_page_config(page_title="Occupancy World Model Driving", layout="wide")
st.title("Predictive occupancy world model for end-to-end driving")
st.caption("Does forecasting where other cars will be make a planner safer, and do better forecasts mean safer driving?")
R = C.RESULTS_DIR
ORDER = ["no_prediction", "constant_velocity", "world_model", "oracle"]
LABEL = {"no_prediction": "No prediction", "constant_velocity": "Constant velocity",
         "world_model": "World model (learned)", "oracle": "Oracle (ego keeps lane)"}
CMAP = matplotlib.colormaps["magma"]


def to_image(grid, scale=(5, 4)):
    """(NX, NY) values in [0, 1] -> RGB image, x to the right, y downwards (as in the simulator)."""
    img = (CMAP(np.clip(np.asarray(grid, np.float32).T, 0, 1))[..., :3] * 255).astype(np.uint8)
    img = np.repeat(np.repeat(img, scale[1], 0), scale[0], 1)
    c = int(-C.X_RANGE[0] / C.RES_X * scale[0]); r = int(-C.Y_RANGE[0] / C.RES_Y * scale[1])
    img[r - 3:r + 4, c - 8:c + 9] = (0, 230, 120)          # ego (green)
    return img


def iou(p, t):
    p, t = p > 0.5, t.astype(bool)
    return (p & t).sum() / max((p | t).sum(), 1)


@st.cache_resource
def world_model():
    return load()


@st.cache_data
def test_episodes():
    path = C.DATA_DIR / "episodes_test.pkl"
    if path.exists():
        return pickle.load(open(path, "rb")), "recorded test split"
    # No data folder (e.g. a fresh clone): drive three unseen test scenarios now, without graphics.
    spec = importlib.util.spec_from_file_location("collect", C.ROOT / "scripts" / "01_collect.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    from owm.env import make_env
    env, rng = make_env(), np.random.default_rng(0)
    return [mod.run_episode(env, s, rng) for s in list(C.TEST_SEEDS)[:3]], "3 freshly simulated test scenarios"


tab_res, tab_fc, tab_drive = st.tabs(["📊 Results", "🔮 Forecast explorer", "🎥 Watch them drive"])

# ---------------------------------------------------------------- results
with tab_res:
    if (R / "closed_loop.csv").exists():
        cl = pd.read_csv(R / "closed_loop.csv")
        n = cl.groupby("predictor").seed.count()
        crashes = cl.groupby("predictor").crashed.sum()
        cols = st.columns(4)
        for c, name in zip(cols, [p for p in ORDER if p in crashes]):
            c.metric(f"{LABEL[name]}: crashes", f"{int(crashes[name])} / {int(n[name])}")
        st.caption("Unseen scenarios, normal + dense traffic. Every predictor drives the same traffic (same seeds).")
    else:
        st.info("Run scripts 01–05 first.")
    if (R / "closed_loop_summary.csv").exists():
        st.subheader("Closed-loop driving")
        st.dataframe(pd.read_csv(R / "closed_loop_summary.csv"), width="stretch", hide_index=True)
    if (R / "closed_loop.png").exists():
        st.image(str(R / "closed_loop.png"), width="stretch")
    if (R / "forecast_iou.csv").exists():
        st.subheader("Open-loop forecast quality (IoU)")
        fc = pd.read_csv(R / "forecast_iou.csv")
        left, right = st.columns([2, 3])
        left.dataframe(fc.pivot(index="horizon_s", columns="predictor", values="iou").round(3), width="stretch")
        if (R / "forecast_iou.png").exists():
            right.image(str(R / "forecast_iou.png"), width="stretch")
        st.markdown("**Better forecasts did not mean safer driving:** constant velocity forecast more accurately "
                    "than the world model, yet crashed more. See the README for the statistics.")
    if (R / "closed_loop_stats.csv").exists():
        with st.expander("Is it noise? Paired bootstrap vs constant velocity (95% CI)"):
            st.dataframe(pd.read_csv(R / "closed_loop_stats.csv").round(3), width="stretch", hide_index=True)

# ---------------------------------------------------------------- forecast explorer
with tab_fc:
    if not (C.MODEL_DIR / "world_model.pt").exists():
        st.info("Train the world model first (scripts/02_train.py).")
    else:
        eps, source = test_episodes()
        st.write(f"Pick a moment in an unseen scenario ({source}) and compare forecasts with what really happened. "
                 "Green = ego. Brighter = more likely occupied. Grid: 40 m behind to 80 m ahead, ±14 m sideways, "
                 "moving with the ego's current velocity.")
        a, b, c = st.columns(3)
        ei = a.selectbox("Scenario", range(len(eps)), format_func=lambda i: f"seed {eps[i]['seed']}")
        ep = eps[ei]
        t = b.slider("Time (s)", (C.PAST - 1) * C.DT, (len(ep["ego"]) - C.FUTURE - 1) * C.DT,
                     (C.PAST - 1) * C.DT, C.DT, format="%.1f")
        k = c.select_slider("Forecast horizon (s)", [round((i + 1) * C.DT, 1) for i in range(C.FUTURE)], 2.0)
        ti, ki = int(round(t / C.DT)), int(round(k / C.DT)) - 1
        past, fut, y = sample_at(ep, ti)
        with torch.no_grad():
            wm = torch.sigmoid(world_model()(model_input(past[None], y)))[0].numpy()
        cv = constant_velocity(ep["others"][ti], ep["ego"][ti])
        fr = frozen(ep["others"][ti], ep["ego"][ti])
        panels = [("Input: last 0.6 s", past.max(0) * 0.5 + past[-1] * 0.5, None),
                  (f"Truth at +{k:.1f} s", fut[ki], None),
                  ("No prediction", fr[ki], iou(fr[ki], fut[ki])),
                  ("Constant velocity (true velocities)", cv[ki], iou(cv[ki], fut[ki])),
                  ("World model (probability)", wm[ki], iou(wm[ki], fut[ki]))]
        for row in (panels[:2], panels[2:]):
            cols = st.columns(3)
            for col, (title, grid, score) in zip(cols, row):
                col.image(to_image(grid), caption=title + ("" if score is None else f" · IoU {score:.2f}"),
                          width="stretch")

# ---------------------------------------------------------------- watch them drive
with tab_drive:
    if not (R / "closed_loop.csv").exists():
        st.info("Run scripts/04_closed_loop.py first.")
    else:
        cl = pd.read_csv(R / "closed_loop.csv")
        a, b = st.columns([1, 3])
        dens = a.radio("Traffic", list(C.DENSITIES), horizontal=True)
        only = b.checkbox("Only scenarios where at least one predictor crashed", value=True)
        grid = cl[cl.density == dens].pivot_table(index="seed", columns="predictor", values="crashed", aggfunc="max").astype(int)
        grid = grid[[p for p in ORDER if p in grid]]
        if only:
            grid = grid[grid.sum(1) > 0]
        st.dataframe(grid.replace({1: "💥 crash", 0: "✓"}).rename(columns=LABEL),
                     width="stretch", height=min(400, 38 + 35 * len(grid)))
        a, b, c = st.columns([1, 2, 1])
        seed = a.selectbox("Scenario (seed)", list(grid.index) or list(C.CLOSED_LOOP_SEEDS))
        picks = b.multiselect("Predictors", ORDER, default=["constant_velocity", "world_model"], format_func=LABEL.get)
        secs = c.slider("Seconds", 5, C.EPISODE_SECONDS, 15)
        st.caption("Top: simulator. Bottom: predicted occupancy for the next 2 s (brighter = sooner), "
                   "chosen 2 s path in cyan, rejected options in grey. The oracle is slow (~1 s per frame).")
        if st.button("▶ Record & play", type="primary", disabled=not picks):
            outs = []
            for p in picks:
                out = R / "videos" / f"{dens}_seed{seed}_{p}_{secs}s.gif"
                if not out.exists():
                    # Separate process: on macOS the simulator's graphics (pygame/SDL) crash Python
                    # if they start inside Streamlit's background thread.
                    with st.spinner(f"{LABEL[p]} driving scenario {seed}…"):
                        res = subprocess.run([sys.executable, str(C.ROOT / "scripts" / "06_video.py"),
                                              "--seed", str(seed), "--density", dens, "--predictor", p,
                                              "--seconds", str(secs), "--out", str(out)],
                                             capture_output=True, text=True, cwd=C.ROOT)
                    if res.returncode != 0:
                        st.error(f"{LABEL[p]} failed:\n{res.stderr[-1500:]}")
                        continue
                outs.append((p, out))
            for p, out in outs:
                crashed = bool(cl[(cl.density == dens) & (cl.seed == seed) & (cl.predictor == p)].crashed.any())
                st.markdown(f"**{LABEL[p]}** · {'💥 crashed in the evaluation run' if crashed else '✓ no crash in the evaluation run'}")
                st.image(str(out), width="stretch")
