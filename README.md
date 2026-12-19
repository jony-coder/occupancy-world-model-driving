# Occupancy World Model for End-to-End Driving

**Does forecasting where other cars will be make a driving planner safer, and do better forecasts mean safer driving?**

A small, fully reproducible study in [highway-env](https://github.com/Farama-Foundation/HighwayEnv):

1. **Predictive occupancy world model.** A U-Net (1.9 M parameters, PyTorch) takes the last 0.6 s of bird's-eye occupancy (4 frames) plus the drivable-area mask and forecasts the occupancy of all other vehicles for the next **2 s** (10 frames, one every 0.2 s), as a probability per cell.
2. **Planning on predicted occupancy.** At every decision (5 Hz) the ego rolls out five manoeuvres (keep lane, change left or right, speed up, slow down) for 2 s, overlays its footprint on the forecast, and picks the lowest cost: collision risk (sooner counts more) minus progress, plus a small lane-change cost.
3. **Closed-loop evaluation.** The same planner drives 50 unseen scenarios at two traffic densities with four interchangeable predictors:

| Predictor | What it knows |
|---|---|
| No prediction | Other cars stay where they are now (reactive / frozen world) |
| Constant velocity | Every car keeps its **true** current speed and heading (privileged physics baseline) |
| **World model (learned)** | Only the last 4 occupancy frames; no velocities, no IDs |
| Oracle | Copies the simulator and plays the true future, assuming the ego keeps its lane and speed |

Every predictor sees the same traffic (same seeds), so closed-loop differences come from the predictor alone. They are tested with paired bootstrap 95% confidence intervals.

![demo](results/demo_world_model_dense.gif)

## Design notes

- **Ego-motion-compensated grids.** Frame *k* is centred where the ego would be at t0 + k·0.2 s if it kept its current velocity (road-aligned, 120 × 56 cells, 1 m × 0.5 m, from 40 m behind to 80 m ahead and ±14 m lateral). Other cars then move only by their speed *relative* to the ego, a few cells per frame. In a fixed t0 frame they move up to 50 cells in 2 s. In a development run (30 training episodes), the fixed-frame model reached only 0.01 validation IoU at 2 s after 6 epochs; the motion-compensated one reached 0.28 after 2.
- **Persistence prior + learned residual.** The network's logits are added to a learnable per-horizon bias on the current frame ("each car keeps its position relative to the ego"), so it only learns the corrections. In the same development run this raised mean test IoU from 0.59 to 0.68 with fewer epochs (5 vs 8).
- **Risk as expected overlap.** Collision risk at each step is the summed occupancy probability under the ego footprint divided by 4 cells, capped at 1, so a sharp forecast and a spread-out one with the same probability mass give the same risk. Using the single highest cell instead made the planner underestimate risk from the learned (softer) forecasts.
- **Learning other agents only.** Training data comes from a randomised but safety-vetoed ego, because the world model has to learn how *other* traffic (IDM + MOBIL) moves, not how the ego drives. Forecasts are not conditioned on the ego's plan (a stated limitation: other cars do react to the ego).
- **Open-loop vs closed-loop.** IoU measures the whole grid equally. The planner only cares about cells its own footprint might enter. Comparing both tests whether forecast accuracy predicts driving safety, a question that motivated my [efficient-e2e-driving](https://github.com/jony-coder/efficient-e2e-driving) project, where open-loop metrics misranked compressed driving models.

## Results

Full tables: [`results/summary.md`](results/summary.md). Single training seed (15 epochs, best validation mean IoU 0.70).

### 1. Forecast quality (open loop, 30 unseen test episodes)

| Predictor | IoU at 0.4 s | IoU at 1.0 s | IoU at 2.0 s | Mean IoU |
|---|---|---|---|---|
| No prediction | 0.00 | 0.00 | 0.00 | 0.01 |
| Constant velocity (true velocities) | 0.96 | 0.86 | 0.76 | 0.86 |
| **World model (learned)** | 0.81 | 0.69 | 0.53 | 0.68 |

![forecast IoU](results/forecast_iou.png)
![forecast examples](results/forecast_examples.png)

### 2. Driving (closed loop, 50 unseen scenarios per density, same traffic for every predictor)

| Density | Predictor | Crash rate | Mean speed (m/s) | Jerk RMS (m/s³) | Lane changes | Forecast time (ms, 1 CPU thread) |
|---|---|---|---|---|---|---|
| normal | No prediction | 0.62 | 25.0 | 26.2 | 1.2 | 1.4 |
| normal | Constant velocity | 0.04 | 28.9 | 8.8 | 4.7 | 1.5 |
| normal | **World model** | **0.00** | 28.2 | 13.9 | 8.2 | 9.4 |
| normal | Oracle | 0.08 | 28.8 | 9.0 | 4.4 | 186 |
| dense | No prediction | 0.38 | 21.6 | 29.3 | 1.4 | 1.7 |
| dense | Constant velocity | 0.16 | 26.1 | 14.3 | 6.3 | 1.8 |
| dense | **World model** | **0.00** | 24.4 | 20.8 | 7.8 | 10.7 |
| dense | Oracle | 0.22 | 26.4 | 14.5 | 6.0 | 167 |

![closed loop](results/closed_loop.png)

### What this shows

- **Prediction matters.** Planning on a frozen world crashed in 50 of 100 scenarios; every predictor that forecasts motion did far better.
- **The learned world model was the only predictor with zero crashes (0 of 100).** Constant velocity crashed 10 times and the oracle 15 times. Every one of those crashes was in a scenario the world model drove safely (exact paired sign test: p = 0.002 vs constant velocity, p = 0.00006 vs oracle). In dense traffic alone the crash-rate difference to constant velocity is −0.16 (paired bootstrap 95% CI −0.26 to −0.06).
- **Better forecasts did not mean safer driving.** Constant velocity forecast more accurately (mean IoU 0.86 vs 0.68), and the oracle is exact whenever the ego keeps its lane, yet both crashed more. A likely reason, not yet tested: they give hard 0/1 forecasts, while the world model's soft probabilities spread risk around each car and act as a safety margin. The oracle also predicts the future for the wrong ego plan whenever the planner changes lane or speed.
- **Safety had a price.** The world model drove slower (−0.7 m/s normal, −1.7 m/s dense), with higher jerk (+5.1 and +6.5 m/s³) and more lane changes (+3.5 and +1.6 per episode) than constant velocity, all significant (paired bootstrap, 95% CI).
- **It is cheap enough for 5 Hz planning:** about 10 ms per forecast on one CPU thread, against 170–190 ms for re-simulating the road (oracle).

Next experiments: inflate or blur the physics forecasts to test the safety-margin explanation, condition the world model on the ego's candidate plan, and train with several seeds.

## Interactive dashboard

```bash
python -m streamlit run app.py
```

Run it with the project's own Python (`python -m streamlit`), so the video recorder uses the same environment. It has three tabs.

### 📊 Results

Crash counts across all 100 unseen scenarios, the full closed-loop table, forecast quality per horizon and the bootstrap statistics in one place.

![Dashboard: results](docs/dashboard_results.png)

### 🔮 Forecast explorer

Pick an unseen test scenario, a moment in it and a horizon from 0.2 to 2 s. The top row shows what the model sees (the last 0.6 s; the magenta trail is the older frames) and what really happened. The bottom row shows the three forecasts side by side, each with its IoU for that moment. Green is the ego; the grid moves with the ego's current velocity.

In this example at +2 s, constant velocity (given each car's true velocity) scores IoU 0.74 and the world model 0.45. The world model's forecast is spread along each lane: it is unsure *how far* each car will get, not *whether* it will be there. That spread lowers IoU, but the planner reads it as risk, which is a likely reason it drives more safely (see Results).

![Dashboard: forecast explorer](docs/dashboard_forecast_explorer.png)

### 🎥 Watch them drive

A table of every scenario where at least one predictor crashed (✓ = safe, 💥 = crash), for normal or dense traffic. Pick any scenario and any predictors and the app records them driving the same traffic. Videos are cached in `results/videos/`, so a second view is instant.

![Dashboard: scenario table](docs/dashboard_scenarios.png)

Each video shows the simulator on top (ego in green) and, below, the predicted occupancy for the next 2 s (brighter = sooner), the planner's chosen 2 s path in cyan and its rejected options in grey. The same scenario with two predictors:

| Constant velocity: sharp, certain forecasts | World model: soft forecasts that widen with time |
|---|---|
| ![constant velocity driving](docs/dashboard_drive_constant_velocity.png) | ![world model driving](docs/dashboard_drive_world_model.png) |

Good scenarios to try in dense traffic: those where constant velocity and the oracle crashed but the world model did not.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/01_collect.py          # record 165 episodes (train/val/test), build samples
python scripts/02_train.py            # train the world model (uses Apple MPS / CUDA if available)
python scripts/03_eval_forecast.py    # open-loop IoU per horizon vs physics baselines
python scripts/04_closed_loop.py      # 4 predictors x 2 densities x 50 unseen scenarios (resumable)
python scripts/05_report.py           # statistics, figures, results/summary.md
python scripts/06_video.py            # demo GIF
python -m streamlit run app.py        # dashboard
```

Quick smoke test (a few minutes): `python scripts/01_collect.py --quick && python scripts/02_train.py --epochs 2 && python scripts/04_closed_loop.py --episodes 2 --densities normal`.
Settings live in `owm/config.py`.

## Layout

```
owm/config.py       all settings (grid, horizons, seeds, planner weights)
owm/env.py          highway-env setup, vehicle states
owm/raster.py       oriented-box rasteriser, motion-compensated frames, physics baselines
owm/data.py         samples (bit-packed), batching
owm/model.py        occupancy world model (U-Net)
owm/predictors.py   no-prediction, constant-velocity, learned, oracle
owm/planner.py      sampling planner on predicted occupancy
scripts/01-06       pipeline
app.py              Streamlit dashboard
```

## Limitations

2D simulator with rendered occupancy, not camera/LiDAR perception; one vehicle class; forecasts are not conditioned on the ego's plan; the oracle assumes the ego keeps lane and speed; single training seed. The point is a clean, measurable testbed for the question above, not a production stack.

## License

MIT
