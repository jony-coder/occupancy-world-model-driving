"""Shared settings. Change values here, not inside the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# Simulator (highway-env)
SIM_FREQ = 15          # physics steps per second
POLICY_FREQ = 5        # decisions and occupancy frames per second (dt = 0.2 s)
EPISODE_SECONDS = 30
LANES = 4
LANE_WIDTH = 4.0
VEHICLES = 40
EGO_SPEEDS = (10.0, 15.0, 20.0, 25.0, 30.0)   # target speeds the ego can choose (m/s)
DENSITIES = {"normal": 1.0, "dense": 1.5}

# Occupancy grid, road-aligned, in an ego-motion-compensated frame: frame k is centred where the
# ego would be at t0 + k*dt if it kept its current velocity. Cars then move only a few cells
# per frame (their speed relative to the ego), which a small CNN can learn.
X_RANGE = (-40.0, 80.0)    # metres, longitudinal (forward is +x)
Y_RANGE = (-14.0, 14.0)    # metres, lateral
RES_X, RES_Y = 1.0, 0.5    # metres per cell
NX = int(round((X_RANGE[1] - X_RANGE[0]) / RES_X))   # 120
NY = int(round((Y_RANGE[1] - Y_RANGE[0]) / RES_Y))   # 56

PAST = 4               # input frames: t0-0.6 s ... t0
FUTURE = 10            # forecast frames: t0+0.2 s ... t0+2.0 s
DT = 1.0 / POLICY_FREQ

# Data split by seed: train / validation / open-loop test / closed-loop test never overlap
TRAIN_SEEDS = range(0, 120)
VAL_SEEDS = range(1000, 1015)
TEST_SEEDS = range(2000, 2030)
CLOSED_LOOP_SEEDS = range(3000, 3050)
SAMPLE_STRIDE = 2      # keep every 2nd time step as a training sample

# Data-collection ego policy (random meta-actions; we only learn how *other* cars move)
COLLECT_PROBS = {"IDLE": 0.5, "FASTER": 0.2, "SLOWER": 0.1, "LANE_LEFT": 0.1, "LANE_RIGHT": 0.1}

# Training
EPOCHS = 15
BATCH = 32
LR = 1e-3
POS_WEIGHT = 2.0       # occupied cells are rare; weight them up in the loss

# Planner
EGO_MARGIN = (1.0, 0.4)  # extra metres added to ego length / width for the collision check
RISK_WEIGHT = 5.0
OVERLAP_CELLS = 4.0      # expected overlap (cells) that counts as a certain collision
RISK_DISCOUNT = 0.9      # a collision predicted sooner costs more
LANE_CHANGE_COST = 0.02
TARGET_SPEED = 30.0
