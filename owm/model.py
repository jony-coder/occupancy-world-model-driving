"""Occupancy world model: a small U-Net that maps past occupancy + road layout to future occupancy.

Input  (B, PAST+1, NX, NY): 4 past occupancy frames of the other cars + drivable-area mask
Output (B, FUTURE, NX, NY): logits of P(cell occupied) at t0+0.2 s ... t0+2.0 s
Frames are ego-motion compensated (see raster.origin_at). The output is a residual on a
persistence prior: "each car keeps its position relative to the ego", added as a learnable
per-horizon logit bias on the current frame. The network learns the corrections (relative
motion, braking, lane changes).
"""
import torch
import torch.nn as nn
from . import config as C


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())


class OccupancyWorldModel(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        w = width
        self.e1, self.e2, self.e3 = block(C.PAST + 1, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.mid = block(4 * w, 8 * w)                          # 1/8 resolution: 15 x 7 cells
        self.pool = nn.MaxPool2d(2)
        self.u3, self.d3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), block(8 * w, 4 * w)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), block(4 * w, 2 * w)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, 2), block(2 * w, w)
        self.head = nn.Conv2d(w, C.FUTURE, 1)
        self.prior = nn.Parameter(torch.full((1, C.FUTURE, 1, 1), 2.0))   # strength of the persistence prior

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        m = self.mid(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(m), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        now = x[:, C.PAST - 1:C.PAST] * 2 - 1                               # current frame in {-1, +1}
        return self.head(d1) + self.prior * now


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(path=None, dev="cpu"):
    m = OccupancyWorldModel()
    m.load_state_dict(torch.load(path or C.MODEL_DIR / "world_model.pt", map_location=dev))
    return m.to(dev).eval()
