"""Turn recorded episodes into (past occupancy, future occupancy) samples, bit-packed to save memory."""
import numpy as np
import torch
from . import config as C
from .raster import origin_at, rasterize, road_mask


def past_frames(states, ego):
    """states: the last PAST arrays of other-car states (oldest first); ego: ego state now."""
    n = len(states)
    return np.stack([rasterize(s, origin_at(ego, j - n + 1)) for j, s in enumerate(states)])


def sample_at(ep, t):
    """Past frames t-PAST+1..t and future frames t+1..t+FUTURE in the motion-compensated frame of t."""
    ego = ep["ego"][t]
    past = past_frames(ep["others"][t - C.PAST + 1:t + 1], ego)
    fut = np.stack([rasterize(ep["others"][t + k], origin_at(ego, k)) for k in range(1, C.FUTURE + 1)])
    return past, fut, float(ego[1])


def build(episodes, stride=C.SAMPLE_STRIDE):
    P, F, Y = [], [], []
    for ep in episodes:
        T = len(ep["ego"])
        for t in range(C.PAST - 1, T - C.FUTURE, stride):
            p, f, y = sample_at(ep, t)
            P.append(np.packbits(p, axis=-1)); F.append(np.packbits(f, axis=-1)); Y.append(y)
    return {"past": np.stack(P), "future": np.stack(F), "ego_y": np.array(Y, np.float32)}


def unpack(a):
    return np.unpackbits(a, axis=-1, count=C.NY)


def model_input(past, ego_y):
    """past: (B, PAST, NX, NY) uint8; ego_y: (B,) -> float tensor (B, PAST+1, NX, NY)."""
    road = np.stack([road_mask(y) for y in np.atleast_1d(ego_y)])[:, None]
    return torch.from_numpy(np.concatenate([past, road], axis=1).astype(np.float32))


class Batches:
    def __init__(self, d, batch=C.BATCH, shuffle=True, seed=0):
        self.d, self.batch, self.shuffle = d, batch, shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return (len(self.d["ego_y"]) + self.batch - 1) // self.batch

    def __iter__(self):
        n = len(self.d["ego_y"])
        idx = self.rng.permutation(n) if self.shuffle else np.arange(n)
        for i in range(0, n, self.batch):
            j = idx[i:i + self.batch]
            x = model_input(unpack(self.d["past"][j]), self.d["ego_y"][j])
            y = torch.from_numpy(unpack(self.d["future"][j]).astype(np.float32))
            yield x, y
