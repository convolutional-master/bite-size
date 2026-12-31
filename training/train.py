"""Teaches a small network to picture the whole leaf from what is left of it. Laptop processor, about an hour and a half.
python training/train.py .cache/leaves.npz .cache/wide.pt wide"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bite_size.whole import NETS, view  # noqa: E402
from training.bites import eat  # noqa: E402

HELD_BACK = {3, 9, 14, 20, 27, 31} | {100 + 10 * i for i in range(10)}  # species used only to watch progress


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class LeafNet(nn.Module):
    """A U-Net whose lowest level sees the whole leaf at once."""

    def __init__(self, c=(16, 32, 64, 96, 128)):
        super().__init__()
        self.down = nn.ModuleList([block(a, b) for a, b in zip((1,) + c[:-1], c)])
        self.wide = nn.Sequential(*[m for d in (2, 4, 1) for m in (nn.Conv2d(c[-1], c[-1], 3, padding=d, dilation=d, bias=False), nn.BatchNorm2d(c[-1]), nn.ReLU(True))])
        self.up = nn.ModuleList([block(a + b, b) for a, b in zip(c[:0:-1], c[-2::-1])])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        kept = []
        for i, d in enumerate(self.down):
            x = d(F.max_pool2d(x, 2) if i else x)
            kept.append(x)
        x = self.wide(x)
        for u, k in zip(self.up, kept[-2::-1]):
            x = u(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), k], 1))
        return self.out(x)


def vary(mask, rng):
    """New leaves from old: turned, stretched, bent, sometimes given a stalk."""
    h = mask.shape[0]
    a, s = rng.uniform(0, 2 * np.pi), np.exp(rng.normal(0, 0.18, 2))
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    b = rng.uniform(0, np.pi)
    q = np.array([[np.cos(b), -np.sin(b)], [np.sin(b), np.cos(b)]])
    m = r @ q @ np.diag(s) @ q.T
    if rng.random() < 0.5:
        m = m @ np.diag([-1, 1])
    yy, xx = np.mgrid[:h, :h].astype(np.float32) - h / 2
    bend = rng.normal(0, 0.0016)
    inv = np.linalg.inv(m)
    u, v = inv[0, 0] * xx + inv[0, 1] * yy, inv[1, 0] * xx + inv[1, 1] * yy
    u = u + bend * v * v
    img, stalk = mask.astype(np.float32), np.zeros(mask.shape, np.float32)
    if rng.random() < 0.35:  # a stalk
        c = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
        mid = c.mean(0)
        p = c[np.argsort(-np.hypot(*(c - mid).T))[rng.integers(0, max(1, len(c) // 30))]]
        d = (p - mid) / max(np.hypot(*(p - mid)), 1)
        end = p + d * h * rng.uniform(0.05, 0.25) + rng.normal(0, 4, 2)
        cv2.line(stalk, tuple(int(t) for t in p - 2 * d), tuple(int(t) for t in end), 1.0, int(rng.integers(1, 4)))
    k = 1.25
    return [cv2.remap(i, (u * k + h / 2).astype(np.float32), (v * k + h / 2).astype(np.float32), cv2.INTER_LINEAR) > 0.5 for i in (img, stalk)]


def frame(left, whole, name):
    """What the program will do: centre and scale by what is left, not by the unknown whole."""
    n = NETS[name][0]
    m = view(left, *NETS[name])
    return [cv2.warpAffine(v.astype(np.float32), m, (n, n), flags=cv2.INTER_LINEAR) for v in (left, whole)]


def batch(masks, rng, n, name, whole_share=0.15):
    x, y = [], []
    while len(x) < n:
        blade, stalk = vary(masks[rng.integers(len(masks))], rng)
        if blade.sum() < 250:
            continue
        leaf = blade | stalk
        left = leaf if rng.random() < whole_share else eat(leaf, rng)
        a, b = frame(left, blade | left, name)  # a lost stalk is not lost leaf
        x.append(a)
        y.append(b)
    return torch.tensor(np.array(x))[:, None], torch.tensor(np.array(y))[:, None]


def score(net, x, y):
    """Average miss in the share eaten, in points."""
    net.eval()
    with torch.no_grad():
        p = torch.maximum((torch.sigmoid(net(x)) > 0.5).float(), (x > 0.5).float())
    net.train()
    left, whole = (x > 0.5).float().sum((1, 2, 3)), (y > 0.5).float().sum((1, 2, 3))
    return float((100 * ((1 - left / p.sum((1, 2, 3))) - (1 - left / whole)).abs()).mean())


class Leaves(torch.utils.data.IterableDataset):
    def __init__(self, masks, n, name):
        self.masks, self.n, self.name = masks, n, name

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([7, info.id if info else 0])
        while True:
            yield batch(self.masks, rng, self.n, self.name)


def main(data, out, name="wide", steps=4500, size=28):
    torch.manual_seed(0)
    d = np.load(data)
    masks, kinds = np.unpackbits(d["masks"], axis=-1)[..., :int(d["size"])] > 0, d["kinds"]
    watch = np.isin(kinds, list(HELD_BACK))
    vx, vy = batch(masks[watch], np.random.default_rng(99), 256, name)
    net = LeafNet().to(memory_format=torch.channels_last)
    print(sum(p.numel() for p in net.parameters()), "weights,", (~watch).sum(), "leaves", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.1)
    loader = iter(torch.utils.data.DataLoader(Leaves(masks[~watch], size, name), batch_size=None, num_workers=4, prefetch_factor=8))
    start, best = time.time(), 1e9
    for i in range(1, steps + 1):
        x, y = next(loader)
        z = net(x.to(memory_format=torch.channels_last))
        p = torch.sigmoid(z)
        missing = (y - x).clamp(0)
        dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / ((p + y).sum((1, 2, 3)) + 1)
        loss = (F.binary_cross_entropy_with_logits(z, y, reduction="none") * (1 + 4 * missing + 1.5 * (1 - x) * (1 - y) * (F.max_pool2d(y, 9, 1, 4) - y))).mean() + dice.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        if i % 250 == 0:
            s = score(net, vx, vy)
            print(f"{i} loss {loss.item():.4f} miss {s:.2f} points, {time.time() - start:.0f}s", flush=True)
            if s < best:
                best = s
                torch.save(net.state_dict(), out)


if __name__ == "__main__":
    main(*sys.argv[1:4], *(int(a) for a in sys.argv[4:]))
