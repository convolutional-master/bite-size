"""Pretend insects. Each eats a whole leaf outline in its own way, so the answer is always known."""

import cv2
import numpy as np


def disc(shape, x, y, rx, ry, angle):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int(x * 16), int(y * 16)), (max(16, int(rx * 16)), max(16, int(ry * 16))), angle, 0, 360, 1, -1, cv2.LINE_8, 4)
    return m > 0


def edge_points(leaf, rng, n):
    c = max(cv2.findContours(leaf.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]
    return c, rng.integers(0, len(c), n)


def caterpillar(leaf, rng):
    """A run of scallops along the edge."""
    c, (at,) = edge_points(leaf, rng, 1)
    size = np.sqrt(leaf.sum())
    r = size * rng.uniform(0.05, 0.16)
    eaten = np.zeros(leaf.shape, bool)
    for k in range(rng.integers(1, 7)):
        x, y = c[int(at + k * r * rng.uniform(0.7, 1.3)) % len(c)] + rng.normal(0, r * 0.25, 2)
        eaten |= disc(leaf.shape, x, y, r * rng.uniform(0.7, 1.3), r * rng.uniform(0.7, 1.3), rng.uniform(0, 180))
    return eaten


def bee(leaf, rng):
    """One clean round cut, as leafcutter bees make."""
    c, (at,) = edge_points(leaf, rng, 1)
    r = np.sqrt(leaf.sum()) * rng.uniform(0.12, 0.3)
    x, y = c[at]
    return disc(leaf.shape, x, y, r, r * rng.uniform(0.8, 1.0), rng.uniform(0, 180))


def beetle(leaf, rng):
    """Small holes inside the blade."""
    ys, xs = np.nonzero(leaf)
    eaten = np.zeros(leaf.shape, bool)
    for _ in range(rng.integers(1, 12)):
        i = rng.integers(len(xs))
        r = np.sqrt(leaf.sum()) * rng.uniform(0.012, 0.06)
        eaten |= disc(leaf.shape, xs[i], ys[i], r * rng.uniform(0.6, 1.4), r, rng.uniform(0, 180))
    return eaten


def tip_gone(leaf, rng):
    """A ragged slice off one end or side."""
    ys, xs = np.nonzero(leaf)
    a = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[:leaf.shape[0], :leaf.shape[1]]
    along, across = xx * np.cos(a) + yy * np.sin(a), -xx * np.sin(a) + yy * np.cos(a)
    p = xs * np.cos(a) + ys * np.sin(a)
    cut = np.quantile(p, 1 - np.exp(rng.uniform(np.log(0.03), np.log(0.6))))
    size = np.sqrt(leaf.sum())
    wave = sum(size * 0.05 * rng.uniform(0, 1) * np.sin(across / size * f + rng.uniform(0, 6)) for f in (4, 9, 17))
    return along + wave > cut


INSECTS = [caterpillar, caterpillar, bee, beetle, tip_gone]


def eat(leaf, rng, most=0.7):
    """Lets one to three insects at a leaf. Returns what is left, always in one main piece."""
    for _ in range(12):
        left = leaf.copy()
        for _ in range(rng.integers(1, 4)):
            left &= ~INSECTS[rng.integers(len(INSECTS))](leaf, rng)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(left.astype(np.uint8), connectivity=4)
        if n < 2:
            continue
        left = lab == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        if left.sum() > (1 - most) * leaf.sum():
            return left
    return leaf.copy()
