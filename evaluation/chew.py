"""Pretend insects for the test. They work nothing like the ones used in training: a mouth walks and eats until it is full,
or a rough patch of leaf is torn away. Training used neat round bites and wavy slices."""

import cv2
import numpy as np


def walker(leaf, rng, share):
    """A small mouth that wanders along what is left, eating as it goes."""
    size = np.sqrt(leaf.sum())
    left = leaf.copy()
    goal = leaf.sum() * (1 - share)
    r = size * rng.uniform(0.018, 0.05)
    while left.sum() > goal:
        c = max(cv2.findContours(left.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
        if rng.random() < 0.3:  # starts a hole inside instead of at the edge
            ys, xs = np.nonzero(left)
            i = rng.integers(len(xs))
            p = np.array([xs[i], ys[i]], float)
        else:
            p = c[rng.integers(len(c))]
        a = rng.uniform(0, 2 * np.pi)
        for _ in range(int(rng.integers(8, 90))):
            box = np.zeros(leaf.shape, np.uint8)
            cv2.circle(box, (int(p[0] * 8), int(p[1] * 8)), int(max(1, r * rng.uniform(0.7, 1.3)) * 8), 1, -1, cv2.LINE_8, 3)
            left &= box == 0
            a += rng.normal(0, 0.5)
            q = p + 0.7 * r * np.array([np.cos(a), np.sin(a)])
            x, y = int(q[0]), int(q[1])
            if not (0 <= y < leaf.shape[0] and 0 <= x < leaf.shape[1]) or not leaf[y, x]:
                a += np.pi * rng.uniform(0.6, 1.4)
                continue
            p = q
            if left.sum() <= goal:
                break
    return left


def torn(leaf, rng, share):
    """A rough-edged patch around one place, its shape set by noise."""
    size = np.sqrt(leaf.sum())
    ys, xs = np.nonzero(leaf)
    i = rng.integers(len(xs))
    yy, xx = np.mgrid[:leaf.shape[0], :leaf.shape[1]]
    d = np.hypot(xx - xs[i], yy - ys[i]) / size
    for f, k in ((0.12, 0.35), (0.04, 0.12)):
        n = cv2.GaussianBlur(rng.normal(0, 1, leaf.shape).astype(np.float32), (0, 0), f * size)
        d = d + k * n / n.std() * 0.35
    return leaf & (d > np.quantile(d[leaf], share))


def chew(leaf, rng, share):
    """Eats about this share of the leaf and returns the largest piece that is left."""
    left = (walker if rng.random() < 0.6 else torn)(leaf, rng, share)
    n, lab, st, _ = cv2.connectedComponentsWithStats(left.astype(np.uint8), connectivity=4)
    return lab == 1 + st[1:, 4].argmax()
