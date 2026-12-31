"""Simple ways to guess the whole leaf, for comparison."""

import cv2
import numpy as np

from bite_size.whole import filled


def holes_only(left):
    return filled(left)


def hull(left):
    c = np.vstack([p[:, 0] for p in cv2.findContours(left.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]])
    out = np.zeros(left.shape, np.uint8)
    cv2.fillPoly(out, [cv2.convexHull(c.astype(np.int32))], 1)
    return out > 0


def closing(left, k=0.18):
    r = max(1, int(k * np.sqrt(left.sum())))
    p = np.pad(left, 2 * r).astype(np.uint8)
    e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return filled(cv2.morphologyEx(p, cv2.MORPH_CLOSE, e)[2 * r:-2 * r, 2 * r:-2 * r] > 0)


def mirror(left, side=128):
    """Folds the leaf along the line that matches best and joins both halves."""
    solid = filled(left)
    ys, xs = np.nonzero(solid)
    cx, cy, size = xs.mean(), ys.mean(), max(np.ptp(xs), np.ptp(ys)) * 1.5 + 2
    s = side / size
    small = cv2.warpAffine(solid.astype(np.float32), np.array([[s, 0, side / 2 - s * cx], [0, s, side / 2 - s * cy]]), (side, side), flags=cv2.INTER_AREA)
    best = (-1, None)
    c = side / 2
    for a in np.arange(0, np.pi, np.pi / 60):
        n = np.array([-np.sin(a), np.cos(a)])
        for off in np.arange(-0.12, 0.121, 0.02) * side:
            R = np.eye(2) - 2 * np.outer(n, n)
            t = np.array([c, c]) - R @ [c, c] + 2 * off * n
            f = cv2.warpAffine(small, np.c_[R, t], (side, side))
            o = np.minimum(small, f).sum() / np.maximum(small, f).sum()
            if o > best[0]:
                best = (o, (R, t))
    R, t = best[1]
    shift = np.array([cx, cy]) - side / 2 / s
    full = np.c_[R, (t / s) + shift - R @ shift]
    return solid | (cv2.warpAffine(solid.astype(np.uint8), full, left.shape[::-1]) > 0)


ALL = {"Fill the holes only": holes_only, "Stretch a string round it": hull, "Smooth over the gaps": closing, "Mirror the other half": mirror}
