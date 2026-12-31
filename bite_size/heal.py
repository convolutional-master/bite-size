"""Grows the missing leaf back in the picture: its surface is copied from the matching place on the other half."""

import cv2
import numpy as np

from .whole import view

N = 112  # size of the small copy used to look for the mirror line


def fold(whole):
    """The line along which the leaf matches itself best, as a 2x3 mirror matrix, and how well it matches (0-1)."""
    m = view(whole, N, 1.9)
    small = cv2.warpAffine(whole.astype(np.float32), m, (N, N), flags=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(small > 0.5)
    c = np.array([xs.mean(), ys.mean()])

    def flip(a, off):
        n = np.array([-np.sin(a), np.cos(a)])
        R = np.eye(2) - 2 * np.outer(n, n)
        return np.c_[R, c - R @ c + 2 * off * n]

    def match(a, off):
        f = cv2.warpAffine(small, flip(a, off), (N, N))
        return np.minimum(small, f).sum() / np.maximum(small, f).sum()
    best = max((match(a, off), a, off) for a in np.arange(0, np.pi, np.pi / 45) for off in (-3, 0, 3))
    best = max((match(a, off), a, off) for a in best[1] + np.arange(-0.07, 0.071, 0.014) for off in best[2] + np.arange(-2, 2.1, 1))
    M = np.vstack([m, [0, 0, 1]])
    return (np.linalg.inv(M) @ np.vstack([flip(*best[1:]), [0, 0, 1]]) @ M)[:2], float(best[0])


def soft_mean(img, mask, s):
    """Average colour nearby, looking only at the mask. Wide averages are worked out on a smaller copy."""
    h, w = mask.shape
    k = max(1.0, s / 3)
    m, v = mask.astype(np.float32), img * mask[..., None].astype(np.float32)
    if k > 1:
        size = (max(4, round(w / k)), max(4, round(h / k)))
        m, v = cv2.resize(m, size, interpolation=cv2.INTER_AREA), cv2.resize(v, size, interpolation=cv2.INTER_AREA)
    m, v = cv2.GaussianBlur(m, (0, 0), s / k), cv2.GaussianBlur(v, (0, 0), s / k)
    if k > 1:
        m, v = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR), cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR)
    m = m + 1e-4
    return v / m[..., None], m


def heal(rgb, left, eaten):
    """The picture with the eaten part grown back."""
    ys, xs = np.nonzero(left | eaten)
    k = 12
    y0, y1, x0, x1 = max(0, ys.min() - k), ys.max() + k + 1, max(0, xs.min() - k), xs.max() + k + 1
    img, L, E = rgb[y0:y1, x0:x1].astype(np.float32), left[y0:y1, x0:x1], eaten[y0:y1, x0:x1]
    size = np.sqrt((L | E).sum())
    safe = cv2.erode(L.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # not the shaded rim of a bite
    if safe.sum() < 50:
        safe = L
    # first a smooth guess of the colour from all sides, from close by where there is any and from further away otherwise
    base = np.zeros_like(img)
    done = np.zeros(L.shape, np.float32)
    for s in (0.02, 0.05, 0.12, 0.3, 0.8):
        m, w = soft_mean(img, safe, max(1.0, s * size))
        a = np.clip(w * 4, 0, 1) * (1 - done)
        base += m * a[..., None]
        done += a
    base += soft_mean(img, safe, 2 * size)[0] * (1 - done)[..., None]
    # then the veins and grain, taken from the mirrored place
    M, match = fold(L | E)
    h, w = L.shape
    other = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    there = cv2.warpAffine(safe.astype(np.float32), M, (w, h)) > 0.99
    smooth, _ = soft_mean(other, there, max(1.0, 0.05 * size))
    detail = np.where(there[..., None], other - smooth, 0)
    # where the other half is gone too, borrow grain from the leaf at some other place
    grain = img - soft_mean(img, safe, max(1.0, 0.05 * size))[0]
    ys2, xs2 = np.nonzero(E & ~there)
    if len(ys2):
        gy, gx = np.nonzero(safe)
        cy, cx = gy.mean() - ys2.mean(), gx.mean() - xs2.mean()
        for turn in range(12):
            a = turn * 0.9
            r = 0.05 * size * turn
            qy, qx = np.clip((ys2 + cy + r * np.sin(a)).astype(int), 0, h - 1), np.clip((xs2 + cx + r * np.cos(a)).astype(int), 0, w - 1)
            ok = safe[qy, qx] & (np.abs(detail[ys2, xs2]).sum(1) == 0)
            detail[ys2[ok], xs2[ok]] = grain[qy[ok], qx[ok]]
    new = np.clip(base + detail, 0, 255)
    rim = cv2.GaussianBlur((E | (cv2.dilate(E.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~safe & (L | E)).astype(np.float32), (0, 0), 1.0)[..., None]
    out = rgb.copy()
    out[y0:y1, x0:x1] = np.clip(img * (1 - rim) + new * rim, 0, 255).astype(np.uint8)
    return out


def growth(left, eaten):
    """When each eaten pixel comes back, 0-1: the leaf grows in from the bite's edge."""
    d = cv2.distanceTransform((~left).astype(np.uint8), cv2.DIST_L2, 5)
    t = np.zeros(left.shape, np.float32)
    n, lab = cv2.connectedComponents(eaten.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        p = lab == i
        t[p] = d[p] / max(d[p].max(), 1)
    return t
