"""Pictures the whole leaf from what is left of it, and measures what is gone."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# Two networks of the same design: picture size, and how much wider than the remains the view is.
# "near" is careful and best for ordinary bites. "wide" also imagines whole missing ends, but now and then invents one.
NETS = {"near": (96, 1.5), "wide": (112, 1.9)}
HEAVY = 20  # percent eaten, by the careful network, from which the other one takes over
_loaded = {}


def network(name):
    if name not in _loaded:
        o = ort.SessionOptions()
        o.intra_op_num_threads = 4
        _loaded[name] = ort.InferenceSession(str(Path(__file__).parent / f"{name}.onnx"), o, providers=["CPUExecutionProvider"])
    return _loaded[name]


def view(left, n, room):
    """Centre and scale by what is left: the matrix from the picture to the network's square."""
    ys, xs = np.nonzero(left)
    half = max(np.ptp(ys), np.ptp(xs)) / 2 * room + 2
    s = n / (2 * half)
    return np.array([[s, 0, n / 2 - s * (xs.min() + xs.max()) / 2], [0, s, n / 2 - s * (ys.min() + ys.max()) / 2]])


def turned(x, k):
    x = np.rot90(x, k % 4)
    return x[:, ::-1] if k >= 4 else x


def back(x, k):
    x = x[:, ::-1] if k >= 4 else x
    return np.rot90(x, -(k % 4))


def imagine(left, name="near", looks=8):
    """How likely each pixel belonged to the whole leaf. The network looks at eight turned copies and the answers are averaged."""
    n = NETS[name][0]
    m = view(left, *NETS[name])
    s = m[0, 0]
    src = left.astype(np.float32)
    if s < 0.5:
        src = cv2.GaussianBlur(src, (0, 0), 0.35 / s)
    small = cv2.warpAffine(src, m, (n, n), flags=cv2.INTER_LINEAR)
    x = np.stack([turned(small, k) for k in range(looks)])[:, None].astype(np.float32)
    z = network(name).run(None, {"left": x})[0][:, 0]
    z = np.mean([back(v, k) for k, v in enumerate(z)], 0)
    h, w = left.shape
    return cv2.warpAffine(z.astype(np.float32), m, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=-9), 1 / s


def filled(left):
    """Holes completely inside the leaf need no guessing."""
    n, lab, _, _ = cv2.connectedComponentsWithStats(np.pad(~left, 1, constant_values=True).astype(np.uint8), connectivity=4)
    return (lab != lab[0, 0])[1:-1, 1:-1]


def bites(left):
    """The eaten part of one leaf, as a mask."""
    eaten = missing(left, "near")
    if 100 * eaten.sum() / (left.sum() + eaten.sum()) > HEAVY:
        eaten = missing(left, "wide")
    return eaten


def missing(left, name):
    """What one network thinks is gone."""
    z, pixel = imagine(left, name)
    solid = filled(left)
    gone = (z > 0) & ~solid
    # the network's outline wobbles by about one of its own large pixels: keep only what is thicker than that
    r = max(1, round(0.8 * pixel))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.morphologyEx(gone.astype(np.uint8), cv2.MORPH_OPEN, disc)
    wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * r + 1, 4 * r + 1))
    gone &= cv2.dilate(core, wide) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(gone.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if st[i, 4] < 0.002 * left.sum():
            gone[lab == i] = False
    return gone | (solid & ~left)


def measure(left, eaten=None):
    """The facts about one leaf."""
    eaten = bites(left) if eaten is None else eaten
    solid = filled(left)
    inside, _, si, _ = cv2.connectedComponentsWithStats((solid & ~left).astype(np.uint8), connectivity=8)
    edge, _, se, _ = cv2.connectedComponentsWithStats((eaten & ~solid).astype(np.uint8), connectivity=8)
    whole = left.sum() + eaten.sum()
    return {"percent": float(100 * eaten.sum() / whole), "holes": inside - 1, "edge_bites": edge - 1, "left_px": int(left.sum()), "eaten_px": int(eaten.sum())}
