"""Finds leaves lying on a plain background, holes and all."""

import cv2
import numpy as np

SIDE = 1400
DEEP, CUT = 1.1, 1.0  # darker than exp(-DEEP) of the paper is no soft shadow


class NoLeaf(ValueError):
    """Nothing usable in the picture. The message is safe to show."""


def shrink(rgb, side=SIDE):
    s = side / max(rgb.shape[:2])
    return cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb


def paper(lab, rounds=6):
    """The colour of the empty background at every pixel: a smooth surface through whatever is not leaf."""
    h, w = lab.shape[:2]
    s = 160 / max(h, w)
    small = cv2.resize(lab, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    y, x = np.mgrid[-1:1:small.shape[0] * 1j, -1:1:small.shape[1] * 1j]
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1).reshape(-1, 6)
    v = small.reshape(-1, 3)
    edge = np.zeros(small.shape[:2], bool)
    k = max(3, round(0.05 * min(small.shape[:2])))
    edge[:k] = edge[-k:] = edge[:, :k] = edge[:, -k:] = True
    use = edge.ravel()
    # start from the commonest border colour, in case something touches the border
    mid = np.median(v[use], 0)
    use = use & (np.abs(v - mid).max(1) < 3 * np.maximum(np.median(np.abs(v[use] - mid), 0).max(), 4))
    for i in range(rounds):
        reach = 3 if i < 2 else 6  # a flat tilt first: a border alone cannot fix a curve
        c = np.linalg.lstsq(A[use][:, :reach], v[use], rcond=None)[0]
        miss = np.linalg.norm(v - A[:, :reach] @ c, axis=1)
        use = miss < max(6.0, 2.5 * np.median(miss[use]))
        if use.sum() < 60:
            raise NoLeaf("I can't tell the leaf from its background. Lay it flat on plain paper.")
    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j].astype(np.float32)
    return np.stack([sum(c[j, k] * t for j, t in enumerate((1, x, y, x * x, x * y, y * y)[:reach])) for k in range(3)], -1).astype(np.float32), float(use.mean())


def linear(srgb):
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)


def leaf_mask(rgb):
    """A shadow dims red, green and blue by the same factor. A leaf changes their balance, or is far darker than any soft shadow."""
    soft = cv2.GaussianBlur(rgb, (0, 0), 0.8).astype(np.float32) / 255
    base, _ = paper(cv2.cvtColor(soft, cv2.COLOR_RGB2LAB))
    plain = np.clip(cv2.cvtColor(base, cv2.COLOR_LAB2RGB), 0, 1)
    ratio = np.log(linear(soft) + 0.02) - np.log(linear(plain) + 0.02)
    dim = ratio.mean(2)
    balance = np.linalg.norm(ratio - dim[..., None], axis=2)
    far = np.hypot(balance, np.where(dim < 0, np.clip(-dim - DEEP, 0, None), dim) * 0.8)
    t, _ = cv2.threshold(np.clip(far * 100, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cut = np.clip(t / 100 * CUT, 0.16, 0.6)
    return far > cut, far / cut


def trim_stalk(part):
    """Takes off a long thin piece that hangs on at one end, and any small thing at its far end: a stalk is not leaf area."""
    size = np.sqrt(part.sum())
    r = max(1, round(0.032 * size))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    pad = cv2.copyMakeBorder(part.astype(np.uint8), r, r, r, r, cv2.BORDER_CONSTANT)
    broad = cv2.morphologyEx(pad, cv2.MORPH_OPEN, disc)
    n, lab, st, _ = cv2.connectedComponentsWithStats(broad, connectivity=8)
    if n < 2:
        return part
    blade = lab == 1 + st[1:, 4].argmax()
    thin = (pad > 0) & (broad == 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
    near = cv2.dilate(blade.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out = pad > 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        length = np.hypot(w, h)
        if length < 0.16 * size or a / length > 0.055 * size:
            continue
        joint = ((lab == i) & near)[y:y + h, x:x + w].astype(np.uint8)
        joints, _, js, _ = cv2.connectedComponentsWithStats(cv2.dilate(joint, np.ones((3, 3), np.uint8)), connectivity=8)
        if joints == 2 and np.hypot(js[1, 2], js[1, 3]) < 0.45 * length + 2 * r:
            out[lab == i] = False
    n, lab = cv2.connectedComponents(out.astype(np.uint8), connectivity=8)
    main = lab == np.bincount(lab[blade]).argmax()
    if (out & ~main).sum() < 0.2 * main.sum():
        out = main
    out = out[r:-r, r:-r]
    return out if out.sum() > 0.6 * part.sum() else part


def hull(m):
    c = np.vstack([p[:, 0] for p in cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]])
    return cv2.fillPoly(np.zeros(m.shape, np.uint8), [cv2.convexHull(c.astype(np.int32))], 1) > 0


def solidity(m):
    return m.sum() / hull(m).sum()


def apart(part):
    """Two leaves that only just touch become two. Between them there is empty space on both sides of the joint.
    A leaf eaten almost in half has it on one side only, and stays one."""
    size = np.sqrt(part.sum())
    whole = solidity(part)
    if whole > 0.92:
        return [part]
    empty = hull(part) & ~part
    for k in (0.015, 0.03, 0.045, 0.06):
        r = max(1, round(k * size))
        core = cv2.erode(np.pad(part, 1).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))[1:-1, 1:-1]
        n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
        big = [i for i in range(1, n) if st[i, 4] > 0.12 * part.sum()]
        if len(big) < 2:
            continue
        near = np.stack([cv2.distanceTransform((lab != i).astype(np.uint8), cv2.DIST_L2, 5) for i in big]).argmin(0)
        pieces = []
        for i in range(len(big)):
            q = part & (near == i)
            _, l2, s2, _ = cv2.connectedComponentsWithStats(q.astype(np.uint8), connectivity=8)
            pieces.append(l2 == 1 + s2[1:, 4].argmax())
        joint = cv2.dilate((part & (cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(empty.astype(np.uint8), connectivity=8)
        sides = sum(st[i, 4] > 0.02 * part.sum() for i in np.unique(lab[joint & empty]) if i)
        if min(solidity(p) for p in pieces) > max(0.78, whole + (0.04 if sides > 1 else 0.12)):
            return pieces
    return [part]


def find_leaves(rgb, least=0.004, most=30):
    """[(mask, box)] for each leaf, in reading order. rgb is used at the size it comes in."""
    m, far = leaf_mask(rgb)
    m = m.astype(np.uint8)
    h, w = m.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big = [i for i in range(1, n) if st[i, 4] > least * h * w]
    out = []
    for i in big:
        x, y, bw, bh, area = st[i]
        part = lab == i
        rim = part[0].sum() + part[-1].sum() + part[:, 0].sum() + part[:, -1].sum()
        if rim > 0.12 * 2 * (bw + bh) or area > 0.9 * h * w:  # cut off by the picture's edge
            continue
        holes, hl, hs, _ = cv2.connectedComponentsWithStats((~part).astype(np.uint8), connectivity=4)
        for j in range(1, holes):  # specks, and glare that is paler than leaf but is not the paper, are not bites
            here = hl == j
            if hs[j, 4] < max(6, 0.0004 * area) or np.median(far[here]) > 0.5:
                part[here] = True
        for piece in apart(part):
            piece = trim_stalk(piece)
            out.append((piece, cv2.boundingRect(piece.astype(np.uint8))))
    if not out:
        raise NoLeaf("I can't find a whole leaf. Lay it flat on plain paper, with space all round it.")
    out.sort(key=lambda p: -p[0].sum())
    out = out[:most]
    # reading order: rows from the top, each from left to right
    middle = [b[1] + b[3] / 2 for _, b in out]
    gap = 0.4 * np.median([b[3] for _, b in out])
    order = np.argsort(middle)
    row = dict(zip(order.tolist(), np.cumsum(np.r_[0, np.diff(np.array(middle)[order]) > gap]).tolist()))
    return [out[i] for i in sorted(range(len(out)), key=lambda i: (row[i], out[i][1][0]))]
