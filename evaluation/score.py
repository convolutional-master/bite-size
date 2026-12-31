"""How far off is the measured damage?
python -m evaluation.score develop   leaves of 16 species kept out of training
python -m evaluation.score shapes    340 true outlines of 30 species from another dataset (UCI), eaten by the test insects
python -m evaluation.score photos    the same, start to finish from the photograph"""

import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from bite_size.find import NoLeaf, find_leaves, paper
from bite_size.whole import bites, measure
from evaluation.chew import chew
from evaluation.rivals import ALL

ROOT = Path(__file__).resolve().parent.parent
SEEN = ("11.", "8.", "35.")  # test species that the "near" network met in training, with other leaves: scored apart


def tidy(mask, room=0.6, side=420):
    ys, xs = np.nonzero(mask)
    s = side / max(np.ptp(ys), np.ptp(xs))
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    m = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR) > 0.5
    return np.pad(m, int(room * side / 2))


def shapes(part):
    if part == "develop":
        d = np.load(ROOT / ".cache/leaves.npz")
        masks, kinds = np.unpackbits(d["masks"], axis=-1)[..., :int(d["size"])] > 0, d["kinds"]
        for i in np.flatnonzero(np.isin(kinds, [3, 9, 14, 20, 27, 31, *range(100, 200, 10)]))[::2]:
            yield f"{kinds[i]}.", tidy(masks[i]), None
    else:
        for f in sorted(glob.glob(str(ROOT / ".cache/uci/x/BW/*/*.TIFF"))):
            t = cv2.imread(f, 0) > 127
            n, lab, st, _ = cv2.connectedComponentsWithStats(t.astype(np.uint8), connectivity=8)
            t = lab == 1 + st[1:, 4].argmax()
            if part == "photos":
                img = cv2.imread(f.replace("BW", "RGB", 1).replace("_B.TIFF", ".JPG"))
                if img is None:
                    continue
                yield Path(f).parent.name, t, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                yield Path(f).parent.name, tidy(t), None


def eat_photo(rgb, leaf, left, rng):
    """The photograph with the paper showing through where the leaf was eaten."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    base = np.clip(cv2.cvtColor(paper(lab)[0], cv2.COLOR_LAB2RGB), 0, 1) * 255
    gone = cv2.dilate(leaf.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    gone &= ~left
    a = cv2.GaussianBlur((gone & ~left).astype(np.float32), (0, 0), 0.7)[..., None]
    return np.clip(rgb * (1 - a) + (base + rng.normal(0, 2.5, rgb.shape)) * a, 0, 255).astype(np.uint8)


def main(part):
    rng = np.random.default_rng({"develop": 1, "shapes": 2, "photos": 3}[part])
    rows = []
    for kind, leaf, rgb in shapes(part):
        share = float(np.exp(rng.uniform(np.log(0.02), np.log(0.5))))
        left = chew(leaf, rng, share)
        true = 100 * (1 - left.sum() / leaf.sum())
        row = {"kind": kind, "true": round(true, 2)}
        if part == "photos":
            try:
                found = find_leaves(eat_photo(rgb, leaf, left, rng))
                row["Bite Size"] = measure(max((m for m, _ in found), key=lambda m: m.sum()))["percent"]
            except NoLeaf:
                row["Bite Size"] = None
        else:
            row["Bite Size"] = measure(left, bites(left))["percent"]
            for name, f in ALL.items():
                row[name] = float(100 * (1 - left.sum() / (f(left) | left).sum()))
        rows.append(row)
    true = np.array([r["true"] for r in rows])
    new = np.array([part == "develop" or not r["kind"].startswith(SEEN) for r in rows])
    out = {"leaves": len(rows), "new_species_leaves": int(new.sum()), "not_found": sum(r["Bite Size"] is None for r in rows), "methods": {}}
    print(len(rows), "leaves; true damage: median", np.median(true).round(1), "refused", out["not_found"])
    for name in [k for k in rows[0] if k not in ("kind", "true")]:
        e = np.array([np.nan if r[name] is None else r[name] - r["true"] for r in rows])
        a = np.abs(e)
        s = {"typical": np.nanmedian(a), "average": np.nanmean(a), "lean": np.nanmean(e), "within_5": 100 * np.nanmean(a <= 5), "new_typical": np.nanmedian(a[new]), "new_average": np.nanmean(a[new])}
        s |= {f"average_{lo}_{hi}": np.nanmean(a[(true >= lo) & (true < hi)]) for lo, hi in ((0, 10), (10, 25), (25, 100))}
        out["methods"][name] = {k: round(float(v), 2) for k, v in s.items()}
        print(f"{name:28s}", out["methods"][name])
    (ROOT / f"evaluation/{part}.json").write_text(json.dumps(out | {"rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
