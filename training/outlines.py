"""Leaf photos to clean outlines, 160 x 160, packed in one file."""

import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

SIZE = 160
# Flavia numbers its photos by species; these are the ranges, one per species
SPECIES = [(1001, 1059), (1060, 1122), (1123, 1194), (1195, 1267), (1268, 1323), (1324, 1385), (1386, 1437), (1438, 1496), (1497, 1551),
           (1552, 1616), (2001, 2050), (2051, 2113), (2114, 2165), (2166, 2230), (2231, 2290), (2291, 2346), (2347, 2423), (2424, 2485),
           (2486, 2546), (2547, 2612), (2616, 2675), (3001, 3055), (3056, 3110), (3111, 3175), (3176, 3229), (3230, 3281), (3282, 3334),
           (3335, 3389), (3390, 3446), (3447, 3510), (3511, 3563), (3566, 3621)]


# Flavia species that are also in the test set are left out: Japanese maple, southern magnolia, oleander
TESTED_FLAVIA = {4, 19, 28}
# the same for the hundred-species set
TESTED = {"Quercus_Suber", "Quercus_Robur", "Ilex_Aquifolium", "Acer_Palmatum", "Populus_Nigra", "Betula_Pubescens", "Tilia_Tomentosa", "Castanea_Sativa",
          "Crataegus_Monogyna", "Corylus_Avellana", "Populus_Alba", "Magnolia_Grandiflora", "Nerium_Oleander"}


def biggest(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    return lab == 1 + stats[1:, cv2.CC_STAT_AREA].argmax() if n > 1 else mask


def fill(mask):
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
    return out > 0


def square(mask, size=SIZE, margin=0.14):
    """Centred, scaled to fill the frame with room around it."""
    ys, xs = np.nonzero(mask)
    half = max(np.ptp(ys), np.ptp(xs)) / 2 * (1 + 2 * margin) + 1
    s = size / (2 * half)
    m = np.array([[s, 0, size / 2 - s * (xs.min() + xs.max()) / 2], [0, s, size / 2 - s * (ys.min() + ys.max()) / 2]])
    big = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(0.3, 0.4 / s))
    return cv2.warpAffine(big, m, (size, size), flags=cv2.INTER_LINEAR) > 0.5


def hundred(path):
    """One-hundred plant species leaves: black and white pictures in a zip file."""
    z = zipfile.ZipFile(path)
    names = sorted(n for n in z.namelist() if n.endswith(".jpg") and "/data/" in n)
    kinds = sorted({n.split("/")[-2] for n in names})
    print("left out because they are in the test:", [k for k in kinds if k.title() in TESTED])
    for n in names:
        k = n.split("/")[-2]
        if k.title() not in TESTED:
            m = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), 0) > 127
            yield 100 + kinds.index(k), fill(biggest(m))


def main(folder, out, zipped=None):
    masks, kinds = [], []
    for k, m in hundred(zipped) if zipped else ():
        masks.append(square(m))
        kinds.append(k)
    for k, (a, b) in enumerate(SPECIES):
        if k in TESTED_FLAVIA:
            continue
        for n in range(a, b + 1):
            img = cv2.imread(str(Path(folder) / f"{n}.jpg"))
            if img is None:
                continue
            img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
            _, m = cv2.threshold(cv2.GaussianBlur(sat, (0, 0), 1.2), 0, 255, cv2.THRESH_OTSU)
            m = fill(biggest(m > 0))
            if m.sum() > 1500:
                masks.append(square(m))
                kinds.append(k)
    np.savez_compressed(out, masks=np.packbits(np.array(masks), axis=-1), kinds=np.array(kinds), size=SIZE)
    print(len(masks), "outlines,", len(set(kinds)), "species")


if __name__ == "__main__":
    main(*sys.argv[1:])
