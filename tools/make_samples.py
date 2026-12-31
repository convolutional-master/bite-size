"""Makes the "Eaten by the computer" example: a whole leaf from the test set, eaten by the test insects, so the true answer is known.
The one on the page was picked because its error is about the typical one, not the smallest.

python -m tools.make_samples "33." iPAD2_C33_EX02 1 0.17"""

import sys
from pathlib import Path

import cv2
import numpy as np

from evaluation.chew import chew
from evaluation.score import eat_photo

ROOT = Path(__file__).resolve().parent.parent


def make(kind, name, seed, share):
    folder = next((ROOT / ".cache/uci/x/BW").glob(kind + "*"))
    truth = cv2.imread(str(folder / f"{name}_B.TIFF"), 0) > 127
    photo = cv2.cvtColor(cv2.imread(str(ROOT / ".cache/uci/x/RGB" / folder.name / f"{name}.JPG")), cv2.COLOR_BGR2RGB)
    rng = np.random.default_rng(seed)
    left = chew(truth, rng, share)
    eaten = cv2.dilate((truth & ~left).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0  # leave no thin rim behind
    return eat_photo(photo, eaten, cv2.dilate(left.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, rng), 100 * (1 - left.sum() / truth.sum())


if __name__ == "__main__":
    picture, true = make(sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
    cv2.imwrite(str(ROOT / "webapp/samples/computer.jpg"), cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"truly eaten: {true:.1f}%")
