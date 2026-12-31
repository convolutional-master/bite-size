"""Makes the pictures for the README.   python -m tools.make_docs"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from bite_size.find import shrink
from webapp.app import frame, study

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    (ROOT / "docs").mkdir(exist_ok=True)
    photo = shrink(cv2.cvtColor(cv2.imread(str(ROOT / "webapp/samples/bees.jpg")), cv2.COLOR_BGR2RGB))
    rows, whole, when, gone = study(photo)
    print([round(r["percent"], 1) for r in rows])
    s = 860 / photo.shape[1]
    small = [cv2.resize(v.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for v in (photo, whole, when, gone)]
    small[3] = small[3] > 0.5
    n = 30
    frames = [Image.fromarray(frame(*small, k / n)) for k in range(n + 1)]
    palette = frames[-1].quantize(200, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(ROOT / "docs/bees.gif", save_all=True, append_images=frames[1:], duration=[1500] + [80] * (n - 1) + [2600], loop=0, optimize=True)
    marked = photo.copy()
    marked[gone] = (255, 84, 54)
    pair = np.hstack([marked, np.full((photo.shape[0], 24, 3), 255, np.uint8), whole])
    cv2.imwrite(str(ROOT / "docs/before_after.jpg"), cv2.cvtColor(cv2.resize(pair, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
