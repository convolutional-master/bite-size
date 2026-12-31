"""Bite Size as a local website.   python -m webapp   then open http://127.0.0.1:5028"""

import base64
import io
import secrets
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from bite_size.find import NoLeaf, find_leaves, shrink
from bite_size.heal import growth, heal
from bite_size.whole import bites, measure

HERE = Path(__file__).parent
MAX_BYTES, KEEP = 20_000_000, 6
SAMPLES = {"bees", "computer"}

app = FastAPI(title="Bite Size", docs_url=None, redoc_url=None)
done: OrderedDict = OrderedDict()  # the last few results, in memory only
lock, busy = threading.Lock(), threading.Lock()


def link(rgb, kind=".jpg"):
    ok, data = cv2.imencode(kind, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90] if kind == ".jpg" else [])
    return f"data:image/{'jpeg' if kind == '.jpg' else 'png'};base64," + base64.b64encode(data).decode()


def study(rgb):
    """Everything about one photo."""
    leaves = find_leaves(rgb)
    whole, when, gone, rows = rgb.copy(), np.zeros(rgb.shape[:2], np.float32), np.zeros(rgb.shape[:2], bool), []
    every = np.any([m for m, _ in leaves], 0)
    for i, (left, _) in enumerate(leaves, 1):
        eaten = bites(left) & ~(every & ~left)  # a neighbour is not a missing piece
        if eaten.any():
            whole = heal(whole, left, eaten)
            when = np.maximum(when, growth(left, eaten))
            gone |= eaten
        c = np.vstack([p[:, 0] for p in cv2.findContours((left | eaten).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]]).astype(np.float32)
        (cx, cy), size, _ = cv2.minAreaRect(c)
        rows.append({"n": i, "x": float(cx), "y": float(cy), "length_px": float(max(size)), "box": [float(v) for v in cv2.boundingRect(c.astype(np.int32))]} | measure(left, eaten))
    return rows, whole, when, gone


@app.post("/api/leaves")
def leaves(file: UploadFile = File(...)):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "That photo is larger than 20 MB. Choose a smaller one.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise HTTPException(415, "That file is not a photo I can open. Use a JPG or PNG.")
    if min(img.shape[:2]) < 150:
        raise HTTPException(422, "That photo is too small.")
    rgb = shrink(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    with busy:
        try:
            rows, whole, when, gone = study(rgb)
        except NoLeaf as e:
            raise HTTPException(422, str(e))
    key = secrets.token_urlsafe(12)
    with lock:
        done[key] = (rgb, whole, when, gone)
        while len(done) > KEEP:
            done.popitem(last=False)
    a = np.where(gone, np.clip(when * 250 + 5, 5, 255), 0).astype(np.uint8)
    left, eaten = sum(r["left_px"] for r in rows), sum(r["eaten_px"] for r in rows)
    return {"id": key, "width": rgb.shape[1], "height": rgb.shape[0], "photo": link(rgb), "whole": link(whole), "when": link(np.dstack([a, a, a]), ".png"),
            "leaves": rows, "percent": 100 * eaten / (left + eaten)}


def frame(photo, whole, when, gone, t):
    """The photo at moment t: 0 is eaten, 1 is whole. A pale line marks the growing edge."""
    a = np.clip((t * 1.12 - when) / 0.05, 0, 1) * gone
    edge = np.clip(1 - np.abs(t * 1.12 - 0.03 - when) / 0.05, 0, 1) * gone * (0 < t < 1)
    out = photo * (1 - a[..., None]) + whole * a[..., None]
    return np.clip(out * (1 - 0.65 * edge[..., None]) + np.array([226, 255, 130]) * 0.65 * edge[..., None], 0, 255).astype(np.uint8)


@app.get("/api/gif/{key}")
def gif(key: str):
    with lock:
        item = done.get(key)
    if item is None:
        raise HTTPException(404, "This photo is no longer in memory. Please add it again.")
    s = min(1, 720 / max(item[0].shape[:2]))
    small = [cv2.resize(v.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for v in item]
    small[3] = small[3] > 0.5
    n = 26
    frames = [Image.fromarray(frame(*small, k / n)) for k in range(n + 1)]
    palette = frames[-1].quantize(200, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    out = io.BytesIO()
    frames[0].save(out, "GIF", save_all=True, append_images=frames[1:], duration=[1100] + [80] * (n - 1) + [2200], loop=0, optimize=True)
    return Response(out.getvalue(), media_type="image/gif", headers={"Content-Disposition": 'attachment; filename="leaf-grows-back.gif"'})


@app.get("/sample/{name}")
def sample(name: str):
    if name not in SAMPLES:
        raise HTTPException(404, "I don't have that example.")
    return FileResponse(HERE / "samples" / f"{name}.jpg")


app.mount("/", StaticFiles(directory=HERE / "static", html=True))
