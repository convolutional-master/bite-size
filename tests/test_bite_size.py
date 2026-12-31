import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from bite_size.find import NoLeaf, apart, find_leaves, trim_stalk
from bite_size.heal import fold, growth, heal
from bite_size.whole import back, filled, imagine, measure, turned
from evaluation.chew import chew
from training.bites import eat
from webapp import app as web


def oval(shape=(420, 520), at=(260, 210), size=(170, 90), angle=20):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, at, size, angle, 0, 360, 1, -1)
    return m > 0


def photo(mask, leaf=(60, 120, 50), paper=(238, 236, 230), shadow=False):
    rng = np.random.default_rng(0)
    img = np.empty((*mask.shape, 3), np.float32)
    img[:] = paper
    img *= np.linspace(1, 0.86, mask.shape[1])[None, :, None]  # light falls off to one side
    if shadow:
        s = cv2.GaussianBlur(np.roll(mask, (12, 14), (0, 1)).astype(np.float32), (0, 0), 5)
        img *= (1 - 0.35 * s)[..., None]
    img[mask] = np.array(leaf) * (1 + 0.1 * np.sin(np.nonzero(mask)[1] / 7))[:, None]
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def overlap(a, b):
    return (a & b).sum() / (a | b).sum()


# --- finding leaves ---
@pytest.mark.parametrize("colors", [((60, 120, 50), (238, 236, 230)), ((120, 90, 60), (240, 110, 150)), ((150, 40, 40), (175, 175, 165))])
def test_finds_the_leaf_and_not_its_shadow(colors):
    m = oval()
    (found, _), = find_leaves(photo(m, *colors, shadow=True))
    assert overlap(found, m) > 0.96


def test_holes_and_bites_stay_open():
    m = oval()
    m[190:215, 250:280] = False
    m &= ~oval(at=(330, 150), size=(30, 30))
    (found, _), = find_leaves(photo(m))
    assert overlap(found, m) > 0.96 and not found[200, 265]


def test_two_touching_leaves_are_two():
    a, b = oval((420, 700), (190, 200), (150, 80), 0), oval((420, 700), (488, 200), (150, 80), 0)
    assert len(apart(a | b)) == 2 and len(find_leaves(photo(a | b))) == 2


def test_a_leaf_eaten_nearly_in_half_is_still_one():
    m = oval(size=(170, 100), angle=0)
    m[210 - 100:240, 250:275] = False
    assert len(apart(m)) == 1


def test_stalk_is_trimmed_but_a_pointed_leaf_is_not():
    m = oval(angle=0)
    s = m.astype(np.uint8)
    cv2.line(s, (425, 210), (505, 215), 1, 5)
    assert overlap(trim_stalk(s > 0), m) > 0.99
    d = np.zeros((300, 400), np.uint8)
    cv2.fillPoly(d, [np.array([[20, 150], [150, 90], [380, 150], [150, 210]])], 1)
    assert overlap(trim_stalk(d > 0), d > 0) > 0.97


def test_empty_paper_is_refused():
    with pytest.raises(NoLeaf):
        find_leaves(photo(np.zeros((300, 400), bool)))


# --- picturing the whole leaf ---
def test_eight_views_can_be_undone():
    x = np.arange(12 * 12).reshape(12, 12)
    assert all((back(turned(x, k), k) == x).all() for k in range(8))


def test_holes_need_no_guessing():
    m = oval()
    whole = m.copy()
    m[200:216, 250:270] = False
    assert (filled(m) == whole).all()
    r = measure(m)
    assert r["holes"] == 1 and r["edge_bites"] == 0
    assert r["percent"] == pytest.approx(100 * 320 / whole.sum(), abs=0.3)


def test_a_whole_leaf_is_whole():
    assert measure(oval())["percent"] < 1.5


@pytest.mark.parametrize("angle", [0, 40, 110])
def test_a_round_bite_is_measured(angle):
    m = oval(angle=angle)
    c = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]
    x, y = c[len(c) // 3]
    left = m & ~oval(at=(int(x), int(y)), size=(45, 45))
    true = 100 * (1 - left.sum() / m.sum())
    r = measure(left)
    assert r["percent"] == pytest.approx(true, abs=2.5) and r["edge_bites"] == 1


def test_size_of_the_picture_does_not_matter():
    m = oval() & ~oval(at=(260, 125), size=(40, 40))
    big = cv2.resize(m.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) > 0
    assert measure(big)["percent"] == pytest.approx(measure(m)["percent"], abs=1)
    assert imagine(m)[0].shape == m.shape


# --- growing back ---
def test_mirror_line_is_found():
    m = oval(angle=35)
    M, match = fold(m)
    flipped = cv2.warpAffine(m.astype(np.uint8), M, m.shape[::-1]) > 0
    assert match > 0.95 and overlap(m, flipped) > 0.95


def test_only_the_missing_part_is_painted():
    m = oval()
    left = m & ~oval(at=(300, 140), size=(45, 45))
    img = photo(left)
    out = heal(img, left, m & ~left)
    far = cv2.dilate((m & ~left).astype(np.uint8), np.ones((25, 25))) == 0
    assert (out[far] == img[far]).all()
    assert np.abs(out[m & ~left].mean(0) - img[left].mean(0)).max() < 25
    t = growth(left, m & ~left)
    assert t.max() == pytest.approx(1) and (t[left] == 0).all()


def test_pretend_insects_eat_about_what_they_should():
    m = oval()
    rng = np.random.default_rng(1)
    for share in (0.05, 0.2, 0.4):
        for left in (chew(m, rng, share), eat(m, rng)):
            assert (left & ~m).sum() == 0 and 0.2 < left.sum() / m.sum() <= 1
            assert cv2.connectedComponents(left.astype(np.uint8), connectivity=4)[0] == 2


# --- the website ---
client = TestClient(web.app)


def upload(img):
    return {"file": ("p.png", io.BytesIO(cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes()), "image/png")}


def test_whole_journey():
    m = oval()
    left = m & ~oval(at=(300, 140), size=(45, 45))
    j = client.post("/api/leaves", files=upload(photo(left))).json()
    assert len(j["leaves"]) == 1 and j["percent"] == pytest.approx(100 * (1 - left.sum() / m.sum()), abs=3)
    g = client.get(f"/api/gif/{j['id']}")
    assert g.status_code == 200 and g.content.startswith(b"GIF8")


def test_neighbours_are_not_missing_pieces():
    a, b = oval((420, 700), (180, 200), (140, 80), 0), oval((420, 700), (490, 200), (140, 80), 0)
    b &= ~oval((420, 700), (360, 200), (50, 50), 0)
    rows, *_, gone = web.study(photo(a | b))
    assert len(rows) == 2 and not (gone & a & ~b)[:, :300].any()


def test_bad_uploads():
    assert client.post("/api/leaves", files={"file": ("x.jpg", b"no", "image/jpeg")}).status_code == 415
    assert client.post("/api/leaves", files=upload(np.full((300, 300, 3), 240, np.uint8))).status_code == 422
    assert client.get("/api/gif/unknown").status_code == 404
    assert client.get("/sample/bees").status_code == 200 and client.get("/sample/other").status_code == 404
    assert "Bite Size" in client.get("/").text
