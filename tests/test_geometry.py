"""Tests for the pixel-spacing switch: the 0.375 mm/px geometry next to the default 0.45 mm/px.

Usage:
    pytest tests/test_geometry.py
    python tests/test_geometry.py

preprocess reads KNEE_MM_PER_PX once at import, so each check that depends on the spacing runs in
a child process with the variable set.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "..", "src")
sys.path.insert(0, _SRC)
sys.path.insert(0, os.path.join(_HERE, "..", "scripts"))


def _child(mm, code):
    """Run `code` in a child process with KNEE_MM_PER_PX=mm and return its last stdout line, parsed as JSON."""
    env = dict(os.environ, KNEE_MM_PER_PX=str(mm))
    pre = f"import sys, json; sys.path.insert(0, {_SRC!r}); import numpy as np\n"
    r = subprocess.run([sys.executable, "-c", pre + code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_the_table_at_both_geometries():
    """Each spacing selects its own window sizes, crop margin and cache directory."""
    g45 = _child(0.45, "import preprocess as P, normalise as N, data as D\n"
                       "print(json.dumps(dict(g=P.geometry(), m=N.MARGIN, c=D.DEFAULT_CACHE)))")
    g375 = _child(0.375, "import preprocess as P, normalise as N, data as D\n"
                         "print(json.dumps(dict(g=P.geometry(), m=N.MARGIN, c=D.DEFAULT_CACHE)))")
    # 0.45 mm/px: the geometry of the default cache, the trained models and the other tests.
    assert g45["g"] == dict(mm_per_px=0.45, train_mm=144.0, train_side=320, store_mm=168.3, store_side=374)
    assert g45["m"] == 27 and g45["c"].endswith(os.path.join("data", "cache"))
    assert g375["g"] == dict(mm_per_px=0.375, train_mm=144.0, train_side=384, store_mm=168.0, store_side=448)
    assert g375["m"] == 32 and g375["c"].endswith(os.path.join("data", "cache_0375"))
    # Same 144 mm training field; the 0.375 margin (12.0 mm) is within 0.45 mm of the 0.45 margin (12.15 mm).
    assert abs(g375["m"] * 0.375 - 27 * 0.45) < 0.45


def test_unknown_spacing_is_refused():
    """A KNEE_MM_PER_PX value with no geometry table entry fails at import."""
    env = dict(os.environ, KNEE_MM_PER_PX="0.3")
    r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {_SRC!r}); import preprocess"],
                       env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "no geometry" in r.stderr


# A synthetic slice at 0.31 mm/px (the median native spacing), 600 x 600 px = 186 mm: a bright dot 20 mm
# right of and 10 mm below the centre, on a smooth background.
_IMG = ("yy, xx = np.mgrid[0:600, 0:600].astype(np.float32)\n"
        "img = 500 + 200*np.sin(yy/37.0) + 150*np.cos(xx/23.0)\n"
        "cy, cx = 299.5 + 10/0.31, 299.5 + 20/0.31\n"
        "img += 3000*np.exp(-((yy-cy)**2 + (xx-cx)**2) / (2*(1.5/0.31)**2))\n")


def test_same_anatomy_at_both_geometries():
    """Both spacings put the dot at the same millimetre position and give the same image on a common grid."""
    code = (_IMG + "import preprocess as P\n"
            "w = P.train_window(P.resample_and_crop(img, 0.31, 0.31)[None])[0]\n"
            "np.save(sys.argv[1] if len(sys.argv) > 1 else OUT, w)\n")
    with tempfile.TemporaryDirectory() as d:
        out = {}
        for mm in (0.45, 0.375):
            f = os.path.join(d, f"w{mm}.npy")
            _child(mm, f"OUT = {f!r}\n" + code + "print(json.dumps(dict(shape=list(np.load(OUT).shape))))")
            out[mm] = np.load(f)
    a, b = out[0.45], out[0.375]
    assert a.shape == (320, 320) and b.shape == (384, 384)
    # The dot's offset from the window centre, in mm, at each spacing.
    for w, mm in ((a, 0.45), (b, 0.375)):
        y, x = np.unravel_index(np.argmax(w), w.shape)
        c = (w.shape[0] - 1) / 2
        assert abs((y - c) * mm - 10) < mm and abs((x - c) * mm - 20) < mm, (mm, y, x)
    # The 0.375 window brought to 320 px is the 0.45 window, up to interpolation.
    import cv2
    b320 = cv2.resize(b, (320, 320), interpolation=cv2.INTER_AREA)
    r = np.corrcoef(a.ravel(), b320.ravel())[0, 1]
    assert r > 0.99, r


def test_content_bounds_hold_the_same_millimetres():
    """content_bounds marks a 150 mm acquisition as a 150 mm rectangle of the stored window at both spacings."""
    code = ("import normalise as N\n"
            "print(json.dumps(dict(b=list(map(int, N.content_bounds(300, 300, 0.5, 0.5))), mm=N.MM_PER_PX)))")
    for mm in (0.45, 0.375):
        r = _child(mm, code)
        y0, y1, x0, x1 = r["b"]
        assert abs((y1 - y0) * mm - 150) <= mm and abs((x1 - x0) * mm - 150) <= mm, (mm, r["b"])


def test_infer_refuses_a_model_of_another_geometry():
    """infer.load_model refuses a checkpoint trained at a spacing other than the process's own."""
    # The spacing check runs before the net is built, so an empty state dict reaches it. A manifest without
    # a geometry entry means a 0.45 mm/px model.
    code = ("import torch, infer as I\n"
            "ok = []\n"
            "for man, name in (({'geometry': {'mm_per_px': 0.375}}, 'm375'), ({}, 'm45')):\n"
            "    p = OUT + name + '.pt'\n"
            "    torch.save({'model': {}, 'manifest': man}, p)\n"
            "    try:\n"
            "        I.load_model(p, 'cpu'); ok.append('loaded')\n"
            "    except ValueError as e:\n"
            "        ok.append('refused' if 'mm/px' in str(e) else 'other ValueError')\n"
            "    except Exception as e:\n"
            "        ok.append('built')          # got past the check: failed later, building the net\n"
            "print(json.dumps(ok))")
    with tempfile.TemporaryDirectory() as d:
        at45 = _child(0.45, f"OUT = {os.path.join(d, 'a')!r}\n" + code)
        at375 = _child(0.375, f"OUT = {os.path.join(d, 'b')!r}\n" + code)
    assert at45 == ["refused", "built"], at45        # 0.45 process: refuses the 0.375 model only
    assert at375 == ["built", "refused"], at375      # 0.375 process: refuses the old (0.45) model only


def test_shard_plan_repack_tiles_and_respects_the_caps():
    """repack keeps the series order, packs offsets without gaps and keeps every part and shard under its cap."""
    import make_shard_plan as MP
    rng = np.random.default_rng(0)
    n = rng.integers(10, 60, size=400)
    plan = pd.DataFrame(dict(SeriesInstanceUID=[f"s{i}" for i in range(400)], n_slices=n,
                             shard=np.repeat([0, 1], 200), part=0, offset=0, shard_offset=0))
    sb = 448 * 448 * 2
    new = MP.repack(plan, sb, shard_bytes=900 * sb, part_bytes=130 * sb)
    assert list(new.SeriesInstanceUID) == list(plan.SeriesInstanceUID)         # order kept
    assert (new.groupby(["shard", "part"]).n_slices.sum() <= 130).all()
    assert (new.groupby("shard").n_slices.sum() <= 900).all()
    for _, g in new.groupby(["shard", "part"]):
        assert (g.offset.values == np.concatenate([[0], np.cumsum(g.n_slices.values)[:-1]])).all()
    for _, g in new.groupby("shard"):
        assert (g.shard_offset.values == np.concatenate([[0], np.cumsum(g.n_slices.values)[:-1]])).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
    print("all geometry checks pass")
