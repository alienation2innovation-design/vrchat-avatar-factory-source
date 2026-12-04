"""S1 detectors: swatch tint, coverage, and the Blender synthetic (coloured sphere -> decimated sphere bake reproduces the colour)."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tools.phase import s1_albedo_tint as T

BLENDER = Path(r"C:\Tools\Blender\4.5.12\blender.exe")
ROOT = Path(__file__).resolve().parents[3]


def test_tint_swaps_skin_keeps_painted_features_and_shading():
    raw = np.zeros((8, 8, 3))
    raw[:] = [0.78, 0.55, 0.85]                       # source skin
    raw[0:2, 0:2] = [0.55, 0.85, 0.15]                # a painted green eye
    raw[4:6, 4:6] = [0.39, 0.275, 0.425]              # a shaded patch of skin: half the luminance
    valid = np.ones((8, 8), bool)
    skin = T.skin_mask(raw, valid)
    assert not skin[0:2, 0:2].any() and skin[4:6, 4:6].all()
    sw = T.hex_rgb("#8B6FAE")
    out = T.tint(raw, skin, sw, denoise_sigma=0)
    assert np.allclose(out[7, 7], sw, atol=0.01)                       # plain skin becomes the swatch
    assert np.allclose(out[0, 0], [0.55, 0.85, 0.15])                  # the eye keeps its colour
    assert out[4, 4].sum() < out[7, 7].sum() * 0.75                    # shading survives


def test_coverage_reports_uncovered_uv_area():
    uv = np.zeros((10, 10), bool)
    uv[:, :5] = True
    valid = np.zeros((10, 10), bool)
    valid[:, :4] = True
    c = T.coverage(valid, uv)
    assert abs(c["coverage"] - 0.8) < 1e-9 and abs(c["invalid_fraction"] - 0.2) < 1e-9


@pytest.mark.skipif(not BLENDER.exists(), reason="pinned Blender absent")
def test_blender_synthetic_sphere_bake_reproduces_the_colour(tmp_path):
    out = tmp_path / "r.json"
    r = subprocess.run([str(BLENDER), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(ROOT / "tools/phase/s1_synthetic_bake.py"), "--", str(out)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-500:]
    d = json.loads(out.read_text())
    assert d["face_centre_texels_correct"] >= 0.99, d
    assert np.allclose(d["mean_baked_color_of_matching_texels"], d["color_in"], atol=0.02), d


def test_tint_denoises_the_skin_dither_but_not_the_features():
    rng = np.random.default_rng(0)
    raw = np.zeros((64, 64, 3))
    raw[:] = [0.78, 0.55, 0.85]
    dither = (np.indices((64, 64)).sum(axis=0) % 2) * 0.08                   # 1-px checker on the skin
    raw += dither[..., None]
    raw[10:14, 10:14] = [0.55, 0.85, 0.15]                                   # an eye
    valid = np.ones((64, 64), bool)
    skin = T.skin_mask(raw, valid)
    out = T.tint(raw, skin, T.hex_rgb("#8B6FAE"), denoise_sigma=2.0)
    flat = out[30:50, 30:50]
    assert flat.std(axis=(0, 1)).max() < 0.2 * np.std(raw[30:50, 30:50], axis=(0, 1)).max() + 0.01
    assert np.allclose(out[11, 11], [0.55, 0.85, 0.15])
