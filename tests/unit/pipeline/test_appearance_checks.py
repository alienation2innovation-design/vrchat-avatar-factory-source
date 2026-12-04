"""Feature loss on the baked appearance (2026-10-24): gold trim coverage per height band against the shaped source.  Synthetic textures plus the saved f4 (skip when absent)."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from tests.unit.pipeline.test_s6_hybrid import tube
from tools.phase import appearance_checks as AC

SHIP = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f4")
F4 = "e373b63d411e9969a2d7bf867e6b5f28a8766351c9bb6144e40781be598ce8b0"


def _tex(gold_share, size=256):
    a = np.zeros((size, size, 3), np.uint8)
    a[:] = (10, 70, 45)                                              # dark emerald
    n = int(size * gold_share)
    a[:, :n] = (180, 150, 60)                                        # gold
    return a


def _shell():
    V, F = tube(0.15, 0.2, 1.0, nz=80, nth=96)
    uv = np.stack([(np.arctan2(V[:, 1], V[:, 0]) + np.pi) / (2 * np.pi), (V[:, 2] - 0.2) / 0.8], 1)
    return V, F, uv


def test_equal_trim_coverage_passes_and_half_the_trim_fails():
    V, F, uv = _shell()
    src = _tex(0.10)
    assert AC.trim_coverage(V, F, uv, _tex(0.10), V, F, uv, src)["pass"]
    lost = AC.trim_coverage(V, F, uv, _tex(0.04), V, F, uv, src)
    assert not lost["pass"] and lost["min_ratio"] < AC.MIN_RATIO and lost["bad_bands"]


def test_smeared_trim_over_the_cap_also_fails():
    V, F, uv = _shell()
    r = AC.trim_coverage(V, F, uv, _tex(0.30), V, F, uv, _tex(0.10))
    assert not r["pass"] and r["max_ratio"] > AC.MAX_RATIO


def test_missing_texture_or_a_source_without_trim_is_unmeasured_never_a_pass():
    V, F, uv = _shell()
    assert AC.trim_coverage(V, F, uv, None, V, F, uv, _tex(0.1))["status"] == "UNMEASURED"
    nothing = AC.trim_coverage(V, F, uv, _tex(0.1), V, F, uv, _tex(0.0))
    assert nothing["status"] == "UNMEASURED" and nothing["pass"] is False


def test_f4_loses_half_of_its_trim_on_the_thighs_a_texture_cause_finding():
    from PIL import Image
    p = SHIP / "trousers.npz"
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != F4:
        pytest.skip("saved f4 absent")
    s, f = np.load(SHIP / "trousers.source.npz"), np.load(p)
    r = AC.trim_coverage(f["V"], f["F"], f["UV"], np.asarray(Image.open(SHIP / "trousers_albedo.png").convert("RGB")), s["V"], s["F"], s["UV"],
                         np.asarray(Image.open(SHIP / "trousers_source_albedo.png").convert("RGB")))
    assert not r["pass"] and r["evidence_cause"] == "TEXTURE" and {b[0] for b in r["bad_bands"]} == {0.3, 0.35}
