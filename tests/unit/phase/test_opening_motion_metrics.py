"""opening_motion_metrics: the figures are fractions of REST AREA, so subdividing a stretched region does not change them (the count of stretched edges would double)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.phase import opening_motion_metrics as O


def _write(d, R, P, T):
    (d / "dump").mkdir(parents=True)
    json.dump({"vertices": len(R), "triangles": np.array(T).ravel().tolist(), "host": list(range(len(R)))}, open(d / "dump/geometry.json", "w"))
    R.astype("<f4").tofile(d / "dump/rest_V.f32")
    R.astype("<f4").tofile(d / "dump/rest_driven_V.f32")
    P.astype("<f4").tofile(d / "dump/pose_driven_V.f32")


def _grid(n):
    xs = np.linspace(0, 0.1, n + 1)
    R = np.array([[x, y, 0.0] for y in xs for x in xs])
    T = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            T += [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
    return R, T


def test_fractions_do_not_change_when_the_stretched_region_is_subdivided(tmp_path):
    out = []
    for n in (4, 8):
        R, T = _grid(n)
        P = R.copy()
        P[:, 0] *= 2.5          # every edge along x is stretched 2.5x
        _write(tmp_path / str(n), R, P, T)
        m = O.measure(tmp_path / str(n), (0.05, 0.05, 0.0), 0.2, "pose")
        out.append(m)
    assert out[0]["stretch2_area"] == out[1]["stretch2_area"] == 1.0
    assert out[0]["triangles"] * 4 == out[1]["triangles"]       # the raw triangle count differs, the fraction does not


def test_an_unstretched_pose_reads_zero(tmp_path):
    R, T = _grid(4)
    _write(tmp_path, R, R.copy(), T)
    m = O.measure(tmp_path, (0.05, 0.05, 0.0), 0.2, "pose")
    assert m["stretch2_area"] == 0.0 and m["fold_area"] == 0.0 and abs(m["edge_p99"] - 1.0) < 1e-6
