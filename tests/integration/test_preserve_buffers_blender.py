# tests/integration/test_preserve_buffers_blender.py
"""The buffers stage on the committed featured_sheet synthetic: five
repeated identical Workbench renders must differ by nothing in depth, and
the owner-id buffer must carry exactly the sheet's two domains. The
`blender` marker skips only when the pinned Blender is absent."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af")):
    if p not in sys.path:
        sys.path.insert(0, str(p))

pytestmark = pytest.mark.blender

SIZE_PX = 128


def test_buffers_stage_is_deterministic_and_carries_owner_ids(tmp_path: Path):
    from tools import lb_qa
    from factory.preserve import buffers, formats
    from tests.fixtures.preserve.synthetic import gen

    V, F, fc, _feats = gen.featured_sheet()
    subject = tmp_path / "subject"
    formats.write_package(subject, {"V": V, "F": F, "owner_face": fc,
                                    "origin_face": np.arange(len(V), dtype=np.int64)},
                          {"kind": "synthetic-subject", "source_sha256": "0" * 64, "synthetic": True})
    out = tmp_path / "buffers"
    job = {"schema": "af-preserve-blender-job/1", "action": "buffers",
           "repo_root": str(REPO_ROOT), "source_sha256": "0" * 64,
           "inputs": {"subject": str(subject),
                      # looking down -Z at the sheet: right = +X, up = +Y
                      "cameras": [{"name": "front", "right": [1, 0, 0], "up": [0, 1, 0],
                                   "size_px": SIZE_PX}],
                      "ortho_scale_m": 1.1, "centre": [0.5, 0.5, 0.0], "repeats": 5,
                      "textured": False},
           "outputs": {"package": str(out)}}
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8", newline="\n")
    result = lb_qa.run_stage("preserve_buffers_stage", ["--job", str(job_path)],
                             timeout=1800, quiet=False)
    assert result["ok"], result

    arrays, meta = formats.read_package(out)
    assert meta["repeats"] == 5 and meta["camera_digest"] and meta["render_digest"]
    for k in range(5):
        assert arrays[f"depth_front_{k}"].shape == (SIZE_PX, SIZE_PX)
        assert arrays[f"normal_front_{k}"].shape == (SIZE_PX, SIZE_PX, 3)
        assert arrays[f"rgb_front_{k}"].dtype == np.uint8
    # a deterministic Workbench render: the depth buffer does not move at all
    # render_noise reads its buffer names from repeats[0] and then indexes EVERY
    # repeat by them, so the key names the BUFFER and the list carries the
    # repeats. Keying each dict by its own repeat index raised KeyError on
    # repeat 1 -- which is how this call was written until 2026-09-13, and it
    # never showed, because a `blender`-marked test skips wherever the pinned
    # Blender is absent. A test that cannot run is not a green one.
    noise = buffers.render_noise([{"depth_front": arrays[f"depth_front_{k}"],
                                   "normal_front": arrays[f"normal_front_{k}"]}
                                  for k in range(5)])
    assert noise["depth"] == 0.0
    assert noise["iou"] == 0.0
    # the sheet is 1 m across in a 1.1 m frame: most of the buffer is subject
    depth = arrays["depth_front_0"]
    assert 0.6 < np.isfinite(depth).mean() < 0.95
    # the owner-id buffer carries the sheet's two domains and nothing else
    ids = arrays["id_front_0"]
    owners = np.unique(ids[ids >= 0])
    assert owners.tolist() == [0, 1]
    assert (ids[~np.isfinite(depth)] == -1).all()
    # the correspondence buffer names real faces of the subject
    faces = arrays["face_front_0"]
    assert faces[faces >= 0].max() < len(F) and (faces[np.isfinite(depth)] >= 0).all()
    # the raised class-1 corner of the sheet is nearer the camera than the flat sheet
    class1 = (ids == 1) & np.isfinite(depth)
    class0 = (ids == 0) & np.isfinite(depth)
    assert np.median(depth[class1]) < np.median(depth[class0])
    assert not any(tmp_path.glob("**/*.blend"))
