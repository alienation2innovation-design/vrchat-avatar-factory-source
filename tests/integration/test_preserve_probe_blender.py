# tests/integration/test_preserve_probe_blender.py
"""The probe on the pinned Lord Z source scene: welded proxy, classes,
reachability. The `blender` marker skips only when the pinned Blender is
absent; an absent source package is the typed refusal SOURCE_HASH_MISMATCH."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af")):
    if p not in sys.path:
        sys.path.insert(0, p)

pytestmark = pytest.mark.blender

SOURCE_PIN = REPO_ROOT / "contracts" / "components" / "lord-z" / "source-import.json"


def _scene():
    from factory.preserve.refusals import refuse
    pin = json.loads(SOURCE_PIN.read_text("utf-8"))
    package = REPO_ROOT / Path(*pin["package_path"].split("/"))
    manifest = json.loads((package / "package.json").read_text("utf-8"))
    blend = package / "source-scene.blend"
    if not blend.is_file():
        refuse("SOURCE_HASH_MISMATCH", f"the pinned source scene {blend} is absent on this machine")
    return blend, manifest["members"]["source-scene.blend"]["sha256"], pin


def test_probe_exports_a_sealed_package(tmp_path: Path):
    """Writes to $env:PRESERVE_PROBE_OUT when set (the canonical local store
    builds/_preserve/probe/lord-z-full-body), else into tmp_path."""
    import os
    from tools import lb_qa
    from factory.preserve import formats
    blend, sha, pin = _scene()
    out = Path(os.environ["PRESERVE_PROBE_OUT"]) if os.environ.get("PRESERVE_PROBE_OUT") else tmp_path / "probe"
    out.parent.mkdir(parents=True, exist_ok=True)
    job = {"schema": "af-preserve-blender-job/1", "action": "probe",
           "repo_root": str(REPO_ROOT), "source_sha256": pin["sources"][0]["sha256"],
           "inputs": {"scene": str(blend), "scene_sha256": sha,
                      "object": "LZ_body_Mesh_0", "basecolor_image": "Image_0",
                      "weld_distance_m": 2e-5, "directions": 64, "face_ids": None},
           "outputs": {"package": str(out)}}
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8", newline="\n")
    result = lb_qa.run_stage("preserve_probe_stage", ["--job", str(job_path)],
                             timeout=3600, quiet=False)
    assert result["ok"], result
    arrays, meta = formats.read_package(out)
    assert arrays["F"].shape[1] == 3 and arrays["V"].shape[1] == 3
    assert arrays["reachable"].dtype == np.bool_
    assert 0.5 < arrays["reachable"].mean() <= 1.0     # most of a body is reachable
    assert meta["proxy_vs_source_max_m"] == 0.0
    assert meta["scene_sha256"] == sha
    assert hashlib.sha256(blend.read_bytes()).hexdigest() == sha   # untouched
