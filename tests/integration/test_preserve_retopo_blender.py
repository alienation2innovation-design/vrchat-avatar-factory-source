# tests/integration/test_preserve_retopo_blender.py
"""Delivery B on the Lord Z torso crop: probe package -> per-patch remesh
(Blender) -> operation zero, stitch, relax, reproject (host) -> assemble
(Blender). The `blender` marker skips only when the pinned Blender is absent;
an absent probe package is a typed refusal, never a skip."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af")):
    if p not in sys.path:
        sys.path.insert(0, p)

pytestmark = pytest.mark.blender

from tests.integration.test_preserve_spike_blender import _blender_remesh  # noqa: E402

RULES = REPO_ROOT / "contracts" / "preserve" / "lord-z" / "ownership-rules.json"
CROP = REPO_ROOT / "contracts" / "preserve" / "lord-z" / "torso-crop.json"
SPIKE_PARAMS = REPO_ROOT / "contracts" / "preserve" / "lord-z" / "spike-crops.json"


def _blender_assemble(package_path: Path, blend_path: Path):
    from tools import lb_qa
    job = {"schema": "af-preserve-blender-job/1", "action": "assemble",
           "repo_root": str(REPO_ROOT), "source_sha256": "0" * 64,
           "inputs": {"candidate": str(package_path)}, "outputs": {"blend": str(blend_path)}}
    jp = blend_path.parent / "assemble-job.json"
    jp.write_text(json.dumps(job), encoding="utf-8", newline="\n")
    return lb_qa.run_stage("preserve_assemble_stage", ["--job", str(jp)], timeout=1800)


def test_delivery_b_torso_crop():
    from factory.preserve import formats, partition, exterior, retopo, correspondence, spike
    from factory.preserve.source import FrozenSource
    from factory.preserve.refusals import refuse
    probe_pkg = REPO_ROOT / "builds" / "_preserve" / "probe" / "lord-z-full-body"
    if not probe_pkg.with_suffix(".npz").is_file():
        refuse("B0_EVIDENCE_INVALID", "the probe package is absent on this machine")
    if not CROP.is_file():
        refuse("B0_EVIDENCE_INVALID", "contracts/preserve/lord-z/torso-crop.json is absent")
    # B0 evidence is selected by the committed attestation, never by a glob
    attestation = spike.load_attestation(REPO_ROOT / "contracts" / "preserve" / "lord-z" / "b0-attestation.json", REPO_ROOT)
    arrays, meta = formats.read_package(probe_pkg)
    if attestation["probe_package"]["digest"] != meta["digest"]:
        refuse("B0_EVIDENCE_INVALID", "the probe package is not the one B0 attested",
               attested=attestation["probe_package"]["digest"], present=meta["digest"])
    crop = json.loads(CROP.read_text("utf-8"))
    faces = np.asarray(crop["face_ids"], dtype=np.int64)
    assert hashlib.sha256(faces.tobytes()).hexdigest() == crop["sha256"]
    params = json.loads(SPIKE_PARAMS.read_text("utf-8"))
    rules = json.loads(RULES.read_text("utf-8"))
    V, F, fc = spike._crop(arrays, faces)
    reachable = arrays["reachable"][faces]
    part = partition.partition_domains(meta["source_sha256"], V, F, fc, rules)
    ext = exterior.classify_source_exterior(meta["source_sha256"], V, F, part, reachable)
    frozen = FrozenSource(str(probe_pkg), meta["source_sha256"], 0, "probe", meta["digest"])
    run_dir = REPO_ROOT / "builds" / "_preserve" / "retopo" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_dir.mkdir(parents=True, exist_ok=False)
    cand = retopo.retopologise_projected(
        frozen, ext, part, retopo.DensityRequests.uniform(float(params["edge_m"]), part.domain_names),
        None, retopo.ProjectionDomain(float(params["radius_m"]), float(params["min_normal_dot"]),
                                      float(params["ambiguity_margin_m"]), float(params["tolerance_m"])),
        retopo.RelaxBound(0.25, 1, 0.5), probe_arrays={"V": V, "F": F, "face_class": fc},
        probe_meta=meta, remesh=_blender_remesh(run_dir), assemble=_blender_assemble, out_dir=run_dir)
    assert cand.straddling_faces == 0
    got, m = formats.read_package(Path(cand.package_path))
    history = correspondence.History(got["history"])
    classes = np.full(len(got["F"]), "VISIBLE_SOURCE_PROJECTED")
    corr = correspondence.correspond_protected(meta["source_sha256"], cand.digest, classes,
                                               np.full(len(got["F"]), -1), np.arange(len(got["V"])),
                                               history)
    assert corr.history_digest == cand.history_digest
    latest = history.latest()
    assert (latest["after_m"] <= float(params["tolerance_m"])).all()
    blend = run_dir / "candidate.blend"
    assert blend.is_file() and (run_dir / "candidate.blend.sha256").is_file()
    print("DELIVERY B candidate", blend, cand.digest, "verts", cand.vertices, "faces", cand.faces)
