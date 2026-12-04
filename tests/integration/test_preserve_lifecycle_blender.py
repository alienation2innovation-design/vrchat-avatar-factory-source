# tests/integration/test_preserve_lifecycle_blender.py
"""Draft -> assembled blend -> inspection buffers (Blender) ; final coverage ->
classification -> publication (host). The `blender` marker skips it only when the
pinned Blender executable is absent; nothing inside it skips.

THE POINT OF THE INSPECTION RENDER. The draft is COVERED_IN_ALL_PRODUCT_STATES --
host-side ray evidence says no product state shows it to anybody -- and the
render from directly above still puts it on screen, because the inspection state
hides the sheet that covers it. That is the whole distinction the lifecycle
turns on: an inspection state EXPOSES for a human and decides nothing, and
`meta["inspection_state"]` is how the package says so. No classification code
reads a buffers package, so the exposure cannot become a face class.
"""
from __future__ import annotations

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

SIZE_PX = 256


def test_lifecycle_on_the_synthetic_sheet(tmp_path):
    from tools import lb_qa
    from factory.preserve import formats, coverage, finalize, publish
    from tests.unit.preserve.test_coverage import REST, _draft_under_shell, _final_kwargs, _states
    from tests.unit.preserve.test_drafts import _exterior
    from tests.unit.preserve.test_publish import _evidence, _Census

    V, F, d = _draft_under_shell()
    run = REPO_ROOT / "builds" / "_preserve" / "lifecycle" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run.mkdir(parents=True, exist_ok=False)

    # 0 = protected source (the sheet), 1 = the authored draft beneath it
    state = np.where(np.asarray(d.face_state).astype(str) == "UNVERIFIED_MISSING_SURFACE_DRAFT", 1, 0).astype(np.int64)
    assert state.sum() and state.sum() < len(state)
    pkg = run / "draft"
    formats.write_package(pkg, {"V": d.V, "F": d.F, "owner_face": state, "face_state": state,
                                "origin_face": np.zeros(len(d.V), np.int64),
                                "domain": np.zeros(len(d.V), np.int64),
                                "history": np.zeros(0), "protected": np.zeros(0, np.int64)},
                          {"kind": "preserve-candidate", "source_sha256": "0" * 64, "log": []})

    # --- Blender run 1: assemble. The stage reopens what it saved and checks
    # every attribute came back, so `ok` is a statement about the file.
    job = {"schema": "af-preserve-blender-job/1", "action": "assemble", "repo_root": str(REPO_ROOT),
           "source_sha256": "0" * 64, "inputs": {"candidate": str(pkg)},
           "outputs": {"blend": str(run / "draft.blend")}}
    (run / "assemble-job.json").write_text(json.dumps(job), encoding="utf-8", newline="\n")
    result = lb_qa.run_stage("preserve_assemble_stage", ["--job", str(run / "assemble-job.json")], timeout=600)
    assert result["ok"], result
    assert (run / "draft.blend").is_file() and (run / "draft.blend.sha256").is_file()

    # --- Blender run 2: inspection buffers, looking straight down at the sheet
    # with the sheet's own domain hidden.
    bjob = {"schema": "af-preserve-blender-job/1", "action": "buffers", "repo_root": str(REPO_ROOT),
            "source_sha256": "0" * 64,
            "inputs": {"subject": str(pkg),
                       # looking down -Z onto the sheet: the draft is UNDER it
                       "cameras": [{"name": "above", "right": [1, 0, 0], "up": [0, 1, 0], "size_px": SIZE_PX}],
                       "ortho_scale_m": 1.4, "centre": [0.5, 0.5, 0.0], "repeats": 1, "textured": False,
                       "inspection_state": {"id": "diagnostic_hidden_body", "kind": "diagnostic", "hide_owner": [0]}},
            "outputs": {"package": str(run / "buffers")}}
    # NOT "buffers.json": the package sidecar is <package>.json and the stage
    # refuses to overwrite one, so a job file may never share the package name.
    (run / "buffers-job.json").write_text(json.dumps(bjob), encoding="utf-8", newline="\n")
    result = lb_qa.run_stage("preserve_buffers_stage", ["--job", str(run / "buffers-job.json")], timeout=600)
    assert result["ok"], result

    arrays, meta = formats.read_package(run / "buffers")
    ids = arrays["id_above_0"]
    assert (ids == 1).any()                                  # the draft is seen in the inspection render
    assert not (ids == 0).any()                              # and the hidden domain contributed no pixel
    assert meta["inspection_state"]["kind"] == "diagnostic"  # labelled, never a classification input
    assert meta["inspection_state"]["id"] == "diagnostic_hidden_body"
    assert meta["faces"] == int(state.sum()) and meta["domains"] == [1]
    # the correspondence buffer keeps the SUBJECT's numbering: the draft's faces
    # are appended after the source's, so every rendered face index is >= len(F).
    faces = arrays["face_above_0"]
    assert faces.max() < len(d.F) and (faces[faces >= 0] >= len(F)).all()

    # --- host: final coverage -> classification -> publication
    env = coverage.evaluate_final_product_visibility(product_states=_states(tmp_path, [REST]),
                                                     **_final_kwargs(V, F, d))
    assert (env.per_face[len(F):] == "COVERED_IN_ALL_PRODUCT_STATES").all()
    ext = _exterior()[3]
    sc = finalize.finalize_authored_surface_classes(ext, d, env, env.product_states_sha256,
                                                    owner_domain=np.zeros(len(d.F), dtype=np.int64))
    assert (sc.face_class[:len(F)] == "VISIBLE_SOURCE_PRESERVED").all()
    assert (sc.face_class[len(F):] == "OCCLUDED_RECONSTRUCTION").all()
    assert sc.needs_gary_scoped_approval.size == 0
    pub = publish.publish_component(candidate_sha256="c" * 64, staging=run, classification=sc, fidelity=None,
                                    visual=None, census=_Census(), certification_manifests=None, canonical=False,
                                    evidence_paths=_evidence(run))
    assert set(pub.technical) and all(len(r["evidence_sha256"]) == 64 for r in pub.technical.values())
    print("LIFECYCLE run", run)
