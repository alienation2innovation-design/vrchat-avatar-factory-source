# tests/integration/test_preserve_spike_blender.py
"""B0. Four Lord Z crops through per-patch remeshing, operation-zero projection
and loop pairing. PASS writes the committed attestation; STOP halts the plan.
Writes no candidate. Missing inputs are typed refusals, never skips."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af")):
    if p not in sys.path:
        sys.path.insert(0, p)

pytestmark = pytest.mark.blender          # skips ONLY when the pinned Blender is absent (repo rule)

RULES = REPO_ROOT / "contracts" / "preserve" / "lord-z" / "ownership-rules.json"
CROPS = REPO_ROOT / "contracts" / "preserve" / "lord-z" / "spike-crops.json"
PROBE = REPO_ROOT / "builds" / "_preserve" / "probe" / "lord-z-full-body"
ATTESTATION = REPO_ROOT / "contracts" / "preserve" / "lord-z" / "b0-attestation.json"


def _blender_remesh(run_dir: Path):
    from tools import lb_qa
    from factory.preserve import formats

    def remesh(arrays, meta):
        level_dir = run_dir / str(meta.get("tag", "remesh"))      # one directory per ladder level
        level_dir.mkdir(parents=True, exist_ok=True)
        pkg = level_dir / "patches"
        formats.write_package(pkg, arrays, {"kind": "preserve-patches", **meta, "source_sha256": meta.get("source_sha256", "0" * 64)})
        job = {"schema": "af-preserve-blender-job/1", "action": "remesh", "repo_root": str(REPO_ROOT),
               "source_sha256": meta.get("source_sha256", "0" * 64),
               "inputs": {"patches": str(pkg)}, "outputs": {"package": str(level_dir / "remeshed")}}
        jp = level_dir / "remesh-job.json"
        jp.write_text(json.dumps(job), encoding="utf-8", newline="\n")
        result = lb_qa.run_stage("preserve_remesh_stage", ["--job", str(jp)], timeout=int(meta.get("timeout_s", 3600)))
        assert result["ok"], result
        return formats.read_package(level_dir / "remeshed")
    return remesh


def test_b0_domain_isolation_spike():
    from factory.preserve import formats, spike
    from factory.preserve.refusals import refuse
    if not PROBE.with_suffix(".npz").is_file():
        refuse("B0_EVIDENCE_INVALID", "the probe package is absent: run tests/integration/test_preserve_probe_blender.py "
               "and copy its package to builds/_preserve/probe/lord-z-full-body")
    if not CROPS.is_file():
        refuse("B0_EVIDENCE_INVALID", "spike-crops.json is absent: run tools/af/preserve_spike_crops.py")
    arrays, meta = formats.read_package(PROBE)
    rules = json.loads(RULES.read_text("utf-8"))
    crops = json.loads(CROPS.read_text("utf-8"))
    if crops["probe_digest"] != meta["digest"]:
        refuse("B0_EVIDENCE_INVALID", "crops were cut on another probe", crops=crops["probe_digest"], probe=meta["digest"])
    run_dir = REPO_ROOT / "builds" / "_preserve" / "spike" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_dir.mkdir(parents=True, exist_ok=False)
    results, blender_meta = [], None
    for name in spike.CROPS:
        faces = np.asarray(crops["crops"][name]["face_ids"], dtype=np.int64)
        assert hashlib.sha256(faces.tobytes()).hexdigest() == crops["crops"][name]["sha256"]
        crop_dir = run_dir / name; crop_dir.mkdir()
        results.append(spike.run_crop_adaptive(name, arrays, {"source_sha256": meta["source_sha256"], "digest": meta["digest"]},
                                               faces, rules, remesh=_blender_remesh(crop_dir),
                                               edge_m=float(crops["edge_m"]), radius_m=float(crops["radius_m"]),
                                               min_normal_dot=float(crops["min_normal_dot"]),
                                               ambiguity_margin_m=float(crops["ambiguity_margin_m"]),
                                               tolerance_m=float(crops["tolerance_m"]), ladder=crops["ladder"]))
        # every finished crop is written at once: a later crash loses nothing (run 10 lost 7.5 hours)
        (run_dir / "spike-report.partial.json").write_text(
            json.dumps({"schema": "af-preserve-spike-report-partial/1", "crops": results}, indent=1, default=str),
            encoding="utf-8", newline="\n")
        print(name, "PASS" if results[-1]["pass"] else "FAIL", "|", results[-1]["why"][:200], flush=True)
        _, rm = formats.read_package(crop_dir / "level0" / "remeshed")
        blender_meta = {"version": rm["blender_version"], "build_hash": rm.get("blender_build_hash")}
    rdig = spike.write_report(run_dir / "spike-report.json", results, probe_digest=meta["digest"],
                              rules_sha256=hashlib.sha256(RULES.read_bytes()).hexdigest(),
                              crops_sha256=hashlib.sha256(CROPS.read_bytes()).hexdigest())
    for r in results:
        lad = r.get("ladder", {})
        print(r["crop"], "PASS" if r["pass"] else "FAIL", "levels", len(lad.get("levels", [])), "selected",
              lad.get("selected_level"), "converged", lad.get("converged"), "|", r["why"][:300])
    assert spike.verdict(results) == "PASS", "B0 STOP: amend the specification before Delivery B; do not engineer around it"
    pinned = spike.pinned_blender_identity(REPO_ROOT)
    assert pinned["version"] == blender_meta["version"] and pinned["build_hash"] == blender_meta["build_hash"], \
        "the Blender that remeshed is not the pinned Blender"
    git = spike.RepoGit(REPO_ROOT)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *spike.ATTESTED_CODE_FILES, str(CROPS), str(RULES)],
                           cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    assert dirty == "", f"B0 runs only from a committed implementation; uncommitted: {dirty}"
    att = spike.write_attestation(out_path=ATTESTATION, report_path=run_dir / "spike-report.json", report_digest=rdig,
                                  probe_package=PROBE, crops_path=CROPS, rules_path=RULES, repo_root=REPO_ROOT,
                                  blender=pinned, git_commit=git.head(), git=git)
    print("B0 ATTESTATION", ATTESTATION, att["digest"], "code", att["code"]["git_commit"])
