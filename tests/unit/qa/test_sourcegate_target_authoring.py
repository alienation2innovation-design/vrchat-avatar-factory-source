"""TARGET_AUTHORING postflight (Gary 2026-09-25): the final target governs
appearance, a Meshy-derived component is construction material. The gate
proves what was consumed and what was done -- never visual success."""
from __future__ import annotations

import hashlib
import time

import pytest

from factory.qa import sourcegate as SG

COMP = "c" * 64
TARGET = "df1d92626aad7b7632c6ae08aee363d217cc171bc97a0ff1a83e5c5b8e34f3c1"
PARENT = "d" * 64


def _job():
    return {"derivation": "TARGET_AUTHORING", "operation_id": "op-1", "action": "cuff-target-diagnostic",
            "subject": {"path": "parent.blend", "sha256": PARENT},
            "construction_source": {"id": "rejected-cuff", "sha256": COMP, "objects": ["cuff_L", "cuff_R"]},
            "appearance_authority": {"id": "final-target", "sha256": TARGET}}


def _receipt(staging, **over):
    cand = staging / "stage" / "candidate.blend"
    cand.parent.mkdir(parents=True, exist_ok=True)
    cand.write_bytes(b"assembled")
    r = {"operation_id": "op-1", "action": "cuff-target-diagnostic",
         "candidate": {"path": str(cand), "sha256": hashlib.sha256(b"assembled").hexdigest()},
         "target_authoring": {"parent": {"sha256": PARENT},
                              "components": {"sha256": COMP, "objects_used": ["cuff_L", "cuff_R"]},
                              "appearance_authority": {"sha256": TARGET},
                              "operations": [{"name": "assemble", "scope": "place the two closed cuffs"}]}}
    r.update(over)
    return r


def test_a_declared_assembly_passes(tmp_path):
    assert SG.postflight(_job(), _receipt(tmp_path), tmp_path, started=time.time() - 5) == []


@pytest.mark.parametrize("mutate,needle", [
    (lambda r: r["target_authoring"]["components"].update(sha256="e" * 64), "not the bound"),
    (lambda r: r["target_authoring"]["components"].update(objects_used=["cuff_L"]), "were not used"),
    (lambda r: r["target_authoring"]["appearance_authority"].update(sha256="0" * 64), "appearance authority"),
    (lambda r: r["target_authoring"]["parent"].update(sha256="1" * 64), "parent"),
    (lambda r: r["target_authoring"].update(operations=[]), "no authoring operation"),
    (lambda r: r["target_authoring"].update(operations=[{"name": "scale"}]), "name and a scope"),
    (lambda r: r.update(operation_id="op-0"), "stale receipt"),
    (lambda r: r.pop("target_authoring"), "no target_authoring"),
])
def test_each_undeclared_or_substituted_input_refuses(tmp_path, mutate, needle):
    r = _receipt(tmp_path)
    mutate(r)
    problems = SG.postflight(_job(), r, tmp_path, started=time.time() - 5)
    assert any(needle in p for p in problems), problems


def test_a_missing_or_replaced_output_refuses(tmp_path):
    r = _receipt(tmp_path)
    (tmp_path / "stage" / "candidate.blend").write_bytes(b"swapped")
    assert SG.postflight(_job(), r, tmp_path, started=time.time() - 5)


def test_a_job_without_an_appearance_authority_refuses(tmp_path):
    job = _job()
    job.pop("appearance_authority")
    assert any("appearance authority" in p for p in SG.postflight(job, _receipt(tmp_path), tmp_path))


def test_the_shared_boundary_reads_a_target_authoring_receipt(tmp_path):
    """Regression: lb_qa loaded a receipt only for geometry derivations, so a
    target-authoring run that wrote a valid receipt FAILED as 'no receipt'."""
    import json
    from tools import lb_qa
    job = _job()
    job["staging"] = str(tmp_path)
    job["receipt"] = str(tmp_path / "receipt.json")
    (tmp_path / "receipt.json").write_text(json.dumps(_receipt(tmp_path)), encoding="utf-8")
    got = lb_qa.source_postflight(job, time.time() - 5)
    assert got == {"verdict": "PASS", "problems": []}
    (tmp_path / "receipt.json").unlink()
    assert lb_qa.source_postflight(job, time.time() - 5)["verdict"] == "FAIL"
