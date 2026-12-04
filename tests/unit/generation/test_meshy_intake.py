"""The controlled Meshy -> Blender intake (factory/generation/intake.py).  Every network, process and paid boundary is absent or faked: the vault and ledger are files in a temp repo, Blender is a function.

What must hold (Gary's addendum, 2026-11-05): no paid path; a resumed or repeated request never imports or buys twice; an unknown submit outcome goes to reconciliation; a held Blender lease stops a competing
import; a wrong product or a changed file refuses; texture / material / transform loss is detected; a failed import publishes nothing; no secret appears in anything written."""
import hashlib
import json
from pathlib import Path

import pytest

from factory.generation import intake as I

TASK = "01a1027c-a3c7-727e-bb6a-4287a3b87bbe"
GLB = b"glTF fake model bytes"
SHA = hashlib.sha256(GLB).hexdigest()
VALIDATION = {"vertices": 8, "faces": 12, "bbox": [[-1.0, 0.0, -0.5], [1.0, 2.0, 0.5]], "textures": {"embedded_images": 2}}


def _repo(tmp, state="VAULTED", product_text=None, complete=True):
    v = tmp / "builds" / "_vault" / "generation" / "meshy" / TASK
    v.mkdir(parents=True)
    (v / "model.glb").write_bytes(GLB)
    (v / "glb_validation.json").write_text(json.dumps(VALIDATION), "utf-8")
    files = {n: {"bytes": (v / n).stat().st_size, "sha256": hashlib.sha256((v / n).read_bytes()).hexdigest()} for n in ("model.glb", "glb_validation.json")}
    (v / "checksums.json").write_text(json.dumps({"files": files, "excluded": ["checksums.json", "provenance.json"]}), "utf-8")
    if complete:
        (v / "provenance.json").write_text(json.dumps({"campaign_id": "c1", "slot_id": "s1", "endpoint": "multi-image-to-3d", "policy": {"policy_id": "P"}, "model_ids": ["meshy-7.1"]}), "utf-8")
    s = tmp / "builds" / "_ledger" / "generation" / "c1" / "slots"
    s.mkdir(parents=True)
    (s / "s1.json").write_text(json.dumps({"campaign_id": "c1", "slot_id": "s1", "state": state, "remote_task_id": TASK, "provider": "meshy", "submit_attempts": 1, "idempotency_key": "k" * 64}), "utf-8")
    p = tmp / "avatar-projects" / "relay"
    p.mkdir(parents=True)
    (p / "PROJECT.json").write_text(product_text if product_text is not None else json.dumps({"sources": [{"id": "meshy_figure_raw_v1", "task_id": TASK, "sha256": SHA}]}), "utf-8")
    (tmp / "tools" / "phase").mkdir(parents=True)
    (tmp / "tools" / "phase" / "meshy_intake_import.py").write_text("# fake", "utf-8")
    return tmp


def _report(**over):
    rep = {"glb_sha256": SHA, "blender_version": "4.5.12", "gltf_importer_version": "4.5.0", "unit_system": "METRIC", "unit_scale": 1.0, "collection_objects": 1,
           "objects": [{"name": "Mesh", "type": "MESH", "vertices": 8, "triangles": 12, "scale": [1, 1, 1], "material_slots": 1}],
           "bounds": [[-1.0, -0.5, 0.0], [1.0, 0.5, 2.0]],                              # the file's bbox through (x, y, z) -> (x, -z, y)
           "materials": [{"name": "M", "images": [{"name": "base", "size": [4, 4], "packed": True, "sha256": "a" * 64}, {"name": "normal", "size": [4, 4], "packed": True, "sha256": "b" * 64}]}]}
    rep.update(over)
    return rep


def _blender(calls, report=None, rc=0, write_blend=True):
    def runner(repo, job_path):
        job = json.loads(Path(job_path).read_text("utf-8"))
        calls.append(job)
        if write_blend:
            Path(job["out_blend"]).write_bytes(b"intake blend")
        if report is not None:
            Path(job["report"]).write_text(json.dumps(report), "utf-8")
        return {"returncode": rc, "tail": "fake blender"}
    return runner


def test_a_vaulted_model_is_imported_once_and_a_repeat_returns_the_receipt_without_blender(tmp_path):
    repo, calls = _repo(tmp_path), []
    assert I.status(repo, "relay", TASK)["next"] == "IMPORT"
    rec = I.import_asset(repo, "relay", TASK, runner=_blender(calls, _report()))
    assert rec["state"] == "IMPORTED" and rec["review"] == "REVIEW_REQUIRED" and rec["reused"] is False and len(calls) == 1
    assert rec["glb"]["sha256"] == SHA and rec["transform"]["applied_scale"] == 1.0 and rec["transform"]["upstream_auto_size"] == "not used" and rec["source"]["campaign_id"] == "c1"
    assert calls[0]["gltf_flags"] == I.GLTF_FLAGS and calls[0]["collection"].startswith("INTAKE_")
    again = I.import_asset(repo, "relay", TASK, runner=_blender(calls, _report()))                         # a resume, a retry, a second agent: the same receipt, no second import
    assert again["reused"] is True and len(calls) == 1 and again["out_blend"] == rec["out_blend"]
    assert I.status(repo, "relay", TASK)["next"] == "ALREADY_IMPORTED"
    assert [p.name for p in (repo / "builds/_intake/relay" / TASK).iterdir()] == [SHA[:12]]                # one published directory, no stray work folder


def test_there_is_no_paid_path_and_no_network_code_in_the_intake():
    with pytest.raises(I.IntakeRefused, match="never submits"):
        I.generate(prompt="a hero", provider="meshy")
    src = Path(I.__file__).read_text("utf-8")
    for word in ("requests", "urllib", "http.client", "socket", "MESHY_API_KEY", "transport"):
        assert ("import %s" % word) not in src and ("from %s" % word) not in src, word
    assert "MESHY_API_KEY" not in src and "msy_" not in src                                                # it holds and reads no credential


@pytest.mark.parametrize("state,next_", [("SUBMISSION_OUTCOME_UNKNOWN", "OPERATOR_RECONCILE"), ("SUBMITTING", "OPERATOR_RECONCILE"), ("AUTHORIZED", "NOT_SUBMITTED"), ("PREPARED", "NOT_SUBMITTED"),
                                         ("SUCCEEDED_REMOTE", "OPERATOR_POLL_DOWNLOAD"), ("IN_PROGRESS", "OPERATOR_POLL_DOWNLOAD"), ("ASSETS_EXPIRED", "ASSETS_EXPIRED")])
def test_a_task_that_is_not_vaulted_is_never_imported_and_never_resubmitted(tmp_path, state, next_):
    repo = _repo(tmp_path, state=state, complete=False)
    calls = []
    assert I.status(repo, "relay", TASK)["next"] == next_
    with pytest.raises(I.IntakeRefused, match=next_):
        I.import_asset(repo, "relay", TASK, runner=_blender(calls, _report()))
    assert calls == [] and not (repo / "builds" / "_intake").exists()
    slot = json.loads((repo / "builds/_ledger/generation/c1/slots/s1.json").read_text("utf-8"))
    assert slot["state"] == state and slot["submit_attempts"] == 1                                         # the ledger is read, never written: an unknown outcome stays for its own reconciliation


def test_a_model_of_another_product_or_a_changed_file_is_refused(tmp_path):
    repo = _repo(tmp_path, product_text=json.dumps({"sources": [{"task_id": "someone-else", "sha256": "0" * 64}]}))
    calls = []
    assert I.status(repo, "relay", TASK)["next"] == "WRONG_PRODUCT"
    with pytest.raises(I.IntakeRefused, match="WRONG_PRODUCT"):
        I.import_asset(repo, "relay", TASK, runner=_blender(calls, _report()))
    (repo / "builds/_vault/generation/meshy" / TASK / "model.glb").write_bytes(b"tampered")              # the vault no longer matches its own manifest
    (repo / "avatar-projects/relay/PROJECT.json").write_text(json.dumps({"sources": [{"task_id": TASK}]}), "utf-8")
    assert I.status(repo, "relay", TASK)["next"] == "VAULT_PROBLEM"
    with pytest.raises(I.IntakeRefused, match="VAULT_PROBLEM"):
        I.import_asset(repo, "relay", TASK, runner=_blender(calls, _report()))
    assert calls == []


@pytest.mark.parametrize("over,why", [
    ({"objects": [{"name": "Mesh", "type": "MESH", "vertices": 7, "triangles": 12, "scale": [1, 1, 1], "material_slots": 1}]}, "vertex count"),
    ({"objects": [{"name": "Mesh", "type": "MESH", "vertices": 8, "triangles": 12, "scale": [0.5, 0.5, 0.5], "material_slots": 1}]}, "non-unit scale"),
    ({"bounds": [[-2.0, -1.0, 0.0], [2.0, 1.0, 4.0]]}, "bounds"),
    ({"unit_scale": 0.01}, "not metric at scale 1.0"),
    ({"materials": [{"name": "M", "images": [{"name": "base", "size": [4, 4], "packed": True, "sha256": "a" * 64}]}]}, "texture image"),
    ({"materials": [{"name": "M", "images": [{"name": "base", "size": [4, 4], "packed": False, "sha256": None}, {"name": "n", "size": [4, 4], "packed": True, "sha256": "b" * 64}]}]}, "not packed"),
    ({"objects": [{"name": "Mesh", "type": "MESH", "vertices": 8, "triangles": 12, "scale": [1, 1, 1], "material_slots": 0}]}, "no material"),
    ({"glb_sha256": "f" * 64}, "another file"),
])
def test_geometry_transform_material_or_texture_loss_is_detected_and_nothing_is_published(tmp_path, over, why):
    repo, calls = _repo(tmp_path), []
    with pytest.raises(I.IntakeRefused, match=why):
        I.import_asset(repo, "relay", TASK, runner=_blender(calls, _report(**over)))
    base = repo / "builds/_intake/relay" / TASK
    assert not (base / SHA[:12]).exists() and I.status(repo, "relay", TASK)["next"] == "IMPORT"            # no receipt, no published directory: the next request starts clean
    rejected = list(base.glob("*.work-*/REJECTED.json"))
    assert len(rejected) == 1 and why in " ".join(json.loads(rejected[0].read_text("utf-8"))["problems"])  # kept for diagnosis, never adopted


def test_a_failed_or_refused_blender_job_changes_nothing(tmp_path):
    repo, calls = _repo(tmp_path), []
    with pytest.raises(I.IntakeRefused, match="did not complete"):
        I.import_asset(repo, "relay", TASK, runner=_blender(calls, None, rc=1, write_blend=False))
    assert I.status(repo, "relay", TASK)["next"] == "IMPORT" and (repo / "builds/_vault/generation/meshy" / TASK / "model.glb").read_bytes() == GLB

    def busy(repo_, job_path):
        raise RuntimeError("Blender busy after 1800 s: writer finish:lord-z:lz-finger-webs holds the lease")
    with pytest.raises(RuntimeError, match="Blender busy"):                                                # a held lease stops a competing import; nothing was imported or published
        I.import_asset(repo, "relay", TASK, runner=busy)
    assert I.status(repo, "relay", TASK)["next"] == "IMPORT" and not list((repo / "builds/_intake/relay" / TASK).glob("%s/receipt.json" % SHA[:12]))


def test_no_secret_reaches_anything_the_intake_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("MESHY_API_KEY", "msy_THIS_IS_A_TEST_SECRET_VALUE_0123456789")
    repo, calls = _repo(tmp_path), []
    I.import_asset(repo, "relay", TASK, runner=_blender(calls, _report()))
    for p in (repo / "builds" / "_intake").rglob("*"):
        if p.is_file():
            assert b"msy_" not in p.read_bytes(), p


def test_the_expected_bounds_follow_the_documented_axis_map():
    exp = I.expected_from_vault({"validation": VALIDATION})
    assert exp["bounds_blender"] == [[-1.0, -0.5, 0.0], [1.0, 0.5, 2.0]] and exp["vertices"] == 8 and exp["triangles"] == 12 and exp["images"] == 2
