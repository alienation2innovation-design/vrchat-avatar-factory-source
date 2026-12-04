"""The vault hook must make a generation resolvable only after admission."""
import hashlib
import json
from pathlib import Path

from factory import source_authority as S


def _put(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_vault_hook_then_admission_resolves_source(tmp_path):
    expected, plates = {}, {}
    for view in S.REQUIRED_VIEWS:
        path = tmp_path / "plates" / f"{view}.png"
        digest = _put(path, f"plate-{view}".encode())
        expected[f"base_{view}"] = digest
        plates[view] = {"path": str(path), "sha256": digest}
    campaign = {
        "campaign_id": "body", "provider": "meshy",
        "reference": {"expected_view_digests": expected},
        "source_authority": {"avatar_id": "lord-z", "scope": S.REQUIRED_SCOPE,
                             "plate_match_prescreen": "fixture:unused"},
    }
    campaign_path = tmp_path / "agents" / "campaigns" / "body.json"
    campaign_path.parent.mkdir(parents=True)
    campaign_path.write_text(json.dumps(campaign), "utf-8")
    vault = tmp_path / "vault" / "task-1"
    glb_sha = _put(vault / "model.glb", b"generated mesh")

    class Outcome:
        downloads = ()
        class Layout:
            vault_dir = vault
        layout = Layout()

    def prescreen(**_kw):
        return {"schema": "af-generation-plate-match-prescreen/1",
                "avatar_id": "lord-z", "campaign_id": "body",
                "task_id": "task-1", "glb_sha256": glb_sha,
                "verdict": "PRESCREEN_PASS",
                "blueprint_plate_sha256s": {v: plates[v]["sha256"] for v in S.REQUIRED_VIEWS}}

    hook = S.make_vault_import_hook(
        repo_root=tmp_path, campaign=campaign,
        slot_record={"slot_id": "slot-a", "remote_task_id": "task-1"},
        blueprint_plates=plates, prescreen_runner=prescreen)
    hook(Outcome())
    record = vault / "source-authority.json"
    S.admit_vault_record(repo_root=tmp_path, record_path=record)
    resolved = S.resolve("lord-z", repo_root=tmp_path)
    assert resolved["glb_sha256"] == glb_sha
    assert resolved["binding_record_id"] == json.loads(record.read_text("utf-8"))["record_id"]
