import hashlib
import json
from pathlib import Path

import pytest

from factory import source_authority as S


SCOPE = ("the LOOK and the body anatomy as source surface; not topology, "
         "rig, budget or commercial use")
VIEWS = ("front", "left", "back", "right")


def put(path: Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def world(root: Path, *, task="task-1", verdict="PRESCREEN_PASS",
          mesh=b"meshy-glb", recorded="2026-10-15T00:00:00Z"):
    campaign = root / "agents" / "campaigns" / "body.json"
    plate_items = {}
    expected = {}
    for view in VIEWS:
        path = root / "plates" / f"{view}.png"
        digest = put(path, f"plate-{view}".encode())
        expected[f"base_{view}"] = digest
        plate_items[view] = {"path": str(path), "sha256": digest}
    campaign.parent.mkdir(parents=True, exist_ok=True)
    campaign.write_text(json.dumps({
        "campaign_id": "body", "provider": "meshy",
        "product_id": "lord-z",
        "reference": {"ordered_view_ids": [f"base_{v}" for v in VIEWS],
                      "expected_view_digests": expected},
        "source_authority": {"avatar_id": "lord-z", "scope": SCOPE,
                             "plate_match_prescreen": "tests.fake:run"},
    }), "utf-8")
    glb = root / "vault" / task / "model.glb"
    glb_sha = put(glb, mesh)
    evidence = root / "evidence" / f"{task}.json"
    report = {
        "schema": "af-generation-plate-match-prescreen/1",
        "avatar_id": "lord-z", "campaign_id": "body", "task_id": task,
        "glb_sha256": glb_sha, "verdict": verdict,
        "blueprint_plate_sha256s": {v: plate_items[v]["sha256"] for v in VIEWS},
    }
    evidence_sha = put(evidence, (json.dumps(report, sort_keys=True) + "\n").encode())
    return {
        "avatar_id": "lord-z", "campaign_id": "body", "slot_id": "slot-a",
        "task_id": task, "glb_path": str(glb), "glb_sha256": glb_sha,
        "blueprint_plates": plate_items,
        "prescreen": {"verdict": verdict, "evidence_path": str(evidence),
                      "evidence_sha256": evidence_sha},
        "scope": SCOPE, "recorded_utc": recorded,
    }


def test_vault_import_pass_binds_source_without_human_approval(tmp_path):
    args = world(tmp_path)
    row = S.record_vault_import(repo_root=tmp_path, **args)
    assert row["disposition"] == "SOURCE_AUTHORITY"
    got = S.resolve("lord-z", repo_root=tmp_path)
    assert got["glb_sha256"] == args["glb_sha256"]
    assert got["meshy_task_id"] == "task-1"
    assert got["binding_record_id"] == row["record_id"]
    assert "approval_event_id" not in got


def test_failed_plate_match_is_rejected_generation_and_never_source(tmp_path):
    args = world(tmp_path, verdict="PRESCREEN_FAIL")
    row = S.record_vault_import(repo_root=tmp_path, **args)
    assert row["disposition"] == "REJECTED_GENERATION"
    with pytest.raises(S.SourceAuthorityRefused, match="no generation passed"):
        S.resolve("lord-z", repo_root=tmp_path)


def test_two_unrejected_passed_candidates_refuse_as_ambiguous(tmp_path):
    first = world(tmp_path, task="task-1", recorded="2026-10-15T00:00:00Z")
    second = world(tmp_path, task="task-2", mesh=b"newer-glb",
                   recorded="2026-10-15T01:00:00Z")
    rows = [S.build_import_record(repo_root=tmp_path, **first),
            S.build_import_record(repo_root=tmp_path, **second)]
    registry = S.registry_path(tmp_path, "lord-z")
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), "utf-8")
    with pytest.raises(S.SourceAuthorityRefused, match="2 unrejected"):
        S.resolve("lord-z", repo_root=tmp_path)


def test_later_pass_automatically_supersedes_prior_source(tmp_path):
    first = world(tmp_path, task="task-1", recorded="2026-10-15T00:00:00Z")
    one = S.record_vault_import(repo_root=tmp_path, **first)
    second = world(tmp_path, task="task-2", mesh=b"newer-glb",
                   recorded="2026-10-15T01:00:00Z")
    two = S.record_vault_import(repo_root=tmp_path, **second)
    assert one["glb_sha256"] in two["supersedes_sha256s"]
    assert S.resolve("lord-z", repo_root=tmp_path)["glb_sha256"] == second["glb_sha256"]


def test_vault_hook_writes_classification_then_admission_updates_registry(tmp_path):
    args = world(tmp_path)
    vault_dir = Path(args["glb_path"]).parent

    class Outcome:
        class Layout:
            pass
        layout = Layout()
        downloads = ()
    Outcome.layout.vault_dir = vault_dir

    def prescreen(**kw):
        return json.loads(Path(args["prescreen"]["evidence_path"]).read_text("utf-8"))

    hook = S.make_vault_import_hook(
        repo_root=tmp_path,
        campaign=json.loads((tmp_path / "agents/campaigns/body.json").read_text("utf-8")),
        slot_record={"slot_id": "slot-a", "remote_task_id": "task-1"},
        blueprint_plates=args["blueprint_plates"], prescreen_runner=prescreen)
    hook(Outcome())
    bound = vault_dir / "source-authority.json"
    assert json.loads(bound.read_text("utf-8"))["disposition"] == "SOURCE_AUTHORITY"
    S.admit_vault_record(repo_root=tmp_path, record_path=bound)
    assert S.resolve("lord-z", repo_root=tmp_path)["glb_sha256"] == args["glb_sha256"]


def test_campaign_vault_boundary_runs_and_admits_source_classification():
    import inspect
    from tools.af import campaign
    source = inspect.getsource(campaign.record_download_plan)
    assert "pre_finalize_hook=authority_hook" in source
    assert "admit_vault_record" in source


def test_changed_glb_plate_or_prescreen_evidence_refuses(tmp_path):
    args = world(tmp_path)
    S.record_vault_import(repo_root=tmp_path, **args)
    Path(args["glb_path"]).write_bytes(b"changed")
    with pytest.raises(S.SourceAuthorityRefused, match="GLB.*hash"):
        S.resolve("lord-z", repo_root=tmp_path)

    root = tmp_path / "plate"
    args = world(root)
    S.record_vault_import(repo_root=root, **args)
    Path(args["blueprint_plates"]["front"]["path"]).write_bytes(b"changed")
    with pytest.raises(S.SourceAuthorityRefused, match="front.*hash"):
        S.resolve("lord-z", repo_root=root)

    root = tmp_path / "evidence"
    args = world(root)
    S.record_vault_import(repo_root=root, **args)
    Path(args["prescreen"]["evidence_path"]).write_bytes(b"changed")
    with pytest.raises(S.SourceAuthorityRefused, match="prescreen evidence.*hash"):
        S.resolve("lord-z", repo_root=root)


def test_real_repository_resolves_pipeline_bound_body_generation():
    root = Path(__file__).resolve().parents[3]
    got = S.resolve("lord-z", repo_root=root)
    assert got["glb_sha256"] == "353afadc323becfbd671e53d70c58a1fee49f2ca9733c610413e10ae08513973"
    assert got["meshy_task_id"] == "01a133db-31ef-776d-b04b-4ed603efae84"
    assert got["prescreen_verdict"] == "PRESCREEN_PASS"


@pytest.mark.parametrize("module_name", [
    "tools.base_v1_torso_build",
    "tools.base_v1_torso_derive_build",
])
def test_torso_launchers_resolve_before_creating_scratch(
        tmp_path, monkeypatch, module_name):
    import importlib
    module = importlib.import_module(module_name)
    scratch = tmp_path / "must-not-exist"

    def refused(*_a, **_k):
        raise S.SourceAuthorityRefused("no generation passed")

    monkeypatch.setattr(module.source_authority, "resolve", refused)
    with pytest.raises(S.SourceAuthorityRefused, match="no generation passed"):
        module.main([
            "--iteration", "blocked", "--bones", str(tmp_path / "missing.json"),
            "--scratch", str(scratch), "--plan-only",
        ])
    assert not scratch.exists()
