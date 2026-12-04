"""An approval record must describe reality, not resemble it.

An early draft of this record carried full-length texture hashes that
were INVENTED -- the ledger exposes only a 16-character prefix and the
gap was filled in rather than looked up. Nothing would have caught it:
the values were well-formed, the right length, and never checked.

They are checked here, against the vault's own manifest, for every
artifact the record names. Plus the two structural rules the loader
enforces: the record is DATA outside `factory/` so the loader can stay
provider-neutral, and a visual approval never clears commercial use.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from factory.generation import approved

AVATAR, VERSION = "lord-beeruz", "0.1.0"
REPO_ROOT = Path(__file__).resolve().parents[3]

_SHA = re.compile(r"^[0-9a-f]{64}$")


@pytest.fixture(scope="module")
def record() -> dict:
    return approved.load_record(AVATAR, VERSION)


@pytest.fixture(scope="module")
def vault(record) -> Path:
    return REPO_ROOT / record["vault_dir"]


def _checksums(vault: Path):
    path = vault / "checksums.json"
    if not path.is_file():
        pytest.skip("the vault is a build artifact and builds/ is "
                    "gitignored; nothing to verify against on a fresh clone")
    return json.loads(path.read_text(encoding="utf-8"))["files"]


# --- the record is loadable and structurally complete -----------------


def test_the_record_loads(record):
    assert record["avatar_version"] == "0.1.0-meshy-master"
    assert record["gate"] == "GATE-LB-VR1-VISUAL"
    assert "Gary" in record["approved_by"]


def test_every_recorded_hash_is_well_formed(record):
    assert _SHA.match(record["glb_sha256"])
    for name, value in record["artifact_sha256"].items():
        assert _SHA.match(value), name


# --- THE test: the hashes are real ------------------------------------


def test_every_recorded_hash_matches_the_vault_manifest(record, vault):
    manifest = _checksums(vault)
    for name, value in record["artifact_sha256"].items():
        assert name in manifest, f"{name} is not in the vault manifest"
        assert manifest[name]["sha256"] == value, (
            f"{name}: the record says {value} and the vault says "
            f"{manifest[name]['sha256']}")


def test_the_glb_hash_and_size_agree_with_the_vault(record, vault):
    manifest = _checksums(vault)
    assert manifest["model.glb"]["sha256"] == record["glb_sha256"]
    assert manifest["model.glb"]["bytes"] == record["glb_bytes"]


def test_the_record_agrees_with_the_generation_provenance(record, vault):
    """Two independent records of one event must not disagree."""
    path = vault / "provenance.json"
    if not path.is_file():
        pytest.skip("vault absent on this machine")
    provenance = json.loads(path.read_text(encoding="utf-8"))
    assert provenance["remote_task_id"] == record["remote_task_id"]
    assert provenance["campaign_id"] == record["campaign_id"]
    assert provenance["artifacts"]["mesh_sha256"] == record["glb_sha256"]
    assert provenance["cost"]["consumed_credits"] == \
        record["consumed_credits"]
    assert provenance["rights"]["commercial_use_cleared"] is False


# --- resolution behaviour ---------------------------------------------


def test_resolve_returns_the_approved_master(record, vault):
    if not (vault / "model.glb").is_file():
        pytest.skip("vault absent on this machine")
    assert approved.resolve(AVATAR, VERSION).name == "model.glb"


def test_resolve_refuses_bytes_that_are_not_the_master(tmp_path, record):
    """A wrong or moved mesh is a loud failure, never a substitution."""
    fake = tmp_path / "repo"
    (fake / approved.RECORD_DIR).mkdir(parents=True)
    approved.record_path(AVATAR, VERSION, fake).write_text(
        json.dumps(record), encoding="utf-8")
    (fake / record["vault_dir"]).mkdir(parents=True)
    (fake / record["vault_dir"] / "model.glb").write_bytes(b"not the master")
    with pytest.raises(approved.ApprovedMasterError, match="does not hash"):
        approved.resolve(AVATAR, VERSION, fake)


def test_an_absent_master_says_it_cannot_be_regenerated(tmp_path, record):
    """The place the hosted provider changes the rules: this asset is
    NOT reproducible, and the refusal must say so rather than inviting
    somebody to re-run a paid call."""
    fake = tmp_path / "repo"
    (fake / approved.RECORD_DIR).mkdir(parents=True)
    approved.record_path(AVATAR, VERSION, fake).write_text(
        json.dumps(record), encoding="utf-8")
    with pytest.raises(approved.ApprovedMasterError) as excinfo:
        approved.resolve(AVATAR, VERSION, fake)
    message = str(excinfo.value)
    assert "NOT reproducible" in message
    assert "restore it from a backup" in message


def test_a_missing_record_is_not_an_approval(tmp_path):
    with pytest.raises(approved.ApprovedMasterError, match="not approved"):
        approved.resolve(AVATAR, VERSION, tmp_path)


# --- the two rules the loader enforces --------------------------------


def test_a_record_that_clears_commercial_use_is_refused(tmp_path, record):
    """A visual approval is not a commercial one. Two gates, always."""
    bad = dict(record)
    bad["rights"] = dict(record["rights"])
    bad["rights"]["commercial_use_cleared"] = True
    fake = tmp_path / "repo"
    (fake / approved.RECORD_DIR).mkdir(parents=True)
    approved.record_path(AVATAR, VERSION, fake).write_text(
        json.dumps(bad), encoding="utf-8")
    with pytest.raises(approved.ApprovedMasterError,
                       match="two separate gates"):
        approved.load_record(AVATAR, VERSION, fake)


def test_the_loader_names_no_provider():
    """The record names the vendor; this module may not. That split is
    what lets the neutrality scan stay green while provenance stays
    honest."""
    text = Path(approved.__file__).read_text(encoding="utf-8").lower()
    for vendor in ("meshy", "hunyuan", "tencent", "trellis", "sf3d"):
        assert vendor not in text, f"{vendor!r} leaked into the loader"


def test_the_record_does_name_the_provider(record):
    """The other half: provenance that cannot say who made the asset is
    not provenance."""
    assert record["provider"]
    assert record["ai_model"]
    assert record["remote_task_id"]


def test_the_visual_approval_clears_nothing_else(record):
    assert record["rights"]["commercial_use_cleared"] is False
    assert record["rights"]["usable_as_training_data"] is False
    assert record["reproducible"] is False
    assert "the LOOK, and nothing else" in record["approves"]
