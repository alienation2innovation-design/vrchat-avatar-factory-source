"""tools/af/region_family: identity is REQUIRED, resolved, and never Lord Z by default.

No Blender. Every test runs in a private git repository carrying the REAL
identity contracts, lessons overlay, reference contracts and schemas
(`tests/unit/chronicle/conftest.make_authority_repo`), plus fixture project
packages written here. Nothing touches this checkout's builds/ or chronicles.

`synthetic-biped` is a SYNTHETIC product: its identity contract and its
PROJECT.json exist only inside the tmp repo and describe no real avatar. It
is here to prove the runner is generic and that a second product can never
resolve to -- or borrow from -- lord-z.

Every refusal asserts that NOTHING was written: the tmp repo starts with no
builds/ at all, so the staging root, a lease file and an iteration dir would
all show up there.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from tests.unit.chronicle.conftest import git, make_authority_repo
from tools.af import lord_z_replay_arm as ARM
from tools.af import region_family as RF

REPO = Path(__file__).resolve().parents[3]
SYNTH = "synthetic-biped"
SYNTH_LINEAGE = "synthetic-biped-lineage-v1"
LORD_Z_LINEAGE = "lord-z-full-rebuild-v1"
LZ_ACTION, LZ_SOURCE = "fixture-replay", "lz-accepted"
SY_ACTION, SY_SOURCE = "synthetic-replay", "synth-rest"
STAGE_SCRIPT = "blender_scripts/synthetic/s1_fixture.py"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(repo: Path, rel: str, data) -> Path:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(json.dumps(data, indent=2) if not isinstance(data, str) else data,
                        encoding="utf-8")
    return path


def _family(name="fixture", commit="0" * 40, **over):
    fam = {"family": name, "code_commit": commit, "deliverable": "out.blend",
           "snapshot_paths": ["blender_scripts/synthetic"],
           "clean_paths": ["blender_scripts/synthetic"],
           "rebinding_keys": ["script", "subject", "out", "stage"],
           "measured_keys": {}, "overlay": {},
           "stages": [{"stage": "s1_fixture", "script": STAGE_SCRIPT, "role": "production",
                       "params": {"k": 1}, "params_source": "SYNTHETIC fixture parameter"}]}
    fam.update(over)
    return fam


def _replay_writer(source_id, families, region="whole-character", **over):
    w = {"region": region, "derivation": "RECIPE_REPLAY", "status": "SCHEDULABLE",
         "source_ids": [source_id], "objects": ["Body"],
         "acceptance": {"meaning": "SYNTHETIC recipe fidelity fixture",
                        "recipe": {"id": "fixture", "families": families}}}
    w.update(over)
    return w


def _lord_z_package(repo: Path) -> dict:
    """A FIXTURE lord-z package (the real one's sources live under builds/)."""
    data = b"BLEND:lord-z accepted fixture"
    _write(repo, "sources/lz.blend", data)
    other = b"BLEND:lord-z other fixture"
    _write(repo, "sources/lz-other.blend", other)
    doc = {"schema": "af-avatar-project/1", "product_id": "lord-z",
           "aliases": ["lord-beeruz", "lord-zyvrax", "lord-z-v1"],
           "sources": [
               {"id": LZ_SOURCE, "kind": "3d", "path": "sources/lz.blend", "sha256": _sha(data),
                "authority": "fixture", "objects": {"Body": {}}},
               {"id": "lz-other", "kind": "3d", "path": "sources/lz-other.blend",
                "sha256": _sha(other), "authority": "fixture", "objects": {"Body": {}}}],
           "targets": [], "candidates": {"parent": None, "refused": [], "rollback": []},
           "writers": {
               LZ_ACTION: _replay_writer(LZ_SOURCE, [_family()]),
               "fixture-historical": dict(_replay_writer(LZ_SOURCE, [_family()]),
                                          status="HISTORICAL", why="fixture: retired"),
               "fixture-read": {"region": "whole-character", "derivation": "READ_ONLY",
                                "status": "READ_ONLY"},
               "fixture-authoring": {"region": "whole-character", "derivation": "READ_ONLY",
                                     "status": "REFUSED", "why": "fixture"}},
           "open_defects": []}
    _write(repo, "avatar-projects/lord-z/PROJECT.json", doc)
    return doc


def _synthetic(repo: Path, *, source_extra=None, families=None) -> dict:
    """SYNTHETIC product: an identity contract + package that exist only here."""
    contract = {"schema": "af-identity-contract/1", "avatar_id": SYNTH,
                "lineage_id": SYNTH_LINEAGE,
                "SYNTHETIC": "test fixture only; describes no real avatar",
                "aliases": {"canonical_slug": SYNTH, "slugs": [SYNTH],
                            "display_names": ["Synthetic Biped"]},
                "core_bones": {"required": ["Hips"]}, "forbidden": {},
                "digits": {"count_per_hand": 4}, "optional_deformation_bones": []}
    _write(repo, f"contracts/identity/{SYNTH}.json", contract)
    data = b"BLEND:synthetic rest form"
    _write(repo, "sources/synth.blend", data)
    _write(repo, STAGE_SCRIPT, "print('SYNTHETIC stage fixture')\n")
    src = {"id": SY_SOURCE, "kind": "3d", "path": "sources/synth.blend", "sha256": _sha(data),
           "authority": "SYNTHETIC fixture", "objects": {"Body": {}}}
    src.update(source_extra or {})
    doc = {"schema": "af-avatar-project/1", "product_id": SYNTH, "aliases": [],
           "SYNTHETIC": "test fixture only", "sources": [src], "targets": [],
           "candidates": {"parent": None, "refused": [], "rollback": []},
           "writers": {SY_ACTION: _replay_writer(SY_SOURCE, families or [_family("synthfam")])},
           "open_defects": []}
    _write(repo, f"avatar-projects/{SYNTH}/PROJECT.json", doc)
    return doc


def _commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "fixture")
    return git_head(repo)


def git_head(repo):
    import subprocess
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def bare(tmp_path):
    """The authority repo with NO project package at all."""
    return make_authority_repo(tmp_path / "repo")


@pytest.fixture
def repo(bare):
    _lord_z_package(bare)
    _synthetic(bare)
    _commit(bare)
    return bare


def _nothing_written(repo: Path):
    assert not (repo / "builds").exists(), sorted(
        p.relative_to(repo).as_posix() for p in (repo / "builds").rglob("*"))


def _refuses(repo, exc, token, action, source, match=None):
    with pytest.raises(exc, match=match):
        RF.resolve(repo, token, action, source)
    with pytest.raises(exc, match=match):
        RF.run(avatar=token, action=action, source_id=source, repo_root=repo)
    _nothing_written(repo)


# --- --avatar is REQUIRED ------------------------------------------------------------

def test_omitted_avatar_is_an_argparse_error(repo, capsys):
    with pytest.raises(SystemExit) as info:
        RF.main(["run", "--action", LZ_ACTION, "--source", LZ_SOURCE], repo_root=repo)
    assert info.value.code == 2
    assert "--avatar" in capsys.readouterr().err
    _nothing_written(repo)


@pytest.mark.parametrize("token", [None, "", "   "])
def test_omitted_avatar_refuses_at_function_level(repo, token):
    _refuses(repo, RF.IdentityRefused, token, LZ_ACTION, LZ_SOURCE, match="no --avatar")


def test_an_empty_avatar_on_the_cli_is_a_typed_refusal(repo, capsys):
    rc = RF.main(["run", "--avatar", "", "--action", LZ_ACTION, "--source", LZ_SOURCE],
                 repo_root=repo)
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out["result"] == "REFUSED" and out["refusal"] == "IdentityRefused"
    _nothing_written(repo)


@pytest.mark.parametrize("token", ["nobody-at-all", "lord-z-avatar", "lord-z-full-rebuild-v1",
                                   "synthetic"])
def test_an_unknown_or_blocked_token_refuses(repo, token):
    _refuses(repo, RF.IdentityRefused, token, LZ_ACTION, LZ_SOURCE)


# --- alias resolution -----------------------------------------------------------------

def _keys(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield str(k).lower()
            yield from _keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from _keys(v)


@pytest.mark.parametrize("token,matched", [("lord-z", "canonical"), ("lord-beeruz", "slug"),
                                           ("lord-zyvrax", "slug"), ("LORD_BEERUZ", "slug"),
                                           ("lord-z-v1", "release_variant")])
def test_aliases_resolve_to_lord_z_and_the_job_records_both(repo, token, matched):
    res = RF.resolve(repo, token, LZ_ACTION, LZ_SOURCE)
    assert res["product"] == "lord-z" and res["lineage_id"] == LORD_Z_LINEAGE
    staging = res["staging_root"] / "run"
    job = RF.build_job(res, staging, "op-1", repo)
    assert job["schema"] == RF.JOB_SCHEMA
    assert job["avatar_id"] == "lord-z"
    assert job["requested_avatar"]["token"] == token
    assert job["requested_avatar"]["resolved_product"] == "lord-z"
    assert job["requested_avatar"]["matched_as"] == matched
    assert job["requested_avatar"]["identity_contract"]["path"] == "contracts/identity/lord-z.json"
    # the package's current lineage, never a predecessor's
    assert job["lineage_id"] == LORD_Z_LINEAGE
    assert job["source"]["id"] == LZ_SOURCE and job["subject"]["sha256"] == job["source"]["sha256"]
    assert job["derivation"] == "RECIPE_REPLAY"
    # nothing verdict-shaped is carried from any lineage
    assert not [k for k in _keys(job)
                if any(w in k for w in ("approv", "verdict", "accept_", "visual_pass", "ruling"))]
    assert res["staging_root"] == repo / "builds" / "_work" / f"lord-z-{LZ_ACTION}"
    _nothing_written(repo)


# --- the package must exist and must declare the action and the source ------------------

@pytest.mark.parametrize("token", ["lord-z", "lord-beeruz", "lord-z-v1"])
def test_an_absent_project_package_refuses(bare, token):
    _refuses(bare, RF.NoProjectPackage, token, LZ_ACTION, LZ_SOURCE, match="no project package")


@pytest.mark.parametrize("action,exc", [
    ("replay-r1-limbs", RF.NotAWriter), ("", RF.NotAWriter),
    ("fixture-historical", RF.NotSchedulable), ("fixture-read", RF.NotSchedulable),
    ("fixture-authoring", RF.NotSchedulable)])
def test_the_action_must_be_a_schedulable_writer_of_that_package(repo, action, exc):
    _refuses(repo, exc, "lord-z", action, LZ_SOURCE)


def test_a_schedulable_writer_that_is_not_a_recipe_replay_refuses(tmp_path):
    repo = make_authority_repo(tmp_path / "repo")
    _lord_z_package(repo)
    from tests.unit.chronicle.conftest import fixture_acceptance
    path = repo / "avatar-projects" / "lord-z" / "PROJECT.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["writers"]["fixture-transfer"] = {
        "region": "forearms-wrists", "derivation": "SOURCE_SURFACE_TRANSFER",
        "status": "SCHEDULABLE", "source_ids": [LZ_SOURCE], "objects": ["Body"],
        "acceptance": fixture_acceptance()}
    path.write_text(json.dumps(doc), encoding="utf-8")
    _refuses(repo, RF.NotRecipeReplay, "lord-z", "fixture-transfer", LZ_SOURCE,
             match="not RECIPE_REPLAY")


def test_a_source_of_another_product_refuses(repo):
    _refuses(repo, RF.UnknownSource, "lord-z", LZ_ACTION, SY_SOURCE,
             match="not declared in 'lord-z'")
    _refuses(repo, RF.UnknownSource, SYNTH, SY_ACTION, LZ_SOURCE,
             match=f"not declared in '{SYNTH}'")


def test_a_declared_source_the_writer_does_not_consume_refuses(repo):
    _refuses(repo, RF.SourceNotBound, "lord-z", LZ_ACTION, "lz-other")


@pytest.mark.parametrize("extra", [{"product": "lord-z"}, {"avatar_id": "lord-zyvrax"},
                                   {"lineage_id": LORD_Z_LINEAGE}])
def test_a_source_recording_another_product_or_lineage_refuses(bare, extra):
    _lord_z_package(bare)
    _synthetic(bare, source_extra=extra)
    _refuses(bare, RF.SourceMismatch, SYNTH, SY_ACTION, SY_SOURCE)


def test_a_source_recording_its_own_product_and_lineage_resolves(bare):
    _synthetic(bare, source_extra={"product": SYNTH, "lineage_id": SYNTH_LINEAGE})
    assert RF.resolve(bare, SYNTH, SY_ACTION, SY_SOURCE)["product"] == SYNTH


def test_stale_source_bytes_refuse(repo):
    (repo / "sources" / "synth.blend").write_bytes(b"BLEND:changed")
    _refuses(repo, RF.SourceMismatch, SYNTH, SY_ACTION, SY_SOURCE, match="stale or wrong")


def test_a_family_the_generic_runner_cannot_run_refuses(bare):
    _synthetic(bare, families=[_family("synthfam", measured_keys={"station": "h1"})])
    _refuses(bare, RF.FamilyNotRunnable, SYNTH, SY_ACTION, SY_SOURCE, match="measured values")


def test_a_replay_root_outside_builds_work_refuses(bare):
    _synthetic(bare)
    path = bare / "avatar-projects" / SYNTH / "PROJECT.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["writers"][SY_ACTION]["replay_root"] = "docs/elsewhere"
    path.write_text(json.dumps(doc), encoding="utf-8")
    _refuses(bare, RF.StagingRefused, SYNTH, SY_ACTION, SY_SOURCE)


# --- the SYNTHETIC second product -------------------------------------------------------

def test_the_synthetic_product_resolves_by_its_own_id_only(repo):
    res = RF.resolve(repo, SYNTH, SY_ACTION, SY_SOURCE)
    assert res["product"] == SYNTH and res["lineage_id"] == SYNTH_LINEAGE
    assert res["staging_root"] == repo / "builds" / "_work" / f"{SYNTH}-{SY_ACTION}"
    job = RF.build_job(res, res["staging_root"] / "run", "op", repo)
    assert job["avatar_id"] == SYNTH and job["lineage_id"] == SYNTH_LINEAGE
    assert "lord-z" not in json.dumps(job)
    # its writer is not lord-z's, and lord-z's is not its
    _refuses(repo, RF.NotAWriter, "lord-z", SY_ACTION, SY_SOURCE)
    _refuses(repo, RF.NotAWriter, SYNTH, LZ_ACTION, LZ_SOURCE)
    # and a lord-z alias never reaches it
    for token in ("lord-beeruz", "lord-z-v1"):
        _refuses(repo, RF.NotAWriter, token, SY_ACTION, SY_SOURCE)


def test_the_runner_names_no_product():
    text = (REPO / "tools" / "af" / "region_family.py").read_text(encoding="utf-8")
    for needle in ('"lord-z"', "'lord-z'", "catalog", "REPLAY_ROOT", "CANDIDATE_LINEAGE",
                   "AVATAR_ID", "LINEAGE_ID", "lord-z-replay-r1"):
        assert needle not in text, needle


# --- authority: every product with a package is gated, before staging -------------------

def test_no_open_writer_iteration_refuses_before_staging(repo):
    with pytest.raises(RF.AuthorityRefused, match="no OPEN writer iteration"):
        RF.run(avatar=SYNTH, action=SY_ACTION, source_id=SY_SOURCE, repo_root=repo)
    _nothing_written(repo)


def test_require_product_authority_has_no_default_product(repo):
    from tools import lb_qa
    for product in (None, ""):
        with pytest.raises(SystemExit, match="names no product"):
            lb_qa.require_product_authority("region_family", [], repo, product, job={})


def test_require_product_authority_gates_a_packaged_product(repo, tmp_path):
    from tools import lb_qa
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"avatar_id": SYNTH, "action": SY_ACTION}), encoding="utf-8")
    with pytest.raises(SystemExit, match=f"REFUSED: probe is '{SYNTH}' work without live"):
        lb_qa.require_product_authority("probe", ["--job", str(job)], repo, SYNTH)
    # a job for another product cannot borrow this product's authority
    with pytest.raises(SystemExit, match="declares product 'lord-z'"):
        lb_qa.require_product_authority("probe", [], repo, SYNTH,
                                        job={"avatar_id": "lord-beeruz"})
    # a product with no package stays ungated, exactly as lb_qa always treated one
    assert lb_qa.require_product_authority("probe", [], repo, "kairo", job={}) is None
    _nothing_written(repo)


def test_run_stage_now_gates_a_packaged_non_lord_z_job(repo, tmp_path):
    """The shared launch boundary: before a stage resolves, a lease is taken
    or anything is spawned, a synthetic-product job needs its own authority."""
    from tools import lb_qa
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"avatar_id": SYNTH, "action": SY_ACTION}), encoding="utf-8")
    with pytest.raises(SystemExit, match="REFUSED"):
        lb_qa.run_stage("no_such_stage", ["--job", str(job)], repo_root=repo)
    _nothing_written(repo)


def test_lord_z_wrapper_is_unchanged_for_its_own_cases(repo, tmp_path):
    from tools import lb_qa
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"action": "x"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="REFUSED: lord_z_x is Lord Z work without"):
        lb_qa.require_lord_z_authority("lord_z_x", ["--job", str(job)], repo_root=repo)
    with pytest.raises(SystemExit, match="REFUSED: lord_z_x is Lord Z work and no --job"):
        lb_qa.require_lord_z_authority("lord_z_x", [], repo_root=repo)
    # a non-lord-z stage naming another product is not the Lord Z gate's business
    job.write_text(json.dumps({"avatar_id": SYNTH}), encoding="utf-8")
    assert lb_qa.require_lord_z_authority("probe", ["--job", str(job)], repo_root=repo) is None


# --- the positive control: authority held, a stand-in stage, the real postflight ---------

def test_a_synthetic_family_runs_with_receipt_and_postflight(bare, monkeypatch):
    """Only the Blender launch is replaced; resolution, the iteration gate, the
    snapshot, the clean check, the receipt and the postflight are real."""
    from factory.chronicle import iteration as IT
    _synthetic(bare)
    _commit(bare)
    commit = git_head(bare)
    _synthetic(bare, families=[_family("synthfam", commit=commit)])
    _commit(bare)
    sha = _sha(b"BLEND:synthetic rest form")
    plan = IT.open_iteration(bare, SYNTH, kind="plan", subject="synthetic replay",
                             scope="SYNTHETIC fixture", source_sha256=sha, actions=[SY_ACTION])
    IT.open_iteration(bare, SYNTH, kind="writer", subject="w", parent=plan["iteration_id"])

    def stand_in(script, argv, *, out_dir, stage, run_id, source_path=None, timeout=0,
                 repo_root=None):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "out.blend").write_bytes(b"BLEND:out " + stage.encode())
        log = out_dir / "_logs" / f"{stage}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("fixture", encoding="utf-8")
        assert Path(script).is_file(), script           # the SNAPSHOT's script
        return {"returncode": 0, "log": log.as_posix(), "transaction_attestation": "PASS"}
    monkeypatch.setattr(RF, "_launch_stage", stand_in)
    result = RF.run(avatar=SYNTH, action=SY_ACTION, source_id=SY_SOURCE, repo_root=bare)
    assert result["halted"] is None, result
    assert result["source_postflight"] == {"verdict": "PASS", "problems": []}, result
    assert result["avatar_id"] == SYNTH and result["requested_avatar"] == SYNTH
    staging = Path(result["staging"])
    assert staging.parent == bare / "builds" / "_work" / f"{SYNTH}-{SY_ACTION}"
    receipt = json.loads((staging / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["schema"] == RF.RECEIPT_SCHEMA and receipt["avatar_id"] == SYNTH
    assert receipt["lineage_id"] == SYNTH_LINEAGE
    assert receipt["writer_iteration"].startswith("writer-")


# --- the Lord Z arm adapter ---------------------------------------------------------------

def test_the_arm_adapter_refuses_today_because_the_writer_does_not_exist(repo):
    with pytest.raises(RF.NotAWriter, match="'replay-r1-limbs' is not a writer of 'lord-z'"):
        ARM.run(source_id=LZ_SOURCE, repo_root=repo)
    _nothing_written(repo)


def test_the_arm_adapter_names_lord_z_explicitly_and_refuses_on_the_real_package(capsys):
    assert ARM.AVATAR == "lord-z" and ARM.ACTION == "replay-r1-limbs"
    if not (REPO / "avatar-projects" / "lord-z" / "PROJECT.json").is_file():
        pytest.skip("no lord-z package in this checkout")
    rc = ARM.main(["run", "--source", "replay-r1-accepted-e98e90a6"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out["refusal"] == "NotAWriter", out
    assert not (REPO / "builds" / "_work" / "lord-z-replay-r1-limbs").exists()
