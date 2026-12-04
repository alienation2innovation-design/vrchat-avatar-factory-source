"""The bounded Lord Z source census and the canonical evidence-root resolver.

WHY A CENSUS. The design's rule for "use everything" is that every
existing Beeruz/Zyvrax/Lord Z asset appears with exactly one of four
dispositions, so nothing is silently discarded and nothing is adopted
merely because it exists. A pathname is never the verified payload: a
production input is resolved by package, member, PURPOSE and full
digest, and the bytes are copied through one handle into an immutable
snapshot before Blender ever sees them.

WHY THE NEGATIVE CONTROLS ARE IN HERE AT ALL. The two rejected hand
tasks, the old collars and the excluded reference are evidence that
explains or prevents a defect. They must stay inspectable and they must
never resolve for geometry, style, proportion, costume, symbol,
marking, material or rig authoring. Both halves are asserted.

`builds/` is gitignored and absent from every worktree, so the tests
that read the real vault skip there rather than fail; every rule is
also proved on a synthetic root that exists in any checkout.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from factory.components import sourcecensus as SC
from factory.components.sourcecensus import (
    ExpectedRoot,
    MemberRule,
    PackageSpec,
    SourceCensusError,
    SourceDisposition,
    SourceUse,
    audit_input,
    build_census,
    discover_expected_packages,
    load_census,
    parse_census,
    resolve_input,
    verify_census,
    write_census,
)

REPO = Path(__file__).resolve().parents[3]
CONTRACT = REPO / "contracts" / "source" / "lord-z-full-rebuild-v1.json"

FULL_BODY = "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037"
HAND4A = "4dfb9985181c00bc8fd10c04b56407b0a777f6167ad9fd283d261e9765805aa0"
SHEET = "a3fe17f08a18e0435b25213ff3daea7a81093d00acb8f43e66d8055406add27d"
EXCLUDED_REFERENCE = (
    "9eac8bfff422355f8a9bb8c599680ac5e9b60a18632679d4142985cf732cdf2c")
HAND_ANCHOR = "c7448a93ba89fac7d9e68b64901ae3ec18463539b3584a5c777edd8938111055"

PRODUCTION_USES = tuple(u for u in SourceUse if u is not SourceUse.AUDIT)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha(path.read_bytes())


# --- synthetic root -------------------------------------------------

def _synthetic_specs() -> tuple[PackageSpec, ...]:
    return (
        PackageSpec(
            package_id="body", path="vault/body",
            disposition=SourceDisposition.APPEARANCE_SOURCE,
            immutable=True, why="synthetic approved body",
            member_rules=(
                MemberRule(pattern="model.glb",
                           disposition=SourceDisposition.APPEARANCE_SOURCE,
                           production_selectable=True,
                           allowed_uses=(SourceUse.GEOMETRY,
                                         SourceUse.STYLE),
                           why="the generated model"),
            )),
        PackageSpec(
            package_id="rejected", path="vault/rejected",
            disposition=SourceDisposition.NEGATIVE_CONTROL,
            immutable=True, why="synthetic rejected generation"),
        PackageSpec(
            package_id="old-sheet", path="vault/old-sheet",
            disposition=SourceDisposition.HISTORICAL_ONLY,
            immutable=True, why="synthetic excluded reference"),
    )


def _populate(root: Path, body_bytes: bytes = b"GLB-BODY-BYTES") -> None:
    (root / "vault" / "body").mkdir(parents=True)
    (root / "vault" / "body" / "model.glb").write_bytes(body_bytes)
    (root / "vault" / "body" / "provenance.json").write_bytes(b"{}")
    (root / "vault" / "rejected").mkdir(parents=True)
    (root / "vault" / "rejected" / "model.glb").write_bytes(b"REJECTED")
    (root / "vault" / "old-sheet").mkdir(parents=True)
    (root / "vault" / "old-sheet" / "sheet.png").write_bytes(b"PNG")


def synthetic_census(tmp_path: Path, expected_sha256: str | None = None,
                     *, mutate=None):
    """A census over a root that exists in any checkout.

    `expected_sha256` overrides the recorded digest of body/model.glb so
    a test can prove a mismatch refuses. `mutate` edits the raw census
    document before it is parsed.
    """
    root = tmp_path / "root"
    _populate(root)
    census = build_census(root, specs=_synthetic_specs(), mandatory=())
    if expected_sha256 is not None:
        census["packages"]["body"]["members"]["model.glb"]["sha256"] = (
            expected_sha256)
    if mutate is not None:
        mutate(census)
    path = tmp_path / "census.json"
    write_census(census, path)
    return load_census(path)


@pytest.fixture
def synthetic(tmp_path):
    return synthetic_census(tmp_path), tmp_path / "root"


# --- the real vault --------------------------------------------------

@pytest.fixture
def canonical_root():
    root = REPO
    if not (root / "builds" / "_vault" / "generation" / "meshy").is_dir():
        pytest.skip("builds/_vault is gitignored and absent here")
    if not CONTRACT.is_file():
        pytest.skip(f"{CONTRACT.relative_to(REPO)} not generated yet")
    return root


def test_full_body_and_hand_sources_resolve_by_exact_digest(canonical_root):
    census = load_census(CONTRACT)
    body = resolve_input(census, canonical_root, "meshy-full-body",
                         "model.glb", purpose=SourceUse.GEOMETRY)
    hand = resolve_input(census, canonical_root, "meshy-hand4a-right",
                         "model.glb", purpose=SourceUse.GEOMETRY)
    assert body.sha256 == FULL_BODY
    assert hand.sha256 == HAND4A
    assert body.disposition is SourceDisposition.APPEARANCE_SOURCE
    assert body.production_selectable is True
    assert body.absolute_path.is_file()


def test_the_canonical_census_names_every_mandatory_member(canonical_root):
    census = load_census(CONTRACT)
    want = {
        ("reference-pack",
         "ChatGPT Image Aug 25, 2026, 09_58_36 PM.png"): SHEET,
        ("meshy-full-body", "model.glb"): FULL_BODY,
        ("lb-work-5.0.0-pc-chainrepair", "c15_solved.blend"):
            "7fb2dbdbed076747ad6e50d527b18a27dd95f3ad06aae725c4ec9b3d648d9f5c",
        ("meshy-hand4a-right", "model.glb"): HAND4A,
        ("p1-ladder-v4-p-8k", "left/candidate.blend"):
            "7f17bd6a49b5c01be8762153a3f473b3e8c8166f28cc5ca167138a5ee95d27f9",
        ("p1-ladder-v4-p-8k", "right/candidate.blend"):
            "d2b008d50254111be3a74e97e0253407933a1dbc1ba4ab427529b994955296c7",
        ("p1-v5-assembly", "left/attached.blend"):
            "3f155bbdbc5bf6279d7b28b7ebc398b9e87e4ac8ecaa46ae48a86909ac5ea2a3",
        ("p1-v5-assembly", "right/attached.blend"):
            "b8bd363c329f41e9a7aeda31b1b43de4515324d258f9db4118f3d99c084bb739",
        ("hand-rebuild-pack-v1", "00-approved-visual-anchor.png"):
            HAND_ANCHOR,
    }
    recorded = {(row["package_id"], row["path"]): row["sha256"]
                for row in census.data["mandatory_members"]}
    for key, sha in want.items():
        assert recorded[key] == sha, key
        assert census.packages[key[0]].members[key[1]].sha256 == sha, key


def test_the_excluded_reference_is_preserved_and_refused_for_production(
        canonical_root):
    census = load_census(CONTRACT)
    member = census.packages["reference-pack"].members[
        "ChatGPT Image Aug 25, 2026, 01_22_07 PM.png"]
    assert member.sha256 == EXCLUDED_REFERENCE
    assert member.disposition is SourceDisposition.HISTORICAL_ONLY
    assert member.production_selectable is False
    for use in PRODUCTION_USES:
        with pytest.raises(SourceCensusError, match="HISTORICAL_ONLY"):
            resolve_input(census, canonical_root, "reference-pack",
                          "ChatGPT Image Aug 25, 2026, 01_22_07 PM.png",
                          purpose=use)
    audited = audit_input(census, canonical_root, "reference-pack",
                          "ChatGPT Image Aug 25, 2026, 01_22_07 PM.png",
                          purpose=SourceUse.AUDIT)
    assert audited.sha256 == EXCLUDED_REFERENCE


def test_the_hand_anchor_digest_comes_from_its_tracked_registry(
        canonical_root):
    registry = json.loads(
        (REPO / "contracts/reference-upgrade/zyvrax-hand-rebuild-v1.json")
        .read_text(encoding="utf-8"))
    census = load_census(CONTRACT)
    member = census.packages["hand-rebuild-pack-v1"].members[
        "00-approved-visual-anchor.png"]
    assert member.sha256 == registry["pack_sha256"][
        "00-approved-visual-anchor.png"] == HAND_ANCHOR
    row = next(r for r in census.data["mandatory_members"]
               if r["package_id"] == "hand-rebuild-pack-v1")
    assert row["resolved_through"] == (
        "contracts/reference-upgrade/zyvrax-hand-rebuild-v1.json"
        "#/pack_sha256/00-approved-visual-anchor.png")


def test_the_old_collars_and_rejected_generations_are_negative_controls(
        canonical_root):
    census = load_census(CONTRACT)
    for pid in ("meshy-negative-01a080eb", "meshy-negative-01a082de",
                "attachment-hand4a-collars"):
        assert census.packages[pid].disposition is (
            SourceDisposition.NEGATIVE_CONTROL), pid
        for member in census.packages[pid].members.values():
            assert member.production_selectable is False, (pid, member.path)


@pytest.mark.live_evidence
def test_the_canonical_census_verifies_against_the_live_root(canonical_root):
    census = load_census(CONTRACT)
    findings = verify_census(census, canonical_root, rehash=True)
    refusals = [f for f in findings if f.code != SC.MUTABLE_DRIFT]
    assert refusals == [], refusals


# --- refusals on the synthetic root ----------------------------------

def test_mismatch_refuses_before_materializing_a_snapshot(tmp_path):
    census = synthetic_census(tmp_path, expected_sha256="0" * 64)
    with pytest.raises(SourceCensusError, match="digest mismatch"):
        resolve_input(census, tmp_path / "root", "body", "model.glb",
                      purpose=SourceUse.GEOMETRY).materialize_snapshot(
            tmp_path / "snapshots")
    assert not (tmp_path / "snapshots").exists()


def test_purpose_is_keyword_only_and_required(synthetic):
    census, root = synthetic
    with pytest.raises(TypeError):
        resolve_input(census, root, "body", "model.glb")  # noqa
    with pytest.raises(TypeError):
        resolve_input(census, root, "body", "model.glb", SourceUse.GEOMETRY)


@pytest.mark.parametrize("use", PRODUCTION_USES)
def test_negative_control_never_resolves_for_a_production_use(synthetic, use):
    census, root = synthetic
    with pytest.raises(SourceCensusError, match="NEGATIVE_CONTROL"):
        resolve_input(census, root, "rejected", "model.glb", purpose=use)


@pytest.mark.parametrize("use", PRODUCTION_USES)
def test_historical_only_never_resolves_for_a_production_use(synthetic, use):
    census, root = synthetic
    with pytest.raises(SourceCensusError, match="HISTORICAL_ONLY"):
        resolve_input(census, root, "old-sheet", "sheet.png", purpose=use)


def test_audit_is_its_own_api_and_the_only_way_to_open_a_control(synthetic):
    census, root = synthetic
    opened = audit_input(census, root, "rejected", "model.glb",
                         purpose=SourceUse.AUDIT)
    assert opened.disposition is SourceDisposition.NEGATIVE_CONTROL
    assert opened.production_selectable is False
    with pytest.raises(SourceCensusError, match="AUDIT"):
        resolve_input(census, root, "body", "model.glb",
                      purpose=SourceUse.AUDIT)
    with pytest.raises(SourceCensusError, match="AUDIT"):
        audit_input(census, root, "body", "model.glb",
                    purpose=SourceUse.GEOMETRY)


def test_package_disposition_does_not_grant_a_member_rights(synthetic):
    """provenance.json sits inside the APPEARANCE_SOURCE package and was
    never declared selectable, so it does not become a source."""
    census, root = synthetic
    member = census.packages["body"].members["provenance.json"]
    assert member.production_selectable is False
    with pytest.raises(SourceCensusError, match="not production_selectable"):
        resolve_input(census, root, "body", "provenance.json",
                      purpose=SourceUse.GEOMETRY)


def test_a_use_the_member_does_not_allow_refuses(synthetic):
    census, root = synthetic
    with pytest.raises(SourceCensusError, match="RIG"):
        resolve_input(census, root, "body", "model.glb",
                      purpose=SourceUse.RIG)


def test_an_unlisted_file_cannot_resolve_even_though_it_exists(synthetic):
    census, root = synthetic
    (root / "vault" / "body" / "extra.glb").write_bytes(b"NEW")
    with pytest.raises(SourceCensusError, match="not a census member"):
        resolve_input(census, root, "body", "extra.glb",
                      purpose=SourceUse.GEOMETRY)


def test_an_unknown_package_refuses(synthetic):
    census, root = synthetic
    with pytest.raises(SourceCensusError, match="not a census package"):
        resolve_input(census, root, "nope", "model.glb",
                      purpose=SourceUse.GEOMETRY)


def test_a_missing_source_file_refuses_rather_than_substituting(synthetic):
    census, root = synthetic
    (root / "vault" / "body" / "model.glb").unlink()
    (root / "vault" / "body" / "model (1).glb").write_bytes(b"GLB-BODY-BYTES")
    with pytest.raises(SourceCensusError, match="missing"):
        resolve_input(census, root, "body", "model.glb",
                      purpose=SourceUse.GEOMETRY)


def test_the_evidence_root_is_explicit_and_absolute(synthetic, monkeypatch):
    census, root = synthetic
    monkeypatch.setenv("AF_EVIDENCE_ROOT", str(root))
    with pytest.raises(TypeError):
        resolve_input(census, None, "body", "model.glb",
                      purpose=SourceUse.GEOMETRY)
    with pytest.raises(SourceCensusError, match="absolute"):
        resolve_input(census, Path("root"), "body", "model.glb",
                      purpose=SourceUse.GEOMETRY)


@pytest.mark.skipif(sys.platform != "win32", reason="NTFS junction test")
def test_a_reparse_point_under_the_root_refuses(tmp_path):
    root = tmp_path / "root"
    _populate(root)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "model.glb").write_bytes(b"GLB-BODY-BYTES")
    link = root / "vault" / "body" / "link"
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)],
                   check=True, capture_output=True)
    specs = (PackageSpec(
        package_id="body", path="vault/body",
        disposition=SourceDisposition.APPEARANCE_SOURCE, immutable=True,
        why="synthetic", member_rules=(
            MemberRule(pattern="*", disposition=SourceDisposition.APPEARANCE_SOURCE,
                       production_selectable=True,
                       allowed_uses=(SourceUse.GEOMETRY,), why="all"),)),)
    with pytest.raises(SourceCensusError, match="reparse"):
        build_census(root, specs=specs, mandatory=())


# --- load_census refusals -------------------------------------------

def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "census.json"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_rejects_duplicate_json_keys(tmp_path):
    census = synthetic_census(tmp_path)
    text = json.dumps(dict(census.data), indent=1)
    text = text.replace('"schema": "af-source-census/1"',
                        '"schema": "af-source-census/1", '
                        '"schema": "af-source-census/1"', 1)
    with pytest.raises(SourceCensusError, match="duplicate key"):
        load_census(_write(tmp_path, text))


@pytest.mark.parametrize("bad", ["../model.glb", "/model.glb",
                                 "C:/model.glb", "sub\\model.glb",
                                 "./model.glb", "sub/../model.glb"])
def test_load_rejects_traversal_absolute_and_backslash_members(tmp_path, bad):
    def mutate(census):
        members = census["packages"]["body"]["members"]
        members[bad] = dict(members["model.glb"], path=bad)
    with pytest.raises(SourceCensusError, match="path"):
        synthetic_census(tmp_path, mutate=mutate)


def test_load_rejects_an_abbreviated_hash(tmp_path):
    with pytest.raises(SourceCensusError, match="64 lowercase hex"):
        synthetic_census(tmp_path, expected_sha256="0" * 16)


def test_load_rejects_an_unknown_disposition(tmp_path):
    def mutate(census):
        census["packages"]["body"]["disposition"] = "MAYBE"
    with pytest.raises(SourceCensusError, match="disposition"):
        synthetic_census(tmp_path, mutate=mutate)


def test_load_rejects_a_missing_why(tmp_path):
    def mutate(census):
        census["packages"]["rejected"]["why"] = ""
    with pytest.raises(SourceCensusError, match="why"):
        synthetic_census(tmp_path, mutate=mutate)


def test_load_rejects_case_folded_duplicate_member_names(tmp_path):
    def mutate(census):
        members = census["packages"]["body"]["members"]
        members["MODEL.GLB"] = dict(members["model.glb"], path="MODEL.GLB")
    with pytest.raises(SourceCensusError, match="case"):
        synthetic_census(tmp_path, mutate=mutate)


def test_load_rejects_a_member_whose_key_disagrees_with_its_path(tmp_path):
    def mutate(census):
        census["packages"]["body"]["members"]["model.glb"]["path"] = "x.glb"
    with pytest.raises(SourceCensusError, match="path"):
        synthetic_census(tmp_path, mutate=mutate)


def test_load_rejects_a_selectable_control(tmp_path):
    def mutate(census):
        m = census["packages"]["rejected"]["members"]["model.glb"]
        m["production_selectable"] = True
        m["allowed_uses"] = ["GEOMETRY"]
    with pytest.raises(SourceCensusError, match="NEGATIVE_CONTROL"):
        synthetic_census(tmp_path, mutate=mutate)


def test_load_validates_against_the_schema(tmp_path):
    def mutate(census):
        census["invented"] = True
    with pytest.raises(SourceCensusError, match="af-source-census-1"):
        synthetic_census(tmp_path, mutate=mutate)


# --- population and verification -------------------------------------

def test_verify_recomputes_the_population_in_both_directions(tmp_path):
    census, root = synthetic_census(tmp_path), tmp_path / "root"
    assert [f.code for f in verify_census(census, root, rehash=True)] == []

    def omit(doc):
        del doc["packages"]["rejected"]
    omitted = synthetic_census(tmp_path / "omit", mutate=omit)
    codes = {f.code for f in verify_census(omitted, tmp_path / "omit" / "root",
                                            rehash=False)}
    assert SC.PACKAGE_OMITTED in codes

    def invent(doc):
        doc["packages"]["invented"] = dict(doc["packages"]["rejected"],
                                          package_id="invented",
                                          path="vault/invented")
    (tmp_path / "invent").mkdir()
    invented = synthetic_census(tmp_path / "invent", mutate=invent)
    codes = {f.code for f in verify_census(invented,
                                            tmp_path / "invent" / "root",
                                            rehash=False)}
    assert SC.PACKAGE_INVENTED in codes


def test_verify_refuses_a_changed_immutable_member(tmp_path):
    census, root = synthetic_census(tmp_path), tmp_path / "root"
    (root / "vault" / "body" / "model.glb").write_bytes(b"CHANGED")
    codes = {f.code for f in verify_census(census, root, rehash=True)}
    assert SC.MEMBER_DIGEST_MISMATCH in codes


def test_verify_reports_a_new_file_in_an_immutable_package(tmp_path):
    census, root = synthetic_census(tmp_path), tmp_path / "root"
    (root / "vault" / "body" / "late.glb").write_bytes(b"LATE")
    codes = {f.code for f in verify_census(census, root, rehash=False)}
    assert SC.MEMBER_UNLISTED in codes


def test_scratch_and_cache_members_are_counted_and_never_listed(tmp_path):
    root = tmp_path / "root"
    _populate(root)
    (root / "vault" / "body" / "__pycache__").mkdir()
    (root / "vault" / "body" / "__pycache__" / "x.pyc").write_bytes(b"1")
    (root / "vault" / "body" / "model.blend1").write_bytes(b"1")
    census = parse_census(build_census(root, specs=_synthetic_specs(),
                                       mandatory=()), source="memory")
    body = census.packages["body"]
    assert set(body.members) == {"model.glb", "provenance.json"}
    assert body.excluded["count"] == 2
    with pytest.raises(SourceCensusError, match="not a census member"):
        resolve_input(census, root, "body", "model.blend1",
                      purpose=SourceUse.GEOMETRY)


def test_package_digest_is_over_members_only(tmp_path):
    a = synthetic_census(tmp_path / "a")
    b = synthetic_census(tmp_path / "b")
    assert a.packages["body"].digest == b.packages["body"].digest
    assert a.packages["body"].digest != a.packages["rejected"].digest


def test_build_refuses_a_mandatory_member_that_is_absent_or_differs(tmp_path):
    root = tmp_path / "root"
    _populate(root)
    mandatory = (SC.MandatoryMember(role="body", package_id="body",
                                    path="model.glb", sha256="0" * 64),)
    with pytest.raises(SourceCensusError, match="mandatory"):
        build_census(root, specs=_synthetic_specs(), mandatory=mandatory)
    mandatory = (SC.MandatoryMember(role="body", package_id="body",
                                    path="missing.glb", sha256="0" * 64),)
    with pytest.raises(SourceCensusError, match="mandatory"):
        build_census(root, specs=_synthetic_specs(), mandatory=mandatory)


def test_expected_roots_are_closed_and_deterministic():
    roots = [r.root for r in SC.EXPECTED_PACKAGE_ROOTS]
    assert roots == sorted(roots) and len(set(roots)) == len(roots)
    assert "assets/reference/lord-beeruz" in roots
    for vault in ("01a051c4-38f2-7539-a87d-8887d2bd5ded",
                  "01a080eb-7578-7531-ae01-babd280a171b",
                  "01a082de-c925-72ed-bc0d-1a590b5feda4",
                  "01a08351-4993-74aa-a001-507c767c2df9"):
        assert f"builds/_vault/generation/meshy/{vault}" in roots
    for donor in ("builds/_work/lord-beeruz", "builds/_lead/p1-ladder-v4",
                  "builds/_lead/p1-v5"):
        assert donor in roots
    assert all("\\" not in r for r in roots)
    assert isinstance(SC.EXPECTED_PACKAGE_ROOTS, tuple)


def test_discovery_expands_children_deterministically(tmp_path):
    root = tmp_path / "root"
    for child in ("b-two", "a-one", "_probe"):
        (root / "work" / child).mkdir(parents=True)
        (root / "work" / child / "f.txt").write_bytes(b"x")
    (root / "work" / "POINTER.json").write_bytes(b"{}")
    expected = (ExpectedRoot(root="work", expansion="CHILDREN",
                             id_prefix="w",
                             disposition=SourceDisposition
                             .PRODUCTION_OR_TECHNIQUE_DONOR,
                             immutable=True, why="synthetic"),)
    specs = discover_expected_packages(root, expected)
    assert [s.package_id for s in specs] == [
        "w-a-one", "w-b-two", "w-probe", "w-root"]
    assert specs[-1].recursive is False
    census = parse_census(build_census(root, specs=specs, mandatory=()),
                          source="memory")
    assert set(census.packages["w-root"].members) == {"POINTER.json"}


def test_discovery_refuses_an_absent_expected_root(tmp_path):
    expected = (ExpectedRoot(root="missing", expansion="SELF",
                             id_prefix="m",
                             disposition=SourceDisposition.HISTORICAL_ONLY,
                             immutable=True, why="synthetic"),)
    with pytest.raises(SourceCensusError, match="missing"):
        discover_expected_packages(tmp_path, expected)


def test_written_census_uses_lf_and_forward_slashes(tmp_path):
    synthetic_census(tmp_path)
    raw = (tmp_path / "census.json").read_bytes()
    assert b"\r\n" not in raw
    assert b"\\\\" not in raw


# --- snapshots ---------------------------------------------------------

def test_materialize_copies_through_one_handle_and_survives_mutation(
        synthetic, tmp_path):
    census, root = synthetic
    source = root / "vault" / "body" / "model.glb"
    found = resolve_input(census, root, "body", "model.glb",
                          purpose=SourceUse.GEOMETRY)
    snap = found.materialize_snapshot(tmp_path / "snapshots")
    assert snap.sha256 == found.sha256 == _sha(b"GLB-BODY-BYTES")
    assert snap.bytes == len(b"GLB-BODY-BYTES")
    assert snap.snapshot_path.parent.name == snap.sha256
    assert snap.source_id == "body/model.glb"
    # the original is replaced AFTER snapshotting; the snapshot is not
    source.write_bytes(b"MUTATED-AFTER-SNAPSHOT")
    assert snap.snapshot_path.read_bytes() == b"GLB-BODY-BYTES"
    assert _sha_file(snap.snapshot_path) == snap.sha256
    assert not os.access(snap.snapshot_path, os.W_OK)
    assert not list((tmp_path / "snapshots" / ".incoming").iterdir())


def test_materialize_refuses_when_bytes_change_under_the_copy(
        synthetic, tmp_path, monkeypatch):
    census, root = synthetic
    found = resolve_input(census, root, "body", "model.glb",
                          purpose=SourceUse.GEOMETRY)
    # the file on disk is replaced between resolution and the copy
    (root / "vault" / "body" / "model.glb").write_bytes(b"RACED")
    with pytest.raises(SourceCensusError, match="digest mismatch"):
        found.materialize_snapshot(tmp_path / "snapshots")
    assert not (tmp_path / "snapshots" / found.sha256).exists()


def test_publish_is_idempotent_and_refuses_a_divergent_collision(
        synthetic, tmp_path):
    census, root = synthetic
    found = resolve_input(census, root, "body", "model.glb",
                          purpose=SourceUse.GEOMETRY)
    first = found.materialize_snapshot(tmp_path / "snapshots")
    again = found.materialize_snapshot(tmp_path / "snapshots")
    assert again.snapshot_path == first.snapshot_path
    assert again.status == "ALREADY_PUBLISHED"
    assert first.status == "PUBLISHED"
    # a divergent file already sitting at the digest-addressed path
    published = first.snapshot_path
    os.chmod(published, 0o644)
    published.write_bytes(b"TAMPERED")
    with pytest.raises(SourceCensusError, match="divergent"):
        found.materialize_snapshot(tmp_path / "snapshots")
    assert published.read_bytes() == b"TAMPERED"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows share modes")
def test_a_held_snapshot_lease_denies_write_and_delete(synthetic, tmp_path):
    census, root = synthetic
    snap = resolve_input(census, root, "body", "model.glb",
                         purpose=SourceUse.GEOMETRY).materialize_snapshot(
        tmp_path / "snapshots")
    with SC.snapshot_lease(snap) as lease:
        assert lease.enforced is True
        assert lease.sha256 == snap.sha256
        os.chmod(snap.snapshot_path, 0o644)
        with pytest.raises(PermissionError):
            open(snap.snapshot_path, "ab").close()
        with pytest.raises(PermissionError):
            os.remove(snap.snapshot_path)
        assert snap.snapshot_path.read_bytes() == b"GLB-BODY-BYTES"
    assert snap.snapshot_path.read_bytes() == b"GLB-BODY-BYTES"


def test_a_lease_refuses_a_snapshot_whose_bytes_moved(synthetic, tmp_path):
    census, root = synthetic
    snap = resolve_input(census, root, "body", "model.glb",
                         purpose=SourceUse.GEOMETRY).materialize_snapshot(
        tmp_path / "snapshots")
    os.chmod(snap.snapshot_path, 0o644)
    snap.snapshot_path.write_bytes(b"MOVED")
    with pytest.raises(SourceCensusError, match="digest mismatch"):
        with SC.snapshot_lease(snap):
            pass


# --- reuse of an existing snapshot by a sibling trial (2026-11-23) -------

def _family(tmp_path):
    fam = tmp_path / "family"
    return fam, fam / "run-a" / "snapshots", fam / "run-b" / "snapshots"


def test_a_second_trial_links_the_first_trials_verified_snapshot(
        synthetic, tmp_path):
    census, root = synthetic
    source = root / "vault" / "body" / "model.glb"
    found = resolve_input(census, root, "body", "model.glb",
                          purpose=SourceUse.GEOMETRY)
    fam, a, b = _family(tmp_path)
    first = found.materialize_snapshot(a, reuse_family=True)
    second = found.materialize_snapshot(b, reuse_family=True)
    assert first.status == "PUBLISHED" and second.status == "LINKED_EXISTING"
    assert second.snapshot_path == b / found.sha256 / "model.glb"      # the public path is its own
    assert second.sha256 == found.sha256 and second.bytes == found.bytes
    assert os.path.samefile(first.snapshot_path, second.snapshot_path)  # one file on disk
    assert not os.path.samefile(source, second.snapshot_path)           # the vault keeps independent bytes
    assert os.stat(source).st_nlink == 1
    assert not os.stat(second.snapshot_path).st_mode & 0o222            # still read-only
    assert list((b / ".incoming").iterdir()) == []                      # no stray name left
    from factory.components.sourcecensus import snapshot_lease
    with snapshot_lease(second) as lease:                               # the read lease works on the link
        assert lease.sha256 == found.sha256
    os.chmod(first.snapshot_path, 0o644)
    os.remove(first.snapshot_path)                                      # the first trial's folder going away
    assert second.snapshot_path.read_bytes() == b"GLB-BODY-BYTES"       # does not take the second's bytes
    assert found.materialize_snapshot(b, reuse_family=True).status == "ALREADY_PUBLISHED"


def test_a_candidate_that_is_writable_divergent_or_the_source_is_never_linked(
        synthetic, tmp_path):
    census, root = synthetic
    found = resolve_input(census, root, "body", "model.glb",
                          purpose=SourceUse.GEOMETRY)
    fam = tmp_path / "family"

    def plant(run, data, mode):
        d = fam / run / "snapshots" / found.sha256
        d.mkdir(parents=True)
        (d / "model.glb").write_bytes(data)
        os.chmod(d / "model.glb", mode)
        return d / "model.glb"
    writable = plant("run-a", b"GLB-BODY-BYTES", 0o644)      # right bytes, not read-only: not a published snapshot
    divergent = plant("run-b", b"GLB-BODY-BYTEZ", 0o444)     # same size, wrong bytes
    wrong_size = plant("run-c", b"short", 0o444)
    snap = found.materialize_snapshot(fam / "run-z" / "snapshots", reuse_family=True)
    assert snap.status == "PUBLISHED"                         # copied from the source, as before
    assert os.stat(snap.snapshot_path).st_nlink == 1
    assert divergent.read_bytes() == b"GLB-BODY-BYTEZ" and wrong_size.read_bytes() == b"short" and writable.read_bytes() == b"GLB-BODY-BYTES"
    # outside the <family>/<run>/snapshots layout nothing is looked for
    other = found.materialize_snapshot(tmp_path / "elsewhere" / "staging", reuse_family=True)
    assert other.status == "PUBLISHED" and os.stat(other.snapshot_path).st_nlink == 1
    # a divergent file already at the NEW path still refuses, linked or not
    good = found.materialize_snapshot(fam / "run-y" / "snapshots", reuse_family=True)
    assert good.status == "LINKED_EXISTING"
    target = fam / "run-x" / "snapshots" / found.sha256
    target.mkdir(parents=True)
    (target / "model.glb").write_bytes(b"SOMETHING-ELSE")
    with pytest.raises(SourceCensusError):
        found.materialize_snapshot(fam / "run-x" / "snapshots", reuse_family=True)
    assert (target / "model.glb").read_bytes() == b"SOMETHING-ELSE"


@pytest.mark.skipif(os.name != "nt", reason="junctions are a Windows reparse point")
def test_a_candidate_reached_through_a_junction_is_not_linked(synthetic, tmp_path):
    import subprocess
    census, root = synthetic
    found = resolve_input(census, root, "body", "model.glb",
                          purpose=SourceUse.GEOMETRY)
    outside = tmp_path / "outside" / "run-a" / "snapshots"
    found.materialize_snapshot(outside)
    fam = tmp_path / "family"
    fam.mkdir()
    assert subprocess.run(["cmd", "/c", "mklink", "/J", str(fam / "run-a"), str(outside.parent)], capture_output=True).returncode == 0
    snap = found.materialize_snapshot(fam / "run-b" / "snapshots", reuse_family=True)
    assert snap.status == "PUBLISHED" and os.stat(snap.snapshot_path).st_nlink == 1


def test_reuse_is_opt_in_and_a_changed_source_is_still_refused(synthetic, tmp_path):
    census, root = synthetic
    source = root / "vault" / "body" / "model.glb"
    found = resolve_input(census, root, "body", "model.glb",
                          purpose=SourceUse.GEOMETRY)
    fam, a, b = _family(tmp_path)
    found.materialize_snapshot(a, reuse_family=True)
    plain = found.materialize_snapshot(fam / "run-c" / "snapshots")       # default: an independent copy, as before
    assert plain.status == "PUBLISHED" and os.stat(plain.snapshot_path).st_nlink == 1
    source.write_bytes(b"GLB-BODY-BYTEZ")                                 # the source changes after it was resolved
    with pytest.raises(SourceCensusError, match="digest mismatch"):       # a verified sibling snapshot does not paper over that
        found.materialize_snapshot(b, reuse_family=True)
    assert not (b / found.sha256).exists()


def test_review_r1_a_sibling_made_writable_after_its_hash_is_not_published(
        synthetic, tmp_path, monkeypatch):
    """Reviewer's reproduction: the candidate's read-only attribute is cleared after it was hashed; the first version returned a writable shared snapshot."""
    from factory.components import sourcecensus as SCM
    census, root = synthetic
    found = resolve_input(census, root, "body", "model.glb",
                          purpose=SourceUse.GEOMETRY)
    fam, a, b = _family(tmp_path)
    first = found.materialize_snapshot(a, reuse_family=True)
    real = SCM._sha256_file

    def post_hash(path):
        out = real(path)
        if Path(path) == first.snapshot_path:
            os.chmod(path, 0o644)                    # changed AFTER the hash returned
        return out
    monkeypatch.setattr(SCM, "_sha256_file", post_hash)
    second = found.materialize_snapshot(b, reuse_family=True)
    assert second.status == "PUBLISHED"              # copied; the writable sibling was not shared
    assert not os.path.samefile(first.snapshot_path, second.snapshot_path)
    assert os.stat(second.snapshot_path).st_nlink == 1 and not os.stat(second.snapshot_path).st_mode & 0o222
    assert os.stat(first.snapshot_path).st_nlink == 1 and first.snapshot_path.read_bytes() == b"GLB-BODY-BYTES"
    assert list((b / ".incoming").iterdir()) == []


def test_review_r2_a_concurrent_publisher_leaves_no_stray_name_and_no_writable_snapshot(
        synthetic, tmp_path, monkeypatch):
    """Reviewer's reproduction: another publisher wins the rename; the first version leaked an .incoming hard link it could not delete (read-only)."""
    census, root = synthetic
    found = resolve_input(census, root, "body", "model.glb",
                          purpose=SourceUse.GEOMETRY)
    fam, a, b = _family(tmp_path)
    first = found.materialize_snapshot(a, reuse_family=True)
    real_rename = os.rename

    def lose_to(data):
        def rename(src, dst):
            if str(dst).endswith("model.glb") and ".incoming" in str(src):
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(data)          # the other publisher got there first
                os.chmod(dst, 0o444)
                raise FileExistsError(dst)
            return real_rename(src, dst)
        return rename
    monkeypatch.setattr(os, "rename", lose_to(b"GLB-BODY-BYTES"))
    second = found.materialize_snapshot(b, reuse_family=True)
    assert second.status == "ALREADY_PUBLISHED" and second.snapshot_path.read_bytes() == b"GLB-BODY-BYTES"
    assert list((b / ".incoming").iterdir()) == []                         # no leaked name
    assert not os.stat(first.snapshot_path).st_mode & 0o222                # the sibling is still read-only
    assert os.stat(first.snapshot_path).st_nlink == 1                      # and has no extra name anywhere
    c = fam / "run-c" / "snapshots"
    monkeypatch.setattr(os, "rename", lose_to(b"GLB-BODY-BYTEZ"))          # a concurrent DIVERGENT publisher
    with pytest.raises(SourceCensusError, match="divergent"):
        found.materialize_snapshot(c, reuse_family=True)
    assert (c / found.sha256 / "model.glb").read_bytes() == b"GLB-BODY-BYTEZ"
    assert list((c / ".incoming").iterdir()) == []
    assert not os.stat(first.snapshot_path).st_mode & 0o222 and os.stat(first.snapshot_path).st_nlink == 1

