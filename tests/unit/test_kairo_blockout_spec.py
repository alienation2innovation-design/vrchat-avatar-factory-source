"""K3 battery: the KAIRO body blockout is BUILD-READY, and the two
owner decisions it waits on are ABSENT rather than defaulted.

K2 already proved the blockout parses and validates in-process. This
battery proves the things a build actually depends on:

* the spec passes through the **CLI**, at the CLI's own exit code,
  because ``factory validate`` is what CLAUDE.md tells an author to
  run and ``python -m factory`` does not exist;
* its height is the canon authority's number, cross-checked against
  ``briefs/kairo.md`` and ``specs/kairo/product.json`` rather than
  against a constant restated here -- three sources have to move
  together or this fails;
* the four-digit opposable hand archetype is wired through the things
  that are really read (the frozen skeleton module and the anatomy
  contract), and NOT through the avatar spec, whose schema has no
  field for it and forbids one;
* GD-K-1 (tail length) and GD-K-4 (crown asymmetry) are still open,
  carry no ``decision`` key, and -- the part K2 could not assert --
  have not been quietly encoded into the blockout or backfilled into
  the product spec's null fields;
* the readiness doc names both, quotes the CURRENT spec digest, and
  names the build command and output root, so a doc that has gone
  stale against the spec fails here instead of misleading the Lead.

There is no geometry assertion in this file. This lane ran no build:
Blender is capacity 1 and the lease belonged to another lane. A test
that asserted a mesh property would be asserting something nobody
measured.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

BLOCKOUT = REPO_ROOT / "specs" / "kairo" / "blockout.json"
PRODUCT = REPO_ROOT / "specs" / "kairo" / "product.json"
BRIEF = REPO_ROOT / "briefs" / "kairo.md"
ANATOMY = REPO_ROOT / "contracts" / "anatomy" / "kairo.json"
HAND = REPO_ROOT / "contracts" / "hands" / "kairo.json"
SPEC_SCHEMA = REPO_ROOT / "schema" / "avatar-spec-0.2.0.schema.json"
SKELETON2 = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
             / "skeleton2.py")
PREVIEW = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
           / "preview.py")
PYPROJECT = REPO_ROOT / "pyproject.toml"
READINESS = REPO_ROOT / "docs" / "k3" / "KAIRO-BLOCKOUT-READINESS.md"

#: The two decisions this lane is blocked on, by their repository ids.
#: A briefing note called them GD-1 and GD-2; these are the ids the
#: spec, the brief and the K2 documents actually use.
BLOCKED_ON = ("GD-K-1", "GD-K-4")

#: The archetype Kairo must NOT inherit. The paw archetype declares
#: thumb_opposition NOT_APPLICABLE, which is correct for a parallel
#: four-digit paw and would exempt Kairo from the one gate that proves
#: a hand can hold something.
PAW_ARCHETYPE = "vrchat-humanoid-paw-4"
HAND_ARCHETYPE = "vrchat-humanoid-hand-4"

FACTORY_DIGITS = ("Thumb", "Index", "Middle", "Little")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def blockout() -> dict:
    return _load(BLOCKOUT)


@pytest.fixture(scope="module")
def product() -> dict:
    return _load(PRODUCT)


@pytest.fixture(scope="module")
def readiness() -> str:
    return READINESS.read_text(encoding="utf-8")


def _assigned_tuple(path: Path, name: str) -> tuple[str, ...]:
    """The string tuple a module assigns to ``name``, read from source.

    Read rather than imported on purpose: ``skeleton2`` imports
    ``builder.v2.rings``, which needs ``blender_scripts`` on
    ``sys.path``. That path is inserted by a conftest in another test
    directory, so importing it from here would pass alone and depend
    on collection order in the full tree. Parsing the source has no
    such dependency. Same technique
    ``tests/unit/motion/test_four_digit_invariant.py`` uses.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        targets = getattr(node, "targets", None) or (
            [node.target] if isinstance(node, ast.AnnAssign) else [])
        for target in targets:
            if isinstance(target, ast.Name) and target.id == name:
                return tuple(ast.literal_eval(node.value))
    raise AssertionError(f"{path} assigns no module-level {name!r}")


# --------------------------------------------------------------------
# 1. It validates -- through the CLI, at the CLI's exit code
# --------------------------------------------------------------------

def test_blockout_validates_through_the_cli_at_exit_zero(capsys):
    """CLAUDE.md's rule is ``factory validate <spec>`` exits 0. The
    library returning an empty error list is a weaker claim than the
    process returning 0, and the process is what an author runs."""
    from factory.cli import main

    code = main(["validate", str(BLOCKOUT)])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "valid"


def test_the_cli_is_a_console_script_and_dash_m_factory_does_not_exist():
    """``python -m factory`` fails with 'No module named
    factory.__main__'. Recorded as a test so the next author reads it
    here instead of rediscovering it against a spec they are debugging
    and blaming the spec."""
    assert 'factory = "factory.cli:main"' in PYPROJECT.read_text(
        encoding="utf-8")
    assert not (REPO_ROOT / "factory" / "__main__.py").exists()


def test_blockout_targets_the_v2_schema_and_declares_its_brief():
    data = _load(BLOCKOUT)
    assert data["spec_version"] == "0.2.0"
    assert data["avatar"]["id"] == "kairo-blockout"
    assert data["avatar"]["brief_file"] == "briefs/kairo.md"
    assert (REPO_ROOT / data["avatar"]["brief_file"]).is_file()


# --------------------------------------------------------------------
# 2. The height is the canon authority's number
# --------------------------------------------------------------------

def test_blockout_height_matches_the_canon_stature_authority(
        blockout, product):
    """Kairo5.png is the proportion authority and states 187.5 cm.
    Checked against the BRIEF's text and the product spec's own
    target, not against a constant restated in this file -- all three
    have to move together or this fails."""
    from_brief = re.search(r"\*\*([\d.]+) cm / [\d.]+ ft\*\* stature",
                           BRIEF.read_text(encoding="utf-8"))
    assert from_brief, "briefs/kairo.md no longer states the stature"
    assert float(from_brief.group(1)) == 187.5

    assert blockout["body"]["height_m"] == 1.875
    assert blockout["body"]["height_m"] == float(
        from_brief.group(1)) / 100.0
    assert product["rig"]["stature"]["target_m"] == 1.875
    assert product["rig"]["stature"]["heads_tall"] == 7.5


def test_the_height_is_a_concept_target_and_the_spec_says_so(
        blockout, product):
    """187.5 cm brackets a DRESSED silhouette on platform boots with
    the crown. The blockout applies it to a barefoot, crownless body,
    so the caveat has to travel with the artifact rather than live in
    a document somebody will not read."""
    assert "PROVISIONAL" in blockout["avatar"]["name"]
    assert product["rig"]["stature"]["measured"] is False
    assert product["rig"]["stature"]["datum"] == "crown"
    assert set(product["rig"]["stature"]["excludes"]) == {"Crown", "Hair"}


def test_blockout_matches_the_canon_frame_and_invents_nothing_else(
        blockout):
    """Canon establishes slim-athletic, masculine and tall. Those are
    `build`, `figure` and `height_m`. Every other multiplier staying
    at 1.0 is a refusal to invent a number nobody drew."""
    body = blockout["body"]
    assert body["build"] == "slim"
    assert body["figure"] == "masculine"
    assert "Slim-athletic frame" in BRIEF.read_text(encoding="utf-8")
    for key in ("head_scale", "shoulder_width", "chest", "waist",
                "hip_width", "arm_length", "leg_length"):
        assert body[key] == 1.0, key


# --------------------------------------------------------------------
# 3. The four-digit opposable hand archetype, wired where it is READ
# --------------------------------------------------------------------

def test_the_blockout_names_the_frozen_v2_skeleton(blockout):
    schema = _load(SPEC_SCHEMA)
    assert blockout["skeleton"] == "vrchat-humanoid-v2"
    assert schema["properties"]["skeleton"]["enum"] == [
        "vrchat-humanoid-v2"]


def test_that_skeleton_is_four_digit_with_no_ring_column():
    """The blockout inherits the four-digit hand by naming the
    skeleton, whatever else the spec says. FINGERS is locked at import
    in the module the builder actually runs."""
    fingers = _assigned_tuple(SKELETON2, "FINGERS")
    assert fingers == FACTORY_DIGITS
    assert "Ring" not in fingers


def test_kairos_archetype_is_the_opposable_hand_not_the_paw():
    anatomy = _load(ANATOMY)
    hand = _load(HAND)
    assert anatomy["motion_archetype"] == HAND_ARCHETYPE
    assert anatomy["motion_archetype"] != PAW_ARCHETYPE
    assert (REPO_ROOT / "contracts" / "motion"
            / f"{HAND_ARCHETYPE}.json").is_file()

    assert hand["digit_count"] == 4
    assert tuple(d["name"] for d in hand["digits"]) == FACTORY_DIGITS
    thumbs = [d for d in hand["digits"] if d["opposable"]]
    assert [d["name"] for d in thumbs] == ["Thumb"]
    assert hand["thumb"]["opposable"] is True
    assert hand["unity_humanoid"]["ring_slots_filled"] == 0
    assert hand["unity_humanoid"]["expected_unmapped_ring_slots"] == 6


def test_the_avatar_spec_cannot_carry_a_motion_archetype():
    """The archetype is NOT in the blockout, and a later author must
    not add it believing it would be read. avatar-spec/0.2.0 forbids
    unknown keys at every level and has no such field; the wiring is
    the skeleton plus contracts/anatomy/kairo.json."""
    schema = _load(SPEC_SCHEMA)
    assert schema["additionalProperties"] is False
    assert "motion_archetype" not in schema["properties"]
    assert HAND_ARCHETYPE not in BLOCKOUT.read_text(encoding="utf-8")


def test_the_anatomy_contract_is_keyed_on_kairo_not_kairo_blockout(
        blockout):
    """A live consequence, asserted so it is a known property and not
    a surprise: contracts are resolved by avatar_id, and the blockout
    builds under `kairo-blockout`. `factory build` never loads an
    anatomy contract, so this is fine for a body blockout -- and it
    means nothing may try to motion-certify the blockout itself."""
    assert _load(ANATOMY)["avatar_id"] == "kairo"
    assert blockout["avatar"]["id"] == "kairo-blockout"
    assert not (REPO_ROOT / "contracts" / "anatomy"
                / "kairo-blockout.json").exists()


# --------------------------------------------------------------------
# 4. The two blocked decisions are ABSENT, not defaulted
# --------------------------------------------------------------------

@pytest.mark.parametrize("decision_id", BLOCKED_ON)
def test_the_decision_is_open_and_carries_no_answer(product, decision_id):
    rows = {row["id"]: row for row in product["blocked_decisions"]}
    row = rows[decision_id]
    assert row["status"] == "OPEN"
    assert row["owner"] == "Gary Barrios"
    assert "decision" not in row
    assert "answer" not in row
    assert len(row["why_not_defaulted"]) >= 20


def test_the_tail_fields_gd_k_1_would_set_are_still_null(product):
    """A defaulted zero and an absent number look the same in a table
    and are not the same claim. These stay null until Gary answers."""
    tail = product["tail"]
    assert tail["segment_count"] is None
    assert tail["length_m"] is None
    assert tail["blocked_on"] == ["GD-K-1"]

    chains = {c["chain_id"]: c
              for c in product["rig"]["auxiliary_chains"]}
    assert chains["tail"]["bone_count_pc"] is None
    assert chains["tail"]["bone_count_quest"] is None
    assert chains["tail"]["blocked_on"] == ["GD-K-1"]


def test_the_crown_fields_gd_k_4_would_set_are_still_null(product):
    crown = product["crown"]
    assert crown["asymmetry_ratio"] is None
    assert crown["left_piece"] is None
    assert crown["right_piece"] is None
    assert crown["blocked_on"] == ["GD-K-4"]
    # It is geometry parented to Head, which is why it cannot be
    # adjusted after the head silhouette is authored.
    assert crown["geometry"] is True
    assert crown["excluded_from_stature"] is True


def test_the_blockout_encodes_neither_a_tail_nor_a_crown(blockout):
    """The blockout must not answer either question by accident. It
    carries no tail and no crown at all -- not a zero-length one."""
    raw = BLOCKOUT.read_text(encoding="utf-8").lower()
    for word in ("tail", "crown", "asymmetr", "segment"):
        assert word not in raw, word
    assert blockout["features"] == []
    assert set(blockout["parts"]) == {
        "head", "torso", "arms", "legs", "hands", "feet"}
    # A crown asymmetry cannot hide inside a symmetric head multiplier.
    assert blockout["body"]["head_scale"] == 1.0


def test_the_blockout_references_no_external_asset(blockout):
    """The licensing gate passes trivially only because the spec is
    fully procedural. Asserted rather than assumed: the Kairo
    reference sheets are internal art direction, are NOT cleared for
    commercial use, and must never enter a build."""
    from factory.build import _asset_references

    assert _asset_references(blockout) == []
    raw = BLOCKOUT.read_text(encoding="utf-8")
    assert ".png" not in raw
    assert "assets/reference" not in raw


# --------------------------------------------------------------------
# 5. The readiness doc, bound to the artifacts it describes
# --------------------------------------------------------------------

def test_readiness_doc_names_both_blocked_decisions(readiness):
    for decision_id in BLOCKED_ON:
        assert decision_id in readiness, decision_id
    assert "tail" in readiness.lower()
    assert "crown" in readiness.lower()


def test_readiness_doc_quotes_the_current_spec_digest(readiness):
    """The doc states the digest the build directory will be named
    from. Recomputed here, so editing the spec makes the doc VISIBLY
    stale instead of quietly wrong."""
    digest = hashlib.sha256(BLOCKOUT.read_bytes()).hexdigest()
    assert digest in readiness
    assert digest[:8] in readiness


def test_readiness_doc_names_the_build_command_and_output_root(
        readiness, blockout):
    """The command line and the directory the Lead should look in.
    The output root is derived from the spec's own avatar id and
    config/factory.toml, not typed twice."""
    import tomllib

    assert "factory build specs/kairo/blockout.json" in readiness
    assert "tools/af/runner.py" in readiness

    config = tomllib.loads(
        (REPO_ROOT / "config" / "factory.toml").read_text(
            encoding="utf-8"))
    builds_dir = config["paths"]["builds_dir"]
    assert f"{builds_dir}\\{blockout['avatar']['id']}\\" in readiness
    assert config["blender"]["required_version"] in readiness


def test_readiness_doc_promises_exactly_the_renders_the_builder_makes(
        readiness):
    """The 'what Gary can judge' list is only honest if those files
    really get rendered. Read from the preview module's camera rig."""
    source = PREVIEW.read_text(encoding="utf-8")
    names = set(re.findall(r'"(preview_[a-z]+)"', source))
    assert names == {"preview_front", "preview_side",
                     "preview_threequarter", "preview_close",
                     "preview_pose"}
    for name in names:
        assert f"{name}.png" in readiness, name


def test_readiness_doc_is_explicit_that_no_build_was_run(readiness):
    """This lane held no Blender lease. The doc must not read as a
    build report."""
    assert "NOT BUILT" in readiness
    assert "NOT RUN" in readiness
