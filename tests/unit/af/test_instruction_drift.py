"""The agent-facing copies are GENERATED, and this proves they still are.

`AGENTS.md` arrived here as an untracked hand copy of `CLAUDE.md` and was
FIFTY-FOUR LINES SHORT by the time anyone diffed it: the whole "Every
region gets the head's process" section was gone. That is the section
carrying the region-authoring standard, "a numeric anatomy PASS is not a
visual anatomy PASS", and the two-head-lineage warning -- so a session
reading the copy was told the two-layer rule and NOT told the rule that
stops it from calling a scaled bone chain "authoring".

A hand copy does not announce which half of the policy it dropped. These
tests make the drift loud instead.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tools.af import agent_instructions as AI

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_every_derived_copy_matches_the_canonical_source():
    stale = AI.check(REPO_ROOT)
    assert not stale, (
        "a derived instruction copy has drifted from CLAUDE.md. Run "
        "`python -m tools.af.agent_instructions --write`.\n\n"
        + "\n".join(row["diff"] for row in stale))


def test_the_transform_carries_no_policy_at_all():
    """Invert it and the canonical bytes come back. Exactly.

    This is the property that makes generation trustworthy: the
    generator is allowed to change WHO is addressed and nothing else. If
    it could add, drop or reword a policy line, it would reintroduce the
    drift it exists to prevent, with a script to blame instead of a
    person.
    """
    canonical = AI.read(REPO_ROOT / AI.CANONICAL)
    for rel, audience in AI.DERIVED.items():
        rendered = AI.render(canonical, audience)
        assert AI.invert(rendered, audience) == canonical, rel


def test_the_substitution_is_anchored_and_would_refuse_a_loose_match():
    """A bare "Claude" -> "Codex" replace would have rewritten
    "its ten stages are Claude's synthesis and are NOT yet
    Gary-approved" into a claim about Codex -- silently changing what
    the region standard says about its own provenance."""
    canonical = AI.read(REPO_ROOT / AI.CANONICAL)
    assert canonical.count("Claude") > canonical.count(AI.AUDIENCE_MARKER), (
        "this test is vacuous unless CLAUDE.md mentions Claude outside "
        "the anchored audience phrase")
    assert canonical.count(AI.AUDIENCE_MARKER) == AI.EXPECTED_MARKER_COUNT


def test_generation_fails_closed_when_the_anchor_moves():
    """A renamed or duplicated anchor must REFUSE, never guess."""
    with pytest.raises(AI.DriftError):
        AI.render("a source that never names its reader", "Codex")
    with pytest.raises(AI.DriftError):
        AI.render(AI.AUDIENCE_MARKER + "\n" + AI.AUDIENCE_MARKER, "Codex")


def test_the_derived_copy_says_it_is_derived():
    """Someone will open AGENTS.md to edit it. It must say not to."""
    for rel in AI.DERIVED:
        text = AI.read(REPO_ROOT / rel)
        assert text.startswith(AI.BANNER)
        assert "DO NOT EDIT" in AI.BANNER
        assert AI.CANONICAL in AI.BANNER


def test_the_section_that_went_missing_is_present_in_every_copy():
    """The specific loss, pinned by name.

    Generation makes this structurally impossible, and it is still worth
    naming the thing that was actually lost -- a future refactor that
    "simplifies" the generator has to walk past this line.
    """
    for rel in AI.DERIVED:
        text = AI.read(REPO_ROOT / rel)
        assert "Every region gets the head's process" in text
        assert "A numeric anatomy PASS is not a visual anatomy PASS" in text
        assert "TWO HEAD LINEAGES EXIST AND MUST NOT BE MERGED" in text


def test_the_two_layer_rule_names_the_right_reader_in_each_copy():
    for rel, audience in AI.DERIVED.items():
        text = AI.read(REPO_ROOT / rel)
        assert AI.AUDIENCE_TEMPLATE.format(audience=audience) in text
        assert AI.AUDIENCE_MARKER not in text


# ---------------------------------------------------------------------
# the role definitions -- the same trap, one directory over
# ---------------------------------------------------------------------
#
# MEASURED BEFORE GENERATING THEM: the four `.codex/agents/*.toml` hand
# copies were FAITHFUL to `.claude/agents/*.md` on the day this was
# written -- name, description and body identical in all four. That is
# the point, not a reprieve. They agreed today and nothing in the
# repository would have said so on the day one of them stopped, and
# these files carry the hard limits: "you NEVER make Gary's aesthetic
# decisions", "canonical_write is always false", "never bypass the
# promotion gates". A copy that quietly loses a bullet loses a rule.

import tomllib


def test_every_canonical_role_has_a_derived_copy():
    pairs = AI.role_pairs(REPO_ROOT)
    assert pairs, "no canonical role definitions were found at all"
    for source, derived, _stem in pairs:
        assert derived.is_file(), f"{source.name} has no derived copy"


def test_each_derived_role_is_valid_toml_and_faithful():
    """Parsed back with a TOML reader, not compared as text.

    The question an agent runtime asks is what the FILE MEANS, so that
    is what is checked: load it the way the runtime will and compare the
    values against the canonical markdown.
    """
    for source, derived, _stem in AI.role_pairs(REPO_ROOT):
        role = AI.parse_role(AI.read(source))
        loaded = tomllib.loads(derived.read_bytes().decode("utf-8"))
        assert loaded["name"] == role["name"], derived.name
        assert loaded["description"] == role["description"], derived.name
        assert loaded["developer_instructions"].strip("\n") == role["body"], (
            derived.name)


def test_a_role_body_is_emitted_so_a_windows_path_survives():
    r"""`C:\Projects\vrchat-avatar-factory` appears in the cwd-demotion
    rule. In a TOML BASIC string `\P` is an invalid escape, so the body
    goes out as a LITERAL string, which processes nothing."""
    body = r"NEVER cd outside C:\Projects\vrchat-avatar-factory"
    emitted = AI._toml_literal(body)
    assert emitted.startswith(AI.LITERAL)
    loaded = tomllib.loads(f"x = {emitted}")
    assert loaded["x"].strip("\n") == body


def test_a_role_body_containing_the_delimiter_is_refused_not_escaped():
    with pytest.raises(AI.DriftError):
        AI._toml_literal("a body containing " + AI.LITERAL + " itself")


def test_the_description_keeps_its_real_characters():
    """Every role description carries an em dash. `json.dumps` would
    have written it as an escape sequence, and a generated file that
    turns readable prose into `\u2014` invites a hand "cleanup" -- which
    is the drift this module exists to end."""
    assert AI._toml_basic("an em\u2014dash") == '"an em\u2014dash"'
    assert AI._toml_basic('a "quote"') == r'"a \"quote\""'
    one, two = chr(92), chr(92) * 2
    assert AI._toml_basic(f"back{one}slash") == f'"back{two}slash"'
    assert AI._toml_basic("line\nbreak") == r'"line\nbreak"'


def test_the_hard_limits_are_present_in_every_derived_role():
    """Named, because these are the bullets a lossy copy drops."""
    required = {
        "avatar-lead": "you prepare the review pack and stop at the gate",
        "candidate-worker": "canonical_write",
        "qa-auditor": "cannot promote",
        "render-review": "Cannot alter geometry",
    }
    for _source, derived, stem in AI.role_pairs(REPO_ROOT):
        text = derived.read_bytes().decode("utf-8")
        needle = required.get(stem)
        if needle is None:
            continue
        assert needle in text, f"{stem} lost {needle!r}"


# ---------------------------------------------------------------------
# the third family: .cursor/rules (P3 of the 2026-10-21 integrity audit)
# ---------------------------------------------------------------------

def test_every_cursor_rule_is_listed_in_the_surface_manifest():
    assert AI.surface_findings(REPO_ROOT) == []


def test_an_unlisted_cursor_rule_is_reported(tmp_path):
    import shutil
    (tmp_path / "contracts" / "pipeline").mkdir(parents=True)
    shutil.copy(REPO_ROOT / AI.SURFACES_MANIFEST, tmp_path / AI.SURFACES_MANIFEST)
    rules = tmp_path / ".cursor" / "rules"
    rules.mkdir(parents=True)
    (rules / "hand-written-stray.mdc").write_text("---\nalwaysApply: true\n---\nstray\n", encoding="utf-8")
    found = AI.surface_findings(tmp_path)
    assert any("hand-written-stray.mdc" in f for f in found), found


def test_a_hand_owned_rule_that_loses_its_clause_is_reported(tmp_path):
    import shutil
    (tmp_path / "contracts" / "pipeline").mkdir(parents=True)
    shutil.copy(REPO_ROOT / AI.SURFACES_MANIFEST, tmp_path / AI.SURFACES_MANIFEST)
    rules = tmp_path / ".cursor" / "rules"
    rules.mkdir(parents=True)
    (rules / "guidance-only-claude-lead.mdc").write_text("---\nalwaysApply: true\n---\nCodex may edit anything.\n", encoding="utf-8")
    assert AI.surface_findings(tmp_path)


def test_the_meshy_rule_carries_the_supersession_that_the_old_paraphrase_dropped():
    """The hand paraphrase told Cursor to build EVERY visible component from the Meshy model after CLAUDE.md superseded that for separate garments."""
    text = AI.read(REPO_ROOT / ".cursor" / "rules" / "meshy-3d-source-of-truth.mdc")
    assert "SUPERSEDED FOR SEPARATE GARMENTS" in text


def test_a_cursor_rule_whose_section_vanished_is_refused():
    with pytest.raises(AI.DriftError):
        AI.extract_section("# only a title\n", "No such section")
