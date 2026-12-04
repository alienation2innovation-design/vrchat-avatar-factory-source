"""The active project is RESOLVED, never assumed; several projects refuse.

Gary 2026-09-28: "Resolve the active project explicitly. If several projects
are present, do not silently choose one or combine their authority. Remove
hard-coded Lord Z startup defaults."

Every test runs in a private tmp repository carrying the REAL identity
contracts (`conftest.make_authority_repo`) plus fixture PROJECT.json
packages. `synthetic-biped` is SYNTHETIC: its identity contract and package
exist only in the tmp repo and describe no real avatar.
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest

from factory.chronicle import active_project as AP
from tests.unit.chronicle.conftest import make_authority_repo
from tools.af import session_brief as SB

REPO = Path(__file__).resolve().parents[3]
SYNTH = "synthetic-biped"
LZ = "lord-z"


def _write(repo: Path, rel: str, doc) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def add_lord_z_package(repo: Path) -> None:
    _write(repo, f"avatar-projects/{LZ}/PROJECT.json",
           {"schema": "af-avatar-project/1", "product_id": LZ,
            "aliases": ["lord-beeruz", "lord-zyvrax", "lord-z-v1"],
            "sources": [], "targets": [], "writers": {}, "open_defects": []})


def add_synthetic(repo: Path) -> None:
    _write(repo, f"contracts/identity/{SYNTH}.json",
           {"schema": "af-identity-contract/1", "avatar_id": SYNTH,
            "lineage_id": "synthetic-biped-lineage-v1",
            "SYNTHETIC": "test fixture only; describes no real avatar",
            "aliases": {"canonical_slug": SYNTH, "slugs": [SYNTH],
                        "display_names": ["Synthetic Biped"]},
            "core_bones": {"required": ["Hips"]}, "forbidden": {},
            "digits": {"count_per_hand": 4}, "optional_deformation_bones": []})
    _write(repo, f"avatar-projects/{SYNTH}/PROJECT.json",
           {"schema": "af-avatar-project/1", "product_id": SYNTH,
            "aliases": [], "SYNTHETIC": "test fixture only", "sources": [],
            "targets": [], "writers": {}, "open_defects": []})


@pytest.fixture
def bare(tmp_path):
    return make_authority_repo(tmp_path / "repo")


@pytest.fixture
def two(bare):
    add_lord_z_package(bare)
    add_synthetic(bare)
    return bare


NO_ENV: dict = {}


# --- sole / several / none ------------------------------------------------

def test_the_sole_project_resolves_and_says_so(bare):
    add_synthetic(bare)
    got = AP.resolve_active(bare, env=NO_ENV)
    assert got["product"] == SYNTH
    assert got["how"] == AP.HOW_SOLE
    assert got["candidates"] == [SYNTH]


def test_two_projects_refuse_without_choosing_or_merging(two):
    with pytest.raises(AP.ActiveProjectError) as info:
        AP.resolve_active(two, env=NO_ENV)
    assert sorted(info.value.candidates) == sorted([LZ, SYNTH])
    text = str(info.value)
    assert LZ in text and SYNTH in text
    assert "--avatar" in text and AP.ENV_VAR in text


def test_no_project_at_all_refuses(bare):
    with pytest.raises(AP.ActiveProjectError, match="no avatar project"):
        AP.resolve_active(bare, env=NO_ENV)


def test_a_package_in_the_wrong_folder_refuses(bare):
    _write(bare, "avatar-projects/elsewhere/PROJECT.json",
           {"schema": "af-avatar-project/1", "product_id": SYNTH})
    with pytest.raises(AP.ActiveProjectError, match="declares product"):
        AP.resolve_active(bare, env=NO_ENV)


# --- explicit choice wins ---------------------------------------------------

@pytest.mark.parametrize("token,product", [
    (SYNTH, SYNTH), ("Synthetic Biped", SYNTH),
    (LZ, LZ), ("lord-zyvrax", LZ), ("Lord Z", LZ)])
def test_an_explicit_token_resolves_through_identity(two, token, product):
    got = AP.resolve_active(two, explicit=token, env=NO_ENV)
    assert got["product"] == product and got["how"] == AP.HOW_EXPLICIT
    assert sorted(got["candidates"]) == sorted([LZ, SYNTH])


def test_the_environment_variable_chooses(two):
    got = AP.resolve_active(two, env={AP.ENV_VAR: SYNTH})
    assert got["product"] == SYNTH and got["how"] == AP.HOW_ENV


def test_explicit_beats_the_environment(two):
    got = AP.resolve_active(two, explicit=LZ, env={AP.ENV_VAR: SYNTH})
    assert got["product"] == LZ and got["how"] == AP.HOW_EXPLICIT


def test_a_cwd_inside_one_project_chooses_it(two):
    got = AP.resolve_active(two, env=NO_ENV,
                            cwd=two / "avatar-projects" / SYNTH)
    assert got["product"] == SYNTH and got["how"] == AP.HOW_CWD


@pytest.mark.parametrize("token", ["nobody-at-all", "lord-z-full-rebuild-v1"])
def test_an_unknown_or_blocked_explicit_token_refuses(two, token):
    with pytest.raises(AP.ActiveProjectError):
        AP.resolve_active(two, explicit=token, env=NO_ENV)


@pytest.mark.parametrize("token", ["", "   ", None])
def test_an_empty_explicit_token_is_no_choice(two, token):
    with pytest.raises(AP.ActiveProjectError, match="none was chosen"):
        AP.resolve_active(two, explicit=token, env={AP.ENV_VAR: "  "})


# --- the hook ---------------------------------------------------------------

def _run(repo, *argv, env=None):
    out = io.StringIO()
    rc = SB.main(["--repo", str(repo), *argv], env=env or {}, out=out)
    return rc, out.getvalue()


def test_the_hook_refusal_speaks_and_exits_zero(two):
    rc, text = _run(two, "--hook")
    assert rc == 0
    assert "ACTIVE PROJECT NOT RESOLVED" in text
    assert "candidates: " in text and LZ in text and SYNTH in text
    assert "--avatar" in text and AP.ENV_VAR in text
    assert "LESSONS for" not in text, "a refusal loads no product's lessons"


def test_without_hook_a_refusal_exits_one(two):
    rc, _ = _run(two)
    assert rc == 1


@pytest.mark.parametrize("hook,code", [(True, 0), (False, 1)])
def test_an_unknown_avatar_on_the_hook_is_a_spoken_refusal(two, hook, code):
    rc, text = _run(two, *(["--hook"] if hook else []), "--avatar", "nobody-x")
    assert rc == code
    assert "ACTIVE PROJECT NOT RESOLVED" in text and "nobody-x" in text
    assert f"candidates: {LZ}, {SYNTH}" in text


def test_the_hook_briefs_the_chosen_project(two):
    rc, text = _run(two, "--hook", "--avatar", SYNTH)
    assert rc == 0
    assert text.startswith("ACTIVE MISSION:")                                  # the derived active mission is displayed FIRST, before any lessons
    assert f"ACTIVE PROJECT {SYNTH} ({AP.HOW_EXPLICIT}" in text
    assert f"LESSONS for active product {SYNTH}" in text


def test_the_hook_env_choice(two):
    rc, text = _run(two, "--hook", env={AP.ENV_VAR: SYNTH})
    assert rc == 0 and f"ACTIVE PROJECT {SYNTH} ({AP.HOW_ENV}" in text


# --- no hard-coded product ----------------------------------------------------

NEW_MODULES = ("factory/chronicle/active_project.py",
               "factory/chronicle/retrieval.py",
               "tools/af/session_brief.py")


@pytest.mark.parametrize("rel", NEW_MODULES)
def test_no_product_literal_in_the_generic_modules(rel):
    text = (REPO / rel).read_text(encoding="utf-8")
    assert not re.search(r"lord|zyvrax|beeruz", text, re.IGNORECASE), rel


def test_the_session_start_hook_names_no_avatar():
    settings = json.loads((REPO / ".claude/settings.json").read_text(
        encoding="utf-8"))
    commands = [h["command"] for block in settings["hooks"]["SessionStart"]
                for h in block["hooks"]]
    assert commands == [
        'python "$CLAUDE_PROJECT_DIR/tools/af/session_brief.py" --hook']
    assert all("--avatar" not in c for c in commands)
