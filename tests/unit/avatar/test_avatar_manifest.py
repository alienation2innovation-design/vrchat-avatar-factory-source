"""The build manifest is the whole interface. It refuses, loudly."""
import json
from pathlib import Path

import pytest

from factory.avatar import manifest as manifest_mod

REPO = Path(__file__).resolve().parents[3]

# The shipped manifest cites paths under builds/, which is gitignored and
# absent from every worktree git creates. See the note in
# tests/unit/motion/test_certify_verbs.py for the full argument.
_live_only = pytest.mark.skipif(
    not ((REPO / "builds" / "_work").is_dir()
         and (REPO / "builds" / "_unity").is_dir()),
    reason="builds/_work and builds/_unity are gitignored and absent from "
           "this checkout; loading the shipped manifest is a live "
           "integration check, not a unit test")


def write(tmp_path, data, name="lord-zyvrax.json"):
    """A manifest on disk, in a fake repo that has the real schema."""
    (tmp_path / "schema").mkdir(exist_ok=True)
    (tmp_path / "schema" / manifest_mod.SCHEMA_FILE).write_bytes(
        (REPO / "schema" / manifest_mod.SCHEMA_FILE).read_bytes())
    (tmp_path / "manifests").mkdir(exist_ok=True)
    path = tmp_path / "manifests" / name
    path.write_text(json.dumps(data), encoding="utf-8")
    # A Unity project shaped enough to satisfy the structural check.
    (tmp_path / "builds/_unity/p/Assets").mkdir(parents=True,
                                                exist_ok=True)
    return path


def good(**over):
    data = {
        "manifest_version": "0.1.0",
        "avatar": {"id": "lord-zyvrax", "name": "Lord Zyvrax"},
        "unity": {"project": "builds/_unity/p"},
    }
    data.update(over)
    return data


@pytest.mark.live_evidence
@_live_only
def test_the_shipped_beeruz_manifest_is_valid():
    """The first production implementation must actually load."""
    path = manifest_mod.manifest_path(REPO, "lord-zyvrax")
    data = manifest_mod.load(path, REPO)
    assert data["avatar"]["id"] == "lord-zyvrax"
    assert data["manifest_version"] == manifest_mod.SCHEMA_VERSION


def test_a_good_manifest_loads(tmp_path):
    path = write(tmp_path, good())
    assert manifest_mod.load(path, tmp_path)["avatar"]["name"] \
        == "Lord Zyvrax"


def test_the_id_must_match_the_filename(tmp_path):
    """One avatar, one manifest, one name."""
    path = write(tmp_path, good(avatar={"id": "someone-else",
                                        "name": "X"}))
    with pytest.raises(manifest_mod.ManifestError) as exc:
        manifest_mod.load(path, tmp_path)
    assert any("does not match the filename" in p
               for p in exc.value.problems)


def test_an_unknown_key_is_refused_not_ignored(tmp_path):
    """A dropped instruction is worse than a rejected one: the
    operator would believe it had been honoured."""
    data = good()
    data["descriptor"] = {"view_positon": [0, 1.2, 0]}   # typo
    path = write(tmp_path, data)
    with pytest.raises(manifest_mod.ManifestError) as exc:
        manifest_mod.load(path, tmp_path)
    assert any("view_positon" in p or "Additional properties" in p
               for p in exc.value.problems)


def test_a_declared_source_asset_must_exist(tmp_path):
    """Otherwise the build fails forty minutes in."""
    data = good()
    data["source_assets"] = {"fbx": "nope/missing.fbx"}
    path = write(tmp_path, data)
    with pytest.raises(manifest_mod.ManifestError) as exc:
        manifest_mod.load(path, tmp_path)
    assert any("source_assets.fbx does not exist" in p
               for p in exc.value.problems)


def test_the_project_must_actually_be_a_unity_project(tmp_path):
    path = write(tmp_path, good(unity={"project": "builds/_unity/nope"}))
    with pytest.raises(manifest_mod.ManifestError) as exc:
        manifest_mod.load(path, tmp_path)
    assert any("no Assets/" in p for p in exc.value.problems)


def test_every_problem_is_reported_at_once(tmp_path):
    """Not one per run -- that is four round trips to fix one file."""
    data = good(avatar={"id": "wrong-name", "name": "X"})
    data["source_assets"] = {"fbx": "nope.fbx"}
    path = write(tmp_path, data)
    with pytest.raises(manifest_mod.ManifestError) as exc:
        manifest_mod.load(path, tmp_path)
    assert len(exc.value.problems) >= 2


def test_a_wrong_version_is_refused(tmp_path):
    path = write(tmp_path, good(manifest_version="0.2.0"))
    with pytest.raises(manifest_mod.ManifestError):
        manifest_mod.load(path, tmp_path)


def test_broken_json_says_so(tmp_path):
    (tmp_path / "manifests").mkdir()
    path = tmp_path / "manifests" / "lord-zyvrax.json"
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(manifest_mod.ManifestError) as exc:
        manifest_mod.load(path, tmp_path)
    assert any("not valid JSON" in p for p in exc.value.problems)


def _strip_cs_comments(text: str) -> str:
    """Remove // and /* */ comments, leaving code and literals."""
    out = []
    i = 0
    in_line = in_block = in_string = False
    while i < len(text):
        two = text[i:i + 2]
        if in_line:
            if text[i] == "\n":
                in_line = False
                out.append("\n")
        elif in_block:
            if two == "*/":
                in_block = False
                i += 1
        elif in_string:
            out.append(text[i])
            if text[i] == "\\":
                i += 1
                if i < len(text):
                    out.append(text[i])
            elif text[i] == '"':
                in_string = False
        elif two == "//":
            in_line = True
            i += 1
        elif two == "/*":
            in_block = True
            i += 1
        else:
            if text[i] == '"':
                in_string = True
            out.append(text[i])
        i += 1
    return "".join(out)


def test_nothing_avatar_specific_is_hardcoded_in_the_bridge():
    """Lord Zyvrax is the first implementation, not a special case.

    An Editor script that knows the avatar's name is an Editor script
    that has to be edited for the second avatar.

    This walks the AST for OPERATIVE string literals rather than
    grepping the file, because a substring scan of this package finds
    the prose explaining the very principle it is checking -- a test
    that trips over its own docstring proves nothing.
    """
    import ast

    for source in (REPO / "unity" / "bridge").glob("*.cs"):
        # Comments are stripped first. These files quote Unity's own
        # error messages as measured evidence, and one of those names
        # the rig -- prose about why a rule exists is not a breach of
        # the rule. What must stay clean is the CODE, string literals
        # included: that is where a hardcoded avatar would do harm.
        code = _strip_cs_comments(source.read_text(encoding="utf-8"))
        assert "beeruz" not in code.lower(), source

    for source in (REPO / "factory" / "avatar").glob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef,
                                 ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node, clean=False)
                if doc is not None:
                    docstrings.add(doc)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant):
                continue
            if not isinstance(node.value, str):
                continue
            if node.value in docstrings:
                continue
            assert "beeruz" not in node.value.lower(), (
                f"{source}:{node.lineno} hardcodes an avatar")


# --------------------------------------------------------------------
# rig.humanoid_reference: opt-in, default modelled, refused when it
# cannot be computed
# --------------------------------------------------------------------

def _rig(mode=None, digits=("Index", "Middle", "Ring", "Little")):
    slots = ["Hips", "Spine", "Chest", "Neck", "Head"]
    for side in ("Left", "Right"):
        slots += [side + s for s in ("Shoulder", "UpperArm", "LowerArm", "Hand",
                                     "UpperLeg", "LowerLeg", "Foot")]
        slots += [side + d + "Proximal" for d in digits]
    rig = {"animation_type": "Humanoid",
           "human_bones": [{"human": s, "bone": s} for s in slots]}
    if mode is not None:
        rig["humanoid_reference"] = mode
    return rig


def test_humanoid_reference_is_optional_and_absent_means_modelled(tmp_path):
    from factory.avatar import humanoid_reference
    data = manifest_mod.load(write(tmp_path, good(rig=_rig())), tmp_path)
    assert "humanoid_reference" not in data["rig"]
    assert humanoid_reference.declared_mode(data) == "modelled"


def test_computed_tpose_loads_with_the_bones_it_needs(tmp_path):
    data = manifest_mod.load(write(tmp_path, good(rig=_rig("computed_tpose"))), tmp_path)
    assert data["rig"]["humanoid_reference"] == "computed_tpose"


def test_an_unknown_reference_mode_is_refused_by_the_schema(tmp_path):
    with pytest.raises(manifest_mod.ManifestError) as err:
        manifest_mod.load(write(tmp_path, good(rig=_rig("enforce_tpose"))), tmp_path)
    assert any("humanoid_reference" in p for p in err.value.problems)


def test_computed_tpose_without_a_palm_row_is_refused_before_unity(tmp_path):
    with pytest.raises(manifest_mod.ManifestError) as err:
        manifest_mod.load(write(tmp_path, good(rig=_rig("computed_tpose",
                                                           digits=("Index",)))),
                          tmp_path)
    problems = [p for p in err.value.problems if "computed_tpose" in p]
    assert len(problems) == 2 and all("Proximal" in p for p in problems)
    # the same manifest without the opt-in is fine: no rule applies
    manifest_mod.load(write(tmp_path, good(rig=_rig(digits=("Index",)))), tmp_path)


def test_a_manifest_path_resolves_beneath_the_canonical_builds_root(tmp_path, monkeypatch):
    """CLAUDE.md "Runtime builds checkout ownership": a linked worktree must resolve a repo-relative `builds/...`
    manifest path beneath the canonical checkout's single runtime builds tree, never beneath a worktree-local
    `builds/`. Found 2026-11-03: finish-status refused the product manifest from a worktree with every
    `builds/` source "does not exist" although all were present under the canonical root."""
    from factory.avatar import manifest as M
    canonical = tmp_path / "canonical"; worktree = tmp_path / "canonical" / "worktrees" / "wt"
    (canonical / "builds" / "_work").mkdir(parents=True); (worktree / "builds").mkdir(parents=True)
    (canonical / "builds" / "_work" / "a.blend").write_bytes(b"x")
    monkeypatch.setattr("factory.supervisor.lease.canonical_root", lambda repo_root: canonical)
    assert M.resolve_path(worktree, "builds/_work/a.blend") == canonical / "builds" / "_work" / "a.blend"
    assert M.resolve_path(worktree, "manifests/x.json") == worktree / "manifests" / "x.json"
    assert M.resolve_path(worktree, str(tmp_path / "abs.blend")) == tmp_path / "abs.blend"
