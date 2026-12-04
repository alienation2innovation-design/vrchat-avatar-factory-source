"""The audits: no Blender, no vendor name, no broken board, no edits abroad.

Everything here is PARSED, never grepped. This package's docstrings
discuss `bpy`, `blender_scripts` and
`rc1g_challenger_render.build_boards` at length — that discussion is the
point of the discipline — and a textual count would report the warning
as the offence.

ONE DELIBERATE DIFFERENCE FROM `tests/unit/visualqa/test_discipline.py`

That file walks every `ast.Import` node anywhere in the tree, which is
right for a package that never touches `blender_scripts` at all. This
package DOES, and must: `cameras.py` reuses `board_render.VIEW_RECIPE`,
`anatomy_direction` and `lock_bound_mm` rather than retyping a camera
recipe that already exists and is already verified against the committed
Z2-R frames.

What matters is that the import is not at MODULE level, because
`factory` has to stay importable without `blender_scripts` on the path —
`factory.avatar.limbadapters` and `deformharness.row_comparability` both
carry the same in-function import for the same reason. So the audit
below distinguishes the two positions instead of banning the name, and
then PROVES the property the position exists for, by importing the whole
package with `blender_scripts` removed from `sys.modules` and from the
path.
"""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[3] / "factory" / "packet"
FACTORY = PACKAGE.parent
REPO = FACTORY.parent


def _sources() -> list[Path]:
    return sorted(p for p in PACKAGE.rglob("*.py")
                  if "__pycache__" not in p.parts)


def _trees():
    for path in _sources():
        yield path, ast.parse(path.read_text(encoding="utf-8"),
                              filename=str(path))


def _module_level_imports(tree) -> set[str]:
    """Only the imports at the top of the file. A nested one is a
    deliberate deferral and is audited separately."""
    found = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and \
                node.level == 0:
            found.add(node.module.split(".")[0])
    return found


def _all_imports(tree) -> set[str]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and \
                node.level == 0:
            found.add(node.module.split(".")[0])
    return found


def _called_names(tree) -> set[str]:
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            found.add(func.id)
        elif isinstance(func, ast.Attribute):
            found.add(func.attr)
    return found


def test_the_package_has_sources_to_audit():
    """An audit over an empty set passes vacuously."""
    assert len(_sources()) >= 6


def test_nothing_imports_bpy():
    """z11-hand-shell holds the capacity-1 Blender lease and is the
    canonical writer for this wave. This package is host-side."""
    offenders = [str(p.relative_to(REPO)) for p, tree in _trees()
                 if {"bpy", "bmesh", "mathutils"} & _all_imports(tree)]
    assert offenders == [], offenders


def test_no_blender_operator_is_ever_called():
    forbidden = {"save_mainfile", "save_as_mainfile", "save_homefile",
                 "open_mainfile", "read_homefile"}
    offenders = []
    for path, tree in _trees():
        hit = forbidden & _called_names(tree)
        if hit:
            offenders.append((str(path.relative_to(REPO)), sorted(hit)))
    assert offenders == [], offenders


def test_blender_scripts_is_never_imported_at_module_level():
    offenders = [str(p.relative_to(REPO)) for p, tree in _trees()
                 if "blender_scripts" in _module_level_imports(tree)]
    assert offenders == [], offenders


def test_exactly_one_module_defers_a_blender_scripts_import():
    """Naming the single site, so a second one has to be argued for
    rather than appearing."""
    deferring = sorted(p.name for p, tree in _trees()
                       if "blender_scripts" in _all_imports(tree))
    assert deferring == ["cameras.py"]


def test_the_package_imports_with_blender_scripts_unavailable():
    """The property the deferral exists for, PROVEN rather than asserted:
    a subprocess with the repository root removed from `sys.path` cannot
    see `blender_scripts`, and `factory.packet` still imports."""
    script = (
        "import sys, pathlib\n"
        f"root = {str(REPO)!r}\n"
        "sys.path = [p for p in sys.path if pathlib.Path(p).resolve() "
        "!= pathlib.Path(root).resolve()]\n"
        f"sys.path.insert(0, {str(FACTORY.parent / 'factory')!r})\n"
        "sys.modules['blender_scripts'] = None\n"
        "sys.path.insert(0, root)\n"
        "import factory.packet, factory.packet.contracts\n"
        "import factory.packet.cameras, factory.packet.routing\n"
        "import factory.packet.driver, factory.packet.dryrun\n"
        "print('IMPORTED_WITHOUT_BLENDER_SCRIPTS')\n"
    )
    result = subprocess.run([sys.executable, "-c", script],
                            capture_output=True, text=True, cwd=str(REPO))
    assert result.returncode == 0, result.stderr
    assert "IMPORTED_WITHOUT_BLENDER_SCRIPTS" in result.stdout


def test_the_broken_challenger_board_is_never_imported_or_called():
    """`rc1g_challenger_render.build_boards` joins `out.parent.parent`
    against `out.parent`, so the board is written and then the manifest
    indexing it raises. The docstrings name it deliberately; the AST
    proves nothing calls it."""
    offenders = []
    for path, tree in _trees():
        if "rc1g_challenger_render" in _all_imports(tree):
            offenders.append(f"{path.name}: import")
        if "build_boards" in _called_names(tree):
            offenders.append(f"{path.name}: call to build_boards")
    assert offenders == [], offenders
    text = (PACKAGE / "dryrun.py").read_text(encoding="utf-8")
    assert "rc1g_challenger_render" in text


def test_no_module_names_the_generation_vendor():
    """`tests/unit/generation_meshy/test_discipline.py` enforces provider
    neutrality over every `factory/**/*.py`. The approved master's
    directory name carries the vendor, which is why every path this
    package touches is resolved through `visualqa/data/legs.json` and the
    source lock instead of being written down."""
    offenders = [str(p.relative_to(REPO)) for p in _sources()
                 if "meshy" in p.read_text(encoding="utf-8").lower()]
    assert offenders == [], offenders


def test_no_third_party_dependency_at_all():
    """This package composes through `factory.visualqa.boards`, which
    owns the only numpy in the chain. Adding a second image library here
    would produce boards nobody could compare with the first."""
    allowed = {"__future__", "argparse", "ast", "dataclasses", "datetime",
               "enum", "hashlib", "json", "math", "pathlib", "sys",
               "factory", "blender_scripts"}
    offenders = []
    for path, tree in _trees():
        extra = _all_imports(tree) - allowed
        if extra:
            offenders.append((path.name, sorted(extra)))
    assert offenders == [], offenders


#: What `z14-packet-driver` was allowed to edit.
LANE_OWNED = ("builds/_agents/z14-packet-driver/",
              "docs/r14/ZYVRAX-PACKET-DRIVER.md",
              "factory/packet/",
              "tests/unit/packet/")

#: `z14-packet-driver`'s OWN commit, as it landed on the integration
#: branch — not its base, and not "everything since its base".
#:
#: This test previously held the lane's BASE sha
#: (`19da9df4548f5a2e495e9d8f336c8a3c8e245b13`) and ran
#: `git diff --name-only <base>`, which compares that base against the
#: CURRENT WORKING TREE. That is unbounded on one side, so every commit
#: any other lane made afterwards joined the diff and was reported as a
#: stray. Measured at `a0c7ea2`: the bounded form below sees 15 paths;
#: the unbounded form saw 122, of which 107 belonged to other lanes.
#: The test was therefore red for every commit in the campaign, by
#: construction, and `z14-body-camera` had to attribute it by name as a
#: failure it did not cause — which is exactly the noise a real
#: regression hides in.
#:
#: The property is worth keeping. It just has to be asked about the
#: right diff: ONE commit against its own parent.
LANE_COMMIT = "be46b176caea0b6faa7900d483b03828450ab32d"


def _changed_paths(commit: str, repo: Path) -> list[str] | None:
    """The paths ONE commit changed, against its own first parent.

    BOUNDED ON BOTH SIDES. Returns None when git cannot answer, so the
    caller can say why rather than reporting an empty diff as a pass.
    """
    result = subprocess.run(
        ["git", "diff", "--name-only", f"{commit}^", commit],
        capture_output=True, text=True, cwd=str(repo))
    if result.returncode != 0:
        return None
    return [line for line in result.stdout.splitlines() if line.strip()]


def _strays(changed, owned) -> list[str]:
    return sorted(c for c in changed
                  if not any(c.startswith(o) for o in owned))


def test_this_lane_edited_nothing_it_does_not_own():
    """`factory/visualqa/`, `blender_scripts/authoring/motion/
    board_render.py` and `factory/motion/deformharness.py` are all owned
    elsewhere and are all consumed here. Asserted against git rather
    than against intent."""
    changed = _changed_paths(LANE_COMMIT, REPO)
    if changed is None:                              # pragma: no cover
        pytest.skip(
            f"git cannot resolve {LANE_COMMIT[:8]}^..{LANE_COMMIT[:8]} in "
            f"{REPO} — a shallow clone or a checkout that does not carry "
            "this lane's commit. The property is UNMEASURED here, not "
            "satisfied.")

    # NOT VACUOUS. An audit over an empty diff passes for nothing, and
    # a wrong sha would produce exactly that.
    assert len(changed) == 15, changed
    assert "factory/packet/driver.py" in changed
    assert "docs/r14/ZYVRAX-PACKET-DRIVER.md" in changed

    assert _strays(changed, LANE_OWNED) == []


def test_the_ownership_audit_goes_red_on_a_path_outside_owned_paths(tmp_path):
    """NEGATIVE CONTROL. The test above passes, which is exactly when an
    ownership audit is worth nothing.

    So build a real git repository, make a real commit that touches one
    owned path and one path this lane never owned, and drive the SAME
    two functions over it. If the rewrite had bounded itself into
    uselessness, this is where it would show.
    """
    repo = tmp_path / "negative-control"
    repo.mkdir()
    ident = ["-c", "user.name=af", "-c", "user.email=af@example.invalid"]

    def git(*args, check=True):
        r = subprocess.run(["git", *ident, *args], capture_output=True,
                           text=True, cwd=str(repo))
        if check:
            assert r.returncode == 0, r.stderr
        return r

    git("init", "-q", "-b", "main")

    # a parent commit, so the commit under audit has a `^` to diff against
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8", newline="\n")
    git("add", "-A")
    git("commit", "-q", "-m", "seed")

    owned_file = repo / "factory" / "packet" / "driver.py"
    owned_file.parent.mkdir(parents=True)
    owned_file.write_text("# owned\n", encoding="utf-8", newline="\n")

    stray_file = repo / "factory" / "visualqa" / "cameraplan.py"
    stray_file.parent.mkdir(parents=True)
    stray_file.write_text("# NOT this lane's\n", encoding="utf-8",
                          newline="\n")

    git("add", "-A")
    git("commit", "-q", "-m", "one owned edit and one stray")
    head = git("rev-parse", "HEAD").stdout.strip()

    changed = _changed_paths(head, repo)
    assert changed is not None
    assert sorted(changed) == ["factory/packet/driver.py",
                               "factory/visualqa/cameraplan.py"]

    # THE POINT: the audit still catches it, and names it.
    assert _strays(changed, LANE_OWNED) == ["factory/visualqa/cameraplan.py"]


def test_the_audit_is_bounded_and_does_not_redden_with_later_commits(tmp_path):
    """The DEFECT itself, reproduced and then shown fixed.

    The old form compared a base sha against the working tree, so a
    commit made by somebody else afterwards entered the diff. Here that
    later commit is made explicitly: the unbounded form sees it, the
    bounded form does not.
    """
    repo = tmp_path / "boundedness"
    repo.mkdir()
    ident = ["-c", "user.name=af", "-c", "user.email=af@example.invalid"]

    def git(*args):
        r = subprocess.run(["git", *ident, *args], capture_output=True,
                           text=True, cwd=str(repo))
        assert r.returncode == 0, r.stderr
        return r

    git("init", "-q", "-b", "main")
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8", newline="\n")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD").stdout.strip()

    lane = repo / "factory" / "packet" / "driver.py"
    lane.parent.mkdir(parents=True)
    lane.write_text("# the lane's own work\n", encoding="utf-8", newline="\n")
    git("add", "-A")
    git("commit", "-q", "-m", "the lane's own commit")
    lane_commit = git("rev-parse", "HEAD").stdout.strip()

    # somebody else's later commit, touching a path the lane never owned
    other = repo / "blender_scripts" / "authoring" / "motion" / "x.py"
    other.parent.mkdir(parents=True)
    other.write_text("# another lane, later\n", encoding="utf-8",
                     newline="\n")
    git("add", "-A")
    git("commit", "-q", "-m", "a later commit by another lane")

    # the OLD form: base vs the working tree
    unbounded = subprocess.run(
        ["git", "diff", "--name-only", base], capture_output=True,
        text=True, cwd=str(repo))
    unbounded_paths = [x for x in unbounded.stdout.splitlines() if x.strip()]
    assert _strays(unbounded_paths, LANE_OWNED) == [
        "blender_scripts/authoring/motion/x.py"], unbounded_paths

    # the NEW form: the lane's own commit against its own parent
    bounded = _changed_paths(lane_commit, repo)
    assert bounded == ["factory/packet/driver.py"]
    assert _strays(bounded, LANE_OWNED) == []


def test_the_module_docstrings_state_what_they_never_do():
    """Every module in a package whose product is evidence for a human
    decision has to say, in its own words, that it is not the decision."""
    import factory.packet as pkg

    for name in ("contracts", "cameras", "routing", "driver", "dryrun"):
        module = importlib.import_module(f"factory.packet.{name}")
        assert module.__doc__, name
    assert "Gary is the visual gate" in pkg.__doc__
