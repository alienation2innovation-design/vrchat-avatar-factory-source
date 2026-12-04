"""Source-derived census of the production routes that decide rights.

WHY NOT A KEYWORD SCAN. The first design here swept the production tree
for the words a decision is made from -- `status`, `outcome`, `current`,
`completion` and the rest. It found 3,117 hits across 315 files. A
hand-classified table that size is not a census: nobody maintains it,
every unrelated edit trips it, and it replaces "a list of what somebody
remembered" with something worse, a list nobody reads.

So the census targets the property that actually closes the bypass
class, and it is checkable rather than remembered:

  1. Every production call to `validate_evidence_binding` supplies
     `repo_root`. Without it the evidence class is UNCLASSIFIED, every
     right is withheld, and -- more quietly -- the durable record loses
     the reason the lane was held. A new call site that forgets it is
     the exact shape of the next bypass.

  2. Every production read of a rights ATTRIBUTE off a Disposition is
     declared. Reading `.adoptable` instead of calling `assert_adoptable`
     skips the class check and the message that names the quarantine.
     The field is fail-closed, so this is not a hole today; it is
     declared so that it cannot become one silently.

  3. Every production module that reads a lane `result.json` is
     declared, with what it does with it. A module that reads a lane's
     own report and derives anything from it is the population this
     whole repair is about.

Each rule fails on an UNDECLARED addition, which is the only way a
census stays true: it has to notice what nobody told it about.
"""
from __future__ import annotations

import ast
from collections import namedtuple
from pathlib import Path

#: Where production code lives. Tests are excluded deliberately: a test
#: that constructs a Disposition and reads its fields is doing exactly
#: what it should.
ROOTS = ("tools", "factory", "blender_scripts")
SKIP_PARTS = ("__pycache__", "vendor", "libs", ".venv", "site-packages")

#: The four rights a Disposition carries.
RIGHTS = ("adoptable", "current", "integration_ready", "closes_dependency")

#: The gates that check the evidence class before the right.
GATES = ("assert_adoptable", "assert_can_be_current",
         "assert_integration_ready", "assert_can_close_dependency")

CLASSES = ("ENFORCED", "LEGACY_CUTOFF_PRESENTATION", "EVIDENCE_ONLY",
           "NOT_A_DECISION")

ValidateCall = namedtuple("ValidateCall", "path line has_repo_root")
RightsRead = namedtuple("RightsRead", "path line attribute")


def _production_files(repo_root) -> list[Path]:
    root = Path(repo_root)
    found = []
    for top in ROOTS:
        base = root / top
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = str(path.relative_to(root)).replace("\\", "/")
            if any(part in rel for part in SKIP_PARTS):
                continue
            found.append(path)
    return found


def _relpath(repo_root, path: Path) -> str:
    return str(path.relative_to(Path(repo_root))).replace("\\", "/")


def _parse(path: Path):
    try:
        return ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return None


def validate_calls(repo_root) -> list[ValidateCall]:
    """Every production call to `validate_evidence_binding`."""
    out = []
    for path in _production_files(repo_root):
        tree = _parse(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = (func.attr if isinstance(func, ast.Attribute)
                    else getattr(func, "id", None))
            if name != "validate_evidence_binding":
                continue
            out.append(ValidateCall(
                _relpath(repo_root, path), node.lineno,
                any(kw.arg == "repo_root" for kw in node.keywords)))
    return sorted(out)


def _imports_collectability(tree) -> bool:
    """Does this module deal in Dispositions at all?

    Scoping the rights-attribute rule to these modules keeps it honest.
    `.current` is a common attribute name -- `factory/avatar/certify.py`
    uses it for the current package pointer, which has nothing to do
    with a lane's rights -- and a census that flagged those would be
    noise wearing a census's clothes.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if "collectability" in node.module:
                return True
            if any("collectability" in (a.name or "") for a in node.names):
                return True
        elif isinstance(node, ast.Import):
            if any("collectability" in (a.name or "") for a in node.names):
                return True
    return False


def rights_reads(repo_root) -> list[RightsRead]:
    """Rights attributes read directly, in modules that hold Dispositions."""
    out = []
    for path in _production_files(repo_root):
        tree = _parse(path)
        if tree is None or not _imports_collectability(tree):
            continue
        rel = _relpath(repo_root, path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in RIGHTS:
                out.append(RightsRead(rel, node.lineno, node.attr))
    return sorted(out)


def result_readers(repo_root) -> list[str]:
    """Production modules that read a lane's own report."""
    out = []
    for path in _production_files(repo_root):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "result.json" in text or "RESULT_BASENAME" in text:
            out.append(_relpath(repo_root, path))
    return sorted(set(out))
