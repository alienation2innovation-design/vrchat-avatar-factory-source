# factory/preserve/census.py
"""AST tripwire for vertex-coordinate writers (spec 3.7 item 2).

Not a substring scan: `factory/supervisor/census.py` Finding 7 records
why. Each finding is an AST node whose shape IS a coordinate write.
"""
from __future__ import annotations

import ast
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from factory.fidelity import sealed
from factory.preserve.refusals import refuse

#: path -> the reason it may contain a coordinate write. Three entries,
#: each with a stated reason; the tripwire test pins this dict exactly.
ALLOWLIST: dict[str, str] = {
    "blender_scripts/authoring/preserve/project_after.py":
        "the one candidate coordinate writer (spec 3.7)",
    "blender_scripts/authoring/preserve/probe.py":
        "welds a COPY of the source into the proxy (spec 3.2); never a candidate",
    "blender_scripts/authoring/preserve/remesh.py":
        "creates NEW topology on a throwaway object; every output vertex is "
        "operation-zero projected by project_after before it can be candidate "
        "geometry (spec 3.4)",
}

_OPS_CALLS = {
    ("bpy", "ops", "object", "modifier_apply"): "modifier_apply",
    ("bpy", "ops", "object", "quadriflow_remesh"): "quadriflow_remesh",
    ("bpy", "ops", "object", "shrinkwrap"): "shrinkwrap",
    ("bpy", "ops", "mesh", "vertices_smooth"): "vertices_smooth",
    ("bmesh", "ops", "smooth_vert"): "bmesh_smooth_vert",
    ("bmesh", "ops", "translate"): "bmesh_translate",
    ("bmesh", "ops", "scale"): "bmesh_scale",
    ("bmesh", "ops", "rotate"): "bmesh_rotate",
    ("bmesh", "ops", "transform"): "bmesh_transform",
    ("bmesh", "ops", "remove_doubles"): "bmesh_remove_doubles",
}


@dataclass(frozen=True, slots=True)
class CensusFinding:
    path: str
    line: int
    kind: str
    text: str


@dataclass(frozen=True, slots=True)
class CensusReport:
    scanned: tuple[str, ...]
    findings: tuple[CensusFinding, ...]
    ok: bool
    digest: str


def _chain(node) -> tuple[str, ...]:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr); node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return tuple(reversed(parts))


def _targets(node):
    if isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            yield from _targets(elt)
    else:
        yield node


def _findings_in(rel: str, source: str) -> list[CensusFinding]:
    tree = ast.parse(source)
    lines = source.splitlines()
    out = []

    def add(node, kind):
        out.append(CensusFinding(rel, node.lineno, kind,
                                 lines[node.lineno - 1].strip()))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = (node.targets if isinstance(node, ast.Assign) else [node.target])
            for t in targets:
                for leaf in _targets(t):
                    chain = _chain(leaf)
                    if "co" in chain[1:]:
                        add(node, "co_assignment")
        elif isinstance(node, ast.Call):
            chain = _chain(node.func)
            if chain[-1:] == ("foreach_set",) and node.args and \
                    isinstance(node.args[0], ast.Constant) and node.args[0].value == "co":
                add(node, "foreach_set_co")
            elif chain in _OPS_CALLS:
                add(node, _OPS_CALLS[chain])
            elif len(chain) >= 3 and chain[:3] == ("bpy", "ops", "transform"):
                add(node, "bpy_ops_transform")
    return out


def census_vertex_writers(paths: Iterable[Path], *, repo_root: Path,
                          allowlist: frozenset[str] = frozenset(ALLOWLIST)
                          ) -> CensusReport:
    repo_root = Path(repo_root)
    scanned, findings = [], []
    for p in sorted(Path(x) for x in paths):
        try:
            rel = p.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel = p.as_posix()
        scanned.append(rel)
        if rel in allowlist:
            continue
        findings.extend(_findings_in(rel, p.read_text(encoding="utf-8")))
    body = {"schema": "af-preserve-vertex-writer-census/1", "scanned": scanned,
            "findings": [asdict(f) for f in findings], "allowlist": sorted(allowlist)}
    return CensusReport(tuple(scanned), tuple(findings), not findings,
                        sealed.digest_of(body))


def require_clean(report: CensusReport) -> None:
    if report.ok:
        return
    first = report.findings[0]
    refuse("UNAUTHORISED_VERTEX_WRITER",
           f"{first.path}:{first.line} {first.kind}: {first.text}",
           path=first.path, line=first.line, kind=first.kind,
           total=len(report.findings))
