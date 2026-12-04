"""The neutrality scan: no generator may be named outside its package.

This lives under ``tests/`` and not under ``factory/`` for a reason
that is not stylistic — the scanner has to *contain* the names it looks
for, so putting it in the tree it scans would make it its own first
violation.

WHAT IT ENFORCES
----------------
No provider name (case-insensitive) appears in any file under
``factory/`` except inside ``factory/generation/providers/``. Generator
settings travel inside ``params["<provider>"]`` and reach the rest of
the factory only as ``generator_params_digest``.

WHY IT IS A REQUIRED OUTPUT AND NOT JUST AN ASSERTION
-----------------------------------------------------
The stack order is expected to change: today's research provider is not
the long-term commercial target, and the licence terms differ enough
that the swap is a matter of when, not if. If that reordering costs
more than registering a different name, this lane failed — so the
evidence that it does not is an artifact, not a green dot.

MAKING IT HARD TO DEFEAT
------------------------
- It scans **every file** under ``factory/``, not just ``*.py``. A name
  hidden in a JSON table or a docstring counts.
- Its own name list is asserted to contain the required names, so
  quietly shortening the list fails.
- Every name is asserted to catch a planted positive control, so a
  pattern that matches nothing fails instead of passing.
- It reports the count of scanned files and bytes, so a regression that
  makes the walk empty is visible in the recorded evidence.

THE ONE NAME THAT IS NOT A BARE SUBSTRING, AND WHY
--------------------------------------------------
Four of the five names are coined words and are matched as plain
substrings. The fifth is also an ordinary English noun, and matching it
bare produces exactly one false positive in frozen code this lane may
not edit::

    factory/rc1g/orbitalsensitivity.py:274
        #: sign stability, which is what actually disqualified Wave E's
        #: figure.

That is a sentence about a measurement, not a coupling to a vendor. So
that name is matched in its **vendor forms** instead — the company
name and its model's product name — which is what a real leak would
look like. The narrowing is recorded in the evidence artifact rather
than being a quiet edit to a name list, because a scan that has been
loosened without saying so is worse than no scan.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[3]
SCAN_ROOT = REPO_ROOT / "factory"
EXEMPT_ROOT = REPO_ROOT / "factory" / "generation" / "providers"

#: Every generator the factory must not know outside a provider
#: package: the current research provider, the commercial target, the
#: near alternatives, and their vendors. Name -> the pattern that finds
#: it, applied case-insensitively.
PROVIDER_PATTERNS: Mapping[str, str] = {
    "hunyuan": r"hunyuan",
    "trellis": r"trellis",
    "sf3d": r"sf3d",
    "tencent": r"tencent",
    # AF-C1. The hosted commercial provider, added when it became the
    # DEFAULT rather than a candidate. A default is precisely the
    # provider whose name is most likely to drift out of its package
    # and into "just this one convenience import" in shared code, so it
    # is scanned exactly as hard as the ones it replaced.
    "meshy": r"meshy",
    # An ordinary English noun on its own; matched in vendor form only.
    # See the module docstring for the false positive that forced this.
    "stability": r"stability[\s._\-]*ai|stable[\s._\-]*fast[\s._\-]*3d",
}

PROVIDER_NAMES: tuple[str, ...] = tuple(PROVIDER_PATTERNS)

#: The names the lane brief lists explicitly. Shortening the mapping
#: above below this fails the test.
REQUIRED_NAMES: frozenset[str] = frozenset(
    {"hunyuan", "trellis", "sf3d", "tencent", "stability", "meshy"})

#: One string per name that a leak would plausibly contain, used as the
#: positive control so a pattern that matches nothing cannot pass.
POSITIVE_CONTROLS: Mapping[str, str] = {
    "hunyuan": "MODEL = 'Hunyuan3D-2mv'",
    "trellis": "MODEL = 'TRELLIS.2'",
    "sf3d": "MODEL = 'SF3D'",
    "tencent": "REPO = 'tencent/some-model'",
    "stability": "VENDOR = 'Stability AI'",
    "meshy": "AI_MODEL = 'meshy-7'",
}

#: A string per name that must NOT match, so a pattern cannot be
#: widened back into a false positive without a test noticing.
NEGATIVE_CONTROLS: Mapping[str, tuple[str, ...]] = {
    "hunyuan": (),
    "trellis": (),
    "sf3d": (),
    "tencent": (),
    "stability": ("#: sign stability, which disqualified the figure.",
                  "numerical stability of the solver"),
    # A coined word: the near-misses that DO occur in mesh code all
    # break the substring on a separator or a different vowel, and are
    # pinned here so a future "let's make the pattern smarter" edit has
    # to explain itself.
    "meshy": ("mesh_yaw = 0.0", "for mesh_y in rows:", "meshes = []",
              "the mesh yields a silhouette"),
}

SKIP_DIR_NAMES = {"__pycache__", ".git", ".pytest_cache"}


@dataclass
class Violation:
    path: str
    line: int
    name: str
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "line": self.line, "name": self.name,
                "excerpt": self.excerpt}


@dataclass
class ScanReport:
    scanned_files: int = 0
    scanned_bytes: int = 0
    unreadable: list[str] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)
    exempt_files: int = 0
    names: tuple[str, ...] = PROVIDER_NAMES

    @property
    def clean(self) -> bool:
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "what": "no generation provider may be named anywhere under "
                    "factory/ except inside factory/generation/providers/",
            "why": "the stack order will change; if that reordering costs "
                   "more than registering a different name, the "
                   "provider-neutral seam failed",
            "scan_root": _rel(SCAN_ROOT),
            "exempt_root": _rel(EXEMPT_ROOT),
            "names_searched": list(self.names),
            "patterns": {name: PROVIDER_PATTERNS[name] for name in self.names
                         if name in PROVIDER_PATTERNS},
            "narrowed_patterns": {
                "stability": {
                    "pattern": PROVIDER_PATTERNS.get("stability"),
                    "reason": "the bare name is also an ordinary English "
                              "noun and matches 'sign stability' in "
                              "factory/rc1g/orbitalsensitivity.py:274, which "
                              "is frozen code this lane may not edit and is "
                              "a statement about a measurement, not a vendor "
                              "coupling. Matched in vendor form instead.",
                    "declared_by": "afgen-provider-core",
                },
            },
            "case_sensitive": False,
            "scanned_files": self.scanned_files,
            "scanned_bytes": self.scanned_bytes,
            "exempt_files": self.exempt_files,
            "unreadable_files": sorted(self.unreadable),
            "violations": [v.to_dict() for v in self.violations],
            "clean": self.clean,
            "approves": "NOTHING.",
        }


def _rel(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _compiled(names: Iterable[str]) -> tuple[tuple[str, re.Pattern], ...]:
    out = []
    for name in names:
        pattern = PROVIDER_PATTERNS.get(name, re.escape(name))
        out.append((name, re.compile(pattern, re.IGNORECASE)))
    return tuple(out)


def scan_text(text: str, names: Iterable[str] = PROVIDER_NAMES,
              *, path: str = "<memory>") -> list[Violation]:
    """Every provider-name hit in *text*, case-insensitively."""
    found: list[Violation] = []
    compiled = _compiled(names)
    for number, line in enumerate(text.splitlines(), start=1):
        for name, pattern in compiled:
            if pattern.search(line):
                found.append(Violation(path=path, line=number, name=name,
                                       excerpt=line.strip()[:160]))
    return found


def scan(root: Path = SCAN_ROOT, *, exempt: Path = EXEMPT_ROOT,
         names: Iterable[str] = PROVIDER_NAMES) -> ScanReport:
    """Walk every file under *root*, skipping only the exempt subtree."""
    names = tuple(names)
    report = ScanReport(names=names)
    if not root.is_dir():
        return report
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        if exempt is not None and _is_within(path, exempt):
            report.exempt_files += 1
            continue
        try:
            data = path.read_bytes()
        except OSError:
            report.unreadable.append(_rel(path))
            continue
        report.scanned_files += 1
        report.scanned_bytes += len(data)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        report.violations.extend(
            scan_text(text, names, path=_rel(path)))
    return report


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def write_report(out_path: Path | str) -> dict[str, Any]:
    """Run the scan and write the evidence artifact."""
    report = scan()
    payload = report.to_dict()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    return payload


if __name__ == "__main__":  # pragma: no cover
    import sys
    target = (Path(sys.argv[1]) if len(sys.argv) > 1
              else REPO_ROOT / "builds" / "_agents" / "afgen-provider-core"
              / "neutrality_grep.json")
    body = write_report(target)
    print(json.dumps({"clean": body["clean"],
                      "scanned_files": body["scanned_files"],
                      "violations": len(body["violations"])}, indent=2))
