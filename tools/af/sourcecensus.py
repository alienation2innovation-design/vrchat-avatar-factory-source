"""Build, verify and resolve against the bounded Lord Z source census.

    python -m tools.af.sourcecensus build  --evidence-root C:\\... --out contracts/source/lord-z-full-rebuild-v1.json
    python -m tools.af.sourcecensus verify --evidence-root C:\\... --census contracts/source/lord-z-full-rebuild-v1.json [--no-rehash]
    python -m tools.af.sourcecensus resolve --evidence-root C:\\... --census ... --package meshy-full-body --member model.glb --purpose GEOMETRY

The canonical JSON is GENERATED here, never hand-authored: its member
population comes from walking the closed root list, and a hand-typed
member is exactly the "pathname standing in for bytes" the census
exists to refuse. `build` refuses if any mandatory member is absent or
hashes differently, and substitutes nothing.

Exit codes: 0 verified/resolved, 1 refused, 2 usage.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.components import sourcecensus as SC  # noqa: E402


def _root(text: str) -> Path:
    root = Path(text)
    if not root.is_absolute():
        raise SystemExit(f"--evidence-root must be absolute: {text!r}")
    return root


def cmd_build(args) -> int:
    root = _root(args.evidence_root)
    try:
        census = SC.build_census(root)
    except SC.SourceCensusError as exc:
        print(json.dumps({"result": "REFUSED", "error": str(exc),
                          "problems": exc.problems}, indent=2))
        return 1
    out = SC.write_census(census, args.out)
    loaded = SC.load_census(out)
    print(json.dumps({
        "result": "BUILT",
        "census": str(out),
        "packages": len(loaded.packages),
        "members": sum(len(p.members) for p in loaded.packages.values()),
        "mandatory_members": len(loaded.mandatory),
        "generated_at_commit": loaded.data["generated_at_commit"],
    }, indent=2))
    return 0


def cmd_verify(args) -> int:
    root = _root(args.evidence_root)
    try:
        census = SC.load_census(args.census)
    except SC.SourceCensusError as exc:
        print(json.dumps({"result": "REFUSED", "error": str(exc),
                          "problems": exc.problems}, indent=2))
        return 1
    findings = SC.verify_census(census, root, rehash=not args.no_rehash)
    refusals = SC.refusals(findings)
    observations = [f for f in findings if f.code not in SC.REFUSALS]
    print(json.dumps({
        "result": "VERIFIED" if not refusals else "REFUSED",
        "census": args.census,
        "rehashed": not args.no_rehash,
        "packages": len(census.packages),
        "refusals": [dataclasses.asdict(f) for f in refusals],
        "observations": [dataclasses.asdict(f) for f in observations],
    }, indent=2))
    return 0 if not refusals else 1


def cmd_resolve(args) -> int:
    root = _root(args.evidence_root)
    try:
        census = SC.load_census(args.census)
        purpose = SC.SourceUse(args.purpose)
        if purpose is SC.SourceUse.AUDIT:
            found = SC.audit_input(census, root, args.package, args.member,
                                   purpose=purpose)
        else:
            found = SC.resolve_input(census, root, args.package,
                                     args.member, purpose=purpose)
    except (SC.SourceCensusError, ValueError) as exc:
        print(json.dumps({"result": "REFUSED", "error": str(exc)}, indent=2))
        return 1
    print(json.dumps({
        "result": "RESOLVED",
        "source_id": found.source_id,
        "absolute_path": str(found.absolute_path),
        "sha256": found.sha256,
        "bytes": found.bytes,
        "disposition": str(found.disposition),
        "production_selectable": found.production_selectable,
        "purpose": str(purpose),
    }, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="af-sourcecensus")
    sub = parser.add_subparsers(dest="verb", required=True)

    b = sub.add_parser("build")
    b.add_argument("--evidence-root", required=True)
    b.add_argument("--out", required=True)
    b.set_defaults(func=cmd_build)

    v = sub.add_parser("verify")
    v.add_argument("--evidence-root", required=True)
    v.add_argument("--census", required=True)
    v.add_argument("--no-rehash", action="store_true",
                   help="population and mandatory-member checks only")
    v.set_defaults(func=cmd_verify)

    r = sub.add_parser("resolve")
    r.add_argument("--evidence-root", required=True)
    r.add_argument("--census", required=True)
    r.add_argument("--package", required=True)
    r.add_argument("--member", required=True)
    r.add_argument("--purpose", required=True,
                   choices=[str(u) for u in SC.SourceUse])
    r.set_defaults(func=cmd_resolve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
