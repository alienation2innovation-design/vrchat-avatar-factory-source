"""Prepare/apply the first-approved-region authority migration.

The production work order explicitly defers running this until a fine region is
approved.  Tests exercise the pure transformation on temporary files.
"""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


def migrate(project: dict, *, region: str, candidate_sha256: str,
            package_record: str) -> dict:
    if len(candidate_sha256) != 64:
        raise ValueError("candidate sha256 is required")
    old = deepcopy(project.get("regional_authority"))
    if not isinstance(old, dict):
        raise ValueError("PROJECT.json has no regional_authority to supersede")
    out = deepcopy(project)
    out.setdefault("superseded_regional_authority", []).append({
        "status": "SUPERSEDED_SOURCE_NOT_FOR_ASSEMBLY",
        "reason": "first fine region approved under the source-derived whole-body pipeline",
        "record": old,
    })
    out["regional_authority"] = {
        "schema": "af-regional-authority/2",
        "status": "REGION_PIPELINE_IN_PROGRESS",
        "approved_regions": {
            region: {"candidate_sha256": candidate_sha256,
                     "package_record": package_record}
        },
        "history_preserved": True,
        "assembly_rule": "only approved fine-region pins from the current source-derived lineage may assemble",
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--region", required=True)
    ap.add_argument("--candidate-sha256", required=True)
    ap.add_argument("--package-record", required=True)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    path = Path(args.project)
    result = migrate(json.loads(path.read_text("utf-8")),
                     region=args.region,
                     candidate_sha256=args.candidate_sha256,
                     package_record=args.package_record)
    if args.apply:
        path.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    else:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
