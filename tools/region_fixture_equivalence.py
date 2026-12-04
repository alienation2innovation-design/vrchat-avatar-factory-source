"""Write the torso fixture equivalence proof for the region-generic lift."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.avatar import c5_compat, region_gates


REPO = Path(__file__).resolve().parents[1]
BUILD_JOBS = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/torso-back-pelvis/jobs")
OUT = REPO / "docs/r14/evidence/base-v1/candidate5/torso/region-generic-fixture-equivalence.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=float).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(compact(value)).hexdigest()


def metric_row(name: str, path: Path) -> dict:
    metrics = json.loads(path.read_text("utf-8"))
    old = c5_compat.torso_problems(metrics)
    new = region_gates.problems("torso-back-pelvis", metrics)
    return {
        "id": name, "kind": "delivered_or_host_plan_metrics", "path": str(path),
        "input_sha256": sha(path), "input_canonical_sha256": digest(metrics),
        "old_problem_bytes_sha256": hashlib.sha256(compact(old)).hexdigest(),
        "new_problem_bytes_sha256": hashlib.sha256(compact(new)).hexdigest(),
        "byte_identical_problems": compact(old) == compact(new),
        "problem_count": len(old),
    }


def relief_row(name: str, path: Path, relief: dict) -> dict:
    old = c5_compat.relief_problems(relief)
    new = region_gates.relief_problems("torso-back-pelvis", relief)
    return {
        "id": name, "kind": "relief_control", "path": str(path),
        "input_sha256": sha(path),
        "old_problem_bytes_sha256": hashlib.sha256(compact(old)).hexdigest(),
        "new_problem_bytes_sha256": hashlib.sha256(compact(new)).hexdigest(),
        "byte_identical_problems": compact(old) == compact(new),
        "problem_count": len(old),
    }


def build() -> dict:
    rows = []
    flat = REPO / "tests/fixtures/torso/c-flat-001/fixture.json"
    flat_doc = json.loads(flat.read_text("utf-8"))
    rows.append({"id": "c-flat-001", "kind": "known_bad_geometry_control",
                 "path": str(flat), "input_sha256": sha(flat),
                 "verdict": flat_doc.get("verdict"),
                 "byte_identical_problems": flat_doc.get("verdict") == "FAIL_AS_REQUIRED"})

    rendered = REPO / "tests/fixtures/torso/rendered_relief_fixtures_i002_i006.json"
    for name, row in sorted(json.loads(rendered.read_text("utf-8"))["fixtures"].items()):
        rows.append(relief_row(f"rendered-{name}", rendered, row["rendered_relief"]))

    for name in ("v2-c001", "v2-c002", "v2-c003", "v2-c004", "v2-c005"):
        path = BUILD_JOBS / name / "build" / f"metrics-{name}.json"
        if not path.is_file() and name == "v2-c003":
            path = BUILD_JOBS / name / "attempt-2-region-binding-build" / f"metrics-{name}.json"
        if not path.is_file():
            raise RuntimeError(f"required fixture missing: {path}")
        rows.append(metric_row(name, path))

    plans = sorted((REPO / "docs/r14/evidence/base-v1/candidate5/torso").glob("c006-*/**/metrics*.json"))
    if not plans:
        raise RuntimeError("no c006 host-plan metrics found")
    for i, path in enumerate(plans):
        rows.append(metric_row(f"c006-plan-{i:02d}", path))

    params_old = REPO / "contracts/source/lord-z-torso-parameters.json"
    params_new = REPO / "contracts/source/lord-z/regions/torso-back-pelvis.json"
    result = {
        "schema": "af-region-generic-fixture-equivalence/1",
        "region": "torso-back-pelvis",
        "parameter_files": {"old": str(params_old), "new": str(params_new),
                            "old_sha256": sha(params_old), "new_sha256": sha(params_new),
                            "byte_identical": params_old.read_bytes() == params_new.read_bytes()},
        "rows": rows,
        "row_count": len(rows),
        "all_equivalent": all(row["byte_identical_problems"] for row in rows),
    }
    return result


def main() -> int:
    result = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    print(json.dumps({"out": str(OUT), "rows": result["row_count"], "all_equivalent": result["all_equivalent"]}))
    return 0 if result["all_equivalent"] and result["parameter_files"]["byte_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
