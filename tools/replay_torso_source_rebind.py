"""Re-run retained torso candidates against the resolved-source binding gate."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path("C:/Projects/vrchat-avatar-factory")
sys.path.insert(0, str(REPO))

from factory import source_authority  # noqa: E402
from factory.avatar import c5_compat, torso_source_parameters as SP  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    authority = source_authority.resolve("lord-z", repo_root=REPO)
    params = SP.load(repo_root=REPO, authority=authority)
    root = REPO / "docs/r14/evidence/base-v1/candidate5/torso"
    out = root / "source-parameter-rebind/FIXTURE-REPLAY.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name in ("i002", "i003", "i004", "i005", "i006"):
        record_path = root / name / "writer-report.json"
        record = json.loads(record_path.read_text("utf-8"))
        candidate = DATA / "builds/_work/base-v1/torso-back-pelvis" / f"lord-z-torso-back-pelvis-{name}.blend"
        problems = SP.candidate_binding_problems(record, authority["glb_sha256"])
        rows[name] = {
            "candidate_sha256": sha(candidate),
            "binding_record": str(record_path.relative_to(REPO)).replace("\\", "/"),
            "binding_record_sha256": sha(record_path),
            "verdict": "FAIL" if problems else "PASS",
            "problems": problems,
        }
    name = "c001"
    record_path = DATA / "builds/_work/base-v1/torso-back-pelvis/jobs/v2-c001/build/derivation-receipt-v2-c001.json"
    record = json.loads(record_path.read_text("utf-8"))
    candidate = DATA / "builds/_work/base-v1/torso-back-pelvis/lord-z-torso-back-pelvis-v2-c001.blend"
    problems = SP.candidate_binding_problems(record, authority["glb_sha256"])
    rows[name] = {
        "candidate_sha256": sha(candidate),
        "binding_record": str(record_path),
        "binding_record_sha256": sha(record_path),
        "verdict": "FAIL" if problems else "PASS",
        "problems": problems,
    }
    if sorted(rows) != ["c001", "i002", "i003", "i004", "i005", "i006"] or any(
            row["verdict"] != "FAIL" for row in rows.values()):
        raise SystemExit("fixture rebound did not refuse every retained candidate")
    result = {
        "schema": "af-torso-source-parameter-rebind-fixtures/1",
        "resolved_source_sha256": authority["glb_sha256"],
        "parameter_set": {
            "path": str(SP.PARAMETER_PATH).replace("\\", "/"),
            "sha256": params["sha256"],
        },
        "thresholds_unchanged": c5_compat.TORSO_LIMITS,
        "fixtures": rows,
        "verdict": "FAIL_AS_REQUIRED",
    }
    out.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
