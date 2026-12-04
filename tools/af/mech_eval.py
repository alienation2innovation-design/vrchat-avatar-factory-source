"""Run the arm twist-helper MECHANICS ORACLE on a finished replay verify dir.

    python -m tools.af.mech_eval <verify-dir> [--out FILE] [--table]

Reads, never modifies, `<verify-dir>/verify.json` and
`<verify-dir>/unity-parity/{play-probe-report-pose-transforms.json,
play-probe-report.json, assemble-report.json}` plus
`contracts/recipes/arm-mechanics.json`, and writes ONE record: by default
`<verify-dir>/unity-parity/mech-oracle.json`, or `--out FILE` (use --out for
any directory you may not write, e.g. an immutable build). An existing output
is never overwritten.

The result is `factory.limbs.mechruntime`: a mechanics verdict for the
forearm helpers, bound to the certified candidate and to a runtime tolerance
profile derived before the oracle runs. It is NOT design conformance
(`verify.json#/runtime_helpers`) and NOT a motion verdict.

Exit: 0 PASS, 1 FAIL / REFUSED / UNMEASURED, 2 usage or unreadable input.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.limbs import mechruntime as M  # noqa: E402

LINEAGE = "lord-z-replay-r1"


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def evaluate_verify_dir(vdir: Path, recipe_path: Path | None = None, lineage: str = LINEAGE) -> dict:
    vdir = Path(vdir)
    U = vdir / "unity-parity"
    verify = _load(vdir / "verify.json")
    recipe = _load(recipe_path or (REPO_ROOT / "contracts" / "recipes" / "arm-mechanics.json"))
    dump_p = U / "play-probe-report-pose-transforms.json"
    if not dump_p.is_file():
        return dict(M.LABELS, schema=M.SCHEMA, status="UNMEASURED", blocks_acceptance=False,
                    refusals=[{"code": "NO_PLAY_DUMP", "detail": "%s is absent: the helpers run only in Play Mode"
                               % dump_p.as_posix()}])
    ar_p = U / "assemble-report.json"
    pr_p = U / "play-probe-report.json"
    res = M.evaluate_run(_load(dump_p), _load(ar_p), _load(pr_p) if pr_p.is_file() else None, recipe,
                         verify.get("runtime_helpers"),
                         certified_sha256=(verify.get("certified_candidate") or {}).get("sha256"),
                         fbx_sha256=(verify.get("export") or {}).get("fbx_sha256"), lineage=lineage,
                         assemble_sha256=M.sha256_file(ar_p),
                         assemble_sha256_recorded=((verify.get("unity") or {}).get("assemble_report") or {}).get(
                             "sha256"),
                         verify_dir_name=vdir.name)
    res["inputs"] = {"verify_json": {"path": (vdir / "verify.json").as_posix(),
                                     "sha256": M.sha256_file(vdir / "verify.json")},
                     "pose_dump": {"path": dump_p.as_posix(), "sha256": M.sha256_file(dump_p)},
                     "assemble_report": {"path": ar_p.as_posix(), "sha256": M.sha256_file(ar_p)},
                     "play_report": ({"path": pr_p.as_posix(), "sha256": M.sha256_file(pr_p)}
                                     if pr_p.is_file() else None)}
    return res


def format_table(res: dict) -> str:
    lines = ["%-20s %-26s %9s %8s %9s %9s %10s %9s %9s %s" % (
        "helper", "sweep", "driver", "swing", "expected", "actual", "residual", "tol", "geom_res", "verdict")]
    f = lambda v, n=4: "-" if v is None else ("%.*f" % (n, v))     # noqa: E731
    for r in res.get("table") or []:
        lines.append("%-20s %-26s %9s %8s %9s %9s %10s %9s %9s %s" % (
            r["helper"], r["sweep"], f(r["driver_twist_deg"], 3), f(r["driver_swing_deg"], 1),
            f(r["expected_deg"], 3), f(r["actual_deg"], 3), f(r["residual_deg"]), f(r["tolerance_deg"]),
            f(r["design_geometry_residual_deg"]), r["verdict"]))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("verify_dir")
    ap.add_argument("--out", help="output file (default <verify-dir>/unity-parity/mech-oracle.json)")
    ap.add_argument("--recipe", help="recipe json (default contracts/recipes/arm-mechanics.json)")
    ap.add_argument("--table", action="store_true", help="print the per-pose table")
    a = ap.parse_args(argv)
    vdir = Path(a.verify_dir)
    if not (vdir / "verify.json").is_file():
        print("not a verify dir (no verify.json): %s" % vdir, file=sys.stderr)
        return 2
    out = Path(a.out) if a.out else vdir / "unity-parity" / "mech-oracle.json"
    if out.exists():
        print("%s exists; an output is never overwritten (pass --out)" % out, file=sys.stderr)
        return 2
    try:
        res = evaluate_verify_dir(vdir, Path(a.recipe) if a.recipe else None)
    except (OSError, ValueError, KeyError) as e:
        print("unreadable input: %s" % e, file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(M.dumps(res))
    line = M.status_line(res, out.as_posix())
    print(json.dumps(line, indent=1, default=float))
    if a.table:
        print(format_table(res))
    return 0 if res.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
