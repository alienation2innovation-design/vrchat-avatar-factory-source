"""Stage wrapper for the Relay baseline FIDELITY measurement (GAP-5).  Run only through tools/lb_qa.py (an owned, leased transaction).

    python tools/lb_qa.py relay_baseline_fidelity -- --job <job.json> --candidate C --source S --contract K --capture-manifest M --out-dir D
        --af-operation-record <rel path> --af-operation-invocation <rel path> [--synthetic-control]

The measurement is NOT done here.  `factory.qa.face_fidelity.measure` (pure numpy, no Blender) rasterises the candidate from the frozen cameras and returns numbers.  This wrapper only
(1) asserts the inherited transaction, (2) checks the LIVE preconditions of a REAL run BEFORE measuring (operational contract, approved source bytes, complete non-region candidate that is
not ruled, superseded or the interface), (3) refuses a synthetic control that would write under a real-product record path, and (4) writes the invocation / af-operation-record/2 /
face-fidelity-receipt/2 through `factory.qa.face_fidelity_record`.  A DRAFT_UNMEASURED contract makes a real run refuse with UNMEASURED; no numbers are ever produced for it.

`--job` is the launcher's product declaration {"product", "plan_id", "writer_id"}; the operation id is the launcher's run id (AF_TRANSACTION_RUN_ID).  Nothing here grants evidence.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.qa import face_fidelity_record as REC  # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

STAGE = "relay_baseline_fidelity"
RUN_ENV = "AF_TRANSACTION_RUN_ID"


class Refused(SystemExit):
    def __init__(self, why):
        super().__init__(f"REFUSED: {STAGE}: {why}")


def parser():
    p = argparse.ArgumentParser(prog=STAGE)
    for flag in ("--job", "--candidate", "--source", "--contract", "--capture-manifest", "--out-dir", "--af-operation-record", "--af-operation-invocation"):
        p.add_argument(flag, required=True)
    p.add_argument("--threshold-class", required=True, choices=("source_copy_integrity", "optimized_carrier"),
                   help="the contract's NAMED frozen threshold class the measurement is judged under; recorded in the receipt (an empty or unknown class REFUSES)")
    p.add_argument("--synthetic-control", action="store_true", help="a LABELLED scaffold run; never a Relay record, only writable under a 'synthetic-control' directory")
    p.add_argument("--expected-registration-id", default=None, help="the producer receipt's registration_id; the candidate's own registration must equal it (else REFUSED)")
    p.add_argument("--repo-root", default=None, help="scratch repositories only; default is this checkout")
    return p


def _abs(root, p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else Path(root) / p


def eligibility_problems(repo_root, product, *, candidate, source, contract_path) -> list:
    """The LIVE preconditions of a REAL run (record_not_live: every clause joins current state).  Empty means eligible NOW.  A draft contract short-circuits with UNMEASURED."""
    from factory.qa import face_assembly as FA, face_fidelity as FF, face_records as FR, packet_guard as PG
    root = Path(repo_root)
    try:
        FF.load_contract(contract_path, operational=True)
    except FF.ContractDraftRefused as exc:
        return [f"UNMEASURED: {exc}"]
    except (OSError, ValueError) as exc:
        return [f"UNMEASURED: the visual identity contract is unreadable: {exc}"]
    out = []
    if Path(contract_path).resolve() != (root / FR.CONTRACT).resolve():
        out.append(f"the --contract is not the repository's visual identity contract {FR.CONTRACT}")
    try:
        approved = FR.approved_source(root)
    except FR.RecordRefused as exc:
        return out + [str(exc)]
    if REC.file_sha(source) != approved["sha256"]:
        out.append("the --source bytes are not the approved Meshy source")
    if Path(REC.rel(root, source)) != Path(approved["path"]):
        out.append(f"the --source path is not the approved source path {approved['path']}")
    try:
        ifaces = FR._interface_allowlist(root) | FF.interface_hashes(root)
    except (OSError, ValueError, FF.FidelityRefused) as exc:
        return out + [f"the interface allow-list cannot be read: {exc}"]
    csha = REC.file_sha(candidate)
    if csha in ifaces:
        out.append("the candidate is the reviewed topology interface, not a complete face")
    if REC.file_sha(source) in ifaces:
        out.append("the reference is the reviewed topology interface; it is never an appearance authority")
    if PG.read_marker(candidate):
        out.append("the candidate carries a REGION_ONLY region_packet marker: a region packet is never a complete face")
    try:
        out += [f"the candidate is not a complete face: {m}" for m in FA.inventory_problems(FA.glb_node_names(candidate))]
    except ValueError as exc:
        out.append(f"the candidate is not a readable GLB: {exc}")
    if PG.rejection_ruling(root, product, csha):
        out.append("the candidate carries a standing refusal or supersession ruling")
    return out


def run(args, *, repo_root=REPO, operation_id=None) -> dict:
    from factory.qa import face_fidelity as FF, face_records as FR
    root = Path(repo_root)
    job = json.loads(_abs(root, args.job).read_text("utf-8"))
    product = job.get("avatar_id") or job.get("product")
    plan_id, writer_id = job.get("plan_id"), job.get("writer_id")
    if not (product and plan_id and writer_id):
        raise Refused("the job must name product, plan_id and writer_id")
    sc = FR.scope(root, product)
    operation_id = operation_id or os.environ.get(RUN_ENV)
    if not operation_id:
        raise Refused("no operation id: the launcher's run id (AF_TRANSACTION_RUN_ID) is missing")
    candidate, source, contract = _abs(root, args.candidate), _abs(root, args.source), _abs(root, args.contract)
    manifest, out_dir = _abs(root, args.capture_manifest), _abs(root, args.out_dir)
    record_path, invocation_path = _abs(root, args.af_operation_record), _abs(root, args.af_operation_invocation)
    receipt_path, captures = out_dir / "fidelity-receipt.json", out_dir / "captures"
    for label, f in (("candidate", candidate), ("source", source), ("contract", contract), ("capture manifest", manifest)):
        if not f.is_file():
            raise Refused(f"the {label} {f} is not a file: UNMEASURED")
    synthetic = bool(args.synthetic_control)
    where = {"record": record_path, "invocation": invocation_path, "receipt": receipt_path, "out_dir": out_dir, "captures": captures}
    bad = REC.location_problems(root, {"synthetic_control": synthetic}, where)
    if bad:
        raise Refused("; ".join(bad))
    if not synthetic:
        bad = eligibility_problems(root, product, candidate=candidate, source=source, contract_path=contract)
        if bad:
            raise Refused("; ".join(bad))
    try:
        result = FF.measure(root, candidate_path=candidate, source_path=source, contract_path=contract, capture_manifest_path=manifest, out_dir=captures,
                            synthetic_control=synthetic, expected_registration_id=getattr(args, "expected_registration_id", None),
                            threshold_class=getattr(args, "threshold_class", None))
    except FF.FidelityRefused as exc:
        raise Refused(f"UNMEASURED: {exc}")
    try:
        refs = REC.write_fidelity_records(root, result, product=sc["product"], lineage=sc["lineage"], plan_id=plan_id, writer_id=writer_id, operation_id=operation_id,
                                          record_path=record_path, invocation_path=invocation_path, receipt_path=receipt_path, extra_paths={"captures": captures},
                                          synthetic_control=synthetic)
    except REC.RecordRefused as exc:
        raise Refused(str(exc))
    return {"stage": STAGE, "operation_id": operation_id, "candidate_sha256": result["candidate"]["sha256"], "numbers_sha256": result.get("numbers_sha256"),
            "synthetic_control": synthetic, **refs}


def main(argv=None):
    args = parser().parse_args(argv)
    assert_inherited_transaction(STAGE)
    summary = run(args, repo_root=Path(args.repo_root) if args.repo_root else REPO)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]))
