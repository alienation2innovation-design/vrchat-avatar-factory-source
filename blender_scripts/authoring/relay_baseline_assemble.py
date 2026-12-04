"""Stage wrapper for the Relay baseline PRODUCER (GAP-3, Option B).  Run only through tools/lb_qa.py (an owned, leased transaction).

    python tools/lb_qa.py relay_baseline_assemble -- --job <job.json> --source S --interface I --left-packet L --right-packet R --out-dir D
        --control-set-hash H --af-operation-record <rel path> --af-operation-invocation <rel path> [--synthetic-control]

The geometry is NOT built here.  `factory.qa.face_producer.produce` (a pure numpy core, imported lazily so a test can substitute a fake) builds Relay_Body from the exact reviewed
interface mesh and splices the two accepted packets through their index maps.  This wrapper only (1) asserts the inherited transaction, (2) refuses ineligible inputs for a real run
(live REGION_ACCEPTED packets, the exact allow-listed interface, the approved Meshy source, no ruled input), (3) refuses a synthetic control that would write under a real-product record
path, and (4) writes the invocation / af-operation-record/2 / face-producer-receipt/2 through `factory.qa.face_producer_record`.

`--job` is the launcher's product declaration: {"product": ..., "plan_id": ..., "writer_id": ...}.  The operation id is the launcher's run id (AF_TRANSACTION_RUN_ID), so the ledger row
the launcher admits correlates with this record.  Nothing here grants evidence: the records count only through the REGISTERED tool's ledger row.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.qa import face_producer_record as REC  # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

STAGE = "relay_baseline_assemble"
RESULT_KIND = "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"
RUN_ENV = "AF_TRANSACTION_RUN_ID"


class Refused(SystemExit):
    def __init__(self, why):
        super().__init__(f"REFUSED: {STAGE}: {why}")


def parser():
    p = argparse.ArgumentParser(prog=STAGE)
    for flag in ("--job", "--source", "--interface", "--left-packet", "--right-packet", "--out-dir", "--control-set-hash", "--af-operation-record", "--af-operation-invocation"):
        p.add_argument(flag, required=True)
    p.add_argument("--synthetic-control", action="store_true", help="a LABELLED scaffold run; never a Relay record, only writable under a 'synthetic-control' directory")
    p.add_argument("--repo-root", default=None, help="scratch repositories only; default is this checkout")
    return p


def _abs(root, p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else Path(root) / p


def eligibility_problems(repo_root, product, *, source, interface, left, right, control_set_hash) -> list:
    """The LIVE eligibility of a REAL run: every clause is a join over current state (record_not_live).  Empty means eligible NOW."""
    from factory.qa import face_records as FR, packet_guard as PG
    out = []
    try:
        approved = FR.approved_source(repo_root)
    except FR.RecordRefused as exc:
        return [str(exc)]
    if REC.file_sha(source) != approved["sha256"]:
        out.append("the --source bytes are not the approved Meshy source")
    if Path(REC.rel(repo_root, source)) != Path(approved["path"]):
        out.append(f"the --source path is not the approved source path {approved['path']}")
    if REC.file_sha(interface) not in FR._interface_allowlist(repo_root):
        out.append("the --interface is not the exact Codex-reviewed topology interface")
    for side, packet in (("left", left), ("right", right)):
        sha = REC.file_sha(packet)
        r = FR.resolve_region_acceptance(repo_root, product, side, sha)
        if not r["accepted"]:
            out.append(f"the {side} packet {sha[:12]} is not currently REGION_ACCEPTED: " + "; ".join(r["why"]))
        elif r["record"]["source_sha256"] != approved["sha256"] or r["record"]["control_set_hash"] != control_set_hash:
            out.append(f"the {side} acceptance was made against a different source or control set than this run names")
    for label, f in (("source", source), ("interface", interface), ("left packet", left), ("right packet", right)):
        if PG.rejection_ruling(repo_root, product, REC.file_sha(f)):
            out.append(f"the {label} carries a standing refusal ruling")
    return out


def call_produce(produce, **kw):
    """Call `produce` with the keywords it accepts (all of them when it takes **kwargs).  Required parameters we cannot supply are a refusal, not a guess."""
    sig = inspect.signature(produce)
    params = sig.parameters
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        missing = [n for n, p in params.items() if p.default is inspect.Parameter.empty and p.kind is not inspect.Parameter.VAR_POSITIONAL and n not in kw]
        if missing:
            raise Refused(f"produce() requires parameters this stage does not supply: {missing}")
        kw = {k: v for k, v in kw.items() if k in params}
    return produce(**kw)


def consistency_problems(result, *, source, interface, left, right, control_set_hash, synthetic) -> list:
    """The producer's result must describe exactly the inputs this stage was given."""
    out = []
    if result.get("result_kind") != RESULT_KIND:
        out.append(f"result_kind is {result.get('result_kind')!r}, not {RESULT_KIND!r}")
    if result.get("synthetic_control") is not synthetic:
        out.append("the result's synthetic_control flag differs from the --synthetic-control flag")
    if result.get("control_set_hash") != control_set_hash:
        out.append("the result's control_set_hash is not the --control-set-hash")
    for label, got, f in (("source", (result.get("source") or {}).get("sha256"), source), ("interface", result.get("interface_sha256"), interface),
                          ("left packet", ((result.get("packets") or {}).get("left") or {}).get("sha256"), left),
                          ("right packet", ((result.get("packets") or {}).get("right") or {}).get("sha256"), right)):
        if got != REC.file_sha(f):
            out.append(f"the result's {label} hash is not the hash of the file this stage was given")
    return out


def live_packet_eligibility(repo_root, product, control_set_hash):
    """The callable `produce` re-asks per side and packet hash: live REGION_ACCEPTED (same source and control set) and no standing refusal ruling."""
    def check(side, packet_sha256):
        from factory.qa import face_records as FR, packet_guard as PG
        out = []
        r = FR.resolve_region_acceptance(repo_root, product, side, packet_sha256)
        if not r["accepted"]:
            out.append(f"the {side} packet {packet_sha256[:12]} is not currently REGION_ACCEPTED: " + "; ".join(r["why"]))
        elif r["record"]["control_set_hash"] != control_set_hash:
            out.append(f"the {side} acceptance was made against a different control set")
        if PG.rejection_ruling(repo_root, product, packet_sha256):
            out.append(f"the {side} packet carries a standing refusal ruling")
        return out
    return check


def run(args, *, repo_root=REPO, operation_id=None) -> dict:
    from factory.qa import face_records as FR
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
    source, interface = _abs(root, args.source), _abs(root, args.interface)
    left, right = _abs(root, args.left_packet), _abs(root, args.right_packet)
    out_dir = _abs(root, args.out_dir)
    record_path, invocation_path = _abs(root, args.af_operation_record), _abs(root, args.af_operation_invocation)
    receipt_path = out_dir / "producer-receipt.json"
    for label, f in (("source", source), ("interface", interface), ("left packet", left), ("right packet", right)):
        if not f.is_file():
            raise Refused(f"the {label} {f} is not a file: UNMEASURED")
    synthetic = bool(args.synthetic_control)
    # a synthetic control never writes under a real-product record path (and a real run never under the synthetic one) - checked BEFORE any work
    bad = REC.location_problems(root, {"synthetic_control": synthetic}, {"record": record_path, "invocation": invocation_path, "receipt": receipt_path, "out_dir": out_dir})
    if bad:
        raise Refused("; ".join(bad))
    if synthetic:
        eligibility = None                       # produce() accepts no eligibility callable ONLY for a labelled synthetic control
    else:
        bad = eligibility_problems(root, product, source=source, interface=interface, left=left, right=right, control_set_hash=args.control_set_hash)
        if bad:
            raise Refused("; ".join(bad))
        eligibility = live_packet_eligibility(root, product, args.control_set_hash)
    from factory.qa import face_producer  # lazily: a test substitutes a fake `produce`
    result = call_produce(face_producer.produce, source_path=str(source), interface_path=str(interface), left_packet=str(left), right_packet=str(right),
                          out_dir=str(out_dir), control_set_hash=args.control_set_hash, synthetic_control=synthetic, eligibility=eligibility, repo_root=str(root))
    bad = REC.result_problems(result)
    if not bad:
        bad = consistency_problems(result, source=source, interface=interface, left=left, right=right, control_set_hash=args.control_set_hash, synthetic=synthetic)
    if bad:
        raise Refused("the producer result is refused: " + "; ".join(bad))
    refs = REC.write_producer_records(root, result, interface_path=interface, product=sc["product"], lineage=sc["lineage"], plan_id=plan_id, writer_id=writer_id,
                                      operation_id=operation_id, record_path=record_path, invocation_path=invocation_path, receipt_path=receipt_path)
    return {"stage": STAGE, "operation_id": operation_id, "candidate_sha256": result["candidate_sha256"], "synthetic_control": synthetic, "result_kind": result["result_kind"], **refs}


def main(argv=None):
    args = parser().parse_args(argv)
    assert_inherited_transaction(STAGE)
    try:
        summary = run(args, repo_root=Path(args.repo_root) if args.repo_root else REPO)
    except REC.RecordRefused as exc:
        raise Refused(str(exc))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]))
