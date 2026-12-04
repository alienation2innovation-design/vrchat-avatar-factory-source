"""Read a stage launch record's attestation THE WAY THE FILE CARRIES IT.

The launcher prints a top-level `attestation` in its console JSON, but the
`receipt.json.launch.json` it writes carries the verdict at
`run_stage.transaction_attestation` (with the derived attestation block at
`run_stage.attestation`). Three validators read the printed shape and
refused every real record -- caught 2026-09-22 on the first eligible
pendant-untangle run. Fixtures built from belief instead of a real file
are the `record_not_live` trap in test form; this helper is the one place
that knows the real shape.
"""
from __future__ import annotations

LAUNCH_SCHEMA = "af-lord-z-stage-launch/1"


def attestation_verdict(launch: dict) -> str | None:
    """`PASS` only when the record itself says so: top-level `attestation`
    (older/printed shape) or `run_stage.transaction_attestation`, and the
    derived attestation block, when present, lists no problems."""
    if not isinstance(launch, dict) or launch.get("schema") != LAUNCH_SCHEMA:
        return None
    rs = launch.get("run_stage") or {}
    verdict = launch.get("attestation") or rs.get("transaction_attestation")
    block = rs.get("attestation")
    if isinstance(block, dict) and (block.get("problems") or block.get("evidence_contradicts")):
        return "FAIL"
    return verdict


def attested(launch: dict, receipt_sha256: str) -> tuple[bool, str]:
    """(ok, why): the receipt hashes to the record and the record attests PASS."""
    if not isinstance(launch, dict) or launch.get("schema") != LAUNCH_SCHEMA:
        return False, "not a stage launch record"
    if launch.get("receipt_sha256") != receipt_sha256:
        return False, "the receipt does not hash to its launch record"
    v = attestation_verdict(launch)
    if v != "PASS":
        return False, f"launch attestation is {v!r}"
    return True, "PASS"
