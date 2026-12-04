"""Acceptance of the single garment delivery mesh (assembly.json `delivery`, AMEND-ASM-DELIVERY-1).

One authoritative identity, one checker, no overrides:

* The FINAL ASSEMBLED delivery candidate is registered in `avatar-projects/lord-z/delivery-candidate.json`
  (af-delivery-candidate/1: sha256, a path that resolves to bytes with that sha256, the two delivery mesh ids, the sha256 of every
  one of the twelve source components, and the sha256 of the assembly contract it was assembled under).  It is distinct from the
  fitted-piece registrations in garment-sources.json, which identify a trousers / sash / panel, not the assembled delivery.
* Every entry point (this module's CLI, `batch_gate`) calls `acceptance_problems(repo)`; there is no registry argument to omit or
  replace.  No registration, a registration that does not match its bytes, or one made under a different contract -> refuse.
* All eight checks in `contracts.DELIVERY_ACCEPTANCE_IDS` are required, whatever the contract file currently lists.  Each needs a
  typed MEASUREMENT document (tools/phase/evidence_binding.py) whose subject is that candidate and source manifest, that covers
  the check with a PASS and measurements, and, for `independent_toggles`, passes every required toggle.  The wrapper's own
  verdict, `toggles_verified` list or `evidence_kind` label establishes nothing.

    python -m tools.phase.delivery_acceptance
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from factory.components import catalog
from factory.components import contracts as C
from tools.phase import evidence_binding as EB

REPO = Path(__file__).resolve().parents[2]
CONTRACT = "contracts/components/lord-z/assembly.json"
IDENTITY = "avatar-projects/lord-z/delivery-candidate.json"
RECORD = "docs/r14/evidence/ac5/delivery-acceptance.json"
IDENTITY_SCHEMA = "af-delivery-candidate/1"
RECORD_SCHEMA = "af-delivery-acceptance/1"


def _load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def final_delivery_identity(repo=REPO):
    """-> (identity | None, problems).  The single authority for 'the final assembled candidate'."""
    repo = Path(repo)
    p = repo / IDENTITY
    if not p.is_file():
        return None, ["delivery identity: %s absent (no final assembled delivery candidate is registered; fitted-piece hashes do not stand in for it)" % IDENTITY]
    try:
        rec = _load(p)
    except ValueError:
        return None, ["delivery identity: %s is not JSON" % IDENTITY]
    out = []
    if rec.get("schema") != IDENTITY_SCHEMA:
        out.append("delivery identity: schema is not %s" % IDENTITY_SCHEMA)
    cand = rec.get("delivery_candidate_sha256")
    if not EB.is_hex(cand):
        out.append("delivery identity: delivery_candidate_sha256 is not a sha256")
    path = rec.get("path")
    f = (repo / path) if isinstance(path, str) and path else None
    if f is None or not f.is_file() or f.stat().st_size == 0:
        out.append("delivery identity: path %r does not resolve to the candidate bytes" % path)
    elif EB.is_hex(cand) and EB.sha256_file(f) != cand:
        out.append("delivery identity: the bytes at the registered path do not hash to delivery_candidate_sha256")
    src = rec.get("sources")
    if not isinstance(src, dict) or sorted(src) != sorted(catalog.COMPONENT_IDS) or not all(EB.is_hex(v) for v in src.values()):
        out.append("delivery identity: sources must hash every one of the twelve components")
    contract = repo / CONTRACT
    if not contract.is_file():
        out.append("delivery identity: the assembly contract is absent")
        return None, out
    doc = _load(contract)
    if rec.get("assembly_contract_sha256") != EB.sha256_file(contract):
        out.append("delivery identity: registered under a different assembly contract (record is not the current state)")
    want = [m["id"] for m in (doc.get("delivery") or {}).get("meshes", [])]
    if sorted(rec.get("meshes") or []) != sorted(want):
        out.append("delivery identity: meshes %r are not the contract's delivery meshes %r" % (rec.get("meshes"), want))
    return (None if out else rec), out


def acceptance_problems(repo=REPO):
    repo = Path(repo)
    ident, out = final_delivery_identity(repo)
    contract = repo / CONTRACT
    if not contract.is_file():
        return out
    doc = _load(contract)
    delivery = doc.get("delivery")
    if not delivery:
        return out + ["delivery acceptance: the assembly contract has no `delivery` mapping"]
    out += ["delivery contract: " + x for x in C.delivery_problems(doc)]
    rp = repo / RECORD
    if not rp.is_file():
        return out + ["delivery acceptance: %s absent (%d verifications REQUIRED_UNPROVEN: %s)" % (
            RECORD, len(C.DELIVERY_ACCEPTANCE_IDS), ", ".join(C.DELIVERY_ACCEPTANCE_IDS))]
    try:
        rec = _load(rp)
    except ValueError:
        return out + ["delivery acceptance: %s is not JSON" % RECORD]
    if ident is None:
        return out + ["delivery acceptance: not evaluated, there is no valid final delivery identity"]
    if rec.get("schema") != RECORD_SCHEMA:
        out.append("delivery acceptance: record schema is not %s" % RECORD_SCHEMA)
    if rec.get("candidate_sha256") != ident["delivery_candidate_sha256"]:
        out.append("delivery acceptance: the record is not for the registered final delivery candidate")
        return out
    checks = rec.get("checks") or {}
    for extra in sorted(set(checks) - set(C.DELIVERY_ACCEPTANCE_IDS)):
        out.append("delivery acceptance: unknown check %r" % extra)
    for cid in C.DELIVERY_ACCEPTANCE_IDS:
        c = checks.get(cid)
        if not c:
            out.append("delivery acceptance %r: missing" % cid)
            continue
        if c.get("verdict") != "PASS":
            out.append("delivery acceptance %r: verdict %r" % (cid, c.get("verdict")))
            continue
        out += ["delivery acceptance " + x for x in EB.bind(
            repo, c.get("evidence"), c.get("evidence_sha256"), cid, ident["delivery_candidate_sha256"], sources=ident["sources"],
            items=C.DELIVERY_REQUIRED_TOGGLES if cid == "independent_toggles" else None)]
    return out


def main():
    probs = acceptance_problems()
    print(json.dumps({"delivery_acceptance": "UNPROVEN" if probs else "ACCEPTED", "problems": probs}, indent=1))
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
