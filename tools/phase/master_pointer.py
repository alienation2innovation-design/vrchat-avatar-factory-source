"""Y0: assemble a ship master pointer (`af-pc-master-pointer/2`) from CITED links only, with a mandatory per-region `source_authority`.

    python -m tools.phase.master_pointer write <out.json> --current <blend> --reason TEXT --link "<label>|<path>|<sha256>|<record path>" ... [--supersedes <old pointer>]

Rules (Sculpt Master ruling 2026-10-20, order Y0):
  * every chain link names a file, its sha256 and the record that states that sha; the file must hash to it on disk (a link that is not on disk is written as `on_disk: false`, never skipped);
  * `current` must be the last link's file or appear in the chain, and its sha is measured here;
  * `source_authority` is REQUIRED and is PER_REGION: a multi-source assembly's provenance is recorded per region as the 2026-10-15 pipeline audit records it, never flattened into a single
    vault claim (a single-source claim for this body is false provenance and is refused);
  * the pointer is not a promotion, carries no visual approval and records `promoted_utc: null`.
`parity.check_source` and `depgraph` read only `current` / `current_sha256`; the extra keys are additive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SCHEMA = "af-pc-master-pointer/2"

#: exactly as docs/handoffs/2026-10-15-pipeline-audit.md lines 61-65 record it
SOURCE_AUTHORITY_AUDIT_2026_10_15 = {
    "mode": "PER_REGION",
    "record": "docs/handoffs/2026-10-15-pipeline-audit.md (lines 61-65), dated 2026-10-15; no later record found that changes it",
    "regions": [
        {"source": "353afadc323becfbd671e53d70c58a1fee49f2ca9733c610413e10ae08513973", "what": "Meshy task 01a133db-31ef-776d-b04b-4ed603efae84 GLB (cat in shorts)",
         "binds": ["torso-back-pelvis lineage"]},
        {"source": "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037", "what": "superseded armored Beeruz master",
         "binds": ["head (LB-FACE1)", "hands", "arms", "limbs", "cuffs", "ornaments", "whole-character contract", "rig"]},
    ],
    "audit_words": "Until the resolver governs every region, the assembled avatar is a chimera by construction. This is a Gary decision: re-derive everything from 353afadc, or record a scoped exception per region.",
}


class PointerRefused(ValueError):
    pass


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def link(label: str, path: str, recorded_sha: str, record: str) -> dict:
    measured = sha(Path(path))
    row = {"label": label, "path": path.replace("\\", "/"), "sha256": recorded_sha, "record": record, "on_disk": measured is not None}
    if measured is not None and measured != recorded_sha:
        raise PointerRefused("link %s: the file on disk hashes to %s, the record says %s" % (label, measured[:12], recorded_sha[:12]))
    if not Path(record).is_file() and not Path(record).is_absolute():
        row["record_on_disk"] = False
    return row


def validate_source_authority(sa) -> None:
    if not isinstance(sa, dict) or sa.get("mode") != "PER_REGION":
        raise PointerRefused("source_authority must be a PER_REGION object (a single vault claim is refused)")
    regions = sa.get("regions")
    if not isinstance(regions, list) or len(regions) < 2:
        raise PointerRefused("PER_REGION needs at least two recorded sources")
    for r in regions:
        if not (isinstance(r.get("source"), str) and len(r["source"]) == 64 and r.get("binds")):
            raise PointerRefused("every region source needs a 64-hex sha256 and the regions it binds")
    if not sa.get("record"):
        raise PointerRefused("source_authority must cite its record")


def build(current: str, links, reason: str, source_authority=None, supersedes=None) -> dict:
    sa = source_authority or SOURCE_AUTHORITY_AUDIT_2026_10_15
    validate_source_authority(sa)
    cur_sha = sha(Path(current))
    if cur_sha is None:
        raise PointerRefused("current is not on disk: %s" % current)
    chain = list(links)
    if not any(l["sha256"] == cur_sha for l in chain):
        raise PointerRefused("current (%s) is not a link of the chain" % cur_sha[:12])
    return {"schema": SCHEMA, "current": current.replace("\\", "/"), "current_sha256": cur_sha, "promoted_utc": None, "supersedes": supersedes,
            "scope": "SHIP CANDIDATE LINEAGE ONLY. Not a promotion of any master and not a visual approval.", "reason": reason,
            "source_authority": sa, "chain": chain, "still_open": {}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("verb", choices=["write"])
    ap.add_argument("out")
    ap.add_argument("--current", required=True)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--link", action="append", required=True)
    ap.add_argument("--supersedes")
    a = ap.parse_args(argv)
    links = [link(*x.split("|")) for x in a.link]
    doc = build(a.current, links, a.reason, supersedes=a.supersedes)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"out": a.out, "current_sha256": doc["current_sha256"], "links": len(links)}))


if __name__ == "__main__":
    main()
