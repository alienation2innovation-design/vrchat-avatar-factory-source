"""Z2c: pack fidelity is a GATE, not a note (SR-16).

    python -m tools.phase.pack_fidelity check <manifest.json> [--record <fidelity.json>]

A candidate may be QUEUED for Gary only when it carries, in the same build, a reference comparison against ITS bound authority and that comparison names no open deviation:

  * every garment and accessory piece is judged against its own approved pack sheet (full piece and close-up, at inspection resolution);
  * body regions are judged against the bound generation's OUTPUT (the vault mesh / textured renders), e.g. the arm_proportions table;
  * any deviation the judge or the builder can name -- silhouette, placement, proportion, ornament -- is an entry with status DEVIATION.  A deviation in the list is a FAILED gate, never a footnote;
  * no `reference_comparison` in the record -> the queue refuses.

The record is `provenance.reference_comparison` in the manifest (a path to the JSON below) or the `--record` file:

  {"schema": "af-reference-comparison/1", "candidate": "<id>",
   "anatomy": {"authority": "<output reference path + sha256>", "instrument": "tools/phase/arm_proportions.py", "verdict": "PASS|FAIL", "evidence": "<path>"},
   "garments": [{"piece": "trousers", "sheet": "refined/B2_trousers.jpg", "views": ["full", "closeup"], "resolution": "inspection", "verdict": "PASS|FAIL", "evidence": "<path>",
                 "deviations": [{"aspect": "silhouette|placement|proportion|ornament", "note": "..."}]}]}

`queue_problems` returns the list of reasons the queue must refuse; empty means the comparison is present and clean.  It never PASSes on absence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ASPECTS = ("silhouette", "placement", "proportion", "ornament")


HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve(repo, rel):
    """A recorded path resolves only to an existing, non-empty file under the repo (or an absolute path that exists)."""
    if not rel or not isinstance(rel, str):
        return None
    p = Path(rel)
    p = p if p.is_absolute() else Path(repo) / p
    return p if p.is_file() and p.stat().st_size > 0 else None


def _bound_file(out, who, what, rel, sha, repo):
    """A file named in the record must RESOLVE and, when a sha256 is recorded, MATCH it; a record that names no hash is not bound (Astra P1: a fabricated-shaped record named paths that did not exist)."""
    p = _resolve(repo, rel)
    if p is None:
        out.append("%s: %s %r does not resolve to an existing file" % (who, what, rel))
        return
    if not sha or not HEX64.match(str(sha)):
        out.append("%s: %s names no sha256 (an unbound file proves nothing)" % (who, what))
    elif _sha256(p) != sha:
        out.append("%s: %s sha256 does not match the file on disk" % (who, what))


def queue_problems(record, repo=REPO, expected_pieces=None, candidate_sha256=None) -> list:
    """The reasons the queue must refuse (empty = open).  SR-16 as an instrument, not a form: evidence files resolve and match their hashes, the record binds the candidate's hash, every piece the candidate CONTAINS
    has its own comparison (an empty or short list refuses), each comparison names its views, judge and piece hash.  `expected_pieces` is the candidate's piece inventory (never inferred from the record itself)."""
    out = []
    if not record or not isinstance(record, dict) or record.get("schema") != "af-reference-comparison/1":
        return ["no reference_comparison in the manifest (SR-16: every queued candidate carries a reference comparison against its bound authority, run in the same build)"]
    if not record.get("candidate_sha256") or not HEX64.match(str(record.get("candidate_sha256"))):
        out.append("record: not bound to a candidate sha256")
    elif candidate_sha256 and record["candidate_sha256"] != candidate_sha256:
        out.append("record: candidate sha256 %s... is not the candidate being queued (%s...)" % (record["candidate_sha256"][:12], candidate_sha256[:12]))
    an = record.get("anatomy")
    if not an or not an.get("evidence") or not (an.get("authority_path") or an.get("authority")):
        out.append("anatomy: no comparison against the bound generation's OUTPUT (authority and evidence are required)")
    else:
        _bound_file(out, "anatomy", "authority", an.get("authority_path"), an.get("authority_sha256"), repo)
        _bound_file(out, "anatomy", "evidence", an.get("evidence"), an.get("evidence_sha256"), repo)
        if an.get("verdict") != "PASS":
            out.append("anatomy: verdict %r against %s" % (an.get("verdict"), an.get("authority")))
    for d in (an or {}).get("deviations") or []:
        out.append("anatomy: DEVIATION (%s) %s" % (d.get("aspect", "?"), d.get("note", "")))
    garments = record.get("garments")
    if garments is None:
        out.append("garments: no per-piece pack comparison")
        garments = []
    if expected_pieces is None:
        out.append("garments: no piece inventory supplied: completeness cannot be confirmed (an empty or short list must not pass)")
    else:
        got = [g.get("piece") for g in garments]
        for miss in sorted(set(expected_pieces) - set(got)):
            out.append("garments: the candidate contains %r but the record has no comparison for it" % miss)
        for extra in sorted(set(got) - set(expected_pieces)):
            out.append("garments: a comparison for %r, which is not in the candidate's piece inventory" % extra)
        if len(got) != len(set(got)):
            out.append("garments: a piece is compared twice")
    for g in garments:
        name = g.get("piece", "?")
        _bound_file(out, name, "pack sheet", g.get("sheet"), g.get("sheet_sha256"), repo)
        _bound_file(out, name, "evidence", g.get("evidence"), g.get("evidence_sha256"), repo)
        ip = _resolve(repo, g.get("board_identity"))                                   # AC-2.5: the evidence board must be a PRODUCTION full-material render bound to this piece (a diagnostic cannot satisfy the slot)
        if ip is None:
            out.append("%s: no render identity (board_identity) beside the evidence board" % name)
        else:
            from tools.phase import render_identity as RI
            out += ["%s: %s" % (name, x) for x in RI.board_problems(json.loads(ip.read_text(encoding="utf-8")), g.get("piece_sha256"), g.get("evidence_sha256"))]
        if not g.get("piece_sha256") or not HEX64.match(str(g.get("piece_sha256"))):
            out.append("%s: names no piece sha256 (the comparison is not bound to the piece that was fitted)" % name)
        if len(g.get("views") or []) < 2:
            out.append("%s: fewer than two named views (full and close-up are the minimum)" % name)
        if not g.get("judge"):
            out.append("%s: no judge identity" % name)
        if g.get("resolution") != "inspection":
            out.append("%s: not judged at inspection resolution" % name)
        for d in g.get("deviations") or []:
            out.append("%s: DEVIATION (%s) %s" % (name, d.get("aspect", "?"), d.get("note", "")))
        if g.get("verdict") != "PASS":
            out.append("%s: verdict %r against %s" % (name, g.get("verdict"), g.get("sheet")))
        elif g.get("deviations"):
            out.append("%s: verdict PASS but deviations are listed (a listed deviation is a failed gate)" % name)
    return sorted(set(out), key=out.index)


def load_record(manifest_path, record_path=None):
    if record_path:
        return json.loads(Path(record_path).read_text(encoding="utf-8"))
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    ref = (m.get("provenance") or {}).get("reference_comparison")
    if isinstance(ref, str):
        p = Path(ref)
        p = p if p.is_absolute() else REPO / p
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return ref


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("verb", choices=["check"])
    ap.add_argument("manifest")
    ap.add_argument("--record", default=None)
    ap.add_argument("--pieces", default=None, help="comma-separated piece inventory of the candidate (default: manifest['pieces'])")
    ap.add_argument("--candidate-sha256", default=None)
    a = ap.parse_args(argv)
    m = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    pieces = a.pieces.split(",") if a.pieces else m.get("pieces")
    probs = queue_problems(load_record(a.manifest, a.record), REPO, pieces, a.candidate_sha256 or m.get("candidate_sha256"))
    print(json.dumps({"queue": "REFUSED" if probs else "OPEN", "problems": probs}, indent=1))
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
