"""Worn-session failures -> the ONE append-only defect store (contracts/pipeline/defect-records.jsonl), for any avatar.

    python -B -m tools.af.runtime_defects ingest --observation avatar-projects/<product>/ship/<tag>-runtime-observation.json [--dry-run]

Why (independent audit, 2026-11-21): a person wore a candidate, reported failures, and the live finish frontier still listed only older items, because a runtime
observation was a prose record no reader derived work from.  This turns each failure the observation DECLARES into an `open` event of the existing store, through the
existing validator (tools.phase.repair_cycle.append_event).  It is not a second memory: the inventory, finish status and the mission read the same store as before.

The observation record (`af-runtime-observation/1`) must carry `failures`: a list of
    {defect_id, component, region, state: "reported" | "visibly_demonstrated", words: <a verbatim part of the wearer's own words in the record>,
     closing_features: [<gate features whose worn PASS would answer it, e.g. "hands", "motion", "release">],
     symptom, unknown_causes [..], rejected_methods [..], carry_forward [..], evidence_needed [..], hypotheses [..]}
and `observed_utc` (when it was worn: a later result is ordered against it).
Nothing is inferred: a failure that is not declared is not opened, and an observation with no failures opens nothing.

Refused (ValueError; nothing appended) when the record is malformed or misbound: wrong schema; the candidate is not `<product>-ship-<tag>` with a ship pointer; the
pointer's source bytes cannot be established; no 64-hex bundle hash; a screenshot missing or not the recorded bytes; `words` not found in the wearer's recorded words
(a quote cannot be invented); an unknown state; no `observed_utc`; `closing_features` empty, unknown to the gate, or naming a diagnostic scope.  Idempotent: a failure already opened from the same observation bytes is skipped.

What a row means: the failure was OBSERVED on that avatar and bundle.  It is bound to the source bytes the avatar was built from, so every later build of the same
bytes and every recorded successor carries it until it is closed.  Its cause may be unknown.  It is closed only by a recorded, non-diagnostic worn PASS of the avatar
being asked about (factory.avatar.defect_inventory.runtime_closure_problems): never by a declaration, a measurement or an Editor pose."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.phase import repair_cycle as RC  # noqa: E402

SCHEMA = "af-runtime-observation/1"
STATES = ("reported", "visibly_demonstrated")
OWNER = "Lead (runtime evidence from a worn session; not dispatchable)"


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _is_sha(s):
    return isinstance(s, str) and len(s) == 64 and set(s) <= set("0123456789abcdef")


def _pointer_source(repo, product, tag):
    """the source sha256 the ship pointer of one tag names (the bytes the avatar was built from); raises when it cannot be established"""
    f = Path(repo) / "avatar-projects" / product / "ship" / ("SHIP-CANDIDATE-%s.json" % tag)
    if not f.is_file():
        raise ValueError("no ship pointer for %s-ship-%s (%s)" % (product, tag, f.name))
    sha = json.loads(f.read_text(encoding="utf-8")).get("current_sha256")
    if not _is_sha(sha):
        raise ValueError("the ship pointer of %s does not name its source bytes (current_sha256)" % tag)
    return sha


def _bound_source(repo, product, tag, cand, doc):
    """The source bytes the WORN build was made from, established by the gate's own receipt for the candidate id the observation names (review R2 at 1b9f0bc3: a
    64-hex bundle and the pointer's current hash were taken on their word, so another build's bundle, or a pointer changed later, could be bound to the observation).
    The receipt (factory.avatar.humantest.load_receipt) must exist, belong to this avatar, carry THIS bundle and name its source; the ship pointer must still name the
    same source.  A conflict is a refusal, never a choice between the two.  No diagnostic verdict is required: a receipt records what was built and offered to be
    worn, not that a session was completed."""
    cid = str(doc.get("gate_candidate_id") or "")
    if not cid.startswith(cand + ":"):
        raise ValueError("the observation names no gate candidate id of %s: which build was worn is not established" % cand)
    from factory.avatar import humantest as _ht
    receipt = _ht.load_receipt(repo, cand, cid)
    if not isinstance(receipt, dict) or receipt.get("avatar_id") != cand:
        raise ValueError("no gate receipt of %s exists for %s: the worn build cannot be established from the observation alone" % (cand, cid))
    if (receipt.get("candidate") or {}).get("bundle_sha256") != doc["bundle_sha256"]:
        raise ValueError("the observation's bundle is not the bundle the gate receipt of that candidate id binds: conflicting evidence, nothing is recorded")
    src = (receipt.get("source") or {}).get("source_sha256")
    if not _is_sha(src) or not src.startswith(cid.split(":")[3] if len(cid.split(":")) > 3 else "?"):
        raise ValueError("the gate receipt does not name the source bytes of the worn build")
    if _pointer_source(repo, product, tag) != src:
        raise ValueError("the ship pointer of %s now names other source bytes than the worn build's receipt: conflicting evidence, nothing is recorded" % tag)
    return src


def _lineage(repo, product, doc):
    """the record's own `lineage`, else the ONE lineage the product's existing defect rows use; two or none is a refusal, never a guess"""
    if str(doc.get("lineage") or "").strip():
        return doc["lineage"]
    seen = sorted({r.get("lineage") for r in _rows(repo) if r.get("schema") == RC.SCHEMA_V2 and r.get("product") == product and r.get("lineage")})
    if len(seen) != 1:
        raise ValueError("the observation names no lineage and the store does not settle it for %s (%d lineages)" % (product, len(seen)))
    return seen[0]


def plan(repo, observation_path, snapshot=False):
    """The `open` events one observation record declares, validated but NOT appended.  -> (events, skipped_ids).  Raises ValueError on a malformed or misbound record."""
    repo = Path(repo)
    op = Path(observation_path)
    op = op if op.is_absolute() else repo / op
    raw = op.read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise ValueError("the observation record is not readable JSON: %s" % exc)
    if doc.get("schema") != SCHEMA:
        raise ValueError("not an %s record" % SCHEMA)
    cand = str(doc.get("candidate") or "")
    if "-ship-" not in cand:
        raise ValueError("the observation does not name a ship candidate (<product>-ship-<tag>)")
    product, tag = cand.split("-ship-", 1)
    if op.name != "%s-runtime-observation.json" % tag or op.parent != repo / "avatar-projects" / product / "ship":
        raise ValueError("the observation file is not this candidate's own record (avatar-projects/%s/ship/%s-runtime-observation.json)" % (product, tag))
    lineage = _lineage(repo, product, doc)
    if not _is_sha(doc.get("bundle_sha256")):
        raise ValueError("the observation names no worn bundle (bundle_sha256)")
    sha = _bound_source(repo, product, tag, cand, doc)
    words = [w for w in doc.get("gary_verbatim") or doc.get("wearer_verbatim") or [] if isinstance(w, str)]
    if not words:
        raise ValueError("the observation holds none of the wearer's own words")
    when = str(doc.get("observed_utc") or "")
    try:
        from datetime import datetime
        datetime.fromisoformat(when.replace("Z", "+00:00"))
        if not when.endswith("Z"):
            raise ValueError
    except ValueError:
        raise ValueError("the observation needs observed_utc (ISO, ending in Z): a later worn result is ordered against it")
    from factory.avatar import humantest as _ht
    judging = {k for k, v in _ht.FEATURES.items() if not v.get("diagnostic")}
    failures = doc.get("failures")
    if not isinstance(failures, list):
        raise ValueError("the observation declares no `failures` list: nothing is inferred from its prose")
    shots = []
    for s in doc.get("screenshots") or []:
        base = Path(s.get("path") or "") if s.get("path") else Path(str(doc.get("evidence_dir") or "")) / str(s.get("file") or "")
        base = base if base.is_absolute() else repo / base
        if not base.is_file() or _sha_file(base) != s.get("sha256"):
            raise ValueError("a screenshot of the observation is missing or is not the recorded bytes: %s" % (s.get("file") or s.get("path")))
        shots.append({"path": str(base).replace("\\", "/"), "sha256": s["sha256"]})
    osha = hashlib.sha256(raw).hexdigest()
    obs_ref = {"path": str(op.relative_to(repo)).replace("\\", "/"), "sha256": osha}
    if snapshot:
        # The record a defect row cites must stay the bytes that were read.  The observation file itself may later be corrected, so the row cites a content-addressed
        # copy beside it (observations/<tag>-<sha12>.json); a corrected record gets its own copy and the earlier one still matches its hash.
        snap = op.parent / "observations" / ("%s-%s.json" % (tag, osha[:12]))
        if not snap.is_file():
            snap.parent.mkdir(parents=True, exist_ok=True)
            snap.write_bytes(raw)
        if hashlib.sha256(snap.read_bytes()).hexdigest() != osha:
            raise ValueError("the kept copy of this observation (%s) is not the bytes that were read" % snap.name)
        obs_ref = {"path": str(snap.relative_to(repo)).replace("\\", "/"), "sha256": osha}
    existing = [r for r in _rows(repo) if r.get("event") == "open" and r.get("product") == product and r.get("schema") == RC.SCHEMA_V2]
    from factory.avatar import requirements as _rq
    events, skipped = [], []
    for f in failures:
        if not isinstance(f, dict):
            raise ValueError("a failure entry is not an object")
        for k in ("defect_id", "component", "region", "symptom", "words"):
            if not str(f.get(k) or "").strip():
                raise ValueError("a failure entry lacks %s" % k)
        if f.get("state") not in STATES:
            raise ValueError("failure %s: state is one of %s" % (f["defect_id"], ", ".join(STATES)))
        cf = f.get("closing_features")
        if not isinstance(cf, list) or not cf or any(x not in judging for x in cf):
            raise ValueError("failure %s: closing_features must name gate features that judge it (non-diagnostic; known: %s)" % (f["defect_id"], ", ".join(sorted(judging))))
        if not any(f["words"] in w for w in words):
            raise ValueError("failure %s: its words are not part of the wearer's recorded words" % f["defect_id"])
        if any(r.get("defect_id") == f["defect_id"] and ((r.get("runtime") or {}).get("observed_on") or {}).get("observation", {}).get("sha256") == obs_ref["sha256"] for r in existing):
            skipped.append(f["defect_id"])
            continue
        views = shots if f["state"] == "visibly_demonstrated" else []
        # review R3 at 1b9f0bc3: a later observation of the SAME defect (a successor worn, or this record corrected) is an amendment of the open defect.  It keeps every
        # earlier reference and view and lists the earlier observations, so the inventory's anti-weakening check accepts it and the LATEST failure is the live one.
        prior = [r for r in existing if r.get("defect_id") == f["defect_id"] and r.get("lineage") == lineage]
        prev = prior[-1] if prior else None
        refs, history = [obs_ref], []
        if prev is not None:
            refs = list(prev.get("reference_views") or []) + [obs_ref]
            views = list(prev.get("candidate_views") or []) + [v for v in views if v not in (prev.get("candidate_views") or [])]
            prt = prev.get("runtime") or {}
            history = list(prt.get("earlier_observations") or []) + ([prt["observed_on"]] if prt.get("observed_on") else [])
        ev = {"event": "open", "defect_id": f["defect_id"], "product": product, "lineage": lineage, "component": f["component"], "region": f["region"], "kind": "technical",
              "candidate_sha256": sha, "symptom": f["symptom"], "owner": OWNER, "measured": {}, "hypotheses": list(f.get("hypotheses") or []), "dependencies": [],
              "reference_views": refs, "candidate_views": views,
              "authority": {"scope": "runtime observation; evidence and repair remain within the Lead's existing authority; no approval, successor or test is authorized by this row",
                            "citation": "%s, wearing %s (%s): \"%s\"" % (doc.get("wearer") or "Gary", cand, doc.get("date"), f["words"])},
              "closure_criterion": {"text": "the wearer no longer reports this on the built avatar being judged, recorded as a non-diagnostic worn PASS of that exact avatar",
                                    "requires_runtime_evidence": True, "requires_visual_review": True},
              "runtime": {"state": f["state"], "closing_features": list(cf), "earlier_observations": history,
                          "observed_on": {"avatar_id": cand, "bundle_sha256": doc["bundle_sha256"], "gate_candidate_id": doc.get("gate_candidate_id"), "observed_utc": when, "observation": obs_ref},
                          "cause": "UNKNOWN" if not f.get("demonstrated_cause") else f["demonstrated_cause"], "unknown_causes": list(f.get("unknown_causes") or []),
                          "rejected_methods": list(f.get("rejected_methods") or []), "carry_forward": list(f.get("carry_forward") or []), "evidence_needed": list(f.get("evidence_needed") or [])}}
        RC.validate_event(ev, repo)
        if prev is not None:
            from factory.avatar import defect_inventory as _di
            loosened = _rq.amendment_problems(_rq.requirement(prev), _rq.requirement(ev)) + _di.runtime_amendment_problems(prev, ev)
            if (prev.get("closure_criterion") or {}).get("requires_runtime_evidence") is not True:
                loosened.append("the existing defect %s is not a runtime defect: a worn observation does not rewrite it" % f["defect_id"])
            if loosened:
                raise ValueError("failure %s cannot amend the open defect without weakening it (%s): nothing is recorded" % (f["defect_id"], "; ".join(loosened)))
        events.append(ev)
    return events, skipped


def _rows(repo):
    p = Path(repo) / RC.STORE
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def ingest(repo, observation_path, dry_run=False):
    """Append the open events of one observation.  -> {opened [...], skipped [...]}.  Everything is validated before the first append."""
    events, skipped = plan(repo, observation_path, snapshot=not dry_run)
    opened = []
    if not dry_run:
        for ev in events:
            opened.append(RC.append_event(ev, repo)["id"])
    return {"opened": opened if not dry_run else [e["defect_id"] for e in events], "skipped_already_opened": skipped, "dry_run": dry_run, "defect_ids": [e["defect_id"] for e in events]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest")
    i.add_argument("--observation", required=True); i.add_argument("--repo", default=str(REPO)); i.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        print(json.dumps(ingest(a.repo, a.observation, a.dry_run), indent=1))
    except (ValueError, RC.RepairCycleError, OSError) as exc:
        print("REFUSED: %s" % exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
