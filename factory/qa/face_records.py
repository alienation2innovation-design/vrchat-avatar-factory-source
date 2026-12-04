"""Relay region-acceptance and baseline records, and the LIVE resolvers that read them (HOST ONLY, no Blender/Unity).

Records are evidence; the resolvers DERIVE live state (record_not_live).  A row in `chronicle/relay/events.jsonl` saying "accepted" or "verified" is
never read as current: every answer is a join over the product scope, the candidate's CURRENT bytes, the standing rulings, supersession, Gary's
latest verdict for that exact hash and gate, and (for a baseline) the visual identity contract's operational state.

Event type `face_assembly_record`, discriminated by `kind`:
  verdict           actor gary, VERIFIED   Gary's answer for one gate and one exact sha256 (written ONLY by `record_gary_verdict`, a local-console ceremony)
  region_accepted   actor lead, VERIFIED   REGION_REVIEW_REQUIRED -> REGION_ACCEPTED for one side of one region packet
  baseline_review   actor lead, VERIFIED   -> COMPLETE_ASSEMBLY_REVIEW_REQUIRED (structural facts only; authority: not current/certified/promoted)
  baseline_verified actor lead, VERIFIED   COMPLETE_ASSEMBLY_REVIEW_REQUIRED -> VERIFIED_COMPLETE_BASELINE, only on Gary's APPROVE for that exact hash

Nothing here builds a face (operation `complete_face_producer` stays unavailable) and nothing here calls a synthetic control a Relay record.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from factory.chronicle.writer import Chronicle
from factory.qa import face_assembly as FA, operation_ledger as OL, packet_guard as PG

EVENT = "face_assembly_record"
APPROVE, REJECT, CHANGE = "APPROVE_VISUAL", "REJECT_VISUAL", "CHANGE_AGAIN"
VERDICTS = (APPROVE, REJECT, CHANGE)
GATE_REGION = {"left": "GATE-RELAY-REGION-LEFT-VISUAL", "right": "GATE-RELAY-REGION-RIGHT-VISUAL"}
GATE_BASELINE = "GATE-RELAY-COMPLETE-BASELINE-VISUAL"
ALL_GATES = tuple(GATE_REGION.values()) + (GATE_BASELINE,)
#: the product-neutral whole-avatar CARRIER baseline gate (factory.avatar.carrier_baseline).  The chronicle is per product, so the same name never crosses avatars.
GATE_CARRIER = "GATE-CARRIER-BASELINE-VISUAL"
#: Gary's exact visual verdict that a garment SET is a completed garment (factory.avatar.garment_construction): bound to the candidate sha256 and the garment-set digest.
GATE_GARMENT = "GATE-GARMENT-COMPLETION-VISUAL"
VERDICT_GATES = ALL_GATES + (GATE_CARRIER, GATE_GARMENT)
ADMITTERS = ("lead", "supervisor")
CONTRACT = "contracts/identity/visual/relay.json"
SIDECAR_RESULT_PASS = "FOCUSED_DIAGNOSTIC_PASS"
_HEX = set("0123456789abcdef")


class RecordRefused(Exception):
    """An operation was refused; nothing was recorded."""


def _sha(s) -> str:
    s = str(s or "").lower()
    if len(s) != 64 or set(s) - _HEX:
        raise RecordRefused(f"{str(s)[:20]!r} is not a full 64-character sha256 (a 12-character prefix is a display form)")
    return s


def _file_sha(path) -> str:
    return PG._sha256(path)


def scope(repo_root, product) -> dict:
    """{'product','lineage'} from the identity contract, never from the caller's claim."""
    from factory.chronicle import lessons
    sc = lessons.product_scope(repo_root, product)
    return {"product": sc["product"], "lineage": sc.get("current_lineage_id") or sc.get("lineage_id")}


def _chronicle(repo_root, product) -> Chronicle:
    return Chronicle(repo_root, scope(repo_root, product)["product"])


def _rel(repo_root, path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return str(p)


def _live_rows(ch: Chronicle, kind: str) -> list:
    gone = ch.superseded_ids()
    return [r for r in ch.by_type(EVENT) if r.get("kind") == kind and r.get("event_id") not in gone]


def _integrity(ch: Chronicle) -> None:
    v = ch.verify()
    if not v.get("ok"):
        raise RecordRefused(f"the chronicle failed verification (tampered {v.get('tampered_digests')}, sequence {v.get('sequence_faults')}); nothing is read as live")


# ------------------------------------------------------------------ Gary's verdict
def resolve_verdict(repo_root, product, gate, sha256) -> dict:
    """Gary's CURRENT answer for this gate and these exact bytes: VERIFIED_APPROVAL | REJECTED | SUPERSEDED | PENDING (with why and the verdict event id).

    Clauses, in order: a standing gate name; a full sha; rows bound to this gate AND this sha (any other hash or gate is invisible);
    superseded rows dropped; the LATEST row wins; actor gary, admitted by the Lead/Supervisor, status VERIFIED (a REPORTED row from a conversation is PENDING)."""
    if gate not in VERDICT_GATES:
        return {"resolution": "PENDING", "why": f"{gate!r} is not a face-assembly or carrier gate", "event_id": None}
    sha = _sha(sha256)
    ch = _chronicle(repo_root, product)
    _integrity(ch)
    rows = [r for r in ch.by_type(EVENT) if r.get("kind") == "verdict" and r.get("gate") == gate and (r.get("subject") or {}).get("sha256") == sha]
    if not rows:
        return {"resolution": "PENDING", "why": "no verdict row names this gate and these bytes", "event_id": None}
    gone = ch.superseded_ids()
    live = [r for r in rows if r.get("event_id") not in gone]
    if not live:
        return {"resolution": "SUPERSEDED", "why": "every verdict for this gate and hash was superseded", "event_id": rows[-1].get("event_id")}
    row = live[-1]
    out = {"event_id": row.get("event_id"), "seq": row.get("seq"), "decided_by": (row.get("decision") or {}).get("by"), "bindings": row.get("bindings")}
    if row.get("actor_type") != "gary":
        return {**out, "resolution": "PENDING", "why": f"the latest verdict row's actor is {row.get('actor_type')!r}, not gary"}
    if row.get("admitted_by") not in ADMITTERS:
        return {**out, "resolution": "PENDING", "why": f"admitted_by {row.get('admitted_by')!r} is not the Lead or Supervisor"}
    if row.get("status") != "VERIFIED":
        return {**out, "resolution": "PENDING", "why": f"status {row.get('status')!r}: a verdict that was REPORTED (a conversation, a transcript) is not a VERIFIED console answer"}
    verdict = (row.get("decision") or {}).get("verdict")
    if verdict == APPROVE:
        return {**out, "resolution": "VERIFIED_APPROVAL", "why": "the latest verdict for this gate and these bytes is Gary's console APPROVE_VISUAL"}
    return {**out, "resolution": "REJECTED", "why": f"the latest verdict is {verdict!r}"}


def record_gary_verdict(repo_root, product, gate, sha256, *, interactive, side=None, stdin=None, stdout=None, env=None, ancestry=None, challenge=None, bindings=None) -> dict:
    """The ONLY writer of an actor-gary row in this module: a local-console ceremony (refuses redirected stdio, agent environments and agent process ancestry)."""
    import os
    from factory.components import visual
    if not interactive:
        raise RecordRefused("the verdict ceremony runs only with --interactive at a real local console; there is no non-interactive form")
    refusals = visual.console_refusals(stdin=stdin, stdout=stdout, env=env, ancestry=ancestry)
    if refusals:
        raise RecordRefused("not an ordinary local console: " + "; ".join(refusals))
    if gate not in VERDICT_GATES:
        raise RecordRefused(f"{gate!r} is not one of {list(VERDICT_GATES)}")
    if (gate in (GATE_BASELINE, GATE_CARRIER, GATE_GARMENT)) == (side is not None):
        raise RecordRefused("a region gate needs --side and the baseline gate takes none")
    if side is not None and GATE_REGION.get(side) != gate:
        raise RecordRefused(f"gate {gate} does not belong to side {side!r}")
    sha = _sha(sha256)
    from factory.avatar import regional_authority as _RA
    partial = _RA.approval_problems(repo_root, product, sha)
    if partial:
        raise RecordRefused("regional authority: " + "; ".join(partial))
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    challenge = challenge or os.urandom(6).hex()
    bound = "".join(f"bound  : {k} = {v}\n" for k, v in sorted((bindings or {}).items()))
    stdout.write(f"\n=== RELAY FACE VERDICT (local console ceremony) ===\nproduct: {product}\ngate   : {gate}\nsha256 : {sha}\n{bound}"
                 "This records YOUR visual answer for these exact bytes only. It is not promotion, certification, publishing or a headset test.\n\n"
                 f"Type exactly one of:\n  {APPROVE} {challenge}\n  {REJECT} {challenge}\n  {CHANGE} {challenge}\n> ")
    stdout.flush()
    raw_response = (stdin.readline() or "").strip()
    parts = raw_response.split()
    if len(parts) != 2 or parts[0] not in VERDICTS or parts[1] != challenge:
        raise RecordRefused("the answer must be exactly `<APPROVE_VISUAL|REJECT_VISUAL|CHANGE_AGAIN> <challenge>`; nothing was recorded")
    from factory.chronicle.event import utc_now
    utc = utc_now()
    evidence_dir = (Path(repo_root) / "chronicle" / product /
                    "face-verdict-evidence" / sha[:16])
    evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = evidence_dir / f"response-{utc.replace(':', '')}.json"
    evidence = {
        "schema": "af-gary-console-quote/1", "product": product,
        "gate": gate, "subject_sha256": sha, "user_quote": raw_response,
        "recorded_utc": utc, "where": "local console ceremony",
    }
    evidence_path.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    evidence_rel = evidence_path.relative_to(Path(repo_root)).as_posix()
    ch = _chronicle(repo_root, product)
    event, created = ch.append(
        EVENT, actor_type="gary", status="VERIFIED", subject={"sha256": sha}, logical_key=f"verdict:{gate}:{sha}:{parts[0]}:{utc}",
        user_quote=raw_response, evidence_path=evidence_rel,
        kind="verdict", gate=gate, side=side, evidence_source="RUNTIME_LOG", bindings=bindings,
        decision={"verdict": parts[0], "by": "Gary Barrios", "utc": utc,
                  "scope": f"{gate} for these exact bytes only; not promotion, certification, publishing or a headset test."},
        admitted_by="lead")
    return {"event_id": event["event_id"], "created": created, "verdict": parts[0], "resolution": resolve_verdict(repo_root, product, gate, sha)["resolution"]}


# ------------------------------------------------------------------ region acceptance (REGION_REVIEW_REQUIRED -> REGION_ACCEPTED)
def approved_source(repo_root) -> dict:
    """{'path','sha256'} of the approved Meshy source, proven against its CURRENT bytes: the contract's declared path must resolve to a file whose sha256 is the declared one.
    A missing or changed source raises RecordRefused, so it voids everything that depends on it (the declared hash alone is a claim, not a source)."""
    try:
        decl = json.loads((Path(repo_root) / CONTRACT).read_text("utf-8"))["source"]
        path, sha = decl["path"], _sha(decl["sha256"])
    except (OSError, KeyError, ValueError, RecordRefused) as exc:
        raise RecordRefused(f"the approved source cannot be read from the visual identity contract: {exc}") from exc
    f = Path(repo_root) / path
    if not f.is_file():
        raise RecordRefused(f"the approved Meshy source bytes are missing at {path}: UNMEASURED")
    got = _file_sha(f)
    if got != sha:
        raise RecordRefused(f"the approved Meshy source at {path} hashes {got[:12]}, not the declared {sha[:12]}: the bytes changed")
    return {"path": path, "sha256": sha}


def _contract_source(repo_root) -> str:
    return approved_source(repo_root)["sha256"]


def region_packet_state(repo_root, product, packet) -> dict:
    """The LIVE state of a region packet file: {'state', 'problems', 'sha256', 'marker', 'sidecar'}.  FOCUSED_DIAGNOSTIC_PASS entails REGION_REVIEW_REQUIRED
    (automatic, and only 'ready for human review'); REGION_ACCEPTED is NEVER derived from the packet, only from a live acceptance record."""
    p = Path(packet)
    problems = []
    if not p.is_file():
        return {"state": "MISSING", "problems": [f"{packet} is not a file"], "sha256": None, "marker": None, "sidecar": None}
    sha = _file_sha(p)
    marker = PG.read_marker(p)
    side_doc = None
    sc = p.parent / PG.SIDECAR
    if sc.is_file():
        try:
            side_doc = json.loads(sc.read_text("utf-8"))
        except ValueError:
            problems.append("region-packet.json is not valid JSON")
    if not marker:
        problems.append("not a REGION_ONLY packet (no GLB marker)")
    if not side_doc:
        problems.append("no region-packet.json sidecar: the final result kind is unknown")
    else:
        problems += [f"sidecar schema: {m}" for m in FA.validate(side_doc, "region-packet")]
        if side_doc.get("result_kind") != SIDECAR_RESULT_PASS:
            problems.append(f"result_kind is {side_doc.get('result_kind')!r}, not {SIDECAR_RESULT_PASS}")
        if side_doc.get("candidate_sha256") and side_doc["candidate_sha256"] != sha:
            problems.append("the sidecar's candidate_sha256 is not these bytes")
        if side_doc.get("synthetic_control"):
            problems.append("a synthetic control is never Relay evidence")
    ruled = PG.rejection_ruling(repo_root, product, sha)
    if ruled:
        problems.append(f"{ruled.get('ruling')}: {ruled.get('basis', '')}".rstrip(": "))
    from factory.qa import approval_readiness
    readiness = approval_readiness.status(repo_root, product, sha, "face-region")
    # Structural acceptance and actual Gary verdicts remain readable. A focused
    # PASS alone must not solicit a human approval.
    return {"state": ("REGION_REVIEW_REQUIRED" if readiness["approval_request_allowed"] else readiness["state"]) if not problems else "NOT_REVIEWABLE",
            "problems": problems, "sha256": sha, "marker": marker, "sidecar": side_doc,
            "approval_readiness": readiness, "diagnostic_viewable": True}


def region_accept(repo_root, product, packet, *, side) -> tuple:
    """REGION_REVIEW_REQUIRED -> REGION_ACCEPTED for ONE side: requires Gary's live VERIFIED_APPROVAL for exactly this packet hash and that side's gate."""
    if side not in GATE_REGION:
        raise RecordRefused(f"side must be one of {sorted(GATE_REGION)}")
    sc = scope(repo_root, product)
    st = region_packet_state(repo_root, product, packet)
    if st["problems"]:
        raise RecordRefused("the packet is not reviewable: " + "; ".join(st["problems"]))
    sidecar = st["sidecar"]
    if side not in sidecar["authored_sides"]:
        raise RecordRefused(f"the packet authored {sidecar['authored_sides']}, not {side!r}")
    if sidecar["source_sha256"] != _contract_source(repo_root):
        raise RecordRefused("the packet's source_sha256 is not the approved Meshy source in the visual identity contract")
    if not sidecar.get("control_set_hash"):
        raise RecordRefused("the packet carries no frozen control_set_hash")
    sha = st["sha256"]
    v = resolve_verdict(repo_root, product, GATE_REGION[side], sha)
    if v["resolution"] != "VERIFIED_APPROVAL":
        raise RecordRefused(f"no live VERIFIED_APPROVAL from Gary for this packet and {GATE_REGION[side]}: {v['resolution']} ({v['why']})")
    record = {"schema": "region-acceptance/1", "state": "REGION_ACCEPTED", "product": sc["product"], "lineage": sc["lineage"], "side": side,
              "packet_sha256": sha, "source_sha256": sidecar["source_sha256"], "control_set_hash": sidecar["control_set_hash"],
              "verdict_ref": v["event_id"], "superseded_by": None, "synthetic_control": False}
    bad = FA.validate(record, "region-acceptance")
    if bad:
        raise RecordRefused("region-acceptance/1 refused its own record: " + "; ".join(bad))
    ch = _chronicle(repo_root, product)
    return ch.append(EVENT, actor_type="lead", status="VERIFIED", subject={"sha256": sha}, logical_key=f"region_accepted:{side}:{sha}",
                     kind="region_accepted", record=record, packet_path=_rel(repo_root, packet), admitted_by="lead")


def resolve_region_acceptance(repo_root, product, side, packet_sha256) -> dict:
    """Is this exact packet CURRENTLY region-accepted for `side`?  {'accepted': bool, 'why': [...], 'record': dict|None}.  Every clause is a live join."""
    sha = _sha(packet_sha256)
    sc = scope(repo_root, product)
    ch = _chronicle(repo_root, product)
    _integrity(ch)
    rows = [r for r in _live_rows(ch, "region_accepted") if (r.get("subject") or {}).get("sha256") == sha and (r.get("record") or {}).get("side") == side]
    if not rows:
        return {"accepted": False, "why": ["no live region_accepted record for this packet hash and side"], "record": None, "packet_path": None}
    row = rows[-1]
    rec, why = row.get("record") or {}, []
    why += [f"record schema: {m}" for m in FA.validate(rec, "region-acceptance")]
    if rec.get("product") != sc["product"] or rec.get("lineage") != sc["lineage"]:
        why.append(f"record is for {rec.get('product')}/{rec.get('lineage')}, not {sc['product']}/{sc['lineage']}")
    if rec.get("synthetic_control"):
        why.append("a synthetic control is never Relay evidence")
    path = Path(repo_root) / str(row.get("packet_path") or "")
    if not path.is_file():
        why.append("the packet file is gone: staleness UNMEASURED")
    else:
        st = region_packet_state(repo_root, product, path)
        if st["sha256"] != sha:
            why.append("stale: the packet's current bytes are not the accepted bytes")
        why += st["problems"]
        if st["sidecar"] and (st["sidecar"].get("source_sha256") != rec.get("source_sha256") or st["sidecar"].get("control_set_hash") != rec.get("control_set_hash")):
            why.append("the packet's source or control set differs from the accepted record")
    v = resolve_verdict(repo_root, product, GATE_REGION[side], sha)
    if v["resolution"] != "VERIFIED_APPROVAL" or v["event_id"] != rec.get("verdict_ref"):
        why.append(f"Gary's current verdict is {v['resolution']} (event {v.get('event_id')}), not the approval this record cites ({rec.get('verdict_ref')})")
    try:
        if rec.get("source_sha256") != _contract_source(repo_root):
            why.append("the accepted source is not the approved Meshy source")
    except RecordRefused as exc:
        why.append(str(exc))
    return {"accepted": not why, "why": why, "record": rec if not why else None, "packet_path": row.get("packet_path")}


# ------------------------------------------------------------------ trusted operations: a receipt is a CLAIM; only a registered tool's operation record plus recomputation makes it evidence
PRODUCER_STAGE = "relay_baseline_assemble"
FIDELITY_STAGE = "relay_baseline_fidelity"
ASSEMBLY_CONTRACT = "contracts/assembly/relay-face-assembly.json"
REGISTRY = OL.REGISTRY
_UNAVAILABLE_OP = {"producer": "complete_face_producer", "fidelity": "fidelity_measurement_tool"}
_canon_sha = OL.canon_sha
_code_sha = OL.code_sha
registered_tools = OL.registered_tools


def _iterations(repo_root, product) -> list:
    from factory.chronicle import iteration as IT
    return IT.iterations(repo_root, product)


def _interface_allowlist(repo_root) -> set:
    doc = json.loads((Path(repo_root) / ASSEMBLY_CONTRACT).read_text("utf-8"))
    return {str(x["sha256"]).lower() for x in doc.get("interface_inputs", [])}


def require_trusted_tool(repo_root, kind) -> None:
    """Raise OperationUnavailable (naming the gap) while no tool of this kind is registered.  Used by the recording entry points."""
    state = OL.registry_state(repo_root)
    if state["problem"]:
        raise RecordRefused(state["problem"])
    if not [t for t in state["tools"] if t["kind"] == kind]:
        from factory.qa import operations
        operations.require(_UNAVAILABLE_OP[kind])


def _load_json_file(path, schema_name):
    p = Path(path)
    if not p.is_file():
        return None, None, [f"{path} is not a file"]
    raw = p.read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except ValueError:
        return None, None, [f"{path} is not valid JSON"]
    return doc, hashlib.sha256(raw).hexdigest(), [f"{schema_name} schema: {m}" for m in FA.validate(doc, schema_name)]


def _iteration_problems(repo_root, product, plan_id, writer_id, source_sha) -> list:
    """Validate the plan/writer RECEIPTS themselves, not the existence of two ids: intact (not tampered, not legacy), this product and lineage, plan kind with the writer as its
    child, the writer carrying exactly its plan's authority, and the plan bound to NONE or the approved source."""
    from factory.chronicle import iteration as IT
    sc = scope(repo_root, product)
    try:
        its = {d["iteration_id"]: d for d in _iterations(repo_root, product)}
    except Exception as exc:
        return [f"iteration records cannot be read: {exc}"]
    plan, writer = its.get(plan_id), its.get(writer_id)
    out = []
    for label, d in (("plan", plan), ("writer", writer)):
        if d is None:
            out.append(f"{label} {plan_id if label == 'plan' else writer_id!r} is not a recorded iteration")
            continue
        if d.get("state") not in (IT.OPEN, IT.CLOSED):
            out.append(f"{label} {d.get('iteration_id')} is {d.get('state')}, not an intact OPEN/CLOSED receipt")
        if d.get("product") != sc["product"] or d.get("lineage_id") != sc["lineage"]:
            out.append(f"{label} {d.get('iteration_id')} is for {d.get('product')}/{d.get('lineage_id')}, not {sc['product']}/{sc['lineage']}")
        if d.get("kind") != label:
            out.append(f"{d.get('iteration_id')} is a {d.get('kind')} iteration, not a {label}")
        if not str(d.get("scope") or "").strip():
            out.append(f"{label} {d.get('iteration_id')} records no scope")
    if plan and writer:
        if writer.get("parent") != plan_id:
            out.append(f"writer {writer_id} is not a child of plan {plan_id}")
        drift = [f for f in IT.AUTHORITY_FIELDS if writer.get(f) != plan.get(f)]
        if drift:
            out.append(f"writer {writer_id} does not carry its plan's authority ({drift} differ)")
        bound = plan.get("source_sha256")
        if bound not in (None, "NONE", source_sha):
            out.append(f"plan {plan_id} is bound to source {str(bound)[:12]}, not NONE or the approved source")
    return out


def operation_record_problems(repo_root, product, kind, ref, *, stage, operation_id, plan_id, writer_id, inputs, outputs, parameters) -> tuple:
    """(record, problems).  The operation is resolved BY OPERATION ID in the canonical ledger (`operation_ledger.resolve_completion`); the receipt's own path to a record is never followed on
    its own authority, only compared with the one the ledger bound.  The ledger verification re-checks the reviewed registry pin == current code hash == declared code hash, the launcher
    attestation, the plan/writer receipts, EXACT role sets (no missing, extra or duplicate roles), re-hashed items and the rulings join; this adds the receipt's expectations on top."""
    entry, problems = OL.resolve_completion(repo_root, product, kind, operation_id)
    if entry is None:
        return None, problems
    if entry["record"]["path"] != ref["path"] or entry["record"]["sha256"] != ref["sha256"]:
        problems.append("the receipt's operation_record is not the record the canonical completion bound")
    if entry["stage"] != stage or entry["plan_id"] != plan_id or entry["writer_id"] != writer_id:
        problems.append("the canonical completion's stage or plan/writer differ from the receipt's")
    for label, items, expected in (("input", entry["inputs"], inputs), ("output", entry["outputs"], outputs)):
        by_role = {i["role"]: i for i in items}
        for role, want in expected.items():
            if role in by_role and by_role[role]["sha256"] != want:
                problems.append(f"{label} {role!r} is {by_role[role]['sha256'][:12]}, not the bound {str(want)[:12]}")
    try:
        rec = json.loads((Path(repo_root) / entry["record"]["path"]).read_text("utf-8"))
    except (OSError, ValueError):
        return None, problems + ["the operation record cannot be read"]
    for name, want in parameters.items():
        if rec.get("parameters", {}).get(name) != want:
            problems.append(f"operation parameter {name!r} differs from the bound value")
    return rec, problems


def approved_source_sha_or_none(repo_root):
    try:
        return approved_source(repo_root)["sha256"]
    except RecordRefused:
        return None


def producer_receipt_problems(repo_root, product, receipt_path) -> tuple:
    """(receipt, receipt_sha256, problems).  Empty problems means a REGISTERED producer's operation record, re-verified now, created exactly these candidate bytes from exactly these inputs.

    A handwritten receipt - however well-formed, whatever accepted packet hashes and plan/writer ids it names - fails at the operation record unless a registered tool wrote it
    and its inputs/outputs still hash as recorded.  Also re-checked: the approved source bytes, both live REGION_ACCEPTED packets (same source and control set), the exact allow-listed
    interface, no ruled input, product and lineage, not synthetic."""
    doc, rsha, problems = _load_json_file(receipt_path, "face-producer-receipt")
    if doc is None or problems:
        return doc, rsha, problems
    sc = scope(repo_root, product)
    if doc["product"] != sc["product"] or doc["lineage"] != sc["lineage"]:
        problems.append(f"receipt is for {doc['product']}/{doc['lineage']}, not {sc['product']}/{sc['lineage']}")
    if doc["synthetic_control"]:
        problems.append("a synthetic control is never Relay evidence")
    cand = Path(repo_root) / doc["candidate_path"]
    if not cand.is_file():
        problems.append("the candidate file is gone: staleness UNMEASURED")
    elif _file_sha(cand) != doc["candidate_sha256"]:
        problems.append("stale: the candidate's current bytes are not the receipt's candidate_sha256")
    try:
        src = approved_source(repo_root)
        if doc["source_sha256"] != src["sha256"]:
            problems.append("the receipt's source is not the approved Meshy source")
    except RecordRefused as exc:
        src = None
        problems.append(str(exc))
    packet_paths = {}
    for side in ("left", "right"):
        r = resolve_region_acceptance(repo_root, product, side, doc[f"{side}_packet_sha256"])
        if not r["accepted"]:
            problems.append(f"the {side} packet {doc[f'{side}_packet_sha256'][:12]} is not currently REGION_ACCEPTED: " + "; ".join(r["why"]))
        else:
            packet_paths[side] = r["packet_path"]
            if r["record"]["source_sha256"] != doc["source_sha256"] or r["record"]["control_set_hash"] != doc["control_set_hash"]:
                problems.append(f"the {side} acceptance was made against a different source or control set than the receipt names")
    if doc["interface_sha256"].lower() not in _interface_allowlist(repo_root):
        problems.append("the interface hash is not the exact Codex-reviewed topology interface")
    allowed = {doc["source_sha256"], doc["left_packet_sha256"], doc["right_packet_sha256"], doc["interface_sha256"], doc["control_set_hash"]}
    for item in doc["inputs"]:
        h = item["sha256"].lower()
        if h not in allowed:
            problems.append(f"input {item['role']!r} {h[:12]} is not one of the bound source, packets, control set or interface")
        if PG.rejection_ruling(repo_root, product, h):
            problems.append(f"input {item['role']!r} {h[:12]} carries a standing refusal ruling")
    for h in (doc["interface_sha256"], doc["left_packet_sha256"], doc["right_packet_sha256"]):
        if PG.rejection_ruling(repo_root, product, h):
            problems.append(f"{h[:12]} carries a standing refusal ruling")
    op = doc["operation"]
    if op["stage"] != PRODUCER_STAGE:
        problems.append(f"operation stage is {op['stage']!r}, not {PRODUCER_STAGE!r}")
    _rec, op_problems = operation_record_problems(
        repo_root, product, "producer", doc["operation_record"], stage=PRODUCER_STAGE, operation_id=op["operation_id"], plan_id=op["plan_id"], writer_id=op["writer_id"],
        inputs={"source": doc["source_sha256"], "left_packet": doc["left_packet_sha256"], "right_packet": doc["right_packet_sha256"], "interface": doc["interface_sha256"]},
        outputs={"candidate": doc["candidate_sha256"]}, parameters={"control_set_hash": doc["control_set_hash"]})
    problems += [f"operation record: {m}" for m in op_problems]
    from factory.qa import face_producer_record      # lazily: the Option B binding checks (source path, index maps, registration, protected-region proof, interface role)
    problems += [f"receipt binding: {m}" for m in face_producer_record.receipt_extension_problems(repo_root, receipt_path)]
    if _rec is not None:
        out = {o["role"]: o for o in _rec["outputs"]}
        if "candidate" in out and (Path(repo_root) / out["candidate"]["path"]).resolve() != cand.resolve():
            problems.append("operation record: the candidate output is at a different path than the receipt's candidate_path")
    return doc, rsha, problems


def fidelity_receipt_problems(repo_root, product, receipt_path) -> tuple:
    """(receipt, receipt_sha256, problems) for the exact-candidate fidelity receipt (face-fidelity-receipt/2).

    There are NO caller-supplied verdict booleans: pass/fail is RECOMPUTED here from numeric measurements against the contract's frozen thresholds.  Re-read now: the operational contract and
    its thresholds; the approved source's current bytes; the capture manifest's bytes AND its recorded source hashes (start and end equal the approved source's, unchanged); the camera set;
    every source and candidate capture file re-hashed (and the source captures cross-checked against the manifest's own image hashes); the candidate's current bytes; and a REGISTERED
    fidelity tool's operation record that bound all of them and produced exactly this evidence."""
    from factory.qa import face_appearance, face_fidelity
    doc, rsha, problems = _load_json_file(receipt_path, "face-fidelity-receipt")
    if doc is None or problems:
        return doc, rsha, problems
    sc = scope(repo_root, product)
    if doc["product"] != sc["product"] or doc["lineage"] != sc["lineage"]:
        problems.append(f"receipt is for {doc['product']}/{doc['lineage']}, not {sc['product']}/{sc['lineage']}")
    if doc["synthetic_control"]:
        problems.append("a synthetic control is never Relay evidence")
    try:
        contract = face_fidelity.load_contract(Path(repo_root) / CONTRACT, operational=True)
    except face_fidelity.ContractDraftRefused as exc:
        return doc, rsha, problems + [f"source fidelity is UNMEASURED: {exc}"]
    except (OSError, ValueError) as exc:
        return doc, rsha, problems + [f"the visual identity contract cannot be read: {exc}"]
    tc = doc.get("threshold_class")                                     # the receipt must NAME the class it was judged under; the reader judges under exactly that class
    try:
        contract = face_fidelity.select_threshold_class(contract, (tc or {}).get("name") if isinstance(tc, dict) else None)
    except face_fidelity.FidelityRefused as exc:
        return doc, rsha, problems + [f"the receipt's threshold class cannot be used: {exc}"]
    if contract["threshold_class"] != tc:
        problems.append("the contract's current limits for the receipt's threshold class are not the ones the measurement used (class hash differs)")
    try:
        src = approved_source(repo_root)
    except RecordRefused as exc:
        return doc, rsha, problems + [str(exc)]
    if doc["source"]["sha256"] != src["sha256"]:
        problems.append("the receipt's source is not the approved Meshy source")
    cand = Path(repo_root) / doc["candidate"]["path"]
    if not cand.is_file():
        problems.append("the candidate file is gone: staleness UNMEASURED")
    elif _file_sha(cand) != doc["candidate"]["sha256"]:
        problems.append("stale: the candidate's current bytes are not the measured bytes")
    th = contract.get("thresholds")
    if not th:
        problems.append("the operational contract carries no frozen thresholds")
        th = {}
    if _canon_sha(th) != doc["thresholds_sha256"] or doc["thresholds"] != th:
        problems.append("the frozen thresholds changed since the measurement")
    man = Path(repo_root) / doc["capture_manifest"]["path"]
    cams, images, mdoc = None, [], {}
    if not man.is_file():
        problems.append("the source-capture manifest is gone: UNMEASURED")
    else:
        if _file_sha(man) != doc["capture_manifest"]["sha256"]:
            problems.append("the source-capture manifest's current bytes are not the measured manifest")
        try:
            mdoc = json.loads(man.read_text("utf-8"))
        except ValueError:
            mdoc = {}
        ms = mdoc.get("source") or {}
        if not (ms.get("sha256_start") == ms.get("sha256_end") == src["sha256"]) or ms.get("unchanged") is not True:
            problems.append("the manifest is not bound to the approved source bytes (its recorded start/end hashes are not the approved source, or it did not record them unchanged)")
        cams, images = mdoc.get("cameras"), mdoc.get("images") or []
        mfz = mdoc.get("frozen") or {}
        if mfz.get("threshold_class") != (tc or {}).get("name") or mfz.get("threshold_class_sha256") != (tc or {}).get("sha256"):
            problems.append("the source captures were not frozen under the threshold class the receipt names")
        if not cams:
            problems.append("the manifest carries no camera set")
        elif _canon_sha(cams) != doc["camera_set_sha256"]:
            problems.append("the camera set changed since the measurement")
    ev = doc["evidence"]
    names = [c["name"] for c in cams] if isinstance(cams, list) else []
    got = [c["name"] for c in ev["cameras"]]
    if names and sorted(set(names) - set(got)):
        problems.append(f"the evidence does not cover the camera set (missing {sorted(set(names) - set(got))})")
    mv = th.get("matched_view_max") or {}
    from factory.qa import face_key_dispositions
    diag = face_key_dispositions.diagnostic_keys(contract)                  # hashed DIAGNOSTIC dispositions: still measured, judged by their limited replacements
    for c in ev["cameras"]:
        for label, cap in (("source", c["source_capture"]), ("candidate", c["candidate_capture"])):
            f = Path(repo_root) / cap["path"]
            if not f.is_file():
                problems.append(f"{label} capture for camera {c['name']!r} is missing: UNMEASURED")
            elif _file_sha(f) != cap["sha256"]:
                problems.append(f"{label} capture for camera {c['name']!r} changed since the measurement")
        if images and not any(i.get("camera") == c["name"] and i.get("sha256") == c["source_capture"]["sha256"] for i in images):
            problems.append(f"the source capture for camera {c['name']!r} is not one the manifest recorded")
        problems += view_limit_problems(c["name"], c["measurements"], mv, diag)
    for key, section, limit_key in (("p99_deg", "normal_continuity", "normal_p99_deg_max"), ("mismatch_fraction", "material_continuity", "material_mismatch_max")):
        v, limit = ev[section].get(key), th.get(limit_key)
        if limit is None:
            problems.append(f"the frozen thresholds define no {limit_key}")
        elif not isinstance(v, (int, float)) or isinstance(v, bool):
            problems.append(f"{section} carries no numeric {key}")
        elif v > limit:
            problems.append(f"{section} {key} {v} exceeds the frozen limit {limit} (recomputed)")
    problems += face_fidelity.registration_receipt_problems(repo_root, doc, src["sha256"])                  # the candidate was registered budget->source before measuring
    problems += face_appearance.reader_problems(repo_root, doc, contract, mdoc, man.parent, src["sha256"], src_path=Path(repo_root) / src["path"])     # appearance numbers recomputed from the bound layers (GAP-5 appearance)
    problems += face_fidelity.channel_evidence_problems(doc, contract, repo_root=repo_root, source_path=Path(repo_root) / src["path"], equivalence=mdoc.get("material_equivalence"))                                    # optimized_carrier channel limits are in the hashed class; recomputed here
    from factory.qa import face_geometry_rederive, face_local_defects, face_rim_gates
    problems += face_geometry_rederive.reader_problems(repo_root, doc, contract, mdoc, man.parent, src["sha256"])   # geometry view numbers re-derived from the bound captures (GAP-5 geometry)
    problems += face_rim_gates.reader_problems(repo_root, doc, mdoc)                                                 # the six aperture rim gates re-derived from the bound carrier + topology
    problems += face_local_defects.reader_problems(repo_root, doc, contract, mdoc, man.parent, src["sha256"])  # local-defect numbers recomputed from the four bound captures per camera
    op = doc["operation"]
    if op["stage"] != FIDELITY_STAGE:
        problems.append(f"operation stage is {op['stage']!r}, not {FIDELITY_STAGE!r}")
    _rec, op_problems = operation_record_problems(
        repo_root, product, "fidelity", doc["operation_record"], stage=FIDELITY_STAGE, operation_id=op["operation_id"], plan_id=op["plan_id"], writer_id=op["writer_id"],
        inputs={"candidate": doc["candidate"]["sha256"], "source": src["sha256"], "capture_manifest": doc["capture_manifest"]["sha256"]},
        outputs={"evidence": _canon_sha(ev)}, parameters={"thresholds_sha256": doc["thresholds_sha256"], "camera_set_sha256": doc["camera_set_sha256"],
                                                                          "appearance_thresholds_sha256": (ev.get("appearance") or {}).get("thresholds_sha256"),
                                                                          "registration_id": (ev.get("registration") or {}).get("registration_id"),
                                                                          "local_defect_thresholds_sha256": (ev.get("local_defects") or {}).get("thresholds_sha256"),
                                                                          "threshold_class": (tc or {}).get("name"), "threshold_class_sha256": (tc or {}).get("sha256")})
    problems += [f"operation record: {m}" for m in op_problems]
    return doc, rsha, problems


def view_limit_problems(camera, measurements, matched_view_max, diagnostic=frozenset()) -> list:
    """One camera's geometry view numbers against thresholds.matched_view_max.  A missing / non-numeric measurement is a problem for EVERY key; a null (open) limit is a problem unless
    the class declares the key DIAGNOSTIC (face_key_dispositions: measured, judged by its limited replacements)."""
    out = []
    for metric, limit in matched_view_max.items():
        v = measurements.get(metric)
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            out.append(f"camera {camera!r} carries no numeric measurement {metric!r}")
        elif limit is None and metric in diagnostic:
            continue
        elif not isinstance(limit, (int, float)) or isinstance(limit, bool):
            out.append(f"camera {camera!r} {metric} has no frozen limit (open): UNMEASURED")
        elif v > limit:
            out.append(f"camera {camera!r} {metric} {v} exceeds the frozen limit {limit} (recomputed)")
    return out


def record_fidelity_receipt(repo_root, product, receipt_path) -> tuple:
    """Record an exact-candidate fidelity receipt (kind fidelity_receipt) once it holds NOW.  OperationUnavailable until a fidelity measurement tool is registered."""
    require_trusted_tool(repo_root, "fidelity")
    doc, rsha, problems = fidelity_receipt_problems(repo_root, product, receipt_path)
    if problems:
        raise RecordRefused("the fidelity receipt does not hold: " + "; ".join(problems))
    cand = doc["candidate"]["sha256"]
    ch = _chronicle(repo_root, product)
    return ch.append(EVENT, actor_type="lead", status="VERIFIED", subject={"sha256": cand}, logical_key=f"fidelity_receipt:{cand}:{rsha}",
                     kind="fidelity_receipt", receipt_path=_rel(repo_root, receipt_path), receipt_sha256=rsha, admitted_by="lead")


# ------------------------------------------------------------------ complete assembly: review state and verified baseline
def _candidate_problems(repo_root, product, candidate) -> list:
    p = Path(candidate)
    if not p.is_file():
        return [f"{candidate} is not a file"]
    elig = PG.candidate_eligibility(repo_root, product, p)
    out = [f"not eligible: {r}" for r in elig["reasons"]]
    try:
        out += FA.assembly_problems(FA.glb_node_names(p), baseline=None, operation="BASELINE_CONSTRUCTION")
    except ValueError as exc:
        out.append(str(exc))
    return out


def baseline_review(repo_root, product, candidate, *, producer_receipt) -> tuple:
    """Record that this exact complete candidate is COMPLETE_ASSEMBLY_REVIEW_REQUIRED.  It carries NO authority (not current, certified or promoted).

    REQUIRES an exact complete-face PRODUCER RECEIPT (`producer_receipt_problems`): an arbitrary complete GLB plus unrelated accepted packet hashes fails.  NOT verified here:
    measured fidelity (a separate exact-candidate receipt) and Gary's verdict."""
    require_trusted_tool(repo_root, "producer")          # OperationUnavailable until the GAP-3 producer is registered; nothing is recorded
    sc = scope(repo_root, product)
    sha = _file_sha(candidate)
    bad = _candidate_problems(repo_root, product, candidate)
    if bad:
        raise RecordRefused("the candidate is not a reviewable complete face: " + "; ".join(bad))
    doc, rsha, problems = producer_receipt_problems(repo_root, product, producer_receipt)
    if problems:
        raise RecordRefused("the producer receipt does not hold: " + "; ".join(problems))
    if doc["candidate_sha256"] != sha or (Path(repo_root) / doc["candidate_path"]).resolve() != Path(candidate).resolve():
        raise RecordRefused("the producer receipt names a different candidate path or bytes than the one offered")
    from factory.qa import approval_readiness
    try:
        approval_readiness.require(repo_root, product, sha, "face")
    except approval_readiness.NotReady as exc:
        raise RecordRefused(str(exc)) from exc
    ch = _chronicle(repo_root, product)
    return ch.append(EVENT, actor_type="lead", status="VERIFIED", subject={"sha256": sha}, logical_key=f"baseline_review:{sha}:{rsha}",
                     kind="baseline_review", state="COMPLETE_ASSEMBLY_REVIEW_REQUIRED", product=sc["product"], lineage=sc["lineage"],
                     candidate_path=doc["candidate_path"], producer_receipt_path=_rel(repo_root, producer_receipt), producer_receipt_sha256=rsha,
                     assembly_authority=FA.authority_of("COMPLETE_ASSEMBLY_REVIEW_REQUIRED"),
                     unverified=["measured_fidelity", "gary_verdict"], synthetic_control=False, admitted_by="lead")


def _review_row(ch, sha):
    rows = [r for r in _live_rows(ch, "baseline_review") if (r.get("subject") or {}).get("sha256") == sha]
    return rows[-1] if rows else None


def _review_problems(repo_root, product, row, sha) -> list:
    """Re-validate a baseline_review row from live dependencies; nothing the writer once checked is trusted."""
    sc = scope(repo_root, product)
    problems = []
    if row.get("product") != sc["product"] or row.get("lineage") != sc["lineage"]:
        problems.append(f"record is for {row.get('product')}/{row.get('lineage')}, not {sc['product']}/{sc['lineage']}")
    if row.get("synthetic_control"):
        problems.append("a synthetic control is never Relay evidence")
    path = Path(repo_root) / str(row.get("candidate_path") or "")
    if not path.is_file():
        problems.append("the candidate file is gone: staleness UNMEASURED")
    else:
        problems += _candidate_problems(repo_root, product, path)
        if _file_sha(path) != sha:
            problems.append("stale: the candidate's current bytes are not the reviewed bytes")
    rp = Path(repo_root) / str(row.get("producer_receipt_path") or "")
    doc, rsha, rp_problems = producer_receipt_problems(repo_root, product, rp)
    problems += [f"producer receipt: {m}" for m in rp_problems]
    if rsha != row.get("producer_receipt_sha256"):
        problems.append("the producer receipt's current bytes are not the receipt the review cites")
    if doc and doc.get("candidate_sha256") != sha:
        problems.append("the producer receipt names different candidate bytes")
    return problems


def _fidelity_row(ch, sha):
    rows = [r for r in _live_rows(ch, "fidelity_receipt") if (r.get("subject") or {}).get("sha256") == sha]
    return rows[-1] if rows else None


def _fidelity_problems(repo_root, product, ch, sha) -> tuple:
    """(row, problems): the exact-candidate fidelity receipt must be recorded, not superseded, unchanged on disk, and hold against live dependencies."""
    row = _fidelity_row(ch, sha)
    if row is None:
        return None, ["no live exact-candidate fidelity receipt: measured fidelity is mandatory and Gary's visual verdict does not substitute for it"]
    doc, rsha, problems = fidelity_receipt_problems(repo_root, product, Path(repo_root) / str(row.get("receipt_path") or ""))
    problems = [f"fidelity receipt: {m}" for m in problems]
    if rsha != row.get("receipt_sha256"):
        problems.append("fidelity receipt: its current bytes are not the receipt that was recorded")
    if doc and (doc.get("candidate") or {}).get("sha256") != sha:
        problems.append("fidelity receipt: it measured different candidate bytes")
    return row, problems


def baseline_verify(repo_root, product, candidate_sha256) -> tuple:
    """COMPLETE_ASSEMBLY_REVIEW_REQUIRED -> VERIFIED_COMPLETE_BASELINE.  Requires, all live: the review (producer receipt re-verified), a live exact-candidate FIDELITY receipt
    (measured fidelity is mandatory), and Gary's VERIFIED_APPROVAL of these exact bytes.  Gary's verdict never substitutes for the measurement (D6)."""
    sha = _sha(candidate_sha256)
    state = resolve_baseline(repo_root, product, sha, _for_verify=True)
    if state["problems"]:
        raise RecordRefused("cannot verify: " + "; ".join(state["problems"]))
    sc = scope(repo_root, product)
    review, fid = state["review"], state["fidelity"]
    ch = _chronicle(repo_root, product)
    return ch.append(EVENT, actor_type="lead", status="VERIFIED", subject={"sha256": sha}, logical_key=f"baseline_verified:{sha}:{fid['event_id']}",
                     kind="baseline_verified", state="VERIFIED_COMPLETE_BASELINE", product=sc["product"], lineage=sc["lineage"],
                     candidate_path=review.get("candidate_path"), review_event_id=review["event_id"], fidelity_event_id=fid["event_id"],
                     verdict_ref=state["verdict"]["event_id"], assembly_authority=FA.authority_of("VERIFIED_COMPLETE_BASELINE"), synthetic_control=False, admitted_by="lead")


def resolve_baseline(repo_root, product, candidate_sha256, *, _for_verify=False) -> dict:
    """Is this exact file CURRENTLY the VERIFIED_COMPLETE_BASELINE?  {'state','is_baseline','reviewable','authority','problems','review','fidelity','verdict'}.

    Every row is RE-VALIDATED from live dependencies (producer receipt, region acceptances, fidelity receipt, contract, capture manifest, bytes, rulings, supersession, Gary's
    current verdict); a `baseline_review` or `baseline_verified` row alone never answers."""
    sha = _sha(candidate_sha256)
    ch = _chronicle(repo_root, product)
    _integrity(ch)
    out = {"sha256": sha, "state": "NONE", "is_baseline": False, "reviewable": False, "authority": FA.authority_of("NONE"), "problems": [],
           "review": None, "fidelity": None, "verdict": None}
    review = _review_row(ch, sha)
    if review is None:
        out["problems"].append("no live baseline_review record for these bytes")
        return out
    problems = _review_problems(repo_root, product, review, sha)
    out["review"] = review
    out["reviewable"] = not problems          # the live joins hold: the labelled whole-face REVIEW preview may open (no authority)
    out["state"] = "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"
    out["authority"] = FA.authority_of("COMPLETE_ASSEMBLY_REVIEW_REQUIRED")
    v = resolve_verdict(repo_root, product, GATE_BASELINE, sha)
    out["verdict"] = v
    fid_row, fid_problems = _fidelity_problems(repo_root, product, ch, sha)
    out["fidelity"] = fid_row
    if _for_verify:
        if v["resolution"] != "VERIFIED_APPROVAL":
            fid_problems = fid_problems + [f"no live VERIFIED_APPROVAL from Gary for these bytes at {GATE_BASELINE}: {v['resolution']} ({v['why']})"]
        out["problems"] = problems + fid_problems
        return out
    if problems:
        out["problems"] = problems
        return out
    done = [r for r in _live_rows(ch, "baseline_verified") if (r.get("subject") or {}).get("sha256") == sha]
    if not done:
        out["problems"].append("reviewed, not verified: no live baseline_verified record")
        return out
    row = done[-1]
    sc = scope(repo_root, product)
    rev = []
    if row.get("product") != sc["product"] or row.get("lineage") != sc["lineage"]:
        rev.append("the verification row is for another product or lineage")
    if row.get("synthetic_control"):
        rev.append("a synthetic control is never Relay evidence")
    if fid_problems:
        rev += fid_problems
    elif fid_row.get("event_id") != row.get("fidelity_event_id"):
        rev.append("the verification cites a different fidelity receipt than the live one")
    if v["resolution"] != "VERIFIED_APPROVAL" or v["event_id"] != row.get("verdict_ref"):
        rev.append(f"Gary's current verdict is {v['resolution']}, not the approval the verification cites")
    if row.get("review_event_id") != review.get("event_id"):
        rev.append("the verification cites a different review record")
    if rev:
        out["problems"] = rev
        return out
    out["state"] = "VERIFIED_COMPLETE_BASELINE"
    out["is_baseline"] = True
    out["authority"] = FA.authority_of("VERIFIED_COMPLETE_BASELINE")
    return out


def current_baseline(repo_root, product) -> dict | None:
    """The one live VERIFIED_COMPLETE_BASELINE for the product, or None (also None when two disagree -- an ambiguity is not an answer)."""
    ch = _chronicle(repo_root, product)
    found = []
    for r in _live_rows(ch, "baseline_verified"):
        sha = (r.get("subject") or {}).get("sha256")
        if sha and resolve_baseline(repo_root, product, sha)["is_baseline"]:
            found.append(sha)
    found = sorted(set(found))
    return {"sha256": found[0], "state": "VERIFIED_COMPLETE_BASELINE"} if len(found) == 1 else None
