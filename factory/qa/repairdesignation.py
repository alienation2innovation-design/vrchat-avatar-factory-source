"""The REPAIRED-CANDIDATE DESIGNATION: Gary's durable authority for what the
medallion writer may open. Host-side; no bpy.

Gary's ruling 2026-09-21 (D13): a free-text designation beside a correct
file hash is not authority. The writer may open ONLY a candidate bound by
the JOIN of two durable records, both re-hashed from disk every time:

  1. a verify-handoff receipt (`af-lord-z-interactive-handoff-verify/1`)
     whose verdict is VERIFIED_AWAITING_GARY with no problems, whose
     prepared / returned / source / verified_blend hashes all re-hash;
  2. a chronicle `decided` event by GARY, status VERIFIED, evidence_source
     RUNTIME_LOG, written by the local console ceremony below, bound to
     that receipt's sha256 and to the verified blend's sha256, with a
     response receipt that re-hashes to the event.

The ceremony mirrors `factory/preserve/statesreview.record_states_review`
clause for clause (console refusals, typed challenge, exclusive response
receipt, VERIFIED chronicle event). A designation spoken in a session is
REPORTED and is REFUSED here -- Gary's decision in plan-mode Q&A 2026-09-21.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from factory.qa import launchrecord

from factory.chronicle import verdict as V
from factory.chronicle.event import verify_digest
from factory.chronicle.writer import Chronicle
from factory.components import visual
from factory.motion.contracts import validate_against

VERIFY_SCHEMA = "af-lord-z-interactive-handoff-verify/1"
VERIFY_ACTION = "verify-handoff"
VERIFY_OK = "VERIFIED_AWAITING_GARY"
LAUNCH_SCHEMA = "af-lord-z-stage-launch/1"
RESPONSE_SCHEMA = "af-lord-z-repaired-candidate-response/1"
RESPONSE_SCHEMA_FILE = "af-lord-z-repaired-candidate-response-1.schema.json"
DESIGNATE = "DESIGNATE_REPAIRED_CANDIDATE"
REFUSE_WORD = "REFUSE_CANDIDATE"
RESPONSES = (DESIGNATE, REFUSE_WORD)
EVENT_TYPE = "decided"
LOGICAL_PREFIX = "designation:repaired-candidate:"
#: The edited object inside verified.blend. The verify receipt does not
#: record it; interactive_handoff.INTERACTIVE_NAME is the source of truth
#: and is pinned here so the host never imports a bpy module to learn it.
CANDIDATE_OBJECT = "af_pendant_interactive"
TRUST_LIMITS = ("a local-console answer bound to exact file digests; not cryptographic proof "
                "of identity; designates the writer's INPUT and approves nothing visual")
LINEAGE_ID = "lord-z-full-rebuild-v1"        # factory.components.catalog.LINEAGE_ID; pinned here (no bpy, no launcher import)
DECISION_SCOPE = ("which repaired candidate the medallion field writer may open, and nothing "
                  "else. Not a visual approval, not a promotion, not a publish authorisation.")


class DesignationError(Exception):
    """The candidate is not durably designated. Carries a code and a reason."""

    def __init__(self, code: str, why: str):
        super().__init__(f"{code}: {why}")
        self.code = code
        self.why = why


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rel(root: Path, path: Path) -> str:
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def _under_repo(root: Path, rel: str) -> Path:
    """Reopen a repo-relative path only if it stays under the repo."""
    root = Path(root).resolve()
    if not rel or ".." in rel.split("/"):
        raise DesignationError("PATH_ESCAPES_REPO", f"{rel!r} does not reopen under the repository")
    p = (root / Path(*rel.split("/"))).resolve()
    if root not in (p, *p.parents):
        raise DesignationError("PATH_ESCAPES_REPO", f"{rel!r} does not reopen under the repository")
    return p


# ------------------------------------------------------- the verify receipt
def verify_receipt_facts(repo_root, receipt_path) -> dict:
    """Reopen a verify-handoff receipt, re-hash EVERY file it names, and
    return the facts -- or refuse. Nothing in the receipt is trusted for a
    hash; every hash is recomputed from the bytes on disk."""
    receipt_path = Path(receipt_path)
    if not receipt_path.is_file():
        raise DesignationError("NO_VERIFY_RECEIPT", f"no verify-handoff receipt at {receipt_path}")
    receipt_sha = _sha(receipt_path)
    launch_path = receipt_path.with_name(receipt_path.name + ".launch.json")
    if not launch_path.is_file():
        raise DesignationError("NO_LAUNCH_RECORD", f"{receipt_path.name} has no sibling launch record")
    launch = json.loads(launch_path.read_text(encoding="utf-8"))
    ok, why = launchrecord.attested(launch, receipt_sha)
    if not ok:
        raise DesignationError("RECEIPT_NOT_ATTESTED", why)
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    if doc.get("schema") != VERIFY_SCHEMA or doc.get("action") != VERIFY_ACTION:
        raise DesignationError("NOT_A_VERIFY_RECEIPT",
                               f"schema {doc.get('schema')!r} action {doc.get('action')!r}")
    if doc.get("verdict") != VERIFY_OK:
        raise DesignationError("HANDOFF_NOT_VERIFIED", f"verdict is {doc.get('verdict')!r}, not {VERIFY_OK}")
    if doc.get("problems"):
        raise DesignationError("HANDOFF_NOT_VERIFIED", f"the receipt lists problems: {doc['problems'][:3]}")
    crossings = doc.get("crossings") or {}
    if crossings.get("added_by_location"):
        raise DesignationError("HANDOFF_NOT_VERIFIED", "added genuine crossings remain")
    if not (doc.get("freeze_proof") or {}).get("unchanged"):
        raise DesignationError("HANDOFF_NOT_VERIFIED", "outside-star freeze proof is not 'unchanged'")
    if not (doc.get("rollback_integrity") or {}).get("ok"):
        raise DesignationError("HANDOFF_NOT_VERIFIED", "rollback integrity is not ok")
    facts = {"verify_receipt_path": str(receipt_path), "verify_receipt_sha256": receipt_sha,
             "launch_record_path": str(launch_path), "operation_id": doc.get("operation_id")}
    for key, blend_key in (("prepared", "blend"), ("returned", "blend"), ("source", "blend"),
                           ("verified_blend", "path")):
        block = doc.get(key) or {}
        path = Path(str(block.get(blend_key) or ""))
        if not path.is_file():
            raise DesignationError("HANDOFF_FILE_MISSING", f"{key} file {path} is not on disk")
        actual = _sha(path)
        if actual != block.get("sha256"):
            raise DesignationError("HANDOFF_FILE_DRIFT",
                                   f"{key} file hashes {actual[:12]}, receipt says "
                                   f"{str(block.get('sha256'))[:12]}")
        facts[f"{key}_path"] = str(path)
        facts[f"{key}_sha256"] = actual
    return facts


# ------------------------------------------------------------- the resolver
def resolve_repaired_candidate(repo_root, candidate_path, *, avatar_id="lord-z", lineage_id=LINEAGE_ID) -> dict:
    """The ONLY way a candidate becomes the writer's input.

    Refuses unless a chronicle `decided` event by gary, VERIFIED from the
    runtime log, not superseded, with a valid provenance digest, designates
    exactly this file's sha256 AND its verify receipt re-hashes to the event
    AND that receipt passes every clause of `verify_receipt_facts` AND its
    verified blend IS this file. A correct file hash with a forged, absent,
    REPORTED, superseded or tampered event refuses.
    """
    repo_root = Path(repo_root).resolve()
    candidate_path = Path(candidate_path)
    if not candidate_path.is_file():
        raise DesignationError("NO_CANDIDATE_FILE", f"{candidate_path} is not a file")
    cand_sha = _sha(candidate_path)
    chronicle = Chronicle(repo_root, avatar_id)
    rows = chronicle.read() if chronicle.path.is_file() else []
    superseded = chronicle.superseded_ids() if rows else set()
    matches = [r for r in rows
               if r.get("event_type") == EVENT_TYPE and (r.get("subject") or {}).get("sha256") == cand_sha
               and str(r.get("logical_key", "")).startswith(LOGICAL_PREFIX)]
    if not matches:
        raise DesignationError("NOT_DESIGNATED",
                               f"the {avatar_id} chronicle carries no repaired-candidate designation for "
                               f"{cand_sha[:12]}; a name, a message or a job field is not a designation")
    event = matches[-1]
    if event.get("event_id") in superseded:
        raise DesignationError("DESIGNATION_SUPERSEDED", f"event {event.get('event_id')} is superseded")
    if not verify_digest(event):
        raise DesignationError("DESIGNATION_FORGED",
                               f"event {event.get('event_id')} does not hash to its provenance digest")
    quad = (event.get("event_type"), event.get("actor_type"), event.get("status"), event.get("evidence_source"))
    if quad != (EVENT_TYPE, "gary", "VERIFIED", V.RUNTIME_LOG):
        raise DesignationError("DESIGNATION_NOT_VERIFIED",
                               f"event is {quad}; only a VERIFIED gary decision from the runtime log "
                               f"(the local console ceremony) designates a candidate")
    decision = event.get("decision") if isinstance(event.get("decision"), dict) else {}
    if decision.get("verdict") != DESIGNATE or decision.get("by") != visual.DECISION_BY:
        raise DesignationError("DESIGNATION_NOT_VERIFIED",
                               f"decision {decision!r} is not {DESIGNATE} by {visual.DECISION_BY}")
    # the response receipt: reopens under the repo, re-hashes, answers this sha
    resp_path = _under_repo(repo_root, str(event.get("response_receipt_path") or ""))
    if not resp_path.is_file() or _sha(resp_path) != event.get("response_receipt_sha256"):
        raise DesignationError("DESIGNATION_FORGED", "the response receipt is missing or does not re-hash to the event")
    response = json.loads(resp_path.read_text(encoding="utf-8"))
    validate_against(response, RESPONSE_SCHEMA_FILE, repo_root, path=str(resp_path))
    if response.get("verified_blend_sha256") != cand_sha or response.get("response") != DESIGNATE:
        raise DesignationError("DESIGNATION_FORGED", "the response receipt answers another candidate or is not a designation")
    # the verify receipt: re-hashes to the event and passes every clause
    vr_path = _under_repo(repo_root, str(event.get("verify_receipt_path") or ""))
    if not vr_path.is_file() or _sha(vr_path) != event.get("verify_receipt_sha256"):
        raise DesignationError("HANDOFF_NOT_VERIFIED", "the verify receipt the event names is missing or has changed")
    facts = verify_receipt_facts(repo_root, vr_path)
    if facts["verified_blend_sha256"] != cand_sha:
        raise DesignationError("HANDOFF_NOT_VERIFIED",
                               f"the verified blend is {facts['verified_blend_sha256'][:12]}, not this file {cand_sha[:12]}")
    for key in ("prepared", "returned", "source"):
        if event.get(f"{key}_sha256") != facts[f"{key}_sha256"]:
            raise DesignationError("DESIGNATION_FORGED", f"event {key}_sha256 disagrees with the verify receipt")
    # LINEAGE IDENTITY: the event names the verify operation and the lineage it belongs to
    if event.get("verify_operation_id") != facts["operation_id"] or event.get("lineage_id") != lineage_id:
        raise DesignationError("DESIGNATION_FORGED",
                               f"event lineage {event.get('lineage_id')!r}/{event.get('verify_operation_id')!r} is not "
                               f"{lineage_id!r}/{facts['operation_id']!r}")
    if response.get("lineage_id") != lineage_id or response.get("verify_operation_id") != facts["operation_id"]:
        raise DesignationError("DESIGNATION_FORGED", "the response receipt names another lineage or verify operation")
    if response.get("verify_receipt_sha256") != facts["verify_receipt_sha256"]:
        raise DesignationError("DESIGNATION_FORGED", "the response receipt names another verify receipt")
    return {"schema": "af-lord-z-repaired-candidate-designation/1",
            "candidate_path": str(candidate_path), "candidate_sha256": cand_sha,
            "candidate_object": event.get("candidate_object") or CANDIDATE_OBJECT,
            "lineage_id": lineage_id, "verify_operation_id": facts["operation_id"],
            "event_id": event.get("event_id"), "seq": event.get("seq"),
            "decision_utc": decision.get("utc"), "evidence_source": event.get("evidence_source"),
            "response_receipt_path": event.get("response_receipt_path"),
            "response_receipt_sha256": event.get("response_receipt_sha256"),
            **{k: facts[k] for k in ("verify_receipt_path", "verify_receipt_sha256", "operation_id",
                                     "prepared_sha256", "returned_sha256", "source_sha256")}}


# ------------------------------------------------------------- the ceremony
def record_repaired_candidate_designation(verify_receipt, *, interactive: bool, result, repo_root,
                                          avatar_id="lord-z", lineage_id=LINEAGE_ID, stdin=None, stdout=None,
                                          env=None, ancestry=None, challenge=None) -> dict:
    """Gary designates ONE verified repaired candidate at the local console.

    NOT run by any agent session: `visual.console_refusals` refuses piped
    input, agent environment markers and IDE ancestry, exactly as the
    visual and product-state ceremonies do.
    """
    repo_root = Path(repo_root).resolve()
    if not interactive:
        raise DesignationError("NOT_INTERACTIVE", "designate-repaired-candidate runs only with --interactive "
                               "at a real local console; there is no non-interactive form")
    problems = visual.console_refusals(stdin=stdin, stdout=stdout, env=env, ancestry=ancestry)
    if problems:
        raise DesignationError("NOT_A_LOCAL_CONSOLE", "; ".join(problems))
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    vr = Path(verify_receipt)
    vr = vr if vr.is_absolute() else repo_root / vr
    vr_rel = _rel(repo_root, vr)
    facts = verify_receipt_facts(repo_root, vr)
    verified_sha = facts["verified_blend_sha256"]
    evidence_dir = repo_root / "chronicle" / avatar_id / "designation-evidence" / verified_sha[:16]
    for word in RESPONSES:
        if (evidence_dir / f"response-{word}.json").exists():
            raise DesignationError("ALREADY_ANSWERED",
                                   f"verified blend {verified_sha[:16]} already carries a response")
    challenge = challenge or os.urandom(6).hex()
    stdout.write(
        "\n=== REPAIRED-CANDIDATE DESIGNATION (local console ceremony) ===\n"
        f"avatar            : {avatar_id}\n"
        f"verify receipt    : {vr_rel}\n"
        f"verify receipt sha: {facts['verify_receipt_sha256']}\n"
        f"verified blend    : {facts['verified_blend_path']}\n"
        f"verified blend sha: {verified_sha}\n"
        f"prepared sha      : {facts['prepared_sha256']}\n"
        f"returned sha      : {facts['returned_sha256']}\n"
        f"source sha        : {facts['source_sha256']}\n"
        f"candidate object  : {CANDIDATE_OBJECT}\n"
        f"lineage           : {lineage_id} / verify op {facts['operation_id']}\n"
        f"{TRUST_LIMITS}\n\n"
        f"Type exactly one of:\n  {DESIGNATE} {challenge}\n  {REFUSE_WORD} {challenge}\n> ")
    stdout.flush()
    line = stdin.readline()
    parts = line.strip().split() if line else []
    if len(parts) != 2 or parts[0] not in RESPONSES or parts[1] != challenge:
        raise DesignationError("BAD_RESPONSE", "the response must be exactly `<DESIGNATE_REPAIRED_CANDIDATE|"
                               "REFUSE_CANDIDATE> <challenge>` with the challenge shown; nothing was recorded")
    word = parts[0]
    decision_utc = _utc()
    response = {
        "schema": RESPONSE_SCHEMA, "avatar_id": avatar_id,
        "verify_receipt_path": vr_rel, "verify_receipt_sha256": facts["verify_receipt_sha256"],
        "verified_blend_path": facts["verified_blend_path"], "verified_blend_sha256": verified_sha,
        "prepared_sha256": facts["prepared_sha256"], "returned_sha256": facts["returned_sha256"],
        "source_sha256": facts["source_sha256"], "candidate_object": CANDIDATE_OBJECT,
        "lineage_id": lineage_id, "verify_operation_id": str(facts["operation_id"]),
        "response": word, "decision_by": visual.DECISION_BY, "decision_utc": decision_utc,
        "account_sid_sha256": visual._account_sid_sha256(),
        "host_identity_sha256": visual._host_identity_sha256(),
        "console_check": {"stdin_isatty": True, "stdout_isatty": True},
        "process_ancestry": list(ancestry if ancestry is not None else visual._process_ancestry()),
        "challenge_sha256": hashlib.sha256(challenge.encode("utf-8")).hexdigest(),
        "trust_limits": TRUST_LIMITS,
    }
    validate_against(response, RESPONSE_SCHEMA_FILE, repo_root, path="designation response")
    evidence_dir.mkdir(parents=True, exist_ok=True)
    response_path = evidence_dir / f"response-{word}.json"
    response_bytes = (json.dumps(response, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with open(response_path, "xb") as fh:                        # exclusive: a second answer cannot overwrite
        fh.write(response_bytes)
    response_rel = _rel(repo_root, response_path)
    response_sha = hashlib.sha256(response_bytes).hexdigest()
    chronicle = Chronicle(repo_root, avatar_id)
    event, _created = chronicle.append(
        EVENT_TYPE, actor_type="gary", status="VERIFIED",
        subject={"path": facts["verified_blend_path"], "sha256": verified_sha},
        logical_key=f"{LOGICAL_PREFIX}{verified_sha[:16]}", admitted_by="lead",
        user_quote=f"{word} {challenge}", evidence_path=response_rel,
        evidence_source=V.RUNTIME_LOG,
        decision={"verdict": word, "by": visual.DECISION_BY, "utc": decision_utc, "scope": DECISION_SCOPE},
        verify_receipt_path=vr_rel, verify_receipt_sha256=facts["verify_receipt_sha256"],
        prepared_sha256=facts["prepared_sha256"], returned_sha256=facts["returned_sha256"],
        source_sha256=facts["source_sha256"], candidate_object=CANDIDATE_OBJECT,
        lineage_id=lineage_id, verify_operation_id=str(facts["operation_id"]),
        response_receipt_path=response_rel, response_receipt_sha256=response_sha,
        why="Gary designated (or refused) the exact verified repaired candidate at the local console; "
            "this names the medallion field writer's input and approves nothing visual")
    journal = {"schema": "af-lord-z-repaired-candidate-designation-result/1", "status": "COMPLETE",
               "avatar_id": avatar_id, "response": word, "verified_blend_sha256": verified_sha,
               "event_id": event["event_id"], "response_receipt_path": response_rel,
               "response_receipt_sha256": response_sha, "chronicle_path": _rel(repo_root, chronicle.path)}
    result = Path(result) if Path(result).is_absolute() else repo_root / result
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(journal, indent=2) + "\n", encoding="utf-8", newline="\n")
    stdout.write(f"\nrecorded {word} for verified blend {verified_sha[:16]} -> {event['event_id']}\n")
    return journal
