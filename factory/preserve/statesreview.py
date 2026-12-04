# factory/preserve/statesreview.py
"""Gary's review of ONE product-state declaration digest, typed at a local
console. Mirrors `factory.components.visual.record_visual_decision`: the
same console refusals, the same challenge, the same receipt-plus-event
binding. There is no non-interactive form and no test-only route; tests
drive it with the `Tty`/`ORDINARY`/`TrackedGit` fixtures every ceremony
test uses."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from factory.chronicle import verdict as V
from factory.chronicle.writer import Chronicle
from factory.components import visual
from factory.motion.contracts import validate_against
from factory.preserve import states
from factory.preserve.refusals import refuse

RESPONSE_SCHEMA = "af-preserve-states-response/1"
RESPONSES = ("APPROVE_STATES", "REJECT_STATES")
TRUST_LIMITS = ("a local-console answer bound to an exact digest; not cryptographic proof of "
                "identity, and no defence against a same-user process that bypasses this tool")
#: the chronicle schema requires every `decision` to state its scope
DECISION_SCOPE = ("the product-state declaration digest, and nothing else. Not a visual "
                  "verdict, not promotion, not publishing.")


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rel(repo_root: Path, path: Path) -> str:
    return path.resolve().relative_to(Path(repo_root).resolve()).as_posix()


def record_states_review(declaration, *, interactive: bool, result, repo_root, stdin=None, stdout=None,
                         env=None, ancestry=None, git=None, challenge=None) -> dict:
    repo_root = Path(repo_root)
    if not interactive:
        refuse("PRODUCT_STATE_UNEVALUABLE", "record-states-review runs only with --interactive at a real "
               "local console; there is no non-interactive form")
    problems = visual.console_refusals(stdin=stdin, stdout=stdout, env=env, ancestry=ancestry)
    if problems:
        refuse("PRODUCT_STATE_UNEVALUABLE", "not an ordinary local console: " + "; ".join(problems))
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    git = git or visual.RepoGit(repo_root)
    path = Path(declaration) if Path(declaration).is_absolute() else repo_root / Path(*str(declaration).split("/"))
    rel = _rel(repo_root, path)
    parts = rel.split("/")
    if len(parts) != 4 or parts[:2] != ["contracts", "components"] or parts[3] != "product-states.json":
        refuse("PRODUCT_STATE_UNEVALUABLE", f"{rel} is not contracts/components/<avatar>/product-states.json")
    avatar_id = parts[2]
    if not git.tracked_at_head(rel):
        refuse("PRODUCT_STATE_UNEVALUABLE", f"{rel} is not tracked at HEAD byte-for-byte; commit the PROPOSED "
               f"declaration before presenting the question")
    ps = states.load_product_states(avatar_id, path)
    digest = ps.digest
    # the digest ignores the review block, so a digest already answered is
    # the same question whether the block now says PROPOSED or REVIEWED
    evidence_dir = repo_root / "chronicle" / avatar_id / "states-evidence" / digest[:16]
    for word in RESPONSES:
        if (evidence_dir / f"response-{word}.json").exists():
            refuse("PRODUCT_STATE_UNEVALUABLE", f"digest {digest[:16]} already carries a response; a changed "
                   f"declaration is a new digest and a new question")
    if ps.document["review"].get("status") != "PROPOSED":
        refuse("PRODUCT_STATE_UNEVALUABLE", f"{rel} is {ps.document['review'].get('status')}, not PROPOSED")
    challenge = challenge or os.urandom(6).hex()
    doc = ps.document
    stdout.write(
        "\n=== PRODUCT-STATE DECLARATION REVIEW (local console ceremony) ===\n"
        f"avatar          : {avatar_id}\n"
        f"declaration     : {rel}\n"
        f"declaration sha : {digest}\n"
        f"poses / physbones / views : {len(doc['poses'])} / {len(doc['physbones'])} / {len(doc['views'])}\n"
        f"garment toggles : {len(doc['garment_toggles'])}\n"
        f"{TRUST_LIMITS}\n\n"
        f"Type exactly one of:\n  APPROVE_STATES {challenge}\n  REJECT_STATES {challenge}\n> ")
    stdout.flush()
    line = stdin.readline()
    parts = line.strip().split() if line else []
    if len(parts) != 2 or parts[0] not in RESPONSES or parts[1] != challenge:
        refuse("PRODUCT_STATE_UNEVALUABLE", "the response must be exactly `<APPROVE_STATES|REJECT_STATES> "
               "<challenge>` with the challenge shown; nothing else is accepted and nothing is recorded")
    word = parts[0]
    decision_utc = _utc()
    response = {
        "schema": RESPONSE_SCHEMA, "avatar_id": avatar_id, "declaration_path": rel,
        "declaration_sha256": digest, "response": word, "decision_by": visual.DECISION_BY,
        "decision_utc": decision_utc,
        "account_sid_sha256": visual._account_sid_sha256(),
        "host_identity_sha256": visual._host_identity_sha256(),
        "console_check": {"stdin_isatty": True, "stdout_isatty": True},
        "process_ancestry": list(ancestry if ancestry is not None else visual._process_ancestry()),
        "challenge_sha256": hashlib.sha256(challenge.encode("utf-8")).hexdigest(),
        "trust_limits": TRUST_LIMITS,
    }
    validate_against(response, states.RESPONSE_SCHEMA_FILE, states.SCHEMA_ROOT, path="states response")
    evidence_dir.mkdir(parents=True, exist_ok=True)
    response_path = evidence_dir / f"response-{word}.json"
    response_bytes = (json.dumps(response, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with open(response_path, "xb") as fh:                       # exclusive: a second answer cannot overwrite
        fh.write(response_bytes)
    response_rel = _rel(repo_root, response_path)
    response_sha = hashlib.sha256(response_bytes).hexdigest()
    chronicle = Chronicle(repo_root, avatar_id)
    event, _created = chronicle.append(
        states.REVIEW_EVENT, actor_type="gary", status="VERIFIED",
        subject={"path": rel, "sha256": digest}, logical_key=f"states:{digest[:16]}", admitted_by="lead",
        user_quote=line.strip(), evidence_path=response_rel,
        evidence_source=V.RUNTIME_LOG,
        decision={"verdict": word, "by": visual.DECISION_BY, "utc": decision_utc, "scope": DECISION_SCOPE},
        response_receipt_path=response_rel, response_receipt_sha256=response_sha,
        why="Gary reviewed the exact product-state declaration digest at the local console")
    if word == "APPROVE_STATES":
        doc = dict(doc)
        doc["review"] = {"status": "REVIEWED", "chronicle_event_id": event["event_id"],
                         "response_receipt_path": response_rel}
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
        assert states.declaration_digest(doc) == digest
    journal = {"schema": "af-preserve-states-review-result/1", "status": "COMPLETE", "avatar_id": avatar_id,
               "declaration_path": rel, "declaration_sha256": digest, "response": word,
               "event_id": event["event_id"], "response_receipt_path": response_rel,
               "response_receipt_sha256": response_sha, "chronicle_path": _rel(repo_root, chronicle.path)}
    result = Path(result) if Path(result).is_absolute() else repo_root / result
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(journal, indent=2) + "\n", encoding="utf-8", newline="\n")
    stdout.write(f"\nrecorded {word} for {rel} digest {digest[:16]} -> {event['event_id']}\n")
    return journal
