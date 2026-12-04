"""Gary's visual decision: the local-console ceremony, the freeze that
depends on it, and the status readers that never guess.

THE CEREMONY. `record_visual_decision` is a Lord-Z-scoped trust
convention, and it is not presented as an authority that already
exists. It runs only from a real local console: it refuses redirected
stdin/stdout and an agent or IDE process ancestor; it reopens the
TRACKED request and receipt (both at HEAD) and every review-package
member, rehashes them, derives every subject field from them, shows the
full candidate digest, gate, receipt and a fresh challenge, and requires
Gary to type exactly `APPROVE_VISUAL <challenge>`, `REJECT_VISUAL
<challenge>` or `CHANGE_AGAIN <challenge>`. It takes no --actor, --by,
--verdict, --candidate, --gate or --evidence-source argument;
`decision_by` is the closed literal "Gary Barrios" from this contract,
never the account display name. It exclusive-creates
`response-<verdict>.json` before appending the `decided` event.

WHAT IT IS NOT. Cryptographic proof that a particular human touched
the keyboard. A malicious same-account process could fabricate the
ceremony: there is no secret, no signature, no hardware user-presence
attestation and no external identity provider. That threat is
explicitly uncountered, and every report says so. What the ceremony
does counter is a SESSION minting Gary's approval from a chat answer,
a piped input, a default, or a stale or swapped input.

THE FREEZE takes no decision from its caller. It asks
`factory.visualapproval.resolve_visual_approval`, which for GATE-LZ-*
additionally reopens and rehashes both receipt files, and freezes only
on exactly VERIFIED_APPROVAL.

NO bpy.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from factory.chronicle import verdict as V
from factory.chronicle.writer import Chronicle
from factory.components import catalog, review, runner, store
from factory.components.contracts import load_component_plan, load_foundation
from factory.motion.contracts import ContractError, canonical_json, validate_against

RESPONSE_SCHEMA = "af-local-console-visual-response/1"
RESPONSE_SCHEMA_FILE = "af-local-console-visual-response-1.schema.json"
DECISION_RESULT_SCHEMA = "af-lord-z-visual-decision-result/1"
DECISION_RESULT_SCHEMA_FILE = "af-lord-z-visual-decision-result-1.schema.json"
FREEZE_RESULT_SCHEMA = "af-lord-z-freeze-result/1"
CORRECTION_SELECTOR_SCHEMA = "af-lord-z-correction-selector/1"
DEFECT_WITHDRAWN_SCHEMA = "af-component-defect-withdrawn/1"
RED_RECEIPT_SCHEMA = "af-lord-z-correction-red/1"

CORRECTION_SELECTORS_DIR = "runtime/lord-z/corrections"

DECISION_BY = "Gary Barrios"
RESPONSES = ("APPROVE_VISUAL", "REJECT_VISUAL", "CHANGE_AGAIN")

TRUST_LIMITS = (
    "a local-console trust convention and stale-input integrity control, "
    "not cryptographic proof: a malicious same-account process or agent "
    "could fabricate this ceremony because there is no secret, signature, "
    "hardware user-presence attestation or external identity provider; "
    "that threat is explicitly uncountered")

#: Process names that mark an agent or IDE ancestor. The ceremony must
#: be typed in an ORDINARY local shell, not one a session spawned.
AGENT_PROCESS_NAMES = ("claude", "claude.exe", "cursor", "cursor.exe",
                       "code", "code.exe", "codex", "codex.exe", "node",
                       "node.exe", "windsurf.exe", "zed.exe")
AGENT_ENV_MARKERS = ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CURSOR_AGENT",
                     "CURSOR_TRACE_ID", "CODEX_SANDBOX", "AF_AGENT_SESSION")


class VisualError(ContractError):
    """A ceremony, freeze or status this module refuses."""


# --- helpers ---------------------------------------------------------------------

def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_bytes(doc) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n").encode("utf-8")


def _write_exclusive(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                 | getattr(os, "O_BINARY", 0), 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _replace_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    _write_exclusive(tmp, data)
    os.replace(tmp, path)


def _read_json(path: Path, what: str) -> dict:
    if not path.is_file():
        raise VisualError(f"{what} is absent: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VisualError(f"{what} unreadable: {exc}") from exc


def _schema(doc, schema_file, what) -> None:
    root = Path(__file__).resolve().parents[2]
    try:
        validate_against(doc, schema_file, root, path=what)
    except ContractError as exc:
        raise VisualError(f"{what} violates {schema_file}: "
                          + "; ".join(exc.problems or [str(exc)]),
                          what, exc.problems) from exc


def _rel(repo_root, path) -> str:
    return PurePosixPath(Path(path).resolve().relative_to(
        Path(repo_root).resolve())).as_posix()


def _abs(repo_root, path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(repo_root) / p


# --- git: tracked at HEAD ---------------------------------------------------------------

class RepoGit:
    def __init__(self, repo_root):
        self.repo_root = Path(repo_root)

    def _run(self, *args):
        from factory.gitenv import git_env
        return subprocess.run(["git", *args], cwd=str(self.repo_root),
                              capture_output=True, text=True, timeout=60,
                              env=git_env())

    def tracked_at_head(self, rel: str) -> bool:
        """Tracked AND the working bytes equal the HEAD blob."""
        head = self._run("rev-parse", f"HEAD:{rel}")
        if head.returncode != 0:
            return False
        work = self._run("hash-object", "--", rel)
        return work.returncode == 0 and head.stdout.strip() == work.stdout.strip()

    def head_blob_contains(self, rel: str, needle: str) -> bool:
        show = self._run("show", f"HEAD:{rel}")
        return show.returncode == 0 and needle in show.stdout


# --- the console -------------------------------------------------------------------------

def _process_ancestry() -> list[dict]:
    """Parent chain by name, via the Windows toolhelp snapshot."""
    if sys.platform != "win32":
        return [{"pid": os.getpid(), "name": "unknown-platform"}]
    kernel32 = ctypes.windll.kernel32

    class PROCESSENTRY32(ctypes.Structure):
        _fields_ = [("dwSize", ctypes.c_ulong), ("cntUsage", ctypes.c_ulong),
                    ("th32ProcessID", ctypes.c_ulong),
                    ("th32DefaultHeapID", ctypes.c_void_p),
                    ("th32ModuleID", ctypes.c_ulong), ("cntThreads", ctypes.c_ulong),
                    ("th32ParentProcessID", ctypes.c_ulong),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", ctypes.c_ulong),
                    ("szExeFile", ctypes.c_char * 260)]

    snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)
    if snapshot == ctypes.c_void_p(-1).value:
        return [{"pid": os.getpid(), "name": "snapshot-unavailable"}]
    entry = PROCESSENTRY32()
    entry.dwSize = ctypes.sizeof(PROCESSENTRY32)
    table = {}
    try:
        ok = kernel32.Process32First(snapshot, ctypes.byref(entry))
        while ok:
            table[int(entry.th32ProcessID)] = (
                int(entry.th32ParentProcessID),
                entry.szExeFile.decode("mbcs", errors="replace"))
            ok = kernel32.Process32Next(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    chain = []
    pid = os.getpid()
    seen = set()
    while pid in table and pid not in seen and len(chain) < 32:
        seen.add(pid)
        parent, name = table[pid]
        chain.append({"pid": pid, "name": name})
        pid = parent
    return chain


def console_refusals(*, stdin=None, stdout=None, env=None,
                     ancestry=None) -> list[str]:
    """Every reason this is not an ordinary local console."""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    env = os.environ if env is None else env
    ancestry = _process_ancestry() if ancestry is None else ancestry
    problems = []
    if not (hasattr(stdin, "isatty") and stdin.isatty()):
        problems.append("stdin is not an interactive terminal (redirected or "
                        "piped input is refused)")
    if not (hasattr(stdout, "isatty") and stdout.isatty()):
        problems.append("stdout is not an interactive terminal")
    for marker in AGENT_ENV_MARKERS:
        if env.get(marker):
            problems.append(f"environment carries {marker}: an agent session")
    for row in ancestry[1:]:
        if str(row.get("name", "")).lower() in AGENT_PROCESS_NAMES:
            problems.append(
                f"process ancestor {row.get('name')} (pid {row.get('pid')}) is "
                f"an agent or IDE; the ceremony must be typed in a shell no "
                f"session spawned")
    return problems


def _account_sid_sha256() -> str:
    try:
        done = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"],
                              capture_output=True, text=True, timeout=20)
        sid = done.stdout.strip().split(",")[-1].strip('"') if done.returncode == 0 \
            else ""
    except (OSError, subprocess.SubprocessError):
        sid = ""
    return _sha256_text(sid or f"unknown:{os.getlogin() if hasattr(os, 'getlogin') else ''}")


def _host_identity_sha256() -> str:
    return _sha256_text(f"{platform.node()}|{platform.machine()}")


# --- the ceremony --------------------------------------------------------------------------

def record_visual_decision(request, *, interactive: bool, result, repo_root,
                           stdin=None, stdout=None, env=None, ancestry=None,
                           git=None, challenge=None) -> dict:
    """The one return path for Gary's answer. See the module docstring."""
    repo_root = Path(repo_root)
    if not interactive:
        raise VisualError(
            "record-visual-decision runs only with --interactive at a real "
            "local console; there is no non-interactive form")
    refusals = console_refusals(stdin=stdin, stdout=stdout, env=env,
                                ancestry=ancestry)
    if refusals:
        raise VisualError("not an ordinary local console: " + "; ".join(refusals))
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    git = git or RepoGit(repo_root)

    request_path = _abs(repo_root, request)
    if request_path.name != "request.json" or \
            request_path.parent.parent.name != "visual-evidence":
        raise VisualError(
            f"{request_path} is not a tracked archived request under "
            f"chronicle/lord-z/visual-evidence/<request-id>/request.json")
    receipt_path = request_path.with_name("request-receipt.json")
    pair = review.verify_request_pair(request_path, receipt_path,
                                      repo_root=repo_root)
    req = pair["request"]
    rec = pair["receipt"]
    request_rel = _rel(repo_root, request_path)
    receipt_rel = _rel(repo_root, receipt_path)
    chronicle = Chronicle(repo_root, catalog.AVATAR_ID)
    chronicle_rel = _rel(repo_root, chronicle.path)
    for label, rel in (("request", request_rel), ("request receipt", receipt_rel),
                       ("chronicle", chronicle_rel)):
        if not git.tracked_at_head(rel):
            raise VisualError(
                f"the {label} {rel} is not tracked at HEAD byte-for-byte; "
                f"commit the request transaction before presenting the "
                f"question")
    if not git.head_blob_contains(chronicle_rel, rec["chronicle_event_id"]):
        raise VisualError(
            f"the chronicle at HEAD carries no event {rec['chronicle_event_id']}; "
            f"the visual_review_requested event must be committed first")
    for suffix in RESPONSES:
        if (request_path.parent / f"response-{suffix}.json").exists():
            raise VisualError(
                f"request {req['request_id']} already carries a response; a "
                f"second answer needs a new request")

    operation_id = _sha256_text(canonical_json({
        "op": "record-visual-decision", "request_sha256": pair["request_sha256"],
        "request_receipt_sha256": pair["request_receipt_sha256"]}))
    result_path = _abs(repo_root, result)
    if result_path.exists():
        journal = _read_json(result_path, "decision result journal")
        if journal.get("status") == "COMPLETE":
            raise VisualError(f"{result_path} is COMPLETE and immutable")
        if journal.get("operation_id") != operation_id:
            raise VisualError(f"{result_path} journals a different operation")
    else:
        journal = {"schema": DECISION_RESULT_SCHEMA, "status": "INCOMPLETE",
                   "operation_id": operation_id, "request_id": req["request_id"],
                   "component_id": req["component_id"], "gate": req["gate"],
                   "candidate_id": req["candidate_id"],
                   "candidate_sha256": req["candidate_sha256"],
                   "chronicle_path": chronicle_rel, "chronicle_sha256": "0" * 64,
                   "request_path": request_rel,
                   "request_sha256": pair["request_sha256"],
                   "request_receipt_path": receipt_rel,
                   "request_receipt_sha256": pair["request_receipt_sha256"],
                   "response_receipt_path": "pending",
                   "response_receipt_sha256": "0" * 64,
                   "response": "REJECT_VISUAL", "decision_event_id": "pending",
                   "resolution": "PENDING"}
        _write_exclusive(result_path, _json_bytes(journal))

    challenge = challenge or os.urandom(6).hex()
    stdout.write(
        "\n=== LORD Z VISUAL DECISION (local console ceremony) ===\n"
        f"request_id      : {req['request_id']}\n"
        f"gate            : {req['gate']}\n"
        f"component       : {req['component_id']}\n"
        f"candidate_id    : {req['candidate_id']}\n"
        f"candidate_sha256: {req['candidate_sha256']}\n"
        f"review package  : {req['review_package_path']}\n"
        f"review sha256   : {req['review_package_sha256']}\n"
        f"receipt sha256  : {pair['request_receipt_sha256']}\n"
        f"boards          : {len(req['boards'])}\n"
        f"{TRUST_LIMITS}\n\n"
        f"Type exactly one of:\n"
        f"  APPROVE_VISUAL {challenge}\n"
        f"  REJECT_VISUAL {challenge}\n"
        f"  CHANGE_AGAIN {challenge}\n> ")
    stdout.flush()
    line = stdin.readline()
    if not line:
        raise VisualError("no response was typed")
    parts = line.strip().split()
    if len(parts) != 2 or parts[0] not in RESPONSES or parts[1] != challenge:
        raise VisualError(
            "the response must be exactly `<APPROVE_VISUAL|REJECT_VISUAL|"
            "CHANGE_AGAIN> <challenge>` with the challenge shown; nothing "
            "else is accepted and nothing is recorded")
    response = parts[0]
    decision_utc = _utc()
    response_doc = {
        "schema": RESPONSE_SCHEMA,
        "avatar_id": catalog.AVATAR_ID, "lineage_id": catalog.LINEAGE_ID,
        "request_id": req["request_id"], "operation_id": operation_id,
        "response": response, "decision_by": DECISION_BY,
        "decision_utc": decision_utc,
        "account_sid_sha256": _account_sid_sha256(),
        "host_identity_sha256": _host_identity_sha256(),
        "console_check": {"stdin_isatty": True, "stdout_isatty": True},
        "process_ancestry": list(ancestry if ancestry is not None
                                 else _process_ancestry()),
        "request_path": request_rel, "request_sha256": pair["request_sha256"],
        "request_receipt_path": receipt_rel,
        "request_receipt_sha256": pair["request_receipt_sha256"],
        "candidate_id": req["candidate_id"],
        "candidate_sha256": req["candidate_sha256"],
        "review_package_sha256": req["review_package_sha256"],
        "gate": req["gate"],
        "challenge_sha256": _sha256_text(challenge),
        "trust_limits": TRUST_LIMITS,
    }
    _schema(response_doc, RESPONSE_SCHEMA_FILE, "visual response")
    response_path = request_path.parent / f"response-{response}.json"
    response_bytes = _json_bytes(response_doc)
    _write_exclusive(response_path, response_bytes)
    response_rel = _rel(repo_root, response_path)
    response_sha = hashlib.sha256(response_bytes).hexdigest()
    journal.update({"response_receipt_path": response_rel,
                    "response_receipt_sha256": response_sha,
                    "response": response})
    _replace_atomic(result_path, _json_bytes(journal))

    event, _created = V.record(
        chronicle, candidate_id=req["candidate_id"],
        candidate_sha256=req["candidate_sha256"],
        human_test_request_id=req["request_id"],
        request_receipt_sha256=pair["request_receipt_sha256"],
        verdict=response, decision_by=DECISION_BY, decision_utc=decision_utc,
        user_quote=f"{response} {challenge}", evidence_path=response_rel,
        gate=req["gate"], evidence_source=V.RUNTIME_LOG, admitted_by="lead",
        request_receipt_path=receipt_rel, response_receipt_path=response_rel,
        response_receipt_sha256=response_sha)
    from factory import visualapproval
    resolution = visualapproval.resolve_visual_approval(
        repo_root, catalog.AVATAR_ID, req["gate"], req["candidate_id"],
        req["candidate_sha256"])
    journal.update({"decision_event_id": event["event_id"],
                    "chronicle_sha256": _sha256_file(chronicle.path),
                    "resolution": resolution["resolution"],
                    "resolution_why": resolution.get("why"),
                    "status": "COMPLETE"})
    _schema(journal, DECISION_RESULT_SCHEMA_FILE, "visual decision result")
    _replace_atomic(result_path, _json_bytes(journal))
    stdout.write(f"\nrecorded {response} for {req['candidate_id']} -> "
                 f"{resolution['resolution']}\n")
    return journal


# --- receipt verification for the resolver ---------------------------------------------

def verify_lz_receipts(repo_root, event: dict, candidate_sha256: str,
                       gate_name: str) -> list[str]:
    """Every reason a GATE-LZ-* decided event's receipts do not hold.
    Called by factory.visualapproval for GATE-LZ-* only."""
    repo_root = Path(repo_root)
    problems = []
    for key in ("request_receipt_path", "response_receipt_path",
                "response_receipt_sha256", "request_receipt_sha256"):
        if not event.get(key):
            problems.append(f"the decided event carries no {key}")
    if problems:
        return problems
    try:
        receipt_path = review._safe_under(
            repo_root, _abs(repo_root, event["request_receipt_path"]),
            "request receipt")
        response_path = review._safe_under(
            repo_root, _abs(repo_root, event["response_receipt_path"]),
            "response receipt")
    except ContractError as exc:
        return [str(exc)]
    if not receipt_path.is_file() or not response_path.is_file():
        return ["a receipt file the event names is absent"]
    if _sha256_file(receipt_path) != event["request_receipt_sha256"]:
        problems.append("request-receipt.json does not rehash to the event")
    if _sha256_file(response_path) != event["response_receipt_sha256"]:
        problems.append("the response file does not rehash to the event")
    try:
        receipt = review.load_request_receipt(receipt_path, repo_root=repo_root)
        response = _read_json(response_path, "visual response")
        _schema(response, RESPONSE_SCHEMA_FILE, "visual response")
    except ContractError as exc:
        return problems + [str(exc)]
    request_path = receipt_path.with_name("request.json")
    try:
        review.verify_request_pair(request_path, receipt_path, repo_root=repo_root)
    except ContractError as exc:
        problems.append(f"the request pair is not intact: {exc}")
    for key in ("request_id", "gate", "candidate_id", "candidate_sha256",
                "review_package_sha256"):
        if response.get(key) != receipt.get(key):
            problems.append(f"request receipt and response disagree on {key}")
    if response.get("request_receipt_sha256") != event["request_receipt_sha256"]:
        problems.append("the response binds a different request receipt")
    if response.get("candidate_sha256") != candidate_sha256:
        problems.append("the response is about other bytes")
    if response.get("gate") != gate_name:
        problems.append("the response answers another gate")
    if response.get("response") != (event.get("decision") or {}).get("verdict"):
        problems.append("the response word and the event verdict differ")
    if response.get("decision_by") != DECISION_BY:
        problems.append("decision_by is not the closed literal")
    return problems


# --- the freeze --------------------------------------------------------------------------

def freeze(plan, iteration_receipt, visual_request, candidate_location, result,
           *, repo_root) -> dict:
    """Publish and pin ONLY on the resolver's VERIFIED_APPROVAL."""
    from factory import visualapproval
    repo_root = Path(repo_root)
    plan_path = _abs(repo_root, plan)
    plan_doc = _read_json(plan_path, "component plan")
    component_id = plan_doc.get("component_id")
    foundation = load_foundation(repo_root)
    component = load_component_plan(component_id, repo_root, foundation)
    receipt = runner.load_receipt(iteration_receipt, repo_root=repo_root,
                                  require_staging=True)
    if receipt.component_id != component_id:
        raise VisualError("the iteration receipt is for another component")
    request_path = _abs(repo_root, visual_request)
    receipt_path = request_path.with_name("request-receipt.json")
    pair = review.verify_request_pair(request_path, receipt_path, repo_root=repo_root)
    req = pair["request"]
    if req["candidate_sha256"] != receipt.candidate_sha256 or \
            req["iteration_receipt_sha256"] != receipt.sha256:
        raise VisualError("the visual request is not about this receipt's bytes")
    selector = _review_selector(repo_root, component_id)
    if selector is None or selector.get("request_id") != req["request_id"]:
        raise VisualError("the review selector does not select this request")
    location = _abs(repo_root, candidate_location)
    if location.resolve() != Path(selector["candidate_location"]).resolve():
        raise VisualError(
            f"--candidate-location {location} is not the selector's current "
            f"location {selector['candidate_location']}; a freeze cannot "
            f"redirect publication")
    resolution = visualapproval.resolve_visual_approval(
        repo_root, catalog.AVATAR_ID, req["gate"], req["candidate_id"],
        req["candidate_sha256"])
    if resolution["resolution"] != "VERIFIED_APPROVAL":
        raise VisualError(
            f"the resolver answers {resolution['resolution']} for "
            f"{req['gate']} on {req['candidate_sha256'][:12]}: "
            f"{resolution.get('why')}. Nothing freezes without "
            f"VERIFIED_APPROVAL.")
    event_id = resolution.get("event_id")
    if not event_id:
        raise VisualError("the resolver approved without naming its event")
    # the parent's selector digest, when this corrects an earlier freeze
    expected_selector = None
    if receipt.sequence > 0:
        packet = runner.load_defect(receipt.defect_path, repo_root=repo_root)
        expected_selector = _read_json(packet.path, "defect packet").get(
            "prior_selector_sha256")
        current = store.selector_path(repo_root, component_id)
        if current.exists() and not expected_selector:
            raise VisualError(
                "a corrected candidate cannot freeze without the defect "
                "packet's bound prior selector digest")
    package = {"component_id": component_id, "sequence": receipt.sequence,
               "input_sha256": receipt.input_sha256,
               "foundation_sha256": receipt.foundation_sha256,
               "iteration_receipt_sha256": receipt.sha256}
    published = store.publish_component(location, repo_root=repo_root,
                                        package=package)
    if published.candidate_sha256 != receipt.candidate_sha256:
        raise VisualError("the published package's candidate digest differs "
                          "from the receipt; refusing to pin it")
    frozen = store.freeze_component(
        published, repo_root=repo_root, receipt_sha256=receipt.sha256,
        visual_decision_event_id=event_id,
        expected_selector_sha256=expected_selector,
        receipt_path=_rel(repo_root, receipt.path),
        visual_request_id=req["request_id"])
    result_path = _abs(repo_root, result)
    doc = {
        "schema": FREEZE_RESULT_SCHEMA,
        "component_id": component_id,
        "candidate_id": frozen.candidate_id,
        "candidate_sha256": frozen.candidate_sha256,
        "package_path": str(frozen.package_path),
        "package_digest": frozen.package_digest,
        "package_status": published.status,
        "pin_path": _rel(repo_root, frozen.selector_path),
        "version_pin_path": _rel(repo_root, frozen.version_pin_path),
        "version_pin_sha256": frozen.version_pin_sha256,
        "visual_decision_event_id": event_id,
        "request_id": req["request_id"],
        "frozen_utc": _utc(),
    }
    _write_exclusive(result_path, _json_bytes(doc))
    # the review selector is closed by the freeze
    sel_path = repo_root / Path(*review.REVIEW_SELECTORS_DIR.split("/")) / \
        f"{component_id}.json"
    closed = dict(selector)
    closed.update({"frozen": True, "freeze_result_path": str(result_path),
                   "candidate_location": str(frozen.package_path),
                   "pin_path": doc["pin_path"]})
    _replace_atomic(sel_path, _json_bytes(closed))
    return doc


# --- status readers --------------------------------------------------------------------

def _review_selector(repo_root, component_id):
    path = Path(repo_root) / Path(*review.REVIEW_SELECTORS_DIR.split("/")) / \
        f"{component_id}.json"
    return _read_json(path, "review selector") if path.is_file() else None


def _interactive_command(repo_root, request_path, decision_result) -> str:
    py = sys.executable
    return (f"& '{py}' -m tools.af.lord_z_components record-visual-decision "
            f"--request '{Path(request_path).resolve()}' --interactive "
            f"--result '{Path(decision_result).resolve()}'")


def review_status(pipeline, *, repo_root, component=None,
                  require_resolution=None) -> dict:
    """Exactly the one dependency-ready open review, or NONE."""
    from factory import visualapproval
    from factory.components.mission import load_direct_plan
    repo_root = Path(repo_root)
    plan = load_direct_plan(_abs(repo_root, pipeline), repo_root=repo_root)
    sel_dir = repo_root / Path(*review.REVIEW_SELECTORS_DIR.split("/"))
    open_reviews = []
    for path in sorted(sel_dir.glob("*.json")) if sel_dir.is_dir() else []:
        sel = _read_json(path, "review selector")
        if sel.get("schema") != review.REVIEW_SELECTOR_SCHEMA:
            raise VisualError(f"{path} is not a review selector")
        if sel.get("frozen") or sel.get("superseded_by"):
            continue                    # closed by a freeze, or archived by its correction
        if component and sel["component_id"] != component:
            continue
        # every bound input reopened and rehashed
        pair = review.verify_request_pair(sel["request_path"],
                                          sel["request_receipt_path"],
                                          repo_root=repo_root)
        if pair["request_sha256"] != sel["request_sha256"] or \
                pair["request_receipt_sha256"] != sel["request_receipt_sha256"]:
            raise VisualError(f"{path}: the archived request changed under the "
                              f"selector")
        receipt = runner.load_receipt(sel["iteration_receipt_path"],
                                      repo_root=repo_root, require_staging=True)
        if receipt.sha256 != sel["iteration_receipt_sha256"]:
            raise VisualError(f"{path}: the iteration receipt changed")
        inspect_doc = _read_json(Path(sel["inspect_result_path"]), "inspect result")
        if inspect_doc.get("status") != "COMPLETE":
            raise VisualError(f"{path}: the inspect transaction is not COMPLETE")
        resolution = visualapproval.resolve_visual_approval(
            repo_root, catalog.AVATAR_ID, sel["gate"], sel["candidate_id"],
            sel["candidate_sha256"])
        decision_path = Path(sel["decision_result_path"])
        decision = (_read_json(decision_path, "decision result")
                    if decision_path.is_file() else None)
        response_present = any(
            (Path(repo_root) / Path(*sel["request_path"].split("/"))).parent
            .joinpath(f"response-{r}.json").exists() for r in RESPONSES)
        if decision and decision.get("status") == "COMPLETE" and response_present:
            phase = "DECIDED"
        elif response_present or decision:
            phase = "DECISION_INCOMPLETE"
        else:
            phase = "AWAITING_VISUAL_DECISION"
        from factory.qa import approval_readiness
        readiness = approval_readiness.status(repo_root, catalog.AVATAR_ID,
                                               sel["candidate_sha256"], sel["component_id"])
        if phase == "AWAITING_VISUAL_DECISION" and not readiness["approval_request_allowed"]:
            phase = readiness["state"]
        row = dict(sel)
        row.update({"phase": phase, "resolution": resolution["resolution"],
                    "approval_readiness": readiness,
                    "resolution_why": resolution.get("why"),
                    "interactive_command": _interactive_command(
                        repo_root, repo_root / Path(*sel["request_path"].split("/")),
                        sel["decision_result_path"]),
                    "task_id": next((t for t, c in plan.component_of.items()
                                     if c == sel["component_id"]), None)})
        if not readiness["approval_request_allowed"]:
            row["interactive_command"] = None
        open_reviews.append(row)
    if require_resolution:
        open_reviews = [r for r in open_reviews
                        if r["phase"] == "DECIDED" and r["resolution"] == require_resolution]
    if not open_reviews:
        return {"phase": "NONE", "component_id": None, "request_path": None}
    if len(open_reviews) > 1:
        raise VisualError(
            f"{len(open_reviews)} open reviews are eligible at once "
            f"({[r['component_id'] for r in open_reviews]}); the pipeline "
            f"opens one review at a time and this reader refuses to pick")
    return open_reviews[0]


def correction_status(pipeline, *, repo_root, require_phase=None) -> dict:
    repo_root = Path(repo_root)
    sel_dir = repo_root / Path(*CORRECTION_SELECTORS_DIR.split("/"))
    rows = []
    for path in sorted(sel_dir.glob("*.json")) if sel_dir.is_dir() else []:
        sel = _read_json(path, "correction selector")
        if sel.get("schema") != CORRECTION_SELECTOR_SCHEMA:
            raise VisualError(f"{path} is not a correction selector")
        if sel.get("closed"):
            continue
        packet = runner.load_defect(sel["defect_packet_path"], repo_root=repo_root)
        if _sha256_file(packet.path) != sel["defect_packet_sha256"]:
            raise VisualError(f"{path}: the defect packet changed")
        module = repo_root / Path(*packet.iteration_module_path.split("/"))
        test = repo_root / Path(*packet.iteration_test_path.split("/"))
        red = sel.get("red_receipt")
        if red:
            if not test.is_file() or _sha256_file(test) != red["test_sha256"]:
                raise VisualError(f"{path}: the focused test changed after RED")
            phase = "READY_TO_RUN" if module.is_file() else "IMPLEMENTATION_REQUIRED"
        else:
            phase = "TEST_REQUIRED"
        row = dict(sel)
        row.update({"phase": phase, "red_proven": bool(red),
                    "iteration_module_path": packet.iteration_module_path,
                    "iteration_test_path": packet.iteration_test_path,
                    "dispatcher_path": packet.dispatcher_path,
                    "writer_census_test_path": packet.writer_census_test_path,
                    "next_iteration": f"i{packet.next_sequence:03d}"})
        rows.append(row)
    if require_phase:
        rows = [r for r in rows if r["phase"] == require_phase]
    if not rows:
        return {"phase": "NONE", "component_id": None}
    if len(rows) > 1:
        raise VisualError("more than one open correction; refusing to pick")
    return rows[0]


def open_correction_selector(packet: runner.DefectPacket, *, repo_root) -> Path:
    """`record-defect` owns runtime/lord-z/corrections/<component>.json."""
    repo_root = Path(repo_root)
    selector_path = (repo_root / Path(*CORRECTION_SELECTORS_DIR.split("/"))
                     / f"{packet.target_component_id}.json")
    defect_doc = _read_json(packet.path, "defect")
    sel = {
        "schema": CORRECTION_SELECTOR_SCHEMA,
        "component_id": packet.target_component_id,
        "defect_id": packet.defect_id,
        "defect_packet_path": _rel(repo_root, packet.path),
        "defect_packet_sha256": _sha256_file(packet.path),
        "parent_receipt_path": defect_doc["parent_receipt_path"],
        "plan_path": f"{catalog.CONTRACTS_DIR}/plans/{packet.target_component_id}.json",
        "source_pin_path": f"{catalog.CONTRACTS_DIR}/source-import.json",
        "run_evidence_dir": str(packet.path.parent),
        "red_receipt": None,
        "closed": False,
        "opened_utc": _utc(),
    }
    if selector_path.exists():
        existing = _read_json(selector_path, "correction selector")
        if not existing.get("closed"):
            raise VisualError(
                f"{selector_path} already tracks open correction "
                f"{existing.get('defect_id')}; one correction per component")
    _replace_atomic(selector_path, _json_bytes(sel))
    return selector_path


def withdraw_defect(defect, *, repo_root, reason: str) -> Path:
    """A packet recorded against a construction that was then ruled out
    (i004: a rebuilt torso, when Gary ruled the chest is exposed source
    skin) is withdrawn BEFORE any RED, module or run: the reason is
    recorded beside it, the packet stays as history, the selector
    closes so the same rejection can take a new packet. A packet with a
    sealed RED, a module on disk or a consumed marker is not withdrawn
    this way."""
    repo_root = Path(repo_root)
    packet = runner.load_defect(defect, repo_root=repo_root)
    if not str(reason or "").strip():
        raise VisualError("a withdrawal states its reason")
    module = repo_root / Path(*packet.iteration_module_path.split("/"))
    if module.exists():
        raise VisualError("the correction module exists; the packet is not withdrawable")
    if packet.path.with_name(packet.path.name + ".consumed.json").exists():
        raise VisualError("the packet was consumed by an iteration; withdraw that candidate")
    out = packet.path.with_name(packet.path.name + ".withdrawn.json")
    if out.exists():
        raise VisualError(f"{out} already withdraws this packet")
    selector_path = (repo_root / Path(*CORRECTION_SELECTORS_DIR.split("/"))
                     / f"{packet.target_component_id}.json")
    sel = _read_json(selector_path, "correction selector") if selector_path.is_file() else None
    if sel and sel.get("defect_id") == packet.defect_id and sel.get("red_receipt"):
        raise VisualError("RED is sealed for this packet; it is corrected or superseded by "
                          "a run, not withdrawn")
    doc = {
        "schema": DEFECT_WITHDRAWN_SCHEMA,
        "actor_type": "lead",
        "withdrawn_utc": _utc(),
        "defect_id": packet.defect_id,
        "defect_packet_path": _rel(repo_root, packet.path),
        "defect_packet_sha256": _sha256_file(packet.path),
        "target_component_id": packet.target_component_id,
        "parent_candidate_sha256": packet.parent_candidate_sha256,
        "next_sequence": packet.next_sequence,
        "reason": str(reason).strip(),
        "deleted": [],
    }
    out.write_bytes(_json_bytes(doc))
    if sel and sel.get("defect_id") == packet.defect_id and not sel.get("closed"):
        sel.update({"closed": True, "closed_utc": _utc(),
                    "closed_why": f"the packet was withdrawn by the Lead: {doc['reason']}",
                    "withdrawal_path": _rel(repo_root, out)})
        _replace_atomic(selector_path, _json_bytes(sel))
    return out


def record_correction_red(defect, test, junit, exit_code: int, *, repo_root) -> dict:
    """Seal the RED proof: failures, zero errors, module absent."""
    repo_root = Path(repo_root)
    packet = runner.load_defect(defect, repo_root=repo_root)
    test_path = _abs(repo_root, test)
    if _rel(repo_root, test_path) != packet.iteration_test_path:
        raise VisualError("the focused test is not the packet's derived test path")
    module = repo_root / Path(*packet.iteration_module_path.split("/"))
    if module.exists():
        raise VisualError("the correction module exists before RED was sealed")
    if int(exit_code) != 1:
        raise VisualError(f"pytest exit {exit_code} is not a test failure (1)")
    junit_path = _abs(repo_root, junit)
    import xml.etree.ElementTree as ET
    try:
        tree = ET.parse(junit_path)
    except (OSError, ET.ParseError) as exc:
        raise VisualError(f"junit unreadable: {exc}") from exc
    root = tree.getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    failures = sum(int(s.get("failures", 0)) for s in suites)
    errors = sum(int(s.get("errors", 0)) for s in suites)
    tests = sum(int(s.get("tests", 0)) for s in suites)
    if failures < 1 or errors != 0 or tests < 1:
        raise VisualError(
            f"RED requires >=1 failure and 0 errors: failures={failures}, "
            f"errors={errors}, tests={tests}")
    selector_path = (repo_root / Path(*CORRECTION_SELECTORS_DIR.split("/"))
                     / f"{packet.target_component_id}.json")
    if not selector_path.is_file():
        raise VisualError(f"no correction selector at {selector_path}; "
                          f"record-defect opens it first")
    sel = _read_json(selector_path, "correction selector")
    if sel.get("closed") or sel.get("defect_id") != packet.defect_id:
        raise VisualError("the correction selector does not track this defect")
    superseded = list(sel.get("superseded_red_receipts") or [])
    if sel.get("red_receipt"):
        # the test that failed is the test that passes. A focused test
        # refined while its module was written (i003: an instrument
        # measuring about the wrong centre) is proven RED again, with
        # the module absent, for its new text; the earlier seal stays
        # on record. The same text sealed twice proves nothing.
        if sel["red_receipt"]["test_sha256"] == _sha256_file(test_path):
            raise VisualError("RED is already sealed for this same test text")
        superseded.append(sel["red_receipt"])
    sel["superseded_red_receipts"] = superseded
    sel["red_receipt"] = {
            "schema": RED_RECEIPT_SCHEMA,
            "test_path": packet.iteration_test_path,
            "test_sha256": _sha256_file(test_path),
            "junit_path": _rel(repo_root, junit_path) if junit_path.is_relative_to(repo_root)
            else str(junit_path),
            "junit_sha256": _sha256_file(junit_path),
            "failures": failures, "errors": errors, "tests": tests,
            "exit_code": int(exit_code), "module_absent": True,
            "sealed_utc": _utc(),
    }
    _replace_atomic(selector_path, _json_bytes(sel))
    return sel
