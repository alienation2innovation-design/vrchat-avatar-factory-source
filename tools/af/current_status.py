"""One DERIVED status for one avatar, where every value carries its pointer.

WHY THIS EXISTS. Release documentation in this repository states things
that were true once. `README.md` led with an `M1A-R4-S1` status for four
milestones after it stopped being current, and a "frozen 54-bone" claim
outlived the contract it described. Nothing recomputed any of it, so
each sentence was a fact with no evidence pointer and an unbounded shelf
life.

The fix is not to correct the sentences. It is to make them DERIVE.

TEN THINGS, REPORTED SEPARATELY. Collapsing any two of these is the
failure this module exists to prevent, so they are ten named sections
and never one verdict:

    creation-system readiness .. workflow compiler authority ..
    technical candidate .. visual .. physical QA .. platform parity ..
    rights .. promotion .. publish .. known defects

A VALUE WITHOUT A POINTER IS NOT A VALUE. `Fact` refuses to be built
with an empty evidence list, so a number cannot enter this report by
being typed into it. That refusal is the whole mechanism; everything
else is derivation.

WHAT THIS MODULE DOES NOT DO. It computes nothing that an existing
certifier already computes honestly. `factory.readiness.certify`,
`factory.supervisor.certification.certify`,
`factory.workflow.compile.compile_workflow` and
`factory.chronicle.verdict.state_of` are CALLED, and their answers are
carried with a pointer back to them. Restating their logic here would
create a second authority that could drift from the first -- which is
the same class of defect as the stale prose.

It also approves nothing, appends nothing, and never turns UNMEASURED
into a pass. Gary is the visual gate.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCHEMA = "af-current-status/1"

PASS = "PASS"
FAIL = "FAIL"
RED = "RED"
UNMEASURED = "UNMEASURED"

DEFAULT_AVATAR = "lord-zyvrax"

#: The frozen `vrchat-humanoid-v2` core contract. Read, never asserted:
#: `len(BONE_NAMES_V2)` is the number, and line 110 of that file states
#: its own arithmetic. This module imports the module rather than
#: trusting the comment.
SKELETON_V2 = Path("blender_scripts") / "builder" / "v2" / "skeleton2.py"

#: Where the per-avatar parity contract records what its skeleton
#: assertions actually bind to. For `lord-zyvrax` this is the file that
#: WITHDREW the 48 count as the wrong character's rig.
PARITY_CONTRACT = Path("contracts") / "avatar-parity"

CHRONICLE = Path("chronicle")
GOLDEN = "golden-avatar.json"
EVENTS = "events.jsonl"

#: A superseded figure that is still quoted as live data somewhere is
#: the exact hazard this reader exists for, so it is looked up rather
#: than narrated. Each entry asserts only that a COMMITTED supersession
#: note exists at a path -- the reader checks the path and hashes it,
#: and drops the entry (reporting the drop) if it does not.
SUPERSESSION_NOTES = {
    "thumb_pinch_gap_mm=52.7458": (
        Path("docs") / "r14"
        / "LEAD-NOTE-52-7458-WAS-MEASURED-ON-THE-WRONG-HINGE.md",
        Path("docs") / "r14" / "LIVE-ARCHITECTURE-RECONCILIATION.md",
    ),
}


class EvidenceRefused(Exception):
    """A value tried to enter the report without a pointer."""


# ---------------------------------------------------------------------
# the pointer discipline
# ---------------------------------------------------------------------

def pointer(kind: str, ref: str, **detail) -> dict:
    """One place a value came from. `kind` says what sort of pointer."""
    if not kind or not ref:
        raise EvidenceRefused(
            f"a pointer needs both a kind and a ref; got {kind!r} / {ref!r}")
    out = {"kind": kind, "ref": ref}
    out.update(detail)
    return out


def fact(value, *, status: str, why: str, evidence: list) -> dict:
    """A value, its status, and WHERE IT CAME FROM -- or an exception.

    The refusal is deliberate and is the module's only real invariant.
    A status reader whose numbers can be typed in is a document with
    extra steps, so this constructor makes an unsourced value
    impossible rather than discouraged.

    `None` still needs a pointer: UNMEASURED is a measurement about the
    tree and the reader must be able to say which absence it looked at.
    """
    if not evidence:
        raise EvidenceRefused(
            f"refusing to report {value!r} ({status}): a value with no "
            f"evidence pointer is exactly the stale-fact defect this "
            f"module exists to prevent. Give it a pointer or report "
            f"UNMEASURED with a pointer at the absence.")
    if status not in (PASS, FAIL, RED, UNMEASURED):
        raise EvidenceRefused(f"unknown status {status!r}")
    return {"value": value, "status": status, "why": why,
            "evidence": list(evidence)}


def unmeasured(why: str, evidence: list) -> dict:
    """An absence, with a pointer at the thing that is absent."""
    return fact(None, status=UNMEASURED, why=why, evidence=evidence)


# ---------------------------------------------------------------------
# tree facts
# ---------------------------------------------------------------------

def _git(repo_root, *args: str) -> str:
    """Always with an explicit cwd.

    A `git rev-parse HEAD` that inherits the process cwd reports
    whichever tree the caller happens to be standing in, which is how a
    record ends up naming the wrong commit.
    """
    try:
        from factory.gitenv import git_env
        env = git_env()
    except Exception:                              # pragma: no cover
        env = None
    try:
        done = subprocess.run(("git", *args), cwd=str(repo_root),
                              capture_output=True, text=True, timeout=30,
                              env=env)
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def _sha256(path: Path):
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_events(repo_root, avatar_id: str) -> list:
    """The chronicle, read only.

    `factory.chronicle.writer.Chronicle` refuses to APPEND from a linked
    worktree and reads fine from one, so this uses it where it can and
    falls back to the file only if the import is unavailable.
    """
    path = Path(repo_root) / CHRONICLE / avatar_id / EVENTS
    try:
        from factory.chronicle.writer import Chronicle
        return list(Chronicle(repo_root, avatar_id).read())
    except Exception:                              # pragma: no cover
        out = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out.append(json.loads(line))
        except (OSError, ValueError):
            return []
        return out


def _event_pointer(event: dict, **detail) -> dict:
    return pointer("chronicle_event", event["event_id"],
                   event_type=event.get("event_type"),
                   status=event.get("status"),
                   logical_key=event.get("logical_key"),
                   timestamp_utc=event.get("timestamp_utc"), **detail)


def _superseded_ids(events: list) -> set:
    """Which events a later event LEGITIMATELY overtook.

    DELEGATED, NOT REIMPLEMENTED. This was a four-line copy of the loop
    in `factory/chronicle/writer.py`, and the day that loop learned a
    rule -- a human verdict is superseded only by a human verdict -- the
    copy did not. This report then went on saying the shipped avatar had
    NO visual verdict while the authority it claims to read said
    REJECT_VISUAL. A status report that contradicts the ledger it cites
    is worse than no report.

    Takes rows rather than a Chronicle because this module is handed a
    list of events it has already read, and re-reading the log here
    would make the report describe a file rather than its own input.
    """
    from factory.chronicle import writer as W

    by_id = {e.get("event_id"): e for e in events}
    return {eid for e in events for eid in (e.get("supersedes") or [])
            if W.may_supersede(e, by_id.get(eid))}


def _latest(events: list, event_type: str, live_only=True):
    superseded = _superseded_ids(events) if live_only else set()
    rows = [e for e in events if e.get("event_type") == event_type
            and e["event_id"] not in superseded]
    return rows[-1] if rows else None


# ---------------------------------------------------------------------
# the skeleton -- derived, and scoped
# ---------------------------------------------------------------------

def _load_skeleton_v2(root: Path):
    """Import the frozen skeleton module by its real package name.

    Pure math, no bpy -- the module says so itself and host-side tests
    already import it. `sys.path` is restored either way so a status
    read never leaves the caller's import state changed.
    """
    scripts = str(root / "blender_scripts")
    added = scripts not in sys.path
    if added:
        sys.path.insert(0, scripts)
    try:
        import importlib
        return importlib.import_module("builder.v2.skeleton2")
    finally:
        if added and scripts in sys.path:
            sys.path.remove(scripts)


def skeleton(repo_root, avatar_id: str, events: list) -> dict:
    """Core and total are DIFFERENT NUMBERS ABOUT DIFFERENT RIGS.

    This is the section most likely to be read carelessly, so it refuses
    to produce a single "bone count". `core_bones` is the frozen
    `vrchat-humanoid-v2` contract; `total_bones` is what THIS avatar's
    armature measures. For `lord-zyvrax` they are not two views of one
    rig -- the parity contract withdrew the core count as belonging to a
    different character altogether, and that withdrawal is reported here
    rather than smoothed over.
    """
    root = Path(repo_root)
    out = {}

    # --- the frozen core contract: import it, do not read its comment
    src = root / SKELETON_V2
    core_value, core_status, core_why = None, UNMEASURED, ""
    if src.is_file():
        try:
            # `skeleton2` does `from builder.v2 import rings`, so it only
            # loads with `blender_scripts/` on the path. Loading it under
            # its real package name is deliberate: exec-ing the file under
            # an invented name breaks that import and would silently
            # report the core count as UNMEASURED.
            mod = _load_skeleton_v2(root)
            core_value = len(mod.BONE_NAMES_V2)
            core_status = PASS
            core_why = (
                f"len(BONE_NAMES_V2) evaluated from the module itself: "
                f"{len(mod.FINGERS)} digits x 3 joints x 2 sides plus 24 "
                f"non-finger bones. The module's own line-110 comment "
                f"agrees, but the number here is the evaluated set, not "
                f"the comment.")
        except Exception as exc:
            core_why = f"{SKELETON_V2.as_posix()} would not import: {exc}"
    else:
        core_why = f"{SKELETON_V2.as_posix()} is not in this tree"

    core_evidence = [pointer("source_file", SKELETON_V2.as_posix(),
                             sha256=_sha256(src))]
    out["core_bones"] = fact(
        core_value, status=core_status,
        why=(core_why + "  SCOPE: this is the frozen `vrchat-humanoid-v2` "
             "contract, which is a REPO-LEVEL skeleton. It is not "
             "automatically this avatar's core -- see "
             "`core_bones_for_this_avatar`."),
        evidence=core_evidence)

    # --- what the per-avatar contract says about that number
    contract_path = root / PARITY_CONTRACT / f"{avatar_id}.json"
    contract = _read_json(contract_path)
    skel = (contract or {}).get("skeleton") or {}
    status_block = skel.get("core_bone_count_status") or {}
    contract_evidence = [pointer(
        "contract", (PARITY_CONTRACT / f"{avatar_id}.json").as_posix(),
        sha256=_sha256(contract_path),
        json_pointer="/skeleton/core_bone_count_status",
        contract_version=(contract or {}).get("version"))]

    if contract is None:
        out["core_bones_for_this_avatar"] = unmeasured(
            f"no parity contract at "
            f"{(PARITY_CONTRACT / f'{avatar_id}.json').as_posix()}, so "
            f"nothing in this tree says which core count binds to "
            f"{avatar_id}", contract_evidence)
    elif skel.get("core_bone_count") is None:
        out["core_bones_for_this_avatar"] = unmeasured(
            f"the parity contract sets `skeleton.core_bone_count` to null "
            f"ON PURPOSE. Recorded reason: "
            f"{status_block.get('why_withdrawn') or 'none given'}  "
            f"Consequence recorded in the same block: "
            f"{status_block.get('ENFORCEMENT_CONSEQUENCE_READ_THIS') or ''}",
            contract_evidence)
    else:
        out["core_bones_for_this_avatar"] = fact(
            skel["core_bone_count"], status=PASS,
            why="the parity contract asserts a core count for this avatar",
            evidence=contract_evidence + [pointer(
                "contract", skel.get("cite") or "no cite recorded")])

    # --- the measured total for THIS avatar
    measured = status_block.get("measured_bone_count")
    cite = status_block.get("evidence")
    generation = None
    ring = None
    for key, node in ((contract or {}).get("per_hand_assertions") or {}).items():
        del key, node
    # `ring_status` is where the contract records the generation the
    # count was measured on; find it without assuming its nesting.
    ring = _find_key(contract, "ring_status") if contract else None
    if isinstance(ring, dict):
        generation = ring.get("measured_generation")
        measured = ring.get("bone_count", measured)
        cite = ring.get("evidence", cite)

    if measured is None:
        out["total_bones"] = unmeasured(
            "no committed record in this tree measures this avatar's "
            "armature", contract_evidence)
    else:
        cite_path = root / cite if cite else None
        cite_sha = _sha256(cite_path) if cite_path else None
        evid = contract_evidence + [
            pointer("evidence_artifact", cite or "none",
                    sha256=cite_sha,
                    json_pointer="/armature/bone_count")]
        gen_event = None
        for event in events:
            if (event.get("event_type") == "promoted"
                    and generation
                    and str(event.get("recorded_sha256", "")).startswith(
                        generation)):
                gen_event = event
        if gen_event is not None:
            evid.append(_event_pointer(gen_event,
                                       binds="the generation measured"))
        out["total_bones"] = fact(
            measured, status=PASS,
            why=(f"the armature of generation {generation} measured "
                 f"{measured} bones. This is the WHOLE armature of this "
                 f"character, not a core contract, and the contract marks "
                 f"it OBSERVATION ONLY -- it is deliberately not promoted "
                 f"to an identity assertion."),
            evidence=evid)

    out["do_not_collapse_these"] = (
        "core_bones and total_bones answer different questions about "
        "different rigs. Subtracting one from the other produces a "
        "number that describes nothing.")
    return out


def _find_key(node, wanted):
    """First value under `wanted`, anywhere in a nested document."""
    if isinstance(node, dict):
        if wanted in node:
            return node[wanted]
        for value in node.values():
            found = _find_key(value, wanted)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_key(value, wanted)
            if found is not None:
                return found
    return None


# ---------------------------------------------------------------------
# the ten sections
# ---------------------------------------------------------------------

def creation_system_readiness(repo_root, avatar_id, events) -> dict:
    """AVATAR_CREATION_READY -- computed by `factory.readiness`, not here."""
    evid = [pointer("certifier", "factory/readiness.py::certify")]
    try:
        from factory import readiness
        report = readiness.certify(str(repo_root), avatar_id)
    except Exception as exc:
        return {"certification": unmeasured(
            f"factory.readiness.certify would not run here: {exc}", evid)}

    event = _latest([e for e in events
                     if e.get("gate") == "AVATAR_CREATION_READY"], "certified")
    if event is not None:
        evid.append(_event_pointer(event))
    verdict = report.get("verdict")
    return {
        "certification": fact(
            verdict, status=PASS if verdict == readiness.READY else FAIL,
            why=("the narrow question 'may avatar production safely "
                 "resume' -- whether the evidence system itself is "
                 "intact. It is INDEPENDENT of autonomy and of every "
                 "quality question below."),
            evidence=evid),
        "conditions": {row["condition"]: row["status"]
                       for row in report.get("conditions", [])},
        "does_not_certify": (event or {}).get("does_not_certify", []),
        "not_conflated_with": (
            "AVATAR_CREATION_READY says the ledger, its migration and its "
            "approval boundaries hold. It says nothing about whether any "
            "avatar looks good, is fit to publish, or may be built "
            "unattended."),
    }


def workflow_compiler_authority(repo_root, events) -> dict:
    """WORKFLOW_AUTHORITATIVE -- read off the compiler's own answer."""
    del events
    evid = [pointer("certifier",
                    "factory/workflow/compile.py::compile_workflow")]
    try:
        from factory.workflow import compile as workflow
        report = workflow.compile_workflow(str(repo_root))
    except Exception as exc:
        return {"WORKFLOW_AUTHORITATIVE": unmeasured(
            f"the workflow compiler would not run here: {exc}", evid)}

    for source in sorted({s["source"] for s in report["stages"]}):
        evid.append(pointer("contract", source,
                            sha256=_sha256(Path(repo_root) / source)))
    reasons = {}
    for stage in report["stages"]:
        reasons[stage["verdict"]] = reasons.get(stage["verdict"], 0) + 1
    return {
        "WORKFLOW_AUTHORITATIVE": fact(
            report["authoritative"],
            status=PASS if report["authoritative"] else FAIL,
            why=(f"{report['compiled_count']} of {report['stage_count']} "
                 f"declared stages satisfy all nine proofs. The compiler "
                 f"is authoritative only when every stage does."),
            evidence=evid),
        "stages": report["stage_count"],
        "compiled": report["compiled_count"],
        "why_stages_failed": reasons,
        "pipelines": report["pipelines"],
        "undeclared_capabilities": len(report["undeclared_capabilities"]),
    }


def technical_candidate(repo_root, avatar_id, events) -> dict:
    """What the CURRENT master is, and what the gates said about it."""
    root = Path(repo_root)
    golden_path = root / CHRONICLE / avatar_id / GOLDEN
    golden = _read_json(golden_path)
    evid = [pointer("master_pointer",
                    (CHRONICLE / avatar_id / GOLDEN).as_posix(),
                    sha256=_sha256(golden_path))]
    if not golden or not golden.get("master"):
        return {"candidate": unmeasured(
            "no committed master pointer, so this tree does not say which "
            "candidate is current", evid)}

    master = golden["master"]
    recorded = master.get("recorded_sha256")
    promotion = None
    for event in events:
        if (event.get("event_type") == "promoted"
                and event.get("recorded_sha256") == recorded):
            promotion = event
    if promotion is not None:
        evid.append(_event_pointer(promotion))

    on_disk = master.get("on_disk_sha256")
    agrees = bool(recorded) and recorded == on_disk
    out = {
        "candidate": fact(
            master.get("path"),
            status=PASS if agrees else UNMEASURED,
            why=("the master pointer's recorded and on-disk digests "
                 "agree" if agrees else
                 "the master pointer's recorded and on-disk digests do "
                 "not agree, or the artefact is not in this tree. "
                 "`builds/` is gitignored, so from a worktree this is "
                 "expected and is not evidence of drift."),
            evidence=evid),
        "sha256": fact(recorded, status=PASS if recorded else UNMEASURED,
                       why="the digest the promotion recorded",
                       evidence=evid),
        "generation": fact(
            (recorded or "")[:12] or None,
            status=PASS if recorded else UNMEASURED,
            why=("the 12-character generation label. A DISPLAY FORM: it "
                 "is never an identity and must not be stored as one."),
            evidence=evid),
        "promoted_utc": master.get("promoted_utc"),
        "promotion_chain_length": master.get("chain_length"),
    }
    if promotion is not None:
        out["gates_fixed_at_promotion"] = fact(
            promotion.get("gates_fixed") or [], status=PASS,
            why="gates this promotion recorded as moving to PASS",
            evidence=[_event_pointer(promotion)])
    out["not_a_claim"] = (
        "a promoted master is the candidate the factory carries forward. "
        "It is not a visual approval, not a physical QA pass, and not "
        "publish authorisation.")
    return out


def visual(repo_root, avatar_id, events) -> dict:
    """Derived through the ONE verdict authority, never re-implemented."""
    del repo_root
    evid = [pointer("certifier",
                    "factory/chronicle/verdict.py::state_of")]
    try:
        from factory.chronicle import verdict as V

        class _View:
            """`state_of` needs only `read` and `superseded_ids`."""

            def __init__(self, rows):
                self._rows = rows

            def read(self):
                return list(self._rows)

            def superseded_ids(self):
                return _superseded_ids(self._rows)

        state = V.state_of(_View(events))
        live = [v for v in V.verdicts_for(_View(events))
                if not v["superseded"]]
        unverifiable = V.UNVERIFIABLE_SOURCES
    except Exception as exc:
        return {"state": unmeasured(
            f"the verdict resolver would not run here: {exc}", evid)}

    for row in live:
        evid.append(_event_pointer(row, candidate_id=row.get("candidate_id"),
                                   evidence_source=row.get("evidence_source")))

    weak = [v for v in live if v.get("evidence_source") in unverifiable]
    out = {
        "state": fact(
            state["state"],
            status=PASS if state["visual"] == V.APPROVE_VISUAL else FAIL
            if state["visual"] else UNMEASURED,
            why=("the derived lifecycle state. Visual and physical are "
                 "tracked separately here and are never collapsed."),
            evidence=evid),
        "visual_verdict": fact(
            state["visual"], status=UNMEASURED if not state["visual"]
            else (PASS if state["visual"] == V.APPROVE_VISUAL else FAIL),
            why="the newest live visual verdict bound to a request",
            evidence=evid),
        "live_verdicts": len(live),
        # PASS here means "there are verdicts and all of them are
        # durable". With NO verdicts at all there is nothing to be clean
        # about, and reading that emptiness as PASS would be an absence
        # certifying itself -- caught by the empty-tree control in
        # tests/unit/af/test_current_status.py.
        "verdicts_on_unverifiable_evidence": fact(
            len(weak),
            status=UNMEASURED if (weak or not live) else PASS,
            why=(f"{len(weak)} of {len(live)} live verdict(s) cite an "
                 f"evidence source in {list(unverifiable)}, which "
                 f"verdict.py admits only as REPORTED and never as "
                 f"VERIFIED. A verdict that lives only in a conversation "
                 f"is a verdict the factory does not have."
                 + ("  There are no live verdicts at all, so this is "
                    "UNMEASURED rather than clean." if not live else "")),
            evidence=evid),
    }

    # The standing correction: the shipped head carries no post-authoring
    # visual approval, and the one approval that exists is scoped narrowly.
    for event in events:
        if event.get("logical_key") == "correction:no-post-authoring-head-approval":
            out["head_post_authoring_approval"] = unmeasured(
                event.get("claim", ""), [_event_pointer(event)])
        if event.get("gate") == "GATE-LB-VR1-VISUAL":
            decision = event.get("decision") or {}
            out["only_held_visual_gate"] = fact(
                f"{event.get('gate')}: {decision.get('verdict')}",
                status=PASS,
                why=(f"scope, verbatim: {decision.get('scope')}"),
                evidence=[_event_pointer(event)])
    out.setdefault("head_post_authoring_approval", None)
    out["gary_is_the_gate"] = (
        "no gate in this factory is visual. Nothing in this section may "
        "be produced by a worker, and no absence in it is a pass.")
    return out


def physical_qa(repo_root, avatar_id, events, current_generation) -> dict:
    """Requests vs ANSWERS, and whether an answer binds to today's master."""
    del repo_root, avatar_id
    requested, results = [], []
    for event in events:
        fields = event.get("ledger_fields") or {}
        if event.get("event_type") == "human_test_requested":
            requested.append((event, fields))
        elif event.get("event_type") == "human_test_result":
            results.append((event, fields))

    ledger_evidence = [pointer(
        "chronicle_event", "af-parity-ledger/1",
        ref_note="the migrated physical-test ledger rows",
        requested=len(requested), results=len(results))]
    if not requested and not results:
        return {"answered": unmeasured(
            "no human test was ever requested or answered for this avatar",
            ledger_evidence)}

    bound, stale = [], []
    for event, fields in results:
        row = {
            "result": fields.get("human_test_result"),
            "platform": fields.get("platform"),
            "environment": fields.get("environment"),
            "feature": fields.get("human_test_feature"),
            "generation": fields.get("generation"),
            "receipt_sha256": fields.get("receipt_sha256"),
            "event": _event_pointer(event),
        }
        if current_generation and fields.get("generation") == current_generation:
            bound.append(row)
        else:
            stale.append(row)

    return {
        "requested": fact(
            len(requested), status=PASS,
            why="human test requests recorded for this avatar",
            evidence=ledger_evidence),
        "answered": fact(
            len(results),
            status=PASS if results else UNMEASURED,
            why=(f"{len(results)} of {len(requested)} requests carry an "
                 f"answer. {len(requested) - len(results)} were asked and "
                 f"never resolved; an unanswered request is not a pass."),
            evidence=ledger_evidence + [row["event"] for row in
                                        bound + stale]),
        "binding_to_current_generation": fact(
            len(bound),
            status=PASS if bound else UNMEASURED,
            why=(f"{len(bound)} answered test(s) were run on the CURRENT "
                 f"master generation {current_generation!r}. "
                 f"{len(stale)} were run on a superseded generation and "
                 f"prove nothing about the candidate carried today -- "
                 f"this is the exact substitution "
                 f"docs/PRE-HUMAN-TEST-GATE.md exists to refuse."),
            evidence=ledger_evidence + [row["event"] for row in
                                        bound + stale]),
        "results": bound + stale,
        "environments_seen": sorted({r["environment"] for r in bound + stale
                                     if r["environment"]}),
        "not_a_substitute": (
            "a physical test never substitutes for missing automated "
            "verification, and LOCAL_BUILD_TEST evidence proves nothing "
            "about a LIVE_SERVER package."),
    }


def platform_parity(repo_root, avatar_id, events, current_generation) -> dict:
    """Windows and Android answered SEPARATELY, never as one number."""
    del repo_root, avatar_id
    per_platform = {}
    for name in ("Windows", "Android"):
        built, tested = [], []
        for event in events:
            fields = event.get("ledger_fields") or {}
            if fields.get("platform") == name:
                tested.append(event)
            build = event.get("unity_build") or {}
            target = str(build.get("build_target", ""))
            if (name == "Windows" and "Windows" in target) or (
                    name == "Android" and "Android" in target):
                built.append(event)

        evid = [pointer("chronicle_event", "af-parity-ledger/1",
                        ref_note=f"rows naming platform {name}",
                        rows=len(tested))]
        evid += [_event_pointer(e) for e in built]
        per_platform[name] = {
            "platform_built": fact(
                len(built), status=PASS if built else UNMEASURED,
                why=(f"{len(built)} recorded platform build(s) for {name}. "
                     f"A build receipt is a build receipt: it is not a "
                     f"server confirmation and not parity."),
                evidence=evid),
            "ledger_rows": fact(
                len(tested), status=PASS if tested else UNMEASURED,
                why=f"{len(tested)} physical-test ledger row(s) name {name}",
                evidence=evid),
            "receipts": [
                {"fbx_sha256": (e.get("unity_build") or {}).get("fbx_sha256"),
                 "vrca_sha256": (e.get("unity_build") or {}).get("vrca_sha256"),
                 "build_target": (e.get("unity_build") or {}).get(
                     "build_target"),
                 "event": _event_pointer(e)}
                for e in built],
        }

    # Whether the current master has a derivative on each platform at all.
    promotion = None
    for event in events:
        if (event.get("event_type") == "promoted" and current_generation
                and str(event.get("recorded_sha256", "")).startswith(
                    current_generation)):
            promotion = event
    still_open = (promotion or {}).get("gates_still_open") or {}
    quest = still_open.get("quest_good_budget")
    if promotion is not None and quest:
        per_platform["Android"]["derivative_of_current_master"] = unmeasured(
            f"the current master's own promotion record says: {quest}",
            [_event_pointer(promotion)])

    per_platform["never_collapse"] = (
        "Windows and Android are separate certifications. Platform "
        "presence is not version parity, and a manifest reference is not "
        "what Unity actually imported.")
    return per_platform


def rights(repo_root, avatar_id, events) -> dict:
    """The rights position, taken from the VERIFIED record that carries it."""
    del repo_root, avatar_id
    block, source = None, None
    for event in events:
        if event.get("rights"):
            block, source = event["rights"], event
    if block is None:
        return {"position": unmeasured(
            "no committed record in this tree states a rights position",
            [pointer("chronicle_event", "none",
                     ref_note="no event carries a `rights` block")])}

    evid = [_event_pointer(source)]
    out = {
        "position": fact(
            block.get("rights_mode"),
            status=PASS if block.get("rights_mode") else UNMEASURED,
            why=f"licence key {block.get('licence_key')!r}", evidence=evid),
        "commercial_use_cleared": fact(
            bool(block.get("commercial_use_cleared")),
            status=PASS if block.get("commercial_use_cleared") else FAIL,
            why=("commercial clearance is a separate question from "
                 "ownership and is answered here on its own."),
            evidence=evid),
        "block": block,
    }
    # Unverified claims about rights are reported AS unverified.
    for event in events:
        if (event.get("logical_key") == "memory:w2-open-items-and-licensing"
                and event.get("status") not in ("VERIFIED",)):
            out["unverified_claim"] = unmeasured(
                f"status {event.get('status')}: {event.get('claim')}",
                [_event_pointer(event)])
    out["human_boundary"] = (
        "licence acceptance, publishing and commercial release are Gary's "
        "to authorise. Nothing in this report authorises any of them.")
    return out


def promotion(repo_root, avatar_id, events) -> dict:
    """The promotion chain -- how many, and what the newest one superseded."""
    del repo_root, avatar_id
    superseded = _superseded_ids(events)
    promotions = [e for e in events if e.get("event_type") == "promoted"]
    if not promotions:
        return {"promotions": unmeasured(
            "no promotion has ever been recorded for this avatar",
            [pointer("chronicle_event", "none",
                     ref_note="no `promoted` event")])}
    live = [e for e in promotions if e["event_id"] not in superseded]
    newest = promotions[-1]
    return {
        "promotions": fact(
            len(promotions), status=PASS,
            why=f"{len(promotions)} promotion(s) recorded, {len(live)} live",
            evidence=[_event_pointer(e) for e in promotions]),
        "current": fact(
            newest.get("recorded_sha256"), status=PASS,
            why=(f"promoted {newest.get('timestamp_utc')}; supersedes "
                 f"{newest.get('supersedes_path') or 'nothing'}"),
            evidence=[_event_pointer(newest)]),
        "rollbacks": [
            {"event": _event_pointer(e),
             "why": str(e.get("why", ""))[:200]}
            for e in promotions
            if "ROLLBACK" in str(e.get("why", "")).upper()],
        "not_a_claim": (
            "promotion moves the factory's own pointer. It is not "
            "approval, not QA and not publication."),
    }


def publish(repo_root, avatar_id, events) -> dict:
    """Publication is the narrowest question here and the easiest to fake."""
    del repo_root, avatar_id
    published = [e for e in events
                 if e.get("event_type") in ("published", "uploaded")]
    environments = sorted({(e.get("ledger_fields") or {}).get("environment")
                           for e in events
                           if (e.get("ledger_fields") or {}).get(
                               "environment")})
    evid = [pointer("chronicle_event", "event_type=published|uploaded",
                    ref_note="searched the whole chronicle",
                    found=len(published),
                    environments_seen=environments)]
    return {
        "published": fact(
            bool(published), status=PASS if published else UNMEASURED,
            why=(f"{len(published)} publish/upload event(s) in the "
                 f"chronicle. Environments ever recorded: "
                 f"{environments or 'none'}. LIVE_SERVER never appearing "
                 f"means no record in this tree describes a package on "
                 f"the live server."),
            evidence=evid),
        "live_server_evidence": fact(
            "LIVE_SERVER" in environments,
            status=PASS if "LIVE_SERVER" in environments else UNMEASURED,
            why=("whether any recorded test ever ran against a live "
                 "server package rather than a local build"),
            evidence=evid),
        "gates_that_would_apply": [
            "AUTH_REQUIRED", "RIGHTS_CONFIRMATION",
            "FINAL_PRIVATE_PUBLISH_APPROVAL", "SOURCE_PARITY",
            "MOTION_CERTIFICATE"],
        "gates_cite": "factory/avatar/publish.py",
        "human_boundary": (
            "publishing needs Gary. This report never evaluates the "
            "publish gates and never records their outcome."),
    }


def known_defects(repo_root, avatar_id, events, current_generation) -> dict:
    """What the current master's OWN promotion record says is still open."""
    root = Path(repo_root)
    promotion_event = None
    for event in events:
        if (event.get("event_type") == "promoted" and current_generation
                and str(event.get("recorded_sha256", "")).startswith(
                    current_generation)):
            promotion_event = event
    if promotion_event is None:
        return {"open_gates": unmeasured(
            "no promotion record for the current generation, so nothing "
            "in this tree enumerates its open gates",
            [pointer("master_pointer",
                     (CHRONICLE / avatar_id / GOLDEN).as_posix())])}

    evid = [_event_pointer(promotion_event)]
    still_open = promotion_event.get("gates_still_open") or {}
    red = {k: v for k, v in still_open.items()
           if str(v).strip().upper().startswith("RED")}
    out = {
        "open_gates": fact(
            len(still_open), status=RED if red else UNMEASURED,
            why=(f"{len(still_open)} gate(s) recorded open on the current "
                 f"master, {len(red)} of them RED. The rest are "
                 f"UNMEASURED, and an UNMEASURED gate is not a passing "
                 f"gate."),
            evidence=evid),
        "gates": {k: fact(v, status=RED if str(v).upper().startswith("RED")
                          else UNMEASURED,
                          why="recorded by the promotion itself",
                          evidence=evid)
                  for k, v in sorted(still_open.items())},
        "superseded_figures": _supersessions(root, still_open),
    }
    return out


def _supersessions(root: Path, still_open: dict) -> dict:
    """A figure that is quoted live somewhere AND has been superseded.

    Each registry entry asserts only that a committed supersession note
    exists at a path. The note is checked and hashed; an entry whose note
    is missing is DROPPED and the drop is reported, so this cannot decay
    into prose about numbers nobody can find.
    """
    out = {}
    quoted = json.dumps(still_open)
    for key, paths in SUPERSESSION_NOTES.items():
        figure = key.split("=", 1)[-1]
        present = [(p, _sha256(root / p)) for p in paths
                   if (root / p).is_file()]
        if not present:
            out[key] = {"status": "REGISTRY_ENTRY_DROPPED",
                        "why": ("no committed supersession note exists at "
                                "any registered path, so this reader will "
                                "not assert the supersession"),
                        "looked_at": [p.as_posix() for p in paths]}
            continue
        out[key] = fact(
            figure,
            status=RED if figure in quoted else UNMEASURED,
            why=(f"{figure} is SUPERSEDED and is still quoted as live "
                 f"data in the current master's open-gate record"
                 if figure in quoted else
                 f"{figure} is SUPERSEDED and is no longer quoted in the "
                 f"current master's open-gate record"),
            evidence=[pointer("supersession_note", p.as_posix(), sha256=sha)
                      for p, sha in present])
    return out


# ---------------------------------------------------------------------
# the four flags
# ---------------------------------------------------------------------

def flags(repo_root, avatar_id, sections) -> dict:
    """Four flags, each DERIVED. None of them may be set by hand.

    `unattended_blender_trustworthy` and `LOOP_PRODUCTION_PROVEN` are
    already computed honestly by `factory.supervisor.certification`, so
    they are read from it. `WORKFLOW_AUTHORITATIVE` comes from the
    workflow compiler's own answer. `CLOSED_LOOP_AUTONOMY_READY` is the
    conjunction, and fails closed: an UNMEASURED input keeps it FALSE.
    """
    evid = [pointer("certifier",
                    "factory/supervisor/certification.py::certify")]
    out = {}
    try:
        from factory.supervisor import certification as C
        report = C.certify(str(repo_root), avatar_id)
        rows = {row["requirement"]: row for row in report["requirements"]}
    except Exception as exc:
        rows, report = {}, None
        out["_certifier_error"] = str(exc)

    def _from(requirement, name, why):
        row = rows.get(requirement)
        if row is None:
            return unmeasured(
                f"{requirement} was not computed here; fail closed", evid)
        return fact(
            row["status"] == C.PASS,
            status=PASS if row["status"] == C.PASS else FAIL,
            why=f"{why}  {requirement} = {row['status']}: {row['why']}",
            evidence=evid)

    out["unattended_blender_trustworthy"] = _from(
        "BLENDER_TRANSACTIONS_OWNED", "unattended_blender_trustworthy",
        "unattended authoring is trustworthy only when every reachable "
        "production mutation runs inside the capacity-1 lease.")
    out["LOOP_PRODUCTION_PROVEN"] = _from(
        "LOOP_PRODUCTION_PROVEN", "LOOP_PRODUCTION_PROVEN",
        "a loop that has never run is not a loop that works.")

    workflow = sections["workflow_compiler_authority"].get(
        "WORKFLOW_AUTHORITATIVE")
    out["WORKFLOW_AUTHORITATIVE"] = workflow

    inputs = [out["unattended_blender_trustworthy"],
              out["LOOP_PRODUCTION_PROVEN"], workflow]
    if report is not None:
        inputs.append(fact(
            rows.get("ORCHESTRATION_INVARIANTS", {}).get("status") == C.PASS,
            status=PASS if rows.get("ORCHESTRATION_INVARIANTS", {}).get(
                "status") == C.PASS else FAIL,
            why="the fourteen orchestration invariants",
            evidence=evid))
    ready = all(row and row["status"] == PASS and row["value"] is True
                for row in inputs)
    blocking = [name for name, row in
                (("unattended_blender_trustworthy",
                  out["unattended_blender_trustworthy"]),
                 ("LOOP_PRODUCTION_PROVEN", out["LOOP_PRODUCTION_PROVEN"]),
                 ("WORKFLOW_AUTHORITATIVE", workflow))
                if not row or row["status"] != PASS]
    out["CLOSED_LOOP_AUTONOMY_READY"] = fact(
        ready, status=PASS if ready else FAIL,
        why=(f"the conjunction of every autonomy gate, failing closed. "
             f"Blocking now: {blocking or 'nothing'}. UNMEASURED is not a "
             f"pass."),
        evidence=evid + [pointer("derived", "conjunction of the flags above",
                                 blocking=blocking)])
    out["independent_certifications"] = (
        "AVATAR_CREATION_READY and NO_AVATAR_CHANGE are INDEPENDENT "
        "certifications. Neither implies, and neither is implied by, "
        "CLOSED_LOOP_AUTONOMY_READY.")
    return out


# ---------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------

def current_status(repo_root=".", avatar_id=DEFAULT_AVATAR) -> dict:
    """One machine-readable status for one avatar. Read-only throughout."""
    root = Path(repo_root)
    events = read_events(root, avatar_id)

    golden = _read_json(root / CHRONICLE / avatar_id / GOLDEN) or {}
    recorded = (golden.get("master") or {}).get("recorded_sha256") or ""
    generation = recorded[:12] or None

    sections = {}
    sections["creation_system_readiness"] = creation_system_readiness(
        root, avatar_id, events)
    sections["workflow_compiler_authority"] = workflow_compiler_authority(
        root, events)
    sections["technical_candidate"] = technical_candidate(
        root, avatar_id, events)
    sections["visual"] = visual(root, avatar_id, events)
    sections["physical_qa"] = physical_qa(root, avatar_id, events, generation)
    sections["platform_parity"] = platform_parity(
        root, avatar_id, events, generation)
    sections["rights"] = rights(root, avatar_id, events)
    sections["promotion"] = promotion(root, avatar_id, events)
    sections["publish"] = publish(root, avatar_id, events)
    sections["known_defects"] = known_defects(
        root, avatar_id, events, generation)

    return {
        "schema": SCHEMA,
        "avatar_id": avatar_id,
        "repo_root": str(root),
        "head_sha": _git(root, "rev-parse", "HEAD") or None,
        "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD") or None,
        "generated_utc": _dt.datetime.now(
            _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "chronicle_events": len(events),
        "skeleton": skeleton(root, avatar_id, events),
        "sections": sections,
        "flags": flags(root, avatar_id, sections),
        "the_rule": (
            "every value in `sections` and `skeleton` carries an "
            "`evidence` list, and `fact()` refuses to build one without "
            "it. A number with no pointer cannot be in this report."),
        "what_this_never_says": [
            "that anything looks good -- Gary is the visual gate",
            "that any candidate is approved, promoted-to-ship, or "
            "publishable",
            "that an UNMEASURED status is a pass",
        ],
    }


def _flat(node, path=""):
    """Every Fact in the report, with the key path that reached it."""
    if isinstance(node, dict):
        if "evidence" in node and "status" in node and "value" in node:
            yield path, node
            return
        for key, value in node.items():
            yield from _flat(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _flat(value, f"{path}[{i}]")


def render(report: dict) -> str:
    """The same data, for a person. Nothing is computed here."""
    out = [f"CURRENT STATUS -- {report['avatar_id']}",
           f"  HEAD        {report['head_sha']} ({report['branch']})",
           f"  generated   {report['generated_utc']}",
           f"  chronicle   {report['chronicle_events']} events", ""]

    out.append("FLAGS")
    for name, row in sorted(report["flags"].items()):
        if not isinstance(row, dict) or "status" not in row:
            continue
        out.append(f"  {row['status']:10} {name} = {row['value']}")
    out.append("")

    out.append("SKELETON")
    for name, row in report["skeleton"].items():
        if isinstance(row, dict) and "status" in row:
            out.append(f"  {row['status']:10} {name} = {row['value']}")
    out.append(f"  note: {report['skeleton']['do_not_collapse_these']}")
    out.append("")

    for name, section in report["sections"].items():
        out.append(name.replace("_", " ").upper())
        for key, row in _flat(section):
            out.append(f"  {row['status']:10} {key} = {row['value']}")
        out.append("")

    counts = {}
    for _, row in _flat(report):
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    out.append("TOTALS  " + "  ".join(f"{k}={v}" for k, v in
                                      sorted(counts.items())))
    out.append("")
    out.append("This report approves nothing. UNMEASURED is not a pass.")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        "af-current-status",
        description="Print the derived status of one avatar.")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--avatar", default=DEFAULT_AVATAR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    report = current_status(args.repo_root, args.avatar)
    text = (json.dumps(report, indent=2, sort_keys=True, default=str)
            if args.json else render(report))
    sys.stdout.write(text if text.endswith("\n") else text + "\n")
    # Exit 0 always: this REPORTS. A status reader that exited nonzero on
    # a red status would make "print the status" a failing command, and
    # the point is that it can be run anywhere, any time.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
