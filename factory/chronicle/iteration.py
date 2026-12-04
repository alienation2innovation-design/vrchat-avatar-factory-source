"""One iteration: retrieve lessons first, account for what was learned last.

WHY THIS EXISTS. Lesson retrieval used to be a sentence in a lane
brief, and a sentence cannot notice that the log it names has gone
empty. Recording was the same: the 2026-09-24 wrist session withdrew
three of its own numbers, found a false green in a shipped candidate,
and was told by Gary that a proposal went the wrong way -- all of it
committed as evidence, none of it retained as a lesson.

So an iteration is now a pair of local receipts:

    open   -- lessons retrieved (their set digest is recorded), HEAD
              SHA, kind (`plan` or `writer`), subject, parent;
    close  -- a DECLARATION disposing of every correction, retraction,
              false green and rejected approach, cross-checked against
              a mechanical scan of what changed since `open`.

and the Lord Z writer launch refuses without a live `writer` iteration
whose lesson digest still matches a fresh retrieval.

AUTHORITY IS BOUND, NOT INFERRED (2026-09-24 audit). A plan records the
product, mission, lineage, final-target sha256, source-candidate sha256,
scope and lesson digest; a writer inherits them from an OPEN, intact
plan; every receipt carries a self-digest; and `require_open` joins the
receipts against the live reference contract, a fresh retrieval and the
launch's own expectations. A plan's `kind` says it was opened once --
record_not_live `closed_parent_authorizes_writer` is what happened when
that was read as "it authorises this writer now".

WHAT THE SCAN IS AND IS NOT. It greps lines ADDED since the open SHA
(plus untracked files; never commit messages) for a fixed vocabulary --
withdrawn, retract, REFUSED, false green, "as Gary said", VISUAL_REFUSED,
supersedes -- and names the FILES. It interprets nothing and records no
conversation. It is a local cross-check on a declaration a Lead writes,
which is the opposite of the upstream `record_trajectory_feedback` tool
this repository removed: that one shipped a user's corrections off the
machine automatically; this one refuses to close until a person-shaped
declaration accounts for them, and nothing leaves the workspace.

RECEIPTS ARE LOCAL STATE, NOT HISTORY. They live under gitignored
`builds/_work/iterations/<product>/`. What is durable is the lesson a
close admits -- that goes to the Chronicle through `lessons.admit_lesson`.
Live state (is an iteration open? is it stale?) is DERIVED from the
receipts plus a fresh retrieval every time, never cached.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from factory.chronicle import lessons as L
from factory.chronicle.writer import Chronicle

OPEN_SCHEMA = "af-iteration-open/2"
#: Receipts written before authority was bound. They are history: they
#: never authorise a writer and never block a new iteration.
LEGACY_OPEN_SCHEMA = "af-iteration-open/1"
#: The DECLARATION a Lead writes to close an iteration (unchanged).
CLOSE_SCHEMA = "af-iteration-close/1"
#: The receipt `close` writes. Separate from the declaration's schema so
#: a declaration can never be mistaken for a receipt.
CLOSE_RECEIPT_SCHEMA = "af-iteration-close-receipt/2"
ROOT = Path("builds") / "_work" / "iterations"

#: What a PLAN binds and a WRITER inherits. A launch's expectations are
#: compared against these, and each receipt's self-digest covers them.
AUTHORITY_FIELDS = ("product", "mission", "lineage_id", "target_sha256",
                    "source_sha256", "scope", "lesson_set_digest", "work",
                    "recipe_set", "invocations")

#: A plan that deliberately binds no source candidate. Any launch that
#: HAS a subject then refuses, because "NONE" matches no sha256.
NONE_SOURCE = "NONE"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

OPEN, CLOSED, TAMPERED, LEGACY = "OPEN", "CLOSED", "TAMPERED", "LEGACY"

#: Keys `iterations()` adds when reading; never part of a digest.
_DERIVED_KEYS = ("state", "dir", "tamper")

REFERENCE_DIR = Path("contracts") / "reference"
KINDS = ("plan", "writer")
ITEM_KINDS = ("GARY_CORRECTION", "RETRACTION", "FALSE_GREEN",
              "REJECTED_APPROACH")
DISPOSITIONS = ("ADMITTED", "ALREADY_RECORDED", "NOT_A_LESSON", "PROPOSED")
#: PROPOSED:<repo path> -- the lesson exists only as a validated proposal; it is NOT retained or enforced. Admission waits for
#: its enforcement and negative regression (Codex sequencing, 2026-10-08) and is `lessons admit`'s job, never this close's.
#: A successful writer close must say what happens to the METHOD it proved.
OUTCOMES = ("SUCCESS", "FAILED", "ABANDONED")
RETENTION = ("ADMIT_LESSON", "UPDATE_RECIPE", "NON_TRANSFERABLE_WITH_REASON")

#: What the omission scan looks for in ADDED lines. Case-insensitive
#: except the upper-case verdict words, which are matched exactly so a
#: `refusals: []` key is not a hit.
SCAN_PATTERNS = (
    re.compile(r"withdrawn|withdraw\b|retract", re.I),
    re.compile(r"false[ -]green", re.I),
    re.compile(r"as gary said", re.I),
    re.compile(r"\bREFUSED\b|VISUAL_REFUSED|REJECT_VISUAL|CHANGE_AGAIN"),
    re.compile(r"\bsupersedes\b", re.I),
)

#: Never scanned: the logs a close itself appends to, and receipts.
SCAN_EXCLUDE = (re.compile(r"^chronicle/[^/]+/events\.jsonl$"),
                re.compile(r"^builds/"))
SCAN_SUFFIXES = (".md", ".json", ".txt", ".py", ".jsonl")
SCAN_MAX_BYTES = 2_000_000


class IterationError(Exception):
    """A refusal. The message names what to do instead."""


class EvidenceUnreadable(IterationError):
    """A refusal because evidence could not be READ (locked, malformed), as opposed to evidence that was read and refuses.  A reader that caches derived state must not keep
    this one: the evidence may be readable a moment later (audit 2026-11-12 O6-R1)."""


def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(repo_root, *args) -> str:
    out = subprocess.run(["git", "-C", str(repo_root), *args],
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace")
    if out.returncode != 0:
        raise IterationError(f"git {' '.join(args)} failed: "
                             f"{out.stderr.strip()[:300]}")
    return out.stdout


def _dir(repo_root, product) -> Path:
    return Path(repo_root) / ROOT / product


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, doc):
    """Exclusive: a receipt is never overwritten, not even by its twin."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")


def receipt_digest(doc: dict) -> str:
    """sha256 over the canonical receipt, minus the digest itself and the
    keys a reader derives. It detects an EDITED receipt; it is not a
    signature, and a forger who recomputes it is caught by the live join
    in `require_open` (target contract, fresh retrieval, parent state)."""
    body = {k: v for k, v in doc.items()
            if k != "receipt_digest" and k not in _DERIVED_KEYS}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _intact(doc) -> bool:
    return (isinstance(doc, dict)
            and doc.get("receipt_digest") == receipt_digest(doc))


def iterations(repo_root, avatar_id) -> list:
    """Every iteration of the product, oldest first, with DERIVED state:
    OPEN, CLOSED, TAMPERED (a receipt that fails its self-digest or does
    not name its own directory) or LEGACY (written before authority was
    bound; never authorises, never blocks)."""
    product = L.product_scope(repo_root, avatar_id)["product"]
    base = _dir(repo_root, product)
    if not base.is_dir():
        return []
    out = []
    for child in sorted(base.iterdir()):
        opened = child / "open.json"
        if not opened.is_file():
            continue
        try:
            doc = _read(opened)
        except (ValueError, OSError):
            doc = {"iteration_id": child.name, "opened_utc": "",
                   "kind": None}
            doc.update(state=TAMPERED, dir=child.as_posix(),
                       tamper="open.json is not readable JSON")
            out.append(doc)
            continue
        doc.setdefault("iteration_id", child.name)
        doc.setdefault("opened_utc", "")
        closed = child / "close.json"
        tamper = None
        if doc.get("schema") == LEGACY_OPEN_SCHEMA:
            state = LEGACY
        elif (doc.get("schema") != OPEN_SCHEMA or not _intact(doc)
              or doc.get("iteration_id") != child.name):
            state, tamper = TAMPERED, "open.json fails its receipt digest"
        elif closed.is_file():
            try:
                close_doc = _read(closed)
            except (ValueError, OSError):
                close_doc = None
            if not (_intact(close_doc)
                    and close_doc.get("schema") == CLOSE_RECEIPT_SCHEMA
                    and close_doc.get("iteration_id") == child.name):
                state, tamper = TAMPERED, "close.json fails its receipt digest"
            else:
                state = CLOSED
        else:
            state = OPEN
        doc["state"] = state
        doc["dir"] = child.as_posix()
        if tamper:
            doc["tamper"] = tamper
        out.append(doc)
    return sorted(out, key=lambda d: (str(d.get("opened_utc")),
                                      str(d.get("iteration_id"))))


def _refuse_tampered(docs):
    bad = [f"{d['iteration_id']} ({d.get('tamper')})" for d in docs
           if d["state"] == TAMPERED]
    if bad:
        raise IterationError(
            f"TAMPERED iteration receipt(s): {bad}. A receipt that no "
            f"longer matches its own digest authorises nothing and blocks "
            f"every Lord Z launch until it is removed by a person who has "
            f"looked at it (builds/_work/iterations/ is local state).")


def _find(repo_root, avatar_id, iteration_id):
    for doc in iterations(repo_root, avatar_id):
        if doc["iteration_id"] == iteration_id:
            return doc
    raise IterationError(f"no iteration {iteration_id!r} for "
                         f"{avatar_id!r}")


# --- live authority ----------------------------------------------------

def reference_target(repo_root, product):
    """The product's rank-1 final appearance target, or None when the
    product has no reference contract. {sha256, contract_path,
    contract_sha256, lineage_id}. Refuses a contract it cannot read
    honestly."""
    rel = REFERENCE_DIR / f"{product}-final-target.json"
    path = Path(repo_root) / rel
    if not path.is_file():
        return None
    try:
        doc = _read(path)
    except (ValueError, OSError) as exc:
        raise EvidenceUnreadable(f"{rel.as_posix()} is unreadable: {exc}")
    ranked = [h for h in doc.get("hierarchy") or [] if h.get("rank") == 1]
    if len(ranked) != 1 or not _SHA256.match(str(ranked[0].get("sha256"))):
        raise IterationError(f"{rel.as_posix()} names no single rank-1 "
                             f"target with a full sha256")
    if doc.get("avatar_id") not in (None, product):
        raise IterationError(f"{rel.as_posix()} is for "
                             f"{doc.get('avatar_id')!r}, not {product!r}")
    # A HISTORICAL or NEGATIVE appearance control (or a source the project forbids as appearance authority) can never be the CURRENT rank-1 target.
    status = str(ranked[0].get("status") or doc.get("status") or "CURRENT")
    if status.upper() != "CURRENT":
        raise IterationError(f"{rel.as_posix()}: the rank-1 entry is {status!r}, not a CURRENT appearance authority")
    pol = Path(repo_root) / "avatar-projects" / product / "PROJECT.json"
    if pol.exists():
        # A package that exists and cannot be read has an UNKNOWN policy.  Reading it as "nothing is forbidden" dropped the restriction exactly when it could not be checked
        # (audit 2026-11-12 O6-R1): refuse, and say why.  A product with no package at all has no policy to apply.
        from factory.avatar.active_mission import appearance_policy
        policy, problem = appearance_policy(pol)
        if problem:
            raise EvidenceUnreadable(f"{rel.as_posix()}: the forbidden appearance sources cannot be established: {problem}")
        forbidden = {str(x.get("sha256")) for x in policy.get("forbidden_appearance_sources") or [] if isinstance(x, dict)}
        if ranked[0]["sha256"] in forbidden:
            raise IterationError(f"{rel.as_posix()}: the rank-1 target {ranked[0]['sha256'][:12]} is a forbidden appearance source in the project's appearance policy (superseded; negative control only)")
    return {"sha256": ranked[0]["sha256"], "contract_path": rel.as_posix(),
            "contract_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "lineage_id": doc.get("lineage_id")}


def _mission_for(product):
    """(mission, lineage) the direct mission names for this product, or
    (None, None). Imported lazily; the mission module has no heavy deps."""
    from factory.components import mission as M
    if product == M.AVATAR_ID:
        return M.MILESTONE, M.LINEAGE_ID
    return None, None


def live_authority(repo_root, avatar_id) -> dict:
    """What authority for this product IS, derived now: product, mission,
    lineage, final target, lesson digest. Never read from a receipt."""
    retrieved = L.retrieve(repo_root, avatar_id)
    scope = retrieved["scope"]
    product = retrieved["product"]
    lineage = scope.get("current_lineage_id")
    mission, mission_lineage = _mission_for(product)
    if mission is not None and lineage != mission_lineage:
        raise IterationError(
            f"the identity contract names lineage {lineage!r} but mission "
            f"{mission} names {mission_lineage!r}; authority cannot be "
            f"derived while they disagree")
    target = reference_target(repo_root, product)
    if mission is not None and target is None:
        where = (REFERENCE_DIR / f"{product}-final-target.json").as_posix()
        raise IterationError(
            f"product {product!r} is under mission {mission} and has no "
            f"final target contract at {where}; a plan cannot bind a "
            f"target that does not exist")
    if target and target.get("lineage_id") not in (None, lineage):
        raise IterationError(
            f"{target['contract_path']} is for lineage "
            f"{target['lineage_id']!r}, not {lineage!r}")
    return {"product": product, "mission": mission, "lineage_id": lineage,
            "target_sha256": (target or {}).get("sha256"),
            "target_contract": target,
            "lesson_set_digest": retrieved["lesson_set_digest"],
            "retrieved": retrieved}


def _has_package(repo_root, product) -> bool:
    from factory.avatar import project as P
    return product in P.REQUIRED_PRODUCTS or P.package_path(repo_root, product).is_file()


def project_work(repo_root, product, action, *, subject_sha256=None) -> dict:
    """The WORK the product's project package derives for `action` now:
    region, derivation, construction source (re-hashed) and objects. The
    package is the authority; a job or a session never supplies this."""
    from factory.avatar import project as P
    try:
        proj = P.load_project(repo_root, product)
        return P.work_request(proj, action, repo_root=repo_root,
                              subject_sha256=subject_sha256)
    except P.ProjectError as exc:
        raise IterationError(str(exc))


#: The work fields a job CARRIES, a plan binds and the gate compares --
#: through ONE normaliser, `project.canonical_work`.
WORK_FIELDS = ("region", "derivation", "construction_source", "acceptance", "appearance_authority")


def _canonical(repo_root, work) -> dict:
    from factory.avatar import project as P
    return P.canonical_work(work, repo_root=repo_root)


def _differs(what, field, have, want) -> str:
    from factory.avatar import project as P
    words = (" (the construction source -- path, bytes, objects and appearance "
             "-- is re-derived from the package, never trusted from a job)"
             if field.startswith("construction_source") else "")
    return (f"{what} {field} {P.field_value(have, field)!r}; the project "
            f"package derives {P.field_value(want, field)!r}{words}")


def job_work(repo_root, product, action, *, subject_sha256=None) -> dict:
    """EXACTLY {region, derivation, construction_source, acceptance}, in
    canonical form, as the project package derives them for `action` now.
    What a job builder stamps and what the launch gate compares."""
    work = project_work(repo_root, product, action, subject_sha256=subject_sha256)
    return _canonical(repo_root, work)


def _job_product_action_subject(job):
    job = job or {}
    product = job.get("avatar_id") or job.get("product")
    subject = job.get("subject")
    source = subject.get("sha256") if isinstance(subject, dict) else None
    return product, job.get("action"), source


def stamp_work(repo_root, job: dict) -> dict:
    """A copy of `job` carrying the canonical work the package derives for
    its action. The ONLY way a job builder sets those four fields. A job that
    already carries one with a DIFFERENT canonical value refuses, naming the
    field: a builder's value is never silently overwritten, because the
    stage would otherwise run on whichever the caller happened to set."""
    product, action, source = _job_product_action_subject(job)
    if not product:
        raise IterationError("the job declares no avatar_id; there is no "
                             "project package to stamp its work from")
    if not action:
        raise IterationError("the job names no action; there is no work to "
                             "stamp")
    want = job_work(repo_root, product, action, subject_sha256=source)
    have = _canonical(repo_root, job)
    from factory.avatar import project as P
    for field in (*WORK_FIELDS, "comparison_obligation"):
        if field not in job:
            continue
        probe = dict(want)
        probe[field] = have.get(field)
        diff = P.first_difference(probe, want)
        if diff:
            raise IterationError(
                "stamp_work refused: " + _differs("the job already carries",
                                                  diff, have, want)
                + ". A stamp never overwrites a job's work.")
    return {**job, **want}


def job_expectations(repo_root, job: dict) -> dict:
    """What a launch KNOWS from its own job file: product, lineage, the
    live final target, the subject it will write from (if any) and -- for a
    product with a project package -- the WORK it asks for.

    The Blender stage reads its construction path, objects, appearance
    sources and acceptance FROM THE JOB, so the job must carry all four work
    fields and they must EQUAL, canonically, what the package derives now;
    the first differing field is named. (It used to compare only the
    construction sha256 and objects, and only when the job declared them.)"""
    job = job or {}
    product = job.get("avatar_id") or job.get("product")
    if not product:
        raise IterationError("the job declares no avatar_id; a launch "
                             "cannot state which product it writes")
    resolved = L.product_scope(repo_root, product)["product"]
    target = reference_target(repo_root, resolved)
    subject = job.get("subject")
    source = subject.get("sha256") if isinstance(subject, dict) else None
    out = {"product": resolved, "lineage_id": job.get("lineage_id"),
           "target_sha256": (target or {}).get("sha256"),
           "source_sha256": source}
    from factory.avatar import project as P
    if _has_package(repo_root, resolved) or P.tagged_avatar_authoring(job):
        # A product with a project package states the WORK it asks for:
        # re-derived from the package here, never trusted from the job
        # (record_not_live `plan_authorizes_any_action`).
        action = job.get("action")
        if not action:
            raise IterationError(
                f"the job names no action; a {resolved!r} launch must state "
                f"the work it asks for (action, region, source, derivation)")
        work = project_work(repo_root, resolved, action, subject_sha256=source)
        required = (*WORK_FIELDS, "comparison_obligation") if "comparison_obligation" in work else WORK_FIELDS
        missing = [f for f in required if f not in job]
        if missing:
            raise IterationError(
                f"the job does not carry its work: {missing[0]} (a Lord Z job "
                f"carries {list(WORK_FIELDS)}, stamped by "
                f"iteration.stamp_work from the project package)")
        from factory.avatar import project as P
        want = _canonical(repo_root, work)
        have = _canonical(repo_root, job)
        diff = P.first_difference(have, want)
        if diff:
            raise IterationError(
                f"REFUSED for {action!r}: "
                + _differs("the job carries", diff, have, want))
        if "comparison_obligation" in work:
            from factory.qa import source_comparison as SC
            try:
                # Re-read current evidence at the actual launch boundary.
                # Successful source postflight alone does not grant adoption.
                SC.require_parent_use(repo_root, work["comparison_obligation"], work=work)
            except SC.ComparisonError as exc:
                raise IterationError(str(exc)) from exc
        out["work"] = work
    return out


# --- open ------------------------------------------------------------

def open_iteration(repo_root, avatar_id, *, kind, subject, parent=None,
                   scope=None, source_sha256=None, mission=None,
                   actions=None, regions=None, acknowledge_gaps=None,
                   invocations=None) -> dict:
    """Retrieve lessons and open one iteration. Returns the receipt.

    A PLAN binds authority: product, mission, lineage and final target
    (all DERIVED now, never supplied), the source candidate
    (`source_sha256`, a full sha256 or NONE_SOURCE), a `scope` in words,
    and the lesson digest just retrieved.

    A WRITER binds nothing of its own: it INHERITS every authority field
    from its parent, and the parent must be a plan that is OPEN, intact,
    current against a fresh retrieval, and still agreeing with the live
    authority. A closed, stale, missing, tampered or foreign plan
    refuses (record_not_live `closed_parent_authorizes_writer`).

    Refuses while any other iteration of the product is OPEN -- except a
    writer under its own open plan -- and while any receipt is TAMPERED.
    """
    if kind not in KINDS:
        raise IterationError(f"kind {kind!r}; allowed {list(KINDS)}")
    if not str(subject or "").strip():
        raise IterationError("an iteration needs a subject")
    live = live_authority(repo_root, avatar_id)
    retrieved = live.pop("retrieved")
    product = live["product"]
    existing = iterations(repo_root, avatar_id)
    _refuse_tampered(existing)
    software_intake = None
    if kind == "plan":
        software_intake = _software_intake(repo_root)             # before the recipe set is bound, so a plan is never made stale by its own intake
        if parent:
            raise IterationError("a plan has no parent")
        if not str(scope or "").strip():
            raise IterationError("a plan needs --scope: the work it "
                                 "authorises, in words")
        if source_sha256 != NONE_SOURCE and \
                not _SHA256.match(str(source_sha256 or "")):
            raise IterationError(
                f"a plan needs --source-sha256: the full sha256 of the "
                f"source candidate it plans from, or {NONE_SOURCE!r} for "
                f"work that has none (not {source_sha256!r})")
        if mission is not None and mission != live["mission"]:
            raise IterationError(f"mission {mission!r} is not this "
                                 f"product's mission {live['mission']!r}")
        work = None
        if actions:
            # The plan binds the WORK of each action it authorises, as the
            # project package derives it now; a launch must match it exactly.
            subj = source_sha256 if source_sha256 != NONE_SOURCE else None
            work = {"actions": {a: project_work(repo_root, product, a,
                                                subject_sha256=subj)
                                for a in dict.fromkeys(actions)}}
        authority = {"product": product, "mission": live["mission"],
                     "lineage_id": live["lineage_id"],
                     "target_sha256": live["target_sha256"],
                     "source_sha256": source_sha256, "scope": scope.strip(),
                     "lesson_set_digest": live["lesson_set_digest"],
                     "work": work,
                     "recipe_set": plan_recipes(repo_root, work, scope, subject,
                                                regions=regions,
                                                acknowledged=acknowledge_gaps),
                     "invocations": _checked_invocations(invocations)}
    else:
        if not parent:
            raise IterationError(
                "a writer iteration needs --parent <plan iteration id>: "
                "lessons are retrieved before PLANNING, not first at "
                "launch time")
        for name, value in (("scope", scope),
                            ("source_sha256", source_sha256),
                            ("mission", mission), ("actions", actions),
                            ("regions", regions),
                            ("acknowledge_gaps", acknowledge_gaps),
                            ("invocations", invocations)):
            if value is not None:
                raise IterationError(
                    f"a writer does not set {name}; it inherits every "
                    f"authority field from its plan")
        parent_doc = _find(repo_root, avatar_id, parent)
        _live_plan(parent_doc, live)
        _recipes_current(repo_root, parent_doc, f"parent plan {parent}")
        authority = {k: parent_doc.get(k) for k in AUTHORITY_FIELDS}
    blocking = [d["iteration_id"] for d in existing
                if d["state"] == OPEN and d["iteration_id"] != parent]
    if blocking:
        raise IterationError(
            f"iteration(s) {blocking} are still OPEN. Close them with "
            f"`python -m tools.af.lessons close` -- disposing of every "
            f"correction, retraction, false green and rejected approach "
            f"-- before opening another.")
    text = L.brief(retrieved)
    head = _git(repo_root, "rev-parse", "HEAD").strip()
    stamp = _utc()
    # Random, not derived: two opens of one subject in the same second
    # are two iterations, and a content hash once made them one.
    short = uuid.uuid4().hex[:8]
    iteration_id = f"{kind}-{stamp.replace(':', '').replace('-', '')}-{short}"
    receipt = {
        "schema": OPEN_SCHEMA, "iteration_id": iteration_id,
        "kind": kind, "subject": subject, "parent": parent,
        "head_sha": head, "opened_utc": stamp,
        **authority,
        "target_contract": live["target_contract"],
        "requested_as": avatar_id,
        "lesson_counts": retrieved["counts"],
        "lesson_warnings": retrieved["warnings"],
        "brief_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "brief": text,
        # the recipes this work resolved, in words; the binding itself is
        # `recipe_set` (an authority field every writer inherits)
        "recipe_brief": recipe_brief(repo_root, authority.get("recipe_set"))
        + _queue_brief(repo_root, product)
        + _learning_brief(repo_root, product, authority, subject) + _intake_line(software_intake),
        "software_intake": software_intake,
        "dirty_baseline": dirty_baseline(repo_root),
    }
    receipt["receipt_digest"] = receipt_digest(receipt)
    _write(_dir(repo_root, product) / iteration_id / "open.json", receipt)
    return receipt


def _live_plan(parent_doc: dict, live: dict) -> None:
    """Refuse unless `parent_doc` is a plan that authorises NOW."""
    pid = parent_doc.get("iteration_id")
    if parent_doc.get("kind") != "plan":
        raise IterationError(f"parent {pid!r} is a "
                             f"{parent_doc.get('kind')} iteration, not a "
                             f"plan")
    if parent_doc["state"] != OPEN:
        raise IterationError(
            f"parent plan {pid!r} is {parent_doc['state']}, not OPEN. A "
            f"plan's receipt says it was opened once; only an OPEN, intact "
            f"plan authorises a writer. Open a new plan.")
    _agree(parent_doc, live, f"parent plan {pid}")


def _agree(doc: dict, live: dict, what: str) -> None:
    """The receipt's bound authority against the authority derived now."""
    for field, word in (("product", "product"), ("mission", "mission"),
                        ("lineage_id", "lineage"),
                        ("target_sha256", "target")):
        if doc.get(field) != live.get(field):
            raise IterationError(
                f"{what} bound {word} {doc.get(field)!r}, but the live "
                f"{word} is {live.get(field)!r}. Authority bound to "
                f"something else authorises nothing here.")
    if doc.get("lesson_set_digest") != live["lesson_set_digest"]:
        raise IterationError(
            f"{what} retrieved lessons "
            f"{str(doc.get('lesson_set_digest'))[:12]}, but the product's "
            f"lesson set is now {live['lesson_set_digest'][:12]} -- a "
            f"lesson was admitted, superseded or re-classified since. "
            f"Close it and open a new one so the new lesson is read.")


# --- the writer gate -------------------------------------------------

def require_open(repo_root, avatar_id, *, kind="writer",
                 expect=None) -> dict:
    """The live iteration a launch may run under, or a refusal.

    `expect` is what the LAUNCH knows -- any of product, lineage_id,
    target_sha256, source_sha256, lesson_set_digest, mission. Each key
    present with a non-None value must equal what the iteration bound;
    `source_sha256` present means the launch writes from that subject,
    and a plan bound to another source (or to NONE) refuses it.
    """
    docs = iterations(repo_root, avatar_id)
    _refuse_tampered(docs)
    live_docs = [d for d in docs if d["state"] == OPEN
                 and d.get("kind") == kind]
    if not live_docs:
        raise IterationError(
            f"no OPEN {kind} iteration for {avatar_id!r}. Retrieve the "
            f"lessons first: `python -m tools.af.lessons open --avatar "
            f"{avatar_id} --kind plan --subject ... --scope ... "
            f"--source-sha256 ...`, then `open --kind writer --parent "
            f"<plan id>`.")
    if len(live_docs) > 1:
        raise IterationError(f"{len(live_docs)} OPEN {kind} iterations "
                             f"({[d['iteration_id'] for d in live_docs]}); "
                             f"exactly one may run")
    doc = live_docs[0]
    live = live_authority(repo_root, avatar_id)
    live.pop("retrieved")
    if kind == "writer":
        parent = doc.get("parent")
        parent_doc = next((d for d in docs
                           if d["iteration_id"] == parent), None)
        if parent_doc is None:
            raise IterationError(
                f"writer iteration {doc['iteration_id']} names parent "
                f"{parent!r}, and no such plan exists")
        _live_plan(parent_doc, live)
        drift = [f for f in AUTHORITY_FIELDS
                 if doc.get(f) != parent_doc.get(f)]
        if drift:
            raise IterationError(
                f"writer iteration {doc['iteration_id']} does not carry "
                f"its plan's authority ({drift} differ); a writer only "
                f"ever inherits")
    _agree(doc, live, f"iteration {doc['iteration_id']}")
    _recipes_current(repo_root, doc, f"iteration {doc['iteration_id']}")
    _meets(doc, expect or {}, repo_root)
    return doc


# --- production recipes (factory/recipes) ----------------------------

def _resolve(repo_root, regions, text, acknowledged):
    """The ONE resolution plans record and writers re-check: recipes, then fail-closed coverage."""
    from factory import recipes as R
    from factory.recipes import coverage as CV
    try:
        found = R.recipe_set(repo_root, regions=regions, text=text)
        cov = CV.require_plan_coverage(repo_root, found, regions, text, acknowledged)
    except R.RecipeError as exc:
        raise IterationError(f"the production recipes cannot be resolved: {exc}")
    except CV.CoverageRefused as exc:
        raise IterationError(str(exc))
    found["resolved_from"]["acknowledged"] = sorted(set(acknowledged or ()))
    found["coverage"] = cov
    found["digest"] = R.digest({"recipes_digest": found["digest"], "coverage": cov,
                                "acknowledged": found["resolved_from"]["acknowledged"]})
    return found


def plan_recipes(repo_root, work, scope, subject, regions=None,
                 acknowledged=None) -> dict:
    """The recipe binding a plan records, resolved NOW from the regions its
    actions work on (plus any declared `regions`) and the words of its scope
    and subject. Automatic: a session does not choose whether the hand recipe
    applies to hand work. FAIL-CLOSED: every region must belong to a declared
    coverage category, a COVERED category's required recipes must resolve, and
    a GAP must be acknowledged by name -- an empty resolution authorises nothing."""
    names = sorted(({(w or {}).get("region") for w in
                     ((work or {}).get("actions") or {}).values()}
                    | set(regions or ())) - {None})
    text = " ".join(str(x or "") for x in (scope, subject)).strip()
    return _resolve(repo_root, names, text, acknowledged)


def _recipes_current(repo_root, doc, what) -> None:
    """A plan's recorded recipes must still be the ones that resolve, byte for
    byte. A recipe or the coverage contract edited, added or removed since the
    plan opened makes it stale (and its writers refuse), exactly as a newly
    admitted lesson does."""
    bound = doc.get("recipe_set")
    if not isinstance(bound, dict) or "coverage" not in bound:
        raise IterationError(
            f"{what} recorded no production recipe coverage (it predates "
            f"fail-closed recipe resolution). Close it and open a new plan so "
            f"the recipes that apply to its work are resolved and recorded.")
    frm = bound.get("resolved_from") or {}
    now = _resolve(repo_root, frm.get("regions") or [], frm.get("text") or "",
                   frm.get("acknowledged") or [])
    if now["digest"] != bound.get("digest"):
        was = {r["recipe_id"]: r["sha256"][:12] for r in bound.get("recipes") or []}
        is_ = {r["recipe_id"]: r["sha256"][:12] for r in now["recipes"]}
        raise IterationError(
            f"{what} recorded recipes {was} (coverage "
            f"{str((bound.get('coverage') or {}).get('coverage_sha256'))[:12]}), but the same "
            f"work now resolves {is_} (coverage {now['coverage']['coverage_sha256'][:12]}): a "
            f"recipe or the coverage contract was edited, added or removed since. Close it and "
            f"open a new plan so the current recipe is read.")


def _checked_invocations(invocations):
    """Structured authorised invocations a plan binds (or None). Malformed ones refuse the plan."""
    if invocations is None:
        return None
    from factory.iterate import invocation as INV
    if not isinstance(invocations, list) or not invocations:
        raise IterationError("invocations must be a non-empty list of authorised-invocation documents")
    for i, doc in enumerate(invocations):
        bad = INV.validate_authorized(doc)
        if bad:
            raise IterationError(f"invocations[{i}] is invalid: " + "; ".join(bad))
    return invocations


def require_production_writer(repo_root, product, stage, *, expect=None, region=None,
                              invocation=None) -> dict:
    """The gate every production entry point (stage launcher or authoring CLI) calls: an OPEN, intact,
    current writer under an OPEN, current plan, and -- fail-closed -- the recipes its stage's coverage
    category REQUIRES must be bound in that plan. Refuses before anything is staged or opened."""
    from factory.recipes import coverage as CV
    doc = require_open(repo_root, product, kind="writer", expect=expect or {})
    try:
        CV.require_stage_recipes(repo_root, stage, doc.get("recipe_set"), region=region)
    except CV.CoverageRefused as exc:
        raise IterationError(str(exc))
    if invocation is not None:
        from factory.iterate import invocation as INV
        try:
            INV.require_authorized(doc.get("invocations"), invocation)
        except INV.InvocationRefused as exc:
            raise IterationError(str(exc))
    return doc


def cli_gate(repo_root, product, stage, *, invocation, expect=None, region=None) -> dict:
    """`require_production_writer` for an authoring CLI: exits with REFUSED before anything is staged,
    opened or written. A CLI that creates or changes a candidate calls this first."""
    from factory.chronicle import lessons as LL
    try:
        if not isinstance(invocation, dict):
            raise IterationError("an authoring CLI must pass the structured invocation it was asked to run")
        return require_production_writer(repo_root, product, stage, expect=expect, region=region,
                                         invocation=invocation)
    except (IterationError, LL.LessonError) as exc:
        raise SystemExit(f"REFUSED: {stage} is {product!r} production work without live authority "
                         f"(open, intact, current plan + writer with its required recipes): {exc}")


def _software_intake(repo_root):
    """Research-inbox intake at plan opening (ADVISORY: it never blocks a plan).  Every new observation gets its one entry and disposition; an unchanged inbox adds nothing; an unreadable inbox or source
    is recorded as unknown.  Returns what the plan records: {readable, new[], known, unknown_sources[], table_sha256}."""
    try:
        from factory.recipes import learning as LN
        got = LN.ingest(repo_root)
        table = Path(repo_root) / LN.TABLE
        return {"readable": got["readable"], "new": got["new"], "known": len(got["known"]), "unknown_sources": got["unknown_sources"],
                "table_sha256": hashlib.sha256(table.read_bytes()).hexdigest() if table.is_file() else None}
    except Exception as exc:  # noqa: BLE001
        return {"readable": False, "new": [], "known": 0, "unknown_sources": ["<the intake itself failed: %s>" % str(exc)[:160]], "table_sha256": None}


def _intake_line(intake) -> str:
    if not intake:
        return ""
    nl = chr(10)
    return ("  research inbox at this plan opening: %s; %d new observation(s) recorded%s; %d already known; unknown (not unchanged, blocks nothing): %s" % (
        "read" if intake["readable"] else "NOT READABLE", len(intake["new"]), (" (" + ", ".join(intake["new"]) + ")") if intake["new"] else "", intake["known"],
        ", ".join(intake["unknown_sources"]) or "none")) + nl


def _learning_brief(repo_root, product, authority, subject) -> str:
    """What every new job retrieves before it authors anything (Gary, 2026-11-05): the retained parts of the plan's source candidate, the audited methods, the attempts already rejected on the parts it
    touches, and the software changes awaiting qualification (factory/recipes/learning.py).  Text only: it binds no authority field, so it never makes a plan stale, and a retrieval that cannot be
    derived says so instead of blocking the plan."""
    try:
        from factory.recipes import learning as LN
        src = authority.get("source_sha256")
        work = authority.get("work") or {}
        return LN.brief(repo_root, product, source_sha256=src if isinstance(src, str) and len(src) == 64 else None, regions=tuple(work.get("regions") or ()),
                        text=" ".join(str(x) for x in (subject, authority.get("scope")) if x))
    except Exception as exc:  # noqa: BLE001
        nl = chr(10)
        return nl + nl + "RETAINED PARTS / PROVEN METHODS: retrieval unavailable (%s)" % str(exc)[:200] + nl


def _queue_brief(repo_root, product) -> str:
    from factory.chronicle import review_queue as Q
    return Q.brief(repo_root, product)


def recipe_brief(repo_root, bound) -> str:
    """The recipe section of a brief: what applies, why, and each step."""
    from factory import recipes as R
    if not isinstance(bound, dict) or not bound.get("recipes"):
        return "\n\nPRODUCTION RECIPES: none apply to this work.\n"
    parts = ["\n\nPRODUCTION RECIPES (resolved automatically; METHOD only -- "
             "every verdict they cite is bound to its own candidate):"]
    for r in bound["recipes"]:
        parts.append(f"[{r['applies_because']}]")
        parts.append(R.summary(repo_root, r["recipe_id"]))
    return "\n".join(parts) + "\n"


def _meets(doc, expect, repo_root) -> None:
    for field, word in (("lineage_id", "lineage"),
                        ("target_sha256", "target"),
                        ("mission", "mission"),
                        ("lesson_set_digest", "lesson digest")):
        want = expect.get(field)
        if want is not None and want != doc.get(field):
            raise IterationError(
                f"the launch expects {word} {want!r}; iteration "
                f"{doc['iteration_id']} is bound to {doc.get(field)!r}")
    if expect.get("product") is not None:
        want = L.product_scope(repo_root, expect["product"])["product"]
        if want != doc.get("product"):
            raise IterationError(
                f"the launch writes product {want!r} (asked as "
                f"{expect['product']!r}); iteration {doc['iteration_id']} "
                f"is bound to product {doc.get('product')!r}")
    if expect.get("work") is not None:
        _meets_work(doc, expect["work"])
    source = expect.get("source_sha256")
    if source is not None and source != doc.get("source_sha256"):
        raise IterationError(
            f"the launch writes from source {str(source)[:12]}; iteration "
            f"{doc['iteration_id']} is bound to source "
            f"{str(doc.get('source_sha256'))[:12]}. A plan authorises the "
            f"candidate it names and no other -- open a plan for this "
            f"source.")


def _meets_work(doc, want) -> None:
    """The launch's work (derived from the package now) against what the
    plan bound for that action. Every field must agree."""
    iid = doc["iteration_id"]
    bound = doc.get("work")
    action = want.get("action")
    if not bound or not bound.get("actions"):
        raise IterationError(
            f"iteration {iid} binds no work: a plan opened without --action "
            f"authorises no Lord Z action. Open a plan that names "
            f"{action!r} and the work it does.")
    entry = bound["actions"].get(action)
    if entry is None:
        raise IterationError(
            f"iteration {iid} does not authorise action {action!r}; it binds "
            f"{sorted(bound['actions'])}. A plan authorises the actions it "
            f"names and no other.")
    # ONE normaliser for both sides: a package edit since the plan opened --
    # an appearance path, an acceptance threshold or its meaning -- refuses
    # exactly as a region or derivation change does.
    from factory.avatar import project as P
    bound_work = P.canonical_work(entry)
    live_work = P.canonical_work(want)
    field = P.first_difference(bound_work, live_work)
    if field:
        raise IterationError(
            f"iteration {iid} bound {field} "
            f"{P.field_value(bound_work, field)!r} for {action!r}; the project "
            f"now derives {P.field_value(live_work, field)!r}. The package "
            f"changed since the plan opened: open a plan that binds the work "
            f"as it is now.")


# --- the omission scan -----------------------------------------------

def _scannable(path: str) -> bool:
    if any(p.search(path) for p in SCAN_EXCLUDE):
        return False
    return path.endswith(SCAN_SUFFIXES)


def _sha(path: Path):
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def dirty_baseline(repo_root) -> dict:
    """{path: sha256} of every scannable file already dirty or untracked.

    Taken at open so the scan at close does not blame this iteration for
    work that was sitting uncommitted before it began. A file that
    CHANGES after open is scanned again in full -- over-inclusive, and
    that is the safe direction.
    """
    repo_root = Path(repo_root)
    names = set(_git(repo_root, "diff", "--name-only", "HEAD").splitlines())
    names |= set(_git(repo_root, "ls-files", "--others",
                      "--exclude-standard").splitlines())
    return {rel: _sha(repo_root / rel) for rel in sorted(names)
            if _scannable(rel) and (repo_root / rel).is_file()}


def _hits_in(lines):
    return sorted({p.pattern for p in SCAN_PATTERNS
                   for line in lines if p.search(line)})


def omission_scan(repo_root, since_sha, baseline=None) -> list:
    """Files and commits since `since_sha` whose ADDED text names a
    correction-shaped word. Returns [{source, patterns}].

    A file in `baseline` whose bytes still hash the same was already
    dirty at open and has not been touched since; it is skipped.
    """
    repo_root = Path(repo_root)
    baseline = baseline or {}
    hits = []
    diff = _git(repo_root, "diff", "-U0", "--no-color", since_sha)
    current, added = None, {}
    for line in diff.splitlines():
        if line.startswith("+++ "):
            name = line[4:]
            current = name[2:] if name.startswith("b/") else None
            continue
        if current and line.startswith("+") and not line.startswith("+++"):
            added.setdefault(current, []).append(line[1:])
    untracked = _git(repo_root, "ls-files", "--others",
                     "--exclude-standard").splitlines()
    for rel in untracked:
        path = repo_root / rel
        if path.is_file() and path.stat().st_size <= SCAN_MAX_BYTES:
            try:
                added.setdefault(rel, []).extend(
                    path.read_text(encoding="utf-8").splitlines())
            except (UnicodeDecodeError, OSError):
                continue
    for rel, lines in sorted(added.items()):
        if not _scannable(rel):
            continue
        if rel in baseline and baseline[rel] == _sha(repo_root / rel):
            continue
        found = _hits_in(lines)
        if found:
            hits.append({"source": rel, "patterns": found})
    # COMMIT MESSAGES ARE NOT READ, deliberately. Nothing in factory/
    # asks git for message text, so a commit message can never become a
    # ruling (record_not_live `subagent_prose_reads_as_authority`). The
    # cost is named rather than hidden: a correction that exists ONLY in
    # a commit message is not seen here. Committed FILE changes are, via
    # the diff above.
    return hits


# --- close -----------------------------------------------------------

def _covers(ref: str, source: str) -> bool:
    return str(ref or "").replace("\\", "/") == source


def _event_ids(repo_root, avatar_id):
    ids = {}
    for member in L.product_scope(repo_root, avatar_id)["chronicles"]:
        if member["state"] != L.PRESENT:
            continue
        for row in Chronicle(repo_root, member["avatar_id"]).read():
            ids[row.get("event_id")] = (member["role"], row)
    return ids


def _names_evidence(row: dict, evidence_path) -> bool:
    """Does this row record THIS evidence (its subject or evidence path)?"""
    if not evidence_path:
        return False
    want = str(evidence_path).replace("\\", "/")
    subject = row.get("subject")
    subject = subject if isinstance(subject, dict) else {}
    for ref in (subject.get("path"), row.get("evidence_path")):
        if ref and _covers(ref, want):
            return True
    return False


def _retention_problems(repo_root, avatar_id, opened, declaration) -> list:
    """A writer's SUCCESS may not disappear into an agent report: every reusable method must be
    admitted as a lesson, written into a recipe, or declared non-transferable with a reason. And no
    recorded worker result produced during the iteration may still be UNREVIEWED."""
    from factory.chronicle import review_queue as Q
    out = []
    if opened.get("kind") == "writer":
        outcome = declaration.get("outcome")
        if outcome not in OUTCOMES:
            out.append(f"a writer close declares outcome {list(OUTCOMES)}, not {outcome!r}")
        elif outcome == "SUCCESS":
            ret = declaration.get("retention") or []
            if not ret:
                out.append("a SUCCESS close needs `retention`: one entry per reusable method with "
                           f"disposition {list(RETENTION)} (a method that stays in an agent report is lost)")
            ids = _event_ids(repo_root, avatar_id)
            for i, r in enumerate(ret):
                where = f"retention[{i}]"
                disp = r.get("disposition")
                if not str(r.get("method") or "").strip():
                    out.append(f"{where} names no method")
                if disp not in RETENTION:
                    out.append(f"{where}.disposition {disp!r}; allowed {list(RETENTION)}")
                elif disp == "ADMIT_LESSON":
                    found = ids.get(str(r.get("ref") or "").strip())
                    if not found or found[0] != L.CURRENT or found[1].get("event_type") != L.LESSON_EVENT \
                            or L.is_empty_lesson(found[1]):
                        out.append(f"{where}: ADMIT_LESSON ref {r.get('ref')!r} is not a non-empty "
                                   f"lesson_retained row in the CURRENT log")
                elif disp == "UPDATE_RECIPE":
                    from factory import recipes as R
                    rid, _, sha = str(r.get("ref") or "").partition("@")
                    try:
                        ok = len(sha) >= 8 and any(d["recipe_id"] == rid and d["_sha256"].startswith(sha)
                                                   for d in R.load_all(repo_root))
                    except R.RecipeError:
                        ok = False
                    if not ok:
                        out.append(f"{where}: UPDATE_RECIPE ref must be <recipe_id>@<sha256 prefix> of a "
                                   f"registered recipe as it is now, not {r.get('ref')!r}")
                elif disp == "NON_TRANSFERABLE_WITH_REASON" and len(str(r.get("reason") or "").strip()) < 20:
                    out.append(f"{where}: NON_TRANSFERABLE_WITH_REASON needs a reason of substance")
    for e in Q.pending(repo_root, opened["product"], since_utc=opened.get("opened_utc")):
        out.append(f"recorded result {e['entry_id']} ({e['event_type']}: {e['headline']!r}) is still UNREVIEWED "
                   f"in the Lead review queue; verify and resolve it (`lessons queue`) before closing")
    return out


def _proposal_problems(repo_root, rel: str) -> list:
    """A PROPOSED disposition must name an existing repository file holding `{"lessons": [..]}` whose entries each carry a headline and a
    general rule. It proves a proposal exists; it never proves the lesson is retained or enforced."""
    path = (Path(repo_root) / rel).resolve()
    try:
        path.relative_to(Path(repo_root).resolve())
    except ValueError:
        return [f"proposal {rel!r} is outside the repository"]
    if not path.is_file():
        return [f"proposal {rel!r} does not exist"]
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"proposal {rel!r} is not valid JSON ({exc})"]
    lessons = doc.get("lessons") if isinstance(doc, dict) else None
    if not lessons or not isinstance(lessons, list):
        return [f"proposal {rel!r} holds no `lessons` list"]
    out = []
    for i, row in enumerate(lessons):
        if not str(row.get("headline") or "").strip() or not str(row.get("the_general_rule") or "").strip():
            out.append(f"proposal {rel!r} lessons[{i}] needs a headline and the_general_rule")
    return out


def check_declaration(repo_root, avatar_id, opened: dict,
                      declaration: dict) -> dict:
    """Every refusal a close would raise, without writing anything."""
    problems = []
    if declaration.get("schema") != CLOSE_SCHEMA:
        problems.append(f"schema must be {CLOSE_SCHEMA!r}")
    items = declaration.get("items") or []
    none_declared = declaration.get("none_declared") is True
    if none_declared and items:
        problems.append("none_declared is true but items are listed")
    if none_declared and not str(declaration.get("reason") or "").strip():
        problems.append("none_declared needs a reason in words")
    if not items and not none_declared:
        problems.append("declare items, or none_declared: true with a reason")
    problems += _retention_problems(repo_root, avatar_id, opened, declaration)
    ids = _event_ids(repo_root, avatar_id)
    for index, item in enumerate(items):
        where = f"items[{index}]"
        if item.get("kind") not in ITEM_KINDS:
            problems.append(f"{where}.kind {item.get('kind')!r}; allowed "
                            f"{list(ITEM_KINDS)}")
        if not item.get("evidence_path"):
            problems.append(f"{where} names no evidence_path")
        disposition = str(item.get("disposition") or "")
        head, _, tail = disposition.partition(":")
        if head not in DISPOSITIONS or not tail.strip():
            problems.append(f"{where}.disposition {disposition!r}; use "
                            f"ADMITTED:<event_id>, ALREADY_RECORDED:"
                            f"<event_id> or NOT_A_LESSON:<why>")
            continue
        if head == "PROPOSED":
            problems += [f"{where}: {m}" for m in _proposal_problems(repo_root, tail.strip())]
            continue
        if head in ("ADMITTED", "ALREADY_RECORDED"):
            found = ids.get(tail.strip())
            if not found:
                problems.append(f"{where} cites event {tail.strip()!r}, "
                                f"which no chronicle of this product holds")
            elif head == "ADMITTED" and (
                    found[0] != L.CURRENT
                    or found[1].get("event_type") != L.LESSON_EVENT):
                problems.append(f"{where}: ADMITTED must cite a "
                                f"lesson_retained row in the CURRENT log")
            else:
                row = found[1]
                is_lesson = row.get("event_type") == L.LESSON_EVENT
                if is_lesson and L.is_empty_lesson(row):
                    problems.append(
                        f"{where} cites {tail.strip()!r}, an empty lesson "
                        f"(no headline or no prevention rule); an empty "
                        f"lesson accounts for nothing")
                elif head == "ALREADY_RECORDED" and not (
                        is_lesson or _names_evidence(
                            row, item.get("evidence_path"))):
                    problems.append(
                        f"{where}: ALREADY_RECORDED cites "
                        f"{tail.strip()!r}, a {row.get('event_type')} row "
                        f"that is not relevant to "
                        f"{item.get('evidence_path')!r} -- cite a "
                        f"lesson_retained row, or a row whose subject or "
                        f"evidence_path IS this evidence")
    covered = [i.get("evidence_path") for i in items]
    covered += [n.get("source") for n in declaration.get("not_lessons") or []
                if str(n.get("why") or "").strip()]
    hits = omission_scan(repo_root, opened["head_sha"],
                         opened.get("dirty_baseline"))
    unaccounted = [h for h in hits
                   if not any(_covers(ref, h["source"]) for ref in covered)]
    for hit in unaccounted:
        problems.append(f"unaccounted scan hit {hit['source']} "
                        f"({', '.join(hit['patterns'])}): add an item for "
                        f"it, or list it under not_lessons with a why")
    return {"problems": problems, "scan_hits": hits,
            "unaccounted": unaccounted}


def close_iteration(repo_root, avatar_id, iteration_id,
                    declaration: dict) -> dict:
    opened = _find(repo_root, avatar_id, iteration_id)
    if opened["state"] == TAMPERED:
        raise IterationError(f"{iteration_id} is TAMPERED "
                             f"({opened.get('tamper')}); it cannot be "
                             f"closed, only removed by a person")
    if opened["state"] != OPEN:
        raise IterationError(f"{iteration_id} is {opened['state']}, not "
                             f"OPEN")
    children = [d["iteration_id"] for d in iterations(repo_root, avatar_id)
                if d.get("parent") == iteration_id and d["state"] == OPEN]
    if children:
        raise IterationError(f"close the writer iteration(s) {children} "
                             f"before their plan")
    checked = check_declaration(repo_root, avatar_id, opened, declaration)
    if checked["problems"]:
        raise IterationError("close refused:\n  - "
                             + "\n  - ".join(checked["problems"]))
    receipt = {
        "schema": CLOSE_RECEIPT_SCHEMA, "iteration_id": iteration_id,
        "product": opened["product"], "closed_utc": _utc(),
        "head_sha": _git(repo_root, "rev-parse", "HEAD").strip(),
        "declaration": declaration,
        "scan_hits": checked["scan_hits"],
        "what_close_means": (
            "every correction-shaped change since open was accounted for "
            "by the declaration. It does NOT mean the declaration's "
            "judgements are right, and it records no Gary verdict."),
    }
    receipt["receipt_digest"] = receipt_digest(receipt)
    _write(Path(opened["dir"]) / "close.json", receipt)
    return receipt


def status(repo_root, avatar_id) -> dict:
    """Derived now, from receipts plus a fresh retrieval and scan."""
    fresh = L.retrieve(repo_root, avatar_id)["lesson_set_digest"]
    rows = []
    docs = iterations(repo_root, avatar_id)
    for doc in docs:
        if doc["state"] != OPEN:
            continue
        try:
            unaccounted = len(omission_scan(repo_root, doc["head_sha"],
                                            doc.get("dirty_baseline")))
        except IterationError as exc:
            unaccounted = f"scan failed: {exc}"
        rows.append({"iteration_id": doc["iteration_id"],
                     "kind": doc["kind"], "subject": doc["subject"],
                     "stale": doc["lesson_set_digest"] != fresh,
                     "scope": doc.get("scope"),
                     "source_sha256": doc.get("source_sha256"),
                     "scan_hits_since_open": unaccounted})
    tampered = [{"iteration_id": d["iteration_id"], "why": d.get("tamper")}
                for d in docs if d["state"] == TAMPERED]
    return {"open": rows, "tampered": tampered, "lesson_set_digest": fresh}
