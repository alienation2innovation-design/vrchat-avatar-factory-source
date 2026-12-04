"""ONE AVATAR, ONE CURRENT TEST GENERATION -- the collector that earns it.

WHY THIS EXISTS. Gary must never be asked to choose, in a headset,
between two avatars that both look like the thing he asked for. A stale
test avatar sitting beside a current one is not clutter; it is the same
class of defect as the seven-hour-old server package he once wore while
every local report was green. The answer is not "remember to tidy up".
The answer is that a new accepted generation REPLACES the old one, and
the superseded disposable material is collected as a step of the
pipeline that nobody has to remember.

WHAT WAS MEASURED BEFORE ANY OF THIS WAS WRITTEN, because the brief for
this lane carried a correction that has to be built on rather than
around:

    C:/Users/developer/AppData/LocalLow/VRChat/VRChat/Avatars/
        lord-zyvrax.vrca   7,450,104 bytes   sha 293bcf8c...

ONE file. SDK Build & Test writes `<avatar-id>.vrca` and OVERWRITES it,
so that directory cannot accumulate versions on its own. There is no
local avatar-slot garbage problem to solve. What this module protects
is that the singular slot STAYS singular, provably, at the moment it
matters -- and `factory.avatar.humantest` is where that assertion is
made, not here.

The clutter that is real is repo-side, and it was measured too:
builds/ 14.62 GB across 31,299 files, 159 registered git worktrees
across THREE roots, 100 lane directories under builds/_agents/.

THE BURDEN OF PROOF IS ON DELETION, ALWAYS. Six classes, and five of
them are retained:

    CANONICAL          canonical source, promoted masters, git history
    CURRENT            the live generation
    LAST_KNOWN_GOOD    exactly one, the rollback target
    REQUIRED_EVIDENCE  audit + licence proof, provenance receipts
    DISPOSABLE         superseded, unreferenced, positively proven
    UNKNOWN            everything else -- and UNKNOWN IS NEVER DELETED

An artifact reaches DISPOSABLE only by matching a NAMED RULE in
`DISPOSABLE_RULES`, each of which has to establish that the artifact is
Factory-owned AND superseded AND unreferenced AND not current AND not
last-known-good AND not required evidence. Anything a rule cannot prove
comes back UNKNOWN with a `hint` naming the evidence that would move it.
A collector whose default is "delete" is a collector that will one day
delete the only copy of something.

WHAT THIS MODULE REFUSES TO DO, permanently:

  - It never touches VRChat's global shared cache. That cache holds
    unrelated world and avatar content, and clearing it per build makes
    the client measurably worse.
  - It never deletes or unpublishes a cloud avatar. That is Gary's
    boundary and no machine crosses it.
  - It never deletes a third-party test avatar. Not Factory-owned is
    not ours.
  - It never removes a git worktree itself. `tools/af/broker.py cleanup`
    owns that, because a tree cut behind git's back leaves a corrupt
    registration and a tree cut outside the broker is invisible to its
    sweep. This project has already been bitten by the second half.
  - It never follows a symlink or junction out of a Factory-owned root.

AND IT NEVER DELETES BEFORE THE REPLACEMENT IS PROVEN. `apply` refuses
unless the pipeline reached `mark_current` on a new artifact whose hash
was verified, and unless the prior generation was recorded as
superseded. No destructive update without a rollback.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

PLAN_SCHEMA = "af-avatar-gc-plan/1"
RECEIPT_SCHEMA = "af-avatar-gc-receipt/1"

# --------------------------------------------------------------------
# the six classes
# --------------------------------------------------------------------

CANONICAL = "CANONICAL"
CURRENT = "CURRENT"
LAST_KNOWN_GOOD = "LAST_KNOWN_GOOD"
REQUIRED_EVIDENCE = "REQUIRED_EVIDENCE"
DISPOSABLE = "DISPOSABLE"
UNKNOWN = "UNKNOWN"

CLASSES = (CANONICAL, CURRENT, LAST_KNOWN_GOOD, REQUIRED_EVIDENCE,
           DISPOSABLE, UNKNOWN)

#: Five of six. The asymmetry is the policy: retention is the default
#: and deletion is the exception that has to argue for itself.
RETAINED = (CANONICAL, CURRENT, LAST_KNOWN_GOOD, REQUIRED_EVIDENCE,
            UNKNOWN)

#: The only class `apply` may remove. Spelled as a one-element tuple so
#: that widening it is a visible, reviewable diff and never a typo.
REMOVABLE = (DISPOSABLE,)


class GCError(Exception):
    """The collector could not be evaluated. Never a licence to delete."""


# --------------------------------------------------------------------
# the places this module will not go
# --------------------------------------------------------------------
#
# Matched against a POSIX-normalised, lower-cased absolute path. These
# are refusals to WALK, evaluated before any classification, so nothing
# under them can even be considered -- a rule cannot accidentally reach
# a place the walker never entered.

NEVER_TOUCH = (
    # VRChat's global shared cache. Unrelated worlds and avatars live
    # here; clearing it per build makes the client worse for content
    # this factory did not make and does not own.
    "/appdata/locallow/vrchat/vrchat/cache",
    "/appdata/locallow/vrchat/vrchat/http",
    "/appdata/locallow/vrchat/vrchat/os",
    # Git's own object store. Deleting history to free disk is the one
    # thing that cannot be undone from a backup that is also history.
    "/.git/",
    # Somebody else's repository.
    "/garyos/",
)


def never_touch(path) -> tuple:
    """(refused, why). Checked before the walker enters a directory."""
    text = Path(path).as_posix().lower()
    if not text.endswith("/"):
        text += "/"
    for fragment in NEVER_TOUCH:
        if fragment in text:
            return True, (f"{fragment!r} is a never-touch root: this "
                          f"collector does not enter it under any "
                          f"circumstances")
    return False, ""


# --------------------------------------------------------------------
# small measured helpers
# --------------------------------------------------------------------

HEX64 = re.compile(r"\b[0-9a-f]{64}\b")

#: What a string has to look like before it is treated as a claim about
#: a path. Deliberately narrow: a false positive here PROTECTS a file,
#: which is the safe direction, but a wide net makes the report useless.
PATHISH = re.compile(r"[A-Za-z0-9_.\-/\\]+\.[A-Za-z0-9]{1,8}$")


def utc_now() -> str:
    from factory.avatar import ledger as ledger_mod
    return ledger_mod.utc_now()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4194304), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _rel(repo_root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


# --------------------------------------------------------------------
# what the repository says about itself
# --------------------------------------------------------------------

def tracked_paths(repo_root) -> set:
    """Every path git is tracking, so CANONICAL is answered by git and
    never by a naming convention.

    A failure here returns the EMPTY set and the caller records the
    failure -- an empty tracked set makes fewer things CANONICAL, so
    this must never be allowed to pass silently.
    """
    from factory.gitenv import git_env
    done = subprocess.run(["git", "-C", str(repo_root), "ls-files"],
                          capture_output=True, text=True, timeout=300,
                          env=git_env())
    if done.returncode != 0:
        raise GCError(f"git ls-files failed in {repo_root}: "
                      f"{done.stderr.strip()}")
    return {line.strip() for line in done.stdout.splitlines()
            if line.strip()}


def avatar_ids(repo_root) -> set:
    """Every avatar id this repository knows, from its manifests and
    specs, so "is that file another avatar's?" is answered from the
    repo rather than from a prefix guess."""
    repo_root = Path(repo_root)
    found = set()
    for name in ("manifests", "specs"):
        base = repo_root / name
        if not base.is_dir():
            continue
        for path in base.rglob("*.json"):
            data = _read_json(path)
            ident = ((data or {}).get("avatar") or {}).get("id")
            found.add(ident or path.stem)
    return {value for value in found if value}


def master_pointer(repo_root, manifest: dict):
    """The pointer that names the CURRENT master and the one it
    supersedes. This is the whole generation story, and it is read, not
    remembered."""
    repo_root = Path(repo_root)
    pointer_rel = ((manifest.get("provenance") or {})
                   .get("master_pointer"))
    if not pointer_rel:
        return None, None
    data = _read_json(repo_root / pointer_rel)
    return pointer_rel, data


def references(repo_root, manifest: dict, extra_roots=()) -> dict:
    """Every path and every digest any evidence file mentions.

    A file that is NAMED by evidence is protected, whatever it looks
    like. This is the mechanism that makes retention the default: to be
    deletable a file has to be absent from every receipt, pointer,
    report and ledger the avatar owns.
    """
    repo_root = Path(repo_root)
    avatar_id = manifest["avatar"]["id"]
    paths, digests, sources = set(), set(), []

    candidates = []
    pointer_rel, _ = master_pointer(repo_root, manifest)
    for rel in (pointer_rel,
                (manifest.get("provenance") or {}).get("export_record")):
        if rel:
            candidates.append(repo_root / rel)
    for parent in (repo_root / "builds" / "_avatar" / avatar_id,
                   repo_root / "builds" / "_ledger",
                   repo_root / "manifests"):
        if parent.is_dir():
            candidates.extend(sorted(parent.rglob("*.json")))
    for root in extra_roots:
        root = Path(root)
        if root.is_dir():
            candidates.extend(sorted(root.glob("*.json")))

    for path in candidates:
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        sources.append(_rel(repo_root, path))
        digests.update(HEX64.findall(text.lower()))
        for token in re.findall(r'"([^"\n]{3,400})"', text):
            token = token.replace("\\\\", "/").replace("\\", "/")
            if PATHISH.match(token):
                paths.add(token.lstrip("./"))
                paths.add(Path(token).name)
    return {"paths": paths, "digests": digests,
            "sources": sorted(set(sources))}


# --------------------------------------------------------------------
# the disposable rules -- the only route out of retention
# --------------------------------------------------------------------
#
# Each rule is a function (rel, path, ctx) -> (bool, why). A rule that
# cannot POSITIVELY establish its case returns False, and the artifact
# stays UNKNOWN. Adding a rule is a deliberate act with a test beside
# it; there is no generic "looks like scratch" rule and there will not
# be one.


def _rule_blender_backup(rel: str, path: Path, ctx: dict) -> tuple:
    """`foo.blend1` is Blender's automatic backup of the PREVIOUS save
    of `foo.blend`.

    MEASURED, not assumed: all 28 `.blend1` files under builds/ have a
    live `.blend` sibling, none is orphaned, and `git grep blend1`
    returns 1 (no match) across the tracked tree with no JSON under
    builds/ mentioning one either. It is a superseded state of a file
    that still exists, referenced by nothing.

    It is NOT a byte copy of its sibling -- measured: r4_textured.blend
    and r4_textured.blend1 are the same 230,413,671 bytes and hash
    differently. So this deletes a real prior state, which is exactly
    why it must be unreferenced before it goes.
    """
    if path.suffix != ".blend1":
        return False, ""
    sibling = path.with_suffix(".blend")
    if not sibling.is_file():
        return False, ("no live .blend sibling, so this is not a "
                       "superseded backup of anything -- UNKNOWN")
    return True, (f"Blender auto-backup of the previous save of "
                  f"{sibling.name}, which is present; named by no "
                  f"pointer, report, ledger or tracked file")


def _rule_unity_library(rel: str, path: Path, ctx: dict) -> tuple:
    """`<unity project>/Library/` is derived cache.

    Unity regenerates it in full from Assets + Packages +
    ProjectSettings. It is never evidence and no receipt has ever named
    a path inside it.

    THE LEASE MATTERS MORE THAN THE BYTES. Unity is capacity 1. This
    rule only fires when `editor_lock.observe` reports no editor
    holding the project, and reclaiming it costs a full reimport -- so
    it is disposable, not free, and the plan says so.
    """
    library = ctx.get("unity_library")
    if not library:
        return False, ""
    try:
        path.resolve().relative_to(library)
    except ValueError:
        return False, ""
    if not ctx.get("unity_project_free"):
        return False, (f"editor_lock reports kind="
                       f"{ctx.get('unity_editor_state')!r} for this "
                       f"project; Unity is capacity 1 and a collector "
                       f"never takes a lease off a live editor")
    return True, ("Unity-derived import cache; regenerated in full "
                  "from Assets + Packages + ProjectSettings, named by "
                  "no receipt. Reclaiming it costs a full reimport")


def _rule_python_cache(rel: str, path: Path, ctx: dict) -> tuple:
    """`__pycache__` bytecode. Derived from a `.py` that is tracked."""
    if path.suffix not in (".pyc", ".pyo"):
        return False, ""
    if "__pycache__" not in path.as_posix():
        return False, ""
    return True, ("CPython bytecode cache, regenerated on import from "
                  "tracked sources")


DISPOSABLE_RULES = (
    ("blender_backup", _rule_blender_backup),
    ("unity_library", _rule_unity_library),
    ("python_cache", _rule_python_cache),
)

#: CAN THE MACHINE MAKE IT AGAIN. Disposable is not one thing: a Unity
#: import cache costs a reimport and comes back identical, while a
#: `.blend1` is a prior save that no process will ever reproduce. Both
#: are safe to remove by the six conditions, and only one of them is
#: safe to remove WITHOUT THINKING -- so the report separates them into
#: DELETE and ARCHIVE and lets the Lead vault the second before it goes.
RULE_REPRODUCIBLE = {
    "blender_backup": False,
    "unity_library": True,
    "python_cache": True,
}

#: The four buckets the dry-run report prints, on top of the six
#: classes. These are a VIEW, never a seventh and eighth class.
KEEP = "KEEP"
ARCHIVE = "ARCHIVE"
DELETE = "DELETE"
REPORT_BUCKETS = (KEEP, ARCHIVE, DELETE, UNKNOWN)


def report_buckets(plan_doc: dict) -> dict:
    """KEEP / ARCHIVE / DELETE / UNKNOWN, from the six classes.

    KEEP is everything protected. UNKNOWN is reported separately from
    KEEP even though it is retained, because a large UNKNOWN pile is
    the report's most useful signal: it is the list of things nobody
    has yet proved anything about.
    """
    detail = plan_doc.get("detail") or {}
    classes = plan_doc.get("classes") or {}
    out = {name: {"files": 0, "bytes": 0, "paths": []}
           for name in REPORT_BUCKETS}
    for cls in (CANONICAL, CURRENT, LAST_KNOWN_GOOD, REQUIRED_EVIDENCE):
        out[KEEP]["files"] += classes.get(cls, {}).get("files", 0)
        out[KEEP]["bytes"] += classes.get(cls, {}).get("bytes", 0)
        out[KEEP]["paths"].extend(detail.get(cls, {}).get("paths", []))
    out[UNKNOWN]["files"] = classes.get(UNKNOWN, {}).get("files", 0)
    out[UNKNOWN]["bytes"] = classes.get(UNKNOWN, {}).get("bytes", 0)
    out[UNKNOWN]["paths"] = detail.get(UNKNOWN, {}).get("paths", [])
    disposable = detail.get(DISPOSABLE, {})
    for row in disposable.get("paths", []):
        name = DELETE if RULE_REPRODUCIBLE.get(row.get("rule")) \
            else ARCHIVE
        out[name]["files"] += 1
        out[name]["bytes"] += row.get("bytes", 0)
        out[name]["paths"].append(row)
    # THE SPLIT IS PER-ROW, so a truncated DISPOSABLE detail produces
    # ARCHIVE and DELETE totals that are smaller than the truth. Said
    # out loud rather than quietly under-reported.
    out["truncated"] = bool(disposable.get("truncated"))
    if out["truncated"]:
        out["why_truncated"] = (
            f"the plan carried {len(disposable.get('paths') or [])} of "
            f"{disposable.get('files')} DISPOSABLE rows, so ARCHIVE and "
            f"DELETE below are LOWER BOUNDS. Regenerate the plan with "
            f"detail_limit=None for the real figures.")
    return out

#: What would have to be TRUE for an UNKNOWN artifact to be
#: reclassified. Printed beside every UNKNOWN so the Lead's review is a
#: decision about evidence rather than a decision about vibes.
UNKNOWN_HINT = (
    "no rule could prove this is Factory-owned AND superseded AND "
    "unreferenced AND not current AND not last-known-good AND not "
    "required evidence; it is retained. To reclassify it, either name "
    "it in evidence (retain) or add a named rule to DISPOSABLE_RULES "
    "with the measurement that proves the six conditions")


# --------------------------------------------------------------------
# classification
# --------------------------------------------------------------------

def classify(rel: str, path: Path, ctx: dict) -> dict:
    """Exactly one of the six classes, with the reason it was chosen.

    ORDER IS THE POLICY. Every retaining test runs before any
    disposable rule, so a file that is both "looks like cache" and
    "named in a receipt" is retained. There is no path through this
    function that reaches DISPOSABLE without having first failed every
    protection.
    """
    refused, why = never_touch(path)
    if refused:
        return {"path": rel, "cls": UNKNOWN, "why": why,
                "never_touch": True}

    def out(cls, why, **extra):
        row = {"path": rel, "cls": cls, "why": why}
        row.update(extra)
        return row

    if rel in ctx["tracked"]:
        return out(CANONICAL, "tracked by git; history is canonical and "
                              "is never collected to free disk")
    if rel == ctx.get("current_path"):
        return out(CURRENT, f"the master named by "
                            f"{ctx.get('pointer_path')} as current "
                            f"(generation {ctx.get('current_generation')})")
    if rel == ctx.get("lkg_path"):
        return out(LAST_KNOWN_GOOD,
                   f"the rollback target the current pointer supersedes "
                   f"(generation {ctx.get('lkg_generation')}); exactly "
                   f"one is kept and this is it")
    name = Path(rel).name
    if rel in ctx["references"]["paths"] or name in \
            ctx["references"]["paths"]:
        return out(REQUIRED_EVIDENCE,
                   "named by a pointer, report, ledger or manifest, so "
                   "some receipt would stop resolving without it")
    if ctx.get("vault_root") and rel.startswith(ctx["vault_root"]):
        return out(CANONICAL,
                   "inside the provenance vault, which is the only copy "
                   "of purchased and generated source material")

    for rule_name, rule in DISPOSABLE_RULES:
        try:
            fired, why = rule(rel, path, ctx)
        except OSError as exc:                             # noqa: BLE001
            return out(UNKNOWN, f"rule {rule_name} could not measure "
                                f"this file ({exc}); unmeasured is "
                                f"retained", hint=UNKNOWN_HINT)
        if fired:
            return out(DISPOSABLE, why, rule=rule_name)
        if why:
            return out(UNKNOWN, why, rule=rule_name, hint=UNKNOWN_HINT)

    return out(UNKNOWN, "no rule claimed it", hint=UNKNOWN_HINT)


# --------------------------------------------------------------------
# where an avatar's material lives
# --------------------------------------------------------------------

def avatar_roots(repo_root, manifest: dict) -> list:
    """Derived from the manifest, never hardcoded.

    Lord Zyvrax's work tree is `builds/_work/lord-beeruz` -- an
    internal name that shares no substring with the avatar id. A
    convention-based collector would have missed 7.31 GB of it, or
    worse, found somebody else's.
    """
    repo_root = Path(repo_root)
    avatar_id = manifest["avatar"]["id"]
    roots = []

    def add(rel):
        """The DIRECTORY that holds the named artifact -- never a climb
        to the top.

        An earlier draft walked up to the first level under the repo
        root and turned `builds/_work/lord-beeruz/CURRENT-PC-MASTER.json`
        into `builds/`, which is not avatar-scoped at all: it would have
        pulled every other avatar's material, and every lane's scratch,
        into one avatar's plan.
        """
        if not rel:
            return
        path = repo_root / rel
        if path.suffix or path.is_file():
            path = path.parent
        if path.is_dir() and path != repo_root and path not in roots:
            roots.append(path)

    pointer_rel, pointer = master_pointer(repo_root, manifest)
    if pointer_rel:
        add(Path(pointer_rel).parent.as_posix())
    add((manifest.get("source_assets") or {}).get("fbx"))
    add((manifest.get("unity") or {}).get("project"))
    for block in (manifest.get("platform_builds") or {}).values():
        add(((block or {}).get("source_assets") or {}).get("fbx"))
    evidence = repo_root / "builds" / "_avatar" / avatar_id
    if evidence.is_dir():
        roots.append(evidence)

    # The pointer's own directory, precisely: `_work/<internal-name>`.
    if pointer_rel:
        work = (repo_root / pointer_rel).parent
        if work.is_dir() and work not in roots:
            roots.append(work)

    # DROP NESTED ROOTS. `builds/_work/lord-beeruz/3.1.0-quest-rollback`
    # arrives from a per-platform source_assets entry and it sits
    # INSIDE `builds/_work/lord-beeruz`, which arrives from the master
    # pointer. Walking both counts every file underneath twice, and a
    # totals line that double-counts is worse than no totals line.
    kept = []
    for root in sorted(roots, key=lambda p: len(p.as_posix())):
        if any(_contains(outer, root) for outer in kept):
            continue
        kept.append(root)
    return kept


def _contains(outer: Path, inner: Path) -> bool:
    try:
        inner.resolve().relative_to(outer.resolve())
    except ValueError:
        return False
    return True


def walk(root, repo_root) -> list:
    """Every file under *root*, refusing never-touch roots and never
    following a link out of the tree.

    `os.walk(followlinks=False)` does not descend a symlinked
    directory, and a Windows junction is additionally checked with
    `is_symlink()` so a reparse point cannot carry the collector into
    somebody else's disk.
    """
    root = Path(root)
    repo_root = Path(repo_root)
    out = []
    refused, _ = never_touch(root)
    if refused or not root.is_dir():
        return out
    for base, dirs, files in os.walk(root, followlinks=False):
        base_path = Path(base)
        keep = []
        for name in dirs:
            child = base_path / name
            blocked, _ = never_touch(child)
            if blocked or child.is_symlink():
                continue
            keep.append(name)
        dirs[:] = keep
        for name in files:
            path = base_path / name
            if path.is_symlink():
                continue
            out.append(path)
    return out


# --------------------------------------------------------------------
# the atomic ordering -- where GC sits, permanently
# --------------------------------------------------------------------

PIPELINE = (
    "build",
    "verify",
    "write_new_current_artifact",
    "hash_provenance_verify",
    "mark_current",
    "mark_prior_superseded",
    "avatar_scoped_gc",
    "remove_integrated_worktrees",
    "cleanup_receipt",
    "assert_one_current_test_slot",
    "human_test_ready",
)

GC_STAGE = "avatar_scoped_gc"

#: Everything that has to have happened before a single byte is
#: removed. Never delete the working generation before its replacement
#: is proven -- this is that sentence, executable.
PREREQUISITES = PIPELINE[:PIPELINE.index(GC_STAGE)]


def replacement_proven(repo_root, manifest: dict) -> dict:
    """Has the new generation actually landed, hash and all?

    Every answer is read from the pointer and from the filesystem. A
    missing pointer, a master that is not on disk, a hash that does not
    match, or an absent `supersedes` record are each a refusal -- and
    the last one is not pedantry: without it there is no recorded
    rollback target, and a destructive update with no rollback is the
    thing this module exists to prevent.
    """
    repo_root = Path(repo_root)
    pointer_rel, pointer = master_pointer(repo_root, manifest)
    reasons, stages = [], {name: False for name in PREREQUISITES}
    if not pointer:
        reasons.append(
            f"no readable master pointer at {pointer_rel!r}, so nothing "
            f"states which generation is current")
        return {"proven": False, "reasons": reasons, "stages": stages,
                "pointer": pointer_rel}

    stages["build"] = True
    current_rel = pointer.get("current")
    current_sha = (pointer.get("current_sha256") or "").lower()
    master = repo_root / (current_rel or "nowhere")

    if not current_rel or not master.is_file():
        reasons.append(
            f"the pointer names {current_rel!r} as current and that "
            f"file is not on disk; there is no replacement to prove")
    else:
        stages["write_new_current_artifact"] = True
        stages["verify"] = True
        measured = sha256_file(master)
        if measured != current_sha:
            reasons.append(
                f"{current_rel} hashes to {measured[:12]} and the "
                f"pointer claims {current_sha[:12]}; the artifact on "
                f"disk is not the one that was promoted")
        else:
            stages["hash_provenance_verify"] = True
            if pointer.get("promoted_utc"):
                stages["mark_current"] = True
            else:
                reasons.append(
                    "the pointer carries no promoted_utc, so nothing "
                    "records when this became current")

    if pointer.get("supersedes") and pointer.get("supersedes_sha256"):
        stages["mark_prior_superseded"] = True
    else:
        reasons.append(
            "the pointer records no superseded predecessor, so this "
            "generation has no rollback target and no destructive step "
            "may run behind it")

    return {"proven": not reasons and all(stages.values()),
            "reasons": reasons, "stages": stages,
            "pointer": pointer_rel,
            "new_generation": current_sha[:12] or None,
            "old_generation":
                (pointer.get("supersedes_sha256") or "")[:12] or None}


# --------------------------------------------------------------------
# worktrees -- through the broker, never behind git's back
# --------------------------------------------------------------------

BROKER_ROOT = "worktrees"


def registered_worktrees(repo_root) -> list:
    from factory.gitenv import git_env
    done = subprocess.run(
        ["git", "-C", str(repo_root), "worktree", "list", "--porcelain"],
        capture_output=True, text=True, timeout=300, env=git_env())
    if done.returncode != 0:
        raise GCError(f"git worktree list failed: {done.stderr.strip()}")
    rows, row = [], {}
    for line in done.stdout.splitlines():
        if line.startswith("worktree "):
            if row:
                rows.append(row)
            row = {"path": line.split(" ", 1)[1].strip()}
        elif line.startswith("branch "):
            row["branch"] = line.split(" ", 1)[1].strip()
        elif line.strip() == "detached":
            row["branch"] = None
    if row:
        rows.append(row)
    return [r for r in rows
            if Path(r["path"]).resolve() != Path(repo_root).resolve()]


def worktree_plan(repo_root) -> dict:
    """Which worktrees a Lead may retire, and the exact broker command.

    NEVER a deletion. This emits `python tools/af/broker.py cleanup
    <task>` strings, because the broker already refuses to clean a
    resource its task did not record, refuses anything outside the
    task's owned scope, refuses while the task's processes are alive,
    and writes the removal into the task's state. Reimplementing any of
    that here would produce a second, weaker gate.

    IT ALSO REPORTS THE ROOTS. 159 worktrees are registered across
    THREE roots, and only the ones under `worktrees/` are visible to
    the broker's sweep. A tree registered under `.worktrees/` or inside
    `builds/` is invisible to it -- and 12 of them live inside
    `builds/`, which is why `builds/` can never be bulk-deleted to
    reclaim disk.
    """
    repo_root = Path(repo_root)
    tasks_dir = repo_root / "agents" / "tasks"
    rows, roots = [], {}
    for entry in registered_worktrees(repo_root):
        path = Path(entry["path"])
        try:
            rel = path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel = path.as_posix()
        root = rel.split("/", 1)[0] if "/" in rel else rel
        roots[root] = roots.get(root, 0) + 1
        task = path.name
        manifest = _read_json(tasks_dir / f"{task}.json") or {}
        integrated = (manifest.get("integration_status") == "integrated"
                      and manifest.get("status") == "complete")
        broker_visible = root == BROKER_ROOT
        row = {
            "path": rel,
            "branch": entry.get("branch"),
            "task": task if manifest else None,
            "integration_status": manifest.get("integration_status"),
            "status": manifest.get("status"),
            "broker_visible": broker_visible,
            "inside_builds": rel.startswith("builds/"),
        }
        if not manifest:
            row["action"] = "KEEP"
            row["why"] = ("no lane manifest names this tree, so no task "
                          "owns it and no broker cleanup can be "
                          "authorised; a Lead must adopt or retire it "
                          "by hand")
        elif not broker_visible:
            row["action"] = "KEEP"
            row["why"] = (f"registered under {root!r}, outside the "
                          f"broker root {BROKER_ROOT!r}, so the "
                          f"broker's sweep cannot see it; removing it "
                          f"any other way corrupts the registration")
        elif integrated:
            row["action"] = "REMOVE_THROUGH_BROKER"
            row["why"] = ("its lane is integrated and complete, so the "
                          "work survives in git and the tree is "
                          "reproducible from the branch")
            row["command"] = (f"python tools/af/broker.py cleanup {task}")
        else:
            row["action"] = "KEEP"
            row["why"] = (f"lane is integration_status="
                          f"{manifest.get('integration_status')!r} "
                          f"status={manifest.get('status')!r}; only an "
                          f"integrated, complete lane is reproducible "
                          f"from git")
        rows.append(row)
    removable = [r for r in rows if r["action"] == "REMOVE_THROUGH_BROKER"]
    return {
        "registered": len(rows),
        "roots": dict(sorted(roots.items())),
        "removable_through_broker": len(removable),
        "inside_builds": sum(1 for r in rows if r["inside_builds"]),
        "invisible_to_broker": sum(1 for r in rows
                                   if not r["broker_visible"]),
        "worktrees": rows,
        "builds_bulk_delete_is_unsafe": any(r["inside_builds"]
                                            for r in rows),
    }


# --------------------------------------------------------------------
# the plan -- dry-run by default, and this lane never leaves dry run
# --------------------------------------------------------------------

#: How many rows per class the report carries. A report is for reading;
#: a delete set is for executing. `apply` refuses a plan whose
#: DISPOSABLE bucket was truncated, because a truncated delete set that
#: silently removed the first 200 of 14,404 files would report a
#: reclaim it did not perform.
DETAIL_LIMIT = 200


def unity_lease(repo_root, avatar_id: str, manifest=None) -> dict:
    """WHO HOLDS UNITY, asked of `editor_lock` rather than re-derived.

    Its vocabulary is `kind` (none / factory-owned / user-owned /
    stale) and `may_launch` means nothing is actually running. A
    second, weaker liveness check beside the real one is how a
    collector ends up deleting a live project's import cache.

    UNMEASURED IS NOT FREE. Every failure path returns free=False, so
    the rule that consumes this needs a positive answer and an
    exception can never read as permission.
    """
    repo_root = Path(repo_root)
    if manifest is None:
        manifest = _read_json(
            repo_root / "manifests" / f"{avatar_id}.json") or {}
    unity_rel = (manifest.get("unity") or {}).get("project")
    project = (repo_root / unity_rel) if unity_rel else None
    out = {"project": str(project) if project else None,
           "library": None, "kind": "unmeasured", "free": False}
    if not project or not project.is_dir():
        out["why"] = "no Unity project directory for this avatar"
        return out
    library = project / "Library"
    out["library"] = str(library.resolve()) if library.is_dir() else None
    try:
        from factory.avatar import editor_lock
        observed = editor_lock.observe(
            project, repo_root / "builds" / "_avatar" / avatar_id)
        out["kind"] = observed.kind
        out["free"] = bool(observed.may_launch)
    except Exception as exc:                               # noqa: BLE001
        out["kind"] = f"unmeasured ({exc})"
    return out


def plan(repo_root, avatar_id: str, manifest=None,
         include_worktrees: bool = True,
         detail_limit: int = DETAIL_LIMIT) -> dict:
    """Classify everything this avatar owns and price the collection.

    NOTHING IS DELETED HERE under any argument. `plan` is pure
    measurement; `apply` is the only thing that removes, and it refuses
    unless this plan says the replacement is proven.
    """
    repo_root = Path(repo_root)
    if manifest is None:
        manifest = _read_json(repo_root / "manifests" / f"{avatar_id}.json")
    if not manifest:
        raise GCError(
            f"no manifest for {avatar_id!r}; an avatar with no manifest "
            f"has no declared provenance, and a collector that cannot "
            f"read the provenance may not classify anything")

    pointer_rel, pointer = master_pointer(repo_root, manifest)
    pointer = pointer or {}
    roots = avatar_roots(repo_root, manifest)
    lease = unity_lease(repo_root, avatar_id, manifest)
    editor_state, project_free = lease["kind"], lease["free"]

    ctx = {
        "tracked": tracked_paths(repo_root),
        "references": references(repo_root, manifest, roots),
        "pointer_path": pointer_rel,
        "current_path": pointer.get("current"),
        "current_generation": (pointer.get("current_sha256") or "")[:12],
        "lkg_path": pointer.get("supersedes"),
        "lkg_generation": (pointer.get("supersedes_sha256") or "")[:12],
        "vault_root": "builds/_vault",
        "unity_library": (Path(lease["library"]) if lease["library"]
                          else None),
        "unity_editor_state": editor_state,
        "unity_project_free": project_free,
    }

    buckets = {cls: {"files": 0, "bytes": 0, "paths": [],
                     "truncated": False}
               for cls in CLASSES}
    total_files = total_bytes = 0
    for root in roots:
        for path in walk(root, repo_root):
            rel = _rel(repo_root, path)
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            row = classify(rel, path, ctx)
            bucket = buckets[row["cls"]]
            bucket["files"] += 1
            bucket["bytes"] += size
            if detail_limit is None or len(bucket["paths"]) < detail_limit:
                bucket["paths"].append({"path": rel, "bytes": size,
                                        "why": row["why"],
                                        "rule": row.get("rule")})
            else:
                bucket["truncated"] = True
            total_files += 1
            total_bytes += size

    proof = replacement_proven(repo_root, manifest)
    trees = worktree_plan(repo_root) if include_worktrees else None
    agents = repo_root / "builds" / "_agents"
    agent_dirs = (len([p for p in agents.iterdir() if p.is_dir()])
                  if agents.is_dir() else 0)

    return {
        "schema": PLAN_SCHEMA,
        "avatar_id": avatar_id,
        "generated_utc": utc_now(),
        "dry_run": True,
        "repo_root": str(repo_root),
        "roots": [_rel(repo_root, r) for r in roots],
        "pointer": pointer_rel,
        "new_generation": proof.get("new_generation"),
        "old_generation": proof.get("old_generation"),
        "replacement_proven": proof,
        "unity_editor_state": editor_state,
        "totals": {"files": total_files, "bytes": total_bytes},
        "classes": {cls: {"files": buckets[cls]["files"],
                          "bytes": buckets[cls]["bytes"]}
                    for cls in CLASSES},
        "detail": buckets,
        "reclaimable_bytes": buckets[DISPOSABLE]["bytes"],
        "retained_bytes": sum(buckets[cls]["bytes"] for cls in RETAINED),
        "worktrees": trees,
        "agent_dirs": agent_dirs,
        "evidence_sources": ctx["references"]["sources"],
        "note": ("dry run. Nothing was removed. UNKNOWN is retained by "
                 "policy and is never collected automatically."),
    }


# --------------------------------------------------------------------
# apply -- and every reason it refuses
# --------------------------------------------------------------------

def apply(plan_doc: dict, repo_root, *, dry_run: bool = True,
          confirm: str = None) -> dict:
    """Remove ONLY what the plan proved disposable, and only in order.

    Refuses when: it is a dry run (the default, and the only mode this
    lane ever uses); the confirmation token is not the avatar's own id;
    the replacement is not proven; the plan contains a non-DISPOSABLE
    row in its delete set; or a never-touch root is implicated.

    Worktrees are NOT removed here at all -- their commands are handed
    back for the broker to execute, because own-resource-only cleanup
    is the broker's gate and duplicating it would weaken it.
    """
    repo_root = Path(repo_root)
    avatar_id = plan_doc.get("avatar_id")
    refusals = []

    if dry_run:
        refusals.append(
            "dry_run is the default and it was not turned off; a "
            "collector that deletes by default is a collector that "
            "will one day delete the only copy of something")
    if confirm != avatar_id:
        refusals.append(
            f"confirmation token {confirm!r} is not this avatar's id; "
            f"deletion is avatar-scoped and has to be named")
    proof = plan_doc.get("replacement_proven") or {}
    if not proof.get("proven"):
        refusals.append(
            "the replacement is not proven: "
            + "; ".join(proof.get("reasons")
                        or ["no proof block in the plan"])
            + " -- never delete the working generation before its "
              "replacement is proven")

    disposable = (plan_doc.get("detail") or {}).get(DISPOSABLE, {})
    if disposable.get("truncated"):
        refusals.append(
            f"the plan's DISPOSABLE detail was truncated at "
            f"{len(disposable.get('paths') or [])} of "
            f"{disposable.get('files')} rows; executing it would "
            f"remove part of the set and report the whole reclaim. "
            f"Regenerate with detail_limit=None")

    # THE LEASE IS RE-CHECKED HERE, not trusted from the plan. A plan
    # is measured minutes or hours before it runs, Unity is capacity 1,
    # and an editor that started in between would have its import cache
    # deleted underneath it. Time of check is not time of use.
    lease = unity_lease(repo_root, avatar_id)
    targets = []
    for row in disposable.get("paths", []):
        path = repo_root / row["path"]
        blocked, why = never_touch(path)
        if blocked:
            refusals.append(f"{row['path']}: {why}")
            continue
        if lease["library"] and _contains(Path(lease["library"]), path) \
                and not lease["free"]:
            refusals.append(
                f"{row['path']} is inside the Unity import cache and "
                f"editor_lock now reports kind={lease['kind']!r}; the "
                f"lease changed since the plan was measured")
            continue
        targets.append(row)
    for cls in RETAINED:
        rows = (plan_doc.get("detail") or {}).get(cls, {}).get("paths", [])
        for row in rows:
            if any(row["path"] == t["path"] for t in targets):
                refusals.append(
                    f"{row['path']} is classified {cls} and also "
                    f"appears in the delete set; a contradictory plan "
                    f"is never executed")

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": avatar_id,
        "timestamp": utc_now(),
        "new_generation": plan_doc.get("new_generation"),
        "old_generation": plan_doc.get("old_generation"),
        "reason": ("a new accepted generation replaced the old one, so "
                   "the superseded disposable material was collected"),
        "dry_run": bool(dry_run),
        "files_removed": [],
        "bytes_reclaimed": 0,
        "files_retained": {cls: (plan_doc.get("classes") or {})
                           .get(cls, {}).get("files", 0)
                           for cls in RETAINED},
        "worktrees_removed": [],
        "worktree_commands": [
            row["command"]
            for row in ((plan_doc.get("worktrees") or {})
                        .get("worktrees") or [])
            if row.get("command")],
        "hashes": {},
        "refusals": refusals,
    }
    if refusals:
        receipt["result"] = "GC_REFUSED"
        return receipt

    for row in targets:
        path = repo_root / row["path"]
        if not path.is_file():
            continue
        receipt["hashes"][row["path"]] = sha256_file(path)
        size = path.stat().st_size
        path.unlink()
        receipt["files_removed"].append(row["path"])
        receipt["bytes_reclaimed"] += size
    receipt["result"] = "GC_COLLECTED"
    return receipt


# --------------------------------------------------------------------
# the report a person reads
# --------------------------------------------------------------------

def human(plan_doc: dict) -> list:
    def gb(value):
        return f"{value / 1_000_000_000:.3f} GB"

    out = ["", f"  AVATAR GC (dry run) -- {plan_doc['avatar_id']}", ""]
    totals = plan_doc["totals"]
    out.append(f"    TOTAL BYTES      {totals['bytes']:,}"
               f"   ({gb(totals['bytes'])})")
    trees = plan_doc.get("worktrees") or {}
    out.append(f"    TOTAL WORKTREES  {trees.get('registered', 0)}"
               f"   roots={trees.get('roots')}")
    out.append(f"    TOTAL AGENT DIRS {plan_doc.get('agent_dirs')}")
    out.append("")
    out.append("    CLASS               FILES        BYTES")
    for cls in CLASSES:
        block = plan_doc["classes"][cls]
        out.append(f"      {cls:<18}{block['files']:>6}"
                   f"{block['bytes']:>14,}")

    # KEEP / ARCHIVE / DELETE / UNKNOWN are DISJOINT. An earlier draft
    # printed KEEP as everything retained -- which includes UNKNOWN --
    # and then printed UNKNOWN again underneath it, so the same 4.8 GB
    # appeared on two lines and the four figures did not add up to the
    # total. A report whose columns do not sum is a report nobody can
    # act on.
    buckets = report_buckets(plan_doc)
    out.append("")
    out.append("    BUCKET              FILES        BYTES")
    for name in REPORT_BUCKETS:
        block = buckets[name]
        note = {ARCHIVE: "  not reproducible -- vault before removing",
                DELETE: "  reproducible",
                UNKNOWN: "  RETAINED, never auto-deleted"}.get(name, "")
        out.append(f"      {name:<18}{block['files']:>6}"
                   f"{block['bytes']:>14,}{note}")
    if buckets.get("truncated"):
        out.append(f"      {buckets['why_truncated']}")
    proof = plan_doc.get("replacement_proven") or {}
    out.append("")
    out.append(f"    replacement proven: {proof.get('proven')}")
    for reason in proof.get("reasons") or []:
        out.append(f"      - {reason}")
    out.append("")
    out.append(f"    worktrees removable through the broker: "
               f"{trees.get('removable_through_broker', 0)}")
    if trees.get("builds_bulk_delete_is_unsafe"):
        out.append(f"    WARNING: {trees.get('inside_builds')} git "
                   f"worktrees are REGISTERED INSIDE builds/. Deleting "
                   f"builds/ in bulk would corrupt their registrations.")
    out.append("")
    return out


def main(argv=None) -> int:
    """`python -m factory.avatar.gc <avatar-id>` -- dry run by default.

    A `gc` verb on the `af-avatar` CLI is one line in
    `factory/avatar/cli.py`, which this lane does not own; the exact
    patch is written down in docs/r7/AVATAR-HYGIENE.md.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="factory.avatar.gc",
        description="avatar-scoped garbage collection, dry-run by "
                    "default")
    parser.add_argument("avatar", help="the avatar id to scope to")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--json", action="store_true",
                        help="machine-readable plan only")
    parser.add_argument("--out", default=None,
                        help="write the plan to this path")
    parser.add_argument(
        "--apply", action="store_true",
        help="actually collect. Also requires --confirm <avatar-id>, "
             "and refuses unless the replacement is proven.")
    parser.add_argument("--confirm", default=None)
    args = parser.parse_args(argv)

    root = Path(args.repo_root).resolve()
    try:
        # FULL DETAIL. `DETAIL_LIMIT` keeps an embedded plan readable,
        # but a report that truncates its own delete set prints ARCHIVE
        # and DELETE as lower bounds -- measured, 176 of 14,404 rows --
        # and `apply` refuses a truncated plan outright. Neither is
        # useful from a command line.
        doc = plan(root, args.avatar, detail_limit=None)
    except GCError as exc:
        print(json.dumps({"result": "GC_ERROR", "why": str(exc)},
                         indent=2))
        return 2

    if args.apply:
        receipt = apply(doc, root, dry_run=False, confirm=args.confirm)
        print(json.dumps(receipt, indent=2, sort_keys=True, default=str))
        return 0 if receipt["result"] == "GC_COLLECTED" else 1

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2, sort_keys=True,
                                  default=str) + "\n",
                       encoding="utf-8", newline="\n")
    print(json.dumps(doc["classes"], indent=2, sort_keys=True)
          if args.json else "\n".join(human(doc)))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    raise SystemExit(main())
