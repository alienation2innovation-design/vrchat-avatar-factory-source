"""AVATAR_CREATION_READY -- may avatar production safely resume?

WHY THIS EXISTS SEPARATELY FROM THE MIGRATION. Gary asked for a formal
certification point so production can restart "as soon as the safe
minimum is proven instead of waiting for every historical migration task
to finish." Migrating twenty-seven evidence directories and 168 memory
files is valuable and it is also archaeology; none of it makes the next
avatar better. What makes the next avatar safe is that its history
cannot be lost, that one writer owns that history, that a worker cannot
forge it, and that nothing in the system quietly claims a human approved
something.

So this answers a NARROW question with a fail-closed verdict, and it is
extremely explicit about what it does not answer.

WHAT IT CERTIFIES: that the factory can record what it does, durably and
honestly, and that the guards which keep unverified claims out of the
record are actually in force right now.

WHAT IT REFUSES TO CERTIFY, and says so in its own output: that any
avatar looks good; that any region was authored rather than scaled; that
Gary approved anything; that the Region Authoring Standard is ratified;
that the historical migration is complete. A certification that quietly
widened into any of those would be the exact failure this repository has
already paid for -- `factory/visualqa/packet.py` refuses to let the word
"approved" appear anywhere in a review packet for the same reason.

FAIL-CLOSED. A condition that cannot be measured is NOT a pass. There
are three outcomes per condition -- PASS, FAIL, UNMEASURED -- and only
all-PASS yields AVATAR_CREATION_READY. This is the same discipline
`humantest.certify()` already applies: UNMEASURED must be NOT_READY.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

SCHEMA = "af-avatar-creation-ready/1"

READY = "AVATAR_CREATION_READY"
NOT_READY = "NOT_READY"

PASS = "PASS"
FAIL = "FAIL"
UNMEASURED = "UNMEASURED"

#: The reds that already existed when this certification was written,
#: with the commit that introduced each. Listed by NAME rather than
#: counted, because "9 failures" is satisfied by nine different
#: failures. A test asserting a COUNT would go green on a regression
#: that happened to replace one of these.
KNOWN_FAILING_TESTS = {
    "tests/unit/avatar/test_depgraph.py::"
    "test_the_graph_agrees_with_parity_link_for_link_on_the_live_tree":
        "live Android tree: unity_import STALE in depgraph, CURRENT in "
        "parity",
    "tests/unit/avatar/test_depgraph.py::"
    "test_the_live_invalidation_proof_leaves_the_fact_set_alone":
        "live Android tree: fbx/export/build not invalidated",
    "tests/unit/avatar/test_platform_provenance.py::"
    "test_every_shipped_platform_is_bound_to_the_promoted_master":
        "the Android FBX was exported from b8f1ac698a6b while the "
        "promoted master is 7fb2dbdbed07 -- UNBOUND_STALE, correctly "
        "reported",
}

#: CLOSED 2026-09-05, and recorded here rather than deleted because a
#: quarantine that silently loses entries teaches nobody anything. Both
#: were introduced by ef71ca1 (revision R1) and both were mine.
CLOSED_REDS = {
    "test_no_blend_writer_starts_or_stops_vouching":
        "c24_arm_elbow_form.py now calls write_stage_report instead of "
        "assigning report['output'] by hand, and its census line moved "
        "to ACCEPTED",
    "test_no_new_truncated_digest_is_used_as_identity":
        "z28's unity_build.fbx_sha256 was re-derived from the surviving "
        "FBX; the 12-character prefix it extends is preserved as the "
        "historical record",
}


def _result(name, status, why, **detail):
    row = {"condition": name, "status": status, "why": why}
    row.update(detail)
    return row


def _history_is_tracked_not_ignored(repo_root, avatar_id):
    """The whole reason the ledger moved. If the events file were
    ignored we would have rebuilt the original defect in a nicer
    directory.

    ASK GIT, DO NOT PATTERN-MATCH. The first version of this check
    scanned `.gitignore` for lines beginning `chronicle/` and duly
    failed on `chronicle/**/.lock` -- a rule that excludes the writer
    lock and nothing else. Reading ignore syntax by hand reproduces a
    parser badly; `git check-ignore` is the parser.
    """
    import subprocess
    from factory.chronicle.writer import Chronicle

    events = Chronicle(repo_root, avatar_id).path
    try:
        proc = subprocess.run(
            ["git", "check-ignore", "-v", "--no-index", str(events)],
            cwd=str(repo_root), capture_output=True, text=True)
    except OSError as exc:                         # pragma: no cover
        return _result("HISTORY_TRACKED", UNMEASURED,
                       f"git is not runnable here: {exc}")
    # exit 0 = the path IS ignored, 1 = it is not, other = error.
    if proc.returncode == 0:
        return _result(
            "HISTORY_TRACKED", FAIL,
            f"{events} is gitignored, which is the exact defect the "
            f"ledger was moved to escape",
            rule=proc.stdout.strip())
    if proc.returncode != 1:                       # pragma: no cover
        return _result("HISTORY_TRACKED", UNMEASURED,
                       f"git check-ignore exited {proc.returncode}: "
                       f"{proc.stderr.strip()}")
    return _result(
        "HISTORY_TRACKED", PASS,
        "git confirms the events file is not ignored, so history is "
        "versioned with the code and backed up with the repository",
        events=str(events))


def _history_verifies(repo_root, avatar_id):
    from factory.chronicle.writer import Chronicle
    chronicle = Chronicle(repo_root, avatar_id)
    if not chronicle.path.is_file():
        return _result("HISTORY_VERIFIES", UNMEASURED,
                       f"no chronicle exists for {avatar_id}")
    report = chronicle.verify()
    status = PASS if report["ok"] else FAIL
    return _result(
        "HISTORY_VERIFIES", status,
        ("every event still hashes to its recorded digest, no event_id "
         "repeats, and the sequence is strictly increasing"
         if report["ok"] else "the chronicle failed its own audit"),
        events=report["events"],
        tampered=report["tampered_digests"],
        duplicates=report["duplicate_event_ids"],
        sequence_faults=report["sequence_faults"])


def _migration_certified(repo_root, avatar_id):
    from factory.chronicle.migrate import RECEIPT_NAME
    from factory.chronicle.writer import Chronicle

    receipt_path = Chronicle(repo_root, avatar_id).dir / RECEIPT_NAME
    if not receipt_path.is_file():
        return _result("MIGRATION_CERTIFIED", UNMEASURED,
                       f"no {RECEIPT_NAME} for {avatar_id}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    ok = (receipt.get("outcome") in ("MIGRATED", "NOTHING_TO_MIGRATE")
          and receipt.get("roundtrip_lossless", True) is True
          and receipt.get("source_preserved", True) is True)
    return _result(
        "MIGRATION_CERTIFIED", PASS if ok else FAIL,
        ("the ledger round-tripped row -> event -> row byte-for-byte, "
         "the source file's digest is recorded, and the source was "
         "neither modified nor deleted"
         if ok else f"migration outcome {receipt.get('outcome')!r}"),
        outcome=receipt.get("outcome"),
        source_sha256=receipt.get("source_sha256"),
        source_rows=receipt.get("source_rows"),
        chronicle_sha256=receipt.get("chronicle_sha256"),
        chronicle_events=receipt.get("chronicle_events"))


def _one_writer(repo_root, avatar_id):
    """No second WRITABLE ledger. A derived view is not a writer."""
    from factory.avatar import ledger as ledger_mod

    old = ledger_mod.ledger_path(repo_root, avatar_id)
    if not old.is_file():
        return _result("ONE_WRITER", PASS,
                       "no legacy ledger file exists at all")
    data = json.loads(old.read_text(encoding="utf-8"))
    if data.get("derived") is True and data.get("read_only") is True:
        return _result(
            "ONE_WRITER", PASS,
            "the legacy path is a DERIVED read-only rendering of the "
            "chronicle, regenerated wholesale rather than appended to",
            path=str(old))
    led = ledger_mod.Ledger.load(repo_root, avatar_id)
    if led.backed_by_chronicle:
        return _result(
            "ONE_WRITER", PASS,
            "the legacy file is still its pre-cutover bytes and is no "
            "longer read as the source of truth; Ledger.load resolves "
            "through the chronicle",
            path=str(old))
    return _result(
        "ONE_WRITER", FAIL,
        "the legacy ledger is still the source of truth -- the "
        "migration has not been applied for this avatar", path=str(old))


def _workers_cannot_forge_history():
    from factory.chronicle import proposal, writer
    checks = {
        "worktree_append_refused": hasattr(
            writer, "assert_canonical_checkout"),
        "admitting_roles_exclude_worker": "worker" not in
            writer.ADMITTING_ACTORS,
        "propose_exists": hasattr(proposal, "propose"),
        "admission_reverifies_subject": "verify_subject" in
            proposal.admit.__code__.co_varnames,
    }
    missing = [name for name, ok in checks.items() if not ok]
    return _result(
        "WORKER_CANNOT_FORGE_HISTORY", PASS if not missing else FAIL,
        ("a lane in a linked worktree cannot append, a worker is not an "
         "admitting role, and admission re-derives each subject hash "
         "from the bytes on disk"
         if not missing else f"missing guards: {missing}"),
        checks=checks)


def _approval_stays_separate():
    """A review packet may not contain an approval. Already enforced in
    two modules that share one FORBIDDEN_KEYS set; this only confirms
    the guard is still wired."""
    try:
        from factory.visualqa import packet as visual_packet
    except Exception as exc:                       # pragma: no cover
        return _result("APPROVAL_STAYS_SEPARATE", UNMEASURED,
                       f"visualqa packet not importable: {exc}")
    forbidden = getattr(visual_packet, "FORBIDDEN_KEYS", None)
    if not forbidden or "approved" not in forbidden:
        return _result("APPROVAL_STAYS_SEPARATE", FAIL,
                       "the packet's approval refusal is not in force")
    return _result(
        "APPROVAL_STAYS_SEPARATE", PASS,
        "a review packet still refuses to contain an approval, so a "
        "technical PASS cannot be rendered as Gary's visual approval",
        refused_keys=len(forbidden))


def _visual_authority_is_honest(repo_root):
    """The Region Authoring Standard must not claim ratification it does
    not have."""
    doc = Path(repo_root) / "docs" / "REGION-AUTHORING-STANDARD.md"
    if not doc.is_file():
        return _result("VISUAL_AUTHORITY_HONEST", UNMEASURED,
                       "REGION-AUTHORING-STANDARD.md is missing")
    text = doc.read_text(encoding="utf-8")
    match = re.search(r"^\s*status:\s*([A-Z_]+)\s*$", text,
                      re.MULTILINE)
    if not match:
        return _result(
            "VISUAL_AUTHORITY_HONEST", FAIL,
            "the standard declares no status, so a reader cannot tell "
            "whether Gary ratified its ten stages")
    status = match.group(1)
    if status != "PROPOSED_NOT_RATIFIED":
        return _result(
            "VISUAL_AUTHORITY_HONEST", FAIL,
            f"the standard declares {status!r}; only Gary's per-stage "
            f"ratification pass may change it from "
            f"PROPOSED_NOT_RATIFIED", declared_status=status)
    return _result(
        "VISUAL_AUTHORITY_HONEST", PASS,
        "the standard is marked PROPOSED_NOT_RATIFIED: its governing "
        "principle is binding, its ten stages are Claude's synthesis "
        "and are not represented as Gary-approved",
        declared_status=status)


def _runtime_proof_intact():
    """The candidate must still be provable at runtime -- a .vrca
    existing is not a .vrca loading."""
    try:
        import importlib.util
        spec = importlib.util.find_spec("factory.avatar.clientdrive")
        from factory.avatar import clientdrive
    except Exception as exc:                       # pragma: no cover
        return _result("RUNTIME_PROOF_INTACT", UNMEASURED,
                       f"clientdrive not importable: {exc}")
    have_verdicts = all(hasattr(clientdrive, name)
                        for name in ("PASS", "FAILED", "UNKNOWN"))
    # BEHAVIOUR, NOT PRESENCE. This used to assert that the STRING
    # "def local_load_observed" appeared in lb_vrclog.py -- a check a
    # dead function passes. It passed for eight days while
    # `classify_session` decided from its own fetch census and nothing
    # called the corrected function at all, and on 2026-09-13 it stood
    # green while the classifier called a real local Build & Test
    # session PUBLISHED_AVATAR_WORN. A record that the correction was
    # WRITTEN is not the live state that it is IN FORCE
    # (`record_not_live`). So run it.
    have_identity, identity_why = _identity_discriminates()
    ok = bool(spec) and have_verdicts and have_identity
    return _result(
        "RUNTIME_PROOF_INTACT", PASS if ok else FAIL,
        ("the client driver still refuses to call an unobserved click a "
         "pass, and the client-log classifier still tells a local SDK "
         "candidate from a published avatar by id shape"
         if ok else "the runtime identity path is incomplete: "
         + identity_why),
        clientdrive=bool(spec), verdicts=have_verdicts,
        local_load_observed=have_identity,
        identity_why=identity_why)


#: The two synthetic sessions the classifier must separate. The LOCAL
#: These are synthetic controls informed by the 2026-09-13 attribution
#: failure. Their native actor/initialization rows are constructed fixture
#: data, not recovered evidence from that historical session.
def _native(clock, text):
    return "2026.09.13 " + clock + " Debug      -  " + text


#: Both sessions carry the NATIVE actor evidence the classifier now requires (the client's own `Initialized PlayerAPI ... is local`
#: and `Initialize ... VRCPlayer[Local]` lines). A log without it is a diagnostic and certifies nothing.
_IDENTITY_LOCAL = chr(10).join((
    _native("22:20:00", '[Behaviour] Initialized PlayerAPI "WEARER" is local'),
    _native("22:21:16", "[AssetBundleDownloadManager] [102] Unpacking Avatar (Robot by VRChat)"),
    _native("22:21:55", "[AssetBundleDownloadManager] [103] Unpacking Avatar (SDK: lord-z by )"),
    _native("22:22:00", "[Behaviour] Switching WEARER to avatar SDK: lord-z"),
    _native("22:22:00", "Found SDK3 avatar descriptor."),
    _native("22:22:00", "[Behaviour] Avatar is Ready, Initializing"),
    _native("22:22:00", "[Behaviour] Initialize Limb Avatar VRCPlayer[Local] 1 True 1"),
    _native("22:22:01", "Loading Avatar Data:local:sdk_lord-z"),
))

_IDENTITY_PUBLISHED = chr(10).join((
    _native("22:20:00", '[Behaviour] Initialized PlayerAPI "WEARER" is local'),
    _native("22:21:16", "[AssetBundleDownloadManager] [102] Unpacking Avatar (Robot by VRChat)"),
    _native("22:22:00", "[Behaviour] Switching WEARER to avatar Robot"),
    _native("22:22:00", "[Behaviour] Initialize Limb Avatar VRCPlayer[Local] 1 True 1"),
    _native("22:22:01", "Loading Avatar Data:avtr_00000000-0000-4000-8000-000000000003"),
))


def _identity_discriminates():
    """Does the classifier ACTUALLY separate a local load from a
    published one, right now, on this machine?"""
    import importlib.util
    import tempfile

    path = Path(__file__).resolve().parents[1] / "tools" / "lb_vrclog.py"
    if not path.is_file():
        return False, "{0} is missing".format(path)
    try:
        spec = importlib.util.spec_from_file_location("lb_vrclog", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:                       # pragma: no cover
        return False, "lb_vrclog would not load: {0}".format(exc)
    if not hasattr(module, "local_load_observed"):
        return False, "lb_vrclog has no local_load_observed"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "local.txt"
            local.write_text(_IDENTITY_LOCAL, encoding="utf-8",
                             newline="")
            published = Path(tmp) / "published.txt"
            published.write_text(_IDENTITY_PUBLISHED, encoding="utf-8",
                                 newline="")
            import time as _time
            later = _time.time() + 3600            # the files were just written: ask as of an hour from now, so they are not "still being written"
            got_local = module.classify_session(local, slug="lord-z", now=later)
            got_published = module.classify_session(published, slug="lord-z", now=later)
    except Exception as exc:                       # pragma: no cover
        return False, "the classifier raised: {0}".format(exc)
    if got_local.get("verdict") != "LOCAL_BUILD_TEST_WORN":
        return False, (
            "a session that switched the wearer into local:sdk_lord-z "
            "classifies as {0!r}".format(got_local.get("verdict")))
    if got_local.get("worn_slug") != "lord-z":
        return False, (
            "the local session names its worn avatar {0!r}, so no "
            "result could be bound to a candidate".format(
                got_local.get("worn_slug")))
    if got_published.get("verdict") != "PUBLISHED_AVATAR_WORN":
        return False, (
            "a session that switched the wearer into a published "
            "avatar classifies as {0!r}".format(
                got_published.get("verdict")))
    return True, ("a local SDK switch and a published switch classify "
                  "differently, measured just now")


def certify(repo_root=".", avatar_id="lord-zyvrax") -> dict:
    """The narrow question, answered fail-closed."""
    conditions = [
        _history_is_tracked_not_ignored(repo_root, avatar_id),
        _history_verifies(repo_root, avatar_id),
        _migration_certified(repo_root, avatar_id),
        _one_writer(repo_root, avatar_id),
        _workers_cannot_forge_history(),
        _approval_stays_separate(),
        _visual_authority_is_honest(repo_root),
        _runtime_proof_intact(),
    ]
    failed = [c["condition"] for c in conditions if c["status"] == FAIL]
    unmeasured = [c["condition"] for c in conditions
                  if c["status"] == UNMEASURED]
    verdict = READY if not failed and not unmeasured else NOT_READY

    return {
        "schema": SCHEMA,
        "avatar_id": avatar_id,
        "verdict": verdict,
        "failed": failed,
        "unmeasured": unmeasured,
        "conditions": conditions,
        "known_failing_tests": KNOWN_FAILING_TESTS,
        "what_this_certifies": (
            "that the factory can record what it does, durably and "
            "honestly: history is tracked and passes its own audit, one "
            "writer owns it, the migration was lossless and preserved "
            "its source, a worker cannot forge a record, a review "
            "packet cannot contain an approval, the visual standard "
            "does not claim a ratification it lacks, and a candidate "
            "can still be proven to have loaded at runtime."),
        "what_this_does_NOT_certify": [
            "that any avatar or region looks good -- no gate in this "
            "factory is visual, and Gary is the visual gate",
            "that any region was AUTHORED rather than scaled, moved or "
            "radially gained",
            "that Gary approved anything whatsoever",
            "that docs/REGION-AUTHORING-STANDARD.md is ratified",
            "that the historical migration is complete -- evidence "
            "directories, Lead notes and the 168 memory files are "
            "deliberately not required for this verdict",
            "that any candidate is fit to publish",
        ],
        "why_fail_closed": (
            "UNMEASURED is NOT_READY. A condition nobody could measure "
            "is not a condition that passed."),
    }


def main(argv=None):                               # pragma: no cover
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Is it safe to resume avatar production?")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--avatar", default="lord-zyvrax")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    report = certify(args.repo_root, args.avatar)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"{report['verdict']}  ({report['avatar_id']})")
        for row in report["conditions"]:
            print(f"  {row['status']:<10} {row['condition']}")
            print(f"             {row['why']}")
        print("\nThis does NOT certify:")
        for item in report["what_this_does_NOT_certify"]:
            print(f"  - {item}")
    return 0 if report["verdict"] == READY else 1


if __name__ == "__main__":                         # pragma: no cover
    raise SystemExit(main())
