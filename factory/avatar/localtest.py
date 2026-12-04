"""Did the client actually wear the bytes we built?

THE GAP THIS CLOSES. The factory could prove, with re-computed hashes,
that SDK Build & Test wrote a current bundle into the directory VRChat
reads. It did that correctly three times. On all three occasions Gary
put on a PUBLISHED avatar instead, saw an old build, and reported that
nothing had changed -- and every artifact the factory owned was correct
every time.

Nothing in the chain was lying. The chain simply stopped one step short
of the only question that matters: WHICH AVATAR WAS WORN. That is not
answerable from anything the factory writes. It is answerable only from
what the client did, and the client says so in its own log.

WHAT THIS REFUSES TO ACCEPT AS PROOF, because each was true while the
wrong avatar was being worn:

  - a current .vrca exists in the watched directory
  - Build & Test returned PASS
  - the bundle sha in the receipt matches the file on disk
  - VRChat announced that it is watching the directory
  - --watch-avatars is enabled

The last one deserves naming. `--watch-avatars` switches a wearer who is
ALREADY in a test avatar that gets rebuilt. It cannot move somebody out
of a published avatar into a local one. It is operational convenience
and it is not evidence.

WHAT IT DOES ACCEPT. A client session whose log shows the local bundle
loaded and no fetch of the worn avatar, bound to a candidate receipt
whose expected sha matches a re-hash of the file on disk, within the
window of the run that produced it.

HONEST LIMITS. VRChat does not print a content hash for the avatar it
loads. So byte identity between "the file we built" and "the file the
client read" is established by path, modification time and this module's
own re-hash -- not by the client confirming a digest. `binding_strength`
says which of those held, so a reader is never left to assume the client
vouched for bytes it never mentioned.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

#: Verdicts. Distinct on purpose: "we cannot tell" and "the wrong thing
#: was worn" demand different actions and must never collapse together.
LOCAL_TEST_CURRENT = "LOCAL_TEST_CURRENT"
LOCAL_TEST_STALE = "LOCAL_TEST_STALE"
PUBLISHED_AVATAR_WORN = "PUBLISHED_AVATAR_WORN"
WRONG_AVATAR_WORN = "WRONG_AVATAR_WORN"
LOCAL_TEST_NOT_OBSERVED = "LOCAL_TEST_NOT_OBSERVED"
WRONG_GENERATION = "WRONG_GENERATION"
NO_LOCAL_TEST = "NO_LOCAL_TEST"
AMBIGUOUS = "AMBIGUOUS"
UNMEASURED = "UNMEASURED"

PASSING = (LOCAL_TEST_CURRENT,)

#: Where Windows Build & Test writes. A DEFAULT, never used directly by
#: the logic, so tests address a tmp_path and never the real machine.
DEFAULT_AVATARS_DIR = (
    Path.home() / "AppData" / "LocalLow" / "VRChat" / "VRChat" / "Avatars"
)

SUFFIX = ".vrca"

#: The client stamps whole seconds; a switch printed in the same second the bundle finished writing is not earlier than it.
SWITCH_TIME_TOLERANCE = 1.0


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4194304), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(directory=None) -> list:
    """Every local test bundle, measured rather than described.

    Sorted by modification time, newest last, so "the newest" is a fact
    about the filesystem and not about a filename.
    """
    directory = Path(directory or DEFAULT_AVATARS_DIR)
    if not directory.is_dir():
        return []
    found = []
    for path in sorted(directory.glob("*" + SUFFIX)):
        try:
            stat = path.stat()
            found.append({
                "path": str(path),
                "name": path.name,
                "avatar_id": path.stem,
                "bytes": stat.st_size,
                "created_utc": stat.st_ctime,
                "modified_utc": stat.st_mtime,
                "sha256": sha256_file(path),
                "readable": True,
            })
        except OSError as exc:                             # noqa: BLE001
            found.append({"path": str(path), "name": path.name,
                          "avatar_id": path.stem, "readable": False,
                          "why": str(exc)})
    found.sort(key=lambda row: row.get("modified_utc") or 0.0)
    return found


def _artifact_for(items, avatar_id):
    for row in items:
        if row.get("avatar_id") == avatar_id:
            return row
    return None


def certify(avatar_id, *, expected_sha256=None, expected_bytes=None,
            run_started_utc=None, directory=None,
            log_classification=None, generation=None,
            candidate_generation=None) -> dict:
    """Bind a candidate receipt to what the client actually wore.

    `log_classification` is the verdict from
    `tools.lb_vrclog.classify_session`, which since 2026-09-13 decides
    by delegating to `local_load_observed` -- the avatar ID SHAPE at the
    last switch -- rather than by counting bundle fetches. A fetch count
    cannot answer this question: VRChat routes a LOCAL bundle through
    the same download manager, and the count spans the whole session
    including the default avatar the wearer spawned in. It is OPTIONAL, and its absence
    is never a pass: without it the file can be proved current and the
    WEARING cannot, which is exactly the state that produced three false
    HUMAN_TEST_READY reports.
    """
    if not isinstance(avatar_id, str) or not avatar_id.strip():
        return {"avatar_id": avatar_id, "verdict": UNMEASURED,
                "why": "no expected avatar slug was named, so nothing can be compared with what the client wore",
                "binding_strength": None}
    items = inventory(directory)
    artifact = _artifact_for(items, avatar_id)
    siblings = [row for row in items if row.get("avatar_id") != avatar_id]

    record = {
        "avatar_id": avatar_id,
        "artifacts_present": len(items),
        "other_factory_artifacts": [row["name"] for row in siblings],
        "artifact": artifact,
        "expected_sha256": expected_sha256,
        "expected_bytes": expected_bytes,
        "generation": generation,
        "candidate_generation": candidate_generation,
        "log_classification": log_classification,
        "binding_strength": None,
        "limits": (
            "VRChat does not log a content hash for the avatar it loads, "
            "so byte identity rests on path, modification time and this "
            "module's own re-hash -- never on the client confirming a "
            "digest it never printed."),
    }

    def out(verdict, why):
        record["verdict"] = verdict
        record["why"] = why
        return record

    # -- does the file exist at all --------------------------------
    if artifact is None:
        return out(NO_LOCAL_TEST,
                   "no {0}{1} in the watched directory; nothing local "
                   "could have been worn".format(avatar_id, SUFFIX))
    if not artifact.get("readable"):
        return out(UNMEASURED,
                   "{0} could not be read: {1}".format(
                       artifact["name"], artifact.get("why")))

    # -- is it the file this run produced --------------------------
    if expected_sha256 is None:
        return out(UNMEASURED,
                   "no expected sha256 was supplied, so the artifact on "
                   "disk cannot be tied to any particular build")
    if run_started_utc is not None and \
            (artifact["modified_utc"] or 0.0) < run_started_utc:
        return out(LOCAL_TEST_STALE,
                   "{0} was last written before this run began, so it "
                   "belongs to an earlier build".format(artifact["name"]))
    if artifact["sha256"] != expected_sha256:
        return out(WRONG_GENERATION,
                   "{0} hashes to {1} but this run produced {2}; the "
                   "file on disk is not the file that was built".format(
                       artifact["name"], artifact["sha256"][:12],
                       str(expected_sha256)[:12]))
    if expected_bytes is not None and artifact["bytes"] != expected_bytes:
        return out(WRONG_GENERATION,
                   "{0} is {1} bytes against an expected {2}".format(
                       artifact["name"], artifact["bytes"], expected_bytes))
    if generation is not None and candidate_generation is not None \
            and generation != candidate_generation:
        return out(WRONG_GENERATION,
                   "the candidate carries generation {0} but the intended "
                   "source generation is {1}".format(
                       candidate_generation, generation))

    record["binding_strength"] = "file: path + mtime + re-hashed sha256"

    # -- and was it the thing actually WORN ------------------------
    if not log_classification:
        return out(LOCAL_TEST_NOT_OBSERVED,
                   "the file is current, but no client session was "
                   "examined, so nothing establishes that VRChat loaded "
                   "it rather than a published avatar")
    verdict = (log_classification or {}).get("verdict")
    why = (log_classification or {}).get("why") or ""
    if verdict == "PUBLISHED_AVATAR_WORN":
        return out(PUBLISHED_AVATAR_WORN,
                   "the local bundle is current, but the client wore a "
                   "PUBLISHED avatar in the observed session: " + why)
    if verdict == "AMBIGUOUS":
        return out(AMBIGUOUS,
                   "the client session cannot say which avatar was "
                   "worn: " + why)
    if verdict in ("UNMEASURED", "LOCAL_TEST_NOT_OBSERVED", None):
        return out(LOCAL_TEST_NOT_OBSERVED,
                   "the file is current, but the client session does not "
                   "show it being loaded: " + why)
    if verdict == "LOCAL_BUILD_TEST_WORN":
        # A LOCAL LOAD OF SOMETHING ELSE IS NOT THIS CANDIDATE'S TEST.
        # The classifier names the avatar at the last switch; if it is
        # not the one under certification, the wearer was in a local
        # test avatar that is not this one, and the whole failure mode
        # this module exists for -- the thing under test never being
        # compared with the thing being certified -- applies unchanged.
        # `worn_slug` is None on an older classification, and a missing
        # field is never allowed to read as a match.
        slug = (log_classification or {}).get("worn_slug")
        if not slug:
            return out(LOCAL_TEST_NOT_OBSERVED,
                       "the client session names no worn avatar slug; a "
                       "missing slug is never a match")
        if slug != avatar_id:
            return out(WRONG_AVATAR_WORN,
                       "the observed client session loaded a LOCAL test "
                       "avatar, but it was {0!r}, not {1!r}; this result "
                       "describes a different candidate".format(
                           slug, avatar_id))
        # THE ACTOR MUST BE PROVEN, from evidence this module can inspect rather than from a verdict string: a proven local episode
        # with native load/initialize lines and the exact local id, and ONE stable snapshot of the raw log. A classification built by
        # hand, or from a log with no actor evidence, is refused.
        episode = (log_classification or {}).get("episode")
        log = ((log_classification or {}).get("evidence") or {}).get("log") or {}
        problems = []
        if not isinstance(episode, dict):
            problems.append("no proven local-actor episode")
        else:
            have = episode.get("evidence") or {}
            for key in ("init_line", "unpack_line", "descriptor_line", "ready_line", "local_id_line"):
                if not have.get(key):
                    problems.append("episode lacks " + key)
            if episode.get("missing_evidence"):
                problems.append("episode reports missing evidence " + str(episode["missing_evidence"]))
        if not (log_classification or {}).get("log_sha256") or log.get("sha256") != (log_classification or {}).get("log_sha256"):
            problems.append("no single raw-log snapshot hash")
        if log.get("changed_during_read") is not False or log.get("growing") is not False:
            problems.append("the log was not shown to be a stable, finished snapshot")
        if problems:
            return out(LOCAL_TEST_NOT_OBSERVED,
                       "the client session does not PROVE the local player wore "
                       "{0!r}: {1}".format(slug, "; ".join(problems)))
        # THE SWITCH MUST FOLLOW THE BUNDLE. An older session that wore the
        # same slug cannot bless a bundle rebuilt after it: VRChat prints no
        # hash, so the only available proof that the wearer loaded THIS file
        # is that they loaded it after it was written.
        since = (log_classification or {}).get("worn_since_epoch")
        if since is None:
            return out(LOCAL_TEST_NOT_OBSERVED,
                       "the client session gives no time for the switch to "
                       "the candidate, so it cannot be shown to follow the "
                       "bundle's write")
        floor = max(artifact["modified_utc"] or 0.0,
                    run_started_utc or 0.0)
        if since + SWITCH_TIME_TOLERANCE < floor:
            return out(LOCAL_TEST_STALE,
                       "the client switched to {0!r} before this bundle "
                       "(or this build run) was written; the session "
                       "describes an earlier build".format(slug))
        record["worn_slug"] = slug
        record["episode"] = {k: episode.get(k) for k in (
            "id", "start_line", "start_time", "end_line", "end_time",
            "end_reason", "before", "after", "evidence")}
        record["log_sha256"] = log_classification.get("log_sha256")
        record["binding_strength"] = (
            "file: path + mtime + re-hashed sha256; "
            "session: local actor proven (Initialize VRCPlayer[Local], the "
            "client's local name, exact local:sdk id), episode at line "
            "{0}, after the bundle was written, from one stable raw-log "
            "snapshot".format(episode.get("start_line")))
        return out(LOCAL_TEST_CURRENT,
                   "the bundle on disk is the one this run built, and the "
                   "observed client session switched the wearer into the "
                   "local test avatar {0!r}".format(slug or avatar_id))
    return out(UNMEASURED,
               "unrecognised client-session verdict {0!r}".format(verdict))


# --------------------------------------------------------------------
# ONE current candidate in the active test menu (Gary, 2026-10-28)
# --------------------------------------------------------------------

def archive_superseded(prefix, current, *, directory=None, archive_dir, manifest_path, now_utc=None) -> dict:
    """Move every superseded bundle of one avatar line out of VRChat's active test folder.

    The test menu lists every bundle in the folder, so keeping each Build & Test revision there makes it easy to wear the wrong one.  This keeps exactly ONE `<prefix>-<tag>.vrca`
    (`current`, the bare tag, e.g. "z2rn") and moves the rest, with their `.af-status.json`, into `archive_dir`.  A file leaves the active folder only after its archived copy matches
    sha256; the hashes land in a tracked manifest, so a bundle is recoverable by copying it back.  Files that do not match `<prefix>-<tag>.vrca` (other avatars) are never touched,
    and a current bundle that is absent is refused (nothing is archived when there would be no candidate left in the menu).
    """
    import json
    import shutil
    import time
    directory = Path(directory) if directory is not None else DEFAULT_AVATARS_DIR
    archive_dir, manifest_path = Path(archive_dir), Path(manifest_path)
    keep = directory / "{0}-{1}{2}".format(prefix, current, SUFFIX)
    if not keep.is_file():
        raise ValueError("the current bundle {0} is not in {1}: nothing archived".format(keep.name, directory))
    archive_dir.mkdir(parents=True, exist_ok=True)
    man = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"schema": "af-bundle-archive/1", "entries": {}}
    man["current_candidate"] = current
    man["active_folder"] = str(directory).replace("\\", "/")
    stamp = now_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    moved = []
    for f in sorted(directory.glob("{0}-*{1}".format(prefix, SUFFIX))):
        tag = f.name[len(prefix) + 1:-len(SUFFIX)]
        if f == keep or not tag:
            continue
        h = sha256_file(f)
        dst = archive_dir / f.name
        shutil.copy2(f, dst)
        if sha256_file(dst) != h:
            raise ValueError("archived copy of {0} does not match: nothing removed".format(f.name))
        row = {"bundle": f.name, "sha256": h, "bytes": f.stat().st_size, "archived_utc": stamp}
        st = directory / (f.name + ".af-status.json")
        if st.exists():
            sd = archive_dir / st.name
            shutil.copy2(st, sd)
            if sha256_file(sd) != sha256_file(st):
                raise ValueError("archived copy of {0} does not match: nothing removed".format(st.name))
            row["status_file"] = {"name": st.name, "sha256": sha256_file(sd)}
            st.unlink()
        f.unlink()
        man["entries"][tag] = row
        moved.append(tag)
    manifest_path.write_text(json.dumps(man, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
    return {"current": keep.name, "archived": moved, "active": sorted(p.name for p in directory.iterdir())}


# --------------------------------------------------------------------
# --watch-avatars: convenience, and explicitly NOT proof
# --------------------------------------------------------------------

WATCH_ENABLED = "WATCH_AVATARS_ENABLED"
WATCH_DISABLED = "WATCH_AVATARS_DISABLED"
WATCH_UNKNOWN = "WATCH_AVATARS_UNKNOWN"

WATCH_FLAG = "--watch-avatars"

#: What the flag actually does, quoted so nobody upgrades it in their
#: head. VRChat's documentation: it watches the location where SDK test
#: avatars are built and, IF THE USER IS ALREADY WEARING A TEST AVATAR
#: THAT GETS UPDATED, automatically switches to the newer version.
#:
#: It therefore cannot move a wearer from a published avatar into a
#: local one -- which is the exact failure that made this module
#: necessary. Enabling it would NOT have prevented the incident, and it
#: is never a certification prerequisite.
WATCH_MEANING = (
    "--watch-avatars switches a wearer who is ALREADY in a test avatar "
    "that gets rebuilt. It cannot move somebody out of a published "
    "avatar into a local test avatar, so it is operational convenience "
    "and never evidence of which avatar was worn.")

SETUP_INSTRUCTION = (
    "Steam -> VRChat -> Properties -> General -> Launch Options, add: "
    + WATCH_FLAG + " -- applies from the next launch. This is a one-time "
    "convenience and changes nothing about what the factory will accept "
    "as proof.")


def watch_avatars_state(command_lines=None) -> dict:
    """Is the running client watching for rebuilt test avatars?

    `command_lines` is an iterable of process command lines, injected so
    this is testable and so the module never shells out on import. When
    it is None the answer is UNKNOWN -- which is the honest answer,
    because a factory that cannot see the process table should say so
    rather than assume a default.
    """
    if command_lines is None:
        return {"state": WATCH_UNKNOWN,
                "why": "no process information was supplied, so the "
                       "running client's launch options are not visible",
                "meaning": WATCH_MEANING,
                "setup": SETUP_INSTRUCTION,
                "is_certification_prerequisite": False}
    lines = [str(line) for line in command_lines]
    vrchat = [line for line in lines if "vrchat" in line.lower()]
    if not vrchat:
        return {"state": WATCH_UNKNOWN,
                "why": "no VRChat process was found in the supplied "
                       "process list",
                "meaning": WATCH_MEANING,
                "setup": SETUP_INSTRUCTION,
                "is_certification_prerequisite": False}
    if any(WATCH_FLAG in line for line in vrchat):
        return {"state": WATCH_ENABLED,
                "why": "a running VRChat process carries " + WATCH_FLAG,
                "meaning": WATCH_MEANING,
                "setup": None,
                "is_certification_prerequisite": False}
    return {"state": WATCH_DISABLED,
            "why": "a VRChat process is running without " + WATCH_FLAG,
            "meaning": WATCH_MEANING,
            "setup": SETUP_INSTRUCTION,
            "is_certification_prerequisite": False}
