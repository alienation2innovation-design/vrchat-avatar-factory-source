"""The diagnostic command path (the visible Blender session driven through <session dir>/cmd/*.json): session-scoped queue plus a MUTATION ENVELOPE.

Audit 2026-11-12 finding Q5: the diagnostic session launches Blender directly and runs any queued step file in its namespace, so the registered writers' checks (candidate identity,
authority, pause / hold, reference package, output scope) did not apply to the path the separate forearm target work actually used.  This module puts those checks on that path.

    kind of a request is DERIVED from its operation, never taken from the caller:
        shot      the driver's own screenshot.  Its destination must be a NEW .png inside <session dir>/shots/ (capture_problems): a capture never overwrites anything.
                  The application writes to a one-time staging file (shots/.staging/<random>.png); this module then PUBLISHES it by exclusive creation of the destination
                  (publish_capture), so a file that appears at the destination after validation survives unchanged and the capture fails (review Q5-R2b).
        view      viewing controls as DATA (view_problems / apply_view): a closed list of 3D-viewport settings, applied by fixed code.  No caller code runs.
        exec      a step file is code, and code is ALWAYS MUTATING: it needs a complete envelope.  There is no "inspect-only" step file (review Q5-R1: a registered,
                  screened step could still move geometry; neither a hash registration nor a blacklist proves arbitrary Python is read-only).
    a caller-supplied label ("read_only", "kind": "inspect") and a hand-written inspect_steps.json are ignored.

    a MUTATING request is authorized (authorize) only when ALL hold, at queue time AND again at execution time:
        1. session subject    <session dir>/SUBJECT.json names product, candidate sha256 and the working copy {path, sha256}; the copy on disk still has those bytes; the envelope
                              names the same product and candidate
        2. step identity      the step file's bytes are the sha256 the envelope names
        3. authority          avatar-projects/<product>/diagnostic-authority.json has an ACTIVE authorization for the envelope's region and operation, and its bytes are the ones seen
                              when the request was queued (an authority that changed after queueing refuses; re-queue against the new state)
        4. pause / hold       no unlifted hold in that file covers the region
        5. references         reference_package.authoring_preflight(stage=target_development) returns nothing for product / region / candidate
        6. output boundary    the envelope's output_dir is inside the session folder (never cmd/ or cmd_quarantine/) and every declared output is inside output_dir
        7. freshness          the request is younger than MAX_AGE_S and was written for the running session
    capture destinations and view actions are validated in both phases too.

    after EVERY request (verify_after) the driver checks that no file in the session folder changed other than what the request may write (a mutating step: its output_dir; a
    capture: its one destination; a view: nothing); a mutating step's working copy and protected files are re-hashed.  A violation is an ERROR result and taints the session
    (no further mutating request runs in it).

    EXACTLY ONCE (review Q5-R3): a request is marked started before the application is called and is never called again.  If anything fails after that point (the postflight
    cannot be completed, the result cannot be written) or the driver fails in any unexpected way, the session is HALTED: in memory first, then on disk if the disk allows.  A
    halted session runs nothing more, whatever the kind; a started request without a result is never picked up again.  Reconciliation is a person reading what happened and
    starting a new session (which quarantines the leftovers).

Not enforced here: writes outside the session folder that touch no protected file; what a step does to data inside the running application's memory; whether a result looks right.
A refusal authorises nothing and asks for no rebuild.

LAUNCH ADMISSION (audit 2026-11-12, the diagnostic-launch gap; review LAUNCH-R1..R4, Codex 8c915f04): the session's application used to be started directly by the
session folder's ctl.py, checking only that no other Blender ran.  `launch_session` is the one entry point.  In order:
    1. `launch_problems` must return nothing.  It reuses existing gates: this module's authority / hold reading for every region the session is for; the candidate bound
       to the PRODUCT (`candidate_binding`: the product's own ship pointer names the candidate id, its sha256 and its recorded predecessor, and the recorded file still has
       those bytes; a hash found under another avatar binds nothing); capacity one (a DECLARED capacity, registered holders, running Blender processes, a live session in
       the folder); the storage floor and the memory launch floor.  An answer of the wrong shape is UNKNOWN and refuses, like a check that raises (R4).
    2. the existing exclusive Blender lease (factory.supervisor.lease.WriterLease: an OS lock every worktree shares) is TAKEN before anything starts and is kept until the
       session's process has ended (R1).  A lease held by anyone, another launch in this process included, refuses.  The checks of 1 are then repeated under the lease.
    3. `spawn(args)` is called once.  The command line carries a one-time launch id.
    4. the startup HANDSHAKE (`handshake_problems`, R3): READY must be this launch's (its launch id), name the session in SESSION.json and that session's process, that
       process must be alive, be a Blender process that was not running before, and have opened the working copy with the candidate's bytes.  READY existing proves nothing.
       Only the process the handshake verified is registered in the Blender lock.
    5. the lease is kept until EVERYTHING this launch started is definitely over (`_await_end`): the launcher handle `spawn` returned has exited (its poll() answered; a
       handle that is still running, or whose state cannot be read, keeps the lease), the session's process is definitely not alive, and a readable Blender process list
       shows no process that was not there before the launch, on several consecutive samples (an application that appears late keeps the lease).
The process list is sampled once more, under the lease, immediately before the spawn: anything but a readable EMPTY list refuses with no launcher call (review LAUNCH-R5).
A failed handshake is FAILED: nothing is retried and no process is ever killed by pid or name.  The only stop this module issues is ONE `terminate()` request on the handle
`spawn` returned (the process this call created) unless it has already exited; a request is not an exit, so the lease is still kept until poll() confirms it (LAUNCH-R6).  When the
handshake WAS valid and only the registration failed, the verified session process is remembered and must be definitely not alive before the lease goes (LAUNCH-R6b).  A refused launch starts nothing and changes nothing in the session folder except LAUNCH-REFUSED.json.  Admission to launch authorizes no
mutating step: every request is still authorized on its own, twice.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import threading
import time
import uuid
from pathlib import Path

QUARANTINE_SCHEMA = "af-diagnostic-command-quarantine/1"
AUTHORITY_SCHEMA = "af-diagnostic-authority/1"
SUBJECT_SCHEMA = "af-diagnostic-subject/1"
ENVELOPE_SCHEMA = "af-diagnostic-envelope/1"
OK, FAILED, TIMEOUT, NO_SESSION, INTERRUPTED, REFUSED = 0, 1, 2, 3, 4, 5
MAX_AGE_S = 900
OPERATIONS = ("target_development",)
LAUNCH_SCHEMA = "af-diagnostic-launch/1"
READY_SCHEMA = "af-diagnostic-ready/1"
LIFT_FIELDS = ("by", "date", "quote")                                  # what lifting a hold must record
SCENES = ("copy", "empty")                                             # what a launch opens: the working copy (default), or NOTHING (a bounded test of the application itself)
LAUNCH_NEED_GB = 1.0                                                   # disk a session may write (saved variants, captures) unless the request declares more; never below this
RESERVED_DIRS = ("cmd", "cmd_quarantine")
CAPTURE_DIR = "shots"                                                  # the only place a capture may be written
CAPTURE_STAGING = ".staging"                                           # shots/.staging/<random>.png: where the application writes; never a destination
VIEW_SHADING = ("SOLID", "MATERIAL", "WIREFRAME")
VIEW_PERSPECTIVE = ("ORTHO", "PERSP")
VIEW_FIELDS = ("area", "shading", "perspective", "rotation", "location", "distance", "focus_object", "overlays")
MAX_VIEW_ACTIONS = 16


# ------------------------------------------------------------------------------------------------------------------------------------------------ small helpers
def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _hex64(s) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _inside(child, parent) -> bool:
    try:
        c, p = Path(child).resolve(), Path(parent).resolve()
    except OSError:
        return False
    return c == p or p in c.parents


def _jload(p):
    try:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


# ------------------------------------------------------------------------------------------------------------------------------------------------ session queue
def quarantine(d, p, reason):
    """move one request (and its .started marker) out of the consumed queue; bytes and timestamps are kept, nothing is deleted"""
    d, p = Path(d), Path(p)
    q = d / "cmd_quarantine"
    q.mkdir(exist_ok=True)
    st, raw = p.stat(), p.read_bytes()
    dst = q / p.name
    if dst.exists():
        dst = q / ("%s.%d%s" % (p.stem, int(time.time() * 1000), p.suffix))
    rec = {"schema": QUARANTINE_SCHEMA, "original_path": str(p), "quarantined_path": str(dst), "sha256": hashlib.sha256(raw).hexdigest(), "length": len(raw),
           "last_write_time_epoch": st.st_mtime, "creation_time_epoch": st.st_ctime, "content_utf8": raw.decode("utf-8", "replace"), "quarantined_at_utc": _now(),
           "was_started": p.with_suffix(".started").exists(), "reason": reason, "note": "NOT executed and NOT completed; this record does not mark the request successful"}
    os.replace(p, dst)
    s = p.with_suffix(".started")
    if s.exists():
        os.replace(s, dst.with_suffix(".started"))
    dst.with_suffix(".quarantine.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def unfinished(d):
    """requests in the queue folder that have no result yet, oldest first.  The folder keeps every finished request of the session (history is never deleted), and the driver
    asks this on EVERY poll, so the folder is listed ONCE and the names compared in memory (hang review 2026-11-18: a glob plus one existence check per request cost 0.13 s
    per poll on a 16,800-file queue).  Each request the listing calls unfinished is then checked against the disk again, so a result written since the listing is honoured."""
    cd = Path(d) / "cmd"
    if not cd.is_dir():
        return []
    with os.scandir(cd) as it:
        names = [e.name for e in it]
    have = {os.path.normcase(n) for n in names}
    cand = [cd / n for n in names if os.path.normcase(n).endswith(".json") and os.path.normcase(n[:-5] + ".done") not in have]
    return sorted(q for q in cand if not q.with_suffix(".done").exists())


def begin_session(d, pid, subject=None):
    """called once when a session starts: quarantine every leftover request, then publish this session's identity.  `subject` (the opened working copy {path, sha256}) is recorded
    as what the session actually opened; SUBJECT.json, written by the launcher, says what it was meant to open."""
    d = Path(d)
    (d / "cmd").mkdir(exist_ok=True)
    left = [quarantine(d, p, "STALE AT SESSION START: left unfinished by an earlier session (%s); a new session never replays it"
                       % ("it had STARTED and never finished: interrupted" if p.with_suffix(".started").exists() else "it had not started")) for p in unfinished(d)]
    sess = {"session": uuid.uuid4().hex, "pid": int(pid), "started_utc": _now(), "opened": subject, "tainted": None, "halted": None, "quarantined_at_start": [r["quarantined_path"] for r in left]}
    (d / "SESSION.json").write_text(json.dumps(sess, indent=1), encoding="utf-8")
    return sess


def next_request(d, session_id):
    """the next request this session may look at, as (path, command); foreign or unreadable requests are refused and quarantined on the way"""
    d = Path(d)
    for p in unfinished(d):
        try:
            c = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue                                                    # still being written; looked at again on the next poll
        if not isinstance(c, dict) or c.get("session") != session_id:
            p.with_suffix(".done").write_text("REFUSED: request is for session %r, this session is %r; not executed" % (c.get("session") if isinstance(c, dict) else None, session_id), encoding="utf-8")
            rec = quarantine(d, p, "FOREIGN SESSION: the request does not carry this session's id; not executed")
            os.replace(p.with_suffix(".done"), Path(rec["quarantined_path"]).with_suffix(".done"))
            continue
        return p, c
    return None, None


def mark_started(p):
    Path(p).with_suffix(".started").write_text(_now(), encoding="utf-8")


def pid_alive(pid):
    if os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def live_session(d, alive=pid_alive):
    """(session dict, None) when SESSION.json names a running process; otherwise (None, why)"""
    s = _jload(Path(d) / "SESSION.json")
    if s is None:
        return None, "no readable SESSION.json: no diagnostic session has started with the session-scoped driver"
    if not alive(s.get("pid", -1)):
        return None, "session %s (pid %s) is not running: nothing was queued" % (str(s.get("session"))[:8], s.get("pid"))
    return s, None


def blank_image(path):
    """True when the image is entirely one dark value (a capture of a minimised or unredrawn window); None when it cannot be judged"""
    try:
        from PIL import Image
        with Image.open(path) as im:
            lo, hi = im.convert("L").getextrema()
        return hi <= 8
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------------------------------------------------------ what a request is
def request_kind(d, c) -> tuple[str, list]:
    """(shot | view | mutating, why it is mutating) derived from the request's operation alone.  Labels in the request are not read; a step file is code and is always mutating."""
    if not isinstance(c, dict):
        return "mutating", ["the request is not an object"]
    if c.get("op") == "shot":
        return "shot", []
    if c.get("op") == "view":
        return "view", []
    if c.get("op") == "selftest":
        return "selftest", []
    if c.get("op") != "exec":
        return "mutating", ["unknown operation %r" % c.get("op")]
    return "mutating", ["a step file is code, and code is never inspect-only (no registration or screen makes it so); viewing controls are sent as a 'view' request"]


def _num(x, lo, hi) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and lo <= x <= hi


def _view_action_problems(a) -> list:
    if not isinstance(a, dict):
        return ["a view action must be an object"]
    out = ["unknown view field %r (allowed: %s)" % (k, ", ".join(VIEW_FIELDS)) for k in a if k not in VIEW_FIELDS]
    if "area" in a and not (isinstance(a["area"], int) and not isinstance(a["area"], bool) and 0 <= a["area"] < 16):
        out.append("area must be the index of a 3D view (0-15)")
    if "shading" in a and a["shading"] not in VIEW_SHADING:
        out.append("shading must be one of %s" % " | ".join(VIEW_SHADING))
    if "perspective" in a and a["perspective"] not in VIEW_PERSPECTIVE:
        out.append("perspective must be one of %s" % " | ".join(VIEW_PERSPECTIVE))
    if "rotation" in a and not (isinstance(a["rotation"], list) and len(a["rotation"]) == 4 and all(_num(x, -1.0, 1.0) for x in a["rotation"]) and any(a["rotation"])):
        out.append("rotation must be a quaternion [w, x, y, z] of numbers in -1..1, not all zero")
    if "location" in a and not (isinstance(a["location"], list) and len(a["location"]) == 3 and all(_num(x, -1000.0, 1000.0) for x in a["location"])):
        out.append("location must be [x, y, z] of finite numbers")
    if "distance" in a and not _num(a["distance"], 0.001, 1000.0):
        out.append("distance must be a number in 0.001..1000")
    if "focus_object" in a and not (isinstance(a["focus_object"], str) and 0 < len(a["focus_object"]) <= 128):
        out.append("focus_object must be an object name")
    if "overlays" in a and not isinstance(a["overlays"], bool):
        out.append("overlays must be true or false")
    return out


def view_problems(c) -> list:
    """why a view request is not valid.  A view request is data: a short list of actions whose fields come from VIEW_FIELDS; it names no code, no file and no operator."""
    acts = c.get("actions") if isinstance(c, dict) else None
    if not isinstance(acts, list) or not acts or len(acts) > MAX_VIEW_ACTIONS:
        return ["VIEW: a view request needs 1-%d actions" % MAX_VIEW_ACTIONS]
    return ["VIEW: action %d: %s" % (i, w) for i, a in enumerate(acts) for w in _view_action_problems(a)]


def apply_view(actions, areas, objects=None) -> None:
    """the application side of a view request: fixed code that sets viewport settings of the given 3D-view areas and nothing else.  It writes only to the view (shading type,
    overlay switch, view perspective / rotation / location / distance) and READS one object's bounding box for focus_object.  It never touches object, mesh, bone, material,
    selection or file data, calls no operator and runs nothing from the request.  Validates again itself, so it cannot be handed unchecked data."""
    bad = view_problems({"actions": actions})
    if bad:
        raise ValueError("; ".join(bad))
    areas = list(areas)
    for a in actions:
        i = a.get("area", 0)
        if i >= len(areas):
            raise ValueError("VIEW: there is no 3D view %d (the window has %d)" % (i, len(areas)))
        ar = areas[i]
        sp = ar.spaces.active
        r3 = sp.region_3d
        if "shading" in a:
            sp.shading.type = a["shading"]
        if "overlays" in a:
            sp.overlay.show_overlays = a["overlays"]
        if "perspective" in a:
            r3.view_perspective = a["perspective"]
        if "focus_object" in a:
            o = objects.get(a["focus_object"]) if objects is not None else None
            if o is None:
                raise ValueError("VIEW: no object named %r" % a["focus_object"])
            m = [[float(v) for v in row] for row in o.matrix_world]
            pts = [[m[r][0] * c[0] + m[r][1] * c[1] + m[r][2] * c[2] + m[r][3] for r in range(3)] for c in ([float(v) for v in corner] for corner in o.bound_box)]
            r3.view_location = tuple((min(q[k] for q in pts) + max(q[k] for q in pts)) / 2.0 for k in range(3))
        if "location" in a:
            r3.view_location = tuple(float(v) for v in a["location"])
        if "rotation" in a:
            r3.view_rotation = tuple(float(v) for v in a["rotation"])
        if "distance" in a:
            r3.view_distance = float(a["distance"])
        ar.tag_redraw()


SELFTEST_DIR = "selftest"                                              # the only place a self-test may write: <session>/selftest/<name>.npz
SELFTESTS = ("pose_snapshot",)
SELFTEST_FIELDS = ("op", "session", "queued_epoch", "test", "vertices", "garment_vertices", "out", "label")


def selftest_problems(d, c, session) -> list:
    """why a self-test request is not valid.  A self-test is DATA, like a view: it names one test of a closed list and its size; no code, no step file, no operator.  The
    application side is fixed, tracked code (factory.avatar.pose_snapshot.selftest) that builds SYNTHETIC objects, measures what a session step costs on them, writes one
    new file under <session>/selftest/ and removes the objects again.  Because it creates objects in the scene it runs ONLY in a session that opened no file (the
    empty-scene application test): in a session that shows an avatar it is refused."""
    d = Path(d)
    if not isinstance(c, dict):
        return ["SELFTEST: the request is not an object"]
    out = ["SELFTEST: unknown field %r" % k for k in c if k not in SELFTEST_FIELDS]
    if not isinstance(session, dict) or session.get("opened") is not None:
        out.append("SELFTEST: a self-test runs only in an empty-scene session; this session opened a file")
    if c.get("test") not in SELFTESTS:
        out.append("SELFTEST: test must be one of %s" % " | ".join(SELFTESTS))
    for k, lo, hi in (("vertices", 1000, 60000), ("garment_vertices", 1000, 60000)):
        v = c.get(k)
        if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
            out.append("SELFTEST: %s must be a whole number in %d..%d" % (k, lo, hi))
    if "label" in c and not (isinstance(c["label"], str) and len(c["label"]) <= 80):
        out.append("SELFTEST: label must be a short text")
    o = c.get("out")
    if not isinstance(o, str) or not o:
        return out + ["SELFTEST: out must name a new file under %s/" % SELFTEST_DIR]
    op = Path(o)
    name_ok = op.suffix == ".npz" and all(ch.isalnum() or ch in "_-." for ch in op.name) and len(op.name) <= 96
    try:
        inside = op.resolve().parent == (d / SELFTEST_DIR).resolve()
    except OSError:
        inside = False
    if not name_ok or not inside:
        out.append("SELFTEST: out must be <session>/%s/<name>.npz (letters, digits, _ - .)" % SELFTEST_DIR)
    elif os.path.lexists(o):
        out.append("SELFTEST: %s exists; a self-test writes a new file and never replaces one" % op.name)
    elif (d / SELFTEST_DIR).is_symlink() or _inside(d / SELFTEST_DIR, d / "cmd") or not _inside((d / SELFTEST_DIR).resolve(), d):
        out.append("SELFTEST: the %s folder is not a plain folder of the session" % SELFTEST_DIR)
    return out


def run_selftest(c, bpy) -> dict:
    """the application side of a self-test request: validates the data again itself and runs the fixed test.  Called by the session driver on the main thread."""
    if c.get("test") != "pose_snapshot":
        raise ValueError("SELFTEST: unknown test %r" % c.get("test"))
    for k in ("vertices", "garment_vertices"):
        if not isinstance(c.get(k), int) or isinstance(c.get(k), bool) or not 1000 <= c[k] <= 60000:
            raise ValueError("SELFTEST: %s out of range" % k)
    if bpy.data.filepath:
        raise ValueError("SELFTEST: the application has a file open; a self-test runs only in an empty scene")
    from factory.avatar import pose_snapshot as PS
    return PS.selftest(bpy, c)


def capture_problems(d, c) -> list:
    """why a capture may not be written where the request says.  A capture goes to a NEW .png inside <session dir>/shots/: it can never replace a reference, evidence, the working
    copy, a step, a queue entry or the session's own records, because it can never replace anything.  Checked before queueing and again before execution."""
    d = Path(d)
    raw = c.get("path") if isinstance(c, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        return ["CAPTURE DESTINATION: the request names no path"]
    try:
        dest = Path(raw).resolve()
        root = (d / CAPTURE_DIR).resolve()
    except (OSError, ValueError):
        return ["CAPTURE DESTINATION: %s cannot be resolved" % raw]
    out = []
    if dest == root or root not in dest.parents:
        out.append("CAPTURE DESTINATION: a capture is written only inside %s, not %s" % (root, raw))
    if dest == root / CAPTURE_STAGING or (root / CAPTURE_STAGING) in dest.parents:
        out.append("CAPTURE DESTINATION: %s is the staging folder of captures in progress, never a destination" % (root / CAPTURE_STAGING))
    if dest.suffix.lower() != ".png" or ":" in dest.name:
        out.append("CAPTURE DESTINATION: a capture is a .png file, not %s" % dest.name)
    if os.path.lexists(str(dest)) or os.path.lexists(raw):
        out.append("CAPTURE DESTINATION: %s already exists; a capture never overwrites a file (choose a new name)" % dest)
    if (d / CAPTURE_DIR).is_symlink() or any(q.is_symlink() for q in dest.parents if root in q.parents or q == root):
        out.append("CAPTURE DESTINATION: the capture folder may not be a link")
    return out


def capture_stage_path(d) -> Path:
    """a one-time staging file for a capture in progress: a random name no other writer knows, inside shots/.staging/"""
    stage = Path(d) / CAPTURE_DIR / CAPTURE_STAGING
    stage.mkdir(parents=True, exist_ok=True)
    return stage / ("%s.png" % uuid.uuid4().hex)


def publish_capture(stage, dest) -> str:
    """move a staged capture to its destination WITHOUT ever replacing a file: the destination is created exclusively (open mode 'x', which fails if anything is there, also if
    it appeared after validation).  Returns "ok", or an ERROR text; on a collision the existing file is untouched and the staged capture is kept where it is."""
    stage, dest = Path(stage), Path(dest)
    if not stage.is_file() or stage.stat().st_size == 0:
        return "ERROR\nCAPTURE NOT WRITTEN: the application reported success but wrote no capture"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "xb") as out:                                    # exclusive creation: the only write to the destination
            with open(stage, "rb") as src:
                for block in iter(lambda: src.read(1 << 20), b""):
                    out.write(block)
    except FileExistsError:
        return ("ERROR\nCAPTURE NOT PUBLISHED: %s appeared after the destination was validated; it was left unchanged (a capture never overwrites a file). "
                "The capture is kept, unpublished, at %s" % (dest, stage))
    except OSError as exc:
        return "ERROR\nCAPTURE NOT PUBLISHED: %s could not be written (%s: %s). The capture is kept, unpublished, at %s" % (dest, type(exc).__name__, str(exc)[:160], stage)
    try:
        stage.unlink()
    except OSError:
        pass
    return "ok"


# ------------------------------------------------------------------------------------------------------------------------------------------------ authority
def authority_path(repo, product) -> Path:
    return Path(repo) / "avatar-projects" / str(product) / "diagnostic-authority.json"


def hold_state(h) -> tuple:
    """(in force, regions | None = every region, note) for one hold record.  A hold stops being in force ONLY through a complete lifting record (`lifted` {by, date, quote},
    each a non-empty text).  Anything else in `lifted` (a text, true, a partial record) lifts nothing.  A hold that does not say which regions it covers is in force for
    every region.  (Review LAUNCH-R4: `lifted: "false"` and `lifted: {"by": ...}` used to count as lifted, and a hold without `regions` was skipped.)"""
    if not isinstance(h, dict):
        return True, None, "the hold entry cannot be read"
    lifted = h.get("lifted")
    complete = isinstance(lifted, dict) and all(isinstance(lifted.get(k), str) and lifted.get(k).strip() for k in LIFT_FIELDS)
    if complete:
        return False, None, None
    regs = h.get("regions")
    regs_ok = isinstance(regs, list) and bool(regs) and all(isinstance(r, str) and r for r in regs)
    notes = []
    if lifted is not None:
        notes.append("its lifting record is incomplete (it needs %s): the hold is still in force" % ", ".join(LIFT_FIELDS))
    if not regs_ok:
        notes.append("it does not say which regions it covers: it is in force for every region")
    return True, (list(regs) if regs_ok else None), "; ".join(notes) or None


def authority_state(repo, product, region, operation) -> tuple[str | None, list]:
    """(sha256 of the authority file | None, reasons a mutating diagnostic step on this region is NOT authorized now)"""
    p = authority_path(repo, product)
    if not p.is_file():
        return None, ["no diagnostic authority is recorded for %s (%s): a mutating diagnostic step needs an ACTIVE authorization" % (product, p.name)]
    doc = _jload(p)
    if doc is None or doc.get("schema") != AUTHORITY_SCHEMA or doc.get("product_id") != product or not isinstance(doc.get("authorizations"), list) or not isinstance(doc.get("holds", []), list):
        return _sha(p), ["%s cannot be read as %s for %s: an unreadable authority is not an authorization" % (p.name, AUTHORITY_SCHEMA, product)]
    why = []
    for h in doc.get("holds") or []:
        in_force, regions, note = hold_state(h)
        if not in_force or not (regions is None or region in regions or "*" in regions):
            continue
        if not isinstance(h, dict):
            why.append("a hold entry cannot be read: an unreadable hold is in force")
        else:
            why.append("HOLD %s (%s, %s): %s%s" % (h.get("id"), h.get("by"), h.get("date"), h.get("reason"), (" [%s]" % note) if note else ""))
    ok = [a for a in doc["authorizations"] if isinstance(a, dict) and a.get("status") == "ACTIVE" and region in (a.get("regions") or []) and operation in (a.get("operations") or [])
          and a.get("by") and a.get("date") and a.get("quote")]
    if not ok:
        why.append("no ACTIVE authorization (by, date, quote) covers %s on %s" % (operation, region))
    return _sha(p), why


# ------------------------------------------------------------------------------------------------------------------------------------------------ the envelope
def subject(d) -> dict | None:
    return _jload(Path(d) / "SUBJECT.json")


def authorize(repo, d, c, session, *, phase, now=None, preflight=None) -> list:
    """reasons this request may NOT be queued (phase 'queue') or executed (phase 'execute').  Empty = it may.  The same checks run in both phases; nothing is remembered from the
    first.  shot and view requests need no envelope (their destination / actions are validated instead); everything else is mutating.  A halted session authorizes nothing."""
    d, now = Path(d), time.time() if now is None else now
    if not isinstance(c, dict):
        return ["the request is not an object"]
    if not isinstance(session, dict) or c.get("session") not in (None, session.get("session")) or (phase == "execute" and c.get("session") != session.get("session")):
        return ["STALE REQUEST: it was not written for the running session"]
    if session.get("halted"):
        return ["SESSION HALTED: %s; nothing more runs in this session (read what happened, then start a new session)" % session["halted"]]
    kind, not_inspect = request_kind(d, c)
    if kind == "shot":
        return capture_problems(d, c)
    if kind == "view":
        return view_problems(c)
    if kind == "selftest":
        return selftest_problems(d, c, session)
    env = c.get("envelope")
    if not isinstance(env, dict) or env.get("schema") != ENVELOPE_SCHEMA:
        return ["MUTATING STEP WITHOUT AN ENVELOPE: %s. A label does not change that. A mutating step needs an %s envelope" % ("; ".join(not_inspect[:4]), ENVELOPE_SCHEMA)]
    out = []
    if session.get("tainted"):
        out.append("SESSION TAINTED: %s; no further mutating step runs in this session" % session["tainted"])
    queued = c.get("queued_epoch")
    if phase == "execute" and (not isinstance(queued, (int, float)) or now - queued > MAX_AGE_S or queued - now > 60):
        out.append("STALE REQUEST: queued %s s ago (limit %d s); re-queue it against the current state" % (round(now - queued) if isinstance(queued, (int, float)) else "an unknown time", MAX_AGE_S))
    # 1. session subject and candidate identity
    sub = subject(d)
    copy = (sub or {}).get("copy") if isinstance((sub or {}).get("copy"), dict) else {}
    if sub is None or sub.get("schema") != SUBJECT_SCHEMA or not sub.get("product_id") or not _hex64(sub.get("candidate_sha256")) or not copy.get("path") or not _hex64(copy.get("sha256")):
        out.append("SUBJECT: the session folder has no readable SUBJECT.json {product_id, candidate_sha256, copy {path, sha256}}: what the session works on is not established")
    else:
        if env.get("product_id") != sub["product_id"] or env.get("candidate_sha256") != sub["candidate_sha256"]:
            out.append("CANDIDATE IDENTITY: the envelope is for %s / %s, the session's subject is %s / %s"
                       % (env.get("product_id"), str(env.get("candidate_sha256"))[:12], sub["product_id"], sub["candidate_sha256"][:12]))
        cp = Path(copy["path"])
        if not cp.is_file() or _sha(cp) != copy["sha256"]:
            out.append("CANDIDATE IDENTITY: the working copy %s no longer has the bytes the session was started on" % cp.name)
        opened = session.get("opened") if isinstance(session.get("opened"), dict) else None
        if opened is None or opened.get("sha256") != copy["sha256"]:
            out.append("CANDIDATE IDENTITY: the running session did not record opening the working copy named in SUBJECT.json")
    # 2. step identity
    step = Path(str(c.get("file") or ""))
    if c.get("op") != "exec" or not step.is_file() or not _hex64(env.get("step_sha256")) or _sha(step) != env.get("step_sha256"):
        out.append("STEP IDENTITY: the step file's bytes are not the ones the envelope names (changed after the envelope was written, or missing)")
    # 3 + 4. authority and holds
    product, region, operation = env.get("product_id"), env.get("region"), env.get("operation")
    if not region or operation not in OPERATIONS:
        out.append("ENVELOPE: it must name a region and an operation (%s)" % " | ".join(OPERATIONS))
    elif repo is None or not product:
        out.append("AUTHORITY: no repository or product was given, so authority, holds and references cannot be read")
    else:
        auth_sha, why = authority_state(repo, product, region, operation)
        out += ["AUTHORITY: " + w for w in why]
        if phase == "execute" and auth_sha != c.get("authority_sha256"):
            out.append("AUTHORITY CHANGED AFTER QUEUEING: the authority file is not the one this request was queued against; re-queue it against the current state")
        # 5. reference requirements
        try:
            if preflight is None:
                from factory.avatar import reference_package as RP
                preflight = RP.authoring_preflight
            refs = preflight(repo, product, region, env.get("candidate_sha256"), stage=operation, recipe=env.get("recipe_id"))    # the recipe THIS step runs, not any recipe of the region
        except Exception as exc:  # noqa: BLE001 - references that cannot be evaluated are a refusal
            refs = ["the reference package could not be evaluated (%s: %s)" % (type(exc).__name__, str(exc)[:160])]
        out += ["REFERENCES: " + w for w in refs]
    # 6. output boundary
    od = env.get("output_dir")
    if not od or not _inside(od, d) or Path(od).resolve() == d.resolve() or any(_inside(od, d / r) for r in RESERVED_DIRS):
        out.append("OUTPUT BOUNDARY: output_dir must be a folder inside the session folder (not the folder itself, cmd or cmd_quarantine): %s" % od)
    else:
        out += ["OUTPUT BOUNDARY: declared output %s is outside output_dir" % o for o in env.get("outputs") or [] if not _inside(o, od)]
    for pf in env.get("protected") or []:
        if not isinstance(pf, dict) or not pf.get("path") or not _hex64(pf.get("sha256")):
            out.append("ENVELOPE: a protected entry needs {path, sha256}")
        elif not Path(pf["path"]).is_file() or _sha(pf["path"]) != pf["sha256"]:
            out.append("PROTECTED FILE: %s does not have the bytes the envelope protects" % pf["path"])
    return out


def _is_link(entry) -> bool:
    """a symbolic link or any other reparse point (a junction): something whose content lives elsewhere"""
    try:
        if entry.is_symlink():
            return True
        return bool(getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))
    except OSError:
        return True                                                     # unreadable: handled by the careful path below


LINK_FOLDER_LIMIT = 256                                                # linked folders one scan may enter; more is refused, not skipped
BOUNDARY_PROBLEM = "boundary cannot be read"                           # first element of an entry the scan could not establish


class BoundaryUnreadable(Exception):
    """the protected area of a session folder could not be established (an unreadable link, a link cycle that hides content, too many linked folders)"""


def _link_target(path):
    """where a link or junction leads, fully resolved, or None when that cannot be read"""
    try:
        real = os.path.realpath(path, strict=True)
    except (OSError, ValueError):
        return None
    return real if os.path.isdir(real) or os.path.isfile(real) else None


def _tree_state(d, allowed) -> dict:
    """mtime and size of every file in the session folder outside `allowed` (the folders / files the request may write), the queue folders and the session bookkeeping.

    Hang review 2026-11-18: this runs on both sides of EVERY request inside the application timer callback.  It used to walk the whole folder, queue history included,
    and resolve every path once per excluded folder (6-8 s per scan on an 18,800-file session).  It now does not ENTER an excluded folder, and compares names instead of
    resolving each file.  Every file outside the excluded places is read from the disk afresh (a real stat per file, never a remembered or directory-cached value).

    LINKED FOLDERS (review of 542ef311, R1).  A junction or folder link is FOLLOWED, as the earlier enumeration followed junctions: the files beneath it are protected like
    any other, under the path they are reached by, so a file that changes beneath a link that already existed is a change.  The link itself is recorded with the place it
    resolves to, so replacing or re-pointing it is a change too.  Each real folder is entered once (a link back into a folder already walked adds nothing that is not
    already protected and cannot loop); a link that cannot be resolved or listed, and more than LINK_FOLDER_LIMIT linked folders, are recorded as BOUNDARY_PROBLEM entries:
    `boundary_problems` names them and the queue REFUSES the request before it runs."""
    d, out = Path(d), {}
    skip_paths = [d / r for r in RESERVED_DIRS] + [Path(a) for a in (allowed or []) if a]
    try:
        root_real = str(d.resolve())
    except OSError:
        root_real = str(d)
    skip = set()
    for s in skip_paths:
        try:
            skip.add(os.path.normcase(str(Path(s).resolve())))
        except OSError:
            skip.add(os.path.normcase(str(s)))

    def excluded(real):
        n = os.path.normcase(real)
        return n in skip or any(n.startswith(s + os.sep) for s in skip)
    if not d.is_dir():
        return out
    seen = {os.path.normcase(root_real)}
    stack, links = [(str(d), root_real)], 0
    while stack:
        shown, real = stack.pop()
        try:
            with os.scandir(shown) as it:
                entries = list(it)
        except OSError as exc:
            out[shown] = (BOUNDARY_PROBLEM, "the folder cannot be listed (%s)" % type(exc).__name__)
            continue
        for e in entries:
            e_real = os.path.join(real, e.name)
            if os.path.normcase(e_real) in skip:
                continue                                                # an excluded folder is not entered; an excluded file is not recorded
            if _is_link(e):
                q = Path(e.path)
                target = _link_target(e.path)
                if target is None:
                    out[str(q)] = (BOUNDARY_PROBLEM, "a link that cannot be resolved")
                    continue
                if os.path.isfile(target):
                    if e.name not in ("SESSION.json", "READY") and not excluded(target):
                        st = os.stat(target)
                        out[str(q)] = (st.st_mtime_ns, st.st_size)
                    continue
                out[str(q)] = ("link", os.path.normcase(target))         # replacing or re-pointing the link changes this entry
                if excluded(target):
                    continue                                            # it leads into a place the request may write or into the queue: not protected, as before
                if os.path.normcase(target) in seen:
                    continue                                            # already walked under another path: every file there is already protected once
                links += 1
                if links > LINK_FOLDER_LIMIT:
                    out[str(q)] = (BOUNDARY_PROBLEM, "more than %d linked folders" % LINK_FOLDER_LIMIT)
                    continue
                seen.add(os.path.normcase(target))
                stack.append((e.path, target))
                continue
            if e.is_dir(follow_symlinks=False):
                if os.path.normcase(e_real) in seen:
                    continue
                seen.add(os.path.normcase(e_real))
                stack.append((e.path, e_real))
                continue
            if e.name in ("SESSION.json", "READY"):
                continue
            st = os.stat(e.path)
            out[str(Path(e.path))] = (st.st_mtime_ns, st.st_size)
    return out


def boundary_problems(tree) -> list:
    """what a scan could not establish: a request is not run against a boundary that cannot be read"""
    return ["%s: %s" % (k, v[1]) for k, v in sorted((tree or {}).items()) if isinstance(v, tuple) and v and v[0] == BOUNDARY_PROBLEM]


def _may_write(d, c) -> list:
    """where a request of this kind may write inside the session folder: a mutating step's output_dir; a capture's destination and the staging folder; nothing for a view"""
    kind = request_kind(d, c)[0]
    if kind == "shot":
        return [str(c.get("path") or ""), str(Path(d) / CAPTURE_DIR / CAPTURE_STAGING)]
    if kind == "selftest":
        return [str(c.get("out") or "")]                                    # the one snapshot file (its temporary file exists only during the request and is gone again at the postflight)
    if kind == "mutating":
        env = c.get("envelope") if isinstance(c.get("envelope"), dict) else {}
        return [env.get("output_dir")]
    return []


def _copy_stat(d):
    copy = (subject(d) or {}).get("copy")
    cp = Path(copy["path"]) if isinstance(copy, dict) and copy.get("path") else None
    if cp is None or not cp.is_file():
        return None
    st = cp.stat()
    return (str(cp), st.st_mtime_ns, st.st_size)


def snapshot_before(d, c) -> dict:
    return {"tree": _tree_state(d, _may_write(d, c)), "copy": _copy_stat(d)}


def verify_after(d, c, before) -> list:
    """what a request violated, whatever its kind: a file in the session folder other than the one place it may write was created, changed or removed, or the working copy
    changed; for a mutating step the working copy and every protected file are re-hashed as well"""
    out = []
    if request_kind(d, c)[0] == "mutating":
        env = c.get("envelope") if isinstance(c.get("envelope"), dict) else {}
        sub = subject(d) or {}
        copy = sub.get("copy") if isinstance(sub.get("copy"), dict) else {}
        if copy.get("path") and (not Path(copy["path"]).is_file() or _sha(copy["path"]) != copy.get("sha256")):
            out.append("the working copy %s was changed on disk" % Path(copy["path"]).name)
        out += ["protected file %s was changed" % pf["path"] for pf in env.get("protected") or [] if isinstance(pf, dict) and (not Path(pf["path"]).is_file() or _sha(pf["path"]) != pf.get("sha256"))]
    if before.get("copy") != _copy_stat(d) and not any("working copy" in x for x in out):
        out.append("the working copy was changed, replaced or removed on disk")
    after = _tree_state(d, _may_write(d, c))
    out += ["the boundary could not be read after the request: %s" % w for w in boundary_problems(after)[:6]]
    changed = sorted(k for k in set(before["tree"]) | set(after) if before["tree"].get(k) != after.get(k))
    out += ["file outside what the request may write was created, changed or removed: %s" % k for k in changed[:12]]
    return out


STEP_RECEIPT_SCHEMA = "af-diagnostic-step-receipt/1"


def write_step_receipt(d, session, p, c) -> Path | None:
    """What the QUEUE observed about one mutating step that returned and kept its boundary: which candidate the session had open, which region and recipe the envelope named,
    the step's bytes, and the sha256 of every declared output that exists.  It is written by the queue, not by the step, next to the request (<id>.receipt; not *.json, so it is
    never read as a request).  It is the only record that ties a file a step exported (measured geometry, landmarks) to the asset and body part it was exported from
    (factory.qa.region_form reads it); it says nothing about whether the result is right."""
    env = c.get("envelope") if isinstance(c.get("envelope"), dict) else {}
    copy = (subject(d) or {}).get("copy")
    outs, missing = [], []
    for o in env.get("outputs") or []:
        (outs if Path(o).is_file() else missing).append({"path": str(o), "sha256": _sha(o)} if Path(o).is_file() else str(o))
    doc = {"schema": STEP_RECEIPT_SCHEMA, "written_by": "the diagnostic session queue (factory.avatar.diagnostic_envelope), after the step returned and its boundary was verified",
           "session": session.get("session"), "request": Path(p).name, "product_id": env.get("product_id"), "candidate_sha256": env.get("candidate_sha256"), "region": env.get("region"),
           "operation": env.get("operation"), "recipe_id": env.get("recipe_id"), "step": {"path": str(c.get("file")), "sha256": env.get("step_sha256")},
           "opened": copy if isinstance(copy, dict) else None, "outputs": outs, "declared_outputs_missing": missing, "finished_utc": _now()}
    out = Path(p).with_suffix(".receipt")
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return out


def taint(d, reason):
    p = Path(d) / "SESSION.json"
    s = _jload(p) or {}
    s["tainted"] = "%s at %s" % (reason, _now())
    p.write_text(json.dumps(s, indent=1), encoding="utf-8")
    return s


def halt(d, session, reason) -> str:
    """stop the session: nothing more runs in it.  The stop is set IN MEMORY first (the dict the driver keeps), then written to SESSION.json if the disk allows; a failure to
    write it changes nothing about the in-memory stop."""
    text = "%s at %s" % (reason, _now())
    if isinstance(session, dict):
        text = session.get("halted") or text
        session["halted"] = text
    try:
        p = Path(d) / "SESSION.json"
        s = _jload(p) or {}
        if not s.get("halted"):
            s["halted"] = text
            p.write_text(json.dumps(s, indent=1), encoding="utf-8")
    except Exception:  # noqa: BLE001 - persistence is best effort; the in-memory stop stands
        pass
    return text


# ------------------------------------------------------------------------------------------------------------------------------------------------ sender and driver
def send(d, c, timeout=300, alive=pid_alive, poll=0.2, repo=None, preflight=None):
    """authorize, queue one request for the live session and wait.  Returns (exit code, message); OK only for a verified result.  A refused request is never written to the queue."""
    d = Path(d)
    s, why = live_session(d, alive)
    if s is None:
        return NO_SESSION, "NO LIVE SESSION: " + why
    c = dict(c, session=s["session"], queued_epoch=time.time())
    c.pop("authority_sha256", None)
    env = c.get("envelope") if isinstance(c.get("envelope"), dict) else None
    if env is not None and repo is not None:
        c["authority_sha256"] = authority_state(repo, env.get("product_id"), env.get("region"), env.get("operation"))[0]
    refused = authorize(repo, d, c, s, phase="queue", preflight=preflight)
    if refused:
        return REFUSED, "%s REFUSED before queueing (nothing was queued): %s" % (c.get("op"), " | ".join(refused))
    cd = d / "cmd"
    cd.mkdir(exist_ok=True)
    p = cd / ("%d.json" % int(time.time() * 1000))
    t_req = time.time()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(c), encoding="utf-8")
    os.replace(tmp, p)
    done = p.with_suffix(".done")
    while time.time() - t_req < timeout:
        if done.exists():
            time.sleep(min(0.1, poll))
            text = done.read_text(encoding="utf-8")
            if text.startswith("REFUSED"):
                return REFUSED, "%s %s" % (c["op"], text[:6000])
            if text.strip() != "ok":
                return FAILED, "%s FAILED: %s" % (c["op"], text[:6000])
            if c["op"] == "shot":
                out = Path(c["path"])
                if not out.is_file() or out.stat().st_size == 0:
                    return FAILED, "shot FAILED: the session reported ok but %s was not written" % out
                if out.stat().st_mtime < t_req - 2:
                    return FAILED, "shot FAILED: %s is older than this request (a stale file, not this capture)" % out
                if blank_image(out) is True:
                    return FAILED, "shot FAILED: %s is entirely black (window minimised or not redrawn); not a capture of the work" % out
            return OK, "%s -> ok" % c["op"]
        if not p.exists():
            return FAILED, "%s FAILED: the request was removed from the queue (refused or quarantined) without a result" % c["op"]
        halted = (_jload(d / "SESSION.json") or {}).get("halted")
        if halted:
            if p.with_suffix(".started").exists():
                return FAILED, "%s OUTCOME UNKNOWN: it STARTED and the session then halted (%s). It is left in place and is never run again; read what happened before a new session" % (c["op"], halted)
            quarantine(d, p, "SESSION HALTED before the request started: never executed (%s)" % halted)
            return REFUSED, "%s REFUSED: the session halted before the request started (%s); it was quarantined and never ran" % (c["op"], halted)
        if not alive(s["pid"]):
            started = p.with_suffix(".started").exists()
            quarantine(d, p, "SESSION DIED while the request was %s" % ("RUNNING: interrupted" if started else "still queued: never started"))
            return INTERRUPTED, "%s INTERRUPTED: session pid %s ended; the request %s and was quarantined (not completed)" % (c["op"], s["pid"], "had started" if started else "had not started")
        time.sleep(poll)
    if p.with_suffix(".started").exists():
        return TIMEOUT, "%s TIMEOUT after %ss: the request STARTED and has not finished; outcome unknown, left in place for the running session (it is quarantined if that session ends)" % (c["op"], timeout)
    quarantine(d, p, "WITHDRAWN ON TIMEOUT: not started within %ss" % timeout)
    return TIMEOUT, "%s TIMEOUT after %ss: not started; the request was withdrawn and quarantined so it cannot run later" % (c["op"], timeout)


def process_next(d, session, repo, execute, *, now=None, preflight=None) -> str | None:
    """the driver's step: take the next request of this session, AUTHORIZE IT AGAIN, run it ONCE through `execute(command)` (the application side), verify it afterwards and write
    the result.  Returns the result text, or None when there is nothing to do.  `execute` is the only place application code runs, and it is never called twice for one request:
    the request is marked started first, and any failure after that (or any unexpected failure of this function) HALTS the session instead of propagating, so a polling driver
    cannot come back and run it again.  `session` is the driver's own dict: the halt is recorded in it even when nothing can be written to disk."""
    d, state = Path(d), {"started": None}
    try:
        return _process_next(d, session, repo, execute, now, preflight, state)
    except Exception as exc:  # noqa: BLE001 - fail closed: an unexplained driver failure stops the session
        why = "%s: %s" % (type(exc).__name__, str(exc)[:200])
        reason = ("request %s STARTED and the driver then failed (%s): its outcome is unknown and it is never run again" % (state["started"], why)) if state["started"] else \
            ("the driver failed before running a request (%s): nothing was executed" % why)
        return "ERROR\nSESSION HALTED: " + halt(d, session, reason)


def _refuse_pending(d, session) -> str | None:
    """in a halted session: every request that has not started is refused (never run); a started one is left exactly as it is"""
    text = None
    for p in unfinished(d):
        if p.with_suffix(".started").exists():
            continue
        text = "REFUSED at execution (not executed): SESSION HALTED: %s" % session.get("halted")
        try:
            p.with_suffix(".done").write_text(text, encoding="utf-8")
        except Exception:  # noqa: BLE001 - it stays unstarted and is refused again; it is never run
            pass
    return text


def _process_next(d, session, repo, execute, now, preflight, state):
    if not session.get("halted"):
        disk = (_jload(d / "SESSION.json") or {}).get("halted")
        if disk:
            session["halted"] = disk
    if session.get("halted"):
        return _refuse_pending(d, session)
    tm, t0 = {}, time.perf_counter()
    orphan = [p for p in unfinished(d) if p.with_suffix(".started").exists()]
    if orphan:                                                          # started, no result: the outcome is unknown.  Never picked up again.
        return "ERROR\nSESSION HALTED: " + halt(d, session, "request %s STARTED earlier and has no result: its outcome is unknown and it is never run again" % orphan[0].name)
    p, c = next_request(d, session["session"])
    if p is None:
        return None
    tm["queue_lookup_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    live = dict(_jload(d / "SESSION.json") or session)                  # taint written by an earlier step is read fresh
    refused = authorize(repo, d, c, live, phase="execute", now=now, preflight=preflight)
    if refused:
        text = "REFUSED at execution (not executed): " + " | ".join(refused)
        p.with_suffix(".done").write_text(text, encoding="utf-8")
        return text
    tm["authorization_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    run, stage = dict(c, request=p.name), None                          # the application side is told which request it is running (a snapshot records it)
    if request_kind(d, c)[0] == "shot":                                 # the application never writes to the destination: it gets a one-time staging path
        stage = capture_stage_path(d)
        run = dict(c, path=str(stage), final_path=c["path"], request=p.name)
    before = snapshot_before(d, c)
    unread = boundary_problems(before["tree"])
    if unread:                                                          # the protected area cannot be established: nothing runs against it
        text = "REFUSED at execution (not executed): BOUNDARY: " + " | ".join(unread[:6])
        p.with_suffix(".done").write_text(text, encoding="utf-8")
        return text
    tm["boundary_scan_before_s"] = time.perf_counter() - t0
    mark_started(p)                                                     # if the start cannot be recorded the request is not run (the wrapper halts)
    state["started"] = p.name
    t0 = time.perf_counter()
    try:
        execute(run)
        text = "ok"
    except Exception:  # noqa: BLE001 - the step's own failure is its result
        import traceback
        text = "ERROR\n" + traceback.format_exc()
    tm["execution_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    if stage is not None and text == "ok":
        text = publish_capture(stage, c["path"])                        # exclusive creation; a late-arriving file at the destination survives and the capture fails
    try:
        bad = verify_after(d, c, before)
        if bad:
            text = "ERROR\nBOUNDARY VIOLATED after execution (the session is tainted; its results are not evidence): " + " | ".join(bad)
            taint(d, "a request broke its boundary (%s)" % bad[0])
    except Exception as exc:  # noqa: BLE001 - the request ran; what it did could not be checked
        why = halt(d, session, "the postflight of %s could not be completed (%s: %s): the request ran and its outcome is unknown" % (p.name, type(exc).__name__, str(exc)[:200]))
        text = "ERROR\nOUTCOME UNKNOWN, SESSION HALTED: %s (the application call itself returned: %s)" % (why, text.splitlines()[0])
    tm["postflight_s"] = time.perf_counter() - t0
    if text == "ok" and request_kind(d, c)[0] == "mutating":
        try:
            write_step_receipt(d, session, p, c)
        except Exception:  # noqa: BLE001 - no receipt: the step's result stands, and nothing it exported can be tied to this candidate (readers hold on that)
            pass
    try:
        p.with_suffix(".done").write_text(text, encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - the request ran; its result could not be recorded
        why = halt(d, session, "the result of %s could not be written (%s: %s): the request ran and is never run again" % (p.name, type(exc).__name__, str(exc)[:200]))
        text = "ERROR\nRESULT NOT RECORDED, SESSION HALTED: %s (the result was: %s)" % (why, text.splitlines()[0])
    record_timing(d, session, p, c, tm, text)
    return text


TIMING_LOG = "timings.jsonl"                                             # cmd/timings.jsonl: one line per request the driver ran (not *.json, so never read as a request)


def record_timing(d, session, p, c, tm, text) -> None:
    """Append what the driver callback spent on one request, by phase (hang review 2026-11-18): queue lookup, authorization, the boundary scan before, the application
    call itself, and the postflight (publication of a capture plus the boundary scan after).  A measurement only: it is written after the result, a failure to write it
    is ignored, and nothing reads it to decide anything."""
    try:
        row = {"request": Path(p).name, "session": (session or {}).get("session"), "op": c.get("op"), "kind": request_kind(d, c)[0], "result": (text or "").splitlines()[0][:80],
               "finished_utc": _now(), "seconds": {k: round(v, 4) for k, v in tm.items()}}
        with open(Path(d) / "cmd" / TIMING_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
    except Exception:  # noqa: BLE001 - a measurement never changes the outcome of a request
        pass


# ------------------------------------------------------------------------------------------------------------------------------------------------ launch admission
_LAUNCHING = threading.Lock()                                          # one launch at a time in this process (the OS lease is reentrant within a process)


def _probe_blender_pids():
    """pids of running Blender processes, or RAISES when the process list cannot be read (writer_progress.blender_processes answers [] for a failed query; an admission
    check may not read a failed query as 'none running')."""
    import subprocess
    if os.name != "nt":
        from factory.avatar import writer_progress as WP
        return WP.blender_processes()
    r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq blender.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise OSError("tasklist exited %s" % r.returncode)
    out = []
    for ln in r.stdout.splitlines():
        parts = [x.strip('"') for x in ln.split('","')]
        if len(parts) > 1 and parts[0].lower().startswith("blender"):
            out.append(int(parts[1]))
    return out


def _probe_holders(repo):
    from factory.avatar import blender_lock as BL
    return BL.holders(repo)


def _probe_capacity(repo):
    """the DECLARED capacity: a missing mission graph is not a declaration of one (require_graph), unlike the generic lease outside a mission"""
    from factory.supervisor import lease
    return lease.require_declared_capacity(repo, lease.BLENDER, require_graph=True)


def _probe_storage(repo, need_gb):
    from factory import storage as ST
    return ST.preflight(repo, need_gb)


def _probe_memory():
    from tools.af import memory_guard as MG
    return MG.launch_check(MG.Limits())


def _probe_lease(repo, holder, digest):
    from factory.supervisor import lease
    return lease.WriterLease(repo, lease.BLENDER, holder=holder, mission_authority_digest=digest)


def candidate_binding(repo, product, candidate_id, sha256) -> dict:
    """{ok, why [..], path, tag}: is this candidate id, with these bytes, a recorded candidate OF THIS PRODUCT?  Read from the product's own ship pointer
    (avatar-projects/<product>/ship/SHIP-CANDIDATE-<tag>.json, the record factory.recipes.learning reads the succession from): the candidate id must be exactly
    <product>-ship-<tag> for a pointer that exists, that pointer must record this sha256, must not be a rejected (not retained) successor, its recorded predecessor must be
    a pointer of the same product, and the file it names must still have those bytes.  A file or pointer anywhere else with the same hash binds nothing (review LAUNCH-R2)."""
    from factory.recipes import learning as L
    why, path, tag = [], None, None
    ship = Path(repo) / "avatar-projects" / str(product) / "ship"
    prefix = "%s-ship-" % product
    if not isinstance(candidate_id, str) or not candidate_id.startswith(prefix) or not candidate_id[len(prefix):] or any(c in candidate_id[len(prefix):] for c in "/\\.:*?\"<>| "):
        return {"ok": False, "why": ["the candidate id must be %s<tag> for a recorded ship pointer of %s; %r is not" % (prefix, product, candidate_id)], "path": None, "tag": None}
    tag = candidate_id[len(prefix):]
    doc = _jload(ship / ("SHIP-CANDIDATE-%s.json" % tag))
    if doc is None:
        return {"ok": False, "why": ["%s records no ship pointer for %s (avatar-projects/%s/ship/SHIP-CANDIDATE-%s.json): the candidate id is not a recorded candidate of this product"
                                     % (product, candidate_id, product, tag)], "path": None, "tag": tag}
    if doc.get("current_sha256") != sha256:
        why.append("the ship pointer of %s records sha256 %s, not %s" % (candidate_id, str(doc.get("current_sha256"))[:12], str(sha256)[:12]))
    disp = doc.get("lead_disposition")
    if disp is not None and not isinstance(disp, dict):
        why.append("the ship pointer's disposition cannot be read")
    elif (disp or {}).get("state") == L.NOT_RETAINED:
        why.append("%s is a rejected successor (%s): no session is started on it" % (candidate_id, L.NOT_RETAINED))
    succ = doc.get("succeeds")
    if succ is not None:
        prev = succ.get("tag") if isinstance(succ, dict) else None
        pdoc = _jload(ship / ("SHIP-CANDIDATE-%s.json" % prev)) if isinstance(prev, str) and prev and not any(c in prev for c in "/\\:") else None
        if pdoc is None:
            why.append("the recorded predecessor of %s (%r) is not a ship pointer of %s: the lineage cannot be joined" % (candidate_id, prev, product))
        elif succ.get("current_sha256") and succ.get("current_sha256") != pdoc.get("current_sha256"):
            why.append("the recorded predecessor %s no longer has the sha256 %s was derived from" % (prev, candidate_id))
    cur = doc.get("current")
    if not isinstance(cur, str) or not cur:
        why.append("the ship pointer names no file")
    else:
        path = Path(cur) if Path(cur).is_absolute() else Path(repo) / cur
        try:
            if not path.is_file() or _sha(path) != sha256:
                why.append("the file the ship pointer names (%s) does not have the recorded bytes" % path)
        except OSError as exc:
            why.append("the file the ship pointer names could not be read (%s)" % type(exc).__name__)
    return {"ok": not why, "why": why, "path": str(path) if path else None, "tag": tag}


def default_probes(repo) -> dict:
    """the existing gates a launch is admitted through.  A test replaces entries with tiny fakes; production replaces none."""
    return {"blender_pids": _probe_blender_pids, "holders": lambda: _probe_holders(repo), "declared_capacity": lambda: _probe_capacity(repo),
            "storage": lambda need_gb: _probe_storage(repo, need_gb), "memory": _probe_memory,
            "candidate": lambda product, candidate_id, sha256: candidate_binding(repo, product, candidate_id, sha256), "alive": pid_alive,
            "lease": lambda holder, digest: _probe_lease(repo, holder, digest)}


def _ask(out, tag, fn, *a, shape=None, what="an answer of the expected kind"):
    """one probe.  A probe that raises, or whose answer does not have the expected shape, is UNKNOWN: a refusal, never an answer (review LAUNCH-R4)."""
    try:
        got = fn(*a)
    except Exception as exc:  # noqa: BLE001 - an admission check that cannot be evaluated refuses
        out.append("%s: the check could not be evaluated (%s: %s); nothing is assumed" % (tag, type(exc).__name__, str(exc)[:160]))
        return False, None
    if shape is not None and not shape(got):
        out.append("%s: the check answered %s instead of %s; an unknown answer is not permission" % (tag, repr(got)[:80], what))
        return False, None
    return True, got


def _is_pid(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


def _pid_list(x) -> bool:
    return isinstance(x, list) and all(_is_pid(v) for v in x)


def _holder_list(x) -> bool:
    return isinstance(x, list) and all(isinstance(h, dict) for h in x)


def _verdict(key):
    return lambda x: isinstance(x, dict) and isinstance(x.get("ok"), bool) and (x["ok"] or isinstance(x.get(key), str))


def _binding(x) -> bool:
    return isinstance(x, dict) and isinstance(x.get("ok"), bool) and isinstance(x.get("why"), list) and (not x["ok"] or (isinstance(x.get("path"), str) and x["path"]))


def launch_problems(repo, d, req, *, probes=None) -> list:
    """reasons the diagnostic session's application may NOT be started now.  Empty = it may.  Nothing is remembered: `launch_session` calls it before taking the lease and
    again under it.  `req` (LAUNCH_SCHEMA): product_id, candidate_id (<product>-ship-<tag>), candidate_sha256, copy (the working copy inside the session folder), driver
    (inside the session folder), executable, regions [..], operation, and optionally need_gb (>= LAUNCH_NEED_GB)."""
    d, out = Path(d), []
    pr = dict(default_probes(repo), **(probes or {}))
    if not isinstance(req, dict) or req.get("schema") != LAUNCH_SCHEMA:
        return ["LAUNCH REQUEST: it must be an %s object" % LAUNCH_SCHEMA]
    product, cand, regions, operation = req.get("product_id"), req.get("candidate_sha256"), req.get("regions"), req.get("operation")
    if not isinstance(product, str) or not product or not isinstance(req.get("candidate_id"), str) or not req.get("candidate_id") or not _hex64(cand):
        out.append("LAUNCH REQUEST: it must name product_id, candidate_id and candidate_sha256")
    if not isinstance(regions, list) or not regions or not all(isinstance(r, str) and r and r != "*" for r in regions) or operation not in OPERATIONS:
        out.append("LAUNCH REQUEST: it must name the regions the session is for (each by name) and an operation (%s)" % " | ".join(OPERATIONS))
    need = req.get("need_gb", LAUNCH_NEED_GB)
    if not _num(need, LAUNCH_NEED_GB, 1000.0):
        out.append("LAUNCH REQUEST: need_gb must be a number of at least %.1f" % LAUNCH_NEED_GB)
    if not isinstance(req.get("executable"), str) or not req.get("executable"):
        out.append("LAUNCH REQUEST: it must name the executable")
    if req.get("scene", "copy") not in SCENES:
        out.append("LAUNCH REQUEST: scene must be one of %s" % " | ".join(SCENES))
    if not d.is_dir():
        out.append("LAUNCH REQUEST: the session folder %s does not exist" % d)
    for key in ("copy", "driver"):
        v = req.get(key)
        if not isinstance(v, str) or not v or not _inside(v, d) or Path(v).resolve() == d.resolve() or any(_inside(v, d / r) for r in RESERVED_DIRS) or not Path(v).is_file():
            out.append("LAUNCH REQUEST: %s must be an existing file inside the session folder (not in cmd or cmd_quarantine): %s" % (key, v))
    if out:
        return out                                                      # nothing else can be judged against a request that does not say what it is for
    # 1 + 2. current authority and pause / hold, per region (the same reading every mutating request gets)
    if repo is None:
        out.append("AUTHORITY: no repository was given, so authority and holds cannot be read")
    else:
        for region in regions:
            ok, got = _ask(out, "AUTHORITY", authority_state, repo, product, region, operation)
            if ok:
                out += ["AUTHORITY (%s): %s" % (region, w) for w in got[1]]
    # 3. candidate identity: product, candidate id, bytes and lineage joined by the product's own record; the working copy is a separate byte copy of that candidate
    copy = Path(req["copy"])
    ok, got = _ask(out, "CANDIDATE IDENTITY", _sha, copy)
    if ok and got != cand:
        out.append("CANDIDATE IDENTITY: the working copy %s has bytes %s, not the candidate %s the request names" % (copy.name, got[:12], cand[:12]))
    ok, got = _ask(out, "CANDIDATE IDENTITY", pr["candidate"], product, req["candidate_id"], cand, shape=_binding, what="{ok, why, path}")
    if ok:
        out += ["CANDIDATE IDENTITY: " + str(w) for w in got["why"]] if not got["ok"] else []
        if not got["ok"] and not got["why"]:
            out.append("CANDIDATE IDENTITY: the candidate is not bound to %s" % product)
        if got["ok"] and Path(got["path"]).resolve() == copy.resolve():
            out.append("CANDIDATE IDENTITY: the working copy IS the recorded candidate file %s; a session opens a separate byte copy, never the candidate" % got["path"])
    # 4. capacity one: a declared capacity, registered holders, running processes, a session already live in this folder
    ok, got = _ask(out, "LEASE", pr["declared_capacity"], shape=lambda x: isinstance(x, int) and not isinstance(x, bool), what="a declared capacity")
    if ok and got != 1:
        out.append("LEASE: the declared Blender capacity is %r; a visible session is started only under capacity one" % (got,))
    ok, got = _ask(out, "LEASE", pr["holders"], shape=_holder_list, what="a list of holder records")
    if ok and got:
        out.append("LEASE: Blender is held by %s" % "; ".join("%s (pid %s)" % (h.get("label"), h.get("blender_pid")) for h in got))
    ok, got = _ask(out, "LEASE", pr["blender_pids"], shape=_pid_list, what="a list of process ids")
    if ok and got:
        out.append("LEASE: another Blender is running (pid %s)" % ", ".join(str(x) for x in got))
    if os.path.lexists(str(d / "SESSION.json")):
        sess = _jload(d / "SESSION.json")
        if sess is None or not _is_pid(sess.get("pid")):
            out.append("LEASE: the folder's SESSION.json cannot be read as a session record: whether a session is still running is unknown")
        else:
            ok, got = _ask(out, "LEASE", pr["alive"], sess["pid"], shape=lambda x: isinstance(x, bool), what="alive or not alive")
            if ok and got:
                out.append("LEASE: session %s (pid %s) is still running in this folder" % (str(sess.get("session"))[:8], sess.get("pid")))
    pending = [x.name for x in unfinished(d) if x.with_suffix(".started").exists()]
    if pending:
        out.append("LEASE: request %s STARTED in an earlier session and has no result; read what happened before a new session is started" % pending[0])
    # 5. capacity: the storage floor and the memory launch floor, as the existing gates compute them
    ok, got = _ask(out, "CAPACITY (disk)", pr["storage"], float(need), shape=_verdict("why"), what="{ok, why}")
    if ok and not got["ok"]:
        out.append("CAPACITY (disk): %s" % got["why"])
    ok, got = _ask(out, "CAPACITY (memory)", pr["memory"], shape=_verdict("reason"), what="{ok, reason}")
    if ok and not got["ok"]:
        out.append("CAPACITY (memory): %s" % got["reason"])
    return out


def launch_args(d, req, launch_id) -> list:
    """the one command line a diagnostic session is started with: the working copy, the session driver, the session folder and this launch's one-time id; nothing from the
    caller but the executable and window geometry"""
    geo = req.get("window_geometry")
    if not (isinstance(geo, list) and len(geo) == 4 and all(_num(x, 0, 20000) for x in geo)):
        geo = [30, 40, 1860, 1000]
    opens = [] if req.get("scene") == "empty" else [str(Path(req["copy"]))]   # an empty-scene launch passes the same admission and opens NO file (the factory startup scene only)
    return [str(req["executable"]), "--factory-startup", "--window-geometry", *[str(int(x)) for x in geo], *opens, "--python", str(Path(req["driver"])), "--", str(Path(d)),
            str(launch_id)]


def announce_ready(d, session, launch_id, version=None) -> dict:
    """the DRIVER's half of the handshake, called once after begin_session: READY names this launch (the id it was started with), the session, its process and what it
    opened.  Written whole (temporary file, then replace) so a reader never sees half of it."""
    d = Path(d)
    rec = {"schema": READY_SCHEMA, "launch_id": launch_id, "session": session.get("session"), "pid": session.get("pid"), "opened": session.get("opened"), "version": version, "at_utc": _now()}
    tmp = d / ("READY.%s.tmp" % uuid.uuid4().hex[:8])
    tmp.write_text(json.dumps(rec), encoding="utf-8")
    os.replace(tmp, d / "READY")
    return rec


def handshake_problems(d, req, launch_id, *, alive, pids_before, pids_now) -> tuple:
    """(reasons the startup handshake is NOT verified, the session's pid | None).  READY existing proves nothing (review LAUNCH-R3): it must be THIS launch's, agree with
    SESSION.json, name a live Blender process that was not running before the launch, and that session must have opened the working copy with the candidate's bytes."""
    d = Path(d)
    if not (d / "READY").is_file():
        return ["the driver has not reported READY"], None
    ready, sess = _jload(d / "READY"), _jload(d / "SESSION.json")
    if ready is None or ready.get("schema") != READY_SCHEMA:
        return ["READY cannot be read as %s" % READY_SCHEMA], None
    out = []
    if ready.get("launch_id") != launch_id:
        out.append("READY is for launch %r, not this launch: it was not written by the process this launch started" % (str(ready.get("launch_id"))[:12],))
    if sess is None:
        return out + ["SESSION.json cannot be read: no session identity"], None
    pid = sess.get("pid")
    if not isinstance(sess.get("session"), str) or not sess.get("session") or ready.get("session") != sess.get("session") or not _is_pid(pid) or ready.get("pid") != pid:
        return out + ["READY and SESSION.json do not name the same session and process"], None
    if sess.get("halted") or sess.get("tainted"):
        out.append("the session is already halted or tainted")
    opened = sess.get("opened") if isinstance(sess.get("opened"), dict) else {}
    if req.get("scene") == "empty":
        if ready.get("opened") is not None or sess.get("opened") is not None:
            out.append("an empty-scene launch must open no file, and the session reports opening %s" % str(opened.get("path") or sess.get("opened"))[:120])
    elif ready.get("opened") != sess.get("opened") or opened.get("sha256") != req["candidate_sha256"]:
        out.append("the session did not open the candidate's bytes (it opened %s)" % str(opened.get("sha256"))[:12])
    else:
        try:
            if Path(str(opened.get("path"))).resolve() != Path(req["copy"]).resolve():
                out.append("the session opened %s, not the working copy" % opened.get("path"))
        except OSError:
            out.append("the path the session opened cannot be resolved")
    try:
        live = alive(pid)
    except Exception as exc:  # noqa: BLE001 - unknown liveness is not alive
        live = "%s: %s" % (type(exc).__name__, str(exc)[:80])
    if live is not True:
        out.append("the session's process %s is not known to be alive (%r)" % (pid, live))
    if not _pid_list(pids_now):
        out.append("the Blender process list could not be read: the session's process cannot be confirmed as the application")
    elif pid not in pids_now:
        out.append("the session's process %s is not a running Blender process" % pid)
    if pid in (pids_before or []):
        out.append("process %s was already running before this launch" % pid)
    return out, pid


def _launcher_state(proc) -> str:
    """exited | running | unknown, from the handle `spawn` returned.  Only an answer from poll() is evidence: a handle without poll(), or one whose poll() raises, is unknown."""
    poll = getattr(proc, "poll", None)
    if not callable(poll):
        return "unknown"
    try:
        return "running" if poll() is None else "exited"
    except Exception:  # noqa: BLE001 - an unreadable state is not an exit
        return "unknown"


def _await_end(proc, pr, before, session_pid, sleep, hold_poll, settle, seen) -> None:
    """keep the caller's lease until everything this launch started is DEFINITELY over: the launcher handle exited, the session's process (if one was verified) is definitely
    not alive, and a readable process list shows no Blender process beyond `before`; all of it on `settle` consecutive samples, so an application that a just-exited
    launcher started late is still caught.  Unknown answers keep waiting.  Nothing is stopped here.  Pids seen beyond `before` are added to `seen`."""
    quiet = 0
    while True:
        state = _launcher_state(proc)
        pids = _safe(pr["blender_pids"])
        new = (set(pids) - set(before)) if _pid_list(pids) else None
        if new:
            seen.update(new)
        app_over = session_pid is None or _safe(pr["alive"], session_pid) is False
        if state == "exited" and new is not None and not new and app_over:
            quiet += 1
            if quiet >= settle:
                return
        else:
            quiet = 0
        sleep(hold_poll)


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as exc:  # noqa: BLE001 - reported, never raised from cleanup or polling
        return exc


def launch_session(repo, d, req, spawn, *, probes=None, register=None, unregister=None, wait_ready_s=90.0, poll=0.5, hold_poll=2.0, settle=3, sleep=time.sleep) -> tuple:
    """THE entry point that starts a diagnostic session's application.  Returns (exit code, record) when everything it started is OVER (it holds the Blender lease until the
    launcher handle has exited, the session's process is gone and no new Blender process is seen on `settle` consecutive samples).  See the module docstring for the order.  REFUSED: `spawn` was not called.  FAILED: it was called once and the handshake was not verified; nothing is
    retried.  OK: the handshake was verified and the session has since ended.  `spawn` is the only place a process is created; `register(pid, label, args)` /
    `unregister(holder)` are the Blender lock's."""
    d = Path(d)
    pr = dict(default_probes(repo), **(probes or {}))

    def refuse(why):
        rec = {"schema": LAUNCH_SCHEMA, "state": "REFUSED", "at_utc": _now(), "request": req if isinstance(req, dict) else None, "refusals": why,
               "note": "nothing was started; a refusal authorises nothing"}
        try:
            if d.is_dir():
                (d / "LAUNCH-REFUSED.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        except OSError:
            pass
        return REFUSED, rec

    why = launch_problems(repo, d, req, probes=pr)
    if why:
        return refuse(why)
    if not _LAUNCHING.acquire(blocking=False):
        return refuse(["LEASE: another diagnostic launch is in progress in this process"])
    lease = None
    try:
        # the exclusive reservation, BEFORE anything is started (R1)
        try:
            digest = authority_state(repo, req["product_id"], req["regions"][0], req["operation"])[0]
            lease = pr["lease"]("diagnostic-session:%s:%s" % (req["product_id"], req["candidate_id"]), digest)
            lease.acquire()
        except Exception as exc:  # noqa: BLE001 - held by someone else, undeclared capacity, an unresolvable shared root: all refuse
            lease = None
            return refuse(["LEASE: the exclusive Blender lease could not be taken (%s: %s)" % (type(exc).__name__, " ".join(str(exc).split())[:240])])
        if getattr(lease, "nested", False) or not getattr(lease, "held", False):
            return refuse(["LEASE: this process already holds the Blender lease for other work; a session is a new application, not part of that work"])
        why = launch_problems(repo, d, req, probes=pr)                  # again, now that nobody else can be admitted beside this launch
        if why:
            return refuse(why)
        launch_id = uuid.uuid4().hex
        # the last look before starting (R5): a FRESH, validated sample.  Anything but a readable empty list refuses; it is never taken as a baseline.
        why = []
        ok, before = _ask(why, "LEASE", pr["blender_pids"], shape=_pid_list, what="a list of process ids")
        if ok and before:
            why.append("LEASE: another Blender is running (pid %s)" % ", ".join(str(x) for x in before))
        if why:
            return refuse(why)
        sub = {"schema": SUBJECT_SCHEMA, "product_id": req["product_id"], "candidate_sha256": req["candidate_sha256"], "candidate_id": req["candidate_id"],
               "copy": {"path": str(Path(req["copy"])), "sha256": req["candidate_sha256"]}, "regions": list(req["regions"]), "operation": req["operation"],
               "scene": req.get("scene", "copy"),
               "note": "the working copy is byte-identical to the candidate; it is never saved over" if req.get("scene", "copy") == "copy" else
                       "EMPTY-SCENE launch: the session opens no file; the working copy is named for identity only and no mutating step is authorized (the session did not open it)"}
        try:
            for name in ("READY", "SESSION.json"):
                if os.path.lexists(str(d / name)):
                    (d / name).unlink()                                 # a READY that outlives this line would not be this launch's; if it cannot be removed, nothing starts
            (d / "SUBJECT.json").write_text(json.dumps(sub, indent=1), encoding="utf-8")
        except OSError as exc:
            return refuse(["LAUNCH: the session folder could not be prepared (%s: %s); nothing was started" % (type(exc).__name__, str(exc)[:160])])
        args = launch_args(d, req, launch_id)
        label = str(req.get("label") or "DIAGNOSTIC session %s %s" % (req["product_id"], req["candidate_id"]))
        rec = {"schema": LAUNCH_SCHEMA, "state": "STARTING", "launch_id": launch_id, "at_utc": _now(), "args": args, "request": req, "lease_holder": getattr(lease, "holder", None)}
        try:
            proc = spawn(args)                                          # the only process creation: once, under the lease, after two empty admissions and an empty last look
        except Exception as exc:  # noqa: BLE001 - the launcher itself failed: nothing is retried
            rec.update(state="SPAWN_FAILED", problems=["the launcher failed (%s: %s)" % (type(exc).__name__, str(exc)[:200])])
            _safe((d / "launch.json").write_text, json.dumps(rec, indent=1), "utf-8")
            return FAILED, rec
        rec["launcher_pid"] = getattr(proc, "pid", None)
        # FROM HERE something this call started may be alive: the lease is released only after _await_end, whatever else happens.
        seen, pid, holder, verified_pid = set(), None, None, None        # verified_pid: the session process a VALID handshake named; kept whatever happens next (R6b)
        try:
            t0, problems = time.time(), ["the driver has not reported READY"]
            while True:                                                 # the handshake (R3): poll until it verifies or the bounded wait is over
                now_pids = _safe(pr["blender_pids"])
                if _pid_list(now_pids):
                    seen.update(set(now_pids) - set(before))
                problems, pid = handshake_problems(d, req, launch_id, alive=pr["alive"], pids_before=before, pids_now=now_pids)
                if not problems or time.time() - t0 >= wait_ready_s:
                    break
                sleep(poll)
            if not problems:
                verified_pid = pid                                      # the handshake verified this process: its identity no longer depends on registration succeeding
                got = _safe(register, pid, label, args) if register is not None else None
                if isinstance(got, Exception) or (register is not None and not got):
                    problems = ["the verified process %s could not be registered in the Blender lock (%r)" % (pid, got)]
                else:
                    holder = str(got) if got is not None else None
        except Exception as exc:  # noqa: BLE001 - an unexpected failure after the spawn is a failed start, never a reason to let go of the lease
            problems = ["the start could not be verified (%s: %s)" % (type(exc).__name__, str(exc)[:200])]
        if problems:
            # FAILED.  Nothing is retried.  ONE stop request to the handle this call created (unless it has already exited); nothing is killed by pid or name.
            recovery = {"own_launcher_state_at_failure": _launcher_state(proc), "own_launcher_stop_requested": False, "own_launcher_stop_request_error": None,
                        "own_launcher_exit_confirmed": False, "state": "HOLDING_LEASE",
                        "note": "a stop request is not an exit: the lease is kept until the launcher handle is confirmed exited and no Blender process beyond those running before "
                                "the launch is seen; no process is killed by pid or name"}
            if recovery["own_launcher_state_at_failure"] != "exited" and callable(getattr(proc, "terminate", None)):
                recovery["own_launcher_stop_requested"] = True
                err = _safe(proc.terminate)
                if isinstance(err, Exception):
                    recovery["own_launcher_stop_request_error"] = "%s: %s" % (type(err).__name__, str(err)[:160])
            recovery["verified_session_pid"] = verified_pid             # set only by a valid handshake; a pid named by an unverified READY is never trusted or waited on by pid
            rec.update(state="HANDSHAKE_FAILED", problems=problems, blender_pid=None, holder=None, recovery=recovery)
            recovery["unverified_blender_processes_seen"] = sorted(seen)
            _safe((d / "launch.json").write_text, json.dumps(rec, indent=1), "utf-8")
            _await_end(proc, pr, before, verified_pid, sleep, hold_poll, settle, seen)   # a verified session that could not be registered must DEFINITELY end first (R6b)
            recovery.update(own_launcher_exit_confirmed=True, state="RELEASED", unverified_blender_processes_seen=sorted(seen), released_utc=_now())
            _safe((d / "launch.json").write_text, json.dumps(rec, indent=1), "utf-8")
            return FAILED, rec
        rec.update(state="STARTED", blender_pid=pid, holder=holder, ready=_jload(d / "READY"), started_utc=_now())
        _safe((d / "launch.json").write_text, json.dumps(rec, indent=1), "utf-8")
        _await_end(proc, pr, before, pid, sleep, hold_poll, settle, seen)   # ownership is retained through the session and until its launcher is gone too
        if unregister is not None and holder is not None:
            _safe(unregister, holder)
        rec.update(state="ENDED", ended_utc=_now(), other_blender_processes_seen=sorted(seen - {pid}))
        _safe((d / "launch.json").write_text, json.dumps(rec, indent=1), "utf-8")
        return OK, rec
    finally:
        if lease is not None:
            _safe(lease.release)
        _LAUNCHING.release()
