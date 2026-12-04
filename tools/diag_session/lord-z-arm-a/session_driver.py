"""Visible DIAGNOSTIC Blender session on a byte-verified working COPY of lord-z-ship-z4m (real rig, shape keys, UVs, materials).
Launched as:  blender-launcher.exe --factory-startup --window-geometry 30 40 1860 1000 <copy.blend> --python session_driver.py -- <dir>
The Lead drives it through <dir>/cmd/*.json -> *.done:
  {"op":"view","actions":[...]}   viewing controls as data (closed vocabulary, factory.avatar.diagnostic_envelope.apply_view); no caller code runs
  {"op":"shot","path":...}        a capture to a NEW .png under <dir>/shots/ (never overwrites).  This driver is handed a one-time STAGING path
                                  (shots/.staging/<random>.png), never the destination; diagnostic_envelope.publish_capture then creates the destination
                                  exclusively, so a file that appears there late survives and the capture fails (review Q5-R2b)
  {"op":"selftest",...}           a data-only request: a fixed test on SYNTHETIC objects, only in a session that opened no file
  {"op":"exec","file":...}        a Python step in this session's namespace: ALWAYS mutating, runs only with a complete envelope
Every request is authorized again before it runs, runs at most once, and any failure after it started halts the session (review Q5-R1/R2/R3).
Nothing is exported.  The opened copy is never saved over; saves go to new names inside <dir> only.
"""
import json
import sys
import traceback
from pathlib import Path

import os

import bpy

D = Path(sys.argv[sys.argv.index("--") + 1])
LAUNCH_ID = sys.argv[sys.argv.index("--") + 2] if len(sys.argv) > sys.argv.index("--") + 2 else None   # this launch's one-time id (diagnostic_envelope.launch_args)
REPO = Path("C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration")
sys.path.insert(0, str(REPO))
from factory.avatar import diagnostic_envelope as DQ  # noqa: E402  session-scoped queue + mutation envelope (audit 2026-11-12 Q5): every request is authorized AGAIN before it runs
SESSION = {}
NS = {"bpy": bpy, "D": D, "json": json, "Path": Path, "STATE": {"wait": 0, "labels": {}}}


def win():
    return bpy.context.window_manager.windows[0]


def shot(path):
    """write a screenshot to `path`.  For a queued capture `path` is the staging file process_next chose, not the destination: publication is not done here."""
    w = win()
    if os.path.lexists(str(path)):
        raise FileExistsError("a capture never overwrites a file: %s" % path)   # the envelope module already refused this; the driver refuses it again
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with bpy.context.temp_override(window=w, screen=w.screen):
        bpy.ops.screen.screenshot(filepath=str(path))


NS["shot"] = shot
NS["win"] = win


def run_cmd(c):
    if c["op"] == "exec":
        src = Path(c["file"]).read_text(encoding="utf-8")
        NS["ARGS"] = c.get("args", {})
        NS["REQUEST"] = c.get("request")                                     # the queue's name of this request (a snapshot records it)
        exec(compile(src, c["file"], "exec"), NS)
    elif c["op"] == "shot":
        shot(c["path"])
    elif c["op"] == "selftest":
        DQ.run_selftest(c, bpy)                                             # fixed, tracked code on synthetic objects; empty-scene sessions only (the queue refuses it elsewhere)
    elif c["op"] == "view":
        DQ.apply_view(c["actions"], [a for a in win().screen.areas if a.type == "VIEW_3D"], bpy.data.objects)   # fixed code: viewport settings only
    else:
        raise ValueError(c["op"])
    for a in win().screen.areas:
        a.tag_redraw()


def poll():
    try:
        if NS["STATE"]["wait"] > 0:
            NS["STATE"]["wait"] -= 1
            return 0.3
        if not SESSION:
            return 0.3                                                      # the queue opens only after begin_session has quarantined leftovers
        if DQ.process_next(D, SESSION, REPO, run_cmd) is not None:     # authorize again, run ONCE, verify what changed, write the result; halts on any failure after the start
            NS["STATE"]["wait"] = 2
    except Exception as exc:                                               # process_next halts instead of raising; anything that still gets here stops the queue too
        traceback.print_exc()
        SESSION["halted"] = SESSION.get("halted") or "the driver's poll failed (%s: %s); nothing more runs in this session" % (type(exc).__name__, str(exc)[:200])
    return 0.3


def start():
    opened = Path(bpy.data.filepath) if bpy.data.filepath else None
    SESSION.update(DQ.begin_session(D, os.getpid(), subject={"path": str(opened), "sha256": DQ._sha(opened)} if opened and opened.is_file() else None))
    DQ.announce_ready(D, SESSION, LAUNCH_ID, bpy.app.version_string)     # the handshake the launcher verifies: this launch's id, this session, this process, what it opened
    bpy.app.timers.register(poll, first_interval=0.5, persistent=True)
    return None


bpy.app.timers.register(start, first_interval=1.5)
