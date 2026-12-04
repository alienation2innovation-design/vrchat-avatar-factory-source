"""Click the running editor's Game view N times (real OS mouse clicks) and report PhysBoneGrabHelper errors written to the editor log meanwhile.

    python -m tools.af.unity_review.click_test [--clicks 25] [--title-contains lord-z-replay-r1] [--min-delivered 1]

Brings the editor window to the front (the clicks need input focus), clicks inside the Game view's left 55 % (clear of the review panel),
and scans the editor log from the byte offset taken before the first click for NullReference / IndexOutOfRange / ArgumentOutOfRange
mentioning PhysBone or AFReview. The log file is the review editor's -logFile (WORK/unity-gui.log).

An empty log is NOT evidence that a click happened: window-relative coordinates can land in the Scene view, another dock or an unfocused editor and
still produce no error. So the verdict also requires, read from the editor itself through the command channel (`physbones` and `lifecycle` ops):
  * the editor is in Play Mode, not paused, and AF Review's lifecycle is Valid before AND after the clicks;
  * the editor window really is the foreground window after the focus request;
  * the Game view's delivered-left-click counter (AFReviewRig.gameViewLeftClicks) INCREASED by at least --min-delivered.
Exit 0 only when all of those hold and no exception was logged; 2 when the editor window is missing; 1 otherwise.
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.af.unity_review.paths import WORK  # noqa: E402

u = ctypes.windll.user32
BAD = re.compile(r"(NullReferenceException|IndexOutOfRangeException|ArgumentOutOfRangeException)[^\n]*\n((?:[^\n]*\n){0,14})")
CLICKS_NOTE = re.compile(r"^left clicks delivered to the Game view so far: (\d+)$")
LIFECYCLE_OK = re.compile(r"^state=Valid valid=True\b")
PLAYING_NOTE = "editor=playing:True paused:False"


def find_window(fragment):
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
    def cb(h, _):
        if u.IsWindowVisible(h):
            n = u.GetWindowTextLengthW(h)
            buf = ctypes.create_unicode_buffer(n + 1)
            u.GetWindowTextW(h, buf, n + 1)
            if fragment in buf.value and "Unity" in buf.value:
                found.append(h)
        return True

    u.EnumWindows(cb, 0)
    return found[0] if found else None


def log_size(log):
    with open(log, "rb") as f:
        f.seek(0, 2)
        return f.tell()


def scan(log, offset):
    with open(log, "rb") as f:
        f.seek(offset)
        seg = f.read().decode("utf-8", "replace")
    hits = [m.group(0) for m in BAD.finditer(seg) if "PhysBone" in m.group(0) or "AFReview" in m.group(0)]
    return seg, hits


def parse_clicks(result):
    """The delivered-click counter from a `physbones` result: exactly one matching note, or None (never a guess)."""
    found = [int(m.group(1)) for n in result.get("notes", []) for m in [CLICKS_NOTE.match(n)] if m]
    return found[0] if len(found) == 1 else None


def editor_state_problems(result):
    """Problems with a `lifecycle` result: Play Mode not running / paused, or the review lifecycle not Valid."""
    notes = result.get("notes", [])
    problems = []
    if not any(LIFECYCLE_OK.match(n) for n in notes):
        problems.append("AF Review lifecycle is not Valid (notes: %s)" % [n for n in notes if n.startswith("state=")])
    if PLAYING_NOTE not in notes:
        problems.append("editor is not in Play Mode or is paused (expected %r; got %s)" % (PLAYING_NOTE, [n for n in notes if n.startswith("editor=")]))
    return problems


def verdict(attempted, before_clicks, after_clicks, state_before, state_after, foreground, hits, min_delivered=1):
    """Pure evidence rule. Returns {"passed", "problems", "delivered"}."""
    problems = []
    delivered = None
    if before_clicks is None or after_clicks is None:
        problems.append("could not read the delivered-click counter before and after (before=%r after=%r): delivery is UNMEASURED" % (before_clicks, after_clicks))
    else:
        delivered = after_clicks - before_clicks
        if delivered < min_delivered:
            problems.append("only %d of %d clicks reached the Game view's Input (need >= %d): the clicks landed elsewhere, the editor was unfocused, or the counter was reset by a reload" % (delivered, attempted, min_delivered))
    problems += ["before: " + p for p in state_before] + ["after: " + p for p in state_after]
    if not foreground:
        problems.append("the editor window was not the foreground window after the focus request")
    if hits:
        problems.append("%d PhysBone/AFReview exception(s) in the editor log" % len(hits))
    return {"passed": not problems, "problems": problems, "delivered": delivered}


def assess_click_evidence(attempted, physbones_before, physbones_after, lifecycle_before, lifecycle_after, min_delivered=1, log_hits=(), foreground=None):
    """Callable PURE assessment for clicks made by ANY means (this tool's OS injection or a human / computer-use session): feed it the `physbones` and
    `lifecycle` command results read before and after the clicks. `foreground` is True/False when the caller measured window focus, or None when it could
    not (reported as "foreground_not_assessed", never silently counted as success for the window). Same rules as `verdict`."""
    v = verdict(attempted, parse_clicks(physbones_before), parse_clicks(physbones_after), editor_state_problems(lifecycle_before), editor_state_problems(lifecycle_after),
                True if foreground is None else bool(foreground), list(log_hits), min_delivered)
    v["foreground_not_assessed"] = foreground is None
    return v


def editor_reading(send):
    """(delivered-click counter, problems with the editor state), read through the command channel. A missing/timed-out answer raises."""
    lc = send([{"op": "lifecycle"}], "click-state")
    pb = send([{"op": "physbones"}], "click-count")
    return parse_clicks(pb), editor_state_problems(lc)


def main(argv=None, send=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clicks", type=int, default=25)
    ap.add_argument("--title-contains", default="lord-z-replay-r1")
    ap.add_argument("--log", default=str(WORK / "unity-gui.log"))
    ap.add_argument("--min-delivered", type=int, default=1, help="minimum growth of the Game view's delivered-left-click counter")
    a = ap.parse_args(argv)
    h = find_window(a.title_contains)
    if not h:
        print("no editor window found")
        return 2
    if send is None:
        from tools.af.unity_review import review_cmd as rc

        def send(ops, label):
            r = rc.send(ops, timeout=60, label=label)
            if r.get("status") != "ok":
                raise SystemExit("command %s failed: %s" % (label, r.get("error")))
            return r
    before_clicks, state_before = editor_reading(send)
    u.ShowWindow(h, 9)
    u.SetForegroundWindow(h)
    time.sleep(1.0)
    foreground = u.GetForegroundWindow() == h
    r = wt.RECT()
    u.GetWindowRect(h, ctypes.byref(r))
    w, hh = r.right - r.left, r.bottom - r.top
    off = log_size(a.log)
    for i in range(a.clicks):
        x = r.left + int(w * (0.12 + 0.40 * ((i * 37) % 100) / 100))
        y = r.top + int(hh * (0.30 + 0.38 * ((i * 53) % 100) / 100))
        u.SetCursorPos(x, y)
        time.sleep(0.05)
        u.mouse_event(0x0002, 0, 0, 0, 0)     # left down
        time.sleep(0.06)
        u.mouse_event(0x0004, 0, 0, 0, 0)     # left up
        time.sleep(0.18)
    time.sleep(1.5)
    seg, hits = scan(a.log, off)
    after_clicks, state_after = editor_reading(send)
    v = verdict(a.clicks, before_clicks, after_clicks, state_before, state_after, foreground, hits, a.min_delivered)
    out = {"clicks": a.clicks, "delivered_to_game_view": v["delivered"], "counter_before": before_clicks, "counter_after": after_clicks, "foreground": foreground,
           "physbone_or_afreview_exceptions": len(hits), "first": hits[0][:600] if hits else None, "problems": v["problems"], "passed": v["passed"]}
    print(json.dumps(out, indent=1))
    return 0 if v["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
