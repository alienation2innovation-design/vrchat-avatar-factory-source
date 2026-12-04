"""Drive the VRChat client, and prove from pixels that it moved.

WHY THIS EXISTS. The factory could build an avatar and could read the
client log afterwards, but the step in between -- putting the candidate
ON -- was a human errand. So `HUMAN_TEST_READY` was issued on the
strength of a file existing in a directory, and Gary wore a published
avatar of the same character five sessions running while every local
report was green.

WHAT BLOCKED IT WAS NOT UNITY. Three attempts to click VRChat's menu
failed and were nearly written up as "Unity rejects synthetic input".
They failed because Windows was scaling the display to **150%** and this
process was DPI-*unaware*:

  * `GetWindowRect` reported the window as 1721x1033 when it was
    physically 2582x1550;
  * `CopyFromScreen` therefore captured only the top-left two thirds of
    it -- the screenshots were silently CROPPED, which is why the
    "Uploaded" and "avatars1" rows were never visible; and
  * clicks were computed in one coordinate space and delivered in
    another.

`SetProcessDPIAware()` before the first GDI or window call fixes capture
and input together. That single ordering constraint is the whole trick,
and `test_client_drive.py` pins it so it cannot be lost again.

THE RULE THIS MODULE IS BUILT AROUND. A click is not a success because
the OS accepted it. `mouse_event` returns nothing and `SendInput`
returns 1 whether or not anything happened -- both were "succeeding"
while the menu sat unchanged. **Success is an observed change between a
before-capture and an after-capture, or it is not success.** Every verb
here returns `PASS`, `FAILED` or `UNKNOWN`, and only pixels earn `PASS`.

This is deliberately small. It is a driver, not a vision framework: it
finds a window, captures it whole, clicks a point inside it, and says
whether the picture changed. Choosing WHAT to click is the caller's job.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import datetime
import hashlib
import json
import os
from pathlib import Path

#: The three answers, and there is no fourth. UNKNOWN is not a soft
#: FAILED -- it means the question was never actually asked, and it must
#: never be read as a pass.
PASS = "PASS"
FAILED = "FAILED"
UNKNOWN = "UNKNOWN"

#: Fraction of pixels that must differ before two captures count as a
#: different picture. CHOSEN, not measured: a VRChat window is never
#: perfectly static (the world renders behind the menu), so zero would
#: make everything a change; and a menu tab switch repaints a large
#: region, so this is far below what a real actuation produces.
CHANGE_FRACTION = 0.002

#: Per-channel difference below which two pixels are "the same". Video
#: noise and dithering move a channel by one or two.
CHANNEL_TOLERANCE = 12


class ClientDriveError(RuntimeError):
    """The driver refused. Always because an invariant was not met."""


def _utc():
    return (datetime.datetime.now(datetime.timezone.utc)
            .isoformat().replace("+00:00", "Z"))


# ---------------------------------------------------------------------
# The OS layer, isolated so the rules above can be tested without a
# running client. Everything Win32 lives here and nowhere else.
# ---------------------------------------------------------------------

class Win32Backend:
    """Real Windows. The only part of this module that needs a desktop."""

    PROCESS_NAME = "VRChat"

    def __init__(self):
        self._dpi_aware = False

    # -- ordering ----------------------------------------------------
    def set_dpi_aware(self) -> bool:
        """MUST be called before any window rect, capture or input.

        Windows decides a process's DPI awareness at first use and will
        not change it afterwards, so calling this late is the same as
        not calling it at all -- and fails silently, by handing back
        coordinates in a space that no longer matches the screen.
        """
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:                              # pragma: no cover
            return False
        self._dpi_aware = True
        return True

    @property
    def dpi_aware(self) -> bool:
        return self._dpi_aware

    # -- identity ----------------------------------------------------
    def find_window(self):
        """(pid, hwnd, title) for the VRChat main window, or None."""
        import subprocess
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$p=Get-Process -Name VRChat -ErrorAction SilentlyContinue;"
             "if($p){\"$($p.Id) $($p.MainWindowHandle) $($p.MainWindowTitle)\"}"],
            capture_output=True, text=True, timeout=30).stdout.strip()
        if not out:
            return None
        pid, hwnd, _, title = out.partition(" ")[0], None, None, ""
        parts = out.split(" ", 2)
        if len(parts) < 2:
            return None
        return (int(parts[0]), int(parts[1]),
                parts[2] if len(parts) > 2 else "")

    def window_rect(self, hwnd):
        rect = wt.RECT()
        ok = ctypes.windll.user32.GetWindowRect(wt.HWND(hwnd),
                                                ctypes.byref(rect))
        if not ok:
            return None
        return (rect.left, rect.top, rect.right, rect.bottom)

    def dpi_for_window(self, hwnd):
        try:
            return int(ctypes.windll.user32.GetDpiForWindow(wt.HWND(hwnd)))
        except Exception:                              # pragma: no cover
            return None

    def logical_screen(self):
        """Screen size as THIS process currently sees it."""
        u = ctypes.windll.user32
        return (int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1)))

    # -- focus and input ---------------------------------------------
    def foreground(self, hwnd) -> bool:
        """Raise VRChat, working around Windows' foreground lock.

        `SetForegroundWindow` silently fails for a process that did not
        produce the last input -- which a background build script never
        does. Nudging a modifier key first makes this process eligible.
        ALT is used because it is inert in VRChat; it is pressed and
        released with nothing in between, so no menu is triggered.
        """
        u = ctypes.windll.user32
        u.keybd_event(0x12, 0, 0, 0)                   # ALT down
        u.keybd_event(0x12, 0, 2, 0)                   # ALT up (KEYEVENTF_KEYUP)
        u.ShowWindow(wt.HWND(hwnd), 9)                 # SW_RESTORE
        ok = bool(u.SetForegroundWindow(wt.HWND(hwnd)))
        if not ok:
            # Second route: borrow the input queue of whoever holds the
            # foreground, which lifts the restriction for this call.
            cur = u.GetForegroundWindow()
            mine = ctypes.windll.kernel32.GetCurrentThreadId()
            theirs = u.GetWindowThreadProcessId(cur, None)
            if theirs and u.AttachThreadInput(theirs, mine, True):
                ok = bool(u.SetForegroundWindow(wt.HWND(hwnd)))
                u.AttachThreadInput(theirs, mine, False)
        return ok

    def foreground_hwnd(self):
        return int(ctypes.windll.user32.GetForegroundWindow())

    def move_click(self, x: int, y: int) -> None:
        u = ctypes.windll.user32
        u.SetCursorPos(int(x), int(y))
        ctypes.windll.kernel32.Sleep(180)
        u.mouse_event(0x0002, 0, 0, 0, 0)              # LEFTDOWN
        ctypes.windll.kernel32.Sleep(90)
        u.mouse_event(0x0004, 0, 0, 0, 0)              # LEFTUP

    def sleep_ms(self, ms: int) -> None:
        ctypes.windll.kernel32.Sleep(int(ms))

    def move_scroll(self, x: int, y: int, clicks: int) -> None:
        """Wheel at a point. Negative scrolls down, as Windows means it."""
        u = ctypes.windll.user32
        u.SetCursorPos(int(x), int(y))
        ctypes.windll.kernel32.Sleep(120)
        u.mouse_event(0x0800, 0, 0, ctypes.c_int(int(clicks) * 120), 0)

    # -- capture -----------------------------------------------------
    def grab(self, left, top, width, height):
        from PIL import ImageGrab
        return ImageGrab.grab(bbox=(left, top, left + width, top + height),
                              all_screens=True)


# ---------------------------------------------------------------------
# The driver
# ---------------------------------------------------------------------

class ClientDriver:
    """Find the client, look at it, click it, and check that it moved."""

    def __init__(self, backend=None, evidence_dir=None):
        self.backend = backend or Win32Backend()
        self.evidence_dir = Path(evidence_dir) if evidence_dir else None
        self.window = None
        self._records = []

    # -- attach ------------------------------------------------------
    def attach(self) -> dict:
        """DPI FIRST, then identity, then geometry. The order is the point."""
        if not self.backend.set_dpi_aware():
            raise ClientDriveError(
                "could not make this process DPI-aware; every coordinate "
                "and every capture after this point would be in the wrong "
                "space, so the driver refuses to continue")

        found = self.backend.find_window()
        if not found:
            raise ClientDriveError("VRChat is not running")
        pid, hwnd, title = found

        rect = self.backend.window_rect(hwnd)
        if not rect:
            raise ClientDriveError(f"no window rect for hwnd {hwnd}")
        left, top, right, bottom = rect

        dpi = self.backend.dpi_for_window(hwnd)
        logical = self.backend.logical_screen()
        scale = (dpi / 96.0) if dpi else None

        self.window = {
            "pid": pid, "hwnd": hwnd, "title": title,
            "rect": [left, top, right, bottom],
            "width": right - left, "height": bottom - top,
            "dpi": dpi, "scale": scale,
            "screen_as_this_process_sees_it": list(logical),
            "dpi_aware": self.backend.dpi_aware,
            "attached_utc": _utc(),
        }
        if self.window["width"] <= 0 or self.window["height"] <= 0:
            raise ClientDriveError(f"degenerate window rect {rect}")
        return self.window

    def _require_attached(self):
        if not self.window:
            raise ClientDriveError("attach() first: nothing is known about "
                                   "the window, its size or its scaling")

    # -- capture -----------------------------------------------------
    def capture_vrchat_window(self):
        """The COMPLETE window. A short capture is an error, not a crop.

        This is the check that would have saved three wrong conclusions:
        a DPI-unaware capture came back two thirds of the size it should
        have been and looked perfectly plausible.
        """
        self._require_attached()
        w, h = self.window["width"], self.window["height"]
        image = self.backend.grab(self.window["rect"][0],
                                  self.window["rect"][1], w, h)
        if image.size != (w, h):
            raise ClientDriveError(
                f"capture is {image.size[0]}x{image.size[1]} but the window "
                f"is {w}x{h}. A partial capture must never be treated as "
                f"the window -- this is exactly the DPI crop that hid the "
                f"lower third of the avatar menu.")
        return image

    # -- focus -------------------------------------------------------
    def focus_vrchat(self, attempts: int = 4) -> bool:
        """Foreground the client and CONFIRM it took.

        Retried because Windows' foreground lock is racy: the same call
        that succeeds alone can fail moments later when another process
        has just produced input. The confirmation is what matters --
        this never reports focus it did not observe.
        """
        self._require_attached()
        for attempt in range(attempts):
            self.backend.foreground(self.window["hwnd"])
            self.backend.sleep_ms(500 + 250 * attempt)
            if self.backend.foreground_hwnd() == self.window["hwnd"]:
                return True
        return False

    # -- geometry ----------------------------------------------------
    def to_screen(self, x: int, y: int):
        """Window-relative capture pixel -> absolute screen pixel.

        Capture coordinates and input coordinates are the SAME physical
        space, so this is an offset and never a scale. If it ever needs
        a multiplier, DPI awareness was lost.
        """
        self._require_attached()
        w, h = self.window["width"], self.window["height"]
        if not (0 <= x < w and 0 <= y < h):
            raise ClientDriveError(
                f"({x},{y}) is outside the {w}x{h} VRChat window. The "
                f"driver will not click somewhere it cannot see.")
        return self.window["rect"][0] + x, self.window["rect"][1] + y

    # -- change detection --------------------------------------------
    @staticmethod
    def changed_fraction(before, after) -> float:
        """Fraction of pixels that differ beyond channel tolerance."""
        if before.size != after.size:
            raise ClientDriveError("cannot compare captures of different "
                                   "sizes")
        from PIL import ImageChops
        diff = ImageChops.difference(before.convert("RGB"),
                                     after.convert("RGB"))
        mask = diff.convert("L").point(
            lambda v: 255 if v > CHANNEL_TOLERANCE else 0)
        hist = mask.histogram()
        moved = hist[255] if len(hist) > 255 else 0
        total = before.size[0] * before.size[1]
        return (moved / total) if total else 0.0

    # -- the verbs ---------------------------------------------------
    def click_window_point(self, x: int, y: int) -> dict:
        """Click, with focus confirmed first. Reports no verdict."""
        self._require_attached()
        focused = self.focus_vrchat()
        sx, sy = self.to_screen(x, y)
        if not focused:
            return {"verdict": FAILED, "focused": False,
                    "requested": [x, y], "screen": [sx, sy],
                    "why": ("VRChat was not foreground, so the click would "
                            "have been consumed activating the window "
                            "rather than pressing anything")}
        self.backend.move_click(sx, sy)
        return {"verdict": UNKNOWN, "focused": True,
                "requested": [x, y], "screen": [sx, sy],
                "why": ("the OS accepted the click. Whether anything "
                        "happened is not known until the picture is "
                        "compared.")}

    def scroll_and_verify(self, x, y, clicks=-3, label="",
                          settle_ms=900,
                          threshold=CHANGE_FRACTION) -> dict:
        """Wheel over a point, then prove the view actually moved.

        A list that is already at its end swallows the wheel silently,
        so the same before/after rule applies: no change is FAILED, not
        "scrolled to the bottom".
        """
        self._require_attached()
        before = self.capture_vrchat_window()
        focused = self.focus_vrchat()
        sx, sy = self.to_screen(x, y)
        outcome = {"requested": [x, y], "screen": [sx, sy],
                   "focused": focused, "clicks": clicks}
        if not focused:
            outcome["verdict"] = FAILED
            outcome["why"] = "VRChat was not foreground"
            return self.record_evidence(label, before, before, outcome,
                                        0.0, threshold)
        self.backend.move_scroll(sx, sy, clicks)
        self.backend.sleep_ms(settle_ms)
        after = self.capture_vrchat_window()
        moved = self.changed_fraction(before, after)
        outcome["verdict"] = PASS if moved >= threshold else FAILED
        outcome["why"] = (f"{moved:.4%} of pixels changed"
                          if moved >= threshold else
                          f"only {moved:.4%} changed; the list did not "
                          f"move (it may already be at its end)")
        return self.record_evidence(label, before, after, outcome, moved,
                                    threshold)

    def click_and_verify(self, x, y, label="", settle_ms=1600,
                         threshold=CHANGE_FRACTION) -> dict:
        """The one to use. before -> focus -> click -> after -> compare."""
        self._require_attached()
        before = self.capture_vrchat_window()
        outcome = self.click_window_point(x, y)
        if outcome["verdict"] == FAILED:
            return self.record_evidence(label, before, before, outcome,
                                        0.0, threshold)
        self.backend.sleep_ms(settle_ms)
        after = self.capture_vrchat_window()
        moved = self.changed_fraction(before, after)
        outcome = dict(outcome)
        if moved >= threshold:
            outcome["verdict"] = PASS
            outcome["why"] = (f"{moved:.4%} of pixels changed, at or above "
                              f"the {threshold:.2%} threshold")
        else:
            outcome["verdict"] = FAILED
            outcome["why"] = (
                f"only {moved:.4%} of pixels changed, below the "
                f"{threshold:.2%} threshold. The OS accepted the click and "
                f"the interface did not move -- which is precisely the "
                f"state that must never be reported as a success.")
        return self.record_evidence(label, before, after, outcome, moved,
                                    threshold)

    def wait_for_visual_change(self, reference, timeout_ms=8000,
                               poll_ms=500,
                               threshold=CHANGE_FRACTION) -> dict:
        """Watch until the window differs from `reference`, or time out."""
        self._require_attached()
        waited = 0
        moved = 0.0
        while waited < timeout_ms:
            self.backend.sleep_ms(poll_ms)
            waited += poll_ms
            moved = self.changed_fraction(reference,
                                          self.capture_vrchat_window())
            if moved >= threshold:
                return {"verdict": PASS, "waited_ms": waited,
                        "changed_fraction": moved}
        return {"verdict": FAILED, "waited_ms": waited,
                "changed_fraction": moved,
                "why": f"no visual change within {timeout_ms} ms"}

    # -- evidence ----------------------------------------------------
    def record_evidence(self, label, before, after, outcome, moved,
                        threshold) -> dict:
        """Write the before/after pair and the whole decision, immutably.

        Screenshots are made read-only and hashed. A driver that could
        quietly overwrite its own evidence would be worth nothing as
        evidence.
        """
        record = {
            "schema": "af-client-drive/1",
            "label": label,
            "utc": _utc(),
            "window": dict(self.window),
            "requested_window_point": outcome.get("requested"),
            "screen_point": outcome.get("screen"),
            "focused": outcome.get("focused"),
            "verdict": outcome.get("verdict"),
            "why": outcome.get("why"),
            "changed_fraction": moved,
            "change_threshold": threshold,
        }
        if self.evidence_dir:
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
            stamp = record["utc"].replace(":", "").replace("-", "")
            safe = "".join(c if c.isalnum() or c in "-_" else "-"
                           for c in (label or "click"))
            shots = {}
            for name, image in (("before", before), ("after", after)):
                path = self.evidence_dir / f"{stamp}-{safe}-{name}.png"
                if path.exists():
                    raise ClientDriveError(
                        f"{path} already exists; evidence is immutable and "
                        f"this driver never overwrites a capture")
                image.save(path)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                try:
                    os.chmod(path, 0o444)
                except OSError:                        # pragma: no cover
                    pass
                shots[name] = {"path": str(path), "sha256": digest,
                               "size": list(image.size)}
            record["captures"] = shots
        self._records.append(record)
        return record

    @property
    def records(self):
        return list(self._records)

    def write_session(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"schema": "af-client-drive-session/1", "utc": _utc(),
             "window": self.window, "actions": self._records},
            indent=2, sort_keys=True) + "\n",
            encoding="utf-8", newline="\n")
        return path
