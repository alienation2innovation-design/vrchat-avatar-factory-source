"""Measure whether a process's main window keeps answering Windows while something else is going on (hang review 2026-11-18).

    python -m tools.diag_responsiveness --pid <pid> --seconds 30 [--interval 0.25] [--out report.json]

Every <interval> the main window is asked two harmless questions: IsHungAppWindow (Windows' own "not responding" flag) and a WM_NULL message sent with
SendMessageTimeout(SMTO_ABORTIFHUNG, 2000 ms), whose round trip is the time the window's message loop took to come back.  Nothing is changed in the application: WM_NULL
does nothing, no input is injected, no window is activated, moved or closed.  The report gives the sample count, how many samples Windows called hung, how many pings timed
out, and the largest and median round trip.  A window Windows calls hung after 5 s without message processing is what the Application Hang events record."""
from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import sys
import time
from ctypes import wintypes
from pathlib import Path

WM_NULL, SMTO_ABORTIFHUNG = 0x0000, 0x0002


def main_window(pid):
    user = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        p = wintypes.DWORD()
        user.GetWindowThreadProcessId(hwnd, ctypes.byref(p))
        if p.value == int(pid) and user.IsWindowVisible(hwnd) and user.GetWindow(hwnd, 4) == 0 and user.GetWindowTextLengthW(hwnd) > 0:
            found.append(hwnd)
        return True
    user.EnumWindows(each, 0)
    return found[0] if found else None


def sample(hwnd, timeout_ms=2000):
    user = ctypes.windll.user32
    res = ctypes.c_size_t()
    hung = bool(user.IsHungAppWindow(hwnd))
    t = time.perf_counter()
    ok = user.SendMessageTimeoutW(hwnd, WM_NULL, 0, 0, SMTO_ABORTIFHUNG, timeout_ms, ctypes.byref(res))
    return {"hung_flag": hung, "answered": bool(ok), "round_trip_s": round(time.perf_counter() - t, 4)}


def measure(pid, seconds, interval=0.25, label=None) -> dict:
    hwnd = main_window(pid)
    rep = {"schema": "af-window-responsiveness/1", "pid": int(pid), "label": label, "window_found": hwnd is not None, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "samples": []}
    if hwnd is None:
        rep["verdict"] = "NO WINDOW"
        return rep
    end = time.time() + seconds
    while time.time() < end:
        s = sample(hwnd)
        s["t"] = round(time.time(), 3)
        rep["samples"].append(s)
        if not ctypes.windll.user32.IsWindow(hwnd):
            rep["window_gone"] = True
            break
        time.sleep(interval)
    rt = [s["round_trip_s"] for s in rep["samples"]]
    rep["summary"] = {"samples": len(rt), "hung_flag_samples": sum(1 for s in rep["samples"] if s["hung_flag"]), "unanswered_pings": sum(1 for s in rep["samples"] if not s["answered"]),
                      "max_round_trip_s": max(rt) if rt else None, "median_round_trip_s": round(statistics.median(rt), 4) if rt else None,
                      "round_trips_over_1s": sum(1 for x in rt if x > 1.0), "round_trips_over_5s": sum(1 for x in rt if x > 5.0)}
    s_ = rep["summary"]
    rep["verdict"] = "RESPONSIVE" if rt and not s_["hung_flag_samples"] and not s_["unanswered_pings"] and not rep.get("window_gone") else "NOT RESPONSIVE AT SOME SAMPLE"
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--interval", type=float, default=0.25)
    ap.add_argument("--label")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rep = measure(a.pid, a.seconds, a.interval, a.label)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "samples"}, indent=1))
    return 0 if rep.get("verdict") == "RESPONSIVE" else 1


if __name__ == "__main__":
    sys.exit(main())
