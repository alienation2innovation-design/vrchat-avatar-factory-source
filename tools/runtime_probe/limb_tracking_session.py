"""One cued recording for the DIAGNOSTIC `limb_tracking` scope: six stated wrist / controller positions, then a slow stand, crouch, stand from the front and from the side.

    python tools/runtime_probe/limb_tracking_session.py OUT_DIR --candidate <gate candidate id> [--wait 180] [--hold 6] [--silent] [--dry-run]

THE RECORDING IS CHECKED AT THREE POINTS, and a movement cue is only ever spoken while the capture is demonstrably alive:
  1. before the first cue: ffmpeg must still be running and its captured-frame count must have GROWN between two samples, or nothing is cued (VIDEO_NOT_STARTED);
  2. during the sequence: before every cue and throughout every hold the capture process and its frame count are watched; if the capture stops, the remaining movement
     cues are NOT spoken, what was recorded is kept, and the session is CAPTURE_FAILED_DURING_SEQUENCE (exit 1);
  3. after the last movement: the recorder stops the capture ITSELF, then reads the file back (ffprobe: a video stream, decodable packets, a duration that covers the last
     movement step).  Only then does it say the session is finished and that VRChat may be closed.  A file that cannot be read back, is too short, or an ffmpeg that
     did not exit cleanly is RECORDING_NOT_VERIFIED (exit 1), never RECORDED.
WHAT IS CAPTURED IS CHECKED TOO (2026-11-20: a gdigrab capture of the VRChat window recorded 201 s of one stale desktop image, frames advancing, and read back as a good file):
  0. before anything is cued a short preflight clip is taken with the session's own capture method (default Windows Graphics Capture); the picture must be LIVE (it changes
     between samples and is not blank) or the session is VIDEO_CONTENT_NOT_VERIFIED; and somebody must have LOOKED at a preflight image and seen the avatar:
         ... OUT_DIR --candidate <id> --preflight-only        (writes OUT_DIR/preflight/<id>/preflight.jpg and preflight-receipt.json; prints the image's sha256; cues nothing)
         ... OUT_DIR --candidate <id> --content-confirmed <that preflight-receipt.json> --content-sha256 <the sha256 of the image looked at> --content-by <who looked>
     The reviewed capture is never rewritten.  The confirmation is accepted only for the session folder, candidate, window and capture method on its receipt and only while the
     image still holds the bytes that were looked at; the session's own live check is a NEW capture (OUT_DIR/liveness/<id>/) that nobody has reviewed.
     Without a valid confirmation nothing is cued (VIDEO_CONTENT_NOT_CONFIRMED).  The finished file is sampled again (start, middle, end): a frozen picture is RECORDING_NOT_VERIFIED.
     A moving picture is not proof of the avatar, and the picture is not sampled during every cue: both limits are written into session.json.
This records the PC window only.  It retrieves no headset video (tools/af/questbridge.py pulls images, not video).
OSC reception (UDP 127.0.0.1:9001) is a separate fact: without it a verified video is RECORDED_VIDEO_ONLY, and a value the client does not send is absent, never zero.
Cues are spoken through Windows' built-in speech (or beeps with --silent).  Every cue's start time is in OUT_DIR/session.json; OSC lines in OUT_DIR/osc.jsonl; the window
video in OUT_DIR/vrchat.mp4.

It records; it judges nothing.  A RECORDED session says nothing about the wrists, the crouch or the avatar.  The client's own head / wrist tracking output (/tracking/vrsystem/*) is written whole and raw to OUT_DIR/tracking.jsonl when the client sends it
(it needs the wearer's consent in the client; this tool enables nothing).  The format of its .../pose messages is documented and checked per message, but it is UNQUALIFIED for
measurement (never exercised against this client; origin and grip-to-hand transform unknown): no angle may be derived from it or from this recording, and when it is not sent the input is unknown, never zero.  Standard library only (ffmpeg and ffprobe on PATH for the video)."""
import argparse
import math
import hashlib
import os
import re
import json
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from osc_listen import parse, parse_messages  # noqa: E402

PREFIX = "/avatar/parameters/"
WATCHED = ("Upright", "VelocityX", "VelocityY", "VelocityZ", "Grounded", "TrackingType", "GestureLeft", "GestureRight", "AFC_Knee_L", "AFC_Knee_R", "AFC_Hip_L", "AFC_Hip_R")
# the client's own report of how it sized the avatar (built-in avatar parameters; listed as absent when the client does not send them, never read as zero)
WATCHED = WATCHED + ("EyeHeightAsMeters", "EyeHeightAsPercent", "ScaleFactor", "ScaleModified", "Seated", "AFK")
STALL_SECONDS = 5.0          # a capture that has reported no new frame for this long has stopped recording, whatever its process says
CLOCK_TOLERANCE = 0.05     # seconds two clocks may disagree before a bracket is refused (file timestamps and rounding)
START_SAMPLES = (2.0, 2.0)   # seconds before the first and between the first and second size sample at start-up
SIG_W, SIG_H = 64, 36         # the small grey frame the image-content checks compare
MIN_IMAGE_CHANGE = 0.5       # mean absolute grey-level change between two samples below which the image is FROZEN.  Measured 2026-11-20 on this machine: the stale-desktop capture
                             # (gdigrab, frames advancing) changed by 0.000 to 0.065 over 200 s; the real worn session changed by 1.07 to 69.9 between samples 2 s apart
MIN_IMAGE_SPREAD = 4.0       # standard deviation of the grey levels below which the frame is blank (one flat colour)
PREFLIGHT_SECONDS = 3.0
CONFIRM_MAX_AGE = 900.0      # seconds a looked-at preflight image stays valid as the operator's confirmation
COVER_TOLERANCE = 2.0        # the read-back duration may be this much shorter than the end of the last movement step


def plan(hold=6.0):
    """[(step id, spoken cue, seconds held after the cue)]: the scope's movement sequence, in order.  The closing words are not a step: they are spoken only after the
    recording has been stopped and read back."""
    h = float(hold)
    wrists = [("W1_arms_at_sides", "Position one. Arms relaxed at your sides."),
              ("W2_forward_palms_down", "Position two. Both arms straight forward, palms down."),
              ("W3_forward_palms_facing", "Position three. Arms forward, palms facing each other."),
              ("W4_forward_palms_up", "Position four. Arms forward, palms up."),
              ("W5_elbows_bent_palms_down", "Position five. Elbows bent, forearms forward, palms down."),
              ("W6_controllers_together", "Position six. Touch the controllers together in front of your chest.")]
    out = [("ready", "Recording. Face the mirror and stand still.", 4.0)] + [(k, w, h) for k, w in wrists]
    for view, turn in (("front", "Now the legs. Face the mirror."), ("side", "Turn side on to the mirror.")):
        out += [("L_%s_turn" % view, turn, 4.0), ("L_%s_stand" % view, "Stand still.", 3.0), ("L_%s_crouch" % view, "Crouch slowly, all the way down.", 4.0),
                ("L_%s_hold" % view, "Hold.", 3.0), ("L_%s_rise" % view, "Stand up slowly.", 4.0), ("L_%s_stand_again" % view, "Stand still.", 3.0)]
    return out


def plan_measurement():
    """[(step id, spoken cue, seconds held)]: the MEASUREMENT sequence (2026-11-21).  Three worn sessions returned words and stills and no number, and the leading
    explanations of the stance (the client's body-size matching) and of the cloth (its contact drivers) can only be separated by what the client itself reports.
    The same stand, crouch, stand is recorded three times: as the client is set, with Avatar Measurement switched to its other option, and in a stock avatar of the
    client's own (a shared-tracking control).  The wearer changes the setting and the avatar; this tool changes nothing and reads only what the client sends
    (Upright, TrackingType, the avatar's contact parameters, the avatar-change message).  It judges nothing."""
    block = lambda tag: [("%s_stand" % tag, "Stand straight and still, arms at your sides.", 8.0), ("%s_crouch" % tag, "Crouch slowly, all the way down.", 5.0),  # noqa: E731
                         ("%s_hold" % tag, "Hold.", 4.0), ("%s_rise" % tag, "Stand up slowly.", 5.0), ("%s_stand_again" % tag, "Stand straight and still.", 6.0)]
    out = [("M_ready", "Recording. Measurement session. Face the mirror.", 4.0)] + block("M1_as_set")
    out += [("M2_switch", "Open the menu. In settings, tracking and I K, switch avatar measurement to the other option. Close the menu and face the mirror. You have ninety seconds.", 90.0)] + block("M2_other_measurement")
    out += [("M3_switch_back", "Open the menu and switch avatar measurement back to what it was. Close the menu. You have ninety seconds.", 90.0)]
    out += [("M4_stock_avatar", "Open the avatar menu and change into any stock V R Chat avatar. Face the mirror. You have ninety seconds.", 90.0)] + block("M4_stock")
    out += [("M5_test_avatar", "Change back to the test avatar, from the test avatars section. Face the mirror. You have ninety seconds.", 90.0), ("M5_stand", "Stand straight and still.", 8.0)]
    return out


PLANS = ("limbs", "measurement")
SAY_OSC_REQUIRED = "V R Chat is not sending its avatar measurements. Nothing was recorded. Turn on O S C in the action menu, under options."
SAY_MEASUREMENT_LOST = "The measurements stopped arriving. Stop moving. The recording so far is kept, but this session is incomplete. Stay in V R Chat."
SAY_PART_DONE = "Recording verified. Stay in V R Chat and keep the headset video running. The next recording follows."


def valid_value(v):
    """a value a watched avatar parameter can carry: a boolean, or a finite number (zero included).  Text, NaN, an infinity or nothing is not a measurement (review of
    2366b0e0: the address alone was checked, so `Upright` carrying a string, NaN or Infinity counted for readiness and for every movement block)."""
    if isinstance(v, bool):
        return True
    return isinstance(v, (int, float)) and math.isfinite(v)


def measured(lines):
    """the OSC lines that are MEASUREMENTS: a watched avatar parameter the client reported, successfully parsed, carrying a valid value.  A datagram that cannot be read,
    any other address, or a watched address with an invalid payload shows only that something arrived on the port (reviews R1 at 698322e2 and 2366b0e0)."""
    return [ln for ln in lines if isinstance(ln.get("address"), str) and ln["address"].startswith(PREFIX) and ln["address"][len(PREFIX):] in WATCHED and valid_value(ln.get("value"))]


def movement_blocks(steps_plan):
    """{block: [step ids]} of the stretches in which the wearer MOVES (stand, crouch, stand), where the client must report something if its output is on: the blocks of
    the measurement plan, the two leg passes of the limbs plan.  The pauses for the menu and the still wrist positions are not required to produce a message (an
    unchanged parameter need not be resent)."""
    out = {}
    for key, _, _ in steps_plan:
        for suffix in ("_stand", "_crouch", "_hold", "_rise", "_stand_again"):
            if key.endswith(suffix) and (key.startswith("M") or key.startswith("L_")):
                block = key[:-len(suffix)]
                if key.startswith("M5"):                              # the closing stand in the test avatar is one short step, not a movement block
                    continue
                out.setdefault(block, []).append(key)
                break
    return {b: ks for b, ks in out.items() if len(ks) >= 3}
SAY_CHECKING = "Movements complete. Stay in V R Chat while the recording is checked."
SAY_DONE = "Recording verified. Stop the headset video. You may now quit V R Chat."
SAY_FAILED_MID = "The recording stopped. Stop moving. This session is incomplete. Stay in V R Chat."
SAY_NOT_VERIFIED = "The recording could not be verified. This session is incomplete. Stay in V R Chat."
SAY_NOT_STARTED = "Recording did not start. Nothing was recorded."

# VRChat's own tracking-system output (2026-11-21).  The ADDRESSES are documented (github.com/vrchat-community/osc/wiki/OSCQuery: an application "will receive
# /tracking/vrsystem/head, /tracking/vrsystem/leftwrist, /tracking/vrsystem/rightwrist" "after a user accepts an additional legal notice in VRChat").  As first written (2026-11-21) this said the
# PAYLOAD was undocumented; corrected 2026-11-29: the .../pose format IS documented (TRACKING_POSE_FORMAT below).  Still not established: which space the values are in,
# whether "wrist" is the controller or an estimate, the send rate, any timestamp, and what this client build really sends.  So every such message is kept RAW and WHOLE,
# pose messages are checked against the documented format, no angle is derived, and the summary carries UNQUALIFIED until a qualification record for this client build exists.  The consent is the wearer's, in the client; this recorder enables nothing and writes no setting.
TRACKING_PREFIX = "/tracking/vrsystem"
TRACKING_DOCUMENTED = ("/tracking/vrsystem/head", "/tracking/vrsystem/leftwrist", "/tracking/vrsystem/rightwrist")
TRACKING_UNQUALIFIED = ("UNQUALIFIED for measurement: the FORMAT of the .../pose messages is documented (see TRACKING_POSE_FORMAT) and is checked per message, but it has "
                        "never been exercised against this client, and the reference space and origin, whether 'wrist' is the controller grip or an estimate, the "
                        "grip-to-hand transform, the send rate and the timing against the video are not established.  Raw values and a format check only: no angle, "
                        "offset or controller-to-hand comparison may be derived from them, and they are not an avatar bone transform")
# 2026-11-29 correction (Codex's reading of the VRChat wiki OSC page, section Tracking, retrieved that day; the Lead has not re-read the page): the read-only system poses
# /tracking/vrsystem/{head,leftwrist,rightwrist}/pose each carry six floats: position x, y, z in metres, then Euler x, y, z in degrees, Unity-style left-handed axes,
# rotations applied in Unity's order (z, then x, then y).  That is a FORMAT, documented; nothing here says what this installed client actually sends.
TRACKING_POSE_ADDRESSES = ("/tracking/vrsystem/head/pose", "/tracking/vrsystem/leftwrist/pose", "/tracking/vrsystem/rightwrist/pose")
TRACKING_POSE_FORMAT = {"source": "wiki.vrchat.com/wiki/OSC, Tracking (as read by Codex 2026-11-29: builds/_audit/2026-11-29-z5m/codex-hand-frame/osc-documentation-delta.md)",
                        "arguments": "6 floats: position x, y, z (metres), Euler x, y, z (degrees)", "axes": "Unity-style, left-handed", "euler_order": "z, then x, then y (Unity)",
                        "documented": ["argument count and types", "units", "handedness", "Euler order"],
                        "not_documented_or_not_exercised": ["what this client build sends", "origin and reference space", "controller grip or estimated wrist", "grip-to-hand transform",
                                                            "send rate", "send time (none in the message)", "alignment with the video"]}


def decode_vrsystem_pose(address, tags, args):
    """One /tracking/vrsystem/*/pose message against the documented format.  Returns {"ok": True, "position_m": [x, y, z], "euler_deg": [x, y, z], "rotation": 3x3 rows}
    or {"ok": False, "why": ...}.  A wrong address, argument count, a non-float argument, NaN or infinity is REFUSED, never repaired.  The rotation is the documented
    Euler triple as a matrix in the message's own axes (R = Ry * Rx * Rz): a format conversion, not a measurement of a hand."""
    if address not in TRACKING_POSE_ADDRESSES:
        return {"ok": False, "why": "not a documented pose address: %s" % address}
    if len(args) != 6:
        return {"ok": False, "why": "expected 6 arguments, got %d" % len(args)}
    if tags is not None and str(tags).lstrip(",") != "ffffff":
        return {"ok": False, "why": "expected type tags ffffff, got %s" % tags}
    if any(isinstance(a, bool) or not isinstance(a, float) for a in args):
        return {"ok": False, "why": "a non-float argument"}
    if any(a != a or a in (float("inf"), float("-inf")) for a in args):
        return {"ok": False, "why": "a NaN or infinite argument"}
    x, y, z = (math.radians(a) for a in args[3:])
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    rot = [[cy * cz + sy * sx * sz, -cy * sz + sy * sx * cz, sy * cx],
           [cx * sz, cx * cz, -sx],
           [-sy * cz + cy * sx * sz, sy * sz + cy * sx * cz, cy * cx]]
    return {"ok": True, "position_m": [float(a) for a in args[:3]], "euler_deg": [float(a) for a in args[3:]], "rotation": rot}


POSE_MAX_GAP_S = 2.0      # an ASSUMPTION about the client's send rate (not documented): recorded in every session and settable with --pose-max-gap


def _valid_pose_times(rows, t_from, t_to):
    times = {a: [] for a in TRACKING_POSE_ADDRESSES}; refused = {}
    for r in rows:
        if r.get("address") in times and t_from <= r["t"] <= t_to:
            d = decode_vrsystem_pose(r["address"], r.get("tags"), r["args"])
            if d["ok"]:
                times[r["address"]].append(r["t"])
            else:
                refused.setdefault(r["address"], [])
                if d["why"] not in refused[r["address"]]:
                    refused[r["address"]].append(d["why"])
    return times, refused


def pose_admission(rows, t_now, max_gap=POSE_MAX_GAP_S):
    """FRESHNESS at one moment: the head AND both wrists each have a pose in the documented format RECEIVED within `max_gap` seconds before `t_now`.  An endpoint last
    heard longer ago is missing (Codex's counterexample: head and left wrist 179 s old with a new right wrist must not admit).  Avatar parameters and malformed poses do
    not count; a missing endpoint is never a zero pose.  Times are receive times on this recorder's clock: not the client's send time."""
    times, refused = _valid_pose_times(rows, t_now - max_gap, t_now)
    missing = [a for a in TRACKING_POSE_ADDRESSES if not times[a]]
    return {"ok": not missing, "valid_messages": {a: len(v) for a, v in times.items()}, "missing": missing, "refused": refused, "window_s": [round(t_now - max_gap, 3), round(t_now, 3)], "max_gap_s": max_gap}


def pose_coverage(rows, t_from, t_to, max_gap=POSE_MAX_GAP_S):
    """COVERAGE of one held step [t_from, t_to]: for the head and each wrist, valid poses must start within `max_gap` of the hold's start, continue with no gap longer
    than `max_gap`, and reach to within `max_gap` of its end.  One burst at the start of a hold is not coverage (Codex's counterexample)."""
    times, refused = _valid_pose_times(rows, t_from, t_to)
    gaps = {}
    for a, ts in times.items():
        edges = [t_from] + sorted(ts) + [t_to]
        gaps[a] = round(max(y - x for x, y in zip(edges, edges[1:])), 3) if ts else None
    missing = [a for a in TRACKING_POSE_ADDRESSES if gaps[a] is None or gaps[a] > max_gap]
    return {"ok": not missing, "valid_messages": {a: len(v) for a, v in times.items()}, "longest_gap_s": gaps, "missing": missing, "refused": refused, "window_s": [round(t_from, 3), round(t_to, 3)], "max_gap_s": max_gap}


SAY_POSES_REQUIRED = "Head and wrist tracking data is not arriving. Nothing was recorded. Stay in V R Chat."
SAY_POSES_LOST = "Head and wrist tracking data stopped arriving. This session is incomplete. Stay in V R Chat."


def tracking_summary(rows, steps):
    """What arrived under /tracking/vrsystem, as sent: per address the message count, the type tags seen, the argument count, first and last receive time and mean rate;
    per step the count per address and the first and last RAW argument lists.  A documented address that never arrived is listed under `absent` (not sent is unknown,
    never zero).  Interprets nothing."""
    seen = {}
    for r in rows:
        s = seen.setdefault(r["address"], {"n": 0, "tags": [], "argument_counts": [], "t_first": r["t"], "t_last": r["t"]})
        s["n"] += 1; s["t_last"] = r["t"]
        if r["tags"] not in s["tags"]:
            s["tags"].append(r["tags"])
        if len(r["args"]) not in s["argument_counts"]:
            s["argument_counts"].append(len(r["args"]))
    for s in seen.values():
        span = s["t_last"] - s["t_first"]
        s["mean_rate_hz"] = round((s["n"] - 1) / span, 1) if s["n"] > 1 and span > 0 else None
    fmt = {}
    for r in rows:
        if r["address"] in TRACKING_POSE_ADDRESSES:
            f = fmt.setdefault(r["address"], {"matches_documented_format": 0, "refused": 0, "refusals": []})
            d = decode_vrsystem_pose(r["address"], r.get("tags"), r["args"])
            if d["ok"]:
                f["matches_documented_format"] += 1
            else:
                f["refused"] += 1
                if d["why"] not in f["refusals"]:
                    f["refusals"].append(d["why"])
    out = {"state": "RECEIVED" if seen else "ABSENT", "addresses": seen, "absent": [a for a in TRACKING_DOCUMENTED if a not in seen],
           "undocumented_addresses_seen": sorted(a for a in seen if a not in TRACKING_DOCUMENTED and a not in TRACKING_POSE_ADDRESSES), "qualification": TRACKING_UNQUALIFIED,
           "pose_format": TRACKING_POSE_FORMAT, "pose_format_check": fmt, "pose_addresses_absent": [a for a in TRACKING_POSE_ADDRESSES if a not in seen],
           "receive_time": "seconds since this recorder started the capture process (the same clock as the cue times); the client's own send time is not in the message",
           "steps": []}
    if not seen:
        out["why_absent_is_not_zero"] = ("nothing under %s arrived: the client sends it only after the wearer accepts its notice, and it may be sent only to applications it "
                                         "discovers; the head and wrist input for this session is UNKNOWN" % TRACKING_PREFIX)
    for i, st in enumerate(steps):
        t0 = st["t_cue_done"]
        t1 = steps[i + 1]["t_cue_start"] if i + 1 < len(steps) else float("inf")
        per = {}
        for r in rows:
            if t0 <= r["t"] < t1:
                p = per.setdefault(r["address"], {"n": 0, "first_raw": r["args"], "last_raw": r["args"]})
                p["n"] += 1; p["last_raw"] = r["args"]
        out["steps"].append({"step": st["step"], "messages": per})
    return out


def summarize(lines, steps):
    """per step: min / max / last of every watched parameter the client actually sent while that step was held; a parameter never sent is listed under `absent`"""
    seen = sorted({ln["address"][len(PREFIX):] for ln in lines if ln["address"].startswith(PREFIX)})
    out = {"parameters_seen": seen, "absent": [w for w in WATCHED if w not in seen], "steps": []}
    for i, st in enumerate(steps):
        t0 = st["t_cue_done"]
        t1 = steps[i + 1]["t_cue_start"] if i + 1 < len(steps) else float("inf")
        vals = {}
        for ln in lines:
            name = ln["address"][len(PREFIX):] if ln["address"].startswith(PREFIX) else None
            if name in WATCHED and t0 <= ln["t"] < t1 and isinstance(ln["value"], (int, float)) and not isinstance(ln["value"], bool) and math.isfinite(ln["value"]):
                v = vals.setdefault(name, {"n": 0, "min": ln["value"], "max": ln["value"], "last": ln["value"]})
                v["n"] += 1
                v["min"], v["max"], v["last"] = min(v["min"], ln["value"]), max(v["max"], ln["value"]), ln["value"]
        out["steps"].append({"step": st["step"], "t_from": round(t0, 2), "t_to": None if t1 == float("inf") else round(t1, 2), "values": vals})
    return out


def say(text, silent):
    if silent:
        try:
            import winsound
            winsound.Beep(880, 250)
        except Exception:  # noqa: BLE001 - no sound device: the cue is still printed
            pass
        return
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = 0; $s.Speak('%s')" % text.replace("'", "")],
                       timeout=30, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:  # noqa: BLE001
        pass


def file_size(path):
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def capture_input(method, window, fps):
    """ffmpeg input arguments for the window.  `gfx` = Windows Graphics Capture (ffmpeg's gfxcapture source), the method that recorded the real client on 2026-11-20;
    `gdi` = gdigrab, kept for comparison only: on that day it returned a stale desktop image for the VRChat window while its frame counter advanced."""
    if method == "gfx":
        src = "gfxcapture=" + ("window_exe=VRChat.exe:" if window == "VRChat" else "") + "window_title=^" + re.escape(window).replace(":", "\\:") + "$:max_framerate=" + str(fps)
        return ["-f", "lavfi", "-i", src, "-vf", "hwdownload,format=bgra,format=yuv420p"]
    if method == "gdi":
        return ["-f", "gdigrab", "-framerate", str(fps), "-i", "title=" + window]
    raise ValueError("unknown capture method: %r" % (method,))


def frame_signatures(path, times):
    """one small grey frame (SIG_W x SIG_H bytes) of the video file at each time in seconds; None for a time that could not be decoded"""
    out = []
    for t in times:
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.3f" % max(0.0, t), "-i", str(path), "-frames:v", "1", "-vf", "scale=%d:%d,format=gray" % (SIG_W, SIG_H), "-f", "rawvideo", "-"],
                               capture_output=True, timeout=120, check=False)
            out.append(r.stdout if r.returncode == 0 and len(r.stdout) == SIG_W * SIG_H else None)
        except Exception:  # noqa: BLE001
            out.append(None)
    return out


def image_change(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / float(len(a))


def image_spread(a):
    m = sum(a) / float(len(a))
    return (sum((x - m) ** 2 for x in a) / float(len(a))) ** 0.5


def content_check(sigs):
    """Is this a LIVE picture?  An advancing frame counter does not say so: on 2026-11-20 a capture of the VRChat window recorded 201 s of one stale desktop image and
    read back as a good file.  Live = every sample decoded, none blank, and the image CHANGES between samples (a worn headset never holds a pixel-identical view).
    This says the picture is moving; it cannot say the picture is the avatar: that takes a person or the Lead looking at the preflight image."""
    problems = []
    if len(sigs) < 2 or any(x is None for x in sigs):
        return {"ok": False, "problems": ["%d of %d image samples could not be decoded" % (len([x for x in sigs if x is None]) or len(sigs) < 2, max(len(sigs), 2))], "max_change": None, "min_spread": None}
    spread = min(image_spread(x) for x in sigs)
    change = max(image_change(sigs[i], sigs[j]) for i in range(len(sigs)) for j in range(i + 1, len(sigs)))
    if spread < MIN_IMAGE_SPREAD:
        problems.append("a sampled frame is blank (grey-level spread %.2f, under %.1f)" % (spread, MIN_IMAGE_SPREAD))
    if change < MIN_IMAGE_CHANGE:
        problems.append("the image does not change between samples (largest change %.3f, under %.1f): a frozen or stale capture, or the headset is not being worn" % (change, MIN_IMAGE_CHANGE))
    return {"ok": not problems, "problems": problems, "max_change": round(change, 3), "min_spread": round(spread, 2)}


RECEIPT_SCHEMA = "af-limb-tracking-preflight/1"
RECEIPT_NAME = "preflight-receipt.json"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _same_dir(a, b):
    return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


def preflight(folder, method, window, fps, stem="preflight"):
    """Record PREFLIGHT_SECONDS of the window with the session's own capture method into `folder`, keep its last frame as <stem>.jpg, and check the image is live.
    NOTHING IS EVER REPLACED: a folder that already holds this capture is refused (Codex review of 518dfe1f, R1: the session re-ran the preflight over the image a person
    had just looked at and then recorded the replacement as the image they had confirmed)."""
    folder = Path(folder)
    clip, jpg = folder / (stem + ".mp4"), folder / (stem + ".jpg")
    if clip.exists() or jpg.exists():
        return {"ok": False, "method": method, "problems": ["%s already holds a %s capture: a capture is never replaced" % (folder, stem)], "image": None, "image_sha256": None, "clip": None, "clip_sha256": None}
    folder.mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run(["ffmpeg", "-n", "-loglevel", "error"] + capture_input(method, window, fps) + ["-t", str(PREFLIGHT_SECONDS), "-pix_fmt", "yuv420p", "-preset", "veryfast", str(clip)],
                           capture_output=True, text=True, timeout=60, check=False)
        why = None if r.returncode == 0 and file_size(clip) > 0 else "ffmpeg exit %s: %s" % (r.returncode, (r.stderr or "").strip()[:240])
    except Exception as exc:  # noqa: BLE001
        why = "%s: %s" % (type(exc).__name__, str(exc)[:200])
    if why:
        return {"ok": False, "method": method, "problems": ["the %s capture did not run (%s)" % (stem, why)], "image": None, "image_sha256": None, "clip": None, "clip_sha256": None}
    check = content_check(frame_signatures(clip, (0.2, PREFLIGHT_SECONDS / 2.0, PREFLIGHT_SECONDS - 0.4)))
    subprocess.run(["ffmpeg", "-n", "-v", "error", "-ss", "%.2f" % (PREFLIGHT_SECONDS - 0.4), "-i", str(clip), "-frames:v", "1", "-q:v", "3", str(jpg)], capture_output=True, timeout=60, check=False)
    sha = _sha(jpg) if jpg.is_file() else None
    if sha is None:
        check = dict(check, ok=False, problems=check["problems"] + ["no %s image could be written" % stem])
    return dict(check, method=method, image=str(jpg) if sha else None, image_sha256=sha, clip=str(clip), clip_sha256=_sha(clip) if clip.is_file() else None)


def write_receipt(session_dir, folder, pre, *, candidate, window, method, fps, now=None):
    """The identity of ONE preflight capture: which session folder, candidate, window and capture method it was taken for, and the exact bytes of the image to be looked at.
    Written once, beside the image, in a folder of its own.  It records a capture, not a review: nobody has looked yet."""
    doc = {"schema": RECEIPT_SCHEMA, "preflight_id": Path(folder).name, "session_dir": os.path.abspath(str(session_dir)), "candidate_id": candidate, "window": window, "capture_method": method, "fps": fps,
           "captured_epoch": round(now if now is not None else time.time(), 3), "captured_utc": datetime.now(timezone.utc).isoformat(),
           "image": os.path.abspath(pre["image"]), "image_sha256": pre["image_sha256"], "clip_sha256": pre.get("clip_sha256"),
           "live": {k: pre.get(k) for k in ("ok", "problems", "max_change", "min_spread")}, "reviewed": False,
           "next": "LOOK at the image. If it shows this avatar in the client, start the session with --content-confirmed <this file> --content-sha256 <image_sha256 above> --content-by <who looked>"}
    f = Path(folder) / RECEIPT_NAME
    with open(f, "x", encoding="utf-8") as fh:                     # "x": an existing receipt is never rewritten
        fh.write(json.dumps(doc, indent=1))
    return str(f), doc


def confirmation(receipt_path, image_sha256, by, *, session_dir, candidate, window, method, now=None):
    """The operator's statement that they LOOKED at one preflight image and saw the avatar, accepted only for the capture it was made about:
    the receipt must be this recorder's, written for THIS session folder, candidate, window and capture method; the image it names must still hold exactly the bytes the
    receipt recorded AND the bytes the reviewer says they looked at; the capture must be recent; its own live check must have passed; and a reviewer must be named.
    A changed, replaced, foreign, stale or unnamed confirmation is refused.  The receipt and the image are only read here, never written."""
    def no(why):
        return {"ok": False, "why": why}
    if not receipt_path or not image_sha256 or not by:
        return no("nobody has looked at what is being captured: --content-confirmed <preflight-receipt.json>, --content-sha256 <the image's sha256> and --content-by <who looked> are all required")
    f = Path(receipt_path)
    if not f.is_file():
        return no("the preflight receipt does not exist: %s" % f)
    try:
        raw = f.read_bytes()
        rec = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return no("%s is not a preflight receipt of this recorder (%s); an image file is not a confirmation, the receipt written by --preflight-only is" % (f.name, type(exc).__name__))
    if not isinstance(rec, dict) or rec.get("schema") != RECEIPT_SCHEMA:
        return no("%s is not a preflight receipt of this recorder (schema %r)" % (f.name, rec.get("schema") if isinstance(rec, dict) else None))
    if not _same_dir(rec.get("session_dir") or "", session_dir):
        return no("the receipt belongs to another session folder (%s), not this one (%s)" % (rec.get("session_dir"), os.path.abspath(str(session_dir))))
    for key, want, words in (("candidate_id", candidate, "candidate"), ("window", window, "window"), ("capture_method", method, "capture method")):
        if rec.get(key) != want:
            return no("the receipt was captured for another %s (%r), not this session's (%r)" % (words, rec.get(key), want))
    if not (rec.get("live") or {}).get("ok"):
        return no("the confirmed preflight did not pass its own live-picture check")
    img = Path(str(rec.get("image") or ""))
    if not _same_dir(img.parent, f.parent):
        return no("the receipt names an image outside its own folder")
    if not img.is_file():
        return no("the image the receipt names no longer exists: %s" % img)
    now_sha = _sha(img)
    if now_sha != rec.get("image_sha256"):
        return no("the image has CHANGED since its receipt was written (%s then, %s now): what was looked at is not what is there" % (str(rec.get("image_sha256"))[:12], now_sha[:12]))
    if str(image_sha256).strip().lower() != now_sha:
        return no("the reviewer's --content-sha256 (%s) is not this preflight image (%s): the review is of other bytes" % (str(image_sha256)[:12], now_sha[:12]))
    age = (now if now is not None else time.time()) - float(rec.get("captured_epoch") or 0.0)
    if age > CONFIRM_MAX_AGE or age < -60.0:
        return no("the confirmed preflight was captured %.0f s ago (limit %.0f): take and look at a fresh one" % (age, CONFIRM_MAX_AGE))
    return {"ok": True, "receipt": str(f), "receipt_sha256": hashlib.sha256(raw).hexdigest(), "preflight_id": rec.get("preflight_id"), "image": str(img), "image_sha256": now_sha, "by": by,
            "age_s": round(age, 1), "bound_to": {"session_dir": rec.get("session_dir"), "candidate_id": candidate, "window": window, "capture_method": method},
            "means": "the named reviewer states they looked at exactly these bytes and saw the avatar in the client; it is not a judgement of the avatar, and it says nothing about any later capture"}


def capture_progress(path):
    """frames ffmpeg says it has captured so far (the last `frame=` line of its -progress file); 0 when it has reported none.  This, not the size of the output file, is the
    liveness signal: the encoder buffers, so the file can sit at a few bytes for seconds while frames are being captured (seen on this machine, 2026-11-20)."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    i = text.rfind("frame=")
    if i < 0:
        return 0
    try:
        return int(text[i + 6:].split()[0])
    except (ValueError, IndexError):
        return 0


def video_anchor(path):
    """(video seconds the encoder had written, wall-clock time that report was written) from the LAST COMPLETE block of ffmpeg's -progress file, or None.
    `out_time_us` is the presentation time of the newest frame written to the file; the block ends with its `progress=` line, and the file's modification time is when
    that block was written.  A block caught mid-write, a missing file or `N/A` gives None: there is then no anchor, and nothing is invented."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        wrote = Path(path).stat().st_mtime
    except OSError:
        return None
    end = text.rfind("progress=")
    if end < 0:
        return None
    i = text.rfind("out_time_us=", 0, end)
    if i < 0:
        return None
    try:
        us = int(text[i + 12:].split()[0])
    except (ValueError, IndexError):
        return None
    if us < 0:
        return None
    return us / 1e6, wrote


def video_bracket(t_capture, progress):
    """Where THIS instant lies on the video's own clock, as a BRACKET, never one number (reviews of 706af655 and of the first bracket: adding the time since the capture
    process started is arithmetic, not synchronisation; and extrapolating the encoder's last report at wall rate is an assumption that a stall or clock step breaks).
      not_before_s  the presentation time of the newest frame the encoder had already WRITTEN, read BEFORE the wall clock is read.  A written frame was captured earlier,
                    so this instant is at or after it on the video clock.  Nothing is added to it.
      not_after_s   wall time since just BEFORE the capture process was started, read AFTER the report.  The video cannot have begun before its process.
    The truth is between the two.  width_s is the uncertainty measured in this session (start-up delay + encoder hold-back + report period).  `valid` is False, with the
    reason, when there is no report or when the report holds more video than the process has existed: such a bracket locates nothing."""
    anchor = video_anchor(progress)                                               # order matters: the lower bound is read first, the upper bound after
    now = time.time()
    out = {"not_before_s": None, "not_after_s": round(now - t_capture, 3), "width_s": None, "valid": False, "why_invalid": None}
    if anchor is None:
        out["why_invalid"] = "no complete encoder report yet: only the upper bound exists"
        return out
    v, wrote = anchor
    out.update(not_before_s=round(v, 3), width_s=round(out["not_after_s"] - v, 3), report_age_s=round(now - wrote, 3))
    if v > out["not_after_s"] + CLOCK_TOLERANCE:
        out["why_invalid"] = "the encoder reports %.3f s of video in a process %.3f s old: the two clocks disagree; neither bound is trusted" % (v, out["not_after_s"])
    elif now - wrote < -CLOCK_TOLERANCE:
        out["why_invalid"] = "the encoder's report is dated after now: a clock fault, not an anchor"
    else:
        out["valid"] = True
    return out


def hold_window(b_from, b_to):
    """[start, end] on the video clock in which every frame is inside the hold whichever way each bracket errs, or None with the reason.  Refused unless BOTH brackets
    are valid (review: an inconsistent bracket still advertised a window)."""
    for name, b in (("start", b_from), ("end", b_to)):
        if not b.get("valid"):
            return None, "the %s of the hold is not located: %s" % (name, b.get("why_invalid"))
    a, z = b_from["not_after_s"], b_to["not_before_s"]
    if z <= a:
        return None, "the brackets overlap (uncertainty %.3f s and %.3f s against a hold this short): the hold cannot be located from this record" % (b_from["width_s"], b_to["width_s"])
    return [a, z], None


def probe_video(path):
    """Read the finished file back with ffprobe: {"readable": bool, "duration_s": float | None, "video_packets": int | None, "why": str | None}.  Unreadable is never readable."""
    out = {"readable": False, "duration_s": None, "video_packets": None, "why": None}
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=codec_type,nb_read_packets:format=duration", "-of", "json", str(path)],
                           capture_output=True, text=True, timeout=120, check=False)
    except Exception as exc:  # noqa: BLE001
        out["why"] = "ffprobe could not be run (%s: %s)" % (type(exc).__name__, str(exc)[:160])
        return out
    if r.returncode != 0:
        out["why"] = "ffprobe exit %s: %s" % (r.returncode, (r.stderr or "").strip()[:200])
        return out
    try:
        doc = json.loads(r.stdout)
        stream = (doc.get("streams") or [{}])[0]
        out["duration_s"] = float((doc.get("format") or {}).get("duration"))
        out["video_packets"] = int(stream.get("nb_read_packets"))
        is_video = stream.get("codec_type") == "video"
    except (ValueError, TypeError, IndexError) as exc:
        out["why"] = "ffprobe output could not be read (%s)" % type(exc).__name__
        return out
    if not is_video or out["video_packets"] <= 0 or out["duration_s"] <= 0:
        out["why"] = "no decodable video stream (packets %s, duration %s)" % (out["video_packets"], out["duration_s"])
        return out
    out["readable"] = True
    return out


def verify_recording(path, ffmpeg_rc, need_seconds, fps):
    """the finished capture is a success only if ffmpeg exited cleanly AND the file reads back AND it is long enough to contain the last movement step"""
    v = probe_video(path)
    problems = []
    if ffmpeg_rc != 0:
        problems.append("ffmpeg exited with %s" % ffmpeg_rc)
    if not v["readable"]:
        problems.append("the file does not read back: %s" % v["why"])
    else:
        if v["duration_s"] + COVER_TOLERANCE < need_seconds:
            problems.append("the video is %.1f s long but the last movement step ended at %.1f s" % (v["duration_s"], need_seconds))
        if v["video_packets"] < 0.5 * fps * max(0.0, need_seconds - COVER_TOLERANCE):
            problems.append("the video holds %d frames, fewer than half of what %.1f s at %d fps needs" % (v["video_packets"], need_seconds, fps))
    return {"ok": not problems, "problems": problems, "duration_s": v["duration_s"], "video_packets": v["video_packets"], "needed_s": round(need_seconds, 1)}


class Capture:
    """the running ffmpeg and the growth of its file"""

    def __init__(self, proc, progress):
        self.proc, self.progress = proc, progress
        self.frames = capture_progress(progress)
        self.grew_at = time.time()
        self.failure = None

    def alive(self):
        if self.failure:
            return False
        rc = self.proc.poll()
        if rc is not None:
            self.failure = "ffmpeg exited during the sequence (exit %s)" % rc
            return False
        frames, now = capture_progress(self.progress), time.time()
        if frames > self.frames:
            self.frames, self.grew_at = frames, now
        elif now - self.grew_at > STALL_SECONDS:
            self.failure = "the capture stopped growing: no new frame for more than %.0f s (%d frames)" % (STALL_SECONDS, frames)
            return False
        return True

    def stop(self):
        """ask ffmpeg to finish its file; -> its exit code (None if it had to be killed)"""
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"q"); self.proc.stdin.flush()
                self.proc.wait(timeout=20)
            except Exception:  # noqa: BLE001
                self.proc.kill()
                return None
        return self.proc.poll()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--candidate", required=True); ap.add_argument("--wait", type=float, default=180.0); ap.add_argument("--hold", type=float, default=6.0)
    ap.add_argument("--port", type=int, default=9001); ap.add_argument("--fps", type=int, default=20); ap.add_argument("--silent", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the cue plan and its length; record nothing")
    ap.add_argument("--plan", default="limbs", choices=PLANS, help="limbs = the wrist positions and the crouch from front and side (default); measurement = stand, crouch, stand as the client is set, "
                    "with Avatar Measurement switched by the wearer, and in a stock avatar (plan_measurement)")
    ap.add_argument("--require-wrist-poses", action="store_true", help="a WRIST session: additionally refuse before anything is recorded or cued unless the head and BOTH wrists each "
                    "send a pose in the documented format (avatar parameters do not count), and stop, keeping the partial, as soon as a held step ends without all three. "
                    "The client sends them only after the wearer accepts its notice (Settings > Tracking & IK); delivery to this port is the client's own OSC output "
                    "(launch option --osc=9000:127.0.0.1:9001 states the default explicitly). This tool enables nothing and discovers nothing")
    ap.add_argument("--pose-max-gap", type=float, default=POSE_MAX_GAP_S, help="seconds: the longest silence allowed from the head or either wrist at admission and inside a held step "
                    "(an assumption about the client's send rate; recorded in the session)")
    ap.add_argument("--require-osc", action="store_true", help="a MEASUREMENT session: refuse before anything is recorded or cued unless a watched avatar parameter is received and parsed; stop, keep "
                    "the partial and report the session incomplete as soon as a movement block ends with none; never say the session is verified without them")
    ap.add_argument("--more-follows", action="store_true", help="another recording follows this one in the same wear: on success the wearer is told to stay and keep the headset video running, "
                    "not that they may quit")
    ap.add_argument("--window", default="VRChat", help="title of the window to record (the default is the client; another title is only for the recorder's own self-test)")
    ap.add_argument("--capture", default="gfx", choices=("gfx", "gdi"), help="gfx = Windows Graphics Capture (default; the method that recorded the real client); gdi = gdigrab (returned a stale image on 2026-11-20)")
    ap.add_argument("--preflight-only", action="store_true", help="capture a few seconds, check the image is live, write preflight.jpg and stop: nothing is cued. LOOK at the image, then run the session with --content-confirmed")
    ap.add_argument("--content-confirmed", help="the preflight-receipt.json written by --preflight-only for THIS output folder, candidate, window and capture method")
    ap.add_argument("--content-sha256", help="sha256 of the preflight image that was looked at (printed by --preflight-only); the review is of those bytes and no others")
    ap.add_argument("--content-by", help="who looked at that image")
    a = ap.parse_args(argv)
    steps_plan = plan(a.hold) if a.plan == "limbs" else plan_measurement()
    if a.dry_run:
        print(json.dumps({"steps": [{"step": k, "cue": w, "hold_s": s} for k, w, s in steps_plan], "held_seconds": sum(s for _, _, s in steps_plan)}, indent=1))
        return 0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    session = {"schema": "af-limb-tracking-session/5", "candidate_id": a.candidate, "window": a.window, "started_utc": datetime.now(timezone.utc).isoformat(), "result": None, "complete": False, "video": None, "osc": None,
               "steps_planned": len(steps_plan),
               "limits": ["the client's /tracking/vrsystem output is kept raw when it is sent and is UNQUALIFIED (see tracking_input): the wearer's stated hand position remains "
                          "the only wrist reference and no angle may be derived from this recording",
                          "a parameter the client did not send is absent, never zero", "a recorded session is not a judgement of the wrists, the crouch or the avatar"]}
    lines, steps, tracking = [], [], []

    def finish(result, code):
        session["result"] = result
        session["complete"] = result in ("RECORDED", "RECORDED_VIDEO_ONLY")
        if "content" not in session:
            session["content"] = None
        session["ended_utc"] = datetime.now(timezone.utc).isoformat()
        if steps:
            session["steps"] = steps
            session["steps_completed"] = len([s for s in steps if s.get("held")])
            session["osc_summary"] = summarize(lines, steps)
            session["tracking_input"] = tracking_summary(tracking, steps)
            with open(out / "tracking.jsonl", "w", encoding="utf-8") as fh:
                for ln in tracking:
                    fh.write(json.dumps(ln) + "\n")
            with open(out / "osc.jsonl", "w", encoding="utf-8") as fh:
                for ln in lines:
                    fh.write(json.dumps(ln) + "\n")
        if session["osc"] and session["osc"].get("state") != "PORT_UNAVAILABLE" and steps:
            session["osc"]["packets_recorded"] = len(lines)
            session["osc"]["state"] = "RECEIVING" if lines else "OSC_NOT_RECEIVED"      # what happened during the sequence, not only in the wait before it
        (out / "session.json").write_text(json.dumps(session, indent=1), encoding="utf-8")
        print(json.dumps({k: session.get(k) for k in ("result", "complete", "video", "content", "osc", "candidate_id", "steps_planned", "steps_completed")}, indent=1))
        return code

    # -- 0. WHAT is being captured.  Frames advancing is not it (2026-11-20: 201 s of a stale desktop read back as a good recording).  Two SEPARATE facts are needed before a cue:
    #       (a) somebody LOOKED at one preflight image and saw the avatar: an immutable capture with its own receipt, bound to this session folder, candidate, window and
    #           capture method and to the exact bytes looked at;  (b) the picture is live right now: a NEW capture in its own folder, which nobody has looked at and which
    #           inherits no review (Codex review of 518dfe1f, R1).
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    session["capture_method"] = a.capture
    session["content"] = {"reviewed_preflight": None, "liveness_at_start": None, "recorded": None,
                          "limit": "the reviewed preflight says a person saw the avatar in THAT image; the live checks say the picture moves; nothing here looks at the picture between "
                                   "the review and the first cue, or during every cue"}
    if a.preflight_only:
        folder = out / "preflight" / stamp
        pre = preflight(folder, a.capture, a.window, a.fps)
        doc = {"schema": session["schema"], "mode": "PREFLIGHT_ONLY", "candidate_id": a.candidate, "result": "PREFLIGHT_ONLY" if pre["ok"] else "VIDEO_CONTENT_NOT_VERIFIED", "preflight": pre, "receipt": None,
               "why": "nothing was cued or recorded"}
        if pre["ok"]:
            doc["receipt"], rec = write_receipt(out, folder, pre, candidate=a.candidate, window=a.window, method=a.capture, fps=a.fps)
            doc["look_at"], doc["image_sha256"], doc["next"] = rec["image"], rec["image_sha256"], rec["next"]
        print(json.dumps(doc, indent=1))                             # a preflight never writes session.json: it is not a session
        return 0 if pre["ok"] else 1
    conf = confirmation(a.content_confirmed, a.content_sha256, a.content_by, session_dir=out, candidate=a.candidate, window=a.window, method=a.capture)
    session["content"]["reviewed_preflight"] = conf
    if not conf["ok"]:
        session["video"] = {"state": "VIDEO_CONTENT_NOT_CONFIRMED", "why": conf["why"]}
        say(SAY_NOT_STARTED, a.silent)
        return finish("VIDEO_CONTENT_NOT_CONFIRMED", 1)
    live = preflight(out / "liveness" / stamp, a.capture, a.window, a.fps, stem="liveness")
    session["content"]["liveness_at_start"] = dict(live, reviewed=False, note="a new capture taken by this session to check the picture moves; nobody has looked at it and it carries no review")
    if not live["ok"]:
        session["video"] = {"state": "VIDEO_CONTENT_NOT_VERIFIED", "why": "; ".join(live["problems"])}
        say(SAY_NOT_STARTED, a.silent)
        return finish("VIDEO_CONTENT_NOT_VERIFIED", 1)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", a.port))
    except OSError as exc:
        session["osc"] = {"state": "PORT_UNAVAILABLE", "why": str(exc)}
        sock = None
    # -- preflight: the avatar is loaded and the client is sending (or the wait runs out and the session goes on with video only)
    if sock is not None:
        sock.settimeout(0.5)
        got = False
        say("Listening for V R Chat.", a.silent)
        t_wait = time.time()
        relevant, unreadable, other, invalid = False, 0, 0, 0
        pre_tracking = []
        while time.time() - t_wait < a.wait and not ((relevant if a.require_osc else got) and (not a.require_wrist_poses or pose_admission(pre_tracking, time.time() - t_wait, a.pose_max_gap)["ok"])):
            try:
                data = sock.recvfrom(65536)[0]
            except socket.timeout:
                continue
            try:
                msgs = parse_messages(data)
            except Exception:  # noqa: BLE001 - a packet this parser cannot read shows something arrived on the port, and nothing more
                got, unreadable = True, unreadable + 1
                continue
            got = got or bool(msgs)
            pre_tracking += [{"t": round(time.time() - t_wait, 3), "address": addr, "tags": tags, "args": args} for addr, tags, args in msgs if addr.startswith(TRACKING_PREFIX)]
            hit = measured([{"address": addr, "value": v} for addr, _tags, args in msgs for v in args])
            relevant = relevant or bool(hit)
            invalid += len([1 for addr, _tags, args in msgs if addr.startswith(PREFIX) and addr[len(PREFIX):] in WATCHED and not any(valid_value(v) for v in args)])
            other += len(msgs) - len({ln["address"] for ln in hit})
        session["osc"] = {"state": "RECEIVING" if got else "OSC_NOT_RECEIVED", "waited_s": round(time.time() - t_wait, 1), "measurement_output_seen": relevant,
                          "unreadable_datagrams_in_wait": unreadable, "other_messages_in_wait": other, "watched_parameters_with_invalid_values_in_wait": invalid,
                          "why": None if got else "no OSC packet in the wait: OSC is not enabled in the client (Action Menu > Options > OSC > Enabled), or the client is not running"}
        if a.require_wrist_poses:
            session["osc"]["wrist_pose_admission"] = pose_admission(pre_tracking, time.time() - t_wait, a.pose_max_gap)     # fresh at the END of the wait, not 'at some point'
            session["osc"]["wrist_pose_admission"]["limit"] = ("receive times on this recorder's clock; a packet buffered while the recorder was speaking is stamped when read, "
                                                               "so this shows arrival, not when the client sent it; max_gap_s is an assumption about the send rate")
    session["plan"] = a.plan
    session["osc_required"] = bool(a.require_osc)
    session["more_follows"] = bool(a.more_follows)
    if a.require_osc and not (session["osc"] or {}).get("measurement_output_seen"):
        # a measurement session exists to read what the client reports; without that nothing is cued and no video is started (three earlier wears recorded no number).
        # Something arriving on the port is not that: only a watched avatar parameter, parsed, is (review R1 at 698322e2).
        if session["osc"]:
            session["osc"]["why"] = session["osc"].get("why") or ("datagrams arrived (%d unreadable, %d other messages, %d watched parameters with a value that is not a boolean or a finite number) but none was a valid watched avatar parameter: this is not the client's measurement output"
                                                                  % (session["osc"].get("unreadable_datagrams_in_wait", 0), session["osc"].get("other_messages_in_wait", 0), session["osc"].get("watched_parameters_with_invalid_values_in_wait", 0)))
        say(SAY_OSC_REQUIRED, a.silent)
        return finish("OSC_REQUIRED_NOT_RECEIVED", 1)
    session["wrist_poses_required"] = bool(a.require_wrist_poses)
    if a.require_wrist_poses and not ((session["osc"] or {}).get("wrist_pose_admission") or {}).get("ok"):
        # avatar parameters arriving is not controller data (Codex's admission review, 2026-11-29): nothing is cued and no video is started
        adm = (session["osc"] or {}).get("wrist_pose_admission") or {"missing": list(TRACKING_POSE_ADDRESSES), "refused": {}}
        if session["osc"]:
            session["osc"]["why"] = session["osc"].get("why") or ("no valid pose arrived from: %s%s" % (", ".join(adm["missing"]), ("; refused: %s" % json.dumps(adm["refused"])) if adm.get("refused") else ""))
        say(SAY_POSES_REQUIRED, a.silent)
        return finish("WRIST_POSES_REQUIRED_NOT_RECEIVED", 1)
    # -- 1. the video must actually start: alive, and GROWING between two samples
    video, progress = out / "vrchat.mp4", out / "ffmpeg-progress.txt"
    progress.unlink(missing_ok=True)
    t_capture = time.time()                                                      # BEFORE the process exists: no frame can be earlier than this
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error"] + capture_input(a.capture, a.window, a.fps) + ["-pix_fmt", "yuv420p", "-preset", "veryfast", "-tune", "zerolatency", "-g", str(a.fps), "-movflags", "+frag_keyframe+empty_moov", "-progress", str(progress), str(video)],      # a keyframe (and so a flushed fragment) every second: the file's growth is the liveness signal
                          stdin=subprocess.PIPE, stderr=open(out / "ffmpeg.log", "w"))
    time.sleep(START_SAMPLES[0])
    size1 = capture_progress(progress)
    time.sleep(START_SAMPLES[1])
    size2 = capture_progress(progress)
    if ff.poll() is not None or size1 <= 0 or size2 <= size1:
        session["video"] = {"state": "VIDEO_NOT_STARTED", "ffmpeg_rc": ff.poll(), "frames_first_sample": size1, "frames_second_sample": size2,
                            "why": "the window is not being captured (ffmpeg not running, or its frame count not growing; is VRChat running with a window titled 'VRChat'?); see ffmpeg.log"}
        if ff.poll() is None:
            ff.kill()
        say(SAY_NOT_STARTED, a.silent)
        return finish("VIDEO_NOT_STARTED", 1)
    session["video"] = {"state": "RECORDING", "path": str(video), "frames_first_sample": size1, "frames_second_sample": size2}
    cap = Capture(ff, progress)
    t0 = time.time()
    # Review of the z4q recording (2026-11-22): cue times count from t0, which starts AFTER the capture-start samples, and nothing recorded that; frames were then
    # read at cue seconds as if they were video seconds, about 3.6 s early.  The mapping is now part of every session.
    lead = round(t0 - t_capture, 3)
    session["clock"] = {"cue_times_count_from": "t0: the moment the capture was confirmed running, after the start-up samples",
                        "capture_process_started_before_t0_s": lead,
                        "at_t0": video_bracket(t_capture, progress),
                        "synchronisation": "NOT ESTABLISHED TO THE FRAME.  Each step carries a bracket on the video clock (video_from / video_to), not an instant.",
                        "how_to_read": "not_before_s = presentation time of the newest frame the encoder had already written (a lower bound; nothing is added to it). "
                                       "not_after_s = wall time since just before the capture process started (an upper bound). The instant lies between them; width_s is "
                                       "that uncertainty as measured in this session. video_window_inside_hold_s, when present, is the part of the video that is inside the "
                                       "hold on either bound; when it is null, video_window_refused says why and the hold is NOT located by this record.",
                        "not_measured": "the delay between a frame being captured and its being written; the delay between a spoken cue and the wearer moving",
                        "wall_clock_utc_at_t0": datetime.now(timezone.utc).isoformat()}

    def drain(until):
        """collect OSC until `until`; False as soon as the capture is seen to have stopped"""
        while time.time() < until:
            if not cap.alive():
                return False
            if sock is None:
                time.sleep(min(0.2, max(0.0, until - time.time())))
                continue
            try:
                data = sock.recvfrom(65536)[0]
            except socket.timeout:
                continue
            try:
                now = round(time.time() - t0, 3)
                for addr, tags, args in parse_messages(data):
                    if addr.startswith(TRACKING_PREFIX):
                        tracking.append({"t": now, "address": addr, "tags": tags, "args": args})       # whole and raw; never flattened into parameter values
                    else:
                        for val in args:
                            lines.append({"t": now, "address": addr, "value": val})
            except Exception:  # noqa: BLE001
                pass
        return cap.alive()

    if sock is not None:
        sock.settimeout(0.1)
    # -- 2. the sequence: no movement cue is spoken once the capture has stopped
    blocks = movement_blocks(steps_plan) if a.require_osc else {}
    last_of = {ks[-1]: b for b, ks in blocks.items()}
    block_start, coverage, lost = {}, {}, None
    pose_lost = None
    for key, words, hold in steps_plan:
        if not cap.alive():
            break
        for b, ks in blocks.items():
            if key == ks[0]:
                block_start[b] = time.time() - t0
        ts = time.time() - t0
        print("[%6.1f] %s: %s" % (ts, key, words), flush=True)
        say(words, a.silent)
        st = {"step": key, "cue": words, "t_cue_start": round(ts, 2), "t_cue_done": round(time.time() - t0, 2), "hold_s": hold, "held": False}
        st["video_from"] = video_bracket(t_capture, progress)                    # a bracket on the video clock, not an instant (see session.clock)
        steps.append(st)
        if not drain(time.time() + hold):
            break
        st["held"] = True
        st["t_hold_end"] = round(time.time() - t0, 2)
        st["video_to"] = video_bracket(t_capture, progress)
        st["video_window_inside_hold_s"], st["video_window_refused"] = hold_window(st["video_from"], st["video_to"])
        if a.require_wrist_poses:
            st["wrist_pose_admission"] = pose_coverage(tracking, st["t_cue_done"], st["t_hold_end"], a.pose_max_gap)      # the HOLD itself, from the end of the cue to the end of the hold, with no long gap
            if not st["wrist_pose_admission"]["ok"]:
                pose_lost = key
                break
        if key in last_of:
            # review R2 at 698322e2: the stream was only checked before recording.  A movement block that ends with no measurement shows the output is not arriving;
            # the rest of the sequence would measure nothing, so it stops here and the partial is kept.
            b = last_of[key]
            coverage[b] = len([ln for ln in measured(lines) if ln["t"] >= block_start[b]])
            if coverage[b] == 0:
                lost = b
                break
    if a.require_osc:
        session["measurement"] = {"state": "LOST" if lost else ("RECEIVED" if len(coverage) == len(blocks) else "INCOMPLETE"), "messages_per_movement_block": coverage,
                                  "blocks_required": sorted(blocks), "lost_in": lost, "note": "counts are watched avatar parameters received and parsed while the wearer moved; "
                                  "which parameters arrived, per step, is in osc_summary; a parameter the client did not send is absent, never zero"}
    if a.require_wrist_poses:
        session["wrist_pose_measurement"] = {"state": "LOST" if pose_lost else ("RECEIVED" if steps and all((s_.get("wrist_pose_admission") or {}).get("ok") for s_ in steps) and len(steps) == len(steps_plan) else "INCOMPLETE"),
                                             "lost_in_step": pose_lost, "note": "arrival of documented-format poses from the head and both wrists inside each held step; says nothing about what the poses mean"}
    if pose_lost and not cap.failure:
        rc = cap.stop()
        session["video"].update({"state": "STOPPED_WRIST_POSES_LOST", "ffmpeg_rc": rc, "bytes": file_size(video), "seconds": round(time.time() - t0, 1),
                                 "partial": "kept: the file and the OSC lines up to this point are in this folder; they are not a complete session"})
        say(SAY_POSES_LOST, a.silent)
        return finish("WRIST_POSES_NOT_RECEIVED", 1)
    if lost and not cap.failure:
        rc = cap.stop()
        session["video"].update({"state": "STOPPED_MEASUREMENT_LOST", "ffmpeg_rc": rc, "bytes": file_size(video), "seconds": round(time.time() - t0, 1),
                                 "partial": "kept: the file and the OSC lines up to this point are in this folder; they are not a complete session"})
        say(SAY_MEASUREMENT_LOST, a.silent)
        return finish("MEASUREMENT_NOT_RECEIVED", 1)
    if cap.failure:
        rc = cap.stop()
        session["video"].update({"state": "CAPTURE_FAILED_DURING_SEQUENCE", "why": cap.failure, "ffmpeg_rc": rc, "bytes": file_size(video), "seconds_until_failure": round(time.time() - t0, 1),
                                 "partial": "kept: the file and the OSC lines up to the failure are in this folder; they are not a complete session"})
        say(SAY_FAILED_MID, a.silent)
        return finish("CAPTURE_FAILED_DURING_SEQUENCE", 1)
    # -- 3. stop the capture ourselves and read it back BEFORE the wearer is told anything is finished
    need = steps[-1]["t_hold_end"] + (START_SAMPLES[0] + START_SAMPLES[1])          # the capture began that long before the first cue
    say(SAY_CHECKING, a.silent)
    rc = cap.stop()
    check = verify_recording(video, rc, need, a.fps)
    session["video"].update({"ffmpeg_rc": rc, "bytes": file_size(video), "seconds": round(time.time() - t0, 1), "read_back": check})
    if check["ok"]:                                                              # the finished file must also hold a picture that moved: start, middle and end of the sequence
        d = check.get("duration_s") or need
        live = content_check(frame_signatures(video, (min(5.0, d * 0.1), d * 0.5, max(0.0, d - 5.0))))
        session["content"]["recorded"] = live
        if not live["ok"]:
            check = dict(check, ok=False, problems=check["problems"] + ["recorded image: " + x for x in live["problems"]])
            session["video"]["read_back"] = check
    if not check["ok"]:
        session["video"]["state"] = "RECORDING_NOT_VERIFIED"
        session["video"]["why"] = "; ".join(check["problems"])
        say(SAY_NOT_VERIFIED, a.silent)
        return finish("RECORDING_NOT_VERIFIED", 1)
    session["video"]["state"] = "RECORDED_AND_READ_BACK"
    if a.require_osc and (session.get("measurement") or {}).get("state") != "RECEIVED":
        say(SAY_MEASUREMENT_LOST, a.silent)                                      # every movement block must have been measured before anything is called verified
        return finish("MEASUREMENT_NOT_RECEIVED", 1)
    if a.require_wrist_poses and (session.get("wrist_pose_measurement") or {}).get("state") != "RECEIVED":
        say(SAY_POSES_LOST, a.silent)
        return finish("WRIST_POSES_NOT_RECEIVED", 1)
    say(SAY_PART_DONE if a.more_follows else SAY_DONE, a.silent)                 # review R3: only the LAST recording of a wear tells the wearer they may quit
    return finish("RECORDED" if lines else "RECORDED_VIDEO_ONLY", 0)


if __name__ == "__main__":
    raise SystemExit(main())
