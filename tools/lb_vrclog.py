"""Ingest VRChat CLIENT diagnostics into the factory's QA evidence.

    python tools/lb_vrclog.py scan
    python tools/lb_vrclog.py ingest --avatar lord-zyvrax

WHY A TOOL AND NOT A COPY. `%LOCALAPPDATA%Low\\VRChat\\VRChat\\output_log_*.txt`
is the VRChat client's own log. It is the only place the RUNTIME says
anything -- which bundle it fetched, for which platform, whether it
loaded -- and the factory has never been able to see any of that,
which is why "Unsupported Avatar" is currently a report rather than a
finding.

It is also a personal file. A whole-file copy into a repository would
carry the wearer's user id, their friends' ids and display names, the
worlds they visited and their session tokens' surroundings, none of
which any avatar question needs. So this SELECTS -- by a declared
marker list that is part of the record -- and REDACTS every identifier
except the one avatar being diagnosed.

WHAT IT DELIBERATELY DOES NOT DO. It does not read the log to answer
the question and then throw it away; it writes the selected lines into
`builds/_qa/vrchat-client-evidence/` beside a manifest naming the
source file, its sha256, its size and its modification time. An
answer nobody can re-derive is not evidence.

`scan` reports COUNTS ONLY and writes nothing, so the question "is the
evidence even in here" can be asked without copying anything at all.
That is the question this was written for, and on the two logs
present when it was written the answer was NO.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

LOG_DIR = Path.home() / "AppData" / "LocalLow" / "VRChat" / "VRChat"
EVIDENCE = REPO_ROOT / "builds" / "_qa" / "vrchat-client-evidence"

#: WHAT DECIDES "UNSUPPORTED AVATAR", marker by marker, and what each
#: one would tell us. This list IS the specification of the evidence
#: needed -- it is versioned, it travels in every manifest this tool
#: writes, and nothing outside it is ever copied.
MARKERS = {
    "avatar bundle lifecycle": [
        "Starting download of Avatar",
        "AssetBundleDownloadManager",
        "Verifying bundle load with CRC",
        "BundlesManager",
        "Failed to load",
        "failed to download",
        "could not be loaded",
    ],
    "which platform the client asked for": [
        "standalonewindows",
        "android",
        "platform",
        "Platform",
    ],
    "the words the client puts on screen": [
        "Unsupported",
        "unsupported",
        "not supported",
        "Incompatible",
        "incompatible",
        "blocked",
        "Blocked",
    ],
    "why a loaded avatar might still not be worn": [
        "Performance",
        "PerformanceRank",
        "Very Poor",
        "VeryPoor",
        "Shader",
        "shader",
        "Safety",
        "safety",
        "age",
        "Age",
        "content_adult",
    ],
    "the switch itself": [
        "Switching to avatar",
        "SwitchAvatar",
        "OnAvatarChanged",
        "Recovered 0 Network IDs from Avatar",
        "Avatar",
    ],
    "the SDK and Unity versions in play": [
        "Unity Version",
        "unity_version",
        "SDK",
        "Build Version",
    ],
    # WHICH AVATAR WAS ACTUALLY WORN: the LOCAL Build & Test bundle on
    # this machine, or the LIVE package VRChat serves. This is the
    # distinction the whole floor investigation turned on, and the log
    # is the only place the RUNTIME answers it. A local test avatar is
    # loaded from a file on disk and is never downloaded, so the
    # presence of a bundle FETCH is itself the discriminator.
    "local Build & Test rather than the live package": [
        "Test Avatar",
        "test avatar",
        "local avatar",
        "LoadLocalAvatar",
        "localtest",
        "local test",
        ".vrca",
    ],
}

MARKER_SET_VERSION = "1.1.0"

#: Redacted BEFORE anything is written. The avatar under diagnosis is
#: passed in and kept; every other identifier is masked, because a
#: question about one avatar needs exactly one avatar's id.
#:
#: THE FILE VERSION SURVIVES ON PURPOSE. VRChat's asset URLs are
#: shaped `.../file/file_<id>/<VERSION>/file`, and that VERSION is the
#: only thing in the client log that says WHICH generation of a
#: package was actually served. The pattern below matches the id and
#: stops at it, so `file_<redacted>/17/file` is what gets written: the
#: identifier is gone and the version -- which identifies no person --
#: is kept. `test_lb_vrclog.py` asserts exactly that, because a
#: redaction widened by one character would silently remove the
#: strongest evidence available for link 5.
ID_PATTERNS = [
    (re.compile(r"\busr_[0-9a-fA-F-]{8,}\b"), "usr_<redacted>"),
    (re.compile(r"\bwrld_[0-9a-fA-F-]{8,}\b"), "wrld_<redacted>"),
    (re.compile(r"\bfile_[0-9a-fA-F-]{8,}\b"), "file_<redacted>"),
    (re.compile(r"\bavtr_[0-9a-fA-F-]{8,}\b"), "avtr_<other>"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<email>"),
    (re.compile(r"\bauthToken=[^\s&]+"), "authToken=<redacted>"),
    (re.compile(r"\bBearer\s+\S+"), "Bearer <redacted>"),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def logs(directory=None) -> list:
    directory = Path(directory or LOG_DIR)
    if not directory.is_dir():
        return []
    return sorted(directory.glob("output_log_*.txt"),
                  key=lambda path: path.stat().st_mtime)


def blueprint_of(avatar_id: str):
    """The avatar id being diagnosed, from the manifest. Kept
    unredacted; every other avatar id is masked."""
    path = REPO_ROOT / "manifests" / f"{avatar_id}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return ((data.get("publish") or {}).get("blueprint_id")
            or (data.get("avatar") or {}).get("blueprint_id"))


def redact(line: str, keep=None) -> str:
    placeholder = "\x00KEEP\x00"
    if keep and keep in line:
        line = line.replace(keep, placeholder)
    for pattern, replacement in ID_PATTERNS:
        line = pattern.sub(replacement, line)
    return line.replace(placeholder, keep) if keep else line


def select(path: Path, keep=None) -> dict:
    """The lines that match a declared marker, redacted.

    Returns the selection AND the per-marker counts, so a `scan` can
    report what is there without copying any of it.
    """
    counts = {}
    kept = []
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    for number, line in enumerate(lines, start=1):
        matched = []
        for group, markers in MARKERS.items():
            for marker in markers:
                if marker in line:
                    counts[marker] = counts.get(marker, 0) + 1
                    matched.append(group)
                    break
        if matched:
            kept.append({"line": number,
                         "groups": sorted(set(matched)),
                         "text": redact(line.rstrip(), keep)})
    return {"total_lines": len(lines), "selected": kept,
            "marker_counts": counts}


#: WHICH AVATAR THE CLIENT ACTUALLY WORE.
#:
#: This is the question the whole floor investigation turned on, and it
#: is not answerable from the factory's side at all. The factory can
#: prove it WROTE a current .vrca -- it did, and the bytes matched -- and
#: that proves nothing about what a human then selected from a menu.
#: Gary selected the PUBLISHED avatar three times while the factory
#: reported HUMAN_TEST_READY, and every artifact the factory owns was
#: correct on all three occasions.
#:
#: THE DISCRIMINATOR IS THE FETCH. A published avatar is downloaded from
#: VRChat's CDN before it can be worn; a local Build & Test bundle is
#: read from disk and is never downloaded. So a download of the worn
#: avatar is positive evidence of a published avatar, and it is the
#: strongest signal the client log offers.
PUBLISHED_WORN = "PUBLISHED_AVATAR_WORN"
LOCAL_WORN = "LOCAL_BUILD_TEST_WORN"
AMBIGUOUS = "AMBIGUOUS"
NOT_OBSERVED = "LOCAL_TEST_NOT_OBSERVED"
UNMEASURED = "UNMEASURED"

#: A published avatar is FETCHED -- and SO IS A LOCAL ONE. These
#: lines are the fetch, and they are evidence, not a discriminator.
_FETCH_MARKERS = (
    "Starting download of Avatar",
    "Download for avatar",
    "Unpacking Avatar",
)

#: GUESSES, AND ALL FOUR MISS. These were the patterns a local load
#: was EXPECTED to produce, written before any local load had been
#: observed. Two verified local sessions have now been captured and
#: not one of these fires in either. They decide NOTHING and are kept
#: only as counted evidence, because a zero here beside a real local
#: load is the clearest statement of how wrong an unobserved pattern
#: can be. The old `classify_session` required one of them before it
#: would concede a local load, which is why it refused every real one.
_LOCAL_MARKERS = (
    ".vrca",
    "LoadLocalAvatar",
    "local test avatar",
    "Test Avatar",
)

#: VRChat announces the watch at startup. It means the directory is
#: being observed. It does NOT mean anything was loaded from it, and
#: --watch-avatars only switches a wearer who is ALREADY in a test
#: avatar that gets rebuilt -- it never pulls somebody out of a
#: published avatar. Convenience, not proof.
_WATCH_MARKER = "[LOADER] Watching directory"

#: OBSERVED, at last. Until 2026-09-05 this module carried the honest
#: note that "no verified positive sample of a local test load has been
#: captured on this machine yet" and its `_LOCAL_MARKERS` were guesses.
#: A local Build & Test avatar was driven onto the wearer through
#: `factory.avatar.clientdrive` and the client produced these lines:
#:
#:   [API] [162, 404, Get, -1 .../api/1/avatars/local:sdk_lord-zyvrax]
#:   [AssetBundleDownloadManager] [103] Unpacking Avatar (SDK: lord-zyvrax by )
#:   [Behaviour] Switching Lord Beeruz to avatar SDK: lord-zyvrax
#:   Loading Avatar Data:local:sdk_lord-zyvrax
#:
#: TWO THINGS THAT WERE WRONG ARE NOW MEASURED.
#:
#: 1. A LOCAL LOAD ALSO "FETCHES". VRChat routes the local bundle
#:    through the same AssetBundleDownloadManager, printing "Starting
#:    download of Avatar @ unknown MB" and "Unpacking Avatar". So the
#:    presence of a fetch line does NOT mean a published avatar was
#:    worn, which is what `classify_session` assumes -- it called this
#:    very session PUBLISHED_AVATAR_WORN while the wearer was in the
#:    local build.
#: 2. THE DISCRIMINATOR IS THE ID SHAPE, not the fetch. A published
#:    avatar is `avtr_<uuid>`; a local Build & Test avatar is
#:    `local:sdk_<slug>`. That distinction is unambiguous and needs no
#:    thresholds.
#:
#: The 404 is normal and not a failure: the client asks the API about a
#: local id, is told no such avatar exists, and falls back to the file.
_LOCAL_ID = re.compile(r"local:sdk_[A-Za-z0-9._-]+")
_LOCAL_SWITCH = re.compile(r"Switching .+ to avatar (SDK: .+)$")


def local_load_observed(path) -> dict:
    """Did THIS session wear a local Build & Test avatar, and which one?

    Answers from the avatar ID SHAPE rather than from fetch lines, for
    the reason recorded above. Returns the ordered switches so a caller
    can ask what was worn LAST rather than merely what appeared.

    LEGACY: this takes the last switch of ANYONE. `classify_session`
    uses it only for a log with no actor evidence at all; otherwise it
    attributes each switch to its actor first (see `attribute_switches`).
    """
    if not path or not Path(path).is_file():
        return {"verdict": UNMEASURED, "why": "no client log to read"}
    return _observed_from_lines(Path(path).read_text(
        encoding="utf-8", errors="replace").splitlines())


def _observed_from_lines(lines) -> dict:
    local_ids, switches = [], []
    for number, line in enumerate(lines, start=1):
        for found in _LOCAL_ID.findall(line):
            if found not in local_ids:
                local_ids.append(found)
        hit = _LOCAL_SWITCH.search(line.strip())
        if hit:
            switches.append({"line": number, "to": hit.group(1).strip()})
        elif "Switching " in line and " to avatar " in line:
            switches.append({"line": number,
                             "to": line.strip().split(" to avatar ", 1)[1]})
    out = {"local_ids": local_ids, "switches": switches,
           "last_switch": switches[-1]["to"] if switches else None}
    if not switches:
        out["verdict"] = UNMEASURED
        out["why"] = "no avatar switch appears in this log"
    elif out["last_switch"].startswith("SDK: "):
        out["verdict"] = LOCAL_WORN
        out["why"] = (f"the last avatar switched to was "
                      f"{out['last_switch']!r}, and the client loaded it "
                      f"under a local id ({local_ids or 'none seen'}) "
                      f"rather than an avtr_ blueprint")
    else:
        out["verdict"] = PUBLISHED_WORN
        out["why"] = (f"the last avatar switched to was "
                      f"{out['last_switch']!r}, which is not an SDK test "
                      f"avatar")
    return out


#: WAS UNMATCHABLE UNTIL 2026-09-13. This line held two LITERAL
#: BACKSPACE BYTES (0x08) where a backslash-b word boundary was meant -- written out
#: through a Python string that interpreted the escape before it
#: reached the file, inside an r-string that then preserved the
#: damage. The regex asked for a backspace character next to
#: "avtr_", which no client log contains, so it matched NOTHING
#: and `published_ids_seen` was 0 in every session ever
#: classified -- a zero that reads as reassurance. The same
#: write path turned a C: drive path into a backspace in
#: `blender_scripts/qa/wrist_attachment_board.py`; those two were
#: the only occurrences in the tracked tree.
_AVATAR_ID = re.compile(r"\bavtr_[0-9a-fA-F-]{8,}\b")

#: VRChat measures every avatar it loads and prints the result. This is
#: the line, and it is the single most decisive runtime signal the
#: client produces about whether the thing being worn is the geometry
#: the factory built.
#:
#: WHY IT IS PARSED NOW. `tests/unit/avatar/test_floor_ankle_vs_sole.py`
#: already records that the real cause of Gary standing in the floor was
#: a PUBLISHED avatar carrying the Blender-Z-up-read-as-Unity-Y-up
#: viewpoint bug -- "`eyeToNeck: (0.00, -1.65, 1.62)` in the client
#: log". That exact vector appears again on 2026-09-05 at 01:36:57,
#: 01:38:12 and 01:43:38, next to the client's "Unsupported avatar scale
#: setting" toast and the purple screen. The signal was in the log both
#: times and nothing read it. Now something does.
_EYE_TO_NECK = re.compile(
    r"eyeToNeck:\(([^)]*)\)\s*scaled:\(([^)]*)\)")

#: A CHOSEN bound, not a measurement, and small enough to say so. On a
#: humanoid the neck joint sits just below the eyes: VRChat's own Robot
#: reports 0.144 m, and Zyvrax's rig composes to 0.186 m from the
#: factory's own recorded rest transforms. Half a metre is far outside
#: any head and far inside the 2.31 m an unconverted viewpoint produces,
#: so it separates the two cases without pretending to be a tolerance
#: derived from anatomy.
EYE_TO_NECK_MAX_M = 0.5


def _triple(text):
    """The three floats in an "(a, b, c)" group, or None."""
    parts = [piece.strip() for piece in (text or "").split(",")]
    if len(parts) != 3:
        return None
    try:
        return [float(piece) for piece in parts]
    except ValueError:
        return None


def eye_to_neck(path) -> dict:
    """Every avatar measurement in one session, with a verdict.

    Two things are checked independently, and THE SIGN IS THE STRONGER
    of the two because it needs no threshold at all:

      * the eye must sit ABOVE the neck. A negative y means the client
        measured the eye below the neck joint, which is what an
        unconverted Blender viewpoint looks like from here.
      * the distance must be within `EYE_TO_NECK_MAX_M`.

    RAW and SCALED are reported separately. They differ -- the client
    applies its own avatar scaling -- and collapsing them would hide
    which of the avatar and the scaling is responsible.
    """
    if not path or not Path(path).is_file():
        return {"verdict": UNMEASURED, "why": "no client log to read",
                "measurements": []}

    rows = []
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    for number, line in enumerate(text.splitlines(), start=1):
        found = _EYE_TO_NECK.search(line)
        if not found:
            continue
        raw = _triple(found.group(1))
        scaled = _triple(found.group(2))
        if raw is None or scaled is None:
            continue
        distance = math.sqrt(sum(component * component
                                 for component in scaled))
        rows.append({
            "line": number,
            "raw": raw,
            "scaled": scaled,
            "scaled_distance_m": round(distance, 6),
            "eye_above_neck": scaled[1] > 0.0,
            "plausible": scaled[1] > 0.0 and distance <= EYE_TO_NECK_MAX_M,
        })

    if not rows:
        return {"verdict": UNMEASURED,
                "why": ("this log has no eyeToNeck line, so the client "
                        "never reported measuring an avatar"),
                "measurements": []}

    bad = [row for row in rows if not row["plausible"]]
    out = {
        "measurements": rows,
        "measured": len(rows),
        "implausible": len(bad),
        "worst": max(rows, key=lambda row: row["scaled_distance_m"]),
        "max_m": EYE_TO_NECK_MAX_M,
    }
    if bad:
        out["verdict"] = "IMPLAUSIBLE_AVATAR_MEASUREMENT"
        out["why"] = (
            f"{len(bad)} of {len(rows)} measurement(s) lie outside what a "
            f"humanoid head allows. An eye measured BELOW the neck, or "
            f"further than {EYE_TO_NECK_MAX_M} m from it, means the "
            f"client is not seeing the geometry the factory built. That "
            f"is the documented signature of an unconverted viewpoint.")
    else:
        out["verdict"] = "PLAUSIBLE"
        out["why"] = (f"all {len(rows)} measurement(s) put the eye above "
                      f"the neck and within {EYE_TO_NECK_MAX_M} m")
    return out



def worn_slug(last_switch) -> str | None:
    """`"SDK: lord-z"` -> `"lord-z"`. The avatar a local switch names.

    The slug is what binds a session to a CANDIDATE. Without it a local
    test of some other avatar certifies this one, which is the same
    class of error as certifying a published avatar: the thing under
    test and the thing being certified were never compared.
    """
    if not last_switch or not str(last_switch).startswith("SDK: "):
        return None
    return str(last_switch)[len("SDK: "):].strip() or None



# --------------------------------------------------------------------
# WHO switched, and an observed test EPISODE
# --------------------------------------------------------------------
#
# ROOT CAUSE (2026-10-01). `Switching <name> to avatar <x>` is printed for EVERY player in the instance, and
# `local_load_observed` took the LAST one of anyone: other players' later switches decided the verdict. And
# even with the right actor, "the last switch decides" has no notion of an INTERVAL: the local player may wear
# the candidate, test it, and later switch to something else, which is not evidence that the test did not happen.
#
# An EPISODE is the span a LOCAL actor stayed on one avatar: from a locally attributed switch to the next
# locally attributed switch (or the end of the log). The actor is PROVEN, never inferred from a display name
# (a remote player can carry any name): the switch must be followed, before the next switch, by
# `Initialize ... Avatar VRCPlayer[Local]`, and its name must be the one the client called local
# (`Initialized PlayerAPI "<name>" is local`). A same-name switch that cannot be attributed either way fails
# closed rather than being skipped.

_NATIVE = r"^\d{4}\.\d\d\.\d\d \d\d:\d\d:\d\d\s+\w+\s+-\s+"          # the client's own line prefix; a world script's text sits AFTER another tag
_SWITCH_ANY = re.compile(r"^(\d{4}\.\d\d\.\d\d \d\d:\d\d:\d\d)\s+\w+\s+-\s+\[Behaviour\] Switching (.+?) to avatar (.+?)\s*$")
_PLAYER_LOCAL = re.compile(_NATIVE + r'\[Behaviour\] Initialized PlayerAPI "(.*)" is local\s*$')
_INIT = re.compile(_NATIVE + r"\[Behaviour\] Initialize \w+ Avatar VRCPlayer\[(Local|Remote)\](?: .*)?$")
_UNPACK_SDK = re.compile(_NATIVE + r"\[AssetBundleDownloadManager\] \[\d+\] Unpacking Avatar \((SDK: .+?) by \)\s*$")   # a local test avatar has NO author
_DESCRIPTOR = re.compile(_NATIVE + r"Found SDK3 avatar descriptor\.\s*$")
_READY = re.compile(_NATIVE + r"\[Behaviour\] Avatar is Ready, Initializing\s*$")
_SAVING = re.compile(_NATIVE + r"Saving Avatar Data:avtr_[0-9a-fA-F-]+\s*$")
_LOADING_LOCAL_ANY = re.compile(_NATIVE + r"Loading Avatar Data:local:sdk_\S+\s*$")


def _local_id_patterns(slug_text):
    """The two native lines that carry the EXACT local id: the client's own avatar-data load and its API probe for it."""
    slug = re.escape(slug_text)
    return (re.compile(_NATIVE + r"Loading Avatar Data:local:sdk_" + slug + r"\s*$"),
            re.compile(_NATIVE + r"\[API\] \[\d+, \d+, Get, -?\d+ https://api\.vrchat\.cloud/api/1/avatars/local:sdk_" + slug + r"\]"))


_LINE_TIME = re.compile(r"^(\d{4}\.\d\d\.\d\d \d\d:\d\d:\d\d)")
_LOG_TIME_FORMAT = "%Y.%m.%d %H:%M:%S"
SWITCH_WINDOW = 120           # lines after a switch searched for its own load/initialize evidence
UNPACK_BEFORE, UNPACK_AFTER, LOCAL_ID_BEFORE = 30, 40, 60
QUIET_SECONDS = 120           # a log written this recently is still being written
EPISODE_SCHEMA = "af-observed-test-episode/1"


def parse_log_time(text) -> float | None:
    """A client log timestamp (`YYYY.MM.DD HH:MM:SS`, the CLIENT MACHINE's local time) as a POSIX epoch."""
    import time as _time
    match = re.match(r"\s*(\d{4}\.\d\d\.\d\d)(?: (\d\d:\d\d:\d\d))?\s*$", str(text or ""))
    if not match or not match.group(2):
        return None
    try:
        return _time.mktime(_time.strptime(match.group(1) + " " + match.group(2), _LOG_TIME_FORMAT))
    except (ValueError, OverflowError):
        return None


def _name_hash(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]


def _kind(to: str) -> str:
    return ("sdk:" + to[len("SDK: "):].strip()) if to.startswith("SDK: ") else "other"


def attribute_switches(lines) -> dict:
    """Every switch with its ACTOR proven from the lines that follow it. Pure; takes the log's lines.

    EVERY proof marker is matched as a FULL NATIVE log line (timestamp, level, then the client's own prefix at the start of the line), never as a
    substring: world scripts can print any text, and `[UdonBehaviour] quoted Initialized PlayerAPI "x" is local` proves nothing. Evidence for a
    switch is searched only inside ITS OWN load operation: after the previous LOCAL load's last evidence line (so an earlier episode's unpack /
    id lines can never be borrowed) and before the next switch of anyone."""
    local_names, name_lines = [], []
    for number, line in enumerate(lines, start=1):
        hit = _PLAYER_LOCAL.match(line)
        if hit:
            name_lines.append(number)
            if hit.group(1) not in local_names:
                local_names.append(hit.group(1))
    starts = [i for i, line in enumerate(lines) if _SWITCH_ANY.match(line)]
    switches = []
    floor = 0                    # 1-based line number: pre-switch evidence must lie strictly after it
    for k, i in enumerate(starts):
        when, name, to = _SWITCH_ANY.match(lines[i]).groups()
        end = min(starts[k + 1] if k + 1 < len(starts) else len(lines), i + 1 + SWITCH_WINDOW)
        window = lines[i + 1:end]

        def first(pattern, window=window, base=i + 2):
            for j, text in enumerate(window):
                if pattern.match(text):
                    return base + j
            return None

        inits = [(i + 2 + j, _INIT.match(t).group(1)) for j, t in enumerate(window) if _INIT.match(t)]
        first_init = inits[0] if inits else None
        names_known = bool(local_names)
        if first_init and first_init[1] == "Local":
            actor = "LOCAL" if (not names_known or name in local_names) else "UNPROVEN"
        elif first_init and first_init[1] == "Remote":
            # a same-name switch whose own window ALSO holds a Local initialize is a race, not a remote: unproven
            actor = "UNPROVEN" if (name in local_names and any(p == "Local" for _, p in inits)) else "REMOTE"
        else:
            actor = "UNPROVEN"
        unpack = local_id = None
        if to.startswith("SDK: "):
            slug_text = to[len("SDK: "):].strip()
            lo = max(floor, i - max(UNPACK_BEFORE, LOCAL_ID_BEFORE))
            for j in range(lo, end):
                found = _UNPACK_SDK.match(lines[j])
                if found and found.group(1).strip() == to.strip() and j >= max(floor, i - UNPACK_BEFORE) and j < i + UNPACK_AFTER:
                    unpack = j + 1
                    break
            exact_id = _local_id_patterns(slug_text)
            for j in range(max(floor, i - LOCAL_ID_BEFORE), end):
                if any(p.match(lines[j]) for p in exact_id):
                    local_id = j + 1
                    break
        evidence = {"init_line": first_init[0] if first_init else None, "init_player": first_init[1] if first_init else None,
                    "unpack_line": unpack, "local_id_line": local_id, "descriptor_line": first(_DESCRIPTOR),
                    "ready_line": first(_READY), "saving_line": first(_SAVING),
                    "loading_data_line": first(_LOADING_LOCAL_ANY)}
        switches.append({
            "line": i + 1, "time": when, "name": name, "to": to, "to_kind": _kind(to), "actor": actor,
            "same_name_as_local": name in local_names,
            "name_evidence": names_known and name in local_names,
            "evidence": evidence})
        if actor == "LOCAL":
            floor = max([i + 1] + [v for key, v in evidence.items() if key.endswith("_line") and v])
    return {"local_names": local_names, "name_lines": name_lines, "switches": switches,
            "attributed": bool(local_names) or any(_INIT.match(line) for line in lines)}


def _public(switch) -> dict:
    return {"line": switch["line"], "time": switch["time"], "to_kind": switch["to_kind"]}


_REQUIRED_EPISODE_EVIDENCE = ("init_line", "unpack_line", "descriptor_line", "ready_line", "local_id_line")


def _episode_for(scan, lines, sw, local, n) -> dict:
    """The episode that began at LOCAL switch `sw` (the n-th local switch): evidence, end, before/after. Pure."""
    last_time = next((m.group(1) for m in (_LINE_TIME.match(l) for l in reversed(lines)) if m), None)
    nxt = local[n + 1] if n + 1 < len(local) else None
    end_line = nxt["line"] if nxt else len(lines)
    inside = [s for s in scan["switches"] if sw["line"] < s["line"] < end_line and s["actor"] == "UNPROVEN" and s["same_name_as_local"]]
    missing = [k for k in _REQUIRED_EPISODE_EVIDENCE if not sw["evidence"].get(k)]
    if not sw["name_evidence"]:
        missing.append("local_name_evidence")
    return {
        "id": "L%d" % sw["line"], "slug": sw["to_kind"][4:], "start_line": sw["line"], "start_time": sw["time"],
        "start_epoch": parse_log_time(sw["time"]),
        "end_line": end_line, "end_time": nxt["time"] if nxt else last_time,
        "end_reason": "LATER_LOCAL_SWITCH" if nxt else "LOG_END",
        "evidence": dict(sw["evidence"]), "missing_evidence": missing,
        "unproven_same_name_switch_lines": [s["line"] for s in inside],
        "before": _public(local[n - 1]) if n else None, "after": _public(nxt) if nxt else None}


def _candidate_episodes(scan, lines, slug) -> list:
    local = [s for s in scan["switches"] if s["actor"] == "LOCAL"]
    return [_episode_for(scan, lines, sw, local, n) for n, sw in enumerate(local)
            if sw["to"].startswith("SDK: ") and (slug is None or sw["to_kind"] == "sdk:" + slug)]


def _bind_last_local(scan, lines, slug, log, quiet_seconds):
    """(verdict, why, episode|None, candidate_episodes). What the LOCAL player's LAST avatar switch was, proven.

    A later switch by anyone else never matters; a later LOCAL switch to something that is not the candidate does."""
    local = [s for s in scan["switches"] if s["actor"] == "LOCAL"]
    episodes = _candidate_episodes(scan, lines, None)
    if not local:
        return NOT_OBSERVED, "the log holds no avatar switch attributable to the local player", None, episodes
    last = local[-1]
    if not last["to"].startswith("SDK: "):
        return PUBLISHED_WORN, ("the LOCAL player's last avatar switch (line %d, %s) was not an SDK test avatar; "
                                "later switches by other players do not change that" % (last["line"], last["time"])), None, episodes
    chosen = _episode_for(scan, lines, last, local, len(local) - 1)
    if slug is not None and chosen["slug"] != slug:
        return LOCAL_WORN, "the LOCAL player's last switch was the local test avatar %r, not %r" % (chosen["slug"], slug), chosen, episodes
    if chosen["missing_evidence"]:
        return NOT_OBSERVED, "the local candidate switch at line %d lacks load evidence: %s" % (chosen["start_line"], chosen["missing_evidence"]), None, episodes
    if chosen["unproven_same_name_switch_lines"]:
        return AMBIGUOUS, ("a switch under the local display name at line(s) %s after the candidate switch cannot be attributed to the local or a remote player"
                           % chosen["unproven_same_name_switch_lines"]), None, episodes
    if log["growing"]:
        return NOT_OBSERVED, ("the log is still being written (modified within %ds), so what follows the candidate switch is not final; quit the client first"
                              % quiet_seconds), None, episodes
    return LOCAL_WORN, ("the LOCAL player (actor proven by Initialize ... VRCPlayer[Local], the client's local name and the exact local:sdk_%s id) "
                        "last switched to %r at line %d, %s" % (chosen["slug"], chosen["slug"], chosen["start_line"], chosen["start_time"])), chosen, episodes


def classify_session(path: Path, *, slug=None, now=None, quiet_seconds=QUIET_SECONDS) -> dict:
    """PUBLISHED or LOCAL: what did this client session actually wear?

    THE DECISION IS DELEGATED TO `local_load_observed`, and this
    function is the evidence envelope around it.

    It did not used to be. Until 2026-09-13 this function decided from
    its own fetch/marker census, and that census is wrong in both
    directions: `_FETCH_MARKERS` fire on a LOCAL load too, because
    VRChat routes the local bundle through the same
    AssetBundleDownloadManager, and `_LOCAL_MARKERS` are guesses that
    match no real local load at all. The comment above
    `local_load_observed` recorded exactly that, and named this
    function as the thing it corrected -- but nothing was rewired, so
    the correction sat in the module while every caller kept reaching
    the broken path. `factory/readiness.py` checked only that the
    string "def local_load_observed" was PRESENT in this file, which is
    a check a dead function passes.

    The observed failure: 2026-09-13 22:22:00, the client printed
    `Switching Lord Beeruz to avatar SDK: lord-z` and
    `Loading Avatar Data:local:sdk_lord-z`, the wearer was in the local
    Build & Test bundle for the next twenty minutes, and this function
    called the session PUBLISHED_AVATAR_WORN on the strength of five
    fetch lines -- four of which belonged to the default avatar the
    wearer spawned in, before the switch.

    So the census stays, as EVIDENCE, and decides nothing. Never guess
    from a display name, a file size, a timestamp or the mere existence
    of a .vrca -- all four were true while the wrong avatar was worn,
    and the fetch count is now a fifth member of that list.
    """
    if not path or not Path(path).is_file():
        return {"verdict": UNMEASURED, "why": "no client log to read",
                "evidence": {}, "worn_avatar": None, "worn_slug": None, "episode": None}
    # ONE read: the hash, the size and the parse all describe the same bytes, even if the client is still appending.
    import time as _time
    before = Path(path).stat()
    raw = Path(path).read_bytes()
    after = Path(path).stat()
    changed = (before.st_size != len(raw) or before.st_mtime_ns != after.st_mtime_ns or after.st_size != len(raw))
    mtime = after.st_mtime
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    stamps = [m.group(1) for m in (_LINE_TIME.match(l) for l in lines) if m]
    log = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "total_lines": len(lines),
           "first_time": stamps[0] if stamps else None, "last_time": stamps[-1] if stamps else None, "mtime_epoch": mtime,
           "growing": ((now if now is not None else _time.time()) - mtime) < quiet_seconds, "changed_during_read": changed}
    scan = attribute_switches(lines)

    fetches, locals_, ids, watching = [], [], [], False
    for number, line in enumerate(lines, start=1):
        if any(m in line for m in _FETCH_MARKERS):
            fetches.append({"line": number, "text": redact(line.strip())})
        if any(m in line for m in _LOCAL_MARKERS):
            locals_.append({"line": number, "text": redact(line.strip())})
        if _WATCH_MARKER in line:
            watching = True
        for found in _AVATAR_ID.findall(line):
            if found not in ids:
                ids.append(found)

    legacy = not scan["attributed"]
    observed = _observed_from_lines(lines) if legacy else {}
    local_switches = [s for s in scan["switches"] if s["actor"] == "LOCAL"]
    if legacy:
        switches = observed.get("switches") or []
        last = observed.get("last_switch")
    else:
        # display names of other avatars are personal data: keep only an SDK slug, mask everything else
        switches = [{"line": s["line"], "to": s["to"] if s["to"].startswith("SDK: ") else "<other avatar>"} for s in local_switches]
        last = switches[-1]["to"] if switches else None
    worn = worn_slug(last)

    evidence = {
        "avatar_bundle_fetches": len(fetches),
        "fetch_lines": fetches[:6],
        "fetch_note": (
            "COUNTED, NOT DECISIVE. A local Build & Test bundle is "
            "routed through the same AssetBundleDownloadManager as a "
            "published one and prints the same download and unpack "
            "lines, so a fetch count says nothing about which avatar "
            "was worn. It is also a whole-session count: a wearer who "
            "spawns in a default avatar and then switches has fetches "
            "that belong to neither the candidate nor a published "
            "avatar they ever chose."),
        "local_marker_hits": len(locals_),
        "local_lines": locals_[:6],
        "local_marker_note": (
            "GUESSED PATTERNS, kept only because their absence beside a "
            "real local load is itself a record of how wrong they are. "
            "They decide nothing."),
        "published_ids_seen": len(ids),
        "published_ids": ids[:6],
        "published_id_note": (
            "EVERY avtr_ id the session mentioned, which in a populated "
            "instance is mostly OTHER PEOPLE'S avatars and image-cache "
            "URLs. It says nothing about what the wearer wore, and the "
            "count was 0 in every session ever classified before "
            "2026-09-13 because the pattern that gathers it held a "
            "literal backspace byte and matched nothing."),
        "local_ids": (observed.get("local_ids") or [])[:6],
        "switches": switches[:8],
        "switch_count": len(switches),
        "last_switch": last,
        "actor_binding": ("LEGACY_NO_ACTOR_EVIDENCE: every switch is read as the wearer's; the log carries no Initialize/PlayerAPI lines"
                          if legacy else "ATTRIBUTED: only switches proven local by Initialize ... VRCPlayer[Local] and the client's local name"),
        "log": log,
        "local_actor": {"init_line": (scan["name_lines"] or [None])[0], "name_lines": scan["name_lines"][:6],
                        "names_count": len(scan["local_names"]), "name_sha256_12": _name_hash(scan["local_names"][0]) if scan["local_names"] else None},
        "local_switch_count": len(local_switches),
        "remote_switch_count": sum(1 for s in scan["switches"] if s["actor"] == "REMOTE"),
        "other_actor_switch_count": sum(1 for s in scan["switches"] if s["actor"] != "LOCAL"),
        "same_name_unproven": [s["line"] for s in scan["switches"] if s["actor"] == "UNPROVEN" and s["same_name_as_local"]],
        "local_switches": [_public(s) for s in local_switches][:40],
        "candidate_episodes": [],
        "watch_directory_announced": watching,
        "watch_note": (
            "--watch-avatars switches a wearer who is ALREADY in a test "
            "avatar that gets rebuilt. It cannot move somebody from a "
            "published avatar into a local one, so a watched directory "
            "is not evidence that anything local was worn."),
        "discriminator": (
            "the avatar ID SHAPE at the last switch: a published avatar "
            "is avtr_<uuid>, a local Build & Test avatar is "
            "local:sdk_<slug>"),
    }

    def since(row_time):
        return parse_log_time(row_time) if row_time else None

    def out(verdict, why, episode=None, worn=None, worn_since=None):
        # every display name is redacted from the record: the worn avatar is kept only when it is an SDK slug
        return {"verdict": verdict, "why": why, "evidence": evidence,
                "worn_avatar": last if (last or "").startswith("SDK: ") else ("<other avatar>" if last else None),
                "worn_slug": worn if worn is not None else worn_slug(last), "episode": episode,
                "log_sha256": log["sha256"], "schema": EPISODE_SCHEMA,
                "worn_since_epoch": worn_since}

    if changed:
        return out(UNMEASURED, "the log changed while it was being read (size or modification time moved); the snapshot is not one state of the file")
    if not legacy:
        verdict, why, chosen, episodes = _bind_last_local(scan, lines, slug, log, quiet_seconds)
        evidence["candidate_episodes"] = [{k: e[k] for k in ("id", "slug", "start_line", "start_time", "end_line", "end_time", "end_reason", "missing_evidence")}
                                          for e in episodes]
        if chosen is not None:
            return out(verdict, why, episode=chosen, worn=chosen["slug"], worn_since=chosen["start_epoch"])
        return out(verdict, why, worn=None)
    # LEGACY (no Initialize / PlayerAPI lines at all): the actor CANNOT be proven, so this log is a DIAGNOSTIC only. It is never a
    # certification: any switch to an SDK avatar in such a log could be a remote player's, and a later `local:sdk_<slug>` substring could
    # be anyone's text. Reported, not accepted.
    if switches and last and str(last).startswith("SDK: "):
        evidence["legacy_diagnostic"] = {"last_switch": last, "last_switch_slug": worn_slug(last), "switch_count": len(switches),
                                        "note": "diagnostic only: no actor evidence in this log, so it cannot certify a local test"}
        return out(NOT_OBSERVED, "the log carries no local-actor evidence (Initialize ... VRCPlayer[Local] / PlayerAPI ... is local), so a switch to an SDK avatar "
                                 "in it cannot be attributed to the local player; it is a diagnostic, not a certification", worn="")

    if not switches:
        if not ids and not fetches and not locals_:
            return out(UNMEASURED,
                       "the log records no avatar activity at all")
        return out(NOT_OBSERVED,
                   "avatar activity is present but the log records no "
                   "avatar switch, so nothing says what was worn")
    return out(observed.get("verdict") or UNMEASURED,
               observed.get("why") or "", worn="")


def decisive(counts: dict) -> dict:
    """Is the evidence that would DECIDE the question actually here?

    Three questions, answered separately, because they fail in
    different ways and want different actions:

      1. did the client try to fetch an avatar bundle at all;
      2. did it say the word the wearer saw on screen;
      3. did it record which platform it asked for.

    All three absent means the log is from a session that never
    reproduced the defect, and the honest answer is to say so rather
    than to reason about the lines that happen to be there.
    """
    def any_of(*markers):
        return any(counts.get(marker) for marker in markers)

    fetched = any_of("Starting download of Avatar")
    local = any_of("Test Avatar", "test avatar", "local avatar",
                   "LoadLocalAvatar", "localtest", "local test",
                   ".vrca")
    return {
        "avatar_bundle_fetch_recorded": fetched,
        "unsupported_wording_present": any_of(
            "Unsupported", "unsupported", "not supported",
            "Incompatible", "incompatible"),
        "platform_recorded": any_of(
            "standalonewindows", "android"),
        "any_bundle_activity": any_of(
            "AssetBundleDownloadManager", "BundlesManager",
            "Verifying bundle load with CRC"),
        # WHICH ONE DID THE PERSON WEAR. A live package is DOWNLOADED;
        # a Build & Test bundle is read off this machine's disk and
        # never fetched. So the pair below is the runtime's own answer
        # to the question the factory could not previously ask, and
        # `ambiguous` is said out loud rather than resolved by
        # preference -- a session that wore both in turn is a real
        # thing, and guessing which one was on screen would be the
        # same species of mistake as reading presence as parity.
        "local_test_avatar_loaded": local,
        "live_package_downloaded": fetched,
        "which_avatar_was_worn": (
            "AMBIGUOUS" if local and fetched
            else "LOCAL_BUILD_TEST" if local
            else "LIVE_SERVER" if fetched
            else "UNKNOWN"),
    }


def scan(directory=None, avatar="lord-zyvrax") -> dict:
    """Counts only. Writes nothing, copies nothing."""
    rows = []
    for path in logs(directory):
        found = select(path, blueprint_of(avatar))
        rows.append({
            "log": path.name,
            "bytes": path.stat().st_size,
            "modified_utc": datetime.fromtimestamp(
                path.stat().st_mtime, timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"),
            "total_lines": found["total_lines"],
            "selected_lines": len(found["selected"]),
            "marker_counts": found["marker_counts"],
            "decisive": decisive(found["marker_counts"]),
        })
    return {"schema": "af-vrchat-client-scan/1",
            "at_utc": utc_now(),
            "log_dir": str(LOG_DIR),
            "marker_set_version": MARKER_SET_VERSION,
            "logs": rows,
            "note": "COUNTS ONLY. Nothing was copied and nothing was "
                    "written. `decisive` says whether the evidence "
                    "that would answer the question is present at "
                    "all; all-false means this session never "
                    "reproduced the defect and a fresh capture is "
                    "needed."}


def ingest(directory=None, avatar="lord-zyvrax", log=None,
           out_root=None) -> dict:
    """Copy the SELECTED, REDACTED lines into the QA evidence area."""
    keep = blueprint_of(avatar)
    chosen = [Path(log)] if log else logs(directory)
    if not chosen:
        raise SystemExit(
            f"REFUSED: no output_log_*.txt under {LOG_DIR}. Nothing "
            f"was written.")
    out_root = Path(out_root or EVIDENCE) / avatar / utc_now().replace(
        ":", "")
    out_root.mkdir(parents=True, exist_ok=True)

    written = []
    for path in chosen:
        found = select(path, keep)
        target = out_root / (path.stem + ".selected.jsonl")
        with target.open("w", encoding="utf-8") as handle:
            for row in found["selected"]:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        written.append({
            "source": str(path),
            "source_sha256": sha256_file(path),
            "source_bytes": path.stat().st_size,
            "source_modified_utc": datetime.fromtimestamp(
                path.stat().st_mtime, timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"),
            "written": str(target.relative_to(REPO_ROOT)).replace(
                "\\", "/"),
            "total_lines": found["total_lines"],
            "selected_lines": len(found["selected"]),
            "marker_counts": found["marker_counts"],
            "decisive": decisive(found["marker_counts"]),
        })

    manifest = {
        "schema": "af-vrchat-client-evidence/1",
        "at_utc": utc_now(),
        "avatar_id": avatar,
        "blueprint_kept_unredacted": keep,
        "marker_set_version": MARKER_SET_VERSION,
        "markers": MARKERS,
        "redactions": [pattern.pattern
                       for pattern, _replacement in ID_PATTERNS],
        "logs": written,
        "why": "SELECTED AND REDACTED, never a whole-file copy. The "
               "VRChat client log is a personal file: it carries the "
               "wearer's user id, their friends' ids, the worlds they "
               "visited and the surroundings of their session tokens, "
               "and an avatar question needs none of it. Only lines "
               "matching a declared marker are kept, and every "
               "identifier except the avatar under diagnosis is "
               "masked before anything is written.",
    }
    path = out_root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True)
                    + "\n", encoding="utf-8")
    return {"manifest": str(path), "logs": len(written),
            "out_dir": str(out_root)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["scan", "ingest"])
    parser.add_argument("--avatar", default="lord-zyvrax")
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--log", default=None,
                        help="one specific log file to ingest")
    parser.add_argument("--out-root", default=None)
    args = parser.parse_args(argv)

    if args.command == "scan":
        print(json.dumps(scan(args.log_dir, args.avatar), indent=2,
                         sort_keys=True))
        return 0
    print(json.dumps(ingest(args.log_dir, args.avatar, args.log,
                            args.out_root), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
