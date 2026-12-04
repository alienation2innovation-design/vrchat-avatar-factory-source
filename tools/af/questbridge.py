"""The Quest capture bridge — pull Gary's headset screenshots automatically.

WHY THIS EXISTS. Gary takes screenshots INSIDE the headset with the controller
shortcut. Those files live on the Quest's own storage, not on the PC. Before
this, "look at my latest headset screenshots" sent the Lead to
`OneDrive/Pictures/Screenshots`, which holds *desktop* captures — so headset
evidence was either missed or silently substituted with the wrong image.

WHAT WAS MEASURED ON THIS MACHINE, rather than assumed:

  * Meta Quest Developer Hub is NOT installed.
  * `adb` is NOT on PATH and not in any of the usual standalone locations.
  * BUT Unity ships one with Android build support, and Unity is installed:
    `…/Unity/Hub/Editor/<ver>/Editor/Data/PlaybackEngines/AndroidPlayer/SDK/
     platform-tools/adb.exe` (1.0.41 / 32.0.0). So no download is required.
  * The Quest IS attached by cable: `USB\\VID_2833&PID_5010\\<serial>`, showing
    `Reality Labs Composite` XRSP / Commlib / Highwind interfaces. That is LINK
    mode. Link does not expose the ADB interface and does not mount MTP, which
    is why `adb devices` is empty and no WPD device appears.

So the cable is fine and the tooling is present; what gates this is Developer
Mode on the headset. Once that is on and USB debugging is authorised, this
module needs no further help.

DESIGN RULES

  * READ / PULL ONLY. This never deletes headset media and never writes to the
    device. Gary's captures are his.
  * Never pull the whole device. A pull is bounded by a test-session start
    time, so old captures cannot be mistaken for current evidence — that
    substitution is the same class of failure as wearing a stale avatar.
  * The screenshot directory is DISCOVERED, never hardcoded. `/sdcard/Oculus/
    Screenshots` is a *candidate*, checked against the device, not an
    assumption.
  * The transient inbox is gitignored. Only captures promoted to evidence enter
    the repo, so Gary's personal library is never committed.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INBOX = REPO_ROOT / ".local" / "quest-captures"
EVIDENCE = REPO_ROOT / "docs" / "references" / "headset-captures"

#: Candidate on-device roots, in preference order. NONE of these is trusted
#: without being confirmed to exist on the attached device.
CANDIDATE_DIRS = (
    "/sdcard/Oculus/Screenshots",
    "/sdcard/Oculus/VideoShots",
    "/sdcard/DCIM",
    "/sdcard/Pictures",
    "/storage/emulated/0/Oculus/Screenshots",
    "/storage/emulated/0/DCIM",
)

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


class BridgeError(RuntimeError):
    """A refusal with its reason attached."""


# ---------------------------------------------------------------------------
# adb discovery
# ---------------------------------------------------------------------------

def find_adb() -> Path:
    """Locate an adb, preferring one already on this machine.

    Unity's Android build support bundles platform-tools, which is why nothing
    needs installing here. PATH wins if the operator put one there deliberately.
    """
    on_path = shutil.which("adb")
    if on_path:
        return Path(on_path)

    hub = Path(r"C:\Program Files\Unity\Hub\Editor")
    if hub.is_dir():
        found = sorted(hub.glob(
            "*/Editor/Data/PlaybackEngines/AndroidPlayer/SDK/platform-tools/adb.exe"))
        if found:
            return found[-1]

    for cand in (
        Path(os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe")),
        Path(r"C:\platform-tools\adb.exe"),
    ):
        if cand.is_file():
            return cand

    raise BridgeError(
        "no adb found. Unity's Android build support ships one; install that, "
        "or put platform-tools on PATH. Do NOT hand-copy files off the headset "
        "as a workaround — an unverified copy is not evidence.")


def _adb(adb: Path, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run([str(adb), *args], capture_output=True, text=True,
                          timeout=timeout)


# ---------------------------------------------------------------------------
# device state
# ---------------------------------------------------------------------------

def devices(adb: Path) -> list[dict]:
    """Every attached device and its adb state, verbatim."""
    out = _adb(adb, "devices", "-l").stdout.splitlines()
    rows = []
    for line in out[1:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        rows.append({"serial": parts[0], "state": parts[1] if len(parts) > 1 else "?",
                     "detail": " ".join(parts[2:])})
    return rows


def diagnose(adb: Path) -> dict:
    """Say precisely why a pull cannot happen, instead of failing vaguely.

    An empty device list on a machine where the headset is plugged in almost
    always means Link mode without Developer Mode, not a broken cable.
    """
    rows = devices(adb)
    ready = [d for d in rows if d["state"] == "device"]
    unauth = [d for d in rows if d["state"] == "unauthorized"]

    if ready:
        return {"ok": True, "state": "READY", "devices": rows,
                "serial": ready[0]["serial"]}
    if unauth:
        return {"ok": False, "state": "UNAUTHORIZED", "devices": rows,
                "why": "The headset sees this PC but has not been trusted. Put "
                       "the headset on and accept 'Allow USB debugging', "
                       "ticking always-allow."}
    return {"ok": False, "state": "NO_ADB_DEVICE", "devices": rows,
            "why": "No device exposes an ADB interface. The Quest can be "
                   "connected by cable and still not appear here: Link mode "
                   "presents Reality Labs XRSP/Commlib/Highwind interfaces and "
                   "neither ADB nor MTP. Enable Developer Mode for this "
                   "headset, then re-plug and accept the USB debugging prompt."}


# ---------------------------------------------------------------------------
# discovery of the capture directory — measured, never assumed
# ---------------------------------------------------------------------------

def discover_capture_dirs(adb: Path, serial: str) -> list[str]:
    """Which candidate directories actually exist on THIS headset."""
    live = []
    for d in CANDIDATE_DIRS:
        r = _adb(adb, "-s", serial, "shell", "ls", "-d", d)
        if r.returncode == 0 and d.split("/")[-1] in r.stdout:
            live.append(d)
    return live


def list_captures(adb: Path, serial: str, directory: str) -> list[dict]:
    """Images in one on-device directory with their epoch mtimes."""
    r = _adb(adb, "-s", serial, "shell",
             f'find "{directory}" -type f -printf "%T@ %s %p\\n" 2>/dev/null')
    rows = []
    for line in r.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        epoch, size, path = parts
        if not path.lower().endswith(IMAGE_SUFFIXES):
            continue
        try:
            rows.append({"device_path": path, "bytes": int(size),
                         "mtime_epoch": float(epoch)})
        except ValueError:
            continue
    return rows


# ---------------------------------------------------------------------------
# the pull
# ---------------------------------------------------------------------------

def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pull_session(session_id: str, since_epoch: float, *,
                 avatar: str = "lord-zyvrax", generation: str = "",
                 vrca_sha256: str = "", adb: Path | None = None) -> dict:
    """Pull only the captures taken during one test session.

    `since_epoch` is the hard boundary that stops a screenshot from an earlier
    session being read as evidence for this one.
    """
    adb = adb or find_adb()
    diag = diagnose(adb)
    if not diag["ok"]:
        raise BridgeError(f"{diag['state']}: {diag['why']}")
    serial = diag["serial"]

    dirs = discover_capture_dirs(adb, serial)
    if not dirs:
        raise BridgeError(
            "the headset is connected and authorised, but none of the candidate "
            "capture directories exist on it. Do not guess another path — list "
            "the device and add the real one to CANDIDATE_DIRS.")

    out_dir = INBOX / "sessions" / session_id
    out_dir.mkdir(parents=True, exist_ok=True)

    pulled, skipped_old = [], 0
    for d in dirs:
        for row in list_captures(adb, serial, d):
            if row["mtime_epoch"] < since_epoch:
                skipped_old += 1
                continue
            name = row["device_path"].rsplit("/", 1)[-1]
            local = out_dir / name
            r = _adb(adb, "-s", serial, "pull", row["device_path"], str(local),
                     timeout=300)
            if r.returncode != 0 or not local.exists():
                continue
            pulled.append({
                "capture_id": f"{session_id}:{name}",
                "avatar_id": avatar,
                "avatar_generation": generation,
                "test_session_id": session_id,
                "headset_device": serial,
                "source_device_path": row["device_path"],
                "pulled_local_path": str(local),
                "evidence_repo_path": None,
                "capture_timestamp": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime(row["mtime_epoch"])),
                "pull_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "sha256": _sha256(local),
                "bytes": local.stat().st_size,
                "issue_tags": [],
                "gary_comment": "",
                "lead_findings": "",
            })

    manifest = {
        "schema": "af-quest-capture-session/1",
        "test_session_id": session_id,
        "avatar_id": avatar,
        "avatar_generation": generation,
        "local_vrca_sha256": vrca_sha256,
        "headset_device": serial,
        "adb": str(adb),
        "searched_device_dirs": dirs,
        "test_started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                          time.gmtime(since_epoch)),
        "pulled_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "captures_pulled": len(pulled),
        "captures_skipped_as_older_than_session": skipped_old,
        "captures": pulled,
    }
    (out_dir / "session.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def promote(session_id: str, filenames: list[str], avatar: str,
            issue_tags: list[str] | None = None) -> list[str]:
    """Copy chosen captures from the transient inbox into durable evidence.

    Only promoted captures enter the repo. The inbox stays gitignored so Gary's
    personal library is never committed.
    """
    src_dir = INBOX / "sessions" / session_id
    man_path = src_dir / "session.json"
    if not man_path.is_file():
        raise BridgeError(f"no session manifest at {man_path}")
    man = json.loads(man_path.read_text(encoding="utf-8"))

    dst_dir = EVIDENCE / avatar
    dst_dir.mkdir(parents=True, exist_ok=True)
    promoted = []
    # ONE FILE IS ONE PIECE OF EVIDENCE, however many device paths reached it.
    # `/sdcard/Oculus/Screenshots` and `/storage/emulated/0/Oculus/Screenshots`
    # are the SAME Android storage under two names, so a pull records each
    # capture twice. Promoting per row copied the same bytes to the same
    # destination twice and wrote two MANIFEST entries for one screenshot,
    # which inflates an evidence count -- the one number a reader trusts.
    # Identity is the CONTENT DIGEST, not the device path: `source_device_paths`
    # keeps every path that reached it so the aliasing stays visible.
    by_digest: dict[str, dict] = {}
    for row in man["captures"]:
        name = Path(row["pulled_local_path"]).name
        if name not in filenames:
            continue
        key = row.get("sha256") or f"path:{row['pulled_local_path']}"
        first = by_digest.get(key)
        if first is None:
            by_digest[key] = row
            row["source_device_paths"] = [row["source_device_path"]]
            continue
        # A second row for bytes already promoted: record the alias, copy nothing.
        alias = row.get("source_device_path")
        if alias and alias not in first["source_device_paths"]:
            first["source_device_paths"].append(alias)
        row["evidence_repo_path"] = None
        row["duplicate_of_sha256"] = key
        row["why_not_promoted"] = (
            "the same bytes reached this session under a second device path; "
            "promoted once, both paths recorded on the promoted row")

    for row in by_digest.values():
        stamp = row["capture_timestamp"].replace("-", "").replace(":", "")
        name = Path(row["pulled_local_path"]).name
        dst = dst_dir / f"{stamp}-{name}"
        shutil.copy2(row["pulled_local_path"], dst)
        row["evidence_repo_path"] = str(dst.relative_to(REPO_ROOT)).replace("\\", "/")
        row["issue_tags"] = issue_tags or []
        row["source_device_paths"] = sorted(row["source_device_paths"])
        promoted.append(row["evidence_repo_path"])

    man_path.write_text(json.dumps(man, indent=2) + "\n",
                        encoding="utf-8", newline="\n")
    idx = dst_dir / "MANIFEST.json"
    existing = json.loads(idx.read_text(encoding="utf-8")) if idx.is_file() else \
        {"schema": "af-headset-captures/1", "avatar": avatar, "captures": []}
    existing.setdefault("captures", [])
    # Re-running promote must not grow the index. The evidence path is the
    # identity here: promoting the same capture again replaces its row rather
    # than appending a second one, so the count stays the count.
    merged = {r.get("evidence_repo_path"): r for r in existing["captures"]
              if r.get("evidence_repo_path")}
    for r in man["captures"]:
        if r.get("evidence_repo_path"):
            merged[r["evidence_repo_path"]] = r
    existing["captures"] = [merged[k] for k in sorted(merged)]
    idx.write_text(json.dumps(existing, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    return promoted


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="questbridge")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    pl = sub.add_parser("pull")
    pl.add_argument("--session", required=True)
    pl.add_argument("--since-minutes", type=float, default=180.0)
    pl.add_argument("--avatar", default="lord-zyvrax")
    pl.add_argument("--generation", default="")
    pr = sub.add_parser("promote")
    pr.add_argument("--session", required=True)
    pr.add_argument("--avatar", default="lord-zyvrax")
    pr.add_argument("--files", nargs="+", required=True)
    pr.add_argument("--tags", nargs="*", default=[])
    a = p.parse_args(argv)

    try:
        adb = find_adb()
    except BridgeError as exc:
        print(json.dumps({"ok": False, "why": str(exc)}, indent=2))
        return 1

    if a.cmd == "doctor":
        d = diagnose(adb)
        d["adb"] = str(adb)
        if d.get("ok"):
            d["capture_dirs_on_device"] = discover_capture_dirs(adb, d["serial"])
        print(json.dumps(d, indent=2))
        return 0 if d.get("ok") else 1

    if a.cmd == "pull":
        try:
            man = pull_session(a.session, time.time() - a.since_minutes * 60,
                               avatar=a.avatar, generation=a.generation, adb=adb)
        except BridgeError as exc:
            print(json.dumps({"ok": False, "why": str(exc)}, indent=2))
            return 1
        print(json.dumps(man, indent=2))
        return 0

    promoted = promote(a.session, a.files, a.avatar, a.tags)
    print(json.dumps({"ok": True, "promoted": promoted}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
