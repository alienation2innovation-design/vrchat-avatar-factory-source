"""Milestone / supersession archive to the EXISTING OneDrive archive folder, extending the 2026-10-23 zip+manifest+round-trip machinery (STORAGE-README.txt).

    python -m tools.milestone_archive assemble --product lord-z --tag z3k                      # stage + zip + per-file sha manifest into the OneDrive archive folder
    python -m tools.milestone_archive verify   --zip <archive.zip>                             # CLOUD round trip: request online-only, wait for dehydration (= uploaded), re-read (= re-downloaded), sha-match; writes *-cloud-verification.json
    python -m tools.milestone_archive restore-check --zip <archive.zip> [--sample 4]           # isolated-extract sampled entries + the full inventory hash check; writes *-restore-check.json

WHAT AN ARCHIVE HOLDS (the recovery set for one candidate, not a git mirror — tracked records are pinned by git_head):
  * the candidate blend + exported fbx (hash-bound to the export record) and the Build & Test bundle (.vrca + .af-status.json);
  * the bound textures (the successor project's Assets/LordZ/Textures);
  * the EDITABLE Unity content needed to rebuild without a .vrca: Assets (with .meta), Packages, ProjectSettings — never Library (regenerable cache);
  * reconstruction inputs that exist nowhere in git: the corrective-fit npz/bindings/supports under builds/_missions/<product>/cloth-fits;
  * the candidate's inspection-evidence captures (mouthclose/noseclose/hires/face/stills) — diagnosis dumps are excluded (regenerable by the recorded matrix).

A file appearing in the OneDrive folder is NOT upload proof (the folder lives on C:).  `verify` proves the round trip: OneDrive only dehydrates a file it
has uploaded, and reading a dehydrated file streams it back from the cloud; equal hashes on both sides of that cycle are the CLOUD_ROUND_TRIP_VERIFIED
standard the 2026-10-23 record set.  Only after `verify` + `restore-check` may redundant local copies be released (and the archive left online-only).
No deletion happens here at all.

RELEASE OF ONE WORKTREE'S OWN builds/ TREE (2026-11-06; the section at the end of this file)

    python -m tools.milestone_archive release-assemble   --worktree <path> [--worktree <path> ...]   # ONE tree at a time: inventory, reserve staging, zip, FULL verification, cloud round trip, receipt
    python -m tools.milestone_archive release-reverify   --receipt <receipt.json>                    # finish a receipt whose cloud sync had not completed (no re-assembly)
    python -m tools.milestone_archive release-revalidate --receipt <receipt.json>                    # exit 0 = still eligible NOW; non-zero = skip (reasons printed).  Called by the person-run script
    python -m tools.milestone_archive release-status     [--receipts <dir>] [--log <run-log.txt>]    # removed / partial / untouched per tree; reclaim only from measured free space

`restore-check` is SAMPLED (4 members by default): its RESTORE_VERIFIED record is never authority to remove a builds tree.  A release receipt
(`af-builds-release-receipt/1`) carries the complete inventory and passes only when EVERY member was read back from the archive and matched, and the archive
itself made the cloud round trip.  This module still removes no build artifact: the only file it ever deletes is its own unfinished staging archive.  The
removal of a released builds/ directory is `tools/worktree_reclaim.ps1 -IncludeArchivedBuilds`, run by a person, which calls `release-revalidate` for each tree
immediately before removing it."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN = Path(r"C:\Projects\vrchat-avatar-factory")
ONEDRIVE = Path(r"C:\Users\developer\OneDrive\VRChat-Avatar-Factory-Backups")
RECALL_ON_DATA_ACCESS = 0x400000
OFFLINE = 0x1000


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True, timeout=30).stdout.strip()


def _walk(root: Path, arc_prefix: str, skip_dirs=("Library",)):
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in skip_dirs]
        for f in fn:
            p = Path(dp) / f
            yield p, arc_prefix + "/" + p.relative_to(root).as_posix()


def collect(product: str, tag: str) -> list[tuple[Path, str]]:
    avatar = "%s-ship-%s" % (product, tag)
    exp = json.loads((REPO / "avatar-projects" / product / "ship" / ("export-%s.json" % tag)).read_text(encoding="utf-8"))
    out: list[tuple[Path, str]] = []
    blend = Path(exp["source_blend"]) if exp.get("source_blend") else None
    if blend and blend.is_file():
        out.append((blend, "candidate/" + blend.name))
    fbx = Path((exp.get("export") or {}).get("path", "")) if exp.get("export") else None
    if fbx and fbx.is_file():
        out.append((fbx, "candidate/" + fbx.name))
    menu = Path(r"C:\Users\developer\AppData\LocalLow\VRChat\VRChat\Avatars")
    preserve = MAIN / "builds" / "_preserve" / "vrchat-test-bundles-archive"
    for nm in (avatar + ".vrca", avatar + ".vrca.af-status.json"):
        b = menu / nm if (menu / nm).is_file() else preserve / nm                               # a superseded candidate's bundle lives in the preserve archive, not the menu
        if b.is_file():
            out.append((b, "bundle/" + b.name))
    proj = MAIN / "builds" / "_unity" / avatar
    for sub in ("Assets", "Packages", "ProjectSettings"):
        if (proj / sub).is_dir():
            out.extend(_walk(proj / sub, "unity/" + sub))
    fits = REPO / "builds" / "_missions" / product / "cloth-fits"
    if fits.is_dir():
        out.extend(_walk(fits, "reconstruction/cloth-fits"))
    caps = REPO / "builds" / "_avatar" / avatar / "captures"
    if caps.is_dir():
        out.extend(_walk(caps, "evidence/captures"))
    return out


def assemble(product: str, tag: str, out_root: Path) -> Path:
    files = collect(product, tag)
    if not files:
        raise SystemExit("REFUSED: nothing to archive for %s %s" % (product, tag))
    exp = json.loads((REPO / "avatar-projects" / product / "ship" / ("export-%s.json" % tag)).read_text(encoding="utf-8"))
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name = "%s-ship-%s-milestone-%s" % (product, tag, stamp)
    rows, total = [], 0
    staging = Path(tempfile.mkdtemp(prefix="af-archive-")) / (name + ".zip")
    with zipfile.ZipFile(staging, "w", zipfile.ZIP_DEFLATED) as z:
        for p, arc in files:
            b = p.stat().st_size
            rows.append({"as": arc, "original": str(p), "sha256": sha(p), "bytes": b})
            total += b
            z.write(p, arc)
        man = {"schema": "af-milestone-archive/1", "product": product, "tag": tag, "avatar_id": "%s-ship-%s" % (product, tag),
               "candidate_blend_sha256": exp.get("source_sha256"), "fbx_sha256": (exp.get("export") or {}).get("sha256"), "git_head": _git_head(),
               "created_utc": stamp, "files": rows, "totals": {"files": len(rows), "bytes": total}}
        z.writestr(name + ".manifest.json", json.dumps(man, indent=1))
    out_root.mkdir(parents=True, exist_ok=True)
    dest = out_root / (name + ".zip")
    staging.replace(dest)
    man["zip_sha256"] = sha(dest)
    man["zip_bytes"] = dest.stat().st_size
    (out_root / (name + ".manifest.json")).write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"zip": str(dest), "zip_sha256": man["zip_sha256"], "files": len(rows), "content_gb": round(total / 2 ** 30, 2), "zip_gb": round(man["zip_bytes"] / 2 ** 30, 2)}, indent=1))
    return dest


def _attributes(p: Path) -> int:
    out = subprocess.run(["powershell", "-NoProfile", "-Command", "[int](Get-Item -LiteralPath '%s' -Force).Attributes" % str(p)], capture_output=True, text=True, timeout=60).stdout.strip()
    return int(out)


def _onedrive_running() -> bool:
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq OneDrive.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=60).stdout
    return "OneDrive.exe" in out


def _set_online_only(p: Path) -> None:
    subprocess.run(["attrib", "+U", "-P", str(p)], capture_output=True, text=True, timeout=60)


def verify(zp: Path, timeout_s: int = 3600, *, onedrive_running=None, attributes=None, set_online_only=None, read_sha=None, sleep=None, poll_s: float = 15, repo=None, reserve=None) -> dict:
    """The cloud round trip.  Every OneDrive-dependent part can be injected (tests need no OneDrive): `onedrive_running()`, `attributes(path) -> int`,
    `set_online_only(path)`, `read_sha(path)` (the read of the dehydrated file) and `sleep(seconds)`.  The defaults are the real ones."""
    onedrive_running = onedrive_running or _onedrive_running
    attributes = attributes or _attributes
    set_online_only = set_online_only or _set_online_only
    read_sha = read_sha or _read_archive_sha
    sleep = sleep or time.sleep
    if not onedrive_running():
        raise SystemExit("REFUSED: OneDrive.exe is not running: no upload can be verified")
    # ONE reservation covers this whole round trip: the first hash (which downloads an archive that is already online-only), the dehydration and the read back
    # from the cloud (which downloads it again).  It is taken BEFORE the first read and refused without reading (Codex review, 2026-11-06).
    try:
        hold = hydration(zp, repo=repo, reserve=reserve, always=True, restore=False, is_online_only=lambda p: bool(attributes(p) & (RECALL_ON_DATA_ACCESS | OFFLINE)),
                         set_online_only=set_online_only)
        hold.__enter__()
    except HydrationRefused as e:
        raise SystemExit("REFUSED: %s" % e)
    try:
        local_sha = sha(zp)
        size = zp.stat().st_size
        set_online_only(zp)
        t0 = time.time()
        dehydrated = False
        while time.time() - t0 < timeout_s:
            at = attributes(zp)
            if at & (RECALL_ON_DATA_ACCESS | OFFLINE):
                dehydrated = True
                break
            sleep(poll_s)
        if not dehydrated:
            raise SystemExit("REFUSED: OneDrive did not dehydrate %s within %d s: the upload is not finished (or sync is paused); nothing is verified" % (zp.name, timeout_s))
        up_s = time.time() - t0
        try:
            cloud_sha = read_sha(zp)                             # reading a dehydrated file streams it back from the cloud (the default reader reserves that download first)
        except HydrationRefused as e:
            raise SystemExit("REFUSED: %s" % e)
        rec = {"verifiedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "method": "Files-On-Demand round trip: attrib +U -P, waited for dehydration (OneDrive dehydrates only uploaded files), re-read the dehydrated file (recall streams from the cloud), compared SHA-256",
               "sha256_local_before": local_sha, "sha256_after_cloud_recall": cloud_sha, "bytes": size,
               "status": "CLOUD_ROUND_TRIP_VERIFIED" if cloud_sha == local_sha else "MISMATCH",
               "dehydrate_wait_s": round(up_s, 1)}
        outp = zp.with_name(zp.stem + "-cloud-verification.json")
        outp.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
        if rec["status"] != "CLOUD_ROUND_TRIP_VERIFIED":
            raise SystemExit("REFUSED: cloud recall hash mismatch for %s" % zp.name)
        set_online_only(zp)                                      # release the recalled local copy again
        print(json.dumps(rec, indent=1))
        return rec
    finally:
        hold.__exit__(None, None, None)


def restore_check(zp: Path, sample: int = 4) -> dict:
    with zipfile.ZipFile(zp) as z:
        man_name = next(n for n in z.namelist() if n.endswith(".manifest.json"))
        man = json.loads(z.read(man_name))
        rows = man["files"]
        step = max(1, len(rows) // sample)
        picks = rows[::step][:sample]
        tmp = Path(tempfile.mkdtemp(prefix="af-restore-check-"))
        checked = []
        for r in picks:
            z.extract(r["as"], tmp)
            got = sha(tmp / r["as"])
            checked.append({"as": r["as"], "expected": r["sha256"], "got": got, "ok": got == r["sha256"]})
    ok = all(c["ok"] for c in checked)
    rec = {"restoredAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "isolated_dir": str(tmp), "sampled": checked,
           "inventory_files": len(rows), "status": "RESTORE_VERIFIED" if ok else "MISMATCH"}
    outp = zp.with_name(zp.stem + "-restore-check.json")
    outp.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(rec, indent=1))
    if not ok:
        raise SystemExit("REFUSED: restored sample hash mismatch")
    return rec


# ================================================================ release of ONE worktree's own builds/ tree (2026-11-06)
#
# 194 worker worktrees carry a builds/ of their own (class HAS_BUILDS in tools/worktree_reclaim_manifest.py) and had no path to release.  The steps, all of them
# planning / verification / revalidation -- the removal itself is only in the person-run tools/worktree_reclaim.ps1 -IncludeArchivedBuilds:
#
#   assemble_release    inventory of EVERY file (path, bytes, sha256; a link / junction / reparse point is never followed and makes the tree ineligible) ->
#                       protected-artifact check -> factory.storage.reserve() for the staging size (refused => nothing written) -> zip (each member hashed again
#                       while it is written; a missing or changed source file aborts and the unfinished archive is removed) -> FULL verification (every member
#                       streamed back out of the zip and hashed against the inventory; missing / extra / mismatched fails) -> cloud round trip of the archive ->
#                       receipt.  A receipt passes (status FULL_RELEASE_VERIFIED) only on a full verification AND a verified cloud round trip of the same bytes.
#   revalidate_release  everything again at the moment before removal: full receipt, archive present with the receipt's sha256, source tree re-inventoried and
#                       EQUAL to the receipt (any new / changed / missing file => skip), no protected artifact, not locked, no running process naming the tree.
#   release_status      after a run (or an interrupted one): REMOVED / PARTIAL / UNTOUCHED per tree from the files that exist, a partial tree named as restorable
#                       from its archive, and reclaim ONLY from free-space measurements (the run log's, or passed in) -- never a size sum presented as reclaim.
#
# STAGING SPACE: an archive needs roughly its own size on the archive's volume while it exists locally.  ONE worktree is processed at a time; the reservation is held
# while the archive is written; the cloud verification leaves the archive online-only (dehydrated) again, and `release_many` waits for that before the next
# worktree starts, so the staging space of one tree is given back before the next one needs it.
#
# WHAT THE RELEASE DOES TO RECORDS: the whole builds/ tree goes into the archive, records (.json/.log/.md) included; after a person removes the local tree those
# records exist in the archive only.  The receipt counts them (`inventory.record_files`) so that is visible before anybody removes anything.
RELEASE_SCHEMA = "af-builds-release-receipt/1"
RELEASE_OK = "FULL_RELEASE_VERIFIED"
RELEASE_ROOT = ONEDRIVE / "worktree-builds"
RECEIPT_SUFFIX = ".release-receipt.json"
ARC_PREFIX = "builds/"
RECORD_SUFFIXES = (".json", ".jsonl", ".log", ".md", ".sha256")
GB = 2 ** 30
REPARSE_POINT = 0x400
HEX64 = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
PROTECTED_DIR = re.compile(r"^_?(vault|preserve|references?|blueprints?)$|reference[-_ ]?pack|blueprint[-_ ]?pack")
PROTECTED_COVERS = ("CONSERVATIVE, by content and by place.  (1) any non-empty file whose sha256 is named anywhere in a tracked product record "
                    "(avatar-projects/<id>/**/*.json of the checkout that runs this tool: candidate-rulings.json, PROJECT.json, the ship pointers and export "
                    "records, design / reference / generation / approval records) -- that covers ruled candidates, current and earlier reported candidates and "
                    "hash-bound reference packs, and over-protects (a superseded trial named in an evidence record is refused too); (2) any file under a "
                    "directory named _vault, _preserve, reference(s), blueprint(s) or *reference-pack* / *blueprint-pack*; (3) any file under a directory named "
                    "like a project factory.storage.retention_keep keeps (newest retained successor, its rollback parent, the open plan's candidate).  NOT "
                    "covered: a protected artifact that no tracked record names by hash and that sits under none of those directory names; records of the "
                    "worktree's own unmerged branch; rulings Gary gave that are recorded nowhere.")
LOG_LINE = re.compile(r'builds-remove-(start|end) path="([^"]*)" free_bytes=(\d+)(?: result=(\S+))?')


class ReleaseRefused(RuntimeError):
    """A builds tree that may not be archived for release (or a staging refusal).  Nothing is left behind: no archive, no receipt."""


def _lp(p) -> str:
    """Extended-length form of an absolute path (Unity Library caches are deeper than MAX_PATH)."""
    s = os.path.abspath(str(p))
    return s if os.name != "nt" or s.startswith("\\\\") else "\\\\?\\" + s


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _same_path(a, b) -> bool:
    return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


def _sha_n(path: str) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def inventory(builds, *, hashes: bool = True) -> dict:
    """{files: [{path, bytes, sha256}], links: [...], unreadable: [...]} for EVERY entry under `builds`, sorted by path (posix, relative).

    A symlink, a directory junction or any other reparse point is recorded in `links` and never followed or hashed: a junction onto the canonical builds/ would
    otherwise make the 200 GB runtime tree look like this worktree's own.  `hashes=False` is the cheap form (paths and sizes) the planner uses."""
    base = os.path.abspath(str(builds))
    files, links, unreadable = [], [], []
    stack = [""]
    while stack:
        rel = stack.pop()
        try:
            it = os.scandir(_lp(os.path.join(base, rel.replace("/", os.sep)) if rel else base))
        except OSError as e:
            unreadable.append("%s: %s" % (rel or ".", e.__class__.__name__))
            continue
        with it:
            for e in it:
                r = rel + "/" + e.name if rel else e.name
                try:
                    st = e.stat(follow_symlinks=False)
                    if e.is_symlink() or (getattr(st, "st_file_attributes", 0) & REPARSE_POINT) or (hasattr(e, "is_junction") and e.is_junction()):
                        links.append(r)
                    elif e.is_dir(follow_symlinks=False):
                        stack.append(r)
                    elif e.is_file(follow_symlinks=False):
                        if hashes:
                            digest, n = _sha_n(e.path)
                            files.append({"path": r, "bytes": n, "sha256": digest})
                        else:
                            files.append({"path": r, "bytes": st.st_size})
                    else:
                        unreadable.append(r + ": not a regular file")
                except OSError as ex:
                    unreadable.append("%s: %s" % (r, ex.__class__.__name__))
    files.sort(key=lambda x: x["path"])
    return {"files": files, "links": sorted(links), "unreadable": sorted(unreadable)}


def inventory_digest(rows) -> str:
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda x: x["path"]):
        h.update(("%s\t%d\t%s\n" % (r["path"], int(r["bytes"]), r["sha256"])).encode("utf-8"))
    return h.hexdigest()


def inventory_diff(receipt_rows, now_rows, *, sizes_only: bool = False) -> dict:
    """{new, changed, missing}: paths present now and not in the receipt, paths whose bytes (size or sha256) differ, paths the receipt lists that are gone."""
    a = {r["path"]: r for r in receipt_rows}
    b = {r["path"]: r for r in now_rows}
    changed = sorted(p for p in set(a) & set(b) if int(a[p]["bytes"]) != int(b[p]["bytes"]) or (not sizes_only and a[p].get("sha256") != b[p].get("sha256")))
    return {"new": sorted(set(b) - set(a)), "changed": changed, "missing": sorted(set(a) - set(b))}


def worktree_registration(wt) -> dict | None:
    """{locked, is_main} for exactly this path from `git worktree list --porcelain`; None when git cannot answer or the path is not a registered worktree."""
    from tools import worktree_reclaim_manifest as W
    try:
        r = W.git("worktree", "list", "--porcelain", cwd=str(wt))
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    for i, block in enumerate(r.stdout.strip().split("\n\n")):
        d = {}
        for line in block.split("\n"):
            k, _, v = line.partition(" ")
            d[k] = v
        if d.get("worktree") and _same_path(Path(d["worktree"]).resolve(), Path(wt).resolve()):
            return {"locked": "locked" in d, "is_main": i == 0, "lock_reason": d.get("locked") or None}
    return None


def _source_identity(wt: Path) -> dict:
    from tools import worktree_reclaim_manifest as W
    try:
        head = W.git("rev-parse", "HEAD", cwd=str(wt))
        br = W.git("symbolic-ref", "-q", "HEAD", cwd=str(wt))
    except (OSError, subprocess.SubprocessError) as e:
        raise ReleaseRefused("git cannot read %s (%s)" % (wt, e.__class__.__name__)) from e
    if head.returncode != 0 or not head.stdout.strip():
        raise ReleaseRefused("not a git checkout (git rev-parse HEAD failed): %s" % wt)
    return {"worktree": str(wt), "branch": br.stdout.strip() if br.returncode == 0 and br.stdout.strip() else None, "head": head.stdout.strip(), "builds": str(wt / "builds")}


def protected_members(repo, rows) -> dict:
    """Is anything the retention rule protects inside this inventory?  {ok, found[{path, why}], found_count, errors, covers}.  What it covers and what it does
    not is PROTECTED_COVERS (carried in every receipt).  A record that cannot be read, or a retention_keep that fails, is an error and `ok` is False: an
    unknown protected set protects everything."""
    repo = Path(repo)
    by_hash, kept, errors = {}, {}, []
    ap = repo / "avatar-projects"
    for proj in sorted(p for p in ap.iterdir() if p.is_dir()) if ap.is_dir() else []:
        for f in sorted(proj.rglob("*.json")):
            try:
                text = f.read_text(encoding="utf-8", errors="replace").lower()
            except OSError as e:
                errors.append("%s unreadable (%s)" % (f.relative_to(repo).as_posix(), e.__class__.__name__))
                continue
            for h in HEX64.findall(text):
                by_hash.setdefault(h, f.relative_to(repo).as_posix())
        try:
            from factory import storage as S
            for name, why in S.retention_keep(repo, proj.name)["why"].items():
                kept.setdefault(name.lower(), "%s (%s)" % (why, proj.name))
        except Exception as e:  # noqa: BLE001 - the kept set could not be derived: say so, never assume it is empty
            errors.append("factory.storage.retention_keep(%s) failed: %s: %s" % (proj.name, e.__class__.__name__, e))
    found = []
    for r in rows:
        why = None
        if int(r.get("bytes") or 0) > 0 and r.get("sha256") in by_hash:
            why = "its sha256 is named in " + by_hash[r["sha256"]]
        else:
            for c in r["path"].split("/")[:-1]:
                if PROTECTED_DIR.search(c.lower()):
                    why = "inside the protected directory %r (vault / preserve / reference pack)" % c
                elif c.lower() in kept:
                    why = "inside the kept project %r: %s" % (c, kept[c.lower()])
                if why:
                    break
        if why:
            found.append({"path": r["path"], "why": why})
    return {"ok": not found and not errors, "found": found[:50], "found_count": len(found), "errors": errors, "covers": PROTECTED_COVERS}


def verify_release_archive(zp, rows, manifest_member=None) -> dict:
    """FULL verification: every inventory member is streamed out of the zip (nothing is extracted to disk) and hashed against the inventory.  A member the
    inventory lists and the archive lacks, a member the archive holds and the inventory does not list (the one manifest member aside), a duplicate member, or
    any size / sha256 difference fails.  {mode: FULL, sampled: False, members_expected, members_checked, missing, extra, mismatched, ok}."""
    expected = {ARC_PREFIX + r["path"]: r for r in rows}
    missing, extra, mismatched, checked = [], [], [], 0
    out = {"mode": "FULL", "sampled": False, "members_expected": len(expected),
           "method": "every inventory member streamed from the zip and its SHA-256 and size compared with the source inventory; member names compared both ways"}
    try:
        with zipfile.ZipFile(zp) as z:
            seen = set()
            for n in z.namelist():
                if n in seen:
                    extra.append(n + " (duplicate member)")
                elif n not in expected and n != manifest_member:
                    extra.append(n)
                seen.add(n)
            for n in sorted(expected):
                r = expected[n]
                if n not in seen:
                    missing.append(r["path"])
                    continue
                checked += 1
                try:
                    h, size = hashlib.sha256(), 0
                    with z.open(n) as f:
                        for b in iter(lambda: f.read(8 << 20), b""):
                            h.update(b)
                            size += len(b)
                    if h.hexdigest() != r["sha256"] or size != int(r["bytes"]):
                        mismatched.append({"path": r["path"], "expected": r["sha256"], "got": h.hexdigest(), "bytes_expected": int(r["bytes"]), "bytes_got": size})
                except Exception as e:  # noqa: BLE001 - a member that cannot be read back (CRC, truncated stream, bad deflate) is a failed member
                    mismatched.append({"path": r["path"], "expected": r["sha256"], "got": None, "problem": "unreadable member: %s" % e.__class__.__name__})
    except (zipfile.BadZipFile, OSError) as e:
        out.update({"members_checked": checked, "missing": missing[:50], "extra": extra[:50], "mismatched": mismatched[:50], "ok": False, "problem": "archive unreadable: %s: %s" % (e.__class__.__name__, e)})
        return out
    out.update({"members_checked": checked, "missing": missing[:50], "missing_count": len(missing), "extra": extra[:50], "extra_count": len(extra),
                "mismatched": mismatched[:50], "mismatched_count": len(mismatched),
                "ok": not missing and not extra and not mismatched and checked == len(expected)})
    return out


def receipt_problems(doc) -> list:
    """Why this document is NOT a passing full release receipt ([] when it is).  Structure only: whether it is still true NOW is `revalidate_release`."""
    if not isinstance(doc, dict) or doc.get("schema") != RELEASE_SCHEMA:
        return ["not a builds release receipt (schema %r): a sampled restore-check or a cloud-verification record is never authority to remove a builds tree"
                % (doc.get("schema") if isinstance(doc, dict) else type(doc).__name__)]
    out = []
    inv, ver, cloud, arc, src = (doc.get(k) or {} for k in ("inventory", "verification", "cloud", "archive", "source"))
    files = inv.get("files")
    if doc.get("status") != RELEASE_OK:
        out.append("status is %r, not %s" % (doc.get("status"), RELEASE_OK))
    if not isinstance(files, list) or not files:
        out.append("the receipt carries no inventory")
        files = []
    else:
        try:
            digest = inventory_digest(files)
        except (KeyError, TypeError, ValueError):
            digest = None
        if inv.get("count") != len(files) or digest is None or inv.get("sha256") != digest:
            out.append("the inventory does not match its own count / digest (truncated or edited)")
    if ver.get("mode") != "FULL" or ver.get("sampled") is not False:
        out.append("the verification is not a FULL verification (mode %r, sampled %r)" % (ver.get("mode"), ver.get("sampled")))
    if ver.get("ok") is not True or ver.get("missing") or ver.get("extra") or ver.get("mismatched"):
        out.append("the full verification did not pass")
    if ver.get("members_checked") != len(files) or ver.get("members_expected") != len(files):
        out.append("the verification checked %r of %d inventory members" % (ver.get("members_checked"), len(files)))
    sha_ok = isinstance(arc.get("sha256"), str) and HEX64.fullmatch(arc["sha256"]) is not None
    if not sha_ok or not arc.get("path"):
        out.append("the receipt names no archive path / sha256")
    if cloud.get("status") != "CLOUD_ROUND_TRIP_VERIFIED" or not sha_ok or cloud.get("sha256_after_cloud_recall") != arc.get("sha256") or cloud.get("sha256_local_before") != arc.get("sha256"):
        out.append("the cloud round trip is not verified for this archive's bytes (status %r)" % cloud.get("status"))
    if (doc.get("protected_check") or {}).get("ok") is not True:
        out.append("the protected-artifact check did not pass when the receipt was made")
    if not (src.get("worktree") and src.get("builds") and src.get("head")):
        out.append("the receipt does not identify its source (worktree, builds, head)")
    return out


def _is_online_only(p) -> bool:
    try:
        return bool(_attributes(Path(p)) & (RECALL_ON_DATA_ACCESS | OFFLINE))
    except (ValueError, OSError, subprocess.SubprocessError):
        return False


def _run_cloud(zp: Path, cloud_verify) -> dict:
    try:
        with contextlib.redirect_stdout(sys.stderr):                      # verify() prints its record; a caller's stdout stays its own
            rec = (cloud_verify or verify)(zp)
    except SystemExit as e:                                               # verify() refuses with SystemExit: sync not finished, OneDrive not running, recall mismatch
        return {"status": "NOT_VERIFIED", "why": str(e.code if e.code is not None else e)}
    return rec if isinstance(rec, dict) else {"status": "NOT_VERIFIED", "why": "the cloud verification returned no record"}


def _finish_receipt(doc: dict, zp: Path, rows, cloud_verify, is_online_only, *, repo=None, hydrate_reserve=None) -> dict:
    """The verification half shared by assemble_release and reverify_release: archive hash, FULL verification (while the archive is local), then the cloud round trip."""
    arc = doc["archive"]
    problems = []
    try:
        # one hold from before the first read to the end of the cloud round trip: the hash, the member read-back and the round trip never run unreserved, and the
        # archive is not dehydrated between a guarded hash and the member pass
        with hydration(zp, repo=repo, reserve=hydrate_reserve, is_online_only=is_online_only, always=True):
            got = sha(zp)
            if arc.get("sha256") and got != arc["sha256"]:
                problems.append("the archive's bytes changed since it was assembled (sha256 %s, was %s)" % (got, arc["sha256"]))
            arc.update({"sha256": arc.get("sha256") or got, "bytes": zp.stat().st_size})
            doc["verification"] = verify_release_archive(zp, rows, arc.get("manifest_member"))
            if not doc["verification"]["ok"]:
                problems.append("FULL verification failed: %d missing, %d extra, %d mismatched (%s)" % (len(doc["verification"]["missing"]), len(doc["verification"]["extra"]),
                                len(doc["verification"]["mismatched"]), doc["verification"].get("problem") or "see verification"))
                doc["cloud"] = {"status": "NOT_ATTEMPTED", "why": "the archive failed its full verification"}
            elif problems:
                doc["cloud"] = {"status": "NOT_ATTEMPTED", "why": problems[0]}
            else:
                doc["cloud"] = _run_cloud(zp, cloud_verify)
                if doc["cloud"].get("status") != "CLOUD_ROUND_TRIP_VERIFIED":
                    problems.append("cloud round trip not verified: %s" % (doc["cloud"].get("why") or doc["cloud"].get("status")))
                elif doc["cloud"].get("sha256_after_cloud_recall") != arc["sha256"] or doc["cloud"].get("sha256_local_before") != arc["sha256"]:
                    problems.append("the cloud round trip verified other bytes than the archive that was fully verified")
                arc["online_only_after_verification"] = bool((is_online_only or _is_online_only)(zp))
    except HydrationRefused as e:
        problems = [str(e)]
        doc["verification"] = {"ok": False, "missing": [], "extra": [], "mismatched": [], "problem": "the archive was not read: %s" % e}
        doc["cloud"] = {"status": "NOT_ATTEMPTED", "why": str(e)}
    doc["problems"] = problems
    doc["status"] = RELEASE_OK if not problems else "NOT_VERIFIED"
    doc.setdefault("attempts", []).append({"utc": _utc(), "status": doc["status"], "problems": list(problems)})
    leftover = receipt_problems(doc)
    if doc["status"] == RELEASE_OK and leftover:                          # belt and braces: a receipt is never written as passing unless it reads back as passing
        doc["status"], doc["problems"] = "NOT_VERIFIED", leftover
    return doc


def _write_receipt(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")


def assemble_release(worktree, out_root=None, *, repo=None, measured=None, reserve=None, cloud_verify=None, is_online_only=None, protected=None, staging_dir=None) -> dict:
    """Archive ONE worktree's builds/ tree and write its release receipt.  Returns the receipt (with `receipt_path`); its status is FULL_RELEASE_VERIFIED only
    when every member was read back and matched and the cloud round trip verified the same archive bytes.  Raises ReleaseRefused -- with nothing written --
    for a tree that may not be released (canonical checkout, link inside, protected artifact, unreadable file) and when the staging reservation is refused.

    Injectable for tests: `measured` (factory.storage measurement), `reserve` (default factory.storage.reserve), `cloud_verify(zip) -> record` (default `verify`),
    `is_online_only(zip)`, `protected(repo, rows)`, `staging_dir`."""
    from factory import storage as S
    from tools import worktree_reclaim_manifest as W
    wt = Path(worktree).resolve()
    out_root = Path(out_root) if out_root else RELEASE_ROOT
    repo = Path(repo) if repo else REPO
    reg = worktree_registration(wt)
    if reg is None:
        raise ReleaseRefused("%s is not a registered git worktree (or git could not answer)" % wt)
    if reg["is_main"]:
        raise ReleaseRefused("%s is the canonical checkout: it owns the single runtime builds/ tree, which is never released" % wt)
    if _same_path(wt, REPO):
        raise ReleaseRefused("%s is the checkout running this tool" % wt)
    builds = wt / "builds"
    if W.is_link(builds):
        raise ReleaseRefused("%s is a link / junction: it is not this worktree's own tree" % builds)
    if not builds.is_dir():
        raise ReleaseRefused("%s has no builds/ directory" % wt)
    for inside in (out_root, Path(staging_dir) if staging_dir else None):
        if inside is not None and (_same_path(inside, wt) or os.path.normcase(os.path.abspath(str(inside))).startswith(os.path.normcase(str(wt)) + os.sep)):
            raise ReleaseRefused("the archive / staging folder %s is inside the worktree being released" % inside)
    ident = _source_identity(wt)
    inv = inventory(builds)
    if inv["links"]:
        raise ReleaseRefused("ineligible: %d link(s) / junction(s) / reparse point(s) inside the tree are never followed (first: %s)" % (len(inv["links"]), inv["links"][0]))
    if inv["unreadable"]:
        raise ReleaseRefused("ineligible: %d entr(ies) could not be read (first: %s)" % (len(inv["unreadable"]), inv["unreadable"][0]))
    rows = inv["files"]
    if not rows:
        raise ReleaseRefused("%s holds no files: nothing to archive" % builds)
    prot = (protected or protected_members)(repo, rows)
    if not prot["ok"]:
        first = prot["found"][0] if prot.get("found") else {"path": "-", "why": "; ".join(prot.get("errors") or ["unknown"])}
        raise ReleaseRefused("ineligible: %d protected artifact(s) inside (first: %s -- %s)" % (prot.get("found_count", len(prot.get("found") or [])), first["path"], first["why"]))
    total = sum(r["bytes"] for r in rows)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name = "wt-builds-%s-%s-%s" % (re.sub(r"[^A-Za-z0-9._-]+", "_", wt.name), ident["head"][:8], stamp)
    member = name + ".manifest.json"
    man = json.dumps({"schema": "af-builds-release-archive/1", "name": name, "source": ident, "created_utc": stamp, "prefix": ARC_PREFIX,
                      "files": [{"as": ARC_PREFIX + r["path"], "sha256": r["sha256"], "bytes": r["bytes"]} for r in rows], "totals": {"files": len(rows), "bytes": total}}, indent=1)
    need_gb = (total * 1.01 + len(man) + (1 << 20)) / GB                   # deflate can exceed its input slightly on incompressible data
    try:
        res = (reserve or S.reserve)(repo, "builds-release:" + wt.name, need_gb, measured=measured)
    except S.StorageRefused as e:
        raise ReleaseRefused("staging refused, nothing written: %s" % e) from e
    stage = Path(staging_dir) if staging_dir else Path(tempfile.mkdtemp(prefix="af-release-"))
    partial = stage / (name + ".zip.partial")
    dest = out_root / (name + ".zip")
    try:
        stage.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
            z.writestr(member, man)                                        # first, so the archive describes itself
            for r in rows:
                src = _lp(os.path.join(str(builds), r["path"].replace("/", os.sep)))
                try:
                    zi = zipfile.ZipInfo.from_file(src, ARC_PREFIX + r["path"], strict_timestamps=False)
                    zi.filename = ARC_PREFIX + r["path"]
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    h, n = hashlib.sha256(), 0
                    with open(src, "rb") as f, z.open(zi, "w", force_zip64=True) as dst:
                        for b in iter(lambda: f.read(8 << 20), b""):
                            h.update(b)
                            n += len(b)
                            dst.write(b)
                except OSError as e:
                    raise ReleaseRefused("a source file went missing or unreadable during assembly: %s (%s); the unfinished archive was removed" % (r["path"], e.__class__.__name__)) from e
                if h.hexdigest() != r["sha256"] or n != r["bytes"]:
                    raise ReleaseRefused("a source file changed during assembly: %s; the unfinished archive was removed" % r["path"])
        out_root.mkdir(parents=True, exist_ok=True)
        try:
            partial.replace(dest)
        except OSError as e:
            raise ReleaseRefused("the staging folder %s and the archive folder %s are not on one volume (%s): pass a staging folder on the archive's volume" % (stage, out_root, e.__class__.__name__)) from e
    except BaseException:
        with contextlib.suppress(OSError):
            partial.unlink()                                               # this tool's own unfinished archive; never a build artifact
        raise
    finally:
        res.release()
        if not staging_dir:
            with contextlib.suppress(OSError):
                stage.rmdir()
    doc = {"schema": RELEASE_SCHEMA, "status": "NOT_VERIFIED", "made_utc": _utc(), "name": name, "source": ident,
           "inventory": {"count": len(rows), "bytes": total, "sha256": inventory_digest(rows), "record_files": sum(1 for r in rows if r["path"].lower().endswith(RECORD_SUFFIXES)), "files": rows},
           "archive": {"path": str(dest), "sha256": None, "manifest_member": member},
           "protected_check": {k: prot.get(k) for k in ("ok", "found_count", "errors", "covers")},
           "staging": {"need_gb": round(need_gb, 4), "reservation": getattr(res, "record", {}).get("id"), "assessment": getattr(res, "record", {}).get("assessment"),
                       "policy": "one worktree at a time; the reservation is held while the archive is written; the archive is left online-only after cloud verification before the next worktree starts"},
           "boundary": "This receipt authorises nothing by itself.  A person runs tools/worktree_reclaim.ps1 -IncludeArchivedBuilds, which calls `release-revalidate` for this "
                       "tree immediately before removing ONLY its builds/ directory.  After removal the tree's records (.json/.log/.md: inventory.record_files) exist in the archive only."}
    _finish_receipt(doc, dest, rows, cloud_verify, is_online_only, repo=repo,
                    hydrate_reserve=lambda owner, need: (reserve or S.reserve)(repo, owner, need, measured=measured))
    receipt = out_root / (name + RECEIPT_SUFFIX)
    _write_receipt(receipt, doc)
    return dict(doc, receipt_path=str(receipt))


def reverify_release(receipt_path, *, cloud_verify=None, is_online_only=None, repo=None, reserve=None, measured=None) -> dict:
    """Finish (or re-check) a receipt without re-assembling: the archive must still be the bytes the receipt names; the FULL verification and the cloud round
    trip run again and the receipt is rewritten with the outcome appended to `attempts`.  For a receipt left NOT_VERIFIED because the cloud sync had not finished."""
    path = Path(receipt_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != RELEASE_SCHEMA:
        raise ReleaseRefused("not a builds release receipt: %s" % path)
    zp = Path((doc.get("archive") or {}).get("path") or "")
    if not zp.is_file():
        raise ReleaseRefused("the archive is not present: %s" % zp)
    from factory import storage as _st
    hydrate = (lambda owner, need: reserve(repo or REPO, owner, need, measured=measured)) if reserve is not None else \
              ((lambda owner, need: _st.reserve(repo or REPO, owner, need, measured=measured)) if (repo is not None or measured is not None) else None)
    _finish_receipt(doc, zp, (doc.get("inventory") or {}).get("files") or [], cloud_verify, is_online_only, repo=repo, hydrate_reserve=hydrate)
    _write_receipt(path, doc)
    return dict(doc, receipt_path=str(path))


def load_receipts(dirs) -> list:
    """[(path, document)] of every *.release-receipt.json directly under the given folders (unreadable files are skipped: no receipt, no offer)."""
    out = []
    for d in dirs or []:
        d = Path(d)
        for f in sorted(d.glob("*" + RECEIPT_SUFFIX)) if d.is_dir() else []:
            try:
                out.append((str(f), json.loads(f.read_text(encoding="utf-8"))))
            except (OSError, ValueError):
                continue
    return out


def receipt_live_problems(doc) -> list:
    """The CHEAP joins of a receipt against the live tree (no hashing): archive present, source worktree and builds/ present and not a link, HEAD unchanged,
    paths and sizes equal to the receipt.  Used by the planner and as the first phase of `revalidate_release`."""
    from tools import worktree_reclaim_manifest as W
    out = []
    src, arc = doc.get("source") or {}, doc.get("archive") or {}
    wt, builds = Path(src.get("worktree") or ""), Path(src.get("builds") or "")
    if not arc.get("path") or not os.path.isfile(arc["path"]):
        out.append("the archive is not present: %s" % arc.get("path"))
    if not _same_path(builds, wt / "builds"):
        out.append("the receipt's builds path is not <worktree>/builds")
    if not wt.is_dir():
        return out + ["the worktree is gone: %s" % wt]
    if _same_path(wt, REPO):
        out.append("the worktree is the checkout running this tool")
    if W.is_link(builds):
        return out + ["builds/ is a link / junction now"]
    if not builds.is_dir():
        return out + ["the builds directory is gone: %s" % builds]
    try:
        head = _source_identity(wt)["head"]
    except ReleaseRefused as e:
        head = None
        out.append(str(e))
    if head and head != src.get("head"):
        out.append("HEAD moved since the receipt (%s, receipt %s): the worktree was used" % (head[:12], str(src.get("head"))[:12]))
    quick = inventory(builds, hashes=False)
    if quick["links"]:
        out.append("%d link(s) / junction(s) inside the tree now (first: %s)" % (len(quick["links"]), quick["links"][0]))
    if quick["unreadable"]:
        out.append("%d unreadable entr(ies) inside the tree now (first: %s)" % (len(quick["unreadable"]), quick["unreadable"][0]))
    d = inventory_diff((doc.get("inventory") or {}).get("files") or [], quick["files"], sizes_only=True)
    if any(d.values()):
        out.append(_diff_reason(d, doc))
    return out


def _diff_reason(d: dict, doc: dict) -> str:
    n = (doc.get("inventory") or {}).get("count")
    first = (d["new"] or d["changed"] or d["missing"])[0]
    s = "the source tree no longer equals the receipt: %d new, %d changed, %d missing of %s (first: %s)" % (len(d["new"]), len(d["changed"]), len(d["missing"]), n, first)
    if d["missing"] and not d["new"] and not d["changed"]:
        s += "; PARTIALLY REMOVED or files deleted -- restorable from %s" % (doc.get("archive") or {}).get("path")
    return s


class HydrationRefused(OSError):
    """Reading an online-only archive would download it, and the disk budget has no room for that download: nothing was read."""


_HYDRATED = {}                                                             # archive path -> depth: an archive already covered by an outer hold in this process


@contextlib.contextmanager
def hydration(zp, *, repo=None, reserve=None, is_online_only=None, set_online_only=None, always=False, restore=True):
    """ONE reservation lifetime for every read of one archive.  Reading an online-only OneDrive file downloads it and occupies its full size while it is read, so that
    size is reserved through the shared budget BEFORE the first read; when the budget refuses, HydrationRefused is raised and nothing has been read.  The hold lasts
    until the block ends (hash, member read-back and cloud round trip all inside it); then the file is set online-only again if that is how it was found (`restore`)
    and the reservation is released.  Nested use for the same archive adds nothing and ends nothing: the outer hold covers it.  `always` reserves even for a file
    that is local now (a cloud round trip will download it again).  Yields whether the archive was online-only on entry."""
    zp = Path(zp)
    key = os.path.normcase(os.path.abspath(str(zp)))
    if key in _HYDRATED:
        _HYDRATED[key] += 1
        try:
            yield False
        finally:
            _HYDRATED[key] -= 1
        return
    was = bool((is_online_only or _is_online_only)(zp))
    hold = None
    if was or always:
        size_gb = zp.stat().st_size / 2 ** 30
        if reserve is None:
            from factory import storage as _st
            reserve = lambda owner, need: _st.reserve(repo or REPO, owner, need)  # noqa: E731
        try:
            hold = reserve("hydrate archive %s to verify it" % zp.name, size_gb)
        except Exception as e:  # noqa: BLE001 - StorageRefused, or a budget that cannot be read: either way no download starts
            raise HydrationRefused("reading the archive %s can download %.2f GB and the disk budget refuses it (%s); nothing was read" % (zp.name, size_gb, e)) from e
    _HYDRATED[key] = 1
    try:
        yield was
    finally:
        _HYDRATED.pop(key, None)
        if was and restore:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                (set_online_only or _set_online_only)(zp)
        if hold is not None:
            hold.release()


def _read_archive_sha(zp, *, repo=None, reserve=None, is_online_only=None, set_online_only=None, read=None) -> str:
    """Hash the archive by reading it, inside a hydration hold (see `hydration`): reserved before the read, refused without reading, online-only again afterwards."""
    zp = Path(zp)
    with hydration(zp, repo=repo, reserve=reserve, is_online_only=is_online_only, set_online_only=set_online_only):
        return (read or sha)(zp)


def revalidate_release(receipt, *, repo=None, read_sha=None, command_lines=None, registration=None, protected=None) -> dict:
    """Is this tree STILL eligible, at this moment?  {ok, reasons[...]}.  The person-run script calls this for each tree immediately before removing it.

    Re-checked now: the receipt is a passing FULL receipt; the archive is present and its sha256 (read through `read_sha`, default: read the file, which recalls
    a dehydrated one) equals the receipt; the source tree, re-inventoried with hashes, equals the receipt EXACTLY (a new, changed or missing file refuses); no
    link inside; no protected artifact inside (`protected`, default `protected_members` against the current records); the worktree is registered, is not the
    canonical checkout and is not locked; HEAD has not moved; no running process names the tree (an unreadable process list refuses).  The two expensive reads
    (archive, source hashes) are skipped once a cheap check has already refused.

    Not closed: the instant between this answer and the removal, and a process that uses the tree without naming it on its command line."""
    from tools import worktree_reclaim_manifest as W
    path = None
    if isinstance(receipt, dict):
        doc = receipt
    else:
        path = Path(receipt)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return {"schema": "af-builds-release-revalidation/1", "ok": False, "reasons": ["the receipt cannot be read: %s (%s)" % (path, e.__class__.__name__)], "receipt": str(path), "checked_utc": _utc()}
    repo = Path(repo) if repo else REPO
    src, arc = (doc.get("source") or {}, doc.get("archive") or {}) if isinstance(doc, dict) else ({}, {})
    out = {"schema": "af-builds-release-revalidation/1", "receipt": str(path) if path else None, "worktree": src.get("worktree"), "builds": src.get("builds"), "archive": arc.get("path")}
    reasons = ["receipt: " + p for p in receipt_problems(doc)]
    if not reasons:
        wt = Path(src["worktree"])
        reasons += receipt_live_problems(doc)
        reg = (registration or worktree_registration)(wt) if wt.is_dir() else None
        if reg is None:
            reasons.append("the worktree is not a registered git worktree, or its lock state could not be read")
        else:
            if reg.get("is_main"):
                reasons.append("the worktree is the canonical checkout: its builds/ is the runtime tree")
            if reg.get("locked"):
                reasons.append("the worktree is locked (%s)" % (reg.get("lock_reason") or "no reason given"))
        cmds = W.process_command_lines() if command_lines is None else command_lines
        low = str(wt).lower()
        if cmds == "unknown":
            reasons.append("the process list could not be read: the tree counts as in use")
        elif low in cmds or low.replace("\\", "/") in cmds:
            reasons.append("a running process names the tree")
    if not reasons:
        got = None
        try:
            got = (read_sha or _read_archive_sha)(Path(arc["path"]))
        except HydrationRefused as e:
            reasons.append(str(e))
        except OSError as e:
            got = "unreadable (%s)" % e.__class__.__name__
        if got is not None and got != arc["sha256"]:
            reasons.append("the archive's bytes do not match the receipt (sha256 %s, receipt %s)" % (got, arc["sha256"]))
    if not reasons:
        inv = inventory(Path(src["builds"]))
        out["inventory_files_now"] = len(inv["files"])
        if inv["links"]:
            reasons.append("%d link(s) / junction(s) inside the tree (first: %s)" % (len(inv["links"]), inv["links"][0]))
        if inv["unreadable"]:
            reasons.append("%d unreadable entr(ies) inside the tree (first: %s)" % (len(inv["unreadable"]), inv["unreadable"][0]))
        d = inventory_diff(doc["inventory"]["files"], inv["files"])
        if any(d.values()):
            reasons.append(_diff_reason(d, doc))
        prot = (protected or protected_members)(repo, inv["files"])
        if not prot["ok"]:
            first = prot["found"][0] if prot.get("found") else {"path": "-", "why": "; ".join(prot.get("errors") or ["unknown"])}
            reasons.append("protected artifact inside (%d; first: %s -- %s)" % (prot.get("found_count", 0), first["path"], first["why"]))
    out.update({"ok": not reasons, "reasons": reasons, "checked_utc": _utc()})
    return out


def parse_run_log(text: str) -> dict:
    """{normalised builds path: {free_bytes_before, free_bytes_after, result}} from the person-run script's log lines
    (`builds-remove-start path="..." free_bytes=N` / `builds-remove-end path="..." free_bytes=N result=...`).  The last run of a path wins."""
    out = {}
    for kind, p, free, result in LOG_LINE.findall(text or ""):
        key = os.path.normcase(os.path.abspath(p))
        if kind == "start":
            out[key] = {"free_bytes_before": int(free), "free_bytes_after": None, "result": None}
        else:
            out.setdefault(key, {"free_bytes_before": None, "free_bytes_after": None, "result": None}).update({"free_bytes_after": int(free), "result": result or None})
    return out


def is_record(path: str) -> bool:
    """A manifest or evidence record (.json / .jsonl / .log / .md / .sha256).  The retention rule keeps the records of every run: a release never removes them."""
    return str(path).lower().endswith(RECORD_SUFFIXES)


def removal_list(receipt) -> list:
    """The absolute paths a release may remove from ONE tree: the inventory's files that are NOT records.  Records and the directory structure stay on disk, so the
    run's manifests, logs and hash lists remain readable where they were; only the disposable outputs (binaries, renders, caches) go, and they are in the archive."""
    doc = receipt if isinstance(receipt, dict) else json.loads(Path(receipt).read_text(encoding="utf-8"))
    builds = str((doc.get("source") or {}).get("builds") or "")
    return [os.path.join(builds, r["path"].replace("/", os.sep)) for r in (doc.get("inventory") or {}).get("files") or [] if builds and not is_record(r["path"])]


def release_status(receipts, *, measurements=None, free_bytes=None) -> dict:
    """After a release run, or an interrupted one: per receipt, is the tree REMOVED (every disposable file of the inventory is gone; its records are still there),
    PARTIAL (some disposable files are gone, some remain) or UNTOUCHED (every inventory file is present)?  A partial or removed tree names the archive it is
    restorable from.  `records_missing` counts record files that are no longer on disk: a release never removes them, so any is reported, not hidden.

    Reclaim is reported ONLY from free-space measurements: `measurements` ({builds path: {free_bytes_before, free_bytes_after}}, e.g. `parse_run_log` of the
    script's log) gives `measured_free_space_change_bytes` per tree; without both readings the tree is UNMEASURED and no number is given.  The inventory's byte
    sum is never presented as reclaim.  `free_bytes` (default: measured now on the first tree's volume) is a reading, not a reclaim."""
    meas = {os.path.normcase(os.path.abspath(k)): v for k, v in (measurements or {}).items()}
    rows, total, measured_n, unmeasured_changed = [], 0, 0, 0
    counted = {}                                                           # builds tree -> the receipt whose row carries its measurement: one tree, one measurement, however many receipts name it
    for path, doc in receipts:
        src, arc = doc.get("source") or {}, doc.get("archive") or {}
        files = (doc.get("inventory") or {}).get("files") or []
        builds = str(src.get("builds") or "")
        there = bool(builds) and os.path.isdir(_lp(builds))
        on_disk = lambda r: there and os.path.isfile(_lp(os.path.join(builds, r["path"].replace("/", os.sep))))  # noqa: E731
        disposable = [r for r in files if not is_record(r["path"])]
        records = [r for r in files if is_record(r["path"])]
        present = sum(1 for r in files if on_disk(r))
        disp_present = sum(1 for r in disposable if on_disk(r))
        records_missing = sum(1 for r in records if not on_disk(r))
        state = "UNTOUCHED" if present == len(files) else "REMOVED" if disp_present == 0 else "PARTIAL"
        m = meas.get(os.path.normcase(os.path.abspath(builds))) if builds else None
        both = bool(m) and m.get("free_bytes_before") is not None and m.get("free_bytes_after") is not None
        row = {"worktree": src.get("worktree"), "builds": builds, "receipt": path, "receipt_valid": not receipt_problems(doc), "state": state,
               "inventory_files": len(files), "files_present": present, "files_gone": len(files) - present,
               "disposable_files": len(disposable), "disposable_present": disp_present, "record_files": len(records), "records_missing": records_missing,
               "archive": arc.get("path"), "archive_present": bool(arc.get("path")) and os.path.isfile(arc["path"]),
               "reclaim": "MEASURED" if both else "UNMEASURED",
               "measured_free_space_change_bytes": (int(m["free_bytes_after"]) - int(m["free_bytes_before"])) if both else None,
               "free_bytes_before": m.get("free_bytes_before") if m else None, "free_bytes_after": m.get("free_bytes_after") if m else None,
               "script_result": m.get("result") if m else None}
        if state != "UNTOUCHED":
            row["restorable_from"] = arc.get("path")
            row["restore"] = "every member under %s in that archive (sha256 %s) is a file of this tree: extract them into %s" % (ARC_PREFIX, arc.get("sha256"), src.get("worktree"))
        tree_key = os.path.normcase(os.path.abspath(builds)) if builds else path
        if tree_key in counted:
            row["duplicate_of"] = counted[tree_key]                        # another receipt of the SAME tree: its removal is one event and is counted with the first
        else:
            counted[tree_key] = path
            if both:
                total += row["measured_free_space_change_bytes"]
                measured_n += 1
            elif state != "UNTOUCHED":
                unmeasured_changed += 1
        rows.append(row)
    if free_bytes is None:
        try:
            free_bytes = shutil.disk_usage(os.path.splitdrive(os.path.abspath(rows[0]["builds"]))[0] + os.sep if rows and rows[0]["builds"] else "C:/").free
        except OSError:
            free_bytes = None
    count = lambda s: sum(1 for r in rows if r["state"] == s)  # noqa: E731
    return {"schema": "af-builds-release-status/1", "checked_utc": _utc(), "trees": rows,
            "totals": {"receipts": len(rows), "removed": count("REMOVED"), "partial": count("PARTIAL"), "untouched": count("UNTOUCHED"),
                       "trees_measured": measured_n, "measured_free_space_change_bytes": total if measured_n else None,
                       "removed_or_partial_without_measurement": unmeasured_changed, "free_bytes_now": free_bytes},
            "note": "measured_free_space_change_bytes is the volume's free space after minus before each removal, as the person-run script logged it (other writers on "
                    "the volume are inside that number).  A tree without both readings is UNMEASURED: no reclaim is claimed for it.  Sizes in a receipt are file sizes, not reclaim."}


def wait_online_only(zp, timeout_s: float = 900, *, is_online_only=None, sleep=None, poll_s: float = 15) -> bool:
    is_online_only, sleep = is_online_only or _is_online_only, sleep or time.sleep
    t0 = time.time()
    while True:
        if is_online_only(zp):
            return True
        if time.time() - t0 >= timeout_s:
            return False
        sleep(poll_s)


def release_many(worktrees, out_root=None, *, wait_s: float = 900, is_online_only=None, sleep=None, **kw) -> list:
    """ONE worktree at a time.  A tree that already has a passing receipt matching it now is skipped (no second archive).  The batch STOPS when an archive was
    written and is not verified, or is not online-only again within `wait_s`: the next tree would stage against space the previous archive still holds."""
    out_root = Path(out_root) if out_root else RELEASE_ROOT
    out = []
    todo = [Path(w).resolve() for w in worktrees]
    for i, wt in enumerate(todo):
        have = [(p, d) for p, d in load_receipts([out_root]) if _same_path((d.get("source") or {}).get("worktree") or "", wt) and not receipt_problems(d) and not receipt_live_problems(d)]
        if have:
            out.append({"worktree": str(wt), "status": "ALREADY_" + RELEASE_OK, "receipt": have[-1][0]})
            continue
        try:
            rec = assemble_release(wt, out_root, is_online_only=is_online_only, **kw)
        except ReleaseRefused as e:
            out.append({"worktree": str(wt), "status": "REFUSED", "why": str(e)})
            continue
        row = {"worktree": str(wt), "status": rec["status"], "receipt": rec["receipt_path"], "archive": rec["archive"]["path"], "files": rec["inventory"]["count"], "problems": rec["problems"]}
        out.append(row)
        if rec["status"] != RELEASE_OK:
            row["stopped"] = "the archive is on disk and not verified; run release-reverify on its receipt when the sync has finished.  Later worktrees were not started."
            break
        if i + 1 < len(todo) and not wait_online_only(rec["archive"]["path"], wait_s, is_online_only=is_online_only, sleep=sleep):
            row["stopped"] = "the archive is not online-only again after %d s: its staging space is still held.  Later worktrees were not started." % wait_s
            break
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("assemble")
    pa.add_argument("--product", default="lord-z")
    pa.add_argument("--tag", required=True)
    pa.add_argument("--out-root", default=str(ONEDRIVE))
    pv = sub.add_parser("verify")
    pv.add_argument("--zip", required=True)
    pv.add_argument("--timeout", type=int, default=3600)
    pr = sub.add_parser("restore-check")
    pr.add_argument("--zip", required=True)
    pr.add_argument("--sample", type=int, default=4)
    ra = sub.add_parser("release-assemble", help="archive ONE worktree's builds/ at a time and write its full release receipt (removes nothing)")
    ra.add_argument("--worktree", action="append", required=True)
    ra.add_argument("--out-root", default=str(RELEASE_ROOT))
    ra.add_argument("--timeout", type=int, default=3600, help="seconds to wait for OneDrive to upload (dehydrate) each archive")
    ra.add_argument("--wait-online-only", type=int, default=900, help="seconds to wait for the verified archive to be online-only again before the next worktree")
    rr = sub.add_parser("release-reverify", help="finish a NOT_VERIFIED receipt (cloud sync had not completed) without re-assembling")
    rr.add_argument("--receipt", required=True)
    rr.add_argument("--timeout", type=int, default=3600)
    rl = sub.add_parser("release-removal-list", help="the files a release may remove from one tree: the inventory's non-record files (records stay on disk)")
    rl.add_argument("--receipt", required=True)
    rv = sub.add_parser("release-revalidate", help="exit 0 = this tree is still eligible NOW; non-zero = skip, with the reasons")
    rv.add_argument("--receipt", required=True)
    rv.add_argument("--json", action="store_true")
    rs = sub.add_parser("release-status", help="REMOVED / PARTIAL / UNTOUCHED per tree; reclaim only from measured free space")
    rs.add_argument("--receipts", action="append", default=None, help="folder(s) holding *.release-receipt.json (default: the release archive folder)")
    rs.add_argument("--log", action="append", default=None, help="run log(s) of tools/worktree_reclaim.ps1 -IncludeArchivedBuilds (the free-space measurements)")
    rs.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "assemble":
        assemble(a.product, a.tag, Path(a.out_root))
    elif a.cmd == "verify":
        verify(Path(a.zip), a.timeout)
    elif a.cmd == "restore-check":
        restore_check(Path(a.zip), a.sample)
    elif a.cmd == "release-assemble":
        rows = release_many(a.worktree, Path(a.out_root), wait_s=a.wait_online_only, cloud_verify=lambda zp: verify(zp, a.timeout))
        print(json.dumps(rows, indent=1))
        return 0 if rows and all(r["status"] in (RELEASE_OK, "ALREADY_" + RELEASE_OK) for r in rows) and len(rows) == len(a.worktree) else 1
    elif a.cmd == "release-reverify":
        try:
            rec = reverify_release(a.receipt, cloud_verify=lambda zp: verify(zp, a.timeout))
        except ReleaseRefused as e:
            print("REFUSED: %s" % e)
            return 1
        print(json.dumps({"status": rec["status"], "problems": rec["problems"], "receipt": rec["receipt_path"]}, indent=1))
        return 0 if rec["status"] == RELEASE_OK else 1
    elif a.cmd == "release-removal-list":
        for p in removal_list(a.receipt):
            print(p)
        return 0
    elif a.cmd == "release-revalidate":
        try:
            got = revalidate_release(a.receipt)
        except Exception as e:  # noqa: BLE001 - a revalidation that cannot finish is a skip, never an accidental pass
            print("SKIP: the revalidation itself failed: %s: %s" % (e.__class__.__name__, e))
            return 2
        if a.json:
            print(json.dumps(got, indent=1))
        elif got["ok"]:
            print("ELIGIBLE %s" % got.get("builds"))
        else:
            for why in got["reasons"]:
                print("SKIP %s: %s" % (got.get("builds") or a.receipt, why))
        return 0 if got["ok"] else 1
    else:
        meas = {}
        for lg in a.log or []:
            meas.update(parse_run_log(Path(lg).read_text(encoding="utf-8-sig", errors="replace")))
        st = release_status(load_receipts(a.receipts or [RELEASE_ROOT]), measurements=meas)
        if a.out:
            Path(a.out).write_text(json.dumps(st, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(st, indent=1))
        return 1 if st["totals"]["partial"] else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
