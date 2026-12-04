"""Superseded Unity ship-project reclaim manifest (READ-ONLY: deletes and moves nothing).

    python -m tools.unity_project_reclaim --product lord-z --out builds/_preserve/reclaim/unity-projects-lord-z-<date>.json

Lists the `builds/_unity/<product>-ship-<tag>` project folders that are superseded or rejected AND recoverable.  A Unity project folder is a working copy: its
Library is an import cache and its Assets are staged by the chain from exported sources; the evidence (captures, reports) lives under builds/_avatar and the
Build & Test bundle in the test-bundle archive.

PROJECT-AWARE (2026-11-06).  Until then the kept candidate was the mission ledger's last `rebound_avatar` -- a stale record (it answered z4a while z4i was the
retained successor), and nothing else was kept or checked.  Now:
  KEPT, never listed: the newest retained successor, its parent (rollback) and the open plan's source candidate (factory.storage.retention_keep, from the recorded
        succession), the frozen projects of tools.disk_reclaim_unity_library.ALWAYS_KEEP and BASE_KEEP, the project of the CURRENT live preview, and any project a
        Unity process holds.
  LISTED only when recoverable: an export record exists for the tag and the exported FBX it names is on disk with the recorded sha256 (the chain can stage the
        project again), AND its Build & Test bundle is in the tracked archive manifest -- or it is a rejected successor (never built for the test menu; its
        evidence is under builds/_avatar).  Anything else is REFUSED with its reason and stays.

Deletion stays a PERSON's action: tools/disk_reclaim_unity.ps1 -Manifest <this> [-Apply] deletes exactly the listed folders and refuses every kept name.
Afterwards `python -m tools.unity_project_reclaim --verify <manifest>` measures what was actually removed."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

MAIN = Path(r"C:\Projects\vrchat-avatar-factory")
WT = MAIN / "worktrees" / "relay-producer-integration"
BASE_KEEP = {"lord-z-ship-z3h"}                                  # the base the ship projects were first cloned from (kept warm since the 2026-10-30 retirement routine)


def folder_size(p: Path) -> int:
    total = 0
    for dp, _dn, fn in os.walk(p):
        for f in fn:
            try:
                total += os.path.getsize("\\\\?\\" + os.path.join(dp, f) if os.name == "nt" else os.path.join(dp, f))
            except OSError:
                pass
    return total


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _jload(p: Path):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def plan(repo, product, *, unity_root=None, held=None, preview_projects=None, sizer=folder_size) -> dict:
    """The manifest (af-unity-project-reclaim/1).  `held` = lower-cased Unity command lines ("unknown" when unreadable); `preview_projects` = project folder names of
    CURRENT live previews.  Both are read from the live machine when not given."""
    from factory import storage as ST
    from tools import disk_reclaim_unity_library as RL
    repo = Path(repo)
    unity_root = Path(unity_root) if unity_root else MAIN / "builds" / "_unity"
    prefix = "%s-ship-" % product
    k = ST.retention_keep(repo, product)
    kept = dict(k["why"])
    for name in sorted(RL.ALWAYS_KEEP | BASE_KEEP):
        kept.setdefault(name, "frozen / base project")
    if preview_projects is None:
        preview_projects = set()
        try:
            from factory.avatar import livepreview as LP
            for r in LP.current_previews(repo, product, app="UNITY"):
                pp = str(r.get("project") or r.get("application_project") or "")
                if pp:
                    preview_projects.add(Path(pp).name)
        except Exception:  # noqa: BLE001 - the preview ledger unreadable: nothing is assumed closed; the Editor command lines below still protect an open project
            pass
    for name in preview_projects:
        kept.setdefault(name, "the current live preview")
    if held is None:
        held = RL._unity_command_lines()
    arc = (_jload(repo / "avatar-projects" / product / "ship" / "vrchat-test-bundle-archive.json") or {}).get("entries") or {}
    rows, refused = [], []
    for p in sorted(unity_root.glob(prefix + "*")) if unity_root.is_dir() else []:
        if not p.is_dir():
            continue
        tag = p.name[len(prefix):]
        if p.name in kept:
            refused.append({"project": p.name, "reason": "kept: " + kept[p.name]})
            continue
        if held == "unknown" or str(p).lower() in held:
            refused.append({"project": p.name, "reason": "a Unity Editor may hold this project (or the process list was unreadable)"})
            continue
        rejected = p.name in k["rejected"]
        exp = _jload(repo / "avatar-projects" / product / "ship" / ("export-%s.json" % tag))
        ex = (exp or {}).get("export") if isinstance((exp or {}).get("export"), dict) else (exp or {})      # af-ship-export-record/1 keeps the FBX under `export`
        fbx = Path(str(ex.get("fbx") or ex.get("path") or ex.get("fbx_path") or ""))
        want = ex.get("fbx_sha256") or ex.get("sha256")
        why = None
        if exp is None:
            why = "no export record for this tag: the chain could not stage it again"
        elif not fbx.is_file():
            why = "the exported FBX its record names is not on disk"
        elif want and _sha(fbx) != want:
            why = "the exported FBX no longer matches its record"
        elif not rejected and tag not in arc:
            why = "its Build & Test bundle is not in the tracked archive manifest"
        if why:
            refused.append({"project": p.name, "reason": why})
            continue
        rows.append({"path": str(p), "tag": tag, "bytes": sizer(p), "rejected_successor": rejected,
                     "bundle_archived": ({"bundle": arc[tag]["bundle"], "sha256": arc[tag]["sha256"]} if tag in arc else None),
                     "recoverable_from": {"export_record": "avatar-projects/%s/ship/export-%s.json" % (product, tag), "fbx": str(fbx).replace("\\", "/"), "fbx_sha256": want},
                     "note": "working copy of a %s candidate; records and captures live under builds/_avatar, the exported sources remain on disk" % ("rejected" if rejected else "superseded")})
    head = next((n for n, w in kept.items() if w in ("newest retained successor", "the current candidate (not yet judged)")), None)
    return {"schema": "af-unity-project-reclaim/1", "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "product": product,
            "current_candidate_kept": head, "kept": kept, "refused": refused, "delete": rows, "total_bytes": sum(r["bytes"] for r in rows)}


def verify(manifest, *, free_bytes=None) -> dict:
    """What a run actually removed: folders gone / remaining, bytes, and the free space now.  An interrupted run is `complete: false`; the script can be run again."""
    doc = manifest if isinstance(manifest, dict) else json.loads(Path(manifest).read_text(encoding="utf-8"))
    gone = [r for r in doc.get("delete") or [] if not Path(r["path"]).exists()]
    left = [r for r in doc.get("delete") or [] if Path(r["path"]).exists()]
    if free_bytes is None:
        free_bytes = shutil.disk_usage("C:/").free
    return {"schema": "af-storage-reclaim-receipt/1", "listed": len(gone) + len(left), "gone": len(gone), "remaining": len(left), "gone_gb": round(sum(r["bytes"] for r in gone) / 2 ** 30, 2),
            "remaining_gb": round(sum(r["bytes"] for r in left) / 2 ** 30, 2), "complete": not left, "first_remaining": [r["path"] for r in left[:20]],
            "kept_still_present": {n: (Path(MAIN / "builds" / "_unity" / n).is_dir()) for n in (doc.get("kept") or {})}, "free_gb_now": round(free_bytes / 2 ** 30, 2),
            "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", default="lord-z")
    ap.add_argument("--out")
    ap.add_argument("--verify")
    a = ap.parse_args(argv)
    if a.verify:
        rec = verify(a.verify)
        Path(str(a.verify) + ".receipt.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(rec, indent=1))
        return 0 if rec["complete"] else 1
    if not a.out:
        ap.error("--out is required")
    out = plan(WT, a.product)
    op = Path(a.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"kept": out["kept"], "folders": [(r["tag"], round(r["bytes"] / 2 ** 30, 2)) for r in out["delete"]], "total_gb": round(out["total_bytes"] / 2 ** 30, 2),
                      "refused": [(r["project"], r["reason"]) for r in out["refused"]], "manifest": str(op)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
