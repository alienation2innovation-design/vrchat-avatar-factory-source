"""Automatic cooling of regenerable Unity import caches (Gary, 2026-11-23: throw away what is not needed to finish the avatar as we go; keep everything a future
avatar can use).

WHAT IT REMOVES: files under `<builds>/_unity/<project>/Library/` of projects a tracked policy names COLD.  `Library` is Unity's import cache; it is rebuilt from
Assets / Packages / ProjectSettings when the project is next opened.  Nothing else is ever in scope: not Assets, Packages, ProjectSettings, not an FBX, a prefab, a
manifest, a record, evidence, a source asset, a recipe, a tool or a lesson, and nothing outside the factory's own `_unity` root.  It does not retire old work
folders, checkpoints or worktrees: those need a dependency review and are not touched here.

CACHE RESIDENCY IS NOT CANDIDATE RETENTION.  A candidate that is kept (current, rollback, unjudged, approved) can have a cold cache: its bytes and records stay and
only its import cache goes.  Cooling a cache therefore needs no disposition and writes none.

ONGOING, NOT A ONE-TIME LIST.  A product entry may set `derived_superseded`: every ship project the recorded succession no longer keeps (superseded or rejected,
factory.storage.retention_keep) is then cold as soon as that is recorded, for this avatar and any later one that has an entry.  The explicit `cold` list adds kept
candidates whose cache nobody opens; `warm`, the current candidate and the open plan's source always win.

FAIL CLOSED (each item is a reviewed failure, 2026-11-23):
  * the policy must be readable, enabled and name the project cold for its own product; it is read AGAIN before each project is deleted and any change stops the sweep;
  * the project must not be warm, the product's current candidate or the open plan's source; a succession or mission that cannot be read refuses the product;
  * the Unity writer lease is held for the whole sweep (taken without waiting: a holder, this process included, refuses the sweep), and the sweep runs only
    while NO Unity Editor process exists at all (read at the start and again before each project; an unreadable list refuses);
  * every existing guard of tools/disk_reclaim_unity_library.plan applies (cannot be rebuilt, a link under Library, an Editor naming the project);
  * `Library/PackageCache` (downloaded package content) is preserved: it can be the only local copy of a package version;
  * each file is bound at planning to its identity (volume, file id, size, modification time) AND its SHA-256, and deleted one at a time only when both still hold
    immediately before removal (the content is read again, with the identity stable across the read), it is a regular
    file, and NO directory from the Unity root down to it (the project folder included) is a link, junction or other reparse point;
  * a receipt and the bound manifest are written BEFORE the first deletion (no record, no deletion) and rewritten after every project; an interrupted sweep leaves
    a STARTED receipt whose manifest says exactly what was to go, and reading it reports what is actually gone.
No directory is removed and nothing is recursive.  This module lowers no floor and admits no launch: the caller measures the disk again and the same budget decides.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import time
from pathlib import Path

POLICY = "contracts/storage/cold-cache-policy.json"
POLICY_SCHEMA = "af-cold-cache-policy/1"
SCHEMA = "af-storage-cache-sweep/1"
CACHE_DIR = "Library"
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,80}$")
UNITY = "unity"


def load_policy(repo) -> dict:
    """{enabled, products: {product: {warm: [...], cold: [...]}}, problem}.  Unreadable or malformed => disabled, with the reason."""
    off = lambda why: {"enabled": False, "products": {}, "problem": why}  # noqa: E731
    try:
        doc = json.loads((Path(repo) / POLICY).read_text(encoding="utf-8"))
    except OSError:
        return off("no policy file (%s): nothing is cold" % POLICY)
    except ValueError as exc:
        return off("the policy cannot be read (%s): nothing is cold" % str(exc)[:120])
    if not isinstance(doc, dict) or doc.get("schema") != POLICY_SCHEMA or not isinstance(doc.get("products"), dict):
        return off("the policy is not %s: nothing is cold" % POLICY_SCHEMA)
    out = {}
    for product, row in doc["products"].items():
        names = (list(row.get("warm") or []) + list(row.get("cold") or [])) if isinstance(row, dict) else [None]
        if not NAME.match(str(product)) or not all(isinstance(x, str) and NAME.match(x) for x in names):
            return off("the policy entry of %s is malformed (a project is named by its folder name only): nothing is cold" % product)
        out[str(product)] = {"warm": sorted(set(row.get("warm") or [])), "cold": sorted(set(row.get("cold") or [])), "derived_superseded": row.get("derived_superseded") is True}
    return {"enabled": doc.get("enabled") is True, "products": out, "problem": None if doc.get("enabled") is True else "the policy is not enabled"}


def active_projects(repo, product) -> set:
    """Project names in use whatever the policy says: the current candidate and the open plan's source.  RAISES when either cannot be read: an unknown current
    candidate or mission is never treated as 'none' (the caller refuses the whole product)."""
    from factory.avatar import active_mission as AM
    from factory.recipes import learning as L
    d = Path(repo) / "avatar-projects" / product / "ship"
    pointers = sorted(d.glob("SHIP-CANDIDATE-*.json")) if d.is_dir() else []
    for f in pointers:                                           # the succession readers skip a pointer they cannot parse; here that is a refusal
        if not isinstance(json.loads(f.read_text(encoding="utf-8")), dict):
            raise ValueError("%s is not a pointer record" % f.name)
    out = set()
    cur = L.current_candidate(repo, product) or {}
    if pointers and not cur.get("tag"):
        raise ValueError("ship pointers exist for %s but no current candidate could be derived" % product)
    if cur.get("tag"):
        out.add("%s-ship-%s" % (product, cur["tag"]))
    sha = ((AM.derive(repo, product=product) or {}).get("candidate") or {}).get("sha256")
    tag = L._candidate_tag(repo, product, sha) if sha else None
    if tag:
        out.add("%s-ship-%s" % (product, tag))
    return out


def cold_set(repo, product, row, unity_root: Path):
    """(cold project names, problems) for one product NOW: the names the policy lists, plus -- when the entry says `derived_superseded` -- the ship projects on
    disk for which the records POSITIVELY say they are finished with: a ship pointer recorded REJECTED, a ship pointer that the recorded succession no longer
    keeps (superseded), or a trial result whose status begins FAILED.  Absence from the keep set is NOT evidence: a project with no pointer and no trial result
    (being built, just built, not yet recorded) is unknown and stays.  That is what makes this ongoing without discarding a cache the Lead is about to use.
    A succession that cannot be read adds nothing."""
    names, problems = set(row.get("cold") or []), []
    if row.get("derived_superseded"):
        try:
            from factory import storage as ST
            from factory.recipes import learning as L
            k = ST.retention_keep(repo, product)
            keep = set(k["keep"])
            done = set(k.get("rejected") or []) | {"%s-ship-%s" % (product, t) for t in L._pointers(repo, product)}
            for f in sorted((Path(repo) / "avatar-projects" / product / "ship").glob("*-trial-result.json")):
                if str(json.loads(f.read_text(encoding="utf-8")).get("status") or "").startswith("FAILED"):
                    done.add("%s-ship-%s" % (product, f.name[:-len("-trial-result.json")]))
            names |= {d.name for d in Path(unity_root).glob("%s-ship-*" % product) if d.is_dir() and d.name in done and d.name not in keep}
        except Exception as exc:  # noqa: BLE001
            problems.append("the superseded projects of %s could not be derived (%s): only the listed ones are considered" % (product, type(exc).__name__))
    return sorted(names), problems


PRESERVED_SUBTREES = ("PackageCache",)     # downloaded package content: can be the only local copy of a package version, so it is not treated as regenerable here


def _preserved(path, unity_root: Path, project: str) -> bool:
    rel = os.path.relpath(str(path), os.path.join(str(unity_root), project, CACHE_DIR))
    return Path(rel).parts[:1] and Path(rel).parts[0].lower() in {x.lower() for x in PRESERVED_SUBTREES}


def _reparse(p: str) -> bool:
    """A link, a junction or any other reparse point.  A path that cannot be read counts as one."""
    try:
        st = os.lstat(_long(p))
    except OSError:
        return True
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)) or (os.name == "nt" and os.path.isjunction(p))


def _long(p: str) -> str:
    return "\\\\?\\" + p if os.name == "nt" and not p.startswith("\\\\?\\") else p


def _identity(st) -> list:
    return [int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns)]


def _digest(p: str) -> str:
    h = hashlib.sha256()
    with open(_long(p), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _checked(raw, unity_root: Path, project: str):
    """The file's absolute path when it is a normalised absolute path under <unity_root>/<project>/Library with no reparse point from the Unity root down to its
    folder; otherwise a reason beginning 'skipped: '."""
    raw = str(raw or "")
    if not raw or not os.path.isabs(raw) or os.path.normcase(os.path.normpath(raw)) != os.path.normcase(raw) or ".." in Path(raw).parts:
        return None, "skipped: not a normalised absolute path"
    top = os.path.normcase(os.path.abspath(str(unity_root)))
    cache = os.path.normcase(os.path.join(top, project, CACHE_DIR))
    if not os.path.normcase(raw).startswith(cache + os.sep):
        return None, "skipped: outside the project's cache folder"
    d = os.path.dirname(raw)
    while True:                                                  # every directory from the file's folder up to and including the Unity root
        if _reparse(d):
            return None, "skipped: a link, junction or reparse point on the way to the file"
        if os.path.normcase(d) == top:
            return raw, None
        up = os.path.dirname(d)
        if up == d or not os.path.normcase(d).startswith(top):
            return None, "skipped: outside the project's cache folder"
        d = up


def bind(entry, unity_root: Path, project: str) -> dict:
    """The manifest entry with the file's identity as it is NOW ({path, bytes, identity}), or {path, skip: reason}."""
    p, why = _checked(entry.get("path"), unity_root, project)
    if why:
        return {"path": str(entry.get("path")), "skip": why}
    try:
        st = os.lstat(_long(p))
    except OSError as exc:
        return {"path": p, "skip": "skipped: cannot be read (%s)" % type(exc).__name__}
    if _reparse(p) or not stat.S_ISREG(st.st_mode):
        return {"path": p, "skip": "skipped: not a regular file"}
    if st.st_size != int(entry.get("bytes", -1)):
        return {"path": p, "skip": "skipped: changed since the manifest was made"}
    try:
        digest = _digest(p)
        after = os.lstat(_long(p))
    except OSError as exc:
        return {"path": p, "skip": "skipped: cannot be read (%s)" % type(exc).__name__}
    if _identity(after) != _identity(st):
        return {"path": p, "skip": "skipped: changed while it was being read"}
    return {"path": p, "bytes": int(st.st_size), "identity": _identity(st), "sha256": digest}


def delete_file(bound, unity_root: Path, project: str) -> str:
    """Delete ONE bound file, or say why not.  -> 'deleted' | 'gone' | a reason beginning 'skipped: '."""
    if bound.get("skip") or not isinstance(bound.get("identity"), list) or not bound.get("sha256"):
        return bound.get("skip") or "skipped: not bound to a file identity and content digest"
    p, why = _checked(bound.get("path"), unity_root, project)
    if why:
        return why
    try:
        st = os.lstat(_long(p))
    except FileNotFoundError:
        return "gone"
    except OSError as exc:
        return "skipped: cannot be read (%s)" % type(exc).__name__
    if _reparse(p) or not stat.S_ISREG(st.st_mode):
        return "skipped: not a regular file"
    if _identity(st) != bound["identity"]:
        return "skipped: changed since the manifest was made"
    # the CONTENT, immediately before removal: on this filesystem a same-size rewrite within one timestamp tick keeps volume, file id, size and mtime (reviewer's
    # measured case, four of six rapid rewrites), so identity alone does not bind what is deleted
    try:
        same = _digest(p) == bound["sha256"]
        st2 = os.lstat(_long(p))
    except FileNotFoundError:
        return "gone"
    except OSError as exc:
        return "skipped: cannot be read (%s)" % type(exc).__name__
    if not same or _identity(st2) != bound["identity"]:
        return "skipped: changed since the manifest was made"
    try:
        os.remove(_long(p))
    except FileNotFoundError:
        return "gone"
    except OSError as exc:
        return "skipped: could not be deleted (%s)" % type(exc).__name__
    return "deleted"


def _write(f: Path, doc) -> None:
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, f)


def _unity_lease(repo):
    from factory.supervisor.lease import WriterLease, held_locally
    if held_locally(UNITY):
        raise RuntimeError("this process holds the Unity writer lease (a Unity job of its own is in progress)")
    return WriterLease(repo, resource=UNITY, holder="storage-cache-sweep", timeout=0)


def sweep(repo, *, reason, unity_root=None, policy=None, planner=None, active=active_projects, free_bytes=None, remove=delete_file, receipts=None, lease=_unity_lease,
          processes=None, now=None) -> dict:
    """Cool every cache the policy allows, now.  `policy` is a callable returning the policy (read again before each project) or None for the tracked file.
    Returns the receipt: measured counts only.  Never raises for a refusal."""
    from factory import storage as ST
    from tools import disk_reclaim_unity_library as RL
    t = float(time.time() if now is None else now)
    read_policy = policy if callable(policy) else (lambda: load_policy(repo))
    pol = read_policy()
    rec = {"schema": SCHEMA, "reason": str(reason), "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)), "projects": {}, "refused": [],
           "deleted_files": 0, "deleted_bytes": 0, "deleted_gb": 0.0,
           "note": "only files under <project>/Library of projects the policy names cold; no directory is removed; candidate records and assets are not touched"}
    if not pol.get("enabled"):
        return {**rec, "state": "DISABLED", "why": pol.get("problem") or "the policy is not enabled"}
    unity_root = Path(unity_root) if unity_root else Path(ST.root(repo)).parents[1] / "_unity"
    if not unity_root.is_dir() or _reparse(str(unity_root)) or os.path.normcase(os.path.realpath(str(unity_root))) != os.path.normcase(os.path.abspath(str(unity_root))):
        return {**rec, "state": "REFUSED", "why": "the Unity root %s is missing, a link, or reached through one" % unity_root}
    unity_root = Path(os.path.abspath(str(unity_root)))
    rec["unity_root"] = str(unity_root).replace("\\", "/")
    rdir = Path(receipts) if receipts else Path(ST.root(repo)) / "sweeps"
    stamp = "%s-%06d" % (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(t)), int((t % 1) * 1e6))
    f_rec, f_man = rdir / ("sweep-%s.json" % stamp), rdir / ("sweep-%s.manifest.json" % stamp)
    try:
        held = lease(repo)
        held.__enter__()
    except Exception as exc:  # noqa: BLE001 - a held or unreadable lease refuses; nothing was touched
        return {**rec, "state": "REFUSED", "why": "the Unity writer lease is not free (%s: %s): no cache is cooled while a Unity job may run" % (type(exc).__name__, str(exc)[:120])}
    procs = processes or RL._unity_command_lines
    # 2026-11-23: matching an Editor's command line to a project is a substring test that forward slashes, a relative path, an alias or a missing -projectPath
    # defeat (reviewer's case).  The automatic sweep therefore runs only when NO Unity Editor is running at all (the Hub and the licensing client are not Editors).

    def editors():
        c = procs()
        return None if c == "" else ("the Unity process list could not be read" if c == "unknown" else "a Unity Editor is running")
    free = free_bytes or (lambda: ST.measure(repo)["free_bytes"])
    manifest = {}
    try:
        busy = editors()
        if busy:
            return {**rec, "state": "REFUSED", "why": "%s: no cache is cooled while any Editor is open" % busy}
        rec["free_before_bytes"] = int(free())
        snapshot = {}
        for product, row in sorted(pol["products"].items()):
            listed, problems = cold_set(repo, product, row, unity_root)
            rec["refused"] += [{"project": product, "reason": x} for x in problems]
            cold = [n for n in listed if n.startswith(product + "-") and NAME.match(n)]
            for n in sorted(set(listed) - set(cold)):
                rec["refused"].append({"project": n, "reason": "not a project of %s: a policy entry covers only its own product" % product})
            if not cold:
                continue
            try:
                act = set(active(repo, product))
            except Exception as exc:  # noqa: BLE001 - an unreadable succession or mission refuses the product
                rec["refused"] += [{"project": n, "reason": "what %s has in use cannot be derived (%s): nothing of it is cooled" % (product, type(exc).__name__)} for n in cold]
                continue
            snapshot[product] = sorted(act)
            keep = set(row["warm"]) | act
            m = (planner or RL.plan)(cold, keep, unity_root)
            for r in m.get("refused") or []:
                why = r.get("reason")
                if r.get("project") in act:
                    why = "in use (the current candidate or the open plan's source): warm whatever the policy says"
                elif r.get("project") in row["warm"]:
                    why = "named warm by the policy"
                rec["refused"].append({"project": r.get("project"), "reason": why})
            for e in m.get("delete") or []:
                parts = Path(str(e.get("path") or "")).parts
                name = next((x for x in cold if x in parts and x not in keep), None)
                if name is None:
                    rec["refused"].append({"project": str(e.get("path"))[:200], "reason": "listed by the planner but not a cold project of this policy: not touched"})
                    continue
                if _preserved(e.get("path"), unity_root, name):
                    rec["preserved_package_files"] = rec.get("preserved_package_files", 0) + 1
                    continue
                manifest.setdefault(name, {"product": product, "files": []})["files"].append(bind(e, unity_root, name))
        if not manifest:
            return {**rec, "state": "NOTHING_ELIGIBLE", "free_after_bytes": rec["free_before_bytes"]}
        # ---- write-ahead: no record, no deletion
        rec.update({"state": "STARTED", "manifest": str(f_man).replace("\\", "/"), "receipt": str(f_rec).replace("\\", "/"),
                    "projects": {n: {"listed_files": len(v["files"]), "deleted_files": 0, "deleted_bytes": 0, "already_gone": 0, "skipped": {}, "done": False} for n, v in manifest.items()}})
        try:
            rdir.mkdir(parents=True, exist_ok=True)
            _write(f_man, {"schema": "af-storage-cache-sweep-manifest/1", "unity_root": rec["unity_root"], "projects": manifest})
            _write(f_rec, rec)
        except OSError as exc:
            return {**rec, "state": "REFUSED", "projects": {}, "why": "the sweep record could not be written (%s): nothing was deleted" % type(exc).__name__}
        stopped = None
        try:
            for name, v in sorted(manifest.items()):
                row_ = rec["projects"][name]
                # ---- re-read what allowed this project, immediately before deleting it
                now_pol = read_policy()
                prow = (now_pol.get("products") or {}).get(v["product"]) or {}
                try:
                    act_now = sorted(active(repo, v["product"]))
                except Exception:  # noqa: BLE001
                    act_now = None
                busy = editors()
                if not now_pol.get("enabled") or name not in cold_set(repo, v["product"], prow, unity_root)[0] or name in (prow.get("warm") or []):
                    stopped = "the policy changed during the sweep (%s is no longer cold, or the policy is not enabled)" % name
                elif act_now is None or act_now != snapshot[v["product"]] or name in act_now:
                    stopped = "what %s has in use changed or could not be read during the sweep" % v["product"]
                elif busy:
                    stopped = "%s: no cache is cooled while any Editor is open" % busy
                if stopped:
                    break
                for b in v["files"]:
                    got = remove(b, unity_root, name)
                    if got == "deleted":
                        row_["deleted_files"] += 1; row_["deleted_bytes"] += int(b.get("bytes") or 0)
                        rec["deleted_files"] += 1; rec["deleted_bytes"] += int(b.get("bytes") or 0)
                    elif got == "gone":
                        row_["already_gone"] += 1
                    else:
                        row_["skipped"][got] = row_["skipped"].get(got, 0) + 1
                row_["done"] = True
                rec["deleted_gb"] = round(rec["deleted_bytes"] / 2 ** 30, 3)
                _write(f_rec, rec)
        except Exception as exc:  # noqa: BLE001 - whatever stopped it, the counts so far are what happened
            stopped = "interrupted (%s: %s)" % (type(exc).__name__, str(exc)[:160])
        rec["deleted_gb"] = round(rec["deleted_bytes"] / 2 ** 30, 3)
        skipped = sum(sum(r["skipped"].values()) for r in rec["projects"].values())
        rec["state"] = "STOPPED" if stopped else ("PARTIAL" if skipped else "SWEPT")
        if stopped:
            rec["why"] = stopped + "; projects not marked done were not completed"
        try:
            rec["free_after_bytes"] = int(free())
        except Exception:  # noqa: BLE001
            rec["free_after_bytes"] = None
        try:
            _write(f_rec, rec)
        except OSError:
            rec["receipt_problem"] = "the final receipt could not be written; the STARTED receipt and its manifest on disk are the record (read with last_receipt)"
        return rec
    finally:
        held.__exit__(None, None, None)


def last_receipt(repo, receipts=None):
    """The newest sweep receipt.  One left STARTED (the process died) is reported as INCOMPLETE with what its manifest shows is actually gone from disk."""
    from factory import storage as ST
    d = Path(receipts) if receipts else Path(ST.root(repo)) / "sweeps"
    for f in sorted((x for x in d.glob("sweep-*.json") if not x.name.endswith(".manifest.json")), reverse=True):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"state": "UNREADABLE", "receipt": str(f).replace("\\", "/")}
        out = {k: doc.get(k) for k in ("state", "reason", "made_utc", "deleted_files", "deleted_gb", "refused", "why")} | {"receipt": str(f).replace("\\", "/")}
        if doc.get("state") == "STARTED":
            out["state"] = "INCOMPLETE"
            try:
                man = json.loads(Path(doc["manifest"]).read_text(encoding="utf-8"))
                bound = [b for v in man["projects"].values() for b in v["files"] if not b.get("skip")]
                gone = [b for b in bound if not os.path.lexists(_long(b["path"]))]
                out.update({"listed_files": len(bound), "gone_files": len(gone), "gone_gb": round(sum(int(b.get("bytes") or 0) for b in gone) / 2 ** 30, 3),
                            "why": "the sweep did not finish; the counts are read from the disk against its manifest"})
            except (OSError, ValueError, KeyError, TypeError):
                out["why"] = "the sweep did not finish and its manifest cannot be read: what it removed is unknown"
        return out
    return None
