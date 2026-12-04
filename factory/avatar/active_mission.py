"""The ACTIVE-MISSION record: which avatar, lineage, mission, candidate and appearance authority work is bound to RIGHT NOW (read-only, DERIVED).

"Current avatar" means the last AUTHORIZED active mission - an open, non-stale plan bound to live authority.  It never means the most recently modified file, a branch name, a worktree name or an old plan.  On 2026-10-11 the factory
identified Lord Z correctly but resumed a stale appearance target; this record exists so that cannot happen silently.

Every field is joined against live state and carries the reason it is current.  Any mismatch among product, lineage, candidate, appearance target, plan, branch or worktree is a PROBLEM and refuses authoring (`require_current`).

    python -m factory.avatar.active_mission [--repo-root R] [--product P] [--json]      (exit 0 CURRENT, 1 MISMATCH, 2 NO ACTIVE MISSION / AMBIGUOUS)
    af-avatar active [--product P] [--json]

Fields: product, lineage, mission, candidate (path + sha256), appearance target (path + sha256), reference contract (path + sha256), active plan, active writer, checkout/worktree and branch, last completed stage, next authorized stage,
timestamp, supersession dependencies."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


class ActiveMissionRefused(RuntimeError):
    """Authoring is refused: the active mission does not hold against live state."""


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def _checked(rec, path) -> None:
    """Record the version (size, modification time) of a file BEFORE its bytes are read, in `rec["checked_files"]`.  A reader that reuses this record (the bridge's status cache)
    compares these with the file as it is afterwards: a file that moved after it was read here is then known not to be the one this record judged (audit 2026-11-12 O6-R2)."""
    if rec is None:
        return
    try:
        st = os.stat(path)
        row = {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    except OSError:
        row = {"path": str(path), "size": None, "mtime_ns": None}
    rec.setdefault("checked_files", []).append(row)


def appearance_policy(package) -> tuple:
    """(policy, problem) of one project package.  A package that is readable and declares no appearance policy has an EMPTY policy (that is permitted).  A package that is missing,
    locked, not JSON or of the wrong shape has an UNKNOWN policy: `problem` says so and the caller refuses.  An unreadable policy is never an empty one: reading it as empty removed
    the motif-authority, forbidden-source and legacy-base restrictions exactly when they could not be checked (audit 2026-11-12 O6-R1)."""
    package = Path(package)
    try:
        doc = json.loads(package.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        return {}, "the project package %s cannot be read (%s: %s): its appearance policy is UNKNOWN, which is not an empty policy" % (package.as_posix(), type(exc).__name__, str(exc)[:120])
    if not isinstance(doc, dict):
        return {}, "the project package %s is not a JSON object: its appearance policy is UNKNOWN" % package.as_posix()
    pol = doc.get("appearance_policy")
    if pol is None:
        return {}, None
    bad = None
    if not isinstance(pol, dict):
        bad = "appearance_policy is not an object"
    else:
        for key in ("legacy_construction_bases", "forbidden_appearance_sources", "superseded_appearance_sources"):
            if pol.get(key) is not None and not isinstance(pol[key], list):
                bad = "%s is not a list" % key
        if pol.get("current_motif_authority") is not None and not isinstance(pol["current_motif_authority"], dict):
            bad = "current_motif_authority is not an object"
    if bad:
        return {}, "the project package %s has a malformed appearance policy (%s): it is UNKNOWN, which is not an empty policy" % (package.as_posix(), bad)
    return pol, None


def git_info(root) -> dict:
    """{'toplevel','branch','linked_worktree'} for a checkout (None entries when it is not a git checkout)."""
    def run(*a):
        try:
            r = subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, timeout=30)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    top, gd, cd = run("rev-parse", "--show-toplevel"), run("rev-parse", "--git-dir"), run("rev-parse", "--git-common-dir")
    linked = None
    if gd and cd:
        linked = Path(gd).resolve() != Path(cd).resolve() if Path(gd).is_absolute() and Path(cd).is_absolute() else (Path(root, gd).resolve() != Path(root, cd).resolve())
    return {"toplevel": top, "branch": run("rev-parse", "--abbrev-ref", "HEAD"), "linked_worktree": linked}


def _tokens(*names):
    out = set()
    for n in names:
        out |= {t for t in re.split(r"[^a-z0-9]+", str(n or "").lower()) if t}
    return out


def product_tokens(repo_root) -> dict:
    """{token: product} for every avatar project package and its aliases (so a worktree/branch name can be read for the product it SUGGESTS)."""
    from factory.avatar import project as P
    out = {}
    base = Path(repo_root) / P.PROJECTS_DIR
    if not base.is_dir():
        return out
    for d in sorted(base.iterdir()):
        f = d / P.PROJECT_FILE
        if not f.is_file():
            continue
        try:
            doc = json.loads(f.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        for name in [doc.get("product_id")] + list(doc.get("aliases") or []):
            for t in _tokens(name):
                if len(t) > 2 and t not in ("lord", "the"):
                    out.setdefault(t, doc.get("product_id"))
        for t in _tokens(doc.get("product_id")):
            if len(t) > 2:
                out.setdefault(t, doc.get("product_id"))
    return out


def open_plans(repo_root) -> list:
    """Every OPEN plan iteration across products with a project package: [(product, doc)]."""
    from factory.chronicle import iteration as IT
    from factory.avatar import project as P
    out = []
    base = Path(repo_root) / P.PROJECTS_DIR
    if not base.is_dir():
        return out
    for d in sorted(base.iterdir()):
        if not (d / P.PROJECT_FILE).is_file():
            continue
        try:
            for it in IT.iterations(repo_root, d.name):
                if it.get("kind") == "plan" and it.get("state") == IT.OPEN:
                    out.append((d.name, it))
        except Exception:
            continue
    return out


def resolve_candidate_path(repo_root, product, sha256, rec=None) -> tuple:
    """(path | None, how).  Found by HASH through recorded evidence (the live-preview ledger, the operation ledger, CURRENT-MASTER pointers), never by recency; the file is re-hashed.
    With `rec`, the versions of the pointer that named the path and of the candidate file are recorded in it before they are read (`_checked`)."""
    root = Path(repo_root)
    # Ship pointers are the product's normal recorded candidate index. Resolve
    # them before legacy discovery (which walks potentially huge build trees).
    # A pointer proposes a path only; the file's actual bytes decide identity.
    for pointer in sorted((root / "avatar-projects" / product / "ship").glob("SHIP-CANDIDATE-*.json")):
        seen = {}
        try:
            _checked(seen, pointer)
            doc = json.loads(pointer.read_text("utf-8"))
            if not isinstance(doc, dict) or doc.get("current_sha256") != sha256 or not isinstance(doc.get("current"), str):
                continue
            candidate = root / doc["current"]
            _checked(seen, candidate)
            if candidate.is_file() and _sha(candidate) == sha256:
                if rec is not None:
                    rec.setdefault("checked_files", []).extend(seen["checked_files"])
                return str(candidate), "product ship pointer, re-hashed"
        except (OSError, ValueError):
            continue
    tried, pointers = [], {}
    try:
        from factory.avatar import livepreview as lp
        for r in lp.previews(root, product):
            ident = r.get("identity") or {}
            if ident.get("candidate_sha256") == sha256:
                tried.append((ident.get("candidate_path"), "live-preview ledger"))
    except Exception:
        pass
    try:
        from factory.qa import face_records as FR
        ch = FR._chronicle(root, product)
        for r in FR._live_rows(ch, "operation_completed"):
            for i in (r.get("entry") or {}).get("inputs") or []:
                if i.get("role") == "candidate" and i.get("sha256") == sha256:
                    tried.append((str(root / i["path"]), "operation ledger"))
    except Exception:
        pass
    for f in (root / "builds").glob("**/CURRENT-*MASTER*.json") if (root / "builds").is_dir() else []:
        try:
            seen = {}
            _checked(seen, f)
            d = json.loads(f.read_text("utf-8"))
            if d.get("current_sha256") == sha256 and d.get("current"):
                tried.append((str(root / d["current"]), "current-master pointer"))
                pointers[str(root / d["current"])] = seen["checked_files"][0]
        except (OSError, ValueError, AttributeError):
            continue
        if len(tried) > 20:
            break
    for p, how in tried:
        if not p or not Path(p).is_file():
            continue
        seen = {}
        _checked(seen, p)
        if _sha(p) == sha256:
            if rec is not None:
                rec.setdefault("checked_files", []).extend(([pointers[p]] if how == "current-master pointer" and p in pointers else []) + seen["checked_files"])
            return str(p), how
    return None, "no recorded path re-hashes to this sha256"


def derive(repo_root, *, product=None, cwd=None, git=None, candidate_hint=None, now=None) -> dict:
    """The ACTIVE-MISSION record.  `status` is CURRENT | MISMATCH | NO_ACTIVE_MISSION | AMBIGUOUS.  `problems` is empty only when every field holds."""
    from factory.chronicle import iteration as IT
    from factory.chronicle import lessons as LL
    root = Path(repo_root)
    gi = git if git is not None else git_info(cwd or root)
    rec = {"schema": "af-active-mission/1", "timestamp": now or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "problems": [], "warnings": [], "why": {}, "supersession_dependencies": [],
           "checked_files": [], "unreadable_inputs": []}
    plans = open_plans(root)
    if product:
        picked = [(p, d) for p, d in plans if p == LL.product_scope(root, product)["product"]]
        rec["why"]["product"] = "named explicitly by the caller; the plan below must still be open and live"
    else:
        picked = plans
    if not picked:
        rec.update(status="NO_ACTIVE_MISSION", reason="no open authority-bound plan exists" + (f" for {product!r}" if product else "") + "; nothing is selected by recency, branch or worktree name")
        return rec
    products = sorted({p for p, _ in picked})
    if len(products) > 1:
        rec.update(status="AMBIGUOUS", reason=f"open plans exist for several products ({', '.join(products)}); the active mission is never chosen by most-recent modification - name it with --product",
                   candidates=[{"product": p, "plan": d["iteration_id"], "opened_utc": d.get("opened_utc")} for p, d in picked])
        return rec
    prod = products[0]
    mine = [d for p, d in picked if p == prod]
    if len(mine) > 1:
        rec["problems"].append(f"{len(mine)} open plans exist for {prod!r} ({', '.join(d['iteration_id'] for d in mine)}); exactly one active plan is required")
    plan = sorted(mine, key=lambda d: d.get("opened_utc") or "")[-1]
    rec.update(product=prod, lineage=plan.get("lineage_id"), mission=plan.get("mission"), plan={"id": plan["iteration_id"], "opened_utc": plan.get("opened_utc"), "scope": plan.get("scope"), "target_sha256": plan.get("target_sha256")})
    rec["why"].update(product="the product of the (only) OPEN authority-bound plan", plan="open iteration receipt, intact and not closed")
    # ---- live authority
    try:
        live = IT.live_authority(root, prod)
    except Exception as exc:
        rec["problems"].append(f"live authority cannot be derived: {exc}")
        if isinstance(exc, (OSError, json.JSONDecodeError, UnicodeError, IT.EvidenceUnreadable)):       # evidence that could not be READ, not evidence that refuses
            rec["unreadable_inputs"].append("live authority: %s" % str(exc)[:160])
        live = {}
    if live:
        if live.get("lineage_id") != plan.get("lineage_id"):
            rec["problems"].append(f"plan lineage {plan.get('lineage_id')!r} is not the live lineage {live.get('lineage_id')!r}")
        if live.get("mission") != plan.get("mission"):
            rec["problems"].append(f"plan mission {plan.get('mission')!r} is not the live mission {live.get('mission')!r}")
        if live.get("target_sha256") != plan.get("target_sha256"):
            rec["problems"].append(f"STALE PLAN: it is bound to appearance target {str(plan.get('target_sha256'))[:12]} but the live rank-1 target is {str(live.get('target_sha256'))[:12]} (superseded authority; the plan is invalidated)")
            rec["supersession_dependencies"].append({"what": "plan " + plan["iteration_id"], "bound_to": plan.get("target_sha256"), "superseded_by": live.get("target_sha256"), "effect": "INVALIDATED"})
        try:
            if live.get("lesson_set_digest") and plan.get("lesson_set_digest") != live["lesson_set_digest"]:
                rec["problems"].append("the plan's lesson set is stale (a lesson was admitted after it opened)")
        except Exception:
            pass
    # ---- appearance target + reference contract
    rt = None
    try:
        rt = IT.reference_target(root, prod)
    except Exception as exc:
        rec["problems"].append(f"the canonical appearance target is not a valid CURRENT authority: {exc}")
        if isinstance(exc, (OSError, json.JSONDecodeError, UnicodeError, IT.EvidenceUnreadable)):
            rec["unreadable_inputs"].append("appearance target: %s" % str(exc)[:160])
    # ---- the project's appearance policy: read ONCE, before anything is judged against it.  Unknown is a refusal, never an empty policy (O6-R1).
    pol, pol_problem = appearance_policy(root / "avatar-projects" / prod / "PROJECT.json")
    if pol_problem:
        rec["problems"].append(pol_problem + "; authoring is refused")
        rec["unreadable_inputs"].append(pol_problem)
    if rt is None and not any("appearance target" in x for x in rec["problems"]):
        rec["problems"].append("the product has no canonical appearance-target (reference) contract: appearance authority cannot be established, so authoring is refused")
    if rt:
        tpath = None
        try:
            _checked(rec, root / rt["contract_path"])
            raw = (root / rt["contract_path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != rt["contract_sha256"]:
                rec["problems"].append("the reference contract changed while the mission was being derived")
            contract = json.loads(raw.decode("utf-8"))
            rank1 = next((h for h in contract.get("hierarchy", []) if h.get("rank") == 1), {})
            tpath = rank1.get("path")
        except (OSError, ValueError, AttributeError) as exc:
            rec["problems"].append("the reference contract cannot be read again (%s)" % type(exc).__name__)
            rec["unreadable_inputs"].append("reference contract: %s" % type(exc).__name__)
        tfile = root / tpath if tpath else None
        try:
            if tfile is not None:
                _checked(rec, tfile)
            if tfile is None or not tfile.is_file() or _sha(tfile) != rt["sha256"]:
                rec["problems"].append("the rank-1 appearance target file is missing or does not hash to the contract's sha256")
        except OSError as exc:
            rec["problems"].append("the rank-1 appearance target file cannot be read (%s)" % type(exc).__name__)
            rec["unreadable_inputs"].append("appearance target file: %s" % type(exc).__name__)
        rec["appearance_target"] = {"path": tpath, "sha256": rt["sha256"]}
        rec["reference_contract"] = {"path": rt["contract_path"], "sha256": rt["contract_sha256"]}
        rec["why"]["appearance_target"] = "rank 1 of the canonical reference contract (factory.chronicle.iteration.reference_target), CURRENT, not forbidden, bytes re-hashed"
        rec["why"]["reference_contract"] = "re-hashed now"
        legacy = {x.get("sha256") for x in pol.get("legacy_construction_bases", []) if isinstance(x, dict)}
        superseded_ids = {str(x) for x in pol.get("superseded_appearance_sources") or []}
        if rt["sha256"] in legacy:
            rec["problems"].append("a historical CONSTRUCTION candidate is the appearance authority; recency never makes a candidate an appearance target")
        motif = (pol.get("current_motif_authority") or {}).get("sha256")
        if not isinstance(motif, (str, type(None))) or any(not isinstance(x, dict) for x in pol.get("forbidden_appearance_sources", [])):
            rec["problems"].append("the project's appearance policy has entries of the wrong shape: it cannot be applied, so authoring is refused")
        if pol and motif != rt["sha256"]:
            rec["problems"].append("the rank-1 target is not the project's current motif authority (appearance policy)")
        for x in pol.get("forbidden_appearance_sources", []):
            if not isinstance(x, dict):
                continue
            rec["supersession_dependencies"].append({"what": x.get("source_id") or x.get("sha256"), "sha256": x.get("sha256"), "status": "FORBIDDEN as appearance authority (HISTORICAL_ONLY / NEGATIVE_APPEARANCE_CONTROL)", "superseded_by": motif})
        for sid in sorted(superseded_ids):
            rec["supersession_dependencies"].append({"what": sid, "status": "APPEARANCE_SUPERSEDED; construction geometry, rigging and measurements remain usable"})
        rec["appearance_policy"] = {"motif_authority": motif, "forbidden_motifs": pol.get("forbidden_motifs"), "placement_and_scale": (pol.get("current_motif_authority") or {}).get("placement_and_scale")}
    # ---- candidate
    cand = plan.get("source_sha256")
    if cand and cand != "NONE":
        path, how = None, None
        try:
            if candidate_hint and Path(candidate_hint).is_file():
                seen = {}
                _checked(seen, candidate_hint)
                if _sha(candidate_hint) == cand:
                    path, how = candidate_hint, "caller hint, re-hashed"
                    rec["checked_files"] += seen["checked_files"]
            if path is None:
                path, how = resolve_candidate_path(root, prod, cand, rec)
        except OSError as exc:
            path, how = None, "a recorded candidate file cannot be read (%s)" % type(exc).__name__
            rec["unreadable_inputs"].append("candidate: %s" % type(exc).__name__)
        rec["candidate"] = {"path": path, "sha256": cand}
        rec["why"]["candidate"] = f"the plan's bound source candidate; path found by hash: {how}"
        if path is None:
            rec["problems"].append(f"the candidate {cand[:12]} has no recorded path that re-hashes to it ({how})")
            rec["discovery_incomplete"] = True                          # evidence that does not exist yet cannot be watched by a reader that reuses this record (O6-R3)
        try:
            from factory.qa import packet_guard as PG
            if path and PG.rejection_ruling(root, prod, cand):
                rec["warnings"].append("the candidate carries a standing ruling; it is a construction/rollback input only")
        except Exception:
            pass
    else:
        rec["candidate"] = {"path": None, "sha256": None}
        rec["why"]["candidate"] = "the plan binds no source candidate (NONE)"
    # ---- writer, stages
    iters = IT.iterations(root, prod)
    writers_open = [d for d in iters if d.get("kind") == "writer" and d.get("state") == IT.OPEN and d.get("parent") == plan["iteration_id"]]
    rec["writer"] = {"id": writers_open[-1]["iteration_id"]} if writers_open else None
    rec["why"]["writer"] = "an OPEN writer iteration whose parent is the active plan (none is open)" if not writers_open else "an OPEN writer iteration whose parent is the active plan"
    closed = [d for d in iters if d.get("kind") == "writer" and d.get("state") == IT.CLOSED and d.get("parent") == plan["iteration_id"]]
    rec["last_completed_stage"] = (closed[-1].get("subject") if closed else None)
    rec["why"]["last_completed_stage"] = "the newest CLOSED writer of the active plan" if closed else "no writer of the active plan has closed"
    nxt = None
    try:
        from factory.avatar import carrier_baseline as CBL
        rb = CBL.repair_bases(root, prod)
        nxt = sorted({w for r in rb for w in r.get("writers", [])}) or None
    except Exception:
        nxt = None
    rec["next_authorized_stage"] = nxt if nxt else "NONE: no live REPAIR_BASE_READY or BASELINE_READY operation authorizes a stage"
    rec["why"]["next_authorized_stage"] = "the corrective writers named by live REPAIR_BASE_READY plans (none while the registry is empty)"
    # ---- checkout, worktree, branch
    rec["checkout"] = {"path": str(root), "toplevel": gi.get("toplevel"), "branch": gi.get("branch"), "linked_worktree": gi.get("linked_worktree")}
    rec["why"]["checkout"] = "git, read now; the plan lives in the chronicle of the checkout the writer must run from"
    toks = product_tokens(root)
    names = _tokens(Path(gi.get("toplevel") or root).name, gi.get("branch"))
    suggested = sorted({toks[t] for t in names if t in toks})
    other = [p for p in suggested if p != prod]
    # A declared coordinator is explicitly allowed to retain its historical
    # checkout name. The Chronicle authority check also proves its history is
    # an extension of the main checkout, not a worker's copied declaration.
    from factory.chronicle import writer as CW
    _checked(rec, root / CW.COORDINATING_MARKER)
    try:
        coordinator = (Path(gi.get("toplevel") or root).resolve() == root.resolve()
                       and CW.coordinating_refusal(root, prod) is None)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        coordinator = False
        rec["problems"].append("coordinating checkout could not be verified: %s" % type(exc).__name__)
    rec["checkout"]["declared_coordinator"] = coordinator
    if other and not coordinator:
        rec["problems"].append(f"MISLEADING CHECKOUT NAME: the worktree/branch ({Path(gi.get('toplevel') or root).name} / {gi.get('branch')}) is named for {', '.join(other)} but the bound product is {prod}")
        rec["banner"] = f"*** THIS CHECKOUT IS NAMED FOR {', '.join(other).upper()} BUT THE ACTIVE MISSION IS {prod.upper()}: do not author from here ***"
    elif other:
        rec["warnings"].append("the declared coordinating checkout retains a historical name; the open authority-bound plan identifies the product")
    if gi.get("linked_worktree") and not coordinator:
        rec["warnings"].append("this is a LINKED worktree: the canonical writer refuses it; avatar authoring runs from the coordinating checkout")
    rec["status"] = "CURRENT" if not rec["problems"] else "MISMATCH"
    return rec


def render(rec) -> str:
    lines = []
    if rec.get("banner"):
        lines += [rec["banner"], ""]
    lines.append(f"ACTIVE MISSION: {rec['status']}")
    if rec["status"] in ("NO_ACTIVE_MISSION", "AMBIGUOUS"):
        lines.append("  " + rec.get("reason", ""))
        for c in rec.get("candidates", []) or []:
            lines.append(f"  - {c['product']}: plan {c['plan']} (opened {c.get('opened_utc')})")
        return "\n".join(lines)

    def f(name, value, why=None):
        lines.append(f"  {name:22} {value}")
        if why:
            lines.append(f"  {'':22}   why current: {why}")
    f("product", rec["product"], rec["why"].get("product"))
    f("lineage / mission", f"{rec['lineage']} / {rec['mission']}")
    c = rec.get("candidate") or {}
    f("candidate", f"{c.get('path')}  sha256 {c.get('sha256')}", rec["why"].get("candidate"))
    t = rec.get("appearance_target")
    f("appearance target", f"{t['path']}  sha256 {t['sha256']}" if t else "NONE RESOLVED", rec["why"].get("appearance_target"))
    r = rec.get("reference_contract")
    f("reference contract", f"{r['path']}  sha256 {r['sha256']}" if r else "NONE RESOLVED", rec["why"].get("reference_contract"))
    f("active plan", f"{rec['plan']['id']} (opened {rec['plan']['opened_utc']})", rec["why"].get("plan"))
    f("active writer", (rec["writer"] or {}).get("id") or "none", rec["why"].get("writer"))
    k = rec["checkout"]
    f("checkout / branch", f"{k['path']} / {k['branch']}" + (" (LINKED WORKTREE)" if k.get("linked_worktree") else ""), rec["why"].get("checkout"))
    f("last completed stage", rec.get("last_completed_stage") or "none", rec["why"].get("last_completed_stage"))
    f("next authorized stage", rec.get("next_authorized_stage"), rec["why"].get("next_authorized_stage"))
    f("timestamp", rec["timestamp"])
    pol = rec.get("appearance_policy")
    if pol:
        f("appearance policy", f"motif authority {str(pol['motif_authority'])[:16]}...; forbidden: {', '.join(pol.get('forbidden_motifs') or [])}; placement/scale: {pol.get('placement_and_scale')}")
    if rec["supersession_dependencies"]:
        lines.append("  supersession dependencies:")
        for d in rec["supersession_dependencies"]:
            lines.append("    - " + "; ".join(f"{k_}: {v}" for k_, v in d.items() if v))
    for p in rec["problems"]:
        lines.append("  PROBLEM: " + p)
    for w in rec["warnings"]:
        lines.append("  warning: " + w)
    lines.append("  => authoring " + ("ALLOWED to proceed against this record" if rec["status"] == "CURRENT" else "REFUSED until every problem above is resolved"))
    return "\n".join(lines)


def require_current(repo_root, product, *, cwd=None, git=None, candidate_hint=None) -> dict:
    """Refuse authoring unless the active mission for `product` holds.  The record is returned for the launcher to log."""
    rec = derive(repo_root, product=product, cwd=cwd, git=git, candidate_hint=candidate_hint)
    if rec["status"] != "CURRENT":
        raise ActiveMissionRefused(f"{product}: the active mission is {rec['status']}: " + ("; ".join(rec["problems"]) or rec.get("reason", "")))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="active-mission", description=__doc__)
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--product")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rec = derive(a.repo_root, product=a.product)
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    print(json.dumps(rec, indent=1, default=str) if a.json else render(rec))
    return {"CURRENT": 0, "MISMATCH": 1}.get(rec["status"], 2)


if __name__ == "__main__":
    sys.exit(main())
