"""Lord Z handlers for the finish mission (tools/af/mission.py).  Product code: it supplies Lord Z's captures, capture chains and measurement adapters; scheduling, ownership and budgets stay in the shared mission driver.

Actions (avatar-projects/lord-z/mission.json -> handlers):
  inspect    INSPECT <item>|appearance   the candidate's Unity captures (capture-map.json) go, with the approved references that apply, to the inspecting worker (tools/af/inspect_worker.py).  The capture run carries the
             candidate -> export -> import -> capture chain (factory/avatar/capture_chain.py); a capture that does not prove it is refused before the worker runs.  An inconclusive result (cropped / inadequate capture) is not
             re-run on the same images: it asks for a better capture (engineering), certifies nothing and opens no repair.
  measure    MEASURE / BUILD <obligation>  runs the product's ACTIVE measurement adapter for the obligation kind.  An adapter that exists but has not been audited on this candidate is INACTIVE (avatar-projects/lord-z/mission-adapters.json);
             a kind with no adapter at all is reported as missing capability.  Either way the answer is `needs_engineering`, never a pass.
  engineer   ENGINEER <obligation|defect>  audits an existing adapter on the actual candidate and activates it (writes the registry with the audit evidence), or reports exactly what is missing.  It does not invent a measurement.
  prepare    PREPARE_REPAIR / REASSESS_REPAIR / VERIFY_*  executes the next entry of avatar-projects/lord-z/repair-plans.json for the defect through finish.run_repair (the registered writers and the Blender queue).  No plan entry left = needs_engineering.
All results name what they produced; a handler that produced nothing returns nothing and the driver records no_progress."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from factory.avatar import coverage as CV, defect_inventory as DI, finish as FIN
from tools.af import inspect_worker as IW
from factory.supervisor.lease import builds_root

PRODUCT = "lord-z"
REGISTRY = "avatar-projects/lord-z/mission-adapters.json"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _jload(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _candidate(repo, spec):
    manifest = _jload(Path(repo) / "manifests" / ("%s.json" % spec["avatar_id"]))
    product, tag, sha = FIN.resolve_candidate(repo, manifest)
    ptr = _jload(Path(repo) / "avatar-projects" / product / "ship" / ("SHIP-CANDIDATE-%s.json" % tag))
    return product, tag, sha, ptr.get("candidate_path") or ptr.get("current")


def unity_assembly(cfg, avatar_id):
    """{assembly_sha256, classes} of the avatar's OWN Unity project as it is now (factory.avatar.capture_chain.assembly_identity), or None when the project does not exist."""
    from factory.avatar import capture_chain as CC
    root = Path(cfg.get("canonical_root", "C:/Projects/vrchat-avatar-factory"))
    return CC.assembly_binding(CC.assembly_identity(root / "builds" / "_unity" / avatar_id, cfg.get("unity_asset_root", "Assets/LordZ")))


def stamp_assembly(cfg, avatar_id, out_dir):
    """Record, beside a capture / dump a Unity job just made, the assembly it was taken on (<out_dir>/assembly.json).  Evidence reduced from that capture copies this record; evidence from a capture
    that has none is 'measured, configuration unbound' and is re-captured, never relabelled."""
    b = unity_assembly(cfg, avatar_id)
    if b is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "assembly.json").write_text(json.dumps(b, indent=1), encoding="utf-8", newline="\n")
    return b


def assembly_of(out_dir):
    d = _jload(Path(out_dir) / "assembly.json") if (Path(out_dir) / "assembly.json").is_file() else None
    return d if isinstance(d, dict) and d.get("classes") else None


def current_dir(base):
    """Where a capture family currently lives: <base> itself, or the newer sibling directory named by <base>.current.json.  A re-capture never moves, renames or deletes an earlier capture (records and
    review packets cite its paths); it is written to a NEW sibling and this pointer is moved."""
    base = Path(base)
    ptr = _jload(Path(str(base) + ".current.json")) if Path(str(base) + ".current.json").is_file() else None
    if isinstance(ptr, dict) and ptr.get("dir") and Path(ptr["dir"]).is_dir():
        return Path(ptr["dir"])
    return base


def fresh_dir(base):
    """A directory for a NEW capture of this family: <base> when nothing exists there yet, else a new sibling <base>-<UTC stamp>.  Call set_current() once the capture is complete."""
    base = Path(base)
    if not base.exists() and not Path(str(base) + ".current.json").is_file():
        return base
    stamp, k = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), 0
    target = base.with_name("%s-%s" % (base.name, stamp))
    while target.exists():
        k += 1
        target = base.with_name("%s-%s-%d" % (base.name, stamp, k))
    return target


def set_current(base, target, why=""):
    base, target = Path(base), Path(target)
    if target != base or Path(str(base) + ".current.json").is_file():
        Path(str(base) + ".current.json").write_text(json.dumps({"dir": str(target).replace("\\", "/"), "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "previous": str(current_dir(base)).replace("\\", "/"),
                                                                 "why": why}, indent=1), encoding="utf-8", newline="\n")
    return target


def bound_assembly(cfg, avatar_id, out_dir):
    """The binding a measurement reduced from the capture in `out_dir` records: the stamp written beside the capture -- expressed in the CURRENT class definition when the raw assembly is byte-identical to
    the one stamped (same assembly_sha256), so a change of definition never strands evidence of an unchanged assembly and never upgrades evidence of a changed one."""
    stamp = assembly_of(out_dir)
    now = unity_assembly(cfg, avatar_id)
    if stamp is not None and now is not None and stamp.get("assembly_sha256") == now.get("assembly_sha256"):
        return now
    return stamp


def capture_chain(repo, cfg, spec, group, cand_path):
    """The declared candidate -> export -> import -> capture relationship for one capture group of the CURRENT candidate; capture_chain.verify re-derives it from the files."""
    avatar_id = spec["avatar_id"]
    root = Path(cfg.get("canonical_root", "C:/Projects/vrchat-avatar-factory"))
    caps = builds_root(repo) / "_avatar" / cfg.get("candidate_dir", avatar_id) / "captures"
    project = root / "builds" / "_unity" / avatar_id
    from factory.avatar import capture_chain as CC
    conf_sha = CC.configuration_sha256(project)                      # the Unity-side configuration this capture shows (same blend sha != same configuration)
    return {"candidate": {"path": str(cand_path)}, "build_report": str(builds_root(repo) / "_avatar" / avatar_id / "test-report.json"),
            "import": {"project": str(project), "asset": cfg.get("unity_asset", "Assets/LordZ/Model/lord-z.fbx")},
            "configuration": ({"path": str(project / "tpose-skeleton.json"), "sha256": conf_sha, **(assembly_of(caps / group) or unity_assembly(cfg, avatar_id) or {})} if conf_sha else None),
            "unity_run": str(caps / group / "DONE.json")}


def _declaration_newer(repo, doc):
    """True when the obligation declarations (coverage.json) changed after this document was written: its inconclusive verdict was given under an older criterion and does not decide the new one."""
    import datetime
    try:
        ts = datetime.datetime.fromisoformat(str(doc.get("run_utc"))).timestamp()
        return (Path(repo) / "avatar-projects" / PRODUCT / "coverage.json").stat().st_mtime > ts
    except (OSError, ValueError, TypeError):
        return False


def _run_ok(repo, doc):
    """The document's own capture-run record still exists with the recorded bytes (a later inspection of the same obligation used to overwrite it; a document whose run record changed can no longer be a closure's evidence)."""
    cr = doc.get("capture_run") or {}
    try:
        return bool(cr.get("path")) and _sha(cr["path"]) == cr.get("sha256")
    except OSError:
        return False


def _previous_inconclusive(repo, oid, candidate, image_shas):
    """An earlier inspection of THIS obligation on THIS candidate that was inconclusive over exactly these images: examining them again adds no evidence."""
    d = builds_root(repo) / "_missions" / PRODUCT / "inspections"
    for p in sorted(d.glob("inspection-*.json")) if d.is_dir() else []:
        doc = _jload(p) or {}
        if doc.get("obligation") == oid and doc.get("candidate_sha256") == candidate and _run_ok(repo, doc) and not _declaration_newer(repo, doc):
            shas = {v["image"]["sha256"] for v in doc.get("views", [])}
            if shas == set(image_shas) and any(v.get("verdict") == "INCONCLUSIVE" for v in doc.get("views", [])) and (doc.get("references_applicable") or not (doc.get("worker") or {}).get("kind", "").startswith("reuse")):
                return doc          # a reused record that never saw the approved references does not decide that the capture is inadequate: look again, with them
    return None


def _existing_inspection(repo, oid, candidate, image_shas, mode="standard", cfg=None, avatar_id=None):
    """A VALID inspection of this obligation on this candidate over exactly these images already exists: looking again at unchanged bytes adds nothing (and costs a model call).
    Valid by the SAME rules coverage applies (audit 2026-11-05 finding 8: reuse checked candidate / images / mode only, so it could hand back a document coverage then refused): when the caller names the
    avatar, the capture run must record the Unity assembly it was taken on and the assets this obligation depends on must be unchanged; and the obligation declarations must not have changed since."""
    d = builds_root(repo) / "_missions" / PRODUCT / "inspections"
    best = None
    conf = unity_assembly(cfg, avatar_id) if (cfg is not None and avatar_id and CV.components(repo, PRODUCT)) else None
    for p in sorted(d.glob("inspection-*.json")) if d.is_dir() else []:
        doc = _jload(p) or {}
        if doc.get("obligation") == oid and doc.get("candidate_sha256") == candidate and doc.get("mode", "standard") == mode and {v["image"]["sha256"] for v in doc.get("views", [])} == set(image_shas) and _run_ok(repo, doc):
            if conf is not None and CV.configuration_problems(repo, {"product": PRODUCT}, {"id": oid, "kind": "appearance"}, doc, conf):
                continue
            if _declaration_newer(repo, doc):
                continue
            best = (p, doc)
    return best


ADVERSARIAL = ("SECOND, INDEPENDENT LOOK: a first inspection found these views acceptable. Assume it may have missed something: compare each view against the approved references and the other views, enlarge your attention to edges, rims, seams, "
               "specks, folds and penetration, and report every artefact you can actually see. Do not invent defects: a finding must name what is visible. If after that nothing is visible, say so in the notes.")


def inspect(ctx):
    repo, spec, cfg = Path(ctx["repo"]), ctx["spec"], ctx["config"]
    oid = spec["defect_id"]
    item, kind = oid.split("|")
    if kind != "appearance":
        return {"status": "needs_engineering", "defect_id": oid, "detail": "INSPECT is for appearance obligations, not %s" % oid}
    product, tag, cand_sha, cand_path = _candidate(repo, spec)
    ob = next(o for o in CV.obligations(repo, PRODUCT)[0] if o["id"] == oid)
    cm = _jload(repo / "avatar-projects" / PRODUCT / "ship" / "capture-map.json")
    base = builds_root(repo) / "_avatar" / cfg.get("candidate_dir", spec["avatar_id"]) / "captures"
    views, missing, groups = {}, [], set()
    for v in ob["needs"].get("views") or []:
        rel = cm["views"].get(v)
        cands = [base / r for r in ([rel] if isinstance(rel, str) else (rel or []))]          # a view may list captures in preference order (the full-height recapture before the old cropped still)
        p = next((c for c in cands if c.is_file()), None)
        if p and p.is_file():
            views[v] = p
            groups.add(p.relative_to(base).parts[0])                                           # the capture run (its DONE.json) is the first directory under captures/
        else:
            missing.append(v)
    if missing:
        return {"status": "needs_engineering", "defect_id": oid, "detail": "no capture of this candidate for view(s) %s: a capture adapter is required" % ", ".join(missing)}
    if len(groups) != 1:
        return {"status": "needs_engineering", "defect_id": oid, "detail": "the views of %s span %s capture runs; one inspection needs one proven capture run" % (oid, sorted(groups))}
    group = groups.pop()
    mode = spec.get("mode", "standard")
    have = _existing_inspection(repo, oid, spec["candidate_sha256"], [IW.sha(p) for p in views.values()], mode, cfg=cfg, avatar_id=spec.get("avatar_id"))
    if have is not None and not any(v.get("verdict") == "INCONCLUSIVE" for v in have[1]["views"]):
        verdicts = {v["view"]: v["verdict"] for v in have[1]["views"]}
        if all(x == "CLEAN" for x in verdicts.values()):
            return {"status": "done", "detail": "already inspected clean on these exact images", "produced": [str(have[0])], "cached": True}
        return {"status": "done", "detail": "already inspected on these exact images: %s -- the findings need a repair, not another look" % verdicts, "produced": [str(have[0])], "cached": True, "doc": str(have[0])}
    prev = _previous_inconclusive(repo, oid, spec["candidate_sha256"], [IW.sha(p) for p in views.values()])
    if prev is not None and prev.get("mode", "standard") == mode:
        need = [f.get("symptom") for v in prev["views"] for f in v.get("findings", []) if f.get("category") in ("CAPTURE_FAILURE", "HYPOTHESIS")]
        prev_path = next((str(p) for p, d in _inspection_docs(repo) if d is prev or (d.get("obligation") == oid and d.get("candidate_sha256") == spec["candidate_sha256"] and d.get("mode", "standard") == mode and {v["image"]["sha256"] for v in d.get("views", [])} == {IW.sha(p) for p in views.values()})), None)
        # the earlier document still judges the views it could see: it is handed back so a defect whose own views it examined is not blocked by a view it does not name
        return {"status": "needs_engineering", "defect_id": oid, "detail": "these exact captures were already inconclusive (%s): a better capture is needed, not another look" % "; ".join(x for x in need if x)[:300], **({"produced": [prev_path], "doc": prev_path} if prev_path else {})}
    run_path = builds_root(repo) / "_missions" / PRODUCT / "captures" / ("run-%s-%s-%s.json" % (oid.replace("|", "_"), spec["candidate_sha256"][:12], hashlib.sha256("".join(sorted(IW.sha(p) for p in views.values())).encode()).hexdigest()[:10]))
    if run_path.is_file() and (_jload(run_path) or {}).get("candidate_sha256") == spec["candidate_sha256"]:
        run = {"path": str(run_path), "sha256": _sha(run_path)}                              # the same images of the same candidate: the existing run record stays (rewriting it would change its bytes and invalidate every document bound to it)
    else:
        run = IW.write_capture_run(repo, run_path, spec["candidate_sha256"],
                                   list(views.values()), "Unity Editor captures of the candidate project", chain=capture_chain(repo, cfg, spec, group, cand_path))
    refs = [str(repo / r["path"]) for r in ob["needs"].get("references") or [] if (repo / r["path"]).is_file()]
    res = IW.inspect(repo, PRODUCT, spec["lineage"], spec["candidate_sha256"], oid, run["path"], views, references=refs, criterion=" ".join(x for x in (cfg.get("inspection_criterion", ""), ob["needs"].get("criterion", ""), ADVERSARIAL if mode == "adversarial" else "") if x), regions=ob["needs"].get("regions") or (), mode=mode)
    if not res["valid"]:
        return {"status": "failed", "detail": "inspection invalid: %s" % "; ".join(res["problems"])[:500], "problems": res["problems"]}
    out = {"status": "done", "detail": "covered" if res["covered"] else "opened %s joined %s existing %s inconclusive %s" % (res["defects"], [j["defect_id"] if isinstance(j, dict) else j for j in res["joined"]], res["existing"], [i["view"] for i in res["inconclusive"]]),
           "produced": [res["document_path"]]}
    if res["inconclusive"]:
        out.update(status="needs_engineering", defect_id=oid, detail=out["detail"] + " -- capture inadequate: " + "; ".join(n for i in res["inconclusive"] for n in i["needs"])[:300])
    return out


# ---- measurement adapters ----------------------------------------------------------------------------------------------------------------------------------------------------
def build_report(repo, spec, cfg):
    """The Build & Test report of the candidate: PASS, bound to the candidate blend, with a bundle on disk.  Records the coverage row; measures nothing itself."""
    product, tag, cand_sha, _ = _candidate(repo, spec)
    rp = builds_root(repo) / "_avatar" / spec["avatar_id"] / "test-report.json"
    rep = _jload(rp)
    if rep is None:
        raise RuntimeError("no Build & Test report at %s" % rp)
    pb = rep.get("provenance_binding") or {}
    if rep.get("result") != "PASS" or (pb.get("candidate_blend") or {}).get("sha256") != cand_sha:
        raise RuntimeError("the report is not a PASS bound to the current candidate")
    bundle = rep.get("bundle") or {}
    if not bundle.get("sha256"):
        raise RuntimeError("the report names no bundle")
    row = CV.record(repo, {"product": product, "candidate_sha256": cand_sha, "obligation": "build|build", "evidence": {"path": str(rp), "sha256": _sha(rp)}, "tool": "tools/phase/lord_z_mission_handlers.build_report"})
    return [str(rp), row["id"]]


class _single_flight:
    """One capture run at a time per adapter: concurrent ENGINEER tasks asking for the same capture must not delete each other's output or race the Unity project.  A holder that died (pid + creation time) releases it."""
    def __init__(self, repo, name, wait=1800):
        self.path = builds_root(repo) / "_missions" / PRODUCT / ("adapter-%s.lock" % name)
        self.wait = wait

    def __enter__(self):
        import time
        from tools.af import mission as MS
        self.path.parent.mkdir(parents=True, exist_ok=True)
        end = time.time() + self.wait
        while True:
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, json.dumps(MS.ident(os.getpid())).encode())
                os.close(fd)
                return self
            except FileExistsError:
                holder = _jload(self.path)
                if holder is not None and not MS.alive(holder):
                    try:
                        self.path.unlink()
                    except OSError:
                        pass
                    continue
                if time.time() > end:
                    raise TimeoutError("adapter lock busy")
                time.sleep(2)

    def __exit__(self, *exc):
        try:
            self.path.unlink()
        except OSError:
            pass


def _capture_params(cfg):
    return {"whole_half": 1.05, "whole_y": 1.03, "collar_half": float(cfg.get("capture_collar_half", 0.20)), "collar_close_half": float(cfg.get("capture_collar_close_half", 0.13))}


def _capture_current(repo, spec, cfg):
    """True when the hires captures of THIS candidate already exist and prove their chain (nothing to redo)."""
    product, tag, cand_sha, cand_path = _candidate(repo, spec)
    out = builds_root(repo) / "_avatar" / cfg.get("candidate_dir", spec["avatar_id"]) / "captures" / "hires"
    names = ["rest_front", "rest_side", "rest_back", "rest_threeq", "rest_collar_front", "rest_collar_threeq", "rest_collar_back", "rest_collar_close_front", "rest_collar_close_threeq"]
    if not all((out / (n + ".png")).is_file() for n in names) or (_jload(out / "params.json") or {}) != _capture_params(cfg):         # new framing parameters are a revised implementation: capture again
        return None
    from factory.avatar import capture_chain as CC
    run = IW.write_capture_run(repo, builds_root(repo) / "_missions" / PRODUCT / "captures" / ("hires-probe-%s.json" % cand_sha[:12]), cand_sha, [out / (n + ".png") for n in names], "AFGarment.Run hires audit",
                               chain=capture_chain(repo, cfg, spec, "hires", cand_path))
    ok, _ = CC.verify(repo, json.loads(Path(run["path"]).read_text(encoding="utf-8")), cand_sha)
    return [str(out / "DONE.json"), run["path"]] if ok else None


def capture_hires(repo, spec, cfg):
    with _single_flight(repo, "capture"):
        have = _capture_current(repo, spec, cfg)
        if have:
            return have
        return _capture_hires(repo, spec, cfg)


def _capture_hires(repo, spec, cfg):
    """Re-capture the current candidate in its Unity project with a frame that holds the whole avatar (head in view) and collar close-ups: one AFGarment.Run through the Unity job runner (closes the Editor when it finishes), then the
    capture chain is verified on the new images.  The project is the candidate's own import (the chain checks the imported asset equals the export)."""
    import shutil
    import subprocess
    import sys
    product, tag, cand_sha, cand_path = _candidate(repo, spec)
    avatar = spec["avatar_id"]
    root = Path(cfg.get("canonical_root", "C:/Projects/vrchat-avatar-factory"))
    proj = root / "builds" / "_unity" / avatar
    out = builds_root(repo) / "_avatar" / cfg.get("candidate_dir", avatar) / "captures" / "hires"
    if out.exists():
        shutil.rmtree(out)
    ed = proj / "Assets" / "AFCapture" / "Editor"
    ed.mkdir(parents=True, exist_ok=True)
    for f in (Path(repo) / "unity" / "review" / "AFCapture").glob("*.cs"):
        shutil.copy2(f, ed / f.name)
    log = out.parent / ("hires-%s.log" % cand_sha[:12])
    out.parent.mkdir(parents=True, exist_ok=True)
    args = [sys.executable, "-m", "tools.runtime_probe.unity_run", str(proj), "AFGarment.Run", str(log), "-afCaptureOut", str(out),
            "-afPrefab", "Assets/LordZ/Prefabs/LordZ_Ship_%s_rt.prefab" % tag, "-afFxController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel",
            "-afHostToggle", "Toggle_trousers_off", "-afPoses", "rest", "-afWholeHalf", "1.05", "-afWholeY", "1.03", "-afCollar", "1", "-afCollarHalf", repr(_capture_params(cfg)["collar_half"]), "-afCollarClose", repr(_capture_params(cfg)["collar_close_half"]), "-afCollarToggle", cfg.get("collar_toggle", "Toggle_collar_off"), "-afNoClose", "1"]
    env = dict(os.environ, UNITY_BATCH="0", AF_AVATAR_ID=avatar, AF_OPERATION="capture-hires")
    r = subprocess.run(args, cwd=str(Path(repo)), env=env, capture_output=True, text=True, timeout=int(cfg.get("capture_timeout", 1800)))
    done = _jload(out / "DONE.json") or {}
    if done.get("status") != "COMPLETED":
        raise RuntimeError("the Unity capture run did not complete (rc %s, marker %s): %s" % (r.returncode, done.get("status"), (r.stdout or r.stderr)[-300:]))
    names = ["rest_front", "rest_side", "rest_back", "rest_threeq", "rest_collar_front", "rest_collar_threeq", "rest_collar_back", "rest_collar_close_front", "rest_collar_close_threeq"]
    missing = [n for n in names if not (out / (n + ".png")).is_file()]
    if missing:
        raise RuntimeError("the capture run left no image for %s" % missing)
    (out / "params.json").write_text(json.dumps(_capture_params(cfg)), encoding="utf-8")
    from factory.avatar import capture_chain as CC
    run = IW.write_capture_run(repo, builds_root(repo) / "_missions" / PRODUCT / "captures" / ("hires-probe-%s.json" % cand_sha[:12]), cand_sha, [out / (n + ".png") for n in names], "AFGarment.Run hires audit",
                               chain=capture_chain(repo, cfg, spec, "hires", cand_path))
    ok, why = CC.verify(repo, json.loads(Path(run["path"]).read_text(encoding="utf-8")), cand_sha)
    if not ok:
        raise RuntimeError("the new captures do not prove their chain to the candidate: %s" % "; ".join(why))
    return [str(out / "DONE.json"), run["path"]]


TAIL_CENTRE = (0.001, 0.9077, -0.1214)
CLOTH_POSES = "rest,zero,crouch,sit,lhip90,rhip90,lsit,lcrouch"


def cloth_run_base(repo, avatar_id):
    return builds_root(repo) / "_avatar" / avatar_id / "regression" / "dump"


def _cloth_run_dir_legacy(repo, avatar_id):
    return builds_root(repo) / "_avatar" / avatar_id / "regression" / "dump"


def cloth_run_dir(repo, avatar_id):
    """The directory of the avatar's CURRENT Unity pose pass (the legacy location, or the newer sibling its pointer names)."""
    return current_dir(_cloth_run_dir_legacy(repo, avatar_id))


def capture_cloth(repo, spec, cfg):
    """The Unity-driven pose pass of the current build (AFGarment.Run with -afDump): garment.json (inside-body, behind-host, transition stretch) and the per-pose vertex dumps the cloth measurements read.  Single flight."""
    import shutil
    import subprocess
    with _single_flight(repo, "capture"):
        product, tag, cand_sha, cand_path = _candidate(repo, spec)
        avatar = spec["avatar_id"]
        out = cloth_run_dir(repo, avatar)
        bound = (_jload(out / "params.json") or {}).get("candidate_sha256")
        now = unity_assembly(cfg, avatar)
        was = assembly_of(out)
        same_assembly = was is not None and now is not None and was.get("assembly_sha256") == now.get("assembly_sha256")
        if pass_present(out) and bound in (None, cand_sha) and (same_assembly or cfg.get("allow_unbound_pass")):   # reused only for this candidate AND the Unity assembly it was taken on (a pass that never recorded its assembly is re-made, not relabelled)
            return [str(out / "garment.json")]
        proj = Path(cfg.get("canonical_root", "C:/Projects/vrchat-avatar-factory")) / "builds" / "_unity" / avatar
        base = cloth_run_base(repo, avatar)
        out = fresh_dir(base)                                                    # an earlier pass (another assembly, or one that never recorded its assembly) stays where it is; the new pass gets its own directory
        ed = proj / "Assets" / "AFCapture" / "Editor"
        for f in (Path(repo) / "unity" / "review" / "AFCapture").glob("*.cs"):
            shutil.copy2(f, ed / f.name)
        out.parent.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, "-m", "tools.runtime_probe.unity_run", str(proj), "AFGarment.Run", str(out.parent / ("cloth-%s.log" % cand_sha[:12])), "-afCaptureOut", str(out),
                "-afPrefab", "Assets/LordZ/Prefabs/LordZ_Ship_%s_rt.prefab" % tag, "-afFxController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel",
                "-afHostToggle", "Toggle_trousers_off", "-afPoses", CLOTH_POSES, "-afFrames", "10", "-afSeqKeys", "zero,lhip90,zero,rhip90,zero,lsit,zero,rsit,zero", "-afDump", str(out / "dump")]
        r = subprocess.run(args, cwd=str(Path(repo)), env=dict(os.environ, UNITY_BATCH="0", AF_AVATAR_ID=avatar, AF_OPERATION="capture-cloth"), capture_output=True, text=True, timeout=int(cfg.get("capture_timeout", 1800)))
        done = _jload(out / "DONE.json") or {}
        if done.get("status") != "COMPLETED" or not pass_present(out):
            raise RuntimeError("the pose pass did not complete (rc %s, marker %s): %s" % (r.returncode, done.get("status"), (r.stdout or r.stderr)[-300:]))
        (out / "params.json").write_text(json.dumps({"candidate_sha256": cand_sha, "poses": CLOTH_POSES}), encoding="utf-8", newline="\n")
        stamp_assembly(cfg, avatar, out)
        set_current(base, out, "pose pass of %s on the current Unity assembly" % cand_sha[:12])
        return [str(out / "garment.json")]


def parent_avatar(repo, spec):
    product, tag, cand_sha, cand_path = _candidate(repo, spec)
    ptr = _jload(Path(repo) / "avatar-projects" / PRODUCT / "ship" / ("SHIP-CANDIDATE-%s.json" % tag)) or {}
    pt = (ptr.get("succeeds") or {}).get("tag")
    return ("lord-z-ship-%s" % pt) if pt else None


def pass_present(run_dir):
    run_dir = Path(run_dir)
    return (run_dir / "garment.json").is_file() and (run_dir / "dump" / "crouch_driven_V.f32").is_file()


NO_BASELINE = "no parent baseline: the parent's pose pass does not exist, so no regression can be judged"


def measure_cloth(repo, spec, cfg, row):
    """(after, before, regressions) of the exact candidate's pose pass against its parent's, or None when the pass of this build does not exist yet.  A parent WITHOUT a pass is a missing baseline: that is a REQUIRED prerequisite
    reported as a regression entry (the successor is not judged clean against nothing); only a root candidate (no parent at all) has nothing to regress against."""
    from tools.phase import cloth_measure as CM
    cur = cloth_run_dir(repo, spec["avatar_id"])
    if not pass_present(cur):
        return None
    after = CM.crouch_metrics(cur, TAIL_CENTRE)
    par = parent_avatar(repo, spec)
    if par is None:
        return after, None, []
    pdir = cloth_run_dir(repo, par)
    if not pass_present(pdir):
        return after, None, [(NO_BASELINE, spec["avatar_id"], par)]
    before = CM.crouch_metrics(pdir, TAIL_CENTRE)
    return after, before, CM.regressions(after, before)


def baseline_missing(regressions):
    return any(r and r[0] == NO_BASELINE for r in regressions or [])


MOUTH_STATES = ("sil", "aa", "E", "ih", "oh", "ou", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "PP", "RR")
MOUTH_OPEN = ("aa", "E", "ih", "oh", "ou")


def capture_mouth(repo, spec, cfg):
    """Tight mouth close-ups of every viseme (AFFace.Run -afMouthClose) of the current candidate, so tongue, teeth, lip rim and cavity can be judged at a scale where they resolve.  Single flight; chain verified on the new images."""
    import shutil
    import subprocess
    with _single_flight(repo, "capture"):
        product, tag, cand_sha, cand_path = _candidate(repo, spec)
        avatar = spec["avatar_id"]
        proj = Path(cfg.get("canonical_root", "C:/Projects/vrchat-avatar-factory")) / "builds" / "_unity" / avatar
        out = builds_root(repo) / "_avatar" / avatar / "captures" / "mouthclose"
        params = {"mouth_close_fov": float(cfg.get("capture_mouth_fov", 5.0)), "mouth_wide_fov": float(cfg.get("capture_mouth_wide_fov", 9.0)), "mouth_yaw": float(cfg.get("capture_mouth_yaw", 35.0))}
        names = [out / "mouth" / ("%s_front.png" % st) for st in MOUTH_STATES] + [out / "mouth" / ("%s_%s.png" % (st, side)) for st in MOUTH_OPEN for side in ("threeq", "threeq2")]
        if all(n.is_file() for n in names) and (_jload(out / "params.json") or {}) == params:
            return [str(out / "DONE.json")]
        if out.exists():
            shutil.rmtree(out)
        ed = proj / "Assets" / "AFCapture" / "Editor"
        for f in (Path(repo) / "unity" / "review" / "AFCapture").glob("*.cs"):
            shutil.copy2(f, ed / f.name)
        log = out.parent / ("mouthclose-%s.log" % cand_sha[:12])
        out.parent.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, "-m", "tools.runtime_probe.unity_run", str(proj), "AFFace.Run", str(log), "-afCaptureOut", str(out), "-afScene", "Assets/LordZ/LordZ_Ship_%s_rt.unity" % tag, "-afFaceMesh", "Lord_Z_Base_Body",
                "-afMouthClose", repr(params["mouth_close_fov"]), "-afMouthWide", repr(params["mouth_wide_fov"]), "-afMouthYaw", repr(params["mouth_yaw"])]
        r = subprocess.run(args, cwd=str(Path(repo)), env=dict(os.environ, UNITY_BATCH="0", AF_AVATAR_ID=avatar, AF_OPERATION="capture-mouthclose"), capture_output=True, text=True, timeout=1800)
        done = _jload(out / "DONE.json") or {}
        missing = [str(n) for n in names if not n.is_file()]
        if done.get("status") != "COMPLETED" or missing:
            raise RuntimeError("the mouth close-up run did not complete (rc %s, marker %s, missing %d): %s" % (r.returncode, done.get("status"), len(missing), (r.stdout or r.stderr)[-300:]))
        (out / "params.json").write_text(json.dumps(params), encoding="utf-8")
        return [str(out / "DONE.json")]


def capture_nose(repo, spec, cfg):
    """Nose / nostril close-ups (AFFace.Run -afNoseClose) of the current candidate: neutral and wide-open vowel, front and both three-quarters, so nostril rims and speckle resolve (the full-face frame shows them at ~7 px).  Single flight; the output
    folder is bound to the candidate by the capture run the inspection builds."""
    import shutil
    import subprocess
    with _single_flight(repo, "capture"):
        product, tag, cand_sha, cand_path = _candidate(repo, spec)
        avatar = spec["avatar_id"]
        proj = Path(cfg.get("canonical_root", "C:/Projects/vrchat-avatar-factory")) / "builds" / "_unity" / avatar
        out = builds_root(repo) / "_avatar" / avatar / "captures" / "noseclose"
        params = {"nose_fov": float(cfg.get("capture_nose_fov", 6.0)), "nose_yaw": float(cfg.get("capture_nose_yaw", 35.0)), "nose_up": float(cfg.get("capture_nose_up", 0.036)), "nose_res": int(cfg.get("capture_nose_res", 1024))}
        names = [out / "nose" / ("%s_%s.png" % (st, v)) for st in ("sil", "aa") for v in ("front", "threeq", "threeq2")]
        if all(n.is_file() for n in names) and (_jload(out / "params.json") or {}) == params:
            return [str(out / "DONE.json")]
        if out.exists():
            shutil.rmtree(out)
        ed = proj / "Assets" / "AFCapture" / "Editor"
        for f in (Path(repo) / "unity" / "review" / "AFCapture").glob("*.cs"):
            shutil.copy2(f, ed / f.name)
        log = out.parent / ("noseclose-%s.log" % cand_sha[:12])
        out.parent.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, "-m", "tools.runtime_probe.unity_run", str(proj), "AFFace.Run", str(log), "-afCaptureOut", str(out), "-afScene", "Assets/LordZ/LordZ_Ship_%s_rt.unity" % tag, "-afFaceMesh", "Lord_Z_Base_Body",
                "-afNoseClose", repr(params["nose_fov"]), "-afNoseYaw", repr(params["nose_yaw"]), "-afNoseUp", repr(params["nose_up"]), "-afNoseRes", str(params["nose_res"])]
        r = subprocess.run(args, cwd=str(Path(repo)), env=dict(os.environ, UNITY_BATCH="0", AF_AVATAR_ID=avatar, AF_OPERATION="capture-noseclose"), capture_output=True, text=True, timeout=1800)
        done = _jload(out / "DONE.json") or {}
        missing = [str(n) for n in names if not n.is_file()]
        if done.get("status") != "COMPLETED" or missing:
            raise RuntimeError("the nose close-up run did not complete (rc %s, marker %s, missing %d): %s" % (r.returncode, done.get("status"), len(missing), (r.stdout or r.stderr)[-300:]))
        (out / "params.json").write_text(json.dumps(params), encoding="utf-8")
        return [str(out / "DONE.json")]


DEFORMATION_ITEMS = {
    # obligation item -> the garment.json fields of the Unity pose pass (AFGarment.Run, driven mode) that are ITS deformation evidence
    "trousers": {"host": ["inside_body_fraction", "edge_stretch_max", "edges_over_2x", "fold_overs"]},
    "banner": {"piece": ["behind_host_fraction", "edge_stretch_p99", "edge_stretch_max", "fold_overs", "inside_body_fraction"]},
    "side_strips": {"host": ["edge_stretch_max", "edges_over_2x"]},     # no strip-specific measure exists yet (Codex gap 8): the host figures are recorded AS host figures, not as a strip closure
    "tail_opening": {"tail": ["tail_per_pose"]},
}


def measure_deformation(repo, spec, cfg):
    """The `deformation` coverage adapter (2026-11-03: the registry had none, so trousers|deformation, banner|deformation, side_strips|deformation and
    tail_opening|deformation could never be recorded).  Evidence = the exact candidate's own Unity pose pass (capture_cloth: AFGarment.Run, driven mode,
    CLOTH_POSES) reduced to the item's fields per pose, written beside the pass and recorded as a coverage row for THIS obligation.  It measures; it
    judges nothing, and a side-strip row is explicitly the host's figures until a strip-specific measure exists."""
    from factory.avatar import coverage as CV
    from tools.phase import cloth_measure as CM
    oid = spec["defect_id"]
    item = oid.split("|")[0]
    if item not in DEFORMATION_ITEMS:
        raise RuntimeError("no deformation evidence definition for item %r" % item)
    product, tag, cand_sha, _ = _candidate(repo, spec)
    produced = capture_cloth(repo, spec, cfg)                       # the pass of this exact build (single flight; reuses a bound pass)
    run = cloth_run_dir(repo, spec["avatar_id"])
    g = _jload(run / "garment.json")
    per_pose = {}
    for p in g["poses"]:
        row = {}
        for group, fields in DEFORMATION_ITEMS[item].items():
            if group == "tail":
                continue
            src = p.get(group) or {}
            row.update({f: src.get(f) for f in fields if f in src})
        per_pose[p["pose"]] = row
    crouch = CM.crouch_metrics(run, TAIL_CENTRE)["metrics"]
    strips = None
    if item == "side_strips":
        # 2026-11-05: the strip's OWN figures (tools/phase/strip_measure: the piece is what its toggle owns in the shape-function dump of the same imported renderer), beside the host figures that were all this row had
        try:
            from tools.phase import strip_measure as SM
            strips = SM.measure(run / "dump", builds_root(repo) / "_avatar" / spec["avatar_id"] / "evidence" / "shape-function" / "dump", cfg.get("side_strip_toggle", "Toggle_side_flap_off"))
        except (SystemExit, OSError, ValueError, KeyError) as exc:
            strips = {"unavailable": str(exc)[:300]}
    # the verdict comes from the NAMED defect's own closure criterion (the inventory's metric/op/value), never from a number typed here; an item
    # whose criterion has no metric (side strips: "lower than z2x with no new fold"; tail opening) is recorded UNMEASURED -- measured figures, no PASS
    criterion_by_item = {"trousers": "lz-trouser-clipping", "banner": "lz-banner-burial", "tail_opening": "lz-tail-opening", "side_strips": "lz-side-flap-stretch"}
    verdict, crit_text = "UNMEASURED", None
    try:
        from factory.avatar import defect_inventory as DI
        inv = DI.inventory(repo, product, None, cand_sha)
        crit = next((d.get("closure_criterion") or {} for d in inv["defects"] if d["defect_id"] == criterion_by_item.get(item)), {})
        crit_text = crit.get("text")
        metric, op, value = crit.get("metric"), crit.get("op"), crit.get("value")
        if metric and metric in crouch and op in ("<=", "<", ">=", ">") and isinstance(value, (int, float)):
            m = crouch[metric]
            ok = {"<=": m <= value, "<": m < value, ">=": m >= value, ">": m > value}[op]
            verdict = "PASS" if ok else "FAIL"
    except Exception as exc:                                                                   # noqa: BLE001
        crit_text = "criterion lookup failed: %s" % exc
    doc = {"schema": "af-evidence/1", "type": "MEASUREMENT", "product": product, "obligation": oid, "item": item,
           "subject": {"candidate_sha256": cand_sha, "avatar_id": spec["avatar_id"]},
           **({"configuration": bound_assembly(cfg, spec["avatar_id"], run)} if bound_assembly(cfg, spec["avatar_id"], run) else {}),
           "source": {"garment_json": str(run / "garment.json"), "sha256": _sha(run / "garment.json"), "corrective_mode": g.get("corrective_mode"), "poses": CLOTH_POSES},
           "covers": {oid: {"verdict": verdict, "criterion": crit_text, "measured": {"crouch_metrics": crouch, "per_pose": per_pose, **({"strip_measure": strips} if strips is not None else {})}}},
           "note": "side_strips: `strip_measure` holds the strip's own stretch figures and adjacent-normal reversals (a crease indicator, not an intersection count) per pose and part; `per_pose` is still the HOST trousers' figures, labelled as such.  The defect's criterion is relative to z2x, whose pose-pass dump no longer exists, so no verdict is derived" if item == "side_strips" else "measurement against the named defect's own closure criterion"}
    out = run / ("deformation-%s.json" % item)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    row = CV.record(repo, {"product": product, "candidate_sha256": cand_sha, "obligation": oid, "evidence": {"path": str(out), "sha256": _sha(out)},
                           "tool": "tools/phase/lord_z_mission_handlers.measure_deformation"})
    return [str(out), row["id"]] + list(produced)


ADAPTERS = {"build": build_report, "capture": capture_hires, "capture_mouth": capture_mouth, "capture_nose": capture_nose, "capture_cloth": capture_cloth,
            "deformation": measure_deformation}


def _registry(repo):
    return _jload(Path(repo) / REGISTRY, {"schema": "af-mission-adapters/1", "adapters": {}})


def criterion_measurers(repo, crit):
    """({metric: callable}, [metrics with no registered measurer]) for the numeric clauses of a criterion.  The registry's `criteria` maps a metric NAME to "module:function" with signature
    (repo, spec, cfg, defect row) -> {metrics{}, tool, configuration, produced[]}.  A metric nobody measures is a missing capability to engineer, never a pass and never a cloth measurement by default."""
    from factory.avatar import requirements as RQ
    import importlib
    reg = (_registry(repo).get("criteria") or {})
    fns, missing = {}, []
    for metric, _op, _value in RQ.clauses(crit):
        target = reg.get(metric)
        f = None
        if target and target.count(":") == 1:
            mod, fn = target.split(":")
            try:
                f = getattr(importlib.import_module(mod), fn, None)
            except Exception:                                                                      # noqa: BLE001
                f = None
        if callable(f):
            fns[metric] = f
        else:
            missing.append(metric)
    return fns, missing


def verify_by_measurement(ctx, row, crit, product, cand_sha, cand_path):
    """Closure route of a defect whose criterion is NUMERIC and has registered measurers for every clause: measure on the exact candidate, then
      satisfied  -> typed evidence + a closure event (validated before it is appended);
      not met    -> the defect stays open and goes to its repair path;
      no figure  -> needs_engineering naming what the measurer could not produce.
    Returns None when the criterion has no numeric clause or a clause has no measurer (the caller reports the missing capability)."""
    from factory.avatar import defect_inventory as DI, requirements as RQ
    from tools.phase import finish_evidence as FE
    repo, spec, cfg = Path(ctx["repo"]), ctx["spec"], ctx["config"]
    did = spec["defect_id"]
    if not RQ.clauses(crit):
        return None
    fns, missing = criterion_measurers(repo, crit)
    if missing:
        return None
    measured, tools, produced, conf = {}, [], [], None
    done = {}
    for metric, fn in fns.items():
        if fn not in done:
            try:
                done[fn] = fn(repo, spec, cfg, row)
            except Exception as exc:                                                               # noqa: BLE001
                return {"status": "failed", "detail": "%s: the measurement of %s failed: %s" % (did, metric, str(exc)[:300])}
        out = done[fn] or {}
        if metric not in (out.get("metrics") or {}):
            return {"status": "needs_engineering", "defect_id": did + "|measure", "detail": "%s: the registered measurer produced no value for %s on this candidate" % (did, metric)}
        measured[metric] = out["metrics"][metric]
        tools.append(str(out.get("tool") or getattr(fn, "__name__", "measurer")))
        produced += [p for p in (out.get("produced") or []) if p not in produced]
        conf = conf or out.get("configuration")
    ok, why = DI._criterion_state(crit, measured)
    if ok is not True:
        record_outcome(repo, row, cand_sha, spec)
        if cfg.get("verify_only"):
            return {"status": "failed", "detail": "%s: measured and NOT met (%s); verify_only: no repair started" % (did, why)}
        return prepare(ctx)                                                                        # measured and not met: the defect stays open and needs its repair
    ev = FE.write_evidence(repo, builds_root(repo) / "_avatar" / spec["avatar_id"] / "evidence" / ("%s.measure.json" % did), defect=row, candidate={"path": str(cand_path), "sha256": cand_sha},
                           tool="; ".join(dict.fromkeys(tools)), measured=measured, extra=({"configuration": conf} if conf else None))
    event = {"event": "closure", "defect_id": did, "product": product, "lineage": spec["lineage"], "component": row["component"], "candidate_sha256": cand_sha,
             "closure": {"product": product, "evidence": [ev], "measured": measured}}
    try:
        FIN.record_repair_result(repo, event)                                                      # validated BEFORE it is appended: a closure the reader would reject is never written
    except ValueError as exc:
        return {"status": "failed", "detail": "%s: the closure would not be accepted (%s); nothing was recorded" % (did, str(exc)[:300])}
    return {"status": "done", "detail": "%s: %s measured on the candidate and met; closure recorded" % (did, ", ".join("%s=%s" % kv for kv in measured.items())), "produced": [ev["path"]] + produced}


def _adapter(repo, kind):
    """The adapter for an obligation kind: built in, or a module an engineering assignment registered (`modules` in the registry: kind -> "module:function", signature (repo, spec, cfg) -> [produced paths])."""
    if kind in ADAPTERS:
        return ADAPTERS[kind], "tools.phase.lord_z_mission_handlers:%s" % ADAPTERS[kind].__name__
    target = (_registry(repo).get("modules") or {}).get(kind)
    if not target or target.count(":") != 1:
        return None, None
    import importlib
    mod, fn = target.split(":")
    f = getattr(importlib.import_module(mod), fn, None)
    return (f, target) if callable(f) else (None, None)


SUFFIX_HANDLERS = ("integrate", "inspect_parent")                                             # suffixes handled by a handler of this module, not by an adapter


def adapter_kind(oid):
    """The adapter kind that MEASURE / ENGINEER dispatch for an obligation id `<item or defect>|<suffix>`: the suffix itself, except for the aliases below.  None for an id
    without a suffix (a defect: its work is its plan, see RELEVANT_ADAPTERS) and for the suffixes a handler serves without an adapter (SUFFIX_HANDLERS).
        measure, measure_parent -> capture_cloth    a numeric clause needs the Unity pose pass of the build (or of its parent)
        appearance              -> capture_mouth | capture_nose | capture, by the obligation's item: the capture adapter that makes that obligation's views"""
    if "|" not in oid:
        return None
    kind = oid.split("|", 1)[1]
    if kind in SUFFIX_HANDLERS:
        return None
    if kind in ("measure", "measure_parent"):
        return "capture_cloth"
    if kind == "appearance":
        return "capture_mouth" if oid.startswith(("mouth_close|", "mouth_visemes|")) else ("capture_nose" if oid.startswith("nose|") else "capture")
    return kind


def measure(ctx):
    repo, spec, cfg = Path(ctx["repo"]), ctx["spec"], ctx["config"]
    oid = spec["defect_id"]
    kind = oid.split("|")[1]
    fn, _ = _adapter(repo, kind)
    if fn is None:
        return {"status": "needs_engineering", "defect_id": oid, "detail": "no measurement adapter exists for kind %s (%s): a candidate-bound measurement tool must be written" % (kind, oid)}
    if not (_registry(repo)["adapters"].get(kind) or {}).get("active"):
        return {"status": "needs_engineering", "defect_id": oid, "detail": "the %s adapter exists but has not been audited on this candidate (INACTIVE)" % kind}
    produced = fn(repo, spec, cfg)
    return {"status": "done", "detail": "measured by the %s adapter" % kind, "produced": produced}


def _parent_spec(repo, spec):
    """The spec of the current candidate's PARENT (its own manifest, sha and lineage), or None for a root candidate."""
    par = parent_avatar(repo, spec)
    if not par:
        return None
    product, tag, cand_sha, _ = _candidate(repo, spec)
    ptr = _jload(Path(repo) / "avatar-projects" / PRODUCT / "ship" / ("SHIP-CANDIDATE-%s.json" % tag)) or {}
    psha = (ptr.get("succeeds") or {}).get("current_sha256")
    return dict(spec, avatar_id=par, candidate_sha256=psha or _candidate(repo, dict(spec, avatar_id=par))[2])


def engineer(ctx):
    """ENGINEER <defect|what>: what is missing decides the bounded work (never a plan entry where code or a measurement is missing):
      <defect>                 no executable plan entry          -> plan_assignment (a worker authors ONE plan entry, owner path = the plan file)
      <defect>|measure         this build's pose pass is missing -> run capture_cloth on the current candidate, then finish any successor that waited for this baseline
      <defect>|measure_parent  the parent's pose pass is missing -> run capture_cloth on the PARENT candidate (its own project), so the current build can be judged against it
      <defect>|integrate       a writer's output was never integrated / integration stopped -> resume the integration from that output (no writer runs)
      <defect>|inspect_parent  the parent lacks the matched inspection an outcome needs -> inspect the parent's captures for the defect's obligations
      <item>|appearance        a capture is missing or inadequate -> the capture adapter that makes that obligation's views
      <defect>|fidelity        a reference_match criterion with no af-fidelity/1 producer -> capability assignment for one
      <item>|<kind>            an obligation kind with no adapter -> capability assignment (a worker writes, tests and registers the adapter module; the waiting MEASURE task picks it up)
    An existing adapter is audited on the ACTUAL candidate and activated (registry + audit evidence)."""
    repo, spec = Path(ctx["repo"]), ctx["spec"]
    oid = spec["defect_id"]
    if "|" not in oid:
        return plan_assignment(ctx)                                                              # a defect without an executable plan: bounded engineering assignment to author one
    did, kind = oid.split("|", 1)
    if kind == "integrate":
        return resume_integration(ctx, did)
    if kind == "measure_parent":
        ps = _parent_spec(repo, spec)
        if ps is None:
            return {"status": "failed", "detail": "%s has no parent candidate: nothing to baseline" % spec["avatar_id"]}
        try:
            produced = capture_cloth(repo, ps, ctx["config"])
        except Exception as exc:                                                              # noqa: BLE001
            return {"status": "failed", "detail": "the parent's pose pass (%s) failed: %s" % (ps["avatar_id"], exc)}
        return {"status": "done", "detail": "pose pass of the parent %s captured (baseline for %s)" % (ps["avatar_id"], spec["avatar_id"]), "produced": produced}
    if kind == "inspect_parent":
        return inspect_parent(ctx, did)
    kind = adapter_kind(oid)                                                                    # the ONE mapping from an obligation id to its adapter kind; the retry fingerprint reads the same function
    fn, target = _adapter(repo, kind)
    if fn is None:
        return capability_assignment(ctx, kind, did)
    product, tag, cand_sha, _ = _candidate(repo, spec)
    try:
        # the audit is the adapter run on the real candidate; its row is the audit evidence (and covers the obligation honestly if it passes)
        produced = fn(repo, spec, ctx["config"])
    except Exception as exc:                                                                  # noqa: BLE001
        return {"status": "failed", "detail": "audit of the %s adapter on candidate %s failed: %s" % (kind, cand_sha[:12], exc)}
    reg = _registry(repo)
    reg["adapters"][kind] = {"active": True, "audited_on_candidate": cand_sha, "audit_evidence": produced[0], "audit_sha256": _sha(produced[0]), "function": target}
    p = repo / REGISTRY
    p.write_text(json.dumps(reg, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    out = {"status": "done", "detail": "adapter %s audited on %s and activated" % (kind, cand_sha[:12]), "produced": [str(p)] + produced}
    if kind == "capture_cloth":
        fin = finish_unmeasured(repo, ctx["config"], spec, did)                                   # a successor that was integrated but could not be judged (this baseline was missing) is judged now
        if fin:
            out.update(fin)
    return out


CAPABILITY_BRIEFS = {
    "fidelity": {"module": "tools/phase/fidelity_compare.py", "test": "tests/unit/phase/test_fidelity_compare.py",
                 "deliverable": "Write the af-fidelity/1 producer: tools/phase/fidelity_compare.py with `compare(repo, spec, cfg) -> [document path]` that takes the defect's reference_views (approved references, hash-bound) and the candidate's "
                                "capture views named by the defect's closure_criterion (capture-map.json resolves view -> image), sends matched pairs to the inspecting model (reuse tools/af/inspect_worker.py's runner and document conventions), and "
                                "writes {schema: 'af-fidelity/1', product, candidate_sha256, defect_id, references: [{path, sha256}], candidate_views: [{view, path, sha256}], views: [{view, verdict: MATCH|MISMATCH|INCONCLUSIVE, differences: [text]}], worker} "
                                "under builds/_missions/lord-z/fidelity/. Register it in avatar-projects/lord-z/mission-adapters.json under modules.fidelity = 'tools.phase.fidelity_compare:compare' (do NOT set adapters.fidelity.active: the mission audits it on the real candidate). "
                                "Unit-test it with a stub runner (no model call, no Unity)."},
}


def capability_assignment(ctx, kind, did):
    """A MISSING capability (adapter kind, fidelity producer) is coding work with code ownership: the worker writes, tests and registers the module; the controller's acceptance proves the mission can call it (`probe-adapter`)."""
    from tools.af import engineering_worker as EW
    repo, spec = Path(ctx["repo"]), ctx["spec"]
    product, tag, cand_sha, cand_path = _candidate(repo, spec)
    kb = CAPABILITY_BRIEFS.get(kind) or {
        "module": "tools/phase/lord_z_measure_%s.py" % kind, "test": "tests/unit/phase/test_lord_z_measure_%s.py" % kind,
        "deliverable": ("Write the candidate-bound measurement adapter for obligation kind %r: tools/phase/lord_z_measure_%s.py with `measure(repo, spec, cfg) -> [produced paths]` (spec = {avatar_id, candidate_sha256, lineage, defect_id}; "
                        "the obligation is spec['defect_id'] = '<item>|%s'). Read avatar-projects/lord-z/coverage.json for what that obligation needs, reuse the existing Unity run outputs under builds/_avatar/<avatar_id>/ (captures, regression, "
                        "test-report.json; unity/review/AFCapture/*.cs for what the tools emit) and the existing readers in tools/phase (cloth_measure, opening_motion_metrics); the adapter must bind its evidence to the exact candidate sha "
                        "(factory/avatar/coverage.record) and refuse evidence of another candidate. Register it in avatar-projects/lord-z/mission-adapters.json under modules.%s = 'tools.phase.lord_z_measure_%s:measure' (do NOT set adapters.%s.active: "
                        "the mission audits it on the real candidate). Unit-test it on synthetic files; do not run Unity or Blender.") % (kind, kind, kind, kind, kind, kind)}
    brief = {"id": "cap-%s" % kind, "product": PRODUCT, "candidate_sha256": cand_sha, "deliverable": kb["deliverable"],
             "owner_paths": [kb["module"], kb["test"], REGISTRY], "acceptance": [sys.executable, "-m", "tools.phase.lord_z_mission_handlers", "probe-adapter", kind, "--test", kb["test"]],
             "context": [REGISTRY, "avatar-projects/lord-z/coverage.json", "tools/phase/lord_z_mission_handlers.py", "tools/phase/cloth_measure.py", "tools/af/inspect_worker.py", "factory/avatar/coverage.py"],
             "sparse": ["unity/review"], "timeout": 2400, "max_turns": 60}
    res = EW.run(repo, brief)
    if res["status"] == "integrated":
        return {"status": "done", "detail": "capability %s (for %s) implemented, tested and registered by an engineering worker (%s); the waiting task picks it up" % (kind, did, res.get("merged_head", "")[:10]), "produced": [str(repo / REGISTRY)]}
    return {"status": "failed", "detail": "capability assignment %s for %s: %s: %s" % (kind, did, res["status"], str(res.get("detail", ""))[:300])}


def probe_adapter(repo, kind, test=None):
    """Acceptance of a capability assignment, run by the controller in the worker's tree: the module is registered, importable and callable with the adapter signature, and its own tests pass.  No Unity, no Blender."""
    import subprocess
    repo = Path(repo)
    if test:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test], cwd=str(repo), capture_output=True, text=True, timeout=900)
        if r.returncode:
            return False, "tests failed: %s" % (r.stdout + r.stderr)[-600:]
    fn, target = _adapter(repo, kind)
    if fn is None:
        return False, "no callable registered for %s in %s (modules.%s)" % (kind, REGISTRY, kind)
    import inspect as _ins
    params = list(_ins.signature(fn).parameters)
    if len(params) < 3:
        return False, "%s must accept (repo, spec, cfg)" % target
    if (_registry(repo)["adapters"].get(kind) or {}).get("active"):
        return False, "the assignment must not activate the adapter itself (the mission audits it on the real candidate)"
    return True, "%s registered as %s" % (kind, target)


# ---- repairs --------------------------------------------------------------------------------------------------------------------------------------------------------------------
def prepare(ctx):
    """One repair at a time on the CURRENT candidate: concurrent verify tasks queue here, and a task whose candidate moved on (an earlier repair became the successor) stops and is replanned on the new one instead of forking the line."""
    from tools.af import mission as MS
    spec = ctx["spec"]
    with _single_flight(ctx["repo"], "repair", wait=7200):
        now = MS.current_avatar(ctx["repo"], PRODUCT, spec["avatar_id"])
        if now != spec["avatar_id"]:
            return {"status": "failed", "detail": "the candidate moved to %s while this repair waited; it is replanned on the successor" % now}
        return _prepare(ctx)


def _inspection_docs(repo):
    """Every inspection document of the product, oldest first (by file mtime), as (path, doc)."""
    d = builds_root(repo) / "_missions" / PRODUCT / "inspections"
    return [(p, _jload(p) or {}) for p in sorted(d.glob("inspection-*.json"), key=lambda x: x.stat().st_mtime)] if d.is_dir() else []


def _parent_sha(repo, spec):
    product, tag, cand_sha, _ = _candidate(repo, spec)
    ptr = _jload(Path(repo) / "avatar-projects" / PRODUCT / "ship" / ("SHIP-CANDIDATE-%s.json" % tag)) or {}
    return (ptr.get("succeeds") or {}).get("current_sha256")


def matched_pairs(repo, row, cand_sha, parent_sha):
    """The inspection documents an attempt's outcome may be judged by: for each of the defect's obligations and each mode, the LATEST document on the exact parent and the latest on the output candidate that both carry every
    view the criterion names.  A document about another obligation, another mode, another candidate or without the views is not evidence about this defect (its silence is not a clean observation)."""
    crit = row.get("closure_criterion") or {}
    obligations = [o for o in (crit.get("obligations") or [crit.get("obligation")]) if o]
    views = set(crit.get("views") or [])
    docs = _inspection_docs(repo)
    try:
        declared = {o["id"]: set((o.get("needs") or {}).get("views") or []) for o in CV.obligations(repo, PRODUCT)[0]}
    except Exception:                                                                         # noqa: BLE001 - no coverage declaration: every criterion view must be in the document
        declared = {}

    def latest(sha, ob, mode):
        # the criterion's views may span several obligations' captures (mouth vs mouth-close): a document counts for an obligation when it holds at least one of the criterion views that obligation provides
        need = (views & declared[ob]) if declared.get(ob) else views
        best = None
        for p, doc in docs:
            if doc.get("candidate_sha256") != sha or doc.get("obligation") != ob or doc.get("mode", "standard") != mode:
                continue
            have = {v.get("view") for v in doc.get("views", [])}
            if not (need & have):
                continue
            best = (p, doc, have)
        return best, need

    def conclusive(doc):
        """Views of a document that carry an OBSERVATION: verdict CLEAN or DEFECT with no capture failure.  An INCONCLUSIVE view, a view with a capture-failure finding or an unknown verdict observed nothing: its silence is not a clean look."""
        out = set()
        for v in doc.get("views", []):
            fs = v.get("findings", [])
            if v.get("verdict") in ("CLEAN", "DEFECT") and not any(f.get("category") == "CAPTURE_FAILURE" for f in fs):
                out.add(v.get("view"))
        return out

    def count(doc, on_views):
        return sum(1 for v in doc.get("views", []) if v.get("view") in on_views for f in v.get("findings", []) if f.get("category") == "CONFIRMED_DEFECT" and CV.finding_resolves_to(repo, doc, f) == row["defect_id"])
    pairs, missing = [], []
    for ob in obligations:
        for mode in ("standard", "adversarial"):
            (a, need), (b, _) = (latest(cand_sha, ob, mode) if cand_sha else (None, set())), (latest(parent_sha, ob, mode) if parent_sha else (None, set()))
            if a and b:
                both = conclusive(a[1]) & conclusive(b[1])                                       # the comparison is made on the views BOTH documents actually OBSERVED (conclusive); anything else is recorded as not compared
                common = sorted(both & (need or both))
                inconclusive = sorted((need & ((a[2] - conclusive(a[1])) | (b[2] - conclusive(b[1])))))
                if not common:
                    missing.append({"obligation": ob, "mode": mode, "parent": False, "output": False, "no_common_views": True, "views_inconclusive": inconclusive})
                    continue
                not_compared = sorted(need - set(common))
                pairs.append({"obligation": ob, "mode": mode, "before": count(b[1], common), "now": count(a[1], common), "parent_doc": str(b[0]), "output_doc": str(a[0]),
                              "views_compared": common, "views_not_compared": not_compared, "views_inconclusive": inconclusive, "complete": not not_compared})
            else:
                missing.append({"obligation": ob, "mode": mode, "parent": b is None, "output": a is None})
    return pairs, missing


def candidate_tags(repo):
    """{candidate blend sha256: tag} over the line's SHIP-CANDIDATE pointers, and {tag: parent sha256}."""
    by_sha, parent_of = {}, {}
    for p in (Path(repo) / "avatar-projects" / PRODUCT / "ship").glob("SHIP-CANDIDATE-*.json"):
        j = _jload(p) or {}
        if j.get("current_sha256"):
            t = p.stem.split("SHIP-CANDIDATE-", 1)[1]
            by_sha[j["current_sha256"]] = t
            parent_of[t] = (j.get("succeeds") or {}).get("current_sha256")
    return by_sha, parent_of


def record_outcome(repo, row, cand_sha, spec, output_sha=None, parent_sha=None):
    """The attempt that produced the CURRENT candidate (or, for a legacy attempt, the candidate `output_sha` it became) has now been looked at: record what the matched inspections showed (exact parent vs that output, same
    obligation, mode and views), so the next variant is chosen from measured feedback and not generated blind.  Returns improved / unchanged / worse (recorded), "partial" (a criterion view was not observed by both looks: recorded as a
    partial comparison, never as improved/unchanged), "unknown" (no matched pair exists; nothing recorded; the attempt stays unevaluated) or None (nothing to evaluate)."""
    from tools.phase import repair_cycle as RC
    last = row["attempts"][-1] if row["attempts"] else None
    out_sha = output_sha or cand_sha
    if not last or last.get("outcome") != "unverified" or last.get("output_sha256") != out_sha:
        return None
    parent_sha = parent_sha or _parent_sha(repo, spec)
    cand_sha = out_sha
    pairs, missing = matched_pairs(repo, row, cand_sha, parent_sha)
    if not pairs:
        return "unknown"
    complete = all(p.get("complete") for p in pairs)
    if any(p["now"] > p["before"] for p in pairs):
        outcome = "worse"                                                                     # a regression on views BOTH looks observed is established even when coverage is partial
    elif not complete:
        # some criterion view was not observed in the parent, the output or both (INCONCLUSIVE, capture failure, absent): the comparison is PARTIAL and cannot establish improved / unchanged.  Recorded as such (the attempt stays
        # unverified) and the missing evidence is requested by the caller.
        if not (last.get("stage") == "partial_comparison" and last.get("pairs") == pairs):
            evid = [{"path": p[k], "sha256": _sha(p[k]), "role": k, "obligation": p["obligation"], "mode": p["mode"]} for p in pairs for k in ("parent_doc", "output_doc")]
            RC.append_event({"event": "attempt", "product": row["product"], "lineage": spec["lineage"], "component": row["component"], "defect_id": row["defect_id"], "candidate_sha256": cand_sha,
                             "attempt": {"method": last.get("method"), "writer": "evaluation of the attempt's output", "outcome": "unverified", "stage": "partial_comparison", "hypothesis_rev": last.get("hypothesis_rev", ""), "output_sha256": cand_sha,
                                         "fingerprint": last.get("fingerprint"), "parent_sha256": parent_sha, "pairs": pairs, "evidence": evid,
                                         "note": "PARTIAL comparison for %s: views not observed in both looks: %s" % (row["defect_id"], "; ".join("%s/%s %s" % (p["obligation"], p["mode"], p["views_not_compared"]) for p in pairs if not p.get("complete")))}}, repo=repo)
        return "partial"
    elif any(p["now"] < p["before"] for p in pairs):
        outcome = "improved"
    else:
        outcome = "unchanged"
    evidence = [{"path": p[k], "sha256": _sha(p[k]), "role": k, "obligation": p["obligation"], "mode": p["mode"]} for p in pairs for k in ("parent_doc", "output_doc")]
    RC.append_event({"event": "attempt", "product": row["product"], "lineage": spec["lineage"], "component": row["component"], "defect_id": row["defect_id"], "candidate_sha256": cand_sha,
                     "attempt": {"method": last.get("method"), "writer": "evaluation of the attempt's output", "outcome": outcome, "hypothesis_rev": last.get("hypothesis_rev", ""), "output_sha256": cand_sha, "fingerprint": last.get("fingerprint"),
                                 "parent_sha256": parent_sha, "pairs": pairs, "evidence": evidence,
                                 "note": "findings belonging to %s, matched parent vs output: %s" % (row["defect_id"], "; ".join("%s/%s %d -> %d" % (p["obligation"], p["mode"], p["before"], p["now"]) for p in pairs))}}, repo=repo)
    return outcome


def _attempt_event(repo, row, spec, cand_sha, last, stage, **extra):
    """A follow-up record of the SAME attempt (same method, hypothesis and fingerprint) at a later stage: bound (texture -> blend), integration_failed, integrated_unmeasured.  outcome stays `unverified`: nothing has been judged."""
    from tools.phase import repair_cycle as RC
    ev = extra.pop("evidence", None) or [{"path": str(Path(repo) / "avatar-projects" / PRODUCT / "repair-plans.json"), "sha256": _sha(Path(repo) / "avatar-projects" / PRODUCT / "repair-plans.json"), "role": "plan"}]
    return RC.append_event({"event": "attempt", "product": row["product"], "lineage": spec["lineage"], "component": row["component"], "defect_id": row["defect_id"], "candidate_sha256": cand_sha,
                            "attempt": {"method": last.get("method"), "writer": extra.pop("writer", "tools/phase/lord_z_mission_handlers.integrate"), "outcome": "unverified", "hypothesis_rev": last.get("hypothesis_rev", ""),
                                        "fingerprint": last.get("fingerprint"), "stage": stage, "evidence": ev, **extra}}, repo=repo)


def _attempt_output_path(last):
    """Where the attempt's repaired bytes are: recorded on the event, else in the writer's execution receipt."""
    if last.get("output_path"):
        return last["output_path"]
    for e in last.get("evidence") or []:
        if isinstance(e, dict) and str(e.get("path", "")).endswith(".execution.json"):
            rec = _jload(e["path"]) or {}
            if rec.get("output_path"):
                return rec["output_path"]
    return None


def _row(repo, spec, did):
    from factory.avatar import defect_inventory as DI
    product, tag, cand_sha, cand_path = _candidate(repo, spec)
    inv = DI.inventory(repo, product, spec["lineage"], cand_sha)
    return next((d for d in inv["defects"] if d["defect_id"] == did), None), product, tag, cand_sha, cand_path


def _plan_entry(repo, did, last):
    plans = (_jload(Path(repo) / "avatar-projects" / PRODUCT / "repair-plans.json", {}) or {}).get("plans", {}).get(did) or []
    i = last.get("plan_entry")
    if isinstance(i, int) and 0 <= i < len(plans):
        return plans[i]
    return next((t for t in plans if t.get("method") == last.get("method") and t.get("hypothesis_rev", "") == last.get("hypothesis_rev", "")), {"method": last.get("method"), "hypothesis_rev": last.get("hypothesis_rev", "")})


def _prepare(ctx):
    if ctx["spec"]["defect_id"].startswith("insp-"):
        return {"status": "failed", "detail": "%s is an inspection-found record: its views are repaired through the named defect they belong to, not by a plan of its own" % ctx["spec"]["defect_id"]}
    """Execute the next authored plan entry for the defect.  avatar-projects/lord-z/repair-plans.json: {defect_id: [job template, ...]} where a template carries method, item_class, defect_kind, hypothesis_rev and a spec with {candidate_blend}/{out_blend}/{report}
    placeholders.  An entry already executed (same fingerprint) is skipped; none left = the Lead must author a revised hypothesis."""
    repo, spec = Path(ctx["repo"]), ctx["spec"]
    did = spec["defect_id"]
    plans = (_jload(repo / "avatar-projects" / PRODUCT / "repair-plans.json", {}) or {}).get("plans", {}).get(did) or []
    policy = _jload(repo / "contracts/pipeline/repair-methods.json")
    row, product, tag, cand_sha, cand_path = _row(repo, spec, did)
    if row is None:
        return {"status": "failed", "detail": "defect %s is not in the inventory" % did}
    cfg = ctx["config"]
    from factory.avatar import requirements as RQ
    # ---- preflight: every capability the repair and its verification need is checked BEFORE a writer is launched; a missing one is coding work, not a repair attempt
    last = row["attempts"][-1] if row["attempts"] else None
    if last and last.get("outcome") == "unverified" and last.get("output_sha256"):
        by_sha, parent_of = candidate_tags(repo)
        if last["output_sha256"] != cand_sha and last["output_sha256"] in by_sha:
            # a LEGACY attempt (before stage tracking) whose output already became a candidate of the line: it is evaluated against that candidate's own parent, never re-integrated and never followed blind
            t = by_sha[last["output_sha256"]]
            oc = record_outcome(repo, row, cand_sha, spec, output_sha=last["output_sha256"], parent_sha=parent_of.get(t))
            if oc in (None, "unknown"):
                return {"status": "failed", "detail": "the earlier attempt on %s became candidate %s but was never evaluated and no matched parent/output inspection pair exists for it: record its outcome (inspect %s and its parent on the same obligations) before another variant" % (did, t, t)}
            row, *_ = _row(repo, spec, did)                                                    # re-read: the evaluation is now the last attempt
            last = row["attempts"][-1]
        if last.get("outcome") == "unverified" and last.get("output_sha256"):
            pending = _pending(last, cand_sha, did)
            if pending:
                return pending
    if RQ.clauses(row["closure_criterion"] or {}):
        cur = cloth_run_dir(repo, spec["avatar_id"])
        if not pass_present(cur):
            return {"status": "needs_engineering", "defect_id": did + "|measure", "detail": "preflight: %s has a numeric clause and the Unity pose pass of the CURRENT build (the baseline a repair is judged against) does not exist; no writer was launched" % did}
    done_fp = {a.get("fingerprint") for a in row["attempts"]}
    done_keys = {(a.get("method"), a.get("hypothesis_rev", "")) for a in row["attempts"]}       # an entry executed once on ANY candidate of the line is done: a successor does not re-run the same hypothesis on top of itself
    out_dir = builds_root(repo) / "_missions" / PRODUCT / "repairs" / did
    for i, tpl in enumerate(plans):
        if (tpl.get("method"), tpl.get("hypothesis_rev", "")) in done_keys and not tpl.get("rerun_on_successor"):
            continue
        sp = json.loads(json.dumps(tpl.get("spec") or {}).replace("{candidate_blend}", str(cand_path).replace("\\", "/")).replace("{out_blend}", str(out_dir / ("attempt-%d.blend" % i)).replace("\\", "/"))
                        .replace("{report}", str(out_dir / ("attempt-%d.report.json" % i)).replace("\\", "/")))
        if sp.get("derivation") == "auto":                                                    # a writer that needs a derivation receipt gets one bound to the exact input bytes
            rc = out_dir / ("attempt-%d.receipt.json" % i)
            out_dir.mkdir(parents=True, exist_ok=True)
            rc.write_text(json.dumps({"kind": "SOURCE_SURFACE_TRANSFER", "source": str(cand_path).replace("\\", "/"), "source_sha256": cand_sha, "scope": tpl.get("scope", "the repaired region only; everything else bit-identical"), "note": tpl.get("hypothesis_rev", "")}), encoding="utf-8", newline="\n")
            sp["derivation"] = {"kind": "SOURCE_SURFACE_TRANSFER", "source_sha256": cand_sha, "receipt": str(rc)}
        job = {"schema": "af-finish-repair/1", "product": product, "lineage": spec["lineage"], "defect_id": did, "candidate_sha256": cand_sha, "item_class": tpl["item_class"], "defect_kind": tpl["defect_kind"],
               "method": tpl["method"], "hypothesis_rev": tpl.get("hypothesis_rev", ""), "spec": sp}
        if FIN.repair_fingerprint(repo, job, policy) in done_fp:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            res = FIN.run_repair(repo, job)
        except ValueError as exc:
            if str(exc).startswith("IMPLEMENT_REPAIR"):
                return {"status": "needs_engineering", "defect_id": did, "detail": str(exc)[:400]}
            return {"status": "failed", "detail": "plan entry %d refused: %s" % (i, exc)}
        out = {"status": "done", "detail": "plan entry %d (%s) executed: %s" % (i, tpl["method"], res.get("state")), "produced": [res.get("output_path") or str(out_dir)]}
        if cfg.get("auto_integrate") and res.get("state") == "AWAITING_VERIFICATION" and res.get("output_path"):                # a blend OR a texture-only writer's PNG
            row, *_ = _row(repo, spec, did)                                                    # re-read: run_repair appended the attempt
            last = row["attempts"][-1]
            return _integrate_and_record(repo, cfg, spec, row, last, res["output_path"], did, dict(tpl, plan_entry=i), out)
        return out
    return {"status": "needs_engineering", "defect_id": did, "detail": "no unexecuted plan entry for %s: a revised hypothesis or implementation has to be authored" % did}


def _pending(last, cand_sha, did):
    """What an UNVERIFIED attempt that is not the current candidate needs before any further variant: resume its integration, judge it, or wait for its baseline.  None when the attempt IS the current candidate (verify judges it)."""
    stage = last.get("stage")
    if last["output_sha256"] == cand_sha:
        return {"status": "failed", "detail": "the attempt that produced this candidate (%s, %s) has not been evaluated: VERIFY judges it against the parent's matched inspection before another variant is generated" % (did, last.get("method"))}
    if stage == "integrated_unmeasured":
        return {"status": "needs_engineering", "defect_id": did + "|measure", "detail": "an earlier attempt on %s was integrated as %s but could not be judged: the parent's pose pass (this build) is missing; no writer runs until it is measured" % (did, last.get("successor_avatar"))}
    if stage in (None, "written", "integration_failed") and _attempt_output_path(last):
        return {"status": "needs_engineering", "defect_id": did + "|integrate", "detail": "an earlier attempt on %s wrote %s but its integration %s: resume the integration (no new writer)" % (did, str(last["output_sha256"])[:12], "stopped at %s" % last.get("failed_stage") if stage == "integration_failed" else "never ran")}
    return {"status": "failed", "detail": "an earlier attempt on %s wrote output %s that was never bound to a successor, and its output location is unrecorded: it can be neither integrated nor evaluated (unresolvable attempt); no further variant is generated until it is dispositioned" % (did, str(last["output_sha256"])[:12])}


def _integrate_and_record(repo, cfg, spec, row, last, output_path, did, tpl, out, resume_tag=None):
    """Integrate a writer's output as a successor and RECORD what happened to the attempt: bound (texture), integration_failed (resumable), integrated_unmeasured (baseline missing: not rebound), worse (regression: rejected) or rebound."""
    from tools.phase import repair_cycle as RC
    product, tag, cand_sha, cand_path = _candidate(repo, spec)
    try:
        succ = integrate(repo, cfg, spec, output_path, did, tpl, resume_tag=resume_tag, on_bound=lambda blend_sha, png_sha, report: _attempt_event(
            repo, row, spec, cand_sha, last, "bound", writer="tools/phase/texture_bind.py", output_sha256=blend_sha, derived_from_sha256=png_sha, output_path=output_path, plan_entry=tpl.get("plan_entry"),
            evidence=[{"path": str(report), "sha256": _sha(report), "role": "texture_bind report"}]))
    except IntegrationError as exc:
        _attempt_event(repo, row, spec, cand_sha, last, "integration_failed", output_sha256=last.get("output_sha256"), output_path=output_path, plan_entry=tpl.get("plan_entry"), successor_tag=exc.tag, failed_stage=exc.stage,
                       evidence=[{"path": output_path, "sha256": _sha(output_path), "role": "writer output"}], error=str(exc)[:400])
        return {"status": "needs_engineering", "defect_id": did + "|integrate", "detail": out.get("detail", "") + "; integration of %s stopped at %s (%s); it resumes from the written output, no new writer" % (did, exc.stage, str(exc)[:200])}
    out["produced"] = out.get("produced", []) + [succ["fbx"]]
    if baseline_missing(succ["regressions"]):
        _attempt_event(repo, row, spec, cand_sha, last, "integrated_unmeasured", output_sha256=succ["blend_sha256"], output_path=output_path, plan_entry=tpl.get("plan_entry"), successor_avatar=succ["avatar_id"],
                       evidence=[{"path": succ["fbx"], "sha256": _sha(succ["fbx"]), "role": "successor export"}])
        return {"status": "needs_engineering", "defect_id": did + "|measure", "detail": out.get("detail", "") + "; successor %s built but NOT rebound: %s (the parent is this build)" % (succ["avatar_id"], NO_BASELINE), "produced": out["produced"]}
    if succ["regressions"]:
        RC.append_event({"event": "attempt", "product": product, "lineage": spec["lineage"], "component": row["component"], "defect_id": did, "candidate_sha256": cand_sha,
                         "attempt": {"method": tpl["method"], "writer": "tools/phase/lord_z_mission_handlers.integrate", "outcome": "worse", "hypothesis_rev": tpl.get("hypothesis_rev", ""), "fingerprint": last.get("fingerprint"), "output_sha256": succ["blend_sha256"],
                                     "evidence": [{"path": succ["fbx"], "sha256": _sha(succ["fbx"]), "role": "successor export"}], "note": "successor %s measured against its parent: %s" % (succ["avatar_id"], "; ".join("%s %s vs %s" % r for r in succ["regressions"])[:600])}}, repo=repo)
        out["detail"] = out.get("detail", "") + "; successor %s REJECTED: regression against the parent (%s); the line stays on the parent" % (succ["avatar_id"], "; ".join(r[0] for r in succ["regressions"])[:200])
        return out
    out.update(status="done", successor_avatar=succ["avatar_id"], detail=out.get("detail", "") + "; integrated as %s (%s), no regression against the parent" % (succ["avatar_id"], succ["stages"]))
    return out


def resume_integration(ctx, did):
    """ENGINEER <defect>|integrate: the last attempt wrote its output but was never integrated (or integration stopped): continue from that output with the same plan entry and tag.  No writer runs."""
    repo, spec, cfg = Path(ctx["repo"]), ctx["spec"], ctx["config"]
    with _single_flight(repo, "repair", wait=7200):
        row, product, tag, cand_sha, cand_path = _row(repo, spec, did)
        if row is None:
            return {"status": "failed", "detail": "defect %s is not in the inventory" % did}
        last = row["attempts"][-1] if row["attempts"] else None
        if not last or last.get("outcome") != "unverified" or last.get("output_sha256") == cand_sha:
            return {"status": "failed", "detail": "%s has no attempt awaiting integration" % did}
        if last.get("candidate_sha256") != cand_sha:
            return {"status": "failed", "detail": "the pending attempt on %s was made on candidate %s, not the current %s: it is stale (a new attempt on the current candidate is needed)" % (did, str(last.get("candidate_sha256"))[:12], cand_sha[:12])}
        path = _attempt_output_path(last)
        if not path or not Path(path).is_file():
            return {"status": "failed", "detail": "the pending attempt's output is gone (%s)" % path}
        if last.get("stage") not in ("integrated_unmeasured",) and _sha(path) != last["output_sha256"] and last.get("derived_from_sha256") != _sha(path):
            return {"status": "failed", "detail": "the output at %s is not the attempt's bytes" % path}
        tpl = _plan_entry(repo, did, last)
        return _integrate_and_record(repo, cfg, spec, row, last, path, did, tpl, {"status": "done", "detail": "integration of %s resumed from %s" % (did, Path(path).name), "produced": [path]}, resume_tag=last.get("successor_tag"))


def finish_unmeasured(repo, cfg, spec, did):
    """After the current build's pose pass exists: a successor of this defect that was integrated but not judged (baseline missing) is judged now and rebound or rejected."""
    from tools.phase import repair_cycle as RC
    row, product, tag, cand_sha, cand_path = _row(repo, spec, did)
    last = row["attempts"][-1] if row and row["attempts"] else None
    if not last or last.get("outcome") != "unverified" or last.get("stage") != "integrated_unmeasured" or not last.get("successor_avatar"):
        return None
    m = measure_cloth(repo, {"avatar_id": last["successor_avatar"], "product": PRODUCT}, cfg, None)
    if m is None:
        return {"detail": "successor %s has no pose pass of its own yet" % last["successor_avatar"]}
    after, before, regs = m
    if baseline_missing(regs):
        return None
    if regs:
        RC.append_event({"event": "attempt", "product": product, "lineage": spec["lineage"], "component": row["component"], "defect_id": did, "candidate_sha256": cand_sha,
                         "attempt": {"method": last.get("method"), "writer": "tools/phase/lord_z_mission_handlers.integrate", "outcome": "worse", "hypothesis_rev": last.get("hypothesis_rev", ""), "fingerprint": last.get("fingerprint"), "output_sha256": last["output_sha256"],
                                     "evidence": [{"path": str(cloth_run_dir(repo, last["successor_avatar"]) / "garment.json"), "sha256": _sha(cloth_run_dir(repo, last["successor_avatar"]) / "garment.json"), "role": "successor pose pass"}],
                                     "note": "successor %s measured against its parent: %s" % (last["successor_avatar"], "; ".join("%s %s vs %s" % r for r in regs)[:600])}}, repo=repo)
        return {"detail": "successor %s REJECTED on the measured baseline: %s" % (last["successor_avatar"], "; ".join(r[0] for r in regs)[:200])}
    return {"successor_avatar": last["successor_avatar"], "detail": "successor %s judged against the measured baseline: no regression; rebound" % last["successor_avatar"]}


def inspect_parent(ctx, did):
    """ENGINEER <defect>|inspect_parent: the matched inspection of the PARENT (same obligations, modes and views) that an outcome needs."""
    repo, spec = Path(ctx["repo"]), ctx["spec"]
    row, product, tag, cand_sha, cand_path = _row(repo, spec, did)
    ps = _parent_spec(repo, spec)
    if row is None or ps is None:
        return {"status": "failed", "detail": "%s: no parent to inspect" % did}
    crit = row.get("closure_criterion") or {}
    produced, problems = [], []
    for ob in [o for o in (crit.get("obligations") or [crit.get("obligation")]) if o]:
        for mode in ("standard", "adversarial"):
            res = inspect(dict(ctx, spec=dict(ps, defect_id=ob, mode=mode), config=dict(ctx["config"], candidate_dir=ps["avatar_id"])))
            (produced if res["status"] == "done" else problems).append(res.get("produced", [None])[0] if res["status"] == "done" else res.get("detail"))
    if problems:
        return {"status": "failed", "detail": "parent inspection for %s: %s" % (did, "; ".join(str(p) for p in problems)[:400])}
    return {"status": "done", "detail": "parent %s inspected for %s (%d documents)" % (ps["avatar_id"], did, len(produced)), "produced": [p for p in produced if p]}


def plan_assignment(ctx):
    """ENGINEER for a defect that has no executable, unexecuted plan entry: hand a bounded assignment to the engineering worker (own worktree, owned path = the plan file, acceptance = repair_plan_check), integrate it, and let the
    changed plan (a changed input) revive the defect.  The brief carries the defect record, the inspection findings and the exact capture and reference images; the worker is not asked to run Blender or Unity."""
    from factory.avatar import defect_inventory as DI
    from tools.af import engineering_worker as EW
    repo, spec = Path(ctx["repo"]), ctx["spec"]
    did = spec["defect_id"]
    product, tag, cand_sha, cand_path = _candidate(repo, spec)
    row = next((d for d in DI.inventory(repo, product, spec["lineage"], cand_sha)["defects"] if d["defect_id"] == did), None)
    if row is None:
        return {"status": "failed", "detail": "defect %s is not in the inventory" % did}
    plans_now = (_jload(repo / "avatar-projects" / PRODUCT / "repair-plans.json", {}) or {}).get("plans", {}).get(did) or []
    last = row["attempts"][-1] if row["attempts"] else None
    if plans_now and (not last or last.get("outcome") == "unverified"):
        return {"status": "failed", "detail": "%s already has %d authored plan entr%s and its last attempt has not been evaluated: no further variant is authored until the outcome is measured" % (did, len(plans_now), "y" if len(plans_now) == 1 else "ies")}
    if did.startswith("insp-"):
        return {"status": "failed", "detail": "%s is an inspection-found record: no plan of its own" % did}
    briefs = builds_root(repo) / "_engineering" / "briefs"
    briefs.mkdir(parents=True, exist_ok=True)
    findings = []
    for p in sorted((builds_root(repo) / "_missions" / PRODUCT / "inspections").glob("inspection-*.json")):
        doc = _jload(p) or {}
        if doc.get("candidate_sha256") != cand_sha:
            continue
        for v in doc.get("views", []):
            for f in v.get("findings", []):
                findings.append({"view": v["view"], "image": v["image"]["path"], "category": f.get("category"), "region_id": f.get("region_id"), "symptom": f.get("symptom")})
    dump = briefs / ("%s-%s.json" % (did, cand_sha[:12]))
    dump.write_text(json.dumps({"defect": {k: row[k] for k in ("defect_id", "component", "region", "symptom", "kind", "closure_criterion", "attempts", "measured")}, "inspection_findings": findings,
                                "captures_dir": str(builds_root(repo) / "_avatar" / spec["avatar_id"] / "captures"), "approved_references_dir": str(repo / "assets/reference/lord-z/outfit-packs/void-pharaoh-v1"),
                                "candidate_blend": str(cand_path)}, indent=1, default=str), encoding="utf-8", newline="\n")
    brief = {"id": "plan-%s" % did, "product": PRODUCT, "candidate_sha256": cand_sha,
             "deliverable": ("Author ONE new executable repair plan entry for defect %s in avatar-projects/lord-z/repair-plans.json (plans.%s is a list; append, never edit existing entries). Read the defect dump %s (the defect, its criterion, earlier attempts and the "
                             "inspection findings with the exact images) and LOOK at the capture images and the approved reference images named there before deciding. Distinguish capture problems, intended design and technical damage; target only the technical damage. "
                             "Choose among the executable audited methods in contracts/pipeline/repair-methods.json (read tools/phase/finish_methods.py and the writer's own docstring for its spec keys); a method already tried on this defect needs a revised hypothesis_rev that says what is believed and what changes. "
                             "Spec placeholders: {candidate_blend}, {out_blend}, {report}; \"derivation\": \"auto\" when the writer needs a derivation receipt. Do not weaken the criterion. If no executable method can address the damage, write nothing and finish with BLOCKED: <the exact missing capability>.") % (did, did, dump),
             "owner_paths": ["avatar-projects/lord-z/repair-plans.json"], "acceptance": [sys.executable, "-m", "tools.phase.repair_plan_check", PRODUCT, did],
             "context": ["avatar-projects/lord-z/repair-plans.json", "contracts/pipeline/repair-methods.json", "contracts/pipeline/capability-audits.json", "tools/phase/finish_methods.py"], "read_dirs": [str(briefs), str(builds_root(repo) / "_avatar" / spec["avatar_id"] / "captures"), str(repo / "assets" / "reference" / "lord-z")],
             "timeout": 1500, "max_turns": 40}
    res = EW.run(repo, brief)
    if res["status"] == "integrated":
        return {"status": "done", "detail": "plan for %s authored by an engineering worker and integrated (%s)" % (did, res.get("merged_head", "")[:10]), "produced": [str(repo / "avatar-projects/lord-z/repair-plans.json")]}
    return {"status": "failed", "detail": "engineering assignment %s: %s" % (res["status"], str(res.get("detail", ""))[:300])}


def _next_tag(repo, tag):
    """z3c -> z3d (the line's own successor naming); a taken tag is skipped."""
    ship = Path(repo) / "avatar-projects" / PRODUCT / "ship"
    t = tag
    while True:
        t = t[:-1] + chr(ord(t[-1]) + 1)
        if not (ship / ("SHIP-CANDIDATE-%s.json" % t)).is_file():
            return t


class IntegrationError(RuntimeError):
    """Integration stopped after the writer succeeded: `tag` is the successor tag it was building and `stage` where it stopped, so a resume continues from the written output instead of spending another writer."""
    def __init__(self, tag, stage, exc):
        super().__init__("%s: %s" % (stage, exc))
        self.tag, self.stage, self.cause = tag, stage, exc


def integrate(repo, cfg, spec, out_blend, did, tpl, resume_tag=None, on_bound=None):
    """A repaired blend becomes a SUCCESSOR candidate through the tracked chain: immutable copy, FBX export, successor records (still_open derived from the defect store), a clean Unity project, build, captures, pose pass.  The parent (and
    its rollback evidence) is never touched.  Idempotent per stage, so a stopped integration resumes with `resume_tag` (finished stages are skipped, never redone).  Returns {avatar_id, fbx, blend_sha256, stages, regressions}; a missing parent
    baseline is a regression entry (NO_BASELINE), never an empty list."""
    import shutil
    from tools.phase import ship_finish_chain as SC, successor_records as SR
    product, tag, cand_sha, cand_path = _candidate(repo, spec)
    new = resume_tag or _next_tag(repo, tag)
    ship = Path(cfg.get("canonical_root", "C:/Projects/vrchat-avatar-factory")) / "builds" / "_work" / "base-v1" / "clothing-ready" / "ship"
    blend = ship / ("lord-z-asm-v5i-ship-%s.blend" % new)
    albedo = normal = None
    stage = "bind"
    try:
        if str(out_blend).lower().endswith(".png"):
            # a TEXTURE-ONLY repair: the repaired PNG gets its own candidate bytes through the registered texture_bind writer (a new blend whose image datablock points at it), and ships as the successor's texture
            from tools.phase import finish_methods as FM
            png = ship / ("chain-%s" % new) / ("repaired-%s" % Path(out_blend).name)
            png.parent.mkdir(parents=True, exist_ok=True)
            if not png.is_file():
                shutil.copy2(out_blend, png)
            image = tpl.get("texture_image", "albedo-SW2.png")
            rc = builds_root(repo) / "_missions" / PRODUCT / "repairs" / did / ("bind-%s.receipt.json" % new)
            report = rc.with_suffix(".report.json")
            if not blend.is_file():
                rc.parent.mkdir(parents=True, exist_ok=True)
                rc.write_text(json.dumps({"kind": "SOURCE_SURFACE_TRANSFER", "source": str(cand_path).replace("\\", "/"), "source_sha256": cand_sha, "scope": "one image datablock repointed at the repaired PNG; nothing else changes"}), encoding="utf-8", newline="\n")
                FM.run_writer("tools/phase/texture_bind.py", {"blend": str(cand_path), "out_blend": str(blend), "report": str(report), "image": image, "new_png": str(png),
                                                               "derivation": {"kind": "SOURCE_SURFACE_TRANSFER", "source_sha256": cand_sha, "receipt": str(rc)}}, "texture-bind:%s" % did, repo_root=repo)
                if on_bound:
                    on_bound(_sha(blend), _sha(png), report)                                      # the attempt's identity now continues in the bound blend: recorded before anything else can fail
            if image.startswith("albedo"):
                albedo = png
            else:
                normal = png
        elif not blend.exists():
            shutil.copy2(out_blend, blend)
        elif _sha(blend) != _sha(out_blend):
            raise RuntimeError("%s exists with other bytes than the writer's output" % blend)
        # a BLEND-output writer that also produced textures (UV re-map + patch: lid_sheet_texel) leaves them beside its blend by convention ({out_blend}.albedo.png / .normal.png in the entry's spec); the chain must ship them or the re-mapped faces sample the OLD atlas's empty region
        if albedo is None and Path(str(out_blend) + ".albedo.png").is_file():
            albedo = Path(str(out_blend) + ".albedo.png")
        if normal is None and Path(str(out_blend) + ".normal.png").is_file():
            normal = Path(str(out_blend) + ".normal.png")
        ch = SC.Chain(repo, "lord-z", new, tag, blend, albedo=albedo, normal=normal, canonical=cfg.get("canonical_root", "C:/Projects/vrchat-avatar-factory"))
        stage = "export"
        ch.run(["export"])
        stage = "records"
        if not (Path(repo) / "avatar-projects" / PRODUCT / "ship" / ("SHIP-CANDIDATE-%s.json" % new)).is_file():
            note = "%s with %s: %s Authored through the finish mission (repair plan %s); not approved, not promoted; every other open defect is carried forward unchanged." % (tag, tpl["method"], tpl.get("hypothesis_rev", ""), did)
            SR.main(["--from", tag, "--to", new, "--avatar", "lord-z", "--title", ("Lord Z ship %s (%s)" % (new, did))[:60], "--note", note], repo=repo)
        for stage in ("project", "build", "readback", "captures"):                                 # readback: what Unity actually imported and will render, compared with the export, before anything is accepted
            ch.run([stage])
        stage = "pose pass"
        succ_spec = {"avatar_id": ch.avatar_id, "product": PRODUCT}
        capture_cloth(repo, succ_spec, cfg)                                                    # the successor's own Unity pose pass, judged against the parent's (regression guard)
        m = measure_cloth(repo, succ_spec, cfg, None)
        if m is None:
            raise RuntimeError("the successor's pose pass left no measurable output")
        regs = m[2]
    except Exception as exc:                                                                  # noqa: BLE001
        raise IntegrationError(new, stage, exc) from exc
    return {"avatar_id": ch.avatar_id, "fbx": str(ch.fbx), "blend_sha256": _sha(blend), "stages": "export,records,project,build,captures,pose pass", "regressions": regs}


def verify(ctx):
    """VERIFY_REPAIR / VERIFY_EXISTING_EVIDENCE for a defect.  An inspection requirement is verified by inspecting its views on the current candidate; views that are clean become the typed closure evidence (a numeric clause, if the
    requirement also has one, needs its own measurement and is asked for instead of closing on the look alone).  A defect whose views are NOT clean goes to the repair path (prepare): verification found it still there."""
    from factory.avatar import defect_inventory as DI, requirements as RQ
    repo, spec = Path(ctx["repo"]), ctx["spec"]
    cfg = ctx["config"]
    did = spec["defect_id"]
    product, tag, cand_sha, cand_path = _candidate(repo, spec)
    row = next((d for d in DI.inventory(repo, product, spec["lineage"], cand_sha)["defects"] if d["defect_id"] == did), None)
    if row is None:
        return {"status": "failed", "detail": "defect %s is not in the inventory" % did}
    crit = row["closure_criterion"] or {}
    fidelity_evidence = []
    if crit.get("reference_match"):
        # a MATCH to approved references is a fidelity judgment (af-fidelity/1), not a technical-defect inspection: the registered, audited fidelity adapter makes it; without one this is a missing capability, never a plan entry
        fn, _ = _adapter(repo, "fidelity")
        if fn is None or not (_registry(repo)["adapters"].get("fidelity") or {}).get("active"):
            return {"status": "needs_engineering", "defect_id": did + "|fidelity", "detail": "%s requires a MATCH to approved references: no audited af-fidelity/1 producer is registered (modules.fidelity)" % did}
        try:
            fdocs = fn(repo, spec, cfg)
        except Exception as exc:                                                              # noqa: BLE001
            return {"status": "failed", "detail": "%s: the fidelity comparison failed: %s" % (did, str(exc)[:300])}
        fdoc = _jload(fdocs[0]) or {}
        if fdoc.get("schema") != "af-fidelity/1" or fdoc.get("candidate_sha256") != cand_sha or fdoc.get("defect_id") != did:
            return {"status": "failed", "detail": "%s: the fidelity document is not bound to this candidate and defect" % did}
        verdicts = {v.get("view"): v.get("verdict") for v in fdoc.get("views", [])}
        if not verdicts or any(x != "MATCH" for x in verdicts.values()):
            record_outcome(repo, row, cand_sha, spec)
            return prepare(ctx)                                                                  # does not match the references: the part needs its repair (the fidelity views are the measured feedback)
        fidelity_evidence = [{"path": fdocs[0], "sha256": _sha(fdocs[0])}]
    if not crit.get("inspection") or not crit.get("obligation"):
        # a NUMERIC criterion with a registered measurer for every clause is verified by that measurement (audit 2026-11-05 finding 7: silhouette, cuff, hoop, teeth/chin and finger criteria all ended here as
        # 'needs engineering' although their checks existed, because closure demanded an inspection first and treated every number as a cloth figure)
        res = verify_by_measurement(ctx, row, crit, product, cand_sha, cand_path)
        if res is not None:
            return res
        _fns, missing = criterion_measurers(repo, crit)
        what = ("no measurer is registered for %s (mission-adapters.json `criteria`)" % ", ".join(missing)) if missing else "it has neither an inspection requirement nor a numeric clause"
        return {"status": "needs_engineering", "defect_id": did, "detail": "%s cannot be verified: %s" % (did, what)}
    obligations = list(crit.get("obligations") or [crit["obligation"]])
    docs, verdicts = [], {}
    blocked = None
    for oid in obligations:
        for mode in ("standard", "adversarial"):                                                  # a closure needs two independent clean looks (a single model judgment varies between runs)
            res = inspect(dict(ctx, spec=dict(spec, defect_id=oid, mode=mode)))
            dp = res.get("doc") or (res["produced"][0] if res.get("produced") else None)
            doc = (_jload(dp) if dp else None) or {}
            if res["status"] != "done":
                blocked = blocked or res                                                          # ask for what this obligation needs (a better capture), but still look at the others
                # an inspection that exists but is INCONCLUSIVE on a view this defect does not name (e.g. the closed-lips framing) still judges the defect's own views
                own_inconclusive = [v["view"] for v in doc.get("views", []) if v.get("verdict") == "INCONCLUSIVE" and v["view"] in (crit.get("views") or [])]
                if not doc or own_inconclusive or doc.get("schema") != "af-inspection/1":
                    break
            docs.append(dp)
            for v in doc.get("views", []):
                now = "CLEAN" if CV.view_passes_for(repo, doc, v, did) else v["verdict"]
                verdicts[v["view"]] = now if verdicts.get(v["view"], "CLEAN") == "CLEAN" else verdicts[v["view"]]
            if any(verdicts.get(v) != "CLEAN" for v in (crit.get("views") or []) if v in {x["view"] for x in doc.get("views", [])}):
                break                                                                              # the first look already found it: no second look needed      # clean OF THIS DEFECT: other defects seen in the same view are tracked on their own
    need = crit.get("views") or []
    if blocked is not None and not all(verdicts.get(v) == "CLEAN" for v in need):
        return blocked
    if need and all(verdicts.get(v) == "CLEAN" for v in need):
        record_outcome(repo, row, cand_sha, spec)                                                 # the attempt that produced this candidate is judged against the parent's matched documents too (improved / unknown), before the closure
        evidence = [{"path": dp, "sha256": _sha(dp)} for dp in docs] + fidelity_evidence
        measured = {"inspection_clean": 1}
        if RQ.clauses(crit):
            meas = measure_cloth(repo, spec, cfg, row)
            if meas is None:
                return {"status": "needs_engineering", "defect_id": did + "|measure", "detail": "%s: views are clean; the numeric clause needs the Unity pose pass of this exact build (none exists)" % did}
            after, before, regs = meas
            if regs:
                return {"status": "failed", "detail": "%s: REGRESSION against the parent build: %s" % (did, "; ".join("%s %s vs %s" % r for r in regs)[:400])}
            if not all(m in after["metrics"] for _, _, m in [(0, 0, c[0]) for c in RQ.clauses(crit)]):
                return {"status": "needs_engineering", "defect_id": did + "|measure", "detail": "%s: the pose pass lacks a metric the criterion names" % did}
            ok, why = DI._criterion_state(crit, after["metrics"])
            if ok is not True:
                record_outcome(repo, row, cand_sha, spec)
                return prepare(ctx)                                                                  # measured and NOT met: the defect needs a repair
            from tools.phase import finish_evidence as FE
            ev = FE.write_evidence(repo, builds_root(repo) / "_avatar" / spec["avatar_id"] / "evidence" / ("%s.measure.json" % did), defect=row, candidate={"path": str(cand_path), "sha256": cand_sha},
                                   tool="tools/phase/cloth_measure.py on the Unity pose pass (garment.json + dump) of the exact build, regression-guarded against its parent", measured=after["metrics"])
            evidence.append(ev)
            measured = {**measured, **after["metrics"]}
        event = {"event": "closure", "defect_id": did, "product": product, "lineage": spec["lineage"], "component": row["component"], "candidate_sha256": cand_sha,
                 "closure": {"product": product, "evidence": evidence, "measured": measured}}
        try:
            FIN.record_repair_result(repo, event)                                                  # validated BEFORE it is appended: a closure the reader would reject is never written
        except ValueError as exc:
            return {"status": "failed", "detail": "%s: the closure would not be accepted (%s); nothing was recorded" % (did, str(exc)[:300])}
        return {"status": "done", "detail": "%s: views %s inspected clean%s on the candidate; closure recorded" % (did, need, " and measured" if RQ.clauses(crit) else ""), "produced": [e["path"] for e in evidence]}
    oc = record_outcome(repo, row, cand_sha, spec)
    if cfg.get("verify_only") and oc not in ("partial", "unknown"):
        # an explicit verification sweep (config verify_only): what the looks found is recorded; no repair (writer, successor build, Unity run) is started from here
        return {"status": "failed", "detail": "%s: not clean on the candidate (verify_only: no repair started); outcome of the attempt that produced it: %s" % (did, oc)}
    if oc == "partial":
        pairs, _ = matched_pairs(repo, row, cand_sha, _parent_sha(repo, spec))
        gaps = [p for p in pairs if not p.get("complete")]
        return {"status": "needs_engineering", "defect_id": gaps[0]["obligation"], "detail": "%s: the comparison with the parent is PARTIAL (not observed by both looks: %s): better captures / inspections are needed before the attempt can be judged" % (did, "; ".join("%s %s" % (p["obligation"], p["views_not_compared"]) for p in gaps)[:300])}
    if oc == "unknown":
        # the attempt that produced this candidate cannot be judged: the exact parent lacks the matched inspection (same obligation, mode, views).  Get it; no further variant until the outcome is measured.
        pairs, missing = matched_pairs(repo, row, cand_sha, _parent_sha(repo, spec))
        if any(m["parent"] for m in missing):
            return {"status": "needs_engineering", "defect_id": did + "|inspect_parent", "detail": "%s: the attempt's outcome is UNKNOWN (the parent has no matched inspection for %s); inspecting the parent first" % (did, ", ".join("%s/%s" % (m["obligation"], m["mode"]) for m in missing if m["parent"])[:200])}
        return {"status": "failed", "detail": "%s: the attempt's outcome is UNKNOWN (no matched parent/output inspection pair: %s)" % (did, missing)}
    return prepare(ctx)


RELEVANT_ADAPTERS = {"lz-trouser-clipping": ("capture_cloth",), "lz-banner-burial": ("capture_cloth", "capture"), "lz-tail-opening": ("capture_cloth", "capture"), "lz-side-flap-stretch": ("capture_cloth", "capture"),
                     "lz-tongue-visibility": ("capture_mouth",), "lz-lip-edge-zigzag": ("capture_mouth",), "lz-eyelid-sheet": ("capture",), "lz-nostril-speckle": ("capture", "capture_nose"), "lz-collar-profile": ("capture",), "mouth_visemes": ("capture_mouth",), "mouth_close": ("capture_mouth",)}


# Files outside this module that ARE part of an adapter's implementation: the launcher it runs, the Unity editor script it installs and calls, the measurement it feeds.
# Declared per adapter kind, so an edit to the face capture script is not a changed input for a cloth defect (audit 2026-11-12 O4).
ADAPTER_DEPENDENCIES = {
    "capture": ("tools/runtime_probe/unity_run.py", "unity/review/AFCapture/AFGarment.cs", "unity/review/AFCapture/AFCapture.cs", "factory/avatar/capture_chain.py"),
    "capture_cloth": ("tools/runtime_probe/unity_run.py", "unity/review/AFCapture/AFGarment.cs", "tools/phase/cloth_measure.py"),
    "capture_mouth": ("tools/runtime_probe/unity_run.py", "unity/review/AFCapture/AFFace.cs"),
    "capture_nose": ("tools/runtime_probe/unity_run.py", "unity/review/AFCapture/AFFace.cs"),
    "deformation": ("unity/review/AFCapture/AFGarment.cs", "tools/phase/cloth_measure.py", "tools/phase/strip_measure.py"),
    "build": (),
}
REPAIR_METHODS = "contracts/pipeline/repair-methods.json"


def needed_adapter_kinds(did) -> tuple:
    """The adapter kinds whose state and implementation are inputs of this id: for an obligation id the ONE kind its dispatch selects (adapter_kind: suffix, aliases); for a
    defect id without a suffix the kinds its verification needs (RELEVANT_ADAPTERS)."""
    if "|" in did:
        kind = adapter_kind(did)
        return (kind,) if kind else ()
    return tuple(RELEVANT_ADAPTERS.get(did, ("capture",)))


def writer_identity(repo, target) -> dict:
    """A registered repair writer ("module:function" from contracts/pipeline/repair-methods.json): the wrapper's code, the script(s) it actually launches (the literal first
    argument of its run_writer calls; a WRITER_SCRIPTS table is read too where a module declares one) and the repository modules those scripts import directly, by file bytes.
    A writer whose launched script cannot be read from source says so in `discovery`; it is never recorded as having no script."""
    from factory.avatar import implementation_identity as II
    if not isinstance(target, str) or target.count(":") != 1:
        return {"target": None, "code": "not implemented", "scripts": [], "files": {}, "discovery": "NOT IMPLEMENTED: the method has no registered writer"}
    module, function = target.split(":")
    ident = II.target_identity(target)
    found = II.launched_scripts(module, function)
    table = II.module_literal(module, "WRITER_SCRIPTS")
    declared = [table[function]] if isinstance(table, dict) and isinstance(table.get(function), str) else []
    scripts = sorted(set(found or []) | set(declared))
    if found is None and not declared:
        discovery = "UNRESOLVED: the writer function's source could not be located, so the script it launches is unknown"
    elif not scripts:
        discovery = "NONE FOUND: the writer's source names no launched script (no literal run_writer call, no WRITER_SCRIPTS entry)"
    elif "<not a literal>" in scripts:
        discovery = "PARTIAL: the writer computes a script path at run time; only literal paths are fingerprinted"
    else:
        discovery = "read from source"
    real = [x for x in scripts if x != "<not a literal>"]
    files = II.files_identity(repo, real + [dep for x in real for dep in II.local_imports(repo, x)])
    return {"target": target, "code": ident["sha256"], "scripts": scripts, "files": files, "discovery": discovery}


def implementation_identity(repo, did) -> dict:
    """The implementation this id's work would run NOW (audit 2026-11-12 O4; review O4-R1 / O4-R2):
      adapters   each adapter kind the id's dispatch selects (needed_adapter_kinds), resolved the way _adapter resolves it (built in, else the registry's `modules` target):
                 its code and the top-level definitions it reaches, plus its declared dependency files
      handlers   for a suffix served by a handler of this module (integrate, inspect_parent): that handler
      writers    for a defect id (no suffix): the registered writer of each method its plan names, with the script it launches (writer_identity)
    Read from source; nothing is imported or run.  What the id does not use is absent, so editing it changes nothing here."""
    from factory.avatar import implementation_identity as II
    repo = Path(repo)
    base = did.split("|")[0]
    modules = (_registry(repo).get("modules") or {})
    adapters = {}
    for kind in needed_adapter_kinds(did):
        if kind in ADAPTERS:
            ident = II.callable_identity(ADAPTERS[kind])
        elif isinstance(modules.get(kind), str):
            ident = II.target_identity(modules[kind])
        else:
            ident = {"target": None, "sha256": "absent"}
        adapters[kind] = {"target": ident.get("target"), "code": ident["sha256"], "files": II.files_identity(repo, ADAPTER_DEPENDENCIES.get(kind, ()))}
    handlers = {}
    suffix = did.split("|", 1)[1] if "|" in did else None
    if suffix in SUFFIX_HANDLERS:
        fn = {"integrate": resume_integration, "inspect_parent": inspect_parent}[suffix]
        handlers[suffix] = {"target": "%s:%s" % (fn.__module__, fn.__name__), "code": II.callable_identity(fn)["sha256"]}
    writers = {}
    if suffix is None:
        plans = (_jload(repo / "avatar-projects" / PRODUCT / "repair-plans.json", {}) or {}).get("plans", {}).get(base) or []
        implemented = (_jload(repo / REPAIR_METHODS, {}) or {}).get("implemented") or {}
        for method in sorted({str(e.get("method")) for e in plans if isinstance(e, dict) and e.get("method")}):
            writers[method] = writer_identity(repo, implemented.get(method))
    return {"adapters": adapters, "handlers": handlers, "writers": writers}


def input_fingerprint(repo, product, did, binding):
    """What would make another attempt at this id DIFFERENT: the defect's authored plan entries, the state of the adapters THIS ID's dispatch selects, and the IMPLEMENTATION of
    those adapters, of the handler that serves the id and of the writers (with their launched scripts) its plan names (audit 2026-11-12 O4).  The adapter is chosen by the same
    function the dispatch uses (adapter_kind), so `trousers|deformation` follows the deformation adapter, not the default capture.  An unrelated adapter or writer appearing,
    being activated or being edited is not a changed input, so it cannot replenish exhausted retries; a relevant implementation change opens exactly one new window, because
    the window is opened by the fingerprint CHANGING and the new fingerprint then stays the same."""
    repo = Path(repo)
    base = did.split("|")[0]
    plans = (_jload(repo / "avatar-projects" / PRODUCT / "repair-plans.json", {}) or {}).get("plans", {}).get(base) or []
    reg = (_registry(repo).get("adapters") or {})
    modules = (_registry(repo).get("modules") or {})
    needed = needed_adapter_kinds(did)
    return json.dumps({"plans": plans, "needed": {k: {"exists": k in ADAPTERS or isinstance(modules.get(k), str), "active": bool((reg.get(k) or {}).get("active"))} for k in needed},
                       "implementation": implementation_identity(repo, did)}, sort_keys=True)


def main(argv=None):
    """`python -m tools.phase.lord_z_mission_handlers probe-adapter <kind> [--test <pytest file>]`: the acceptance check of a capability assignment (exit 0 = the mission can call the registered adapter)."""
    import argparse
    ap = argparse.ArgumentParser(prog="lord_z_mission_handlers")
    sub = ap.add_subparsers(dest="verb", required=True)
    p = sub.add_parser("probe-adapter")
    p.add_argument("kind")
    p.add_argument("--test")
    p.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    a = ap.parse_args(argv)
    ok, why = probe_adapter(a.repo, a.kind, a.test)
    print(("OK " if ok else "FAILED ") + why)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
