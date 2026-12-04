"""A CONTROLLER repair: a successor whose Blender candidate is byte-identical to its parent and whose Unity FX controller is rebuilt from a changed spec.

    python -m tools.phase.controller_repair <job.json>

The job (`af-controller-repair/1`) binds product, lineage, defect, the parent's exact blend bytes (candidate_sha256), the parent tag, the successor tag, the full FX spec the
successor is built from (with `{tag}` placeholders, as the ship chain reads it) and the extra AFGarment poses measured for the verification.  What it does, in order:

  1. the LAUNCH STEP (factory.ops.ownership.register_launch): authority and a durable launch registration, one step inside the mission's owner lock, unless the operations
     layer already took it for this operation in this process;
  2. the receipt `<report>.execution.json` is created EXCLUSIVELY with state PREPARED (a job can never run twice);
  3. the parent's exported FBX is re-used for the successor tag with a receipt that binds it to the same blend bytes (identical blend, identical export: nothing is re-exported);
  4. the successor's ship pointer is recorded (tools/phase/successor_records);
  5. the existing ship chain runs its Unity stages with the job's FX spec: project, build (the rebuilt controller), readback, captures, regression;
  6. one more AFGarment run measures the job's extra poses (mid-raise stations) and takes their images;
  7. the receipt is completed: AWAITING_VERIFICATION with the measured numbers against the parent's recorded ones and the Unity class identity difference (which classes of the
     assembled avatar changed: a controller repair must change the fx_controller class and nothing of the model, materials or renderers), or REPAIR_FAILED with the reason.
     An attempt is appended to the defect store (outcome unverified / failed).  Success is work to VERIFY, never closure or approval.

Preserved: the parent candidate, its project, its evidence and its pointer; z4i stays the candidate until a successor is verified and recorded retained."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-controller-repair/1"
METHOD = "controller_pair_sample"
REQUIRED = ("product", "lineage", "defect_id", "candidate_sha256", "parent_tag", "tag", "blend", "fx_spec", "report")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _at(root, p):
    p = Path(p)
    return p if p.is_absolute() else Path(root) / p


def validate(repo, job):
    """Refuse before anything could start: the job's shape, the parent pointer, the blend bytes, the spec shape."""
    from factory.recipes import learning as LN
    if not isinstance(job, dict) or job.get("schema") != SCHEMA:
        raise ValueError("an %s job is required" % SCHEMA)
    for k in REQUIRED:
        if not job.get(k):
            raise ValueError("controller repair job requires %s" % k)
    root = Path(repo)
    parent = LN.disposition(root, job["product"], job["parent_tag"])
    if parent is None or parent.get("sha256") != job["candidate_sha256"]:
        raise ValueError("the parent tag %s does not name the job's candidate bytes" % job["parent_tag"])
    if parent.get("state") == LN.NOT_RETAINED:
        raise ValueError("the parent %s is recorded rejected: a successor never builds on it" % job["parent_tag"])
    if LN.disposition(root, job["product"], job["tag"]) is not None:
        raise ValueError("the successor tag %s already has a ship pointer: a new attempt is a new tag" % job["tag"])
    blend = _at(root, job["blend"])
    if not blend.is_file() or sha(blend) != job["candidate_sha256"]:
        raise ValueError("the job's blend is not the candidate's bytes")
    fx = job["fx_spec"]
    if not isinstance(fx, dict) or not isinstance(fx.get("pairs"), list) or not isinstance(fx.get("joints"), list):
        raise ValueError("fx_spec must be the full FX spec document (joints and pairs)")
    return blend


def receipt_path(root, job):
    return _at(root, job["report"]).with_suffix(".execution.json")


def _write(p, doc):
    Path(p).write_text(json.dumps(doc, indent=2), encoding="utf-8", newline="\n")


def op_key(job):
    from factory.ops import jobs as J
    return job.get("operation_id") or J.operation_id("controller-repair", {"job": J.strip_identity(job)}, job["candidate_sha256"])


def _launch_step(root, job):
    from factory.ops import ownership as OWN
    product = job["product"]
    op_id = op_key(job)
    rp = receipt_path(root, job)
    if not OWN.registered_by_this_process(root, product, op_id):
        why = OWN.register_launch(root, product, op_id, epoch=None, receipt=rp, label="controller:%s:%s" % (product, job.get("defect_id")))
        if why:
            raise PermissionError(why[1])
    return lambda: OWN.settle_launch(root, product, op_id, rp)


def _garment_rows(path):
    try:
        g = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {p["pose"]: {"behind": p["piece"].get("behind_host_fraction"), "stretch_max": p["piece"].get("edge_stretch_max"), "fold_overs": p["piece"].get("fold_overs"),
                        "host_inside": (p.get("host") or {}).get("inside_body_fraction"), "driven": p.get("driven_weights_over_0_5")} for p in g.get("poses") or []}


def run(repo, job, *, log=print, chain_factory=None):
    """Execute the job.  Returns the completed receipt document (state AWAITING_VERIFICATION or REPAIR_FAILED)."""
    root = Path(repo)
    blend = validate(root, job)
    done = _launch_step(root, job)
    try:
        return _run_registered(root, job, blend, log, chain_factory)
    finally:
        done()


def _run_registered(root, job, blend, log, chain_factory):
    from factory.avatar import defect_inventory as DI
    from tools.phase import lord_z_mission_handlers as H, ship_finish_chain as SC, successor_records as SR
    rp = receipt_path(root, job)
    rp.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with rp.open("x", encoding="utf-8") as fh:                                 # exclusive: the same job never runs twice
        json.dump({"state": "PREPARED", "job": job, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, fh, indent=2)
    product, parent_tag, tag = job["product"], job["parent_tag"], job["tag"]
    avatar_id = "%s-ship-%s" % (product, tag)
    result = {"job": job, "state": "REPAIR_FAILED", "product": product, "lineage": job["lineage"], "defect_id": job["defect_id"], "candidate_sha256": job["candidate_sha256"],
              "output_sha256": job["candidate_sha256"], "output_path": str(blend), "note": "the Blender candidate is byte-identical to the parent; the change is the Unity FX controller",
              "successor": {"tag": tag, "avatar_id": avatar_id}, "evidence": [], "measured": {}, "error": None}
    try:
        ch = (chain_factory or (lambda: SC.Chain(root, product, tag, parent_tag, blend, canonical=SC.CANONICAL, log=log)))()
        # 3. the parent's export re-used for this tag, bound to the same blend bytes
        pfbx = ch.ship / ("lord-z-asm-v5i-ship-%s.fbx" % parent_tag)
        if not pfbx.is_file():
            raise RuntimeError("the parent's export %s is missing" % pfbx)
        if not ch.fbx.is_file():
            shutil.copy2(pfbx, ch.fbx)
        if sha(ch.fbx) != sha(pfbx):
            raise RuntimeError("the successor's FBX is not the parent's bytes")
        ch.cdir.mkdir(parents=True, exist_ok=True)
        prep = ch.ship / ("chain-%s" % parent_tag) / "export.json"          # the exporter's report of the SAME bytes (the readback stage reads its material expectations from it)
        if prep.is_file() and not (ch.cdir / "export.json").is_file():
            shutil.copy2(prep, ch.cdir / "export.json")
        rc = ch.cdir / "export-receipt.json"
        if not rc.is_file():
            _write(rc, {"schema": SC.EXPORT_RECEIPT, "avatar_id": avatar_id, "tag": tag, "source_blend": {"path": str(blend).replace("\\", "/"), "sha256": job["candidate_sha256"]},
                        "fbx": {"path": str(ch.fbx).replace("\\", "/"), "sha256": sha(ch.fbx), "bytes": ch.fbx.stat().st_size},
                        "report": ({"path": str(ch.cdir / "export.json").replace("\\", "/"), "sha256": sha(ch.cdir / "export.json"), "copied_from": str(prep).replace("\\", "/")} if (ch.cdir / "export.json").is_file() else None),
                        "source_named_by_exporter": False,
                        "tool": "tools/phase/controller_repair.py: the parent %s's export copied byte for byte (identical blend bytes, nothing re-exported)" % parent_tag})
        # 4. the successor's pointer
        if not (root / "avatar-projects" / product / "ship" / ("SHIP-CANDIDATE-%s.json" % tag)).is_file():
            SR.main(["--from", parent_tag, "--to", tag, "--avatar", product, "--blend", str(blend), "--same-export-bytes",       # a successor that changes only the Unity side: FBX and blend byte-identical to the parent's
                     "--title", str(job.get("title") or "controller repair")[:60], "--note", str(job.get("note") or "controller repair: FX spec change; Blender candidate identical to the parent")], repo=root)
        # 5. the chain's Unity stages with THIS job's FX spec
        ch.work.mkdir(parents=True, exist_ok=True)
        ch.cfg["storage_key"], ch.cfg["storage_keep_open"] = op_key(job), True      # every Unity call below, the mid-raise run included, is a phase of this job's one reservation
        fxsrc = ch.work / "fx-spec-source.json"
        fxsrc.write_text(json.dumps(job["fx_spec"], indent=1), encoding="utf-8", newline="\n")
        ch.cfg["fx_spec"] = os.path.relpath(fxsrc, root).replace("\\", "/")
        ch.run(["export"])                                                  # bound by the receipt above: skipped, never re-exported
        for stage in ("project", "build", "readback", "captures", "regression"):
            ch.run([stage])
        # 6. the job's extra poses, measured and photographed
        poses = ",".join(job.get("poses") or ["rest", "lhip20", "lhip30", "lhip45", "lhip60", "rhip30", "rhip45", "rhip60", "lhip45k90", "rhip45k90", "w0", "w1", "w3"])
        common = ["-afPrefab", ch.rt_prefab, "-afFxController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel", "-afHostToggle", "Toggle_trousers_off"]
        # Every file the verdict reads is a declared output, so the runner quarantines any earlier copy and binds these bytes to this run.  A measuring run that fails or cannot be
        # bound leaves the job INCOMPLETE (built, not measured), never a repair verdict.
        mid = ch.work / "midraise"
        declared = [mid / "garment.json", mid / "dump" / "geometry.json"] + [mid / "dump" / ("%s_driven_V.f32" % p.strip()) for p in poses.split(",") if p.strip()]
        measure_error = None
        try:
            ch.unity("AFGarment.Run", "midraise", ["-afCaptureOut", mid, *common, "-afPoses", poses, "-afFrames", "6", "-afDump", mid / "dump"], batch=False, outputs=declared)
        except SC.ChainError as exc:
            measure_error = str(exc)[:400]
        # 7. the numbers against the parent's recorded ones, and the Unity classes that changed
        cfg = {"canonical_root": str(SC.CANONICAL)}
        mine, parent = H.unity_assembly(cfg, avatar_id) or {}, H.unity_assembly(cfg, "%s-ship-%s" % (product, parent_tag)) or {}
        changed = sorted(k for k in set((mine.get("classes") or {}) | (parent.get("classes") or {})) if (mine.get("classes") or {}).get(k) != (parent.get("classes") or {}).get(k))
        pwork = root / "builds" / "_avatar" / ("%s-ship-%s" % (product, parent_tag))
        pdumps = sorted((pwork / "regression").glob("dump-*/garment.json"))
        before = {**_garment_rows(pdumps[-1] if pdumps else pwork / "regression" / "nothing"), **_garment_rows(pwork / "regression" / "walk" / "garment.json")}
        diag = root / "builds" / "_avatar" / ("%s-ship-%s-fxdiag" % (product, parent_tag)) / "before" / "garment.json"
        before_mid = _garment_rows(diag) if diag.is_file() else {}
        reg = sorted((ch.work / "regression").glob("dump-*/garment.json"))
        after = {**_garment_rows(reg[-1] if reg else ch.work / "regression" / "nothing"), **_garment_rows(ch.work / "regression" / "walk" / "garment.json"), **_garment_rows(ch.work / "midraise" / "garment.json")}
        result["measured"] = {"unity_classes_changed": changed, "unity_classes_unchanged": sorted(k for k in (mine.get("classes") or {}) if k not in changed),
                              "assembly_sha256": mine.get("assembly_sha256"), "parent_assembly_sha256": parent.get("assembly_sha256"),
                              "banner_per_pose": {p: {"parent": before.get(p) or before_mid.get(p), "successor": after.get(p)} for p in sorted(set(after) | set(before))},
                              "parent_mid_raise_source": ("DIAGNOSTIC run on a copy of the parent's project (%s): the parent's own controller measured at the extra stations" % diag) if before_mid else None}
        result["evidence"] = [{"path": str(p).replace("\\", "/"), "sha256": sha(p)} for p in (ch.work / "fx.txt", ch.work / "midraise" / "garment.json", ch.work / "regression" / "walk" / "garment.json") if p.is_file()]
        missing = ([("the measuring run did not complete: %s" % measure_error)] if measure_error else []) + completeness_problems(ch, job, mine, parent, poses.split(","), since=started)
        result["missing"] = missing
        if missing:
            # built, perhaps, but NOT measured: nothing here is evidence of a repaired banner.  The job stays INCOMPLETE; another attempt is a new job and tag.
            result["state"], result["error"] = "INCOMPLETE", "built but not measured: " + "; ".join(missing)
        else:
            ok = "fx_controller" in changed and not any(k.startswith(("material:", "model", "renderers")) for k in changed)
            result["state"] = "AWAITING_VERIFICATION" if ok else "REPAIR_FAILED"
            if not ok:
                result["error"] = "a controller repair must change the fx_controller class and nothing of the model, materials or renderers; changed: %s" % changed
    except BaseException as exc:  # noqa: BLE001 - the failure is recorded in the receipt; KeyboardInterrupt and SystemExit are re-raised after recording
        result["state"], result["error"] = "REPAIR_FAILED", "%s: %s" % (type(exc).__name__, str(exc)[:600])
        _write(rp, {**result, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        if not isinstance(exc, Exception):
            raise
        return result
    _write(rp, {**result, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    try:
        DI.RC.append_event({"event": "attempt", "product": product, "lineage": job["lineage"], "component": job.get("component") or "banner", "defect_id": job["defect_id"],
                            "candidate_sha256": job["candidate_sha256"],
                            "attempt": {"method": METHOD, "writer": "tools/phase/controller_repair.py (AFFx.Build from the job's FX spec)", "outcome": "unverified" if result["state"] == "AWAITING_VERIFICATION" else "failed",
                                        "fingerprint": hashlib.sha256(json.dumps(job["fx_spec"], sort_keys=True).encode()).hexdigest()[:16], "hypothesis_rev": str(job.get("hypothesis_rev", "")),
                                        "output_sha256": job["candidate_sha256"], "evidence": [{"path": str(rp).replace("\\", "/"), "sha256": sha(rp)}]}}, repo=root)
    except Exception as exc:  # noqa: BLE001 - the receipt stands; a store that refuses the row is reported in it
        result["attempt_record_error"] = str(exc)[:300]
        _write(rp, {**result, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return result


HEX64 = __import__("re").compile(r"^[0-9a-f]{64}$")
#: What the preservation claim is about.  A class that is absent, or whose hash is over nothing (assembly_identity hashes an empty group too: a project with no prefab has a well-formed
#: `renderers`), identifies nothing.
REQUIRED_CLASSES = ("model", "fx_controller", "renderers", "descriptor", "physbones")
EMPTY_CLASS = hashlib.sha256(b"[]").hexdigest()


def expected_material_classes(export_report):
    """The material classes this avatar must have, from the exporter's report of the candidate's own bytes, not from whichever classes a project happens to hold.  None when the report cannot say."""
    from factory.avatar.capture_chain import _mat_key
    try:
        facts = json.loads(Path(export_report).read_text(encoding="utf-8")).get("object_facts") or {}
    except (OSError, ValueError, AttributeError):
        return None
    slots = {s for f in facts.values() if isinstance(f, dict) for s in (f.get("material_slots") or []) if s}
    return sorted("material:" + _mat_key(s) for s in slots) or None


def identity_problems(who, asm, expected_materials):
    """Why this Unity assembly identity does not establish what the job preserved: every expected class present, resolved and over something."""
    classes = (asm or {}).get("classes") if isinstance(asm, dict) else None
    if not classes:
        return ["the %s's Unity assembly identity is missing" % who]
    out = []
    want = list(REQUIRED_CLASSES) + list(expected_materials or [])
    absent = [k for k in want if k not in classes]
    if absent:
        out.append("the %s's Unity assembly identity has no: %s" % (who, ", ".join(absent)))
    empty = sorted(k for k, v in classes.items() if v == EMPTY_CLASS)
    if empty:
        out.append("the %s's Unity assembly identity is over nothing for: %s" % (who, ", ".join(empty)))
    bad = [k for k, v in classes.items() if not isinstance(v, str) or not HEX64.match(v)]
    if bad:
        out.append("the %s's Unity assembly identity is unresolved for: %s" % (who, ", ".join(sorted(bad))))
    if not HEX64.match(str((asm or {}).get("assembly_sha256") or "")):
        out.append("the %s's assembly digest is unresolved" % who)
    return out


def _vertex_count(geometry, since):
    """(vertices of the dumped mesh, None) or (None, why)."""
    if not geometry.is_file():
        return None, "the dump has no geometry record %s, so no vertex dump can be checked" % geometry
    if since is not None and geometry.stat().st_mtime < since:
        return None, "the dump's geometry record predates this job: it is not a fresh measurement"
    try:
        n = json.loads(geometry.read_text(encoding="utf-8")).get("vertices")
    except (OSError, ValueError, AttributeError):
        n = None
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        return None, "the dump's geometry record names no vertex count"
    return n, None


def dump_problems(path, pose, vertices, since):
    """Why this pose's vertex dump is not a measurement: absent, empty, stale, the wrong size for the mesh, or not coordinates."""
    if not path.is_file():
        return ["pose %s has no vertex dump" % pose]
    size = path.stat().st_size
    if size == 0:
        return ["pose %s's vertex dump is empty" % pose]
    out = []
    if since is not None and path.stat().st_mtime < since:
        out.append("pose %s's vertex dump predates this job: it is not a fresh measurement" % pose)
    if vertices is None:
        return out
    if size != vertices * 12:
        return out + ["pose %s's vertex dump is %d bytes, not %d (%d vertices x 3 x 4 bytes)" % (pose, size, vertices * 12, vertices)]
    import numpy as np
    v = np.fromfile(path, dtype="<f4")
    if not np.isfinite(v).all():
        out.append("pose %s's vertex dump holds values that are not finite" % pose)
    elif not np.any(v):
        out.append("pose %s's vertex dump is all zeros" % pose)
    return out


def run_binding_problems(ch, done, files, since):
    """Is the measurement the bytes the runner bound to the run this marker names?  The manifest is the host's record of that run: completed, for this avatar, after this job started, and
    holding these files with these hashes."""
    rid = done.get("run_id")
    if not rid:
        return ["the measuring run's completion marker names no run"]
    mf = ch.work / "chain-logs" / ("run-manifest-%s.json" % rid)
    try:
        m = json.loads(mf.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["the measuring run %s has no readable run manifest: its files are not bound to it" % rid]
    out = []
    if m.get("method") != "AFGarment.Run" or m.get("status") != "COMPLETED":
        out.append("the run manifest of %s says %s %s, not a completed AFGarment.Run" % (rid, m.get("method"), m.get("status")))
    if (m.get("identity") or {}).get("avatar_id") != ch.avatar_id:
        out.append("the run manifest of %s names avatar %s, not %s" % (rid, (m.get("identity") or {}).get("avatar_id"), ch.avatar_id))
    if since is not None and float(m.get("started") or 0) < since:
        out.append("the measuring run %s started before this job" % rid)
    binding = m.get("binding") or {}
    if binding.get("status") != "BOUND":
        out.append("the measuring run's files are not bound to it (%s)" % (binding.get("status") or "no binding"))
    norm = lambda p: os.path.normcase(os.path.normpath(str(p)))  # noqa: E731
    bound = {norm(r.get("path")): r.get("sha256") for r in binding.get("files") or []}
    for f in files:
        if f.is_file():
            if norm(f) not in bound:
                out.append("%s is not among the files bound to the measuring run" % f.name)
            elif bound[norm(f)] != sha(f):
                out.append("%s is not the bytes bound to the measuring run" % f.name)
    return out


def completeness_problems(ch, job, mine, parent, poses, since=None):
    """Why the successor is NOT 'built and measured': [] only when every requested pose has a fresh garment measurement bound to this candidate's export, every output
    file the receipt names exists, and the preservation identities of successor and parent are complete and resolved.  Nothing is inferred from an older run."""
    import json as _json
    out = []
    mid = ch.work / "midraise"
    gj = mid / "garment.json"
    rows = {}
    if not gj.is_file():
        out.append("no garment measurement file %s" % gj)
    elif since is not None and gj.stat().st_mtime < since:
        out.append("the garment measurement file %s predates this job: it is not a fresh measurement" % gj)
    else:
        try:
            rows = {p["pose"]: p for p in _json.loads(gj.read_text(encoding="utf-8")).get("poses") or []}
        except (OSError, ValueError) as exc:
            out.append("garment measurement file unreadable: %s" % exc)
    done = mid / "DONE.json"
    d = None
    if not done.is_file():
        out.append("the measuring run left no completion marker %s: its completion is unconfirmed" % done)
    else:
        try:
            d = _json.loads(done.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            d = {}
        fbx_sha = sha(ch.fbx) if ch.fbx.is_file() else None
        if d.get("candidate_sha256") != fbx_sha:
            out.append("the measuring run's completion marker names candidate %s, not this successor's export %s" % (str(d.get("candidate_sha256"))[:12], str(fbx_sha)[:12]))
        if d.get("avatar_id") != ch.avatar_id:
            out.append("the measuring run's completion marker names avatar %s, not %s" % (d.get("avatar_id"), ch.avatar_id))
        if d.get("status") != "COMPLETED":
            out.append("the measuring run's completion marker says %s, not COMPLETED" % d.get("status"))
        if since is not None and done.stat().st_mtime < since:
            out.append("the measuring run's completion marker predates this job: it is not a fresh measurement")
    geometry = mid / "dump" / "geometry.json"
    vertices, why = _vertex_count(geometry, since)
    if why:
        out.append(why)
    for p in poses:
        p = p.strip()
        if not p:
            continue
        r = rows.get(p)
        if r is None:
            out.append("pose %s has no garment measurement" % p)
        elif not isinstance(r.get("piece"), dict) or any(r["piece"].get(k) is None for k in ("behind_host_fraction", "edge_stretch_max", "fold_overs")):
            out.append("pose %s has an incomplete garment measurement" % p)
        out += dump_problems(mid / "dump" / ("%s_driven_V.f32" % p), p, vertices, since)
    if d is not None:
        out += run_binding_problems(ch, d, [gj, geometry] + [mid / "dump" / ("%s_driven_V.f32" % p.strip()) for p in poses if p.strip()], since)
    for f in (ch.work / "fx.txt", ch.work / "regression" / "walk" / "garment.json", ch.work / "toggles.txt"):
        if not f.is_file():
            out.append("output file missing: %s" % f)
    materials = expected_material_classes(ch.cdir / "export.json")
    if materials is None:
        out.append("the export report %s does not say which materials this avatar has, so their identities cannot be checked" % (ch.cdir / "export.json"))
    for who, asm in (("successor", mine), ("parent", parent)):
        out += identity_problems(who, asm, materials)
    return out


def unity_for_project(project, *, command_lines=None):
    """Editors running with this project open, from the live process list (an Editor whose runner record is gone, or one somebody started by hand).  [] when none;
    None when the process list cannot be read (which counts as 'unknown', never as 'none')."""
    want = str(project).lower().replace("/", "\\")
    if command_lines is None:
        if os.name != "nt" or os.environ.get("AF_MISSION_NO_HOST_PROBE") == "1":
            return []
        import subprocess
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process -Filter \"Name='Unity.exe'\" | ForEach-Object { $_.ProcessId.ToString() + ' ' + $_.CommandLine }"],
                                 capture_output=True, text=True, timeout=30)
            command_lines = out.stdout.splitlines() if out.returncode == 0 else None
        except Exception:  # noqa: BLE001
            command_lines = None
    if command_lines is None:
        return None
    return [line.strip() for line in command_lines if want in line.lower().replace("/", "\\")]


def unity_lease_held(repo):
    """True when another process holds the capacity-one Unity writer lease now, False when it is free, None when that cannot be established.  A brief probe: it holds nothing afterwards."""
    from factory.supervisor.lease import LeaseError, WriterLease
    try:
        with WriterLease(repo, resource="unity", holder="controller_repair.reconcile probe", timeout=0.3):
            return False
    except LeaseError as exc:
        return True if "already" in str(exc) else None
    except OSError:
        return None


def stage_receipts(logs):
    """What each finished Unity stage of this job recorded: the runner's own run manifests (method, status), oldest first."""
    rows = []
    for f in sorted(Path(logs).glob("run-manifest-*.json"), key=lambda p: p.stat().st_mtime):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rows.append({"manifest": f.name, "status": "UNREADABLE"})
            continue
        rows.append({"manifest": f.name, "method": d.get("method"), "operation": (d.get("identity") or {}).get("operation"), "status": d.get("status") or (d.get("result") or {}).get("status")})
    return rows


def reconcile(repo, receipt_path, *, command_lines=None, alive=None):
    """What an interrupted controller repair is doing NOW, from the records only (never from the dispatcher's word):
        recorded                 the receipt holds a final state (AWAITING_VERIFICATION, REPAIR_FAILED, INCOMPLETE)
        RUNNING                  an Editor recorded by the runner is still the recorded process, or an Editor has the successor's project open
        UNKNOWN                  the process list cannot be read: a live Editor cannot be ruled out
        INTERRUPTED              PREPARED, no live Editor, no Editor on the project: the stage receipts say how far it got
    Launches nothing and changes nothing."""
    from tools.runtime_probe import unity_run as UR
    root = Path(repo)
    doc = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    if doc.get("state") != "PREPARED":
        return {**doc, "recorded": True, "state": doc.get("state")}
    job = doc.get("job") or {}
    avatar_id = "%s-ship-%s" % (job.get("product"), job.get("tag"))
    work = root / "builds" / "_avatar" / avatar_id
    logs = work / "chain-logs"
    eds = UR.active_editors(logs, alive=alive) if logs.is_dir() else {"live": [], "dead": []}
    stages = sorted((p.name[:-4] for p in logs.glob("*.log")), key=lambda n: (logs / (n + ".log")).stat().st_mtime) if logs.is_dir() else []
    out = {"state": None, "recorded": False, "job": job, "avatar_id": avatar_id, "stages_logged": stages, "last_stage": stages[-1] if stages else None,
           "editors_recorded_live": [{k: e.get(k) for k in ("run_id", "editor_pid", "method", "started_utc")} for e in eds["live"]],
           "editors_recorded_dead": [{k: e.get(k) for k in ("run_id", "editor_pid", "method", "started_utc")} for e in eds["dead"]], "waiting_on": None,
           "stage_receipts": stage_receipts(logs) if logs.is_dir() else []}
    if eds["live"]:
        e = eds["live"][0]
        return {**out, "state": "RUNNING", "waiting_on": "Unity pid %s (%s, run %s) recorded by the runner is still running" % (e.get("editor_pid"), e.get("method"), e.get("run_id"))}
    from factory.supervisor.lease import builds_root
    proj = builds_root(root) / "_unity" / avatar_id
    found = unity_for_project(proj, command_lines=command_lines)
    if found is None:
        return {**out, "state": "UNKNOWN", "waiting_on": "the process list cannot be read: an Editor on %s cannot be ruled out" % proj}
    if found:
        return {**out, "state": "RUNNING", "waiting_on": "an Editor has the successor's project open: %s" % found[0][:160]}
    held = unity_lease_held(root)
    out["unity_lease_held"] = held
    if held is None:
        return {**out, "state": "UNKNOWN", "waiting_on": "the Unity writer lease cannot be read"}
    if held:
        return {**out, "state": "RUNNING", "waiting_on": "another process holds the Unity writer lease: this job's worker cannot be ruled out"}
    return {**out, "state": "INTERRUPTED"}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    res = run(REPO, job)
    print(json.dumps({k: v for k, v in res.items() if k != "job"}, indent=1, default=str))
    return 0 if res["state"] == "AWAITING_VERIFICATION" else 1


if __name__ == "__main__":
    raise SystemExit(main())
