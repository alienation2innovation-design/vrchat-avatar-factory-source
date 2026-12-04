"""Live preview lifecycle: Gary can watch the exact work in the owning application.

Standing requirement (Gary, 2026-10-07). A meaningful reviewable result opens
or refreshes a viewer in the application responsible for the stage (Meshy
viewer, Blender, Unity). This module is the single place that records and
derives that state, for Relay, Lord Z and every future avatar.

Records are evidence; live state is DERIVED (record_not_live). The ledger is
append-only events. A preview reads CURRENT only if its candidate file still
hashes to the bound sha256 AND no later preview of the same
product/lineage/application supersedes it AND it has not been closed.
Nothing here approves, promotes, publishes or grants HUMAN_TEST_READY; live
visibility is not approval, and closing a viewer never touches a stage's
receipt or production state.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from factory.supervisor.lease import builds_root

STATES = ("PREPARING", "AVAILABLE", "CURRENT", "STALE", "CLOSED", "CORRUPT")
KINDS = ("DIAGNOSTIC", "REVIEW_ONLY", "PRODUCTION")
APPS = ("MESHY", "BLENDER", "UNITY")
CONTROLS = ("whole_avatar", "affected_region", "neutral", "poses_or_expression_percentages",
            "source_candidate_comparison")
LEDGER_DIR = Path("builds") / "_preview"
#: host-side preparation longer than this must publish a labelled DIAGNOSTIC_WIP preview or visible comparison (Gary 2026-10-12)
WIP_AFTER_SECONDS = 20 * 60
STALE_REJECTED_DISPOSITION = "CLOSED_REJECTED_STALE_VIEW"
DISCLAIMER = ("LIVE VISIBILITY IS NOT APPROVAL: visual approval, promotion, publishing and "
              "HUMAN_TEST_READY remain separate gates.")


class PreviewRefused(Exception):
    pass


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


#: a healthy AFPreview carries the main Scene view and ONE floating close-up; anything more is stale views restored from the layout
HEALTHY_SCENE_VIEWS = 2


def receipt_health(receipt_path) -> dict:
    """Judge a Unity preview's own view receipt (`<preview>.view_receipt.json`, written by AFPreview.Evidence).

    Measured 2026-11-03: Frame() opened one floating close-up per launch, the layout persisted every one, and the
    receipts counted 9 -> 17 scene views until the Editor spent two cores on stacked close-ups and wrote no evidence
    at all.  A receipt with more than HEALTHY_SCENE_VIEWS views names a viewer defect, not a healthy preview.
    """
    p = Path(receipt_path)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {"ok": False, "why": "no readable view receipt at %s (%s)" % (p, e.__class__.__name__)}
    n = d.get("scene_views")
    if not isinstance(n, int):
        return {"ok": False, "why": "the receipt records no scene_views count"}
    if n > HEALTHY_SCENE_VIEWS:
        return {"ok": False, "scene_views": n, "why": "%d scene views: stale floating close-ups restored from the project layout (AFPreview.Open closes them; a viewer that still reports more is broken)" % n}
    return {"ok": True, "scene_views": n}


def _ledger(repo_root, product) -> Path:
    return builds_root(repo_root) / "_preview" / product / "ledger.jsonl"


def _append(repo_root, product, event) -> dict:
    p = _ledger(repo_root, product)
    p.parent.mkdir(parents=True, exist_ok=True)
    event = {"at": _now(), **event}
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, sort_keys=True) + "\n")
    return event


def events(repo_root, product) -> list[dict]:
    p = _ledger(repo_root, product)
    if not p.exists():
        return []
    out = []
    for line in p.read_text("utf-8").splitlines():
        try:
            if line.strip():
                out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a truncated line never takes the ledger down
    return out


def identity(*, product, lineage, app, kind, candidate_path, candidate_sha256, source_path,
             source_sha256, stage, operation_id, app_project_path, region=None,
             viewer_url=None, mode=None, overlay=None, look=None, compare=None, final_view=None,
             incomplete_assembly=None, dependencies=None, unity_prefab=None, frame_toggle=None, pose_spec=None) -> dict:
    """The bound identity every preview carries and every viewer displays.  unity_prefab / frame_toggle: the runtime prefab the Unity viewer opens and the Toggle key whose piece it frames.
    pose_spec: a PoseDump-format pose JSON the Unity viewer's review window plays back on the original renderers (2026-11-03: the static preview had no motion controls)."""
    need = lambda ok, msg: (_ for _ in ()).throw(PreviewRefused(msg)) if not ok else None
    need(app in APPS, f"unknown application {app!r}")
    need(kind in KINDS, f"unknown preview kind {kind!r}")
    for name, v in (("product", product), ("lineage", lineage), ("stage", stage),
                    ("operation_id", operation_id), ("app_project_path", app_project_path)):
        need(isinstance(v, str) and v, f"{name} required")
    for name, p, s in (("candidate", candidate_path, candidate_sha256),
                       ("source", source_path, source_sha256)):
        need(isinstance(s, str) and len(s) == 64, f"{name} sha256 required")
        need(Path(p).is_file(), f"{name} path does not exist: {p}")
        need(sha256_file(p) == s, f"{name} file does not match its bound sha256")
    deps = _validated_dependencies(dependencies or [])
    return dict(product=product, lineage=lineage, app=app, kind=kind,
                candidate_path=str(candidate_path), candidate_sha256=candidate_sha256,
                source_path=str(source_path), source_sha256=source_sha256, stage=stage,
                operation_id=operation_id, app_project_path=str(app_project_path),
                region=region, viewer_url=viewer_url, mode=mode, overlay=overlay, look=look, compare=compare,
                final_view=final_view, incomplete_assembly=incomplete_assembly, dependencies=deps, unity_prefab=unity_prefab, frame_toggle=frame_toggle,
                pose_spec=(str(pose_spec) if pose_spec else None))


def _validated_dependencies(dependencies) -> list[dict]:
    """Bind every external review asset by bytes before a preview can exist."""
    if not isinstance(dependencies, list):
        raise PreviewRefused("dependencies must be a list")
    out, targets = [], set()
    for i, raw in enumerate(dependencies):
        if not isinstance(raw, dict):
            raise PreviewRefused(f"dependency {i} must be an object")
        role, path, digest = raw.get("role"), raw.get("path"), raw.get("sha256")
        target = raw.get("target_name") or Path(str(path or "")).name
        if not isinstance(role, str) or not role:
            raise PreviewRefused(f"dependency {i} role required")
        if not isinstance(path, str) or not Path(path).is_file():
            raise PreviewRefused(f"dependency {role} path does not exist: {path}")
        if not isinstance(digest, str) or len(digest) != 64 or sha256_file(path) != digest:
            raise PreviewRefused(f"dependency {role} does not match its bound sha256")
        if not isinstance(target, str) or not target or Path(target).name != target:
            raise PreviewRefused(f"dependency {role} target_name must be a filename")
        if target.casefold() in targets:
            raise PreviewRefused(f"duplicate dependency target_name: {target}")
        targets.add(target.casefold())
        out.append({"role": role, "path": str(path), "sha256": digest, "target_name": target})
    return out


def banner(ident: dict) -> str:
    """Text displayed INSIDE the review interface; diagnostics are unmistakable."""
    lines = []
    if ident.get("incomplete_assembly"):
        lines.append("*** FOCUSED DIAGNOSTIC / INCOMPLETE ASSEMBLY - REGION ONLY ***")
        ia = ident["incomplete_assembly"]
        lines.append("assembly present: " + (", ".join(ia.get("present") or []) or "none")
                     + " / missing: " + (", ".join(ia.get("missing") or []) or "none"))
    if ident["kind"] == "DIAGNOSTIC":
        lines.append("*** DIAGNOSTIC COPY - NOT THE PRODUCTION CANDIDATE - NEVER A PRODUCTION INPUT ***")
        if ident.get("ruling"):
            lines.append(f"*** {ident['ruling'].get('ruling', 'RULED')} CANDIDATE - EVIDENCE ONLY, NOT CURRENT WORK ***")
    elif ident["kind"] == "REVIEW_ONLY":
        lines.append("REVIEW ONLY - not promoted")
    else:
        lines.append("PRODUCTION CANDIDATE")
    if ident.get("mode"):
        from factory.avatar import preview_controls as _pc
        lines.append(_pc.banner_mode_line(ident["mode"]))
    comp = ident.get("composition")
    if isinstance(comp, dict):
        lines.append(f"*** COMPOSITION {comp.get('kind')}: {comp.get('label', '')} ***")
        for r in comp.get("partial_reasons") or []:
            lines.append(f"  partial: {r}")
        for k, v in (comp.get("components") or {}).items():
            lines.append(f"  {k}: {v}")
    lines += [f"product {ident['product']} / lineage {ident['lineage']}",
              f"stage {ident['stage']} / operation {ident['operation_id']}",
              f"candidate {ident['candidate_path']}", f"  sha256 {ident['candidate_sha256']}",
              f"source {ident['source_path']}", f"  sha256 {ident['source_sha256']}",
              f"application project {ident['app_project_path']}",
              "regions: " + (", ".join(r["name"] for r in ident["region"]) if isinstance(ident.get("region"), list) else "none declared"),
              "controls: " + ", ".join(CONTROLS), DISCLAIMER]
    return "\n".join(lines)


VIEW_SCRIPT = Path(__file__).resolve().parents[2] / "blender_scripts" / "qa" / "live_preview_view.py"


def open_command(ident: dict, *, blender_exe=None, unity_exe=None, view_script=None,
                 identity_file=None, view_path=None, carrier=None, log_file=None, editor_flags=()) -> list[str]:
    """Exact application command, also reported if automatic opening fails."""
    app = ident["app"]
    if app == "BLENDER":
        if blender_exe is None:
            try:
                from tools.lb_retopo import blender_exe as _be
                blender_exe = _be()
            except Exception:
                blender_exe = "blender"
        cmd = [str(blender_exe)]
        if view_path or Path(ident["candidate_path"]).suffix.lower() == ".blend":
            cmd.append(str(view_path or ident["candidate_path"]))
        elif carrier:  # .glb/.fbx sources are imported by the viewer script into an EMPTY carrier scene;
            cmd.append(str(carrier))  # opening a file also avoids the startup splash covering the viewport
        script = view_script or VIEW_SCRIPT
        cmd += ["--python", str(script), "--", str(identity_file or "")]
        return cmd
    if app == "UNITY":
        exe = unity_exe or "Unity"
        # 2026-11-22: the viewer is an Editor run of the candidate like any other, so it carries the switches the candidate declares for its Editor runs (the batch
        # jobs did; the viewer was started without them).  The CLOSED list of tools.runtime_probe.unity_run: anything else raises.
        flags = [str(x) for x in (editor_flags or ())]
        if flags:
            from tools.runtime_probe import unity_run as _UR
            bad = [x for x in flags if x not in _UR.EDITOR_FLAGS_ALLOWED]
            if bad:
                raise ValueError("Editor flags that are not allowed for a preview: %s" % ", ".join(bad))
        cmd = [str(exe), *flags, "-projectPath", ident["app_project_path"], "-afPreview", ident["candidate_path"]]
        if log_file:                           # the Editor's own log: the bounded launch window reads it (a compile error / Safe Mode closes the viewer it just opened)
            cmd += ["-logFile", str(log_file)]
        if ident.get("unity_prefab"):          # unity/review/AFCapture/AFPreview.cs: opens the exact prefab, shows the identity banner, frames the piece; stays open and changes no asset
            cmd += ["-executeMethod", "AFPreview.Open", "-afPrefab", str(ident["unity_prefab"])]
            if identity_file:
                cmd += ["-afIdentityText", str(identity_file)]
            if ident.get("frame_toggle"):
                cmd += ["-afFrameToggle", str(ident["frame_toggle"])]
            if ident.get("pose_spec"):            # AFReviewWindow: pose / face / toggle playback on the original renderers, labelled diagnostic
                cmd += ["-afPoseSpec", str(ident["pose_spec"])]
        return cmd
    return ["startfile", ident["viewer_url"] or ident["candidate_path"]]


def fallback_message(ident: dict, command) -> str:
    return ("Automatic opening failed or was not possible. Exact candidate: "
            f"{ident['candidate_path']} (sha256 {ident['candidate_sha256']}). Application command: "
            f"{' '.join(map(str, command))}. Open it, then press Win+PrtScn and tell me: look at my screen.")


def blender_busy(repo_root) -> bool:
    """True if the capacity-one Blender lease is currently held (never waits)."""
    from factory.supervisor.lease import LeaseError, WriterLease
    try:
        with WriterLease(repo_root, holder="live_preview_probe", timeout=0):
            return False
    except LeaseError:
        return True


def unity_busy(repo_root) -> bool:
    """True if the capacity-one Unity writer lease (the one factory runs hold through WriterLease(resource="unity")) is currently held; never waits.  A viewer Editor that is already open on a project is a
    separate matter: Unity itself refuses a second instance on one project, and a writer waits (editor_lock) while a viewer holds it."""
    from factory.supervisor.lease import LeaseError, WriterLease
    try:
        with WriterLease(repo_root, resource="unity", holder="live_preview_probe", timeout=0):
            return False
    except LeaseError:
        return True


def _default_busy(repo_root, app) -> bool:
    return {"BLENDER": blender_busy, "UNITY": unity_busy}.get(app, lambda _r: False)(repo_root)


def _empty_carrier(repo_root, blender_exe=None):
    """An empty .blend that carries non-.blend sources into the viewer (no splash screen)."""
    p = builds_root(repo_root) / "_preview" / "_empty-carrier.blend"
    if p.is_file():
        return p
    try:
        if blender_exe is None:
            from tools.lb_retopo import blender_exe as _be
            blender_exe = _be()
        p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(blender_exe), "-b", "--factory-startup", "--python-expr",
                        "import bpy;bpy.ops.wm.read_factory_settings(use_empty=True);"
                        f"bpy.ops.wm.save_as_mainfile(filepath={str(p)!r})"],
                       capture_output=True, timeout=120)
    except Exception:
        return None
    return p if p.is_file() else None


def rulings(repo_root, product) -> dict:
    """sha256 -> ruling entry from avatar-projects/<product>/candidate-rulings.json (evidence)."""
    p = Path(repo_root) / "avatar-projects" / product / "candidate-rulings.json"
    if not p.is_file():
        return {}
    return {r["sha256"].lower(): r for r in json.loads(p.read_text("utf-8")).get("rulings", [])}


def _receipts(repo_root, lineage):
    root = builds_root(repo_root) / "_work" / lineage
    for r in sorted(root.glob("functional-*/receipt.json")) if root.is_dir() else []:
        try:
            doc = json.loads(r.read_text("utf-8"))
            cand = r.parent / doc["candidate"]["path"]
            yield r, doc, cand
        except (OSError, KeyError, json.JSONDecodeError):
            continue


def derive_frontier(repo_root, product, lineage) -> dict:
    """Candidates that may be presented as current work, derived by joining records with live state.

    A receipt qualifies only if its candidate file still hashes to the receipt's sha256 and the
    candidate has no REJECTED/SUPERSEDED ruling. `face`/`hand` are the unruled verified candidates
    of each kind; more than one means the chain is ambiguous and NOTHING is current for that kind.
    """
    ruled = rulings(repo_root, product)
    out = {"face": [], "hand": [], "other": [], "refused": []}
    for r, doc, cand in _receipts(repo_root, lineage):
        sha = doc["candidate"]["sha256"].lower()
        kind = "face" if "face" in str(doc.get("action", "")).lower() or "face" in r.parent.name else \
            "hand" if "hand" in r.parent.name else "other"
        if sha in ruled:
            out["refused"].append({"sha256": sha, "ruling": ruled[sha]["ruling"], "label": ruled[sha].get("label")})
        elif cand.is_file() and sha256_file(cand) == sha:
            out[kind].append({"sha256": sha, "path": str(cand), "operation_id": doc.get("operation_id")})
    out["current_face"] = out["face"][0] if len(out["face"]) == 1 else None
    out["current_hand"] = out["hand"][0] if len(out["hand"]) == 1 else None
    return out


def _chain_refusal(repo_root, ident):
    """Reason a NON-diagnostic preview of this candidate is refused, else None."""
    sha = ident["candidate_sha256"].lower()
    from factory.qa import packet_guard as _PG
    mark = _PG.read_marker(ident.get("candidate_path") or "")
    if mark:  # checked BEFORE the lineage chain, so an empty lineage cannot let a REGION_ONLY packet through as non-diagnostic work
        return (f"candidate {sha[:12]} is a REGION_ONLY diagnostic packet (authored sides {mark.get('authored_sides')}); "
                "it may only be previewed as DIAGNOSTIC evidence and is never a whole avatar")
    ruled = rulings(repo_root, ident["product"]).get(sha)
    if ruled and ruled.get("ruling") != "RE_REVIEWED":
        return (f"candidate {sha[:12]} ({ruled.get('label')}) is {ruled['ruling']}: "
                f"{ruled.get('basis', '')} - it may only be previewed as DIAGNOSTIC evidence")
    known = False
    for r, doc, cand in _receipts(repo_root, ident["lineage"]):
        if doc["candidate"]["sha256"].lower() == sha:
            known = True
            if not (cand.is_file() and sha256_file(cand) == sha):
                return f"candidate {sha[:12]}: file no longer matches its receipt"
    if not known and any(True for _ in _receipts(repo_root, ident["lineage"])):
        return (f"candidate {sha[:12]} is not a verified candidate of lineage {ident['lineage']}'s "
                "dependency chain; preview it as DIAGNOSTIC only")
    return None


def stale_rejected_on_screen(repo_root, product) -> list[dict]:
    """CURRENT (or merely AVAILABLE) previews whose candidate is ruled REJECTED/SUPERSEDED: a rejected view must never stay on screen as if it were current work."""
    ruled = rulings(repo_root, product)
    out = []
    for r in previews(repo_root, product):
        if r["state"] not in ("CURRENT", "AVAILABLE", "PREPARING") or "identity" not in r:
            continue
        rl = ruled.get(r["identity"]["candidate_sha256"].lower())
        if rl and str(rl.get("ruling", "")).upper().startswith(("REJECT", "SUPERSEDED", "NO_GO", "NO-GO")):
            out.append({"preview_id": r["preview_id"], "candidate_sha256": r["identity"]["candidate_sha256"], "ruling": rl["ruling"], "label": rl.get("label")})
    return out


def discard_view_copy(repo_root, product, preview_id) -> bool:
    """Delete a preview's `<id>.view.blend` working copy once its viewer is gone (retention policy 2026-10-14: the record is identity.json plus the evidence folder).  Never touches the candidate; a copy still held open is left for tools/retain.py."""
    f = _ledger(repo_root, product).with_name(preview_id + ".view.blend")
    if not f.name.endswith(".view.blend") or not f.is_file():
        return False
    try:
        f.unlink()
    except OSError:
        return False
    return True


def close_rejected_stale(repo_root, product) -> list[str]:
    """Close (and terminate the viewer of) every preview of a ruled-rejected candidate, recording CLOSED_REJECTED_STALE_VIEW.  Called before any new preview opens."""
    closed = []
    byid = {r["preview_id"]: r for r in previews(repo_root, product)}
    for x in stale_rejected_on_screen(repo_root, product):
        r = byid[x["preview_id"]]
        try:
            terminate(r)
        except Exception:
            pass
        _append(repo_root, product, {"event": "CLOSED", "preview_id": x["preview_id"], "disposition": STALE_REJECTED_DISPOSITION,
                                     "reason": f"candidate ruled {x['ruling']}: {x.get('label') or ''}".strip()})
        discard_view_copy(repo_root, product, x["preview_id"])
        closed.append(x["preview_id"])
    return closed


def wip_due(task_started: float, last_visible: float | None, now: float, *, threshold: float = WIP_AFTER_SECONDS) -> bool:
    """True when a task has spent more than `threshold` seconds in host-side preparation without any visible update since it started."""
    since = max(task_started, last_visible or 0.0)
    return (now - since) > threshold


def wip_declaration(phase, next_visible_update) -> dict:
    """The mandatory statement of a DIAGNOSTIC_WIP preview: which phase is running and what event produces the next visible update."""
    for name, v in (("phase", phase), ("next_visible_update", next_visible_update)):
        if not isinstance(v, str) or not v.strip():
            raise PreviewRefused(f"a DIAGNOSTIC_WIP preview must state {name}")
    return {"phase": phase.strip(), "next_visible_update": next_visible_update.strip(),
            "never": "approval; it replaces no candidate gate and supersedes no non-diagnostic preview"}


def _wip_refusal(ident) -> str | None:
    w = ident.get("wip")
    if w is None:
        return None
    if ident.get("kind") != "DIAGNOSTIC":
        return "a DIAGNOSTIC_WIP preview must be of kind DIAGNOSTIC (it never replaces a candidate gate)"
    if ident.get("approval") or ident.get("approved"):
        return "a DIAGNOSTIC_WIP preview never implies approval"
    try:
        wip_declaration(w.get("phase") if isinstance(w, dict) else None, w.get("next_visible_update") if isinstance(w, dict) else None)
    except PreviewRefused as exc:
        return str(exc)
    return None


def _visible_bake_problems(evidence: dict, dependencies: list[dict]) -> list[str]:
    proof = evidence.get("visible_bake") if isinstance(evidence, dict) else None
    if not isinstance(proof, dict):
        return ["visible-bake proof is missing"]
    p = []
    if proof.get("status") != "PASS":
        p.append("visible-bake material-preview capture reports missing-texture colour or failed")
    if not isinstance(proof.get("capture_sha256"), str) or len(proof["capture_sha256"]) != 64:
        p.append("visible-bake capture hash is missing")
    got = proof.get("dependency_sha256") or {}
    for dep in dependencies:
        if got.get(dep["role"]) != dep["sha256"]:
            p.append(f"visible-bake proof did not bind dependency {dep['role']!r}")
    return p


def _wait_visible_bake(repo_root, product, preview_id, dependencies, *, timeout=180.0):
    evidence = _ledger(repo_root, product).with_name(preview_id + ".evidence") / "evidence.json"
    until = time.time() + timeout
    while time.time() < until:
        if evidence.is_file():
            try:
                return json.loads(evidence.read_text("utf-8"))
            except (OSError, ValueError):
                pass
        time.sleep(0.25)
    return {"visible_bake": {"status": "FAIL", "reason": "viewer produced no visible-bake proof before timeout"}}


def editor_prefix(command):
    """The Editor executable with the switches the viewer command carries before `-projectPath` (open_command put only allowed ones there).  The compile preflight
    is an Editor run of the same candidate, so it starts with the same prefix (review of b9d14ecc: it was started from the bare executable, without the
    candidate's --burst-disable-compilation)."""
    cmd = [str(x) for x in command]
    return cmd[:cmd.index("-projectPath")] if "-projectPath" in cmd else cmd[:1]


def _unity_viewer_gate(repo_root, ident, command, work):
    """production only: the shared compile preflight inside the Unity writer lease (tools/runtime_probe/unity_run.viewer_preflight); None = the viewer may open"""
    from factory.avatar import editor_lock
    from factory.supervisor.lease import WriterLease
    from tools.runtime_probe import unity_run
    return unity_run.viewer_preflight(editor_prefix(command), ident["app_project_path"], work, lease=WriterLease(repo_root, resource="unity", holder="live_preview:viewer_preflight", timeout=60),
                                      observe=editor_lock.observe, memory_repo=repo_root)


def publish(repo_root, ident: dict, *, launcher=None, busy=None, evidence_waiter=None, preflight=None, watch=None, **command_kw) -> dict:
    """Register a new preview, supersede the old one, open or queue the viewer.

    `launcher(command) -> pid|None` and `busy(repo_root, app) -> bool` are
    injectable for tests; production uses detached Popen and the real leases.
    A lease conflict QUEUES (never launches a competing writer/editor). A
    launch failure leaves the preview AVAILABLE with the exact fallback text.
    """
    product = ident["product"]
    # Re-read dependency bytes at the publication boundary.  An identity may
    # have been assembled earlier or supplied by a caller without identity().
    dependencies = _validated_dependencies(ident.get("dependencies") or [])
    ident = dict(ident, dependencies=dependencies)
    wip_refusal = _wip_refusal(ident)
    if wip_refusal:
        raise PreviewRefused(wip_refusal)
    # A controller-only diagnostic clone (no Humanoid avatar: tools' AFSimPlay) is never a preview: it is not the candidate, and it says nothing about Humanoid motion or the avatar in the client.
    if "CONTROLLER_ONLY" in str(ident.get("unity_prefab") or "").upper() or ident.get("evidence_scope") == "CONTROLLER_ONLY_SIMULATION":
        raise PreviewRefused("a CONTROLLER-ONLY simulation clone (no Humanoid avatar) cannot be opened as a preview of the candidate")
    close_rejected_stale(repo_root, product)             # a rejected view never stays on screen as current work
    # APPEARANCE AUTHORITY: where a project has an exact reviewed appearance candidate, a preview that touches appearance must bind it and may not substitute a motif, swatch, tile, scale or approximation
    from factory.avatar import appearance_authority as _AA
    try:
        _AA.require(repo_root, product, ident, where="live preview")
    except _AA.AppearanceAuthorityRefused as exc:
        raise PreviewRefused(str(exc)) from exc
    # REGIONAL AUTHORITY: a preview of a product that declares regional authorities must prove a WHOLE_AVATAR composition, or label itself PARTIAL (refused for any approval)
    from factory.avatar import regional_authority as _RA
    try:
        _RA.require_preview(repo_root, product, ident)
    except _RA.RegionalAuthorityRefused as exc:
        raise PreviewRefused(str(exc)) from exc
    # CLEAN-BASE PREVIEW CLAIMS: a whole-body base preview needs declared regions, no foreign appearance/runtime binding and no contradictory gate claims
    from factory.avatar import clean_base as _CB
    cb_problems = _CB.preview_problems(ident)
    if cb_problems:
        raise PreviewRefused("; ".join(cb_problems))
    refusal = _chain_refusal(repo_root, ident)
    if refusal and ident["kind"] != "DIAGNOSTIC":
        raise PreviewRefused(refusal)
    if refusal:  # DIAGNOSTIC evidence of a ruled/unknown candidate: labelled, never current work
        ident = dict(ident, ruling=rulings(repo_root, product).get(ident["candidate_sha256"].lower(),
                                                                    {"ruling": "NOT_IN_CHAIN", "basis": refusal}))
    pid_ = "pv-" + uuid.uuid4().hex[:12]
    review_dependencies = []
    preview_dir = _ledger(repo_root, product).parent
    preview_dir.mkdir(parents=True, exist_ok=True)
    for dep in dependencies:
        copied = preview_dir / dep["target_name"]
        if copied.exists() and sha256_file(copied) != dep["sha256"]:
            raise PreviewRefused(f"review dependency target already exists with different bytes: {copied}")
        if not copied.exists():
            copied.write_bytes(Path(dep["path"]).read_bytes())
        if sha256_file(copied) != dep["sha256"]:
            raise PreviewRefused(f"review dependency copy does not match its bound sha256: {copied}")
        review_dependencies.append(dict(dep, copied_path=str(copied)))
    _append(repo_root, product, {"event": "PREPARING", "preview_id": pid_, "identity": ident})
    # TRANSACTION: the prior CURRENT preview is untouched until this one is
    # verified, open and CURRENT. Any failure below leaves it CURRENT.
    idfile = _ledger(repo_root, product).with_name(pid_ + ".identity.json")
    idfile.write_text(json.dumps({"preview_id": pid_, "identity": ident, "banner": banner(ident),
                                  "controls": list(CONTROLS), "review_dependencies": review_dependencies}, indent=2), "utf-8")
    view_path = None
    if ident["app"] == "BLENDER" and Path(ident["candidate_path"]).suffix.lower() == ".blend":  # viewer never touches the immutable candidate
        view_path = idfile.with_name(pid_ + ".view.blend")
        view_path.write_bytes(Path(ident["candidate_path"]).read_bytes())
        if sha256_file(view_path) != ident["candidate_sha256"]:
            raise PreviewRefused("viewer copy is not byte-identical to the bound candidate")
    carrier = None
    if ident["app"] == "BLENDER" and view_path is None and "carrier" not in command_kw:
        base = _empty_carrier(repo_root, command_kw.get("blender_exe"))
        if base is not None:  # per-preview copy: the window title shows the preview id, not the shared carrier
            carrier = idfile.with_name(pid_ + ".view.blend")
            carrier.write_bytes(Path(base).read_bytes())
    unity_log = idfile.with_name(pid_ + ".unity.log") if ident["app"] == "UNITY" else None
    command = open_command(ident, identity_file=idfile, view_path=view_path, carrier=carrier, log_file=unity_log, **command_kw)
    if (busy or _default_busy)(repo_root, ident["app"]):
        _append(repo_root, product, {"event": "QUEUED", "preview_id": pid_, "command": command})
        return {"preview_id": pid_, "state": "PREPARING", "queued": True, "command": command,
                "message": "application lease busy; preview queued, no competing writer opened"}
    if ident["app"] == "UNITY" and (preflight is not None or launcher is None):
        # A long-lived VIEWER still must not open a project whose scripts do not compile (Safe Mode dialog).  The previous CURRENT preview stays in place.
        bad = (preflight or _unity_viewer_gate)(repo_root, ident, command, preview_dir)
        if bad and bad.get("status") != "PREFLIGHT_SKIPPED":
            why = f"the Unity viewer was NOT opened: {bad.get('status')} {bad.get('message', '')} " + "; ".join(map(str, bad.get("errors") or bad.get("evidence") or []))[:600]
            _append(repo_root, product, {"event": "AVAILABLE", "preview_id": pid_, "opened": False, "error": why, "preflight": bad, "fallback_command": command})
            return {"preview_id": pid_, "state": "AVAILABLE", "opened": False, "command": command, "preflight": bad, "message": why}
    try:
        proc_id = (launcher or _popen)(command)
        if ident["app"] == "UNITY" and unity_log is not None and proc_id and (watch is not None or launcher is None):
            from tools.runtime_probe import unity_run
            stopped = (watch or unity_run.watch_launch)(proc_id, unity_log)
            if stopped:
                raise RuntimeError(f"the Unity viewer was closed: the Editor reported {stopped.get('cause') or stopped.get('status')} right after opening " + "; ".join(stopped.get("errors") or [])[:600])
    except Exception as exc:  # opening is best effort; the stage result is unaffected
        _append(repo_root, product, {"event": "AVAILABLE", "preview_id": pid_, "opened": False,
                                     "error": str(exc), "fallback_command": command})
        return {"preview_id": pid_, "state": "AVAILABLE", "opened": False, "command": command, "error": str(exc),
                "message": fallback_message(ident, command)}
    _append(repo_root, product, {"event": "AVAILABLE", "preview_id": pid_, "opened": True, "pid": proc_id,
                                 "proc_start": proc_start(proc_id)})
    visible_bake = None
    if ident.get("visible_bake_required"):
        visible_bake_evidence = (evidence_waiter or _wait_visible_bake)(
            repo_root, product, pid_, dependencies)
        problems = _visible_bake_problems(visible_bake_evidence, dependencies)
        if problems:
            failed_preview = {"identity": ident, "pid": proc_id,
                              "proc_start": proc_start(proc_id), "preview_id": pid_}
            terminate(failed_preview)
            _append(repo_root, product, {"event": "AVAILABLE", "preview_id": pid_,
                                         "opened": False, "error": "; ".join(problems)})
            return {"preview_id": pid_, "state": "AVAILABLE", "opened": False,
                    "command": command, "message": "; ".join(problems)}
        visible_bake = visible_bake_evidence["visible_bake"]
        _append(repo_root, product, {"event": "VISIBLE_BAKE_VERIFIED", "preview_id": pid_,
                                     "capture_sha256": visible_bake["capture_sha256"]})
    _append(repo_root, product, {"event": "CURRENT", "preview_id": pid_})
    # A DIAGNOSTIC preview never displaces current work, and only supersedes other diagnostics.
    for old in current_previews(repo_root, product, app=ident["app"], lineage=ident["lineage"],
                                include_diagnostic=True):
        same_slot = (old["identity"]["kind"] == "DIAGNOSTIC") == (ident["kind"] == "DIAGNOSTIC")
        if old["preview_id"] != pid_ and same_slot:  # only now does the predecessor go STALE
            _append(repo_root, product, {"event": "STALE", "preview_id": old["preview_id"],
                                         "superseded_by": pid_})
            terminate(old)
            discard_view_copy(repo_root, product, old["preview_id"])
    return {"preview_id": pid_, "state": "CURRENT", "opened": True, "command": command,
            "pid": proc_id, "visible_bake": visible_bake}


def _popen(command):
    if command and command[0] == "startfile":  # no shell: URL characters are never interpreted
        target = command[1]
        if "://" in target and not target.lower().startswith(("https://", "http://")):
            raise PreviewRefused("only http(s) viewer URLs may be opened")
        os.startfile(target)
        return None
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return subprocess.Popen(command, creationflags=flags, close_fds=True).pid


def proc_start(pid):
    """Creation time (FILETIME) of a process: with the pid, its identity. None if gone."""
    if not pid or os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = wintypes.HANDLE
    h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        c, e, k, u = (wintypes.FILETIME() for _ in range(4))
        if not k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)):
            return None
        return (c.dwHighDateTime << 32) | c.dwLowDateTime
    finally:
        k32.CloseHandle(h)


def _image_is(pid, name) -> bool:
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=10).stdout.lower()
        return name in out
    except Exception:
        return False


def _is_blender(pid) -> bool:
    return _image_is(pid, "blender")


_VIEWER_IMAGE = {"BLENDER": "blender", "UNITY": "unity.exe"}


def viewer_identity_ok(preview: dict) -> bool:
    """The recorded pid still names THE viewer we launched: same creation time, and an image of the application the preview is for (Blender or the Unity Editor)."""
    pid, started = preview.get("pid"), preview.get("proc_start")
    image = _VIEWER_IMAGE.get((preview.get("identity") or {}).get("app"), "blender")
    return bool(pid and started and proc_start(pid) == started and _image_is(pid, image))


def terminate(preview: dict, *, grace_seconds: float = 20.0) -> bool:
    """Close a viewer only through its recorded identity. A reused pid is never touched.

    A Blender viewer is a read-only copy and is ended at once.  A Unity viewer is asked to close first (taskkill without /F: the same request as the window's close button) and is forced only if it is still
    there after `grace_seconds`; it holds no unsaved work (a preview changes no asset), but a politely closed Editor leaves its project the way a normal shutdown does."""
    app = (preview.get("identity") or {}).get("app")
    if app not in _VIEWER_IMAGE or not viewer_identity_ok(preview):
        return False
    pid = int(preview["pid"])
    if app == "UNITY":
        import time
        subprocess.run(["taskkill", "/PID", str(pid)], capture_output=True, text=True, timeout=30)
        deadline = time.time() + grace_seconds
        while time.time() < deadline:
            if not _image_is(pid, "unity.exe") or proc_start(pid) != preview.get("proc_start"):
                return True
            time.sleep(1.0)
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, text=True, timeout=30)
        return True
    try:
        os.kill(pid, 15)
    except OSError:
        return False
    return True


def release_blender_for_writer(repo_root, product) -> list[dict]:
    """Capacity-one: no read-only viewer may run beside a Blender writer.

    Closes each still-open Blender viewer through its recorded identity before
    the writer takes the lease. Preview states are unchanged (the preview and
    its evidence stay CURRENT); only `viewer_open` ends. A viewer that cannot
    be verified closed is reported `blocked` so the caller refuses the writer
    rather than racing it.
    """
    out = []
    for r in previews(repo_root, product):
        if r.get("viewer_open") and r.get("identity", {}).get("app") == "BLENDER":
            closed = terminate(r)
            for _ in range(20):
                if not viewer_identity_ok(r):
                    break
                time.sleep(0.25)
            still = viewer_identity_ok(r)
            if not still:
                _append(repo_root, product, {"event": "VIEWER_CLOSED", "preview_id": r["preview_id"],
                                             "by": "writer_start", "via_recorded_identity": closed})
            out.append({"preview_id": r["preview_id"], "closed": not still, "blocked": still})
    return out


def previews(repo_root, product) -> list[dict]:
    """Replay the ledger into one derived record per preview."""
    rows: dict[str, dict] = {}
    for e in events(repo_root, product):
        r = rows.setdefault(e["preview_id"], {"preview_id": e["preview_id"], "events": []})
        r["events"].append(e["event"])
        if e["event"] == "PREPARING":
            r["identity"] = e["identity"]
        elif e["event"] == "AVAILABLE":
            r["pid"] = e.get("pid")
            r["proc_start"] = e.get("proc_start")
            r["opened"] = e.get("opened", False)
            r["viewer_open"] = bool(e.get("opened", False) and e.get("pid"))
            r["last"] = "AVAILABLE"
        elif e["event"] == "VIEWER_CLOSED":
            r["viewer_open"] = False
        elif e["event"] in ("CURRENT", "STALE", "CLOSED"):
            r["last"] = e["event"]
            if e["event"] == "CLOSED":
                r["viewer_open"] = False
                if e.get("disposition"):
                    r["disposition"], r["close_reason"] = e["disposition"], e.get("reason")
        elif e["event"] == "QUEUED":
            r["queued"] = True
    for r in rows.values():
        r["state"] = _derive(r)
    return list(rows.values())


def _derive(r) -> str:
    last = r.get("last", "PREPARING")
    if last in ("CLOSED", "STALE"):
        return last
    # A failed successor never changes this preview. But a CURRENT preview whose OWN
    # candidate bytes no longer match the bound sha256 cannot remain CURRENT.
    if last == "CURRENT" and candidate_drift(r):
        return "CORRUPT"
    return last


def candidate_drift(r) -> bool:
    """True when the bound candidate file's bytes no longer match its bound sha256."""
    ident = r.get("identity")
    if not ident:
        return False
    p = Path(ident["candidate_path"])
    return not p.is_file() or sha256_file(p) != ident["candidate_sha256"]


def current_previews(repo_root, product, *, app=None, lineage=None, include_diagnostic=False) -> list[dict]:
    return [r for r in previews(repo_root, product)
            if r["state"] == "CURRENT" and "identity" in r
            and (include_diagnostic or r["identity"]["kind"] != "DIAGNOSTIC")
            and (app is None or r["identity"]["app"] == app)
            and (lineage is None or r["identity"]["lineage"] == lineage)]


def close(repo_root, product, preview_id, *, disposition=None, reason=None) -> dict:
    """Closing a viewer records CLOSED only. No stage receipt is read or written.  `disposition`/`reason` record WHY (e.g. DIAGNOSTIC_PARTIAL_AUTHORITY)."""
    if preview_id not in {r["preview_id"] for r in previews(repo_root, product)}:
        raise PreviewRefused(f"unknown preview {preview_id}")
    ev = {"event": "CLOSED", "preview_id": preview_id}
    if disposition:
        ev["disposition"], ev["reason"] = disposition, reason
    out = _append(repo_root, product, ev)
    discard_view_copy(repo_root, product, preview_id)
    return out


def note_writer_started(repo_root, product, lineage, stage) -> str:
    """Record a pending operation. Changes NO existing preview's state."""
    key = "op-" + uuid.uuid4().hex[:12]
    _append(repo_root, product, {"event": "WRITER_STARTED", "preview_id": key,
                                 "lineage": lineage, "stage": stage})
    return key


def note_writer_failed(repo_root, product, key, error) -> None:
    """A failed writer never creates or alters a preview; prior CURRENT stays."""
    _append(repo_root, product, {"event": "WRITER_FAILED", "preview_id": key, "error": str(error)[:500]})


def require_production_input(ident_or_record: dict) -> dict:
    """A diagnostic or review-only preview can never feed production."""
    ident = ident_or_record.get("identity", ident_or_record)
    from factory.qa import packet_guard as _PG
    if _PG.read_marker(ident.get("candidate_path") or ""):
        raise PreviewRefused("a REGION_ONLY diagnostic packet cannot be a production input")
    if ident.get("kind") != "PRODUCTION":
        raise PreviewRefused(f"{ident.get('kind')} preview {ident.get('candidate_sha256', '')[:12]} "
                             "cannot be a production input")
    return ident


DOWNSTREAM_STAGES = frozenset({"relay_rig_measure", "relay_rig", "relay_export", "relay_scene_assembly"})


def designate_production(repo_root, product, candidate_sha256, *, by, reason) -> dict:
    """Record that this exact candidate may feed production stages.

    NOT visual approval, promotion, publishing or HUMAN_TEST_READY: those stay
    separate. It only lifts the REVIEW_ONLY/DIAGNOSTIC input refusal for one hash.
    """
    if not (isinstance(candidate_sha256, str) and len(candidate_sha256) == 64 and by and reason):
        raise PreviewRefused("designation needs a sha256, who, and why")
    from factory.avatar import regional_authority as _RA
    partial = _RA.approval_problems(repo_root, product, candidate_sha256)
    if partial:
        raise PreviewRefused("designation refused: " + "; ".join(partial))
    from factory.qa import packet_guard as _PG
    why = _PG.sha_ineligibility(repo_root, product, candidate_sha256)
    if why:
        raise PreviewRefused("designation refused: " + "; ".join(why))
    return _append(repo_root, product, {"event": "DESIGNATED_PRODUCTION", "preview_id": "designation",
                                        "candidate_sha256": candidate_sha256, "by": by, "reason": reason})


def input_hashes(obj) -> set[str]:
    """Every sha256 a job binds, anywhere in its construction source."""
    found = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.endswith("sha256") and isinstance(v, str) and len(v) == 64:
                found.add(v.lower())
            else:
                found |= input_hashes(v)
    elif isinstance(obj, list):
        for v in obj:
            found |= input_hashes(v)
    return found


def require_production_inputs(repo_root, product, hashes, *, where) -> None:
    """Refuse a production stage fed by a DIAGNOSTIC or REVIEW_ONLY preview candidate.

    A hash with no preview record is not judged here; a hash with a preview record
    must have a PRODUCTION preview or a designation for exactly that hash.
    """
    hashes = {h.lower() for h in hashes}
    from factory.qa import packet_guard as _PG
    for h in sorted(hashes):  # a REGION_ONLY packet is refused by hash even if something once designated it
        if _PG.sha_is_region_only(repo_root, product, h):
            raise PreviewRefused(f"{where}: input {h[:12]} is a REGION_ONLY diagnostic packet and can never be a production input")
    designated = {e["candidate_sha256"].lower() for e in events(repo_root, product)
                  if e.get("event") == "DESIGNATED_PRODUCTION"}
    kinds: dict[str, set] = {}
    for r in previews(repo_root, product):
        ident = r.get("identity")
        if ident and ident["candidate_sha256"].lower() in hashes:
            kinds.setdefault(ident["candidate_sha256"].lower(), set()).add(ident["kind"])
    for h, ks in sorted(kinds.items()):
        if "PRODUCTION" not in ks and h not in designated:
            raise PreviewRefused(f"{where}: input {h[:12]} is a {'/'.join(sorted(ks))} preview candidate, "
                                 "not a designated production input")


def verify_unity_match(*, fbx_path, fbx_sha256, prefab_path, imported_fbx_sha256) -> dict:
    """Unity preview binds the exact FBX/prefab and reports matching hashes."""
    for p in (fbx_path, prefab_path):
        if not Path(p).is_file():
            raise PreviewRefused(f"missing Unity asset {p}")
    actual = sha256_file(fbx_path)
    return {"fbx_sha256_expected": fbx_sha256, "fbx_sha256_actual": actual,
            "imported_fbx_sha256": imported_fbx_sha256,
            "matches": actual == fbx_sha256 == imported_fbx_sha256,
            "prefab_sha256": sha256_file(prefab_path)}


def _unity_evidence(repo_root, product, row) -> dict:
    """What a CURRENT Unity preview has PROVED on disk: AFPreview's view receipt (judged by receipt_health) and the review
    window's staged receipt.  A CURRENT row with no receipt is an Editor that launched and proved nothing (2026-11-03)."""
    if row["identity"].get("app") != "UNITY":
        return {}
    d = _ledger(repo_root, product).parent
    out = {"view_receipt": receipt_health(d / (row["preview_id"] + ".view_receipt.json"))}
    rw = d / (row["preview_id"] + ".review_window.json")
    try:
        w = json.loads(rw.read_text(encoding="utf-8"))
        out["review_window"] = {"stage": w.get("stage"), "poses": len(w.get("poses") or []), "toggles": w.get("toggles"), "visemes": w.get("visemes")}
    except (OSError, ValueError):
        out["review_window"] = {"stage": None, "why": "no review-window receipt: the controls are not proven on this preview"}
    return out


def status(repo_root, product) -> dict:
    """Report for `af-avatar preview-status`: current application, candidate, stage."""
    rows = previews(repo_root, product)
    cur = [r for r in rows if r["state"] == "CURRENT" and r["identity"]["kind"] != "DIAGNOSTIC"]
    diag = [r for r in rows if r["state"] == "CURRENT" and r["identity"]["kind"] == "DIAGNOSTIC"]
    return {"product": product,
            "diagnostic_open_not_current_work": [
                {"preview_id": r["preview_id"], "candidate_sha256": r["identity"]["candidate_sha256"],
                 "ruling": (r["identity"].get("ruling") or {}).get("ruling")} for r in diag],
            "live_preview_current": [
                {"preview_id": r["preview_id"], "app": r["identity"]["app"], "kind": r["identity"]["kind"],
                 "stage": r["identity"]["stage"], "operation_id": r["identity"]["operation_id"],
                 "candidate_path": r["identity"]["candidate_path"],
                 "candidate_sha256": r["identity"]["candidate_sha256"],
                 **_unity_evidence(repo_root, product, r)} for r in cur],
            "queued": [r["preview_id"] for r in rows if r.get("queued") and r["state"] == "PREPARING"],
            "stale_rejected_on_screen": stale_rejected_on_screen(repo_root, product),
            "stale": sum(1 for r in rows if r["state"] == "STALE"),
            "corrupt": [{"preview_id": r["preview_id"], "candidate_path": r["identity"]["candidate_path"],
                         "bound_sha256": r["identity"]["candidate_sha256"],
                         "problem": "CANDIDATE BYTES NO LONGER MATCH THE BOUND SHA-256; "
                                    "this preview is not CURRENT"}
                        for r in rows if r["state"] == "CORRUPT"],
            "note": DISCLAIMER}


def after_stage(repo_root, *, stage, staging, app="BLENDER", kind="REVIEW_ONLY",
                product=None, source_path=None, started=None, **kw) -> dict | None:
    """Open/refresh the preview for a finished stage from its receipt, best effort."""
    receipt = Path(staging) / "receipt.json"
    if not receipt.is_file() or (started is not None and receipt.stat().st_mtime < started):
        return None  # a receipt this run did not write is never a fresh result
    r = json.loads(receipt.read_text("utf-8"))
    cand = Path(staging) / r["candidate"]["path"]
    if app == "BLENDER" and cand.suffix.lower() != ".blend":
        return None  # Blender previews are for .blend candidates only
    src = Path(source_path or cand)
    ident = identity(product=product or r.get("product") or r["lineage_id"].split("-v")[0],
                     lineage=r["lineage_id"], app=app, kind=kind, candidate_path=cand,
                     candidate_sha256=r["candidate"]["sha256"], source_path=src,
                     source_sha256=sha256_file(src), stage=stage, operation_id=r["operation_id"],
                     app_project_path=str(repo_root), region=kw.pop("region", None))
    return publish(repo_root, ident, **kw)
