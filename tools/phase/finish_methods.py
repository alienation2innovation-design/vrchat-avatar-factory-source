"""Executable entry points of the finish-route repair methods (contracts/pipeline/repair-methods.json `implemented`).  Each function is importable WITHOUT Blender (the writers are Blender scripts; these launch them through the capacity-one lock
`factory.avatar.blender_lock.run_registered`, so the writer gate, the post-run invariants check and the Blender queue all apply) and returns {returncode, report_path, report}.  A method is only listed as implemented when it resolves to one of these functions, its writer script exists
and the writer is registered in contracts/pipeline/writer-gate.json."""
from __future__ import annotations

import json
import hashlib
import subprocess
from pathlib import Path
from factory.blender_locator import locate_blender

REPO = Path(__file__).resolve().parents[2]


def run_writer(script, spec, label, *, repo_root=None):
    """Run one registered Blender writer (`script` relative to the repo, e.g. tools/phase/yoke_author.py) with `spec` (a dict, written beside its report) and return its result."""
    from factory.avatar import blender_lock as BL
    from tools.phase import writer_invariants as WI
    root = Path(repo_root or REPO)
    script_path = root / script
    if not script_path.is_file():
        raise FileNotFoundError("the writer script %s does not exist: the method is not executable" % script)
    spec = dict(spec)
    # Resolve paths before giving them to Blender; its cwd is not the repo.
    for key in ("blend", "report", "out_blend", "atlas", "normal", "out_atlas", "out_normal"):
        if spec.get(key):
            p = Path(spec[key])
            spec[key] = str((p if p.is_absolute() else root / p).resolve())
    source = Path(spec["blend"])
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    outputs = [Path(spec[k]) for k in ("report", "out_blend", "out_atlas", "out_normal") if spec.get(k)]
    if not any(spec.get(k) for k in ("out_blend", "out_atlas", "out_normal")):
        raise ValueError("a finish repair must declare a new output (out_blend, or out_atlas/out_normal for a texture-only writer)")
    if len(set(outputs)) != len(outputs) or source in outputs:
        raise ValueError("repair input and outputs must be distinct")
    for p in outputs:
        if p.exists():
            raise ValueError("repair output already exists: %s; choose a new output, never reuse evidence" % p)
    spec_path = Path(spec["report"]).with_suffix(".spec.json")
    if spec_path in outputs or spec_path == source:
        raise ValueError("spec path collides with an input or output")
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also refuses two dispatchers targeting the same job.
    with spec_path.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(spec, fh, indent=1)
    blender = locate_blender(root / "config/factory.toml")
    cmd = [str(blender.exe), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script_path), "--", str(spec_path)]
    post_failure = None
    try:
        r = BL.run_registered(cmd, label, repo_root=root, wait=True, capture_output=True, text=True, cwd=root)
    except WI.InvariantRefused as exc:
        # This exception is raised after the process ran, unlike a plan/authority
        # refusal. It consumes an attempted method and must trigger reassessment.
        post_failure = str(exc)
        r = subprocess.CompletedProcess(cmd, 1, "", post_failure)
    rep = Path(spec["report"])
    problems = []
    if post_failure:
        problems.append(post_failure)
    if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != before:
        problems.append("repair changed its input candidate")
    missing = [str(p) for p in outputs if not p.is_file() or p.stat().st_size == 0]
    if missing:
        problems.append("missing new outputs: %s" % missing)
    report = None
    if rep.is_file():
        try:
            report = json.loads(rep.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            problems.append("invalid report: %s" % exc)
    if not isinstance(report, dict) or not isinstance(report.get("invariants"), dict) or report["invariants"].get("ok") is not True:
        problems.append("writer has no passing invariant report")
    return {"returncode": r.returncode or (1 if problems else 0), "problems": problems,
            "report_binding": "HOST_OBSERVED_FRESH_UNATTESTED", "verification": "NOT_ESTABLISHED",
            "input_sha256": before, "report_path": str(rep), "report": report,
            "outputs": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in outputs if p.is_file()],
            "stdout_tail": (r.stdout or "")[-600:], "stderr_tail": (r.stderr or "")[-600:]}


def writer_script(function_name):
    """The registered writer script a method function of this module launches (the one `run_writer("tools/phase/...")` call in its body), or None when it cannot be read.
    Used before launch to look the writer up in contracts/pipeline/writer-gate.json; nothing is executed."""
    import inspect
    import re
    fn = globals().get(function_name)
    if not callable(fn) or function_name.startswith("_") or function_name in ("run_writer", "writer_script"):
        return None
    try:
        found = set(re.findall(r"run_writer\(\s*[\"']([^\"']+)[\"']", inspect.getsource(fn)))
    except (OSError, TypeError):
        return None
    return found.pop() if len(found) == 1 else None


def _require(spec, *keys):
    missing = [key for key in keys if key not in spec or spec[key] is None or spec[key] == ""]
    if missing:
        raise ValueError("prepared repair must explicitly declare %s; no avatar-specific defaults" % ", ".join(missing))


def rigid_refit(spec, label="rigid-refit", *, repo_root=None):
    """Rigid refit of an accessory inside the garment mesh (an ear hoop) to its anchor on the current body (tools/phase/rigid_refit_author.py, topology_preserving profile)."""
    _require(spec, "body", "garment", "items")
    return run_writer("tools/phase/rigid_refit_author.py", spec, label, repo_root=repo_root)


def profile_redistribute(spec, label="profile-redistribute", *, repo_root=None):
    """Redistribute a garment leg's radial profile per height band toward a declared target line (tools/phase/garment_profile_author.py, topology_preserving)."""
    _require(spec, "body", "garment", "material", "legs", "target")
    return run_writer("tools/phase/garment_profile_author.py", spec, label, repo_root=repo_root)


def ring_conform(spec, label="ring-conform", *, repo_root=None):
    """Conform an existing band (a wrist cuff) to the limb's cross-section per sector at a declared clearance (tools/phase/rigid_refit_author.py target kind ring_conform, topology_preserving)."""
    _require(spec, "body", "garment", "items")
    return run_writer("tools/phase/rigid_refit_author.py", spec, label, repo_root=repo_root)


def yoke_rebuild(spec, label="yoke-rebuild", *, repo_root=None):
    """Rebuild a garment's neck collar as a rigid rolled-rim yoke (tools/phase/yoke_author.py, reconstruction profile)."""
    _require(spec, "body", "garment", "centre_world", "neck_origin")
    return run_writer("tools/phase/yoke_author.py", spec, label, repo_root=repo_root)


def hem_weave(spec, label="hem-weave", *, repo_root=None):
    """Re-cut a garment's tail opening and weave a finished hem into the cut boundary (tools/phase/tail_hem_weave.py, reconstruction profile)."""
    _require(spec, "body", "garment", "loop_hint_world")
    return run_writer("tools/phase/tail_hem_weave.py", spec, label, repo_root=repo_root)


def lid_texel_fill(spec, label="lid-texel-fill", *, repo_root=None):
    """Give the closed-lid sheet and the ring around each eye a skin patch instead of a flat swatch texel (tools/phase/lid_sheet_texel.py, topology-preserving profile with a texture patch)."""
    _require(spec, "object", "atlas", "out_atlas", "donor_window_uv", "patch_origin_uv")
    return run_writer("tools/phase/lid_sheet_texel.py", spec, label, repo_root=repo_root)


def lid_rim_flush(spec, label="lid-rim-flush", *, repo_root=None):
    """Seat the rim of a closed-lid sheet flush on the skin it closes over, in the named Blink keys only (tools/phase/lid_rim_flush.py, topology-preserving profile)."""
    _require(spec, "object", "keys")
    return run_writer("tools/phase/lid_rim_flush.py", spec, label, repo_root=repo_root)


def albedo_despeckle(spec, label="albedo-despeckle", *, repo_root=None):
    """Replace speckle texels inside a declared mesh region's UV footprint with a smooth estimate of the same island's colour (tools/phase/albedo_despeckle.py, texture-only profile)."""
    _require(spec, "object", "atlas", "out_atlas", "centre_world", "radius_m")
    return run_writer("tools/phase/albedo_despeckle.py", spec, label, repo_root=repo_root)


def tongue_present(spec, label="tongue-present", *, repo_root=None):
    """Bring a tongue into view in the open visemes without touching a tooth (tools/phase/tongue_present.py, topology-preserving profile; signed clearance to the crowns in every key)."""
    _require(spec, "object", "tongue", "lower_teeth", "upper_teeth")
    return run_writer("tools/phase/tongue_present.py", spec, label, repo_root=repo_root)


def key_spike_smooth(spec, label="key-spike-smooth", *, repo_root=None):
    """Remove saw-tooth spikes in a declared vertex range, in the named keys or (basis_mode) in the Basis and every key (tools/phase/key_spike_smooth.py, topology-preserving profile)."""
    _require(spec, "object", "region")
    if not spec.get("basis_mode"):
        _require(spec, "keys")
    return run_writer("tools/phase/key_spike_smooth.py", spec, label, repo_root=repo_root)


def weight_confine(spec, label="weight-confine", *, repo_root=None):
    """Confine named bone groups' skin weights to within a radius of their bones (smoothstep fall-off) and give the removed weight to a receiver bone (tools/phase/skin_weight_confine.py, topology_preserving; nothing moves at rest)."""
    _require(spec, "body", "armature", "groups", "receiver")
    return run_writer("tools/phase/skin_weight_confine.py", spec, label, repo_root=repo_root)


def weight_rows(spec, label="weight-rows", *, repo_root=None):
    """Write the DECLARED skin-weight rows of named vertices and nothing else (tools/phase/skin_weight_rows.py, topology_preserving; nothing moves at rest).  The job carries the exact rows and a
    mutable_scope naming the same vertices; the preservation gate recomputes what changed."""
    _require(spec, "body", "armature", "rows", "mutable_scope")
    return run_writer("tools/phase/skin_weight_rows.py", spec, label, repo_root=repo_root)


def weight_smooth(spec, label="weight-smooth", *, repo_root=None):
    """Smooth the skin weights of the garment piece nearest a point, inside a radius, so neighbouring vertices follow the same bones (tools/phase/garment_weight_smooth.py; rest pose, keys and body bit-identical)."""
    _require(spec, "garment", "body", "centre_world", "radius_m")
    return run_writer("tools/phase/garment_weight_smooth.py", spec, label, repo_root=repo_root)


def cavity_hub_relocate(spec, label="cavity-hub-relocate", *, repo_root=None):
    """Relocate the hub vertex of a fan-shaped cavity behind the centroid of its own neighbour ring in the Basis and every key (tools/phase/cavity_hub_relocate.py, topology-preserving profile; refuses if the fan would fold)."""
    _require(spec, "object", "hub")
    return run_writer("tools/phase/cavity_hub_relocate.py", spec, label, repo_root=repo_root)


def tongue_reshape(spec, label="tongue-reshape", *, repo_root=None):
    """Slim and taper a tongue vertex range in the Basis (shrink-only), every key's displacement carried unchanged (tools/phase/tongue_reshape.py, topology-preserving profile)."""
    _require(spec, "object", "tongue")
    return run_writer("tools/phase/tongue_reshape.py", spec, label, repo_root=repo_root)


def teeth_strip_tuck(spec, label="teeth-strip-tuck", *, repo_root=None):
    """Compress the teeth strips' overhang past the lip ring's corners in the Basis, keys carried unchanged (tools/phase/teeth_strip_tuck.py, topology-preserving profile)."""
    _require(spec, "object", "strips", "ring")
    return run_writer("tools/phase/teeth_strip_tuck.py", spec, label, repo_root=repo_root)


def lip_corner_seal(spec, label="lip-corner-seal", *, repo_root=None):
    """Conform the mouth-corner band's key deltas to the lip ring and close an over-open closed-viseme slit (tools/phase/lip_corner_seal.py, topology-preserving profile; refuses unless the corner gaps return to rest and the slit meets its target)."""
    _require(spec, "object", "ring")
    return run_writer("tools/phase/lip_corner_seal.py", spec, label, repo_root=repo_root)


def key_delta_apply(spec, label="key-delta-apply", *, repo_root=None):
    """Add fitted rest-space deltas (corrective_fit) to a garment's EXISTING corrective keys, only where each key already moves the vertex (tools/phase/key_delta_apply.py, topology-preserving profile; refuses when nothing changes)."""
    _require(spec, "object", "fit")
    return run_writer("tools/phase/key_delta_apply.py", spec, label, repo_root=repo_root)


def corrective_key_author(spec, label="corrective-key-author", *, repo_root=None):
    """CREATE new corrective shape keys from a corrective fit, scoped to one declared toggle piece (tools/phase/corrective_key_author.py, key_addition profile; Basis/rest appearance untouched by construction; refuses a no-op or an out-of-piece row)."""
    _require(spec, "object", "fit", "bindings", "piece", "new_keys")
    return run_writer("tools/phase/corrective_key_author.py", spec, label, repo_root=repo_root)


def face_winding_flip(spec, label="face-winding-flip", *, repo_root=None):
    """Flip the winding of explicitly listed inverted-normal faces; everything else bit-identical (tools/phase/face_winding_flip.py, topology-preserving profile)."""
    _require(spec, "object", "faces")
    return run_writer("tools/phase/face_winding_flip.py", spec, label, repo_root=repo_root)


def uv_swatch_patch(spec, label="uv-swatch-patch", *, repo_root=None):
    """Re-map declared degenerate-UV faces off a shared swatch texel: window mode (existing quiet texels, no atlas writes) or dual-verified empty patch mode (tools/phase/uv_swatch_patch.py, topology-preserving profile)."""
    _require(spec, "object", "faces")
    if spec.get("target_window_uv") is None:
        _require(spec, "atlas", "out_atlas", "patch_origin_uv", "tone_rgb")
    return run_writer("tools/phase/uv_swatch_patch.py", spec, label, repo_root=repo_root)


def cavity_curtain(spec, label="cavity-curtain", *, repo_root=None):
    """Add static dark curtain panels inside the mouth cavity to backstop sight-lines escaping through the torn lip-band shard gaps (tools/phase/cavity_curtain.py, reconstruction profile: pure addition with per-key clearance and an escape-ray recount; refuses on any violation)."""
    _require(spec, "object", "panels")
    return run_writer("tools/phase/cavity_curtain.py", spec, label, repo_root=repo_root)


def cavity_curtain_rebind(spec, label="cavity-curtain-rebind", *, repo_root=None):
    """Rebind the existing static mouth-curtain panels to the mouth's own deformation (anchored per-key, openness-scaled, collapsed when closed; tools/phase/cavity_curtain_rebind.py, region_rekey profile; the curtain_visibility_check renders are the mandated screen)."""
    _require(spec, "object", "panel_vertices")
    return run_writer("tools/phase/cavity_curtain_rebind.py", spec, label, repo_root=repo_root)


def lip_ring_smooth(spec, label="lip-ring-smooth", *, repo_root=None):
    """Smooth a lip ring's per-key displacement along the ring (and its first lip neighbours) so an open-mouth key no longer zig-zags against the teeth (tools/phase/lip_ring_smooth.py, topology-preserving profile; refuses unless the zig-zag fell to the limit)."""
    _require(spec, "object", "hub")
    return run_writer("tools/phase/lip_ring_smooth.py", spec, label, repo_root=repo_root)


def region_normals_smooth(spec, label="region-normals-smooth", *, repo_root=None):
    """Replace one declared island's (or exact face list's) custom split normals with the computed smooth field (tools/phase/region_normals_smooth.py, topology-preserving profile, normals only; refuses a no-op)."""
    _require(spec, "object")
    if spec.get("island_of") is None:
        _require(spec, "faces")
    return run_writer("tools/phase/region_normals_smooth.py", spec, label, repo_root=repo_root)


def cavity_bag(spec, label="cavity-bag", *, repo_root=None):
    """Replace a fan-shaped cavity with a bag (ring -> elliptical loops -> hub) in the Basis and every key (tools/phase/cavity_bag.py, reconstruction profile plus clearance / containment / facing checks; refuses on any failure)."""
    _require(spec, "object", "hub", "loops", "hub_depth_mm")
    return run_writer("tools/phase/cavity_bag.py", spec, label, repo_root=repo_root)
