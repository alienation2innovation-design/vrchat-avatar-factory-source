"""Facial runtime capability: what a manifest REQUESTS, what is CONFIGURED, and what is VERIFIED -- three different statements.

Measured 2026-09-30 on lord-z-arm-v4-normalmap: `descriptor.lip_sync.mode = "Default"` is reported by the assembly as
`configured: true` (the enum was applied) while the prefab carries no viseme renderer and no shape list, and
`eye_look.enabled = false` shipped an avatar whose eyes never track. Both reached a headset with every report green, because
nothing compared the face the avatar was MEANT to have with the face it was built with.

This module is the host-side half of that comparison. It reads the manifest's descriptor block only, never Unity, and it
never says "works": a declaration can be `declared`, `not_configured`, `disabled` or `invalid`, and `verified` is False
until a live inspection of the original renderers is recorded elsewhere. Nothing here requires an avatar to have a face
feature: `problems()` judges a declaration against ITSELF, `omissions()` judges it against an explicit REQUEST.
"""
from __future__ import annotations

from typing import Any

#: the SDK's 15 viseme SLOTS in order (the built-in `Viseme` parameter value 0..14). The SDK's contract is the slot order, not a
#: naming convention: a manifest may map ANY valid shape names onto the slots. (Lord Z's own names are pinned in its test fixture.)
#: Companion meshes may lack slots 0 (sil) and 1 (PP); slots 2..14 are the 13 active visemes.
COMPANION_OPTIONAL_SLOTS = (0, 1)
VISEME_LABELS = ("sil", "PP", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "RR", "aa", "E", "ih", "oh", "ou")

UNVERIFIED = "UNVERIFIED: no live inspection of the original renderers is recorded by this report"


def _lip(descriptor: dict | None) -> dict:
    lip = (descriptor or {}).get("lip_sync")
    return lip if isinstance(lip, dict) else {}


def _eye(descriptor: dict | None) -> dict:
    eye = (descriptor or {}).get("eye_look")
    return eye if isinstance(eye, dict) else {}


def lip_sync_problems(descriptor: dict | None) -> list[str]:
    """Internal-consistency problems of a lip-sync declaration. `Default` / absent is consistent (and not functional)."""
    lip = _lip(descriptor)
    mode = lip.get("mode")
    out: list[str] = []
    companions = lip.get("companion_meshes")
    if mode != "VisemeBlendShape":
        if companions or lip.get("companion_controller"):
            out.append("lip_sync companions are declared but mode is %r; companions follow the VisemeBlendShape mapping" % mode)
        return out
    if not lip.get("mesh"):
        out.append("VisemeBlendShape needs lip_sync.mesh")
    shapes = lip.get("viseme_blend_shapes")
    if not isinstance(shapes, list) or len(shapes) != 15:
        out.append("VisemeBlendShape needs exactly 15 viseme_blend_shapes")
    elif any(not isinstance(x, str) or not x.strip() for x in shapes) or len(set(shapes)) != 15:
        out.append("viseme_blend_shapes must be 15 distinct non-empty shape names, one per SDK viseme slot (sil PP FF TH DD kk CH SS nn RR aa E ih oh ou)")
    if companions is not None:
        if not isinstance(companions, list) or not companions or len(set(companions)) != len(companions):
            out.append("companion_meshes must be a non-empty list of distinct mesh names")
        elif lip.get("mesh") in companions:
            out.append("companion_meshes must not repeat the lip_sync mesh (the descriptor already drives it)")
        if not lip.get("companion_controller"):
            out.append("companion_meshes need companion_controller (the FX controller asset path)")
    elif lip.get("companion_controller"):
        out.append("companion_controller is declared without companion_meshes")
    return out


def eye_look_problems(descriptor: dict | None) -> list[str]:
    """Internal-consistency problems of an eye-look declaration. Absent / disabled is consistent (and not functional)."""
    eye = _eye(descriptor)
    if eye.get("enabled") is not True:
        return []
    out: list[str] = []
    for key in ("left_eye_bone", "right_eye_bone"):
        if not eye.get(key):
            out.append("eye_look enabled needs %s" % key)
    limits = eye.get("limits")
    if not isinstance(limits, dict) or any(not isinstance(limits.get(k), (int, float)) or limits.get(k) <= 0
                                           for k in ("up", "down", "inner", "outer")):
        out.append("eye_look enabled needs positive limits up/down/inner/outer (degrees)")
    if eye.get("eyelid_type") == "Blendshapes":
        for key in ("eyelids_mesh", "blink_blend_shape", "looking_up_blend_shape", "looking_down_blend_shape"):
            if not eye.get(key):
                out.append("eyelid_type Blendshapes needs %s" % key)
    return out


def problems(descriptor: dict | None) -> list[str]:
    return lip_sync_problems(descriptor) + eye_look_problems(descriptor)


def lip_sync_functional(descriptor: dict | None) -> bool:
    """True only for a declaration that, once assembled, binds a renderer and 15 shapes. `Default` is NOT functional."""
    return _lip(descriptor).get("mode") == "VisemeBlendShape" and not lip_sync_problems(descriptor)


def eye_look_functional(descriptor: dict | None) -> bool:
    return _eye(descriptor).get("enabled") is True and not eye_look_problems(descriptor)


def omissions(descriptor: dict | None, *, lip_sync: bool, eye_look: bool) -> list[str]:
    """What an EXPLICIT request asked for and the declaration does not deliver. Never called for an avatar that did not ask."""
    out: list[str] = []
    if lip_sync:
        if not lip_sync_functional(descriptor):
            out.append("lip sync was requested but the descriptor declares mode %r (%s)" % (
                _lip(descriptor).get("mode"), "; ".join(lip_sync_problems(descriptor)) or "Default binds no viseme renderer"))
    if eye_look:
        if not eye_look_functional(descriptor):
            out.append("automatic Eye Look was requested but eye_look.enabled is %r%s" % (
                _eye(descriptor).get("enabled"), (" (" + "; ".join(eye_look_problems(descriptor)) + ")") if eye_look_problems(descriptor) else ""))
    return out


def declared_capability(descriptor: dict | None) -> dict[str, Any]:
    """The manifest's declaration, as three separate fields per feature. `verified` is always False here."""
    lip, eye = _lip(descriptor), _eye(descriptor)
    lip_problems, eye_problems = lip_sync_problems(descriptor), eye_look_problems(descriptor)
    lip_status = ("invalid" if lip_problems else "declared" if lip.get("mode") == "VisemeBlendShape" else "not_configured")
    eye_status = ("invalid" if eye_problems else "declared" if eye.get("enabled") is True else "disabled")
    return {
        "lip_sync": {
            "requested_mode": lip.get("mode"), "enabled": lip.get("mode") == "VisemeBlendShape",
            "configured": lip_status == "declared", "status": lip_status, "problems": lip_problems,
            "viseme_count": len(lip.get("viseme_blend_shapes") or []),
            "companion_meshes": list(lip.get("companion_meshes") or []),
            "verified": False, "verification": UNVERIFIED,
        },
        "eye_look": {
            "enabled": eye.get("enabled") is True, "configured": eye_status == "declared", "status": eye_status,
            "problems": eye_problems, "verified": False, "verification": UNVERIFIED,
        },
    }


def assembled_capability(report: dict | None) -> dict[str, Any]:
    """The same three fields read from an assembly report's `descriptor` facts.

    `configured: true` for lip sync is what the bridge has always written when it applied ANY enum, Default included, so it
    is not read as function here: lip sync is `functional` only when the mode is VisemeBlendShape with 15 bound visemes.
    Historic reports (no face_fx facts) stay readable; the missing fact is reported as `unknown`, never as success.
    """
    facts = ((report or {}).get("descriptor") or {})
    lip, eye = facts.get("lip_sync") or {}, facts.get("eye_look") or {}
    mode = lip.get("mode")
    functional = mode == "VisemeBlendShape" and lip.get("configured") is True and lip.get("viseme_count") == 15
    fx = (report or {}).get("face_fx")
    # `enabled` alone is a request, not evidence: positive facts (both bones, limits, a configured eyelid mapping) are required,
    # and a report that lacks them is "unknown", never configured.
    eye_positive = (eye.get("enabled") is True and bool(eye.get("left_eye_bone")) and bool(eye.get("right_eye_bone"))
                    and isinstance(eye.get("limits"), dict) and (eye.get("eyelids") or {}).get("configured") is True
                    and eye.get("configured") is not False)
    return {
        "lip_sync": {
            "mode": mode, "enabled": mode == "VisemeBlendShape", "configured": lip.get("configured") is True,
            "functional_binding": functional, "viseme_count": lip.get("viseme_count", 0),
            "companion_fx": ("not_declared" if not fx or not fx.get("declared") else
                             "built" if fx.get("fx_layer_set") else "declared_not_built"),
            "verified": False, "verification": UNVERIFIED,
        },
        "eye_look": {
            "enabled": eye.get("enabled") is True, "configured": eye_positive,
            "status": "disabled" if eye.get("enabled") is not True else "configured" if eye_positive else "unknown",
            "verified": False, "verification": UNVERIFIED,
        },
    }


def assembled_problems(descriptor: dict | None, report: dict | None, only=("lip_sync", "eye_look")) -> list[str]:
    """Compare what the manifest DECLARES with what an assembly report says the bridge BUILT. Empty = the report supports the declaration.

    Only declared features are judged (an avatar with no face request has nothing to fail here). A fact the report does not
    carry is a problem, never a pass: a historic report that predates `face_fx` cannot support a companion declaration.
    """
    out: list[str] = []
    facts = ((report or {}).get("descriptor") or {})
    lip, eye = _lip(descriptor), _eye(descriptor)
    if "lip_sync" in only and lip_sync_functional(descriptor):
        got = facts.get("lip_sync") or {}
        if got.get("mode") != "VisemeBlendShape" or got.get("configured") is not True:
            out.append("report: lip_sync is %r configured=%r, declared VisemeBlendShape" % (got.get("mode"), got.get("configured")))
        if got.get("viseme_count") != 15:
            out.append("report: %r visemes bound, declared 15" % (got.get("viseme_count"),))
        rows = got.get("visemes") or []
        if [r.get("viseme") for r in rows] != list(lip.get("viseme_blend_shapes") or []):
            out.append("report: viseme mapping is not the declared one in the declared order")
        elif any(not isinstance(r.get("blend_shape_index"), int) or r["blend_shape_index"] < 0 for r in rows):
            out.append("report: a viseme maps to a blend-shape index < 0 (shape missing from %s)" % lip.get("mesh"))
        if got.get("mesh") != lip.get("mesh"):
            out.append("report: viseme renderer is %r, declared %r" % (got.get("mesh"), lip.get("mesh")))
        if got.get("functional_binding") is False:
            out.append("report: the bridge itself says the lip-sync binding is not functional")
        companions = lip.get("companion_meshes")
        fx = (report or {}).get("face_fx")
        if companions:
            if not isinstance(fx, dict) or fx.get("declared") is not True:
                out.append("report: companion_meshes declared but the report carries no face_fx facts (old bridge or not built)")
            else:
                if fx.get("fx_layer_set") is not True:
                    out.append("report: face_fx.fx_layer_set is not true: the FX layer was not pointed at the face controller")
                if fx.get("controller") != lip.get("companion_controller"):
                    out.append("report: face_fx.controller %r is not the declared %r" % (fx.get("controller"), lip.get("companion_controller")))
                states = fx.get("states") or []
                if [s.get("shape") for s in states] != list(lip.get("viseme_blend_shapes") or []) or \
                        [s.get("viseme_value") for s in states] != list(range(15)):
                    out.append("report: face_fx states are not the 15 declared visemes in Viseme-parameter order 0..14")
                if fx.get("viseme_parameter") != "Viseme" or fx.get("voice_parameter") is not None:
                    out.append("report: face_fx must use the SDK's Viseme int parameter alone (no Voice scaling is established)")
                built = {c.get("mesh"): c for c in (fx.get("companions") or [])}
                if sorted(built) != sorted(companions):
                    out.append("report: companions built %s, declared %s" % (sorted(built), sorted(companions)))
                for name, row in built.items():
                    vis = row.get("visemes") or []
                    if [v.get("viseme") for v in vis] != list(lip.get("viseme_blend_shapes") or []):
                        out.append("report: companion %s viseme mapping is not the declared one" % name)
                    elif any(not isinstance(v.get("blend_shape_index"), int) or (v["blend_shape_index"] < 0 and i not in COMPANION_OPTIONAL_SLOTS)
                             for i, v in enumerate(vis)):
                        out.append("report: companion %s lacks an ACTIVE viseme shape (slots 2..14 are required; only sil/PP may be absent)" % name)
    if "eye_look" in only and eye_look_functional(descriptor):
        got = facts.get("eye_look") or {}
        if got.get("enabled") is not True or got.get("configured") is False:
            out.append("report: eye_look enabled=%r configured=%r, declared enabled" % (got.get("enabled"), got.get("configured")))
        if (got.get("left_eye_bone"), got.get("right_eye_bone")) != (eye.get("left_eye_bone"), eye.get("right_eye_bone")):
            out.append("report: eye bones %r/%r, declared %r/%r" % (got.get("left_eye_bone"), got.get("right_eye_bone"),
                                                                     eye.get("left_eye_bone"), eye.get("right_eye_bone")))
        if got.get("limits") != {k: float(eye["limits"][k]) for k in ("up", "down", "inner", "outer")} and got.get("limits") != eye.get("limits"):
            out.append("report: eye limits %r are not the declared %r" % (got.get("limits"), eye.get("limits")))
        if eye.get("eyelid_type") == "Blendshapes":
            lids = got.get("eyelids") or {}
            if lids.get("configured") is not True:
                out.append("report: eyelid blend shapes (Blink/LookUp/LookDown) are not configured")
            elif any(not isinstance(b.get("index"), int) or b["index"] < 0 for b in lids.get("blend_shapes") or []) or len(lids.get("blend_shapes") or []) != 3:
                out.append("report: an eyelid blend shape is missing from %s" % eye.get("eyelids_mesh"))
    return out


def built_evidence_problems(descriptor: dict | None, descriptor_validation: dict | None, only=("lip_sync", "eye_look")) -> list[str]:
    """Judge the ASSEMBLED prefab's own read-back (the test report's `descriptor_validation`, written by Test.cs) against the declaration.

    Only declared features are judged. Evidence the report does not carry (a stale report from an older bridge, or none) is a
    problem, never a pass. This reads the prefab's descriptor, not the manifest, so a manifest that says VisemeBlendShape over a
    prefab that was built with Default fails here.
    """
    dv = descriptor_validation if isinstance(descriptor_validation, dict) else {}
    lip, eye = _lip(descriptor), _eye(descriptor)
    out: list[str] = []
    def ints(key):
        v = dv.get(key)
        return v if isinstance(v, list) and all(isinstance(i, int) and not isinstance(i, bool) for i in v) else None

    if "lip_sync" in only and lip_sync_functional(descriptor):
        if dv.get("lip_sync") != "VisemeBlendShape":
            out.append("assembled prefab lip_sync is %r, declared VisemeBlendShape" % (dv.get("lip_sync"),))
        if dv.get("visemes") != 15:
            out.append("assembled prefab binds %r viseme shapes, declared 15" % (dv.get("visemes"),))
        if dv.get("viseme_renderer") != lip.get("mesh"):
            out.append("assembled prefab viseme renderer is %r, declared %r (missing or stale test evidence)" % (dv.get("viseme_renderer"), lip.get("mesh")))
        if dv.get("viseme_names") != list(lip.get("viseme_blend_shapes") or []):
            out.append("assembled prefab viseme names %r are not the declared 15 in slot order (missing or stale test evidence)" % (dv.get("viseme_names"),))
        idx = ints("viseme_indices")
        if idx is None or len(idx) != 15 or any(i < 0 for i in idx) or len(set(idx)) != 15:
            out.append("assembled prefab viseme indices %r are not 15 distinct valid blend-shape indices on the viseme renderer" % (dv.get("viseme_indices"),))
        companions = lip.get("companion_meshes")
        if companions:
            if dv.get("fx_layer_enabled") is not True or dv.get("fx_layer_default") is not False:
                out.append("assembled prefab FX layer is not an enabled, non-default custom layer (enabled=%r default=%r)" % (dv.get("fx_layer_enabled"), dv.get("fx_layer_default")))
            if dv.get("fx_controller") != lip.get("companion_controller"):
                out.append("assembled prefab FX controller is %r, declared %r" % (dv.get("fx_controller"), lip.get("companion_controller")))
            if dv.get("fx_viseme_parameter") is not True:
                out.append("assembled prefab FX controller has no int Viseme parameter")
            if dv.get("fx_face_layer") is not True:
                out.append("assembled prefab FX controller has no face layer with exactly one Viseme == 0..14 transition each")
            if sorted(dv.get("fx_companion_meshes") or []) != sorted(companions):
                out.append("assembled prefab FX clips drive %r, declared companions %r" % (dv.get("fx_companion_meshes"), sorted(companions)))
    if "eye_look" in only and eye_look_functional(descriptor):
        if dv.get("eye_look") is not True:
            out.append("assembled prefab Eye Look is %r, declared enabled" % (dv.get("eye_look"),))
        if dv.get("eye_bones_bound") is not True:
            out.append("assembled prefab eye bones are not bound (eye_bones_bound=%r)" % (dv.get("eye_bones_bound"),))
        if (dv.get("eye_left"), dv.get("eye_right")) != (eye.get("left_eye_bone"), eye.get("right_eye_bone")) or dv.get("eye_bones_distinct") is not True:
            out.append("assembled prefab eye targets %r/%r are not the declared distinct bones %r/%r" % (
                dv.get("eye_left"), dv.get("eye_right"), eye.get("left_eye_bone"), eye.get("right_eye_bone")))
        if eye.get("eyelid_type") == "Blendshapes":
            lids = ints("eyelid_indices")
            if dv.get("eyelids_bound") is not True or dv.get("eyelid_type") != "Blendshapes" or dv.get("eyelid_indices_valid") is not True:
                out.append("assembled prefab eyelid blend shapes are not bound (eyelids_bound=%r, valid=%r)" % (dv.get("eyelids_bound"), dv.get("eyelid_indices_valid")))
            if lids is None or len(lids) != 3 or any(i < 0 for i in lids) or len(set(lids)) != 3:
                out.append("assembled prefab eyelid indices %r are not 3 distinct valid indices (Blink, LookUp, LookDown)" % (dv.get("eyelid_indices"),))
            if dv.get("eyelid_renderer") != eye.get("eyelids_mesh"):
                out.append("assembled prefab eyelid renderer is %r, declared %r" % (dv.get("eyelid_renderer"), eye.get("eyelids_mesh")))
    return out


def main(argv: list[str] | None = None) -> int:
    """`python -m factory.avatar.facial <manifest.json> [--report assemble-report.json]`: declared capability, and (with a report) built-vs-declared.

    Exit 0 = nothing contradicts the declaration. It NEVER means "works": verified stays false.
    """
    import argparse
    import json
    import sys
    ap = argparse.ArgumentParser(description=(main.__doc__ or "").splitlines()[0])
    ap.add_argument("manifest")
    ap.add_argument("--report", default=None)
    ap.add_argument("--require-lip-sync", action="store_true")
    ap.add_argument("--require-eye-look", action="store_true")
    a = ap.parse_args(argv)
    manifest = json.loads(open(a.manifest, encoding="utf-8").read())
    descriptor = manifest.get("descriptor")
    out: dict[str, Any] = {"avatar": (manifest.get("avatar") or {}).get("id"), "declared": declared_capability(descriptor)}
    bad = problems(descriptor) + omissions(descriptor, lip_sync=a.require_lip_sync, eye_look=a.require_eye_look)
    if a.report:
        report = json.loads(open(a.report, encoding="utf-8").read())
        out["assembled"] = assembled_capability(report)
        bad += assembled_problems(descriptor, report)
    out["problems"] = bad
    out["verified"] = False
    print(json.dumps(out, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
