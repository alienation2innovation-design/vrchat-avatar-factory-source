"""Publish the read-only live preview of the AUTHORED functional eye (viewer mode eye_author).

Clean textured / clay / wireframe at neutral and every Blink frame, then eye-look at the declared
limits. Diagnostic only: the exact glb + sha256 are bound in the identity and shown in the banner.

    python -m tools.relay_eye_author_preview <eye-author-dir> [--glb NAME] [--only-side left|right]

Before anything is published the GLB's node inventory and REGION_ONLY marker are read (pure python):
  * a whole-face-looking artifact missing an eye, or a partial artifact with no REGION_ONLY marker,
    raises livepreview.PreviewRefused and nothing is published;
  * a REGION_ONLY packet opens as a labelled FOCUSED DIAGNOSTIC / INCOMPLETE ASSEMBLY: tight frame on the
    authored region(s) only, no "Authored face" region, controls only for the sides actually present;
  * a COMPLETE assembly keeps the whole-face views, behind `require_complete_assembly_gate` (see below).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from factory.avatar import livepreview as lp
from factory.avatar import preview_controls
from tools.relay_eye_preview import REPO, SOURCE, SOURCE_SHA, _b, _views

DEFAULT_GLB = "relay-eye-author.glb"


def require_complete_assembly_gate(packet: dict, glb: Path) -> dict:
    """FAIL-CLOSED gate for every COMPLETE (whole-face) preview; returns the live resolution when it opens.

    A whole-face preview needs the candidate's exact bytes to be CURRENTLY either a COMPLETE_ASSEMBLY_REVIEW_REQUIRED candidate (opens only as a labelled REVIEW_ONLY preview; no
    authority) or the VERIFIED_COMPLETE_BASELINE, derived live by `factory.qa.face_records.resolve_baseline` (product, lineage, current bytes, standing rulings, both region
    acceptances, Gary's current verdict, supersession).  Any failure to resolve is a refusal.  A node inventory showing Relay_Body + both eyes never opens it, and neither
    does a registry flag (the resolver does not read one).
    """
    from factory.qa import face_records
    try:
        sha = hashlib.sha256(Path(glb).read_bytes()).hexdigest()
    except OSError as exc:
        raise lp.PreviewRefused(f"complete whole-face preview refused: cannot read {Path(glb).name} to bind its exact bytes ({exc})") from exc
    try:
        res = face_records.resolve_baseline(REPO, "relay", sha)
    except Exception as exc:  # an unresolvable product, a tampered chronicle, a missing contract: all of them refuse
        res = {"state": "NONE", "reviewable": False, "problems": [f"cannot resolve the record: {exc}"]}
    if res["state"] == "VERIFIED_COMPLETE_BASELINE" or (res["state"] == "COMPLETE_ASSEMBLY_REVIEW_REQUIRED" and res.get("reviewable")):
        return res
    raise lp.PreviewRefused(
        f"complete whole-face preview of {Path(glb).name} ({sha[:12]}) refused: these exact bytes are not currently a COMPLETE_ASSEMBLY_REVIEW_REQUIRED candidate or the "
        f"VERIFIED_COMPLETE_BASELINE ({'; '.join(res['problems']) or res['state']}). A node inventory showing Relay_Body + both eyes does not make an artifact a verified "
        "complete face, and no complete-face producer exists yet (factory.qa.operations: complete_face_producer, GAP-3). "
        "Only a REGION_ONLY packet may be previewed, labelled FOCUSED DIAGNOSTIC / INCOMPLETE ASSEMBLY.")


def _inspect(glb: Path) -> tuple[dict, dict]:
    """(classification, inventory) for the artifact, or PreviewRefused if it cannot be read as a GLB."""
    try:
        gltf = preview_controls.read_glb_json(glb)
    except (OSError, ValueError) as exc:
        raise lp.PreviewRefused(f"cannot read the candidate GLB inventory before publishing: {exc}") from exc
    inv = preview_controls.inventory_from_glb_json(gltf)
    marker = preview_controls.read_region_marker(glb, gltf)
    packet = preview_controls.classify_packet(inv["nodes"], marker)
    packet["marker"] = marker
    return packet, inv


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    out = Path(argv[0]).resolve()
    glb = out / (argv[argv.index("--glb") + 1] if "--glb" in argv else DEFAULT_GLB)
    if not glb.is_file():
        raise lp.PreviewRefused(f"candidate GLB not found: {glb}")
    packet, inventory = _inspect(glb)
    if packet["kind"] == "REFUSED":
        raise lp.PreviewRefused("; ".join(packet["problems"]))
    region_only = packet["kind"] == "REGION_ONLY"
    review_state = None
    if not region_only:
        review_state = require_complete_assembly_gate(packet, glb)["state"]
    sha = hashlib.sha256(glb.read_bytes()).hexdigest()
    views = json.loads((out / "eye-author-views.json").read_text("utf-8"))
    sides = views.get("eyes") or views.get("sides") or views
    regions, frames, limits = [], {}, None
    only = argv[argv.index("--only-side") + 1] if "--only-side" in argv else None
    # a side is shown only if the artifact really carries its eye node AND the views declare it
    present = [x for x in ("left", "right") if x in sides and x in packet["sides"] and only in (None, x)]
    if not present:
        raise lp.PreviewRefused("no eye side to preview: the artifact holds " + (", ".join(packet["sides"]) or "no eye")
                                + f", the views declare {sorted(k for k in sides if k in ('left', 'right'))}, requested {only or 'all'}")
    for side in present:
        e = sides[side]
        regions.append({"name": f"Authored {side} eye", "center": list(map(float, _b(e["pivot"]))),
                        "radius": 0.02, "views": _views(e["forward"], e["up"])})
        fw, up = _b(e["forward"]), _b(e["up"])
        fw /= np.linalg.norm(fw)
        up = up - fw * (up @ fw)
        up /= np.linalg.norm(up)
        frames[side] = [list(map(float, up)), list(map(float, np.cross(fw, up)))]
        limits = e.get("look_limits_deg", limits)
    if not region_only:  # whole-face view exists only for a complete assembly
        mid = sum(np.array(_b(sides[x]["pivot"])) for x in present) / len(present)
        fwm = sum(_b(sides[x]["forward"]) for x in present)
        upm = sum(_b(sides[x]["up"]) for x in present)
        face_views = _views([fwm[0], fwm[2], -fwm[1]], [upm[0], upm[2], -upm[1]])[:1]
        regions.append({"name": "Authored face", "center": list(map(float, mid)), "radius": 0.07, "views": face_views})
    for side in present:  # tight close-ups: both canthi and the iris/pupil of each authored eye
        e = sides[side]
        if "opening_centre" not in e or "axis" not in e:
            continue
        oc, ax = np.array(_b(e["opening_centre"])), np.array(_b(e["axis"]))
        ax = ax / np.linalg.norm(ax)
        half = 0.0165
        inner_sign = 1.0 if abs((oc + ax * half)[0]) < abs((oc - ax * half)[0]) else -1.0
        for nm, p, rad in (("inner canthus", oc + inner_sign * ax * half, 0.006), ("outer canthus", oc - inner_sign * ax * half, 0.006),
                           ("iris and pupil", oc, 0.009)):
            regions.append({"name": f"Authored {side} eye - {nm}", "center": list(map(float, p)), "radius": rad,
                            "views": _views(e["forward"], e["up"])[:1], "closeup": True})
    # Source comparison uses the registration matrix (same camera/scale/framing), not a side offset.
    reg_doc = json.loads((REPO / ".local/relay-normal-surface-20261004T020643Z/body-point.json").read_text("utf-8"))
    compare = {"matrix_blender": preview_controls.compare_matrix_blender(
        reg_doc["acceptance"]["normal_surface"]["target_to_source_gltf"]),
        "basis": "inverse of acceptance.normal_surface.target_to_source_gltf (source -> budget), glTF Y-up -> Blender Z-up"}
    # eye-look needs the declared limits; without them the look steps are simply absent (never a made-up range)
    look = {"frames": frames}
    if limits:
        look.update({"up": limits["up"], "down": limits["down"], "in": limits.get("in", limits.get("inward")),
                     "out": limits.get("out", limits.get("outward"))})
    else:
        look["frames"] = {}
    incomplete = None
    if region_only:
        incomplete = {"present": list(packet["present"]), "missing": list(packet["missing"]),
                      "label": preview_controls.INCOMPLETE_LABEL}
    ident = lp.identity(product="relay", lineage="relay-v1", app="BLENDER", kind="DIAGNOSTIC" if region_only else "REVIEW_ONLY",
                        candidate_path=glb, candidate_sha256=sha, source_path=SOURCE, source_sha256=SOURCE_SHA,
                        stage="relay_eye_author" if region_only else f"relay_eye_author ({review_state})", operation_id=out.name, app_project_path=str(REPO),
                        region=regions, mode="eye_author", look=look, compare=compare,
                        final_view="Authored right eye" if "right" in present else f"Authored {present[-1]} eye",
                        incomplete_assembly=incomplete)
    ident["expected_inventory"] = inventory  # the viewer compares what it actually imported against this
    r = lp.publish(REPO, ident)
    print(json.dumps({k: r[k] for k in ("preview_id", "state", "pid", "queued") if k in r}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
