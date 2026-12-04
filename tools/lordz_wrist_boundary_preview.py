"""Open the PENDING_WRIST_BOUNDARY_REVIEW calibration scene in Blender (read-only viewer; NOT a cuff, NOT a design, NOT approval).

    python -m tools.lordz_wrist_boundary_preview --repo <data root> --scene <wrist-boundary.blend> --base <fixture base .blend>

The exact approved hand with calibration markers only: rig-weight seed, radius-profile and radial-flare candidates, the resolved boundary, the visible-crease estimate, the wrist joint plane, the palm-heel and
thumb-root proximal edges and the UNRESOLVED sectors, from front/back/radial/ulnar/palm/dorsal, textured and clay.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import livepreview as lp  # noqa: E402
from factory.avatar import regional_authority as RA  # noqa: E402
from factory.chronicle import lessons as LL  # noqa: E402


_UNUSED = "exact approved hand and wrist + a clay fit ENVELOPE.  YELLOW = protected boundary (72 sectors) | CYAN = cuff distal edge | RED = gap below 0.5 mm | ORANGE = gap above the allowed maximum | MAGENTA = hand covered | LIME = intersecting cuff faces | teal palm heel / indigo dorsal / brown thumb root / olive fingers / white crease"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--label", default="PENDING_WRIST_BOUNDARY_REVIEW")
    ap.add_argument("--wip-phase", default="", help="label this a DIAGNOSTIC_WIP with the running phase")
    ap.add_argument("--wip-next", default="", help="the event that produces the next visible update")
    a = ap.parse_args(argv)
    repo, scene, base = Path(a.repo), Path(a.scene), Path(a.base)
    from factory.avatar import garment_construction as GC
    from tools.lordz_garment_preview import candidate_inventory
    inventory = candidate_inventory(scene)
    inv = [o for o in inventory if not (o.get("object") or "").startswith("WB_")]
    refusals = [r for r in GC.feasibility_preview_refusals(inv) if not r.startswith("no on-arm cuff")]
    if any((o.get("object") or "").startswith(("Cuff_", "Garment_Cuff_")) for o in inv):
        refusals.append("the wrist-boundary scene must contain no cuff object")
    if refusals:
        print(json.dumps({"published": False, "refused": refusals}, indent=1))
        return 2
    import subprocess
    st = subprocess.run(["C:/Tools/Blender/4.5.12/blender.exe", "-b", str(scene), "--python-exit-code", "1", "--python", str(HERE / "tools/lordz_view_selftest.py"), "--", "wrist_boundary"], capture_output=True, text=True, timeout=600)
    if "SELFTEST_OK" not in st.stdout:
        print(json.dumps({"published": False, "refused": ["the viewer script failed its headless self-test (it would open a blank window)", (st.stdout + st.stderr)[-1200:]]}, indent=1))
        return 2
    sha = lp.sha256_file(scene)
    scope = LL.product_scope(repo, "lord-z")
    ident = lp.identity(product="lord-z", lineage=scope["current_lineage_id"], app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(scene), candidate_sha256=sha,
                        source_path=str(base), source_sha256=lp.sha256_file(base), stage="wrist_boundary_calibration", operation_id=f"wrist-boundary-{sha[:12]}", app_project_path=str(repo))
    ident["tour_mode"] = "wrist_boundary"
    ident["label"] = a.label
    ident["banner_derived"] = ["PENDING_WRIST_BOUNDARY_REVIEW: a calibration of where the forearm ends and the hand begins on the exact approved Left hand; no cuff, no envelope, no design",
                               "objects: approved body + WB_* calibration markers; UNRESOLVED sectors are marked, never interpolated; the right hand is UNMEASURED"]
    if a.wip_phase:
        ident["wip"] = {"phase": a.wip_phase, "next_visible_update": a.wip_next}
    ident["composition"] = RA.partial_composition(["a wrist-boundary calibration diagnostic, not a candidate: the approved hand with measurement markers, no cuff, no design",
                                                    "the WB_ markers are measurements, not part of the avatar"], label="PARTIAL AUTHORITY - PENDING_WRIST_BOUNDARY_REVIEW (not a design or production candidate)")
    ident["components"] = {"geometry base (approved hands/wrists)": lp.sha256_file(base), "wrist boundary calibration scene": sha}
    from factory.avatar import appearance_authority as AA
    try:
        ident["appearance_binding"] = AA.exact_binding(repo, "lord-z")
    except Exception:
        pass
    r = lp.publish(repo, ident, view_script=HERE / "blender_scripts/qa/lordz_diagnostic_view.py")
    print(json.dumps({k: r.get(k) for k in ("preview_id", "state", "pid", "queued", "opened", "message")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
