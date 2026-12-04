"""Open the PENDING_PLACEMENT_DECISION cuff placement-choice board in Blender (read-only viewer; NOT a prototype, NOT a design, NOT approval).

    python -m tools.lordz_cuff_choice_preview --repo <data root> --scene <choice.blend> --base <fixture base .blend>

The exact Meshy cuff, rigid and unmodified, at several distal-rim stations on the approved Left hand: matched palm, dorsal, radial and ulnar views and the worst measured pose for each.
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
    ap.add_argument("--label", default="PENDING_PLACEMENT_DECISION")
    ap.add_argument("--wip-phase", default="", help="label this a DIAGNOSTIC_WIP with the running phase")
    ap.add_argument("--wip-next", default="", help="the event that produces the next visible update")
    a = ap.parse_args(argv)
    repo, scene, base = Path(a.repo), Path(a.scene), Path(a.base)
    from factory.avatar import garment_construction as GC
    from tools.lordz_garment_preview import candidate_inventory
    inventory = candidate_inventory(scene)
    refusals = GC.feasibility_preview_refusals(inventory)
    if refusals:
        print(json.dumps({"published": False, "refused": refusals}, indent=1))
        return 2
    import subprocess
    st = subprocess.run(["C:/Tools/Blender/4.5.12/blender.exe", "-b", str(scene), "--python-exit-code", "1", "--python", str(HERE / "tools/lordz_view_selftest.py"), "--", "cuff_choice"], capture_output=True, text=True, timeout=600)
    if "SELFTEST_OK" not in st.stdout:
        print(json.dumps({"published": False, "refused": ["the viewer script failed its headless self-test (it would open a blank window)", (st.stdout + st.stderr)[-1200:]]}, indent=1))
        return 2
    sha = lp.sha256_file(scene)
    scope = LL.product_scope(repo, "lord-z")
    ident = lp.identity(product="lord-z", lineage=scope["current_lineage_id"], app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(scene), candidate_sha256=sha,
                        source_path=str(base), source_sha256=lp.sha256_file(base), stage="cuff_placement_choice", operation_id=f"cuff-choice-{sha[:12]}", app_project_path=str(repo))
    ident["tour_mode"] = "cuff_choice"
    ident["label"] = a.label
    ident["banner_derived"] = ["PENDING_PLACEMENT_DECISION: the exact Meshy cuff geometry (arm-source MeshyCuff_Left), rigid and unmodified, at several distal-rim stations on the exact approved Left hand",
                               "objects: approved body + Cuff_Meshy_Fit_Left_<A..E>; no cut, thickness, ornament or texture; the wrist boundary is unresolved, so a human chooses by eye"]
    if a.wip_phase:
        ident["wip"] = {"phase": a.wip_phase, "next_visible_update": a.wip_next}
    ident["composition"] = RA.partial_composition(["a placement-choice diagnostic, not a candidate: the unmodified Meshy cuff at several rigid stations, no design",
                                                    "only one variant is visible at a time; none is a design"], label="PARTIAL AUTHORITY - PENDING_PLACEMENT_DECISION (not a design or production candidate)")
    ident["components"] = {"geometry base (approved hands/wrists)": lp.sha256_file(base), "cuff placement choice scene": sha}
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
