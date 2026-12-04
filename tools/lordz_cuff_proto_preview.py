"""Open the PENDING_GARY_VISUAL_VERDICT cuff prototype beside the raw Meshy source shell in Blender (read-only viewer; NOT approved, NOT a production cuff).

    python -m tools.lordz_cuff_proto_preview --repo <data root> --scene <cuff-proto-scene.blend> --base <fixture base .blend>

The constructed (clean, closed, modeled) left cuff on the exact approved hand and the unmodified Meshy source shell on a labelled bench; matched palm/dorsal/radial/ulnar views, clay/textured/wire, worst pose.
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
    ap.add_argument("--label", default="PENDING_GARY_VISUAL_VERDICT")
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
    st = subprocess.run(["C:/Tools/Blender/4.5.12/blender.exe", "-b", str(scene), "--python-exit-code", "1", "--python", str(HERE / "tools/lordz_view_selftest.py"), "--", "cuff_proto"], capture_output=True, text=True, timeout=600)
    if "SELFTEST_OK" not in st.stdout:
        print(json.dumps({"published": False, "refused": ["the viewer script failed its headless self-test (it would open a blank window)", (st.stdout + st.stderr)[-1200:]]}, indent=1))
        return 2
    sha = lp.sha256_file(scene)
    scope = LL.product_scope(repo, "lord-z")
    ident = lp.identity(product="lord-z", lineage=scope["current_lineage_id"], app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(scene), candidate_sha256=sha,
                        source_path=str(base), source_sha256=lp.sha256_file(base), stage="cuff_prototype", operation_id=f"cuff-proto-{sha[:12]}", app_project_path=str(repo))
    ident["tour_mode"] = "cuff_proto"
    ident["label"] = a.label
    ident["banner_derived"] = ["PENDING_GARY_VISUAL_VERDICT: the constructed left cuff (clean closed shell with rolled rims, modeled rings and emblem) on the exact approved hand, beside the raw Meshy source shell",
                               "objects: approved body + Garment_Cuff_Left + Trim_Cuff_Left_* + Ornament_Cuff_Left_* + BENCH_MeshySource_Cuff_Left; flat material colours, no texture, no decal, no wrap"]
    if a.wip_phase:
        ident["wip"] = {"phase": a.wip_phase, "next_visible_update": a.wip_next}
    ident["composition"] = RA.partial_composition(["a cuff PROTOTYPE awaiting Gary's visual verdict: not approved, not a production cuff, one side only",
                                                    "the Meshy shell on the bench is the shape reference only, raw and unmodified"], label="PARTIAL AUTHORITY - PENDING_GARY_VISUAL_VERDICT (prototype, left cuff only) (not a design or production candidate)")
    ident["components"] = {"geometry base (approved hands/wrists)": lp.sha256_file(base), "cuff prototype scene": sha}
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
