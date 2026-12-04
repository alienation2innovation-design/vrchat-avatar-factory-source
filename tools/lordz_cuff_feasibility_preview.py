"""Open the DIAGNOSTIC_FEASIBILITY cuff scene in Blender (read-only viewer; NOT a candidate, NOT approval).

    python -m tools.lordz_cuff_feasibility_preview --repo <data root> --scene <diag-feasibility.blend> --base <fixture base .blend>

Shows the Meshy cuff GEOMETRY fitted rigidly at the approved wrist (legacy material disabled), the legacy leaf-textured cuff as a labelled NEGATIVE
CONTROL and the exact candidate04 appearance as the TARGET, with front/back/radial/ulnar x clay/wireframe/textured close-ups and whole-avatar views.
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--base", required=True)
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
    st = subprocess.run(["C:/Tools/Blender/4.5.12/blender.exe", "-b", str(scene), "--python-exit-code", "1", "--python", str(HERE / "tools/lordz_view_selftest.py"), "--", "cuff_feasibility"], capture_output=True, text=True, timeout=600)
    if "SELFTEST_OK" not in st.stdout:
        print(json.dumps({"published": False, "refused": ["the viewer script failed its headless self-test (it would open a blank window)", (st.stdout + st.stderr)[-1200:]]}, indent=1))
        return 2
    fit = json.loads(Path(str(scene) + ".fit-report.json").read_text("utf-8"))
    sha = lp.sha256_file(scene)
    scope = LL.product_scope(repo, "lord-z")
    ident = lp.identity(product="lord-z", lineage=scope["current_lineage_id"], app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(scene), candidate_sha256=sha,
                        source_path=str(base), source_sha256=lp.sha256_file(base), stage="cuff_feasibility", operation_id=f"cuff-feasibility-{sha[:12]}",
                        app_project_path=str(repo))
    ident["tour_mode"] = "cuff_feasibility"
    ident["label"] = "DIAGNOSTIC_FEASIBILITY"
    ident["banner_derived"] = [
        f"{s}: cuff distal rim {d['distal_rim_proximal_of_wrist_plane_mm']:+.2f} mm proximal of the wrist plane (tips), {d['exposed_purple_forearm_gap_mm']:.2f} mm purple gap, rigid fit, no scaling"
        for s, d in fit["sides"].items()] + ["objects: approved body + fitted Meshy cuffs (neutral) | NEGCTRL_* legacy leaf (negative control) | TARGET_* candidate04 | LABEL_*"]
    if any(o.get("object", "").startswith("Garment_Cuff_") for o in inventory):
        ident["head_lines"] = ["*** CUFF CANDIDATE 1 (LEFT) - DIAGNOSTIC, NOT APPROVED: Meshy cuff GEOMETRY retopologised at the approved wrist + the EXACT Astral Diamond candidate04 appearance ***",
                               "BENCH: RED = NEGATIVE CONTROL (legacy leaf texture, superseded, never used) | GREEN = TARGET (exact reviewed candidate04 on its own coarse band).  No wrap, no spacer, no gem geometry."]
    if a.wip_phase:
        ident["wip"] = {"phase": a.wip_phase, "next_visible_update": a.wip_next}
    ident["composition"] = RA.partial_composition(["a feasibility diagnostic, not a candidate: the cuffs are rigid fits of source geometry with no appearance applied",
                                                    "the bench objects are references and a negative control, not part of the avatar"], label="PARTIAL AUTHORITY - DIAGNOSTIC_FEASIBILITY (not a candidate)")
    ident["components"] = {"geometry base (approved hands/wrists)": lp.sha256_file(base), "feasibility scene": sha}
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
