"""Open the DIAGNOSTIC_FAILED_PLACEMENT overlay scene in Blender (read-only viewer; NOT a candidate, NOT approval).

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


PLACEMENT_LEGEND = "exact approved hand and wrist + a clay fit ENVELOPE.  YELLOW = protected boundary (72 sectors) | CYAN = cuff distal edge | RED = gap below 0.5 mm | ORANGE = gap above the allowed maximum | MAGENTA = hand covered | LIME = intersecting cuff faces | teal palm heel / indigo dorsal / brown thumb root / olive fingers / white crease"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--label", default="DIAGNOSTIC_FAILED_PLACEMENT")
    ap.add_argument("--head", default="", help="banner headline")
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
    st = subprocess.run(["C:/Tools/Blender/4.5.12/blender.exe", "-b", str(scene), "--python-exit-code", "1", "--python", str(HERE / "tools/lordz_view_selftest.py"), "--", "cuff_placement"], capture_output=True, text=True, timeout=600)
    if "SELFTEST_OK" not in st.stdout:
        print(json.dumps({"published": False, "refused": ["the viewer script failed its headless self-test (it would open a blank window)", (st.stdout + st.stderr)[-1200:]]}, indent=1))
        return 2
    sha = lp.sha256_file(scene)
    scope = LL.product_scope(repo, "lord-z")
    ident = lp.identity(product="lord-z", lineage=scope["current_lineage_id"], app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(scene), candidate_sha256=sha,
                        source_path=str(base), source_sha256=lp.sha256_file(base), stage="cuff_placement", operation_id=f"cuff-placement-{sha[:12]}", app_project_path=str(repo))
    ident["tour_mode"] = "cuff_placement"
    ident["label"] = a.label
    if a.head:
        ident["head_lines"] = [a.head, PLACEMENT_LEGEND]
    ident["banner_derived"] = ["DIAGNOSTIC_FAILED_PLACEMENT: a stopped envelope iteration measured on the exact approved hand; it fails the frozen placement contract (see swept-interface.json and the clearance report)",
                               "objects: approved body + Cuff_FitEnvelope_Left + OVERLAY_* markers + BENCH_* posed copies; no appearance, no design"]
    if a.wip_phase:
        ident["wip"] = {"phase": a.wip_phase, "next_visible_update": a.wip_next}
    ident["composition"] = RA.partial_composition(["a failed-placement diagnostic, not a candidate: a clay envelope with measurement overlays, no design",
                                                    "the overlay markers and posed benches are measurements, not part of the avatar"], label="PARTIAL AUTHORITY - DIAGNOSTIC_FAILED_PLACEMENT (not a design or production candidate)")
    ident["components"] = {"geometry base (approved hands/wrists)": lp.sha256_file(base), "placement diagnostic scene": sha}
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
