"""Headless self-test of blender_scripts/qa/lordz_diagnostic_view.py (run by Blender, never opens a window).

    blender -b <scene.blend> --python tools/lordz_view_selftest.py -- <tour_mode>

Writes a temporary identity file for <tour_mode>, executes the viewer script exactly as the GUI would (module level included, so a use-before-define dies HERE and not in
Gary's window), builds the tour items and prints SELFTEST_OK <n items> or SELFTEST_FAILED with the traceback.  Publishers should run it before opening a preview.
"""
import json
import sys
import tempfile
import traceback
from pathlib import Path

mode = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "cuff_feasibility"
here = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp(prefix="viewtest-"))
ident = tmp / "pv-selftest.identity.json"
ident.write_text(json.dumps({"preview_id": "pv-selftest", "banner": "self-test", "controls": [],
                             "identity": {"product": "lord-z", "lineage": "selftest", "tour_mode": mode, "candidate_path": str(tmp / "x.blend"), "candidate_sha256": "0" * 64,
                                          "kind": "DIAGNOSTIC", "source_assets": {}}}), "utf-8")
sys.argv = ["blender", "--", str(ident)]
g = {"__name__": "viewscript"}
builders = {"base_v1": "build_base_items", "mv_review": "build_mv_items", "cuff_proto": "build_proto_items", "cuff_choice": "build_choice_items", "wrist_boundary": "build_wrist_items", "cuff_placement": "build_placement_items", "cuff_feasibility": "build_feas_items", "garments": "build_garment_items", "combined": "build_combined_items", "candidate04": "build_candidate04_items", "diagnostic": "build_items"}
try:
    exec(compile((here / "blender_scripts/qa/lordz_diagnostic_view.py").read_text("utf-8"), "viewscript", "exec"), g)
    items = g[builders[mode]]()
    if not items:
        raise RuntimeError("the tour built no items")
    print("SELFTEST_OK", len(items))
except Exception:
    traceback.print_exc()
    print("SELFTEST_FAILED")
