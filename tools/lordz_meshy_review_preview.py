"""Open the registered Meshy multi-view result in Blender as a read-only DIAGNOSTIC review copy (never a body, never a candidate, never approved).

    python -m tools.lordz_meshy_review_preview --repo <data root> --scene <registered review tour .blend> --glb <vaulted model.glb> --task <id>

The vaulted GLB is only hashed here, never opened for writing.  Rejected/stale previews are closed through their recorded process identity by the publisher before the new window opens.
"""
import argparse
import json
import subprocess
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
    ap.add_argument("--glb", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--note", action="append", default=[])
    a = ap.parse_args(argv)
    repo, scene, glb = Path(a.repo), Path(a.scene), Path(a.glb)
    st = subprocess.run(["C:/Tools/Blender/4.5.12/blender.exe", "-b", str(scene), "--python-exit-code", "1", "--python", str(HERE / "tools/lordz_view_selftest.py"), "--", "mv_review"], capture_output=True, text=True, timeout=600)
    if "SELFTEST_OK" not in st.stdout:
        print(json.dumps({"published": False, "refused": ["viewer self-test failed", (st.stdout + st.stderr)[-1200:]]}, indent=1))
        return 2
    closed = lp.close_rejected_stale(repo, "lord-z")
    sha = lp.sha256_file(scene)
    scope = LL.product_scope(repo, "lord-z")
    ident = lp.identity(product="lord-z", lineage=scope["current_lineage_id"], app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(scene), candidate_sha256=sha, source_path=str(glb),
                        source_sha256=lp.sha256_file(glb), stage="meshy_mv_review", operation_id=f"meshy-mv1-{a.task[:8]}-{sha[:8]}", app_project_path=str(repo))
    ident["tour_mode"] = "mv_review"
    ident["label"] = "DIAGNOSTIC_MESHY_MULTIVIEW_REVIEW"
    ident["banner_derived"] = list(a.note)
    ident["composition"] = RA.partial_composition(["a generated Meshy multi-view result registered to Lord Z's frame for regional comparison against the approved plates", "only the torso, legs and proportions are candidates for body authority; head, hands, feet, wrists, tail and the fused shorts are diagnostic evidence only"],
                                                   label="PARTIAL AUTHORITY - generated Meshy multi-view result, DIAGNOSTIC regional inspection (not a body, not a candidate, not approved)")
    ident["components"] = {"vaulted Meshy GLB (bytes preserved)": lp.sha256_file(glb), "registered review tour copy": sha}
    r = lp.publish(repo, ident, view_script=HERE / "blender_scripts/qa/lordz_diagnostic_view.py")
    print(json.dumps({"closed_stale": closed, **{k: r.get(k) for k in ("preview_id", "state", "pid", "queued", "opened", "message")}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
