"""Open an exact Lord Z candidate .blend as a read-only DIAGNOSTIC live preview (factory.avatar.livepreview): a byte-identical view copy, one avatar, identity banner, whole-avatar tour.
Used for Gary's live visibility; never authors, never a production input, live visibility is not approval.

    python -m tools.lordz_candidate_preview --repo <coordinating checkout> --candidate <path.blend> --sha256 <hash> --stage <name> [--note TEXT]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import livepreview as lp  # noqa: E402
from factory.chronicle import lessons as LL  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--stage", default="lordz_diagnostic_preview")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    scope = LL.product_scope(repo, "lord-z")
    proj = json.loads((repo / "avatar-projects/lord-z/PROJECT.json").read_text("utf-8"))
    src = next(s for s in proj["sources"] if s["id"] == "meshy-master-glb")
    ident = lp.identity(product="lord-z", lineage=scope["current_lineage_id"], app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(Path(a.candidate)), candidate_sha256=a.sha256,
                        source_path=str(repo / src["path"]), source_sha256=src["sha256"], stage=a.stage, operation_id=f"lordz-diagnostic-{a.sha256[:12]}", app_project_path=str(repo))
    from factory.avatar import regional_authority as RA
    ident["composition"] = RA.partial_composition(["legacy diagnostic candidate: leaf appearance superseded; geometry is not the approved assembled base b328e382"])
    ident["note"] = a.note
    r = lp.publish(repo, ident, view_script=HERE / "blender_scripts/qa/lordz_diagnostic_view.py")
    print(json.dumps({k: r.get(k) for k in ("preview_id", "state", "pid", "queued", "opened", "message")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
