"""Build and open the COMBINED Lord Z candidate: approved assembled geometry b328e382 (accepted hands, wrists, separate cuffs) + the exact candidate04 appearance replayed on it.  Read-only DIAGNOSTIC preview, NOT APPROVED.

    python -m tools.lordz_combined_preview --repo <coordinating checkout> --combined-dir <dir holding combined.blend, replay.json, geometry-digest-combined.json>

Proof carried in the preview identity (checked by factory.avatar.regional_authority before the viewer opens): geometry digests of the EXACT combined file equal the pinned b328e382 digests (hands/wrists, cuffs, every other object, whole file);
only the authorized material domains differ; the replay record binds the live exact candidate04 manifest, its preserved author.py/projection.json/art and every output map."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import appearance_authority as AA  # noqa: E402
from factory.avatar import livepreview as lp  # noqa: E402
from factory.avatar import regional_authority as RA  # noqa: E402
from factory.chronicle import lessons as LL  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--combined-dir", required=True)
    a = ap.parse_args(argv)
    repo, d = Path(a.repo), Path(a.combined_dir)
    pol = RA.policy(repo, "lord-z")
    if pol is None:
        raise SystemExit("REFUSED: the project declares no regional authority")
    binding = AA.exact_binding(repo, "lord-z")
    blend = d / "combined.blend"
    sha = lp.sha256_file(blend)
    comp = {"schema": RA.SCHEMA, "kind": "WHOLE_AVATAR", "label": "b328e382 geometry + exact candidate04 appearance (replayed)", "approval": "NOT_APPROVED",
            "geometry_base": {"sha256": pol["geometry_base"]["sha256"]}, "hand_wrist_provenance": {"sha256": pol["hand_wrist_provenance"]["sha256"]},
            "regions": {"hands_wrists": "geometry_base", "cuffs": "geometry_base", "non_body_objects": "geometry_base", "clothing": "exact_appearance_candidate"},
            "digest_record": {"path": str(d / "geometry-digest-combined.json"), "sha256": lp.sha256_file(d / "geometry-digest-combined.json")},
            "appearance": {"binding": binding, "replay": {"path": str(d / "replay.json"), "sha256": lp.sha256_file(d / "replay.json")}},
            "components": {"geometry base (hands, wrists, cuffs)": "b328e382 " + pol["geometry_base"]["sha256"], "hand/wrist provenance": "e98e90a6 " + pol["hand_wrist_provenance"]["sha256"],
                           "appearance authority": "candidate04 manifest " + binding["manifest_sha256"], "candidate04 base map": binding["material_maps"]["diamond_base"],
                           "combined": sha}}
    scope = LL.product_scope(repo, "lord-z")
    base = repo / pol["geometry_base"]["path"]
    ident = lp.identity(product="lord-z", lineage=scope["current_lineage_id"], app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(blend), candidate_sha256=sha, source_path=str(base),
                        source_sha256=pol["geometry_base"]["sha256"], stage="lordz_diagnostic_view", operation_id=f"lordz-combined-{sha[:12]}", app_project_path=str(repo))
    ident["tour_mode"] = "combined"
    ident["composition"] = comp
    ident["origin_dir"] = str(d)
    r = lp.publish(repo, ident, view_script=HERE / "blender_scripts/qa/lordz_diagnostic_view.py")
    print(json.dumps({k: r.get(k) for k in ("preview_id", "state", "pid", "queued", "opened", "message")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
