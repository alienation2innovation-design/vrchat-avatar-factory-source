"""Open the EXACT reviewed Astral Diamond candidate04 as a read-only DIAGNOSTIC Blender preview (the design Gary previously liked).

    python -m tools.lordz_candidate04_preview --repo <coordinating checkout>

The exact source blend (sha256 0ae0bc36...) is the previewed object; the viewer applies, in memory only, the five hash-bound material maps (the preserved authoring output) to its Remesh_PBR material, exactly as the authoring receipt records
(source_material_override_only).  Nothing is synthesized, masked, tiled, rescaled or recreated; nothing is saved; no avatar file changes.  The live-preview system refuses the preview unless its identity binds the exact candidate and material hashes."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import appearance_authority as AA  # noqa: E402
from factory.avatar import livepreview as lp  # noqa: E402
from factory.chronicle import lessons as LL  # noqa: E402

ORIGIN_DIR = Path(r"C:\Users\developer\.codex\worktrees\unity-review-integrity\vrchat-avatar-factory\.local\appearance-polish\codex-review\eyelid-closure-20261003\band-flips03\result")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    binding = AA.exact_binding(repo, "lord-z")
    if binding is None:
        raise SystemExit("REFUSED: the project declares no exact appearance candidate")
    mf = json.loads((repo / AA.policy(repo, "lord-z")["manifest"]).read_text("utf-8"))
    files = mf["files"]
    scope = LL.product_scope(repo, "lord-z")
    ident = lp.identity(product="lord-z", lineage=scope["current_lineage_id"], app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(repo / files["candidate_blend"]["vault_path"]),
                        candidate_sha256=binding["candidate_blend_sha256"], source_path=str(repo / files["art"]["vault_path"]), source_sha256=files["art"]["sha256"], stage="lordz_diagnostic_view",
                        operation_id=f"lordz-candidate04-{binding['candidate_blend_sha256'][:12]}", app_project_path=str(repo))
    from factory.avatar import regional_authority as RA
    ident["composition"] = RA.partial_composition(["candidate04's own mesh is a different 71,127-face remesh whose hands are legacy geometry, not the approved hands (b328e382 / e98e90a6)", "appearance authority only: MATERIAL_APPEARANCE_ONLY"])
    ident["tour_mode"] = "candidate04"
    ident["appearance_binding"] = binding
    ident["appearance_files"] = {k: {"path": str(repo / files[k]["vault_path"]), "sha256": files[k]["sha256"]} for k in binding["material_maps"]}
    ident["origin_dir"] = str(ORIGIN_DIR)
    r = lp.publish(repo, ident, view_script=HERE / "blender_scripts/qa/lordz_diagnostic_view.py")
    print(json.dumps({k: r.get(k) for k in ("preview_id", "state", "pid", "queued", "opened", "message")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
