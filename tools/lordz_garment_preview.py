"""Open the rebuilt Lord Z garment candidate in Blender BESIDE its approved Meshy sources (read-only DIAGNOSTIC; GARMENT_DRAFT; NOT APPROVED).

    python -m tools.lordz_garment_preview --repo <coordinating checkout> --candidate <candidate.blend> [--inventory <source-inventory dir>]

The viewer opens a byte-identical copy of the candidate and, in memory only, appends the approved Meshy master (registered by the measured rigid translation, with its own texture) and the Meshy cuff / band / arm meshes at +X so matched cameras show candidate and
source together (textured, clay and wireframe).  The composition is declared PARTIAL (garments are drafts: never approvable); nothing is saved."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import livepreview as lp  # noqa: E402
from factory.avatar import regional_authority as RA  # noqa: E402
from factory.chronicle import lessons as LL  # noqa: E402

MASTER = "builds/_work/lord-beeruz/0.1.0-meshy-master/lord-beeruz-0.1.0-meshy-master.blend"
ARM_SOURCE = "builds/_work/lord-z-expedited/2.2.1-arm-extract/arm-source.blend"
BASE = "builds/_work/lord-z-replay-r1/assembly-20260928T213809Z/c5_garment_bind/rigged.blend"


def candidate_inventory(cand: Path) -> list:
    """Measure the candidate's own visible objects with the read-only inventory script (a separate, headless Blender)."""
    import subprocess
    import tempfile
    out = Path(tempfile.mkdtemp(prefix="lordz-inv-")) / "inventory.json"
    r = subprocess.run(["C:/Tools/Blender/4.5.12/blender.exe", "-b", "--factory-startup", str(cand), "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/qa/lordz_candidate_inventory.py"), "--", str(out)], capture_output=True, text=True, timeout=1800)
    if not out.is_file():
        raise SystemExit("REFUSED: the candidate's object inventory could not be measured, so nothing about what is visible can be claimed:" + chr(10) + (r.stdout + r.stderr)[-1200:])
    return json.loads(out.read_text("utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--only", default="", help="comma list of item-id substrings (e.g. vest) limiting the tour to the component being worked on")
    ap.add_argument("--inventory", default="builds/_work/lord-z-sale/source-inventory-20261011")
    ap.add_argument("--body-region-json", default="", help="the declared body attachment region record of this candidate's form stage (for the derived banner)")
    a = ap.parse_args(argv)
    repo, cand = Path(a.repo), Path(a.candidate)
    from factory.avatar import garment_construction as GC
    from factory.avatar import garment_schedule as GS
    proj = json.loads((HERE / "avatar-projects/lord-z/PROJECT.json").read_text("utf-8"))
    pol = proj["garment_policy"]
    tour_only = [x for x in a.only.split(",") if x]
    inventory = candidate_inventory(cand)
    rejected = sorted({c for r_ in GS.open_rejections(proj) for c in r_.get("components", [])})
    owned_path = Path(str(cand) + ".owned.json")                          # the objects this candidate's own build wrote (cuff assembly etc.); an object nobody owns is refused
    owned = json.loads(owned_path.read_text("utf-8")) if owned_path.is_file() else {"objects": []}
    comps = {f"{o['object']}": {"object": o["object"]} for o in owned.get("objects", [])}
    refusals = GC.preview_refusals(inventory, comps, tour_only=tour_only, garment_objects=tuple(pol["legacy_garment_objects"]), legacy_texture_hashes=frozenset(pol["legacy_texture_hashes"]),
                                   required_components=tuple(pol["required_components"]), rejected_components=tuple(rejected))
    if refusals:
        print(json.dumps({"published": False, "refused": refusals}, indent=1))
        return 2                                                         # nothing is opened, no identity is written
    body_region = json.loads(Path(a.body_region_json).read_text("utf-8")) if a.body_region_json else None
    banner = GC.banner_lines(inventory, comps=comps, body_region=body_region, garment_objects=tuple(pol["legacy_garment_objects"]), legacy_texture_hashes=frozenset(pol["legacy_texture_hashes"]))
    reg = json.loads((repo / a.inventory / "registration.json").read_text("utf-8"))
    T = [reg["torso"]["matrix"][i][3] for i in range(3)]
    sha = lp.sha256_file(cand)
    base_sha = lp.sha256_file(repo / BASE)
    scope = LL.product_scope(repo, "lord-z")
    ident = lp.identity(product="lord-z", lineage=scope["current_lineage_id"], app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(cand), candidate_sha256=sha, source_path=str(repo / BASE), source_sha256=base_sha,
                        stage="lordz_diagnostic_view", operation_id=f"lordz-garments-{sha[:12]}", app_project_path=str(repo))
    ident["tour_mode"] = "garments"
    ident["banner_derived"] = banner
    ident["inventory"] = inventory
    ident["mandatory_tour"] = list(GC.MANDATORY_WHOLE_VIEWS) + (["cuff-"] if "cuff" in GC.families_in_play(inventory, required_components=tuple(pol["required_components"]), rejected_components=tuple(rejected)) else [])
    if a.only:
        ident["tour_only"] = [x for x in a.only.split(",") if x]
    ident["source_assets"] = {"master_blend": str(repo / MASTER), "master_object": "Mesh_0", "master_translation": T, "arm_source_blend": str(repo / ARM_SOURCE),
                              "arm_objects": ["MeshyCuff_Left", "MeshyCuff_Right", "MeshyBand_Left", "MeshyBand_Right", "MeshyArm_Left", "MeshyArm_Right"], "offset_x": 1.7}
    ident["composition"] = RA.partial_composition(["the rebuilt garments are GARMENT_DRAFT: not every required component is COMPLETED_GARMENT and Gary has given no garment verdict",
                                                    "the Meshy sources shown beside the candidate are references, not part of the avatar"], label="PARTIAL AUTHORITY - GARMENT RECONSTRUCTION CHECKPOINT (DRAFT)")
    ident["components"] = {"geometry base (body, hands, wrists, armature)": "b328e382 " + base_sha, "garment candidate": sha}
    r = lp.publish(repo, ident, view_script=HERE / "blender_scripts/qa/lordz_diagnostic_view.py")
    print(json.dumps({k: r.get(k) for k in ("preview_id", "state", "pid", "queued", "opened", "message")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
