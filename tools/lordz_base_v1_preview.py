"""Open the BASE-v1 CANDIDATE in Blender for Gary's visual review (read-only viewer; NOT approved, NOT frozen, no clothing).

    python -m tools.lordz_base_v1_preview --repo <data root> --scene <base_v1_candidate_review.blend> --source <b328e382 rigged.blend>

The first honest BASE-v1 candidate: front/back/side/three-quarter, clay/textured/wireframe/weights, the six join boundaries, torso/legs close-ups, neutral pose and bilateral poses.  The gate-2 result
(garment slots, legacy clothing textures, fused regions) is computed on the exact file and shown, never hidden.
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
    ap.add_argument("--source", required=True, help="the approved body the Lord Z regions come from (b328e382)")
    ap.add_argument("--label", default="PENDING_GARY_VISUAL_REVIEW")
    ap.add_argument("--wip-phase", default="", help="label this a DIAGNOSTIC_WIP with the running phase")
    ap.add_argument("--wip-next", default="", help="the event that produces the next visible update")
    ap.add_argument("--candidate-name", default="BASE-v1 CANDIDATE 1")
    ap.add_argument("--composition-note", action="append", default=[], help="lines of the identity banner describing what this candidate is (replaces the candidate-1 text)")
    ap.add_argument("--objects-note", default="", help="the banner line naming the objects in the file")
    ap.add_argument("--clean-gate", default="", help="clean_gate.json from tools.base_v1_c4_clean_gate for THIS scene; every legacy-content claim in the banners derives from it (never from object names)")
    a = ap.parse_args(argv)
    repo, scene, base = Path(a.repo), Path(a.scene), Path(a.source)
    from factory.avatar import garment_construction as GC
    from tools.lordz_garment_preview import candidate_inventory
    inventory = candidate_inventory(scene)
    refusals = [f"visible object {o.get('object')!r} is garment-like; BASE-v1 has no clothing" for o in inventory
                if any(w in (o.get("object") or "") for w in ("Cuff", "Garment", "Trim", "Ornament", "Wrap", "Armband", "Belt", "Vest", "Stole", "Trouser")) and not (o.get("hidden_viewport") and o.get("hidden_render"))]
    from factory.avatar import build_order as BO
    import json as _json
    pj = _json.loads((repo / "avatar-projects/lord-z/PROJECT.json").read_text("utf-8"))
    mats = sorted({m for o in inventory for m in (o.get("materials") or [])})
    hashes = sorted({im.get("sha256") for o in inventory for im in (o.get("images") or []) if im.get("sha256")})
    gate2 = BO.base_body_problems({"materials": mats, "texture_hashes": hashes, "cleaned_regions": ["torso", "legs_feet"]}, pj)
    if refusals:
        print(json.dumps({"published": False, "refused": refusals}, indent=1))
        return 2
    import subprocess
    st = subprocess.run(["C:/Tools/Blender/4.5.12/blender.exe", "-b", str(scene), "--python-exit-code", "1", "--python", str(HERE / "tools/lordz_view_selftest.py"), "--", "base_v1"], capture_output=True, text=True, timeout=600)
    if "SELFTEST_OK" not in st.stdout:
        print(json.dumps({"published": False, "refused": ["the viewer script failed its headless self-test (it would open a blank window)", (st.stdout + st.stderr)[-1200:]]}, indent=1))
        return 2
    sha = lp.sha256_file(scene)
    scope = LL.product_scope(repo, "lord-z")
    ident = lp.identity(product="lord-z", lineage=scope["current_lineage_id"], app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(scene), candidate_sha256=sha,
                        source_path=str(base), source_sha256=lp.sha256_file(base), stage="base_v1_candidate", operation_id=f"base-v1-{sha[:12]}", app_project_path=str(repo))
    ident["tour_mode"] = "base_v1"
    gate_claim = None
    if a.clean_gate:
        gate_claim = _json.loads(Path(a.clean_gate).read_text("utf-8"))
        ident["clean_gate"] = {"material_verdict": gate_claim.get("material_verdict"), "technical_verdict": gate_claim.get("technical_verdict"), "base_verdict": gate_claim.get("base_verdict"), "verdict": gate_claim["verdict"], "failures": gate_claim["failures"], "banner_lines": gate_claim["banner_lines"], "checkpoint_blend": gate_claim.get("checkpoint_blend")}
    ident["label"] = a.label
    first = (a.composition_note[0] if a.composition_note else f"{a.candidate_name}: Lord Z head, arms, hands, feet, tail + clean rigged template torso and legs (BEERUZ_BODY_A, mesh hash 05120cd7..., GATE-LB-BODY); not approved, not frozen, no clothing")
    ident["banner_derived"] = [first,
                               f"GATE 2 (clean base) on THIS file: {'PASS' if not gate2 else 'REFUSED - ' + str(len(gate2)) + ' problem(s): ' + '; '.join(p[:60] for p in gate2[:2]) + ' ...'}",
                               a.objects_note or "OBJECT inventory only: Beeruz_Body, eyes, teeth, tongue, armature, JOIN_* markers; no separate cuff/vest/belt object. This says NOTHING about bands, cuffs or paint inside the Beeruz_Body mesh: see the census line"] + (list(gate_claim["banner_lines"]) if gate_claim else ["LEGACY-CONTENT CENSUS NOT RUN ON THIS FILE: no 'no cuff / no clothing' claim is made for the body surface"]) + list(a.composition_note[1:])
    if a.wip_phase:
        ident["wip"] = {"phase": a.wip_phase, "next_visible_update": a.wip_next}
    ident["composition"] = RA.partial_composition(["a BASE-v1 body candidate for Gary's visual review: not approved, not frozen" + ("; clean-base census " + gate_claim["verdict"] if gate_claim else "; clothing-free status UNVERIFIED (no census)"),
                                                    "torso and legs are template geometry; the textured view is not final appearance"], label=f"PARTIAL AUTHORITY - {a.candidate_name}, PENDING_GARY_VISUAL_REVIEW (geometry/rig review, not approved) (not a design or production candidate)")
    ident["components"] = {"geometry base (approved hands/wrists)": lp.sha256_file(base), f"{a.candidate_name} review scene": sha}
    # a bare base body carries NO appearance/runtime binding: Candidate04's diamond maps and its Unity FBX/prefab belong to the dressed design, not to this body
    ident["region"] = [{"name": n, "note": "whole-avatar base preview"} for n in ("head", "arms_hands", "torso", "legs_feet")]
    ident["candidate_name"] = a.candidate_name
    ident["gate2_problems"] = list(gate2)
    r = lp.publish(repo, ident, view_script=HERE / "blender_scripts/qa/lordz_diagnostic_view.py")
    print(json.dumps({k: r.get(k) for k in ("preview_id", "state", "pid", "queued", "opened", "message")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
