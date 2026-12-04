"""Lord Z REPAIR-BASE verification tool (af-component-repair-base/1 evidence).  READ-ONLY on every avatar file.

    python -m tools.lordz_repair_base_verify --data-root <checkout> --candidate <combined.blend> --replay-dir <dir with replay.json, geometry-digest-combined.json, material-domain-verdict.json> --out <new dir>

What it proves about the candidate bytes (the constrained REPAIR_BASE_READY state authorizes only the corrective writers a plan names; it is not a visual PASS, not a BASELINE and not an exemption):
  1. its GEOMETRY is the approved assembly b328e382 (registered, Gary-accepted source): every region digest and the whole-file geometry digest equal the pinned ones, so every face is attributable to that source with deviation 0;
  2. a recomputable face-attribution table (every face of every object in exactly one partition) plus the texture-embedded material domains (clothing, ornaments) bound to the exact mesh, UV set, material slot and texture hashes;
  3. the HANDS are the approved hands: measured against e98e90a6 (p99 / max closest-surface distance), recorded as evidence;
  4. the cleaned material replay passed the material-domain verifier for exactly these texture hashes;
  5. a scoped repair plan (exact corrective writers, repair/frozen regions, known-defect inventory) and one digest per FROZEN region (geometry, UV, weights, shape keys).
It then re-runs the real gate functions (authority_check, attribution_problems, repair_plan_problems) on what it wrote.  It never registers itself: the trusted-operation registry stays empty until Codex reviews this tool."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import component_baseline as CB  # noqa: E402
from factory.chronicle import lessons as LL  # noqa: E402

RECIPE_VERSION = "1.0.0"
CODE_FILES = ["tools/lordz_repair_base_verify.py", "blender_scripts/qa/lordz_repair_base_census.py", "blender_scripts/qa/lordz_geometry_digest.py", "factory/avatar/component_baseline.py", "factory/avatar/material_domain.py"]
BLENDER = Path("C:/Tools/Blender/4.5.12/blender.exe")
SOURCE = "replay-r1-accepted-b328e382"
HAND_SOURCE = "replay-r1-accepted-e98e90a6"
CONSTRUCTION = ["meshy-master-blend", "meshy-arm-extract-2-2-1", "replay-r1-face", HAND_SOURCE, SOURCE]
REGIONS = ("head", "body", "arms", "hands", "garments")
REPAIR_REGIONS, FROZEN_REGIONS = ["hands", "arms"], ["head", "body", "garments", "ornaments"]
HAND_P99_MM, HAND_MAX_MM, IDENTITY_TOL_MM = 2.5, 5.0, 0.01
WRITERS = ["lord_z_wrist_correction", "lord_z_wrist_seam_blend", "lord_z_wrist_texture_repair", "lord_z_weight_region_repair", "lord_z_digit_weight_smooth", "lord_z_hand_weight_scope", "lord_z_arm_joint_correction",
           "lord_z_shoulder_joint_correction", "lord_z_arm_correctives"]
DEFECTS = [
    {"id": "wrist-flex-50-cuff-palm-clipping", "kind": "deformation", "region": "hands", "status": "OPEN", "evidence": "inherited from the exact-candidate deformation verification of 59bfdd5f (arm-v4-runtime/verify.json); NOT yet re-measured on this candidate"},
    {"id": "wrist-extend-50-cuff-palm-clipping", "kind": "deformation", "region": "hands", "status": "OPEN", "evidence": "inherited, not yet re-measured on this candidate"},
    {"id": "wrist-rotate-back-80-seam-girth", "kind": "deformation", "region": "arms", "status": "OPEN", "evidence": "inherited (seam girth 0.80 Left), not yet re-measured on this candidate"},
    {"id": "fist-middle-finger-palm-clipping", "kind": "deformation", "region": "hands", "status": "OPEN", "evidence": "inherited, not yet re-measured on this candidate"},
    {"id": "elbow-flex-90-120-self-intersection", "kind": "deformation", "region": "arms", "status": "OPEN", "evidence": "inherited, not yet re-measured on this candidate"}]


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def tool_code_sha256() -> str:
    h = hashlib.sha256()
    for f in sorted(CODE_FILES):
        h.update(f.encode())
        h.update((HERE / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def rel(root: Path, p) -> str:
    return Path(p).resolve().relative_to(root.resolve()).as_posix()


def ranges(idx) -> list:
    idx = np.sort(np.asarray(idx))
    if not len(idx):
        return []
    cut = np.nonzero(np.diff(idx) > 1)[0] + 1
    return [[int(g[0]), int(g[-1]) + 1] for g in np.split(idx, cut)]


def item(root, p) -> dict:
    return {"path": rel(root, p), "sha256": sha(p)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--replay-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root, cand, rd, out = Path(a.data_root), Path(a.candidate), Path(a.replay_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    csha = sha(cand)
    scope = LL.product_scope(root, "lord-z")
    proj = json.loads((HERE / "avatar-projects/lord-z/PROJECT.json").read_text("utf-8"))
    ra = proj["regional_authority"]
    srcs = {s["id"]: s for s in proj["sources"]}
    pin = json.loads((HERE / ra["geometry_base"]["geometry_digest"]["path"]).read_text("utf-8"))
    dgp = rd / "geometry-digest-combined.json"
    dg = json.loads(dgp.read_text("utf-8"))
    verdict = json.loads((rd / "material-domain-verdict.json").read_text("utf-8"))
    replay = json.loads((rd / "replay.json").read_text("utf-8"))
    # ------------------------------------------------------------------ census (read-only Blender)
    spec = {"sources": {sid: str(root / srcs[sid]["path"]) if not Path(srcs[sid]["path"]).is_absolute() else srcs[sid]["path"] for sid in (HAND_SOURCE, SOURCE)}, "source_objects": {HAND_SOURCE: "*", SOURCE: "*"}, "vertex_identity": [SOURCE]}
    (out / "census-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    r = subprocess.run([str(BLENDER), "-b", "--factory-startup", str(cand), "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/qa/lordz_repair_base_census.py"), "--", str(out / "census-spec.json"), str(out / "census.npz"), str(out / "census.json")],
                       capture_output=True, text=True, timeout=900)
    if not (out / "census.json").is_file():
        raise SystemExit("REFUSED: the census did not run:\n" + (r.stdout + r.stderr)[-1500:])
    cen = json.loads((out / "census.json").read_text("utf-8"))
    npz = np.load(out / "census.npz")
    # ------------------------------------------------------------------ preflight
    violated, checks = [], {}
    identical = {k: dg.get(k) == pin.get(k) for k in ("hands_wrists", "cuffs", "non_body_objects", "whole_geometry_sha256")}
    checks["geometry_identical_to_approved_source"] = identical
    if dg.get("blend_file_sha256") != csha:
        violated.append("the geometry digest was not computed on the candidate bytes")
    if not all(identical.values()):
        violated.append(f"the candidate geometry differs from the approved assembly b328e382 in {[k for k, v in identical.items() if not v]}")
    hands_d = np.concatenate([npz[f"{o}__dist__{HAND_SOURCE}"][npz[f"{o}__region"] == REGIONS.index("hands")] for o in cen["objects"]]) * 1000
    checks["hands_vs_e98e90a6_mm"] = {"n": int(len(hands_d)), "p50": float(np.percentile(hands_d, 50)), "p99": float(np.percentile(hands_d, 99)), "max": float(hands_d.max()), "limit_p99": HAND_P99_MM, "limit_max": HAND_MAX_MM}
    if checks["hands_vs_e98e90a6_mm"]["p99"] > HAND_P99_MM or checks["hands_vs_e98e90a6_mm"]["max"] > HAND_MAX_MM:
        violated.append("the hands are not the approved e98e90a6 hands within tolerance")
    mat_images = {e.split("|")[0]: e.split("|")[1] for m in ("LB_Beeruz_Body", "AF_LimbGarment") for e in (dg.get("materials") or {}).get(m, [])}
    produced = {v["sha256"] for v in replay["outputs"].values() if isinstance(v, dict) and v.get("sha256")}
    checks["material_domain_verdict"] = verdict.get("verdict")
    if verdict.get("verdict") != "PASS":
        violated.append("the material-domain verifier did not pass for this replay")
    if any(not h.startswith("file:") or h[5:] not in produced for h in mat_images.values()):
        violated.append("the candidate's clothing textures are not the replay outputs the material-domain verdict was made for")
    # ------------------------------------------------------------------ authority manifest
    tex = {"basecolor": rd / "body_base.png", "normal": rd / "body_normal.png", "metallic": rd / "body_metal.png", "roughness": rd / "body_roughness.png", "emission": rd / "body_emission.png"}
    dom_tex = {k: item(root, v) for k, v in tex.items()}
    dom = lambda i, region: {"id": i, "region": region, "object": "Beeruz_Body", "material": "LB_Beeruz_Body", "material_slot": 0, "uv_set": "UVMap", "geometry_source": SOURCE, "textures": dom_tex}
    chain = [item(root, HERE / ra["geometry_base"]["geometry_digest"]["path"]), item(root, HERE / ra["hand_wrist_provenance"]["comparison_to_geometry_base"]["path"]), item(root, rd / "replay.json"), item(root, rd / "material-domain-verdict.json"),
             item(root, dgp)]
    authority = {"schema": CB.COMPONENT_SCHEMA, "product": scope["product"], "lineage": scope["lineage_id"], "appearance_target": "astral-diamond-2026-10-11", "candidate_sha256": csha, "construction_sources": CONSTRUCTION,
                 "chain_evidence": chain, "transitions": [],
                 "regions": {"head": {"source": SOURCE}, "body": {"source": SOURCE}, "arms": {"source": SOURCE}, "hands": {"source": SOURCE}, "garments": {"source": SOURCE}, "ornaments": {"domain": "ornaments-texture-embedded"}},
                 "texture_embedded_domains": [dom("ornaments-texture-embedded", "ornaments"), dom("clothing-texture-embedded", "garments")],
                 "note": "legacy component-built avatar: the candidate's geometry IS the approved assembly b328e382 (digest-proved), whose ancestors are the other construction sources; clothing and ornaments are texture-embedded material domains (Codex ruling 2026-10-11): material work is authorized, separately constructed garments are NOT claimed"}
    ap_ = out / "authority.json"
    ap_.write_text(json.dumps(authority, indent=1), "utf-8")
    info, bad = CB.authority_check(root, "lord-z", {"product": scope["product"], "lineage": scope["lineage_id"]}, item(root, ap_), csha)
    if bad:
        raise SystemExit("REFUSED: the authority the tool wrote is not accepted by the gate:\n  " + "\n  ".join(bad))
    # ------------------------------------------------------------------ attribution table (recomputed by the gate from these ranges)
    names = {o: dg["objects"][o].get("material_slot_names") or [] for o in dg["objects"] if dg["objects"][o]["type"] == "MESH"}
    parts, total = [], 0
    objs = [{"name": o, "faces": d["faces"]} for o, d in sorted(cen["objects"].items())]
    for o, d in sorted(cen["objects"].items()):
        reg, mat = npz[o + "__region"], npz[o + "__material"]
        cent = npz[o + "__centroid"]
        dist = npz[f"{o}__vdist__{SOURCE}"] * 1000   # vertex-to-vertex: exactly 0 for the same geometry (a quad centroid is not on its own mesh)
        total += d["faces"]
        for ri, rn in enumerate(REGIONS):
            for slot in sorted({int(x) for x in mat[reg == ri]}):
                idx = np.nonzero((reg == ri) & (mat == slot))[0]
                if not len(idx):
                    continue
                mname = names[o][slot] if slot < len(names[o]) and names[o][slot] else f"slot{slot}"
                changed = mname in ("LB_Beeruz_Body", "AF_LimbGarment")
                h = hashlib.sha256(o.encode() + idx.astype(np.int64).tobytes() + np.round(cent[idx], 6).tobytes()).hexdigest()
                parts.append({"id": f"{o}:{rn}:slot{slot}", "kind": "source", "region": rn, "object": o, "face_ranges": ranges(idx), "face_count": int(len(idx)), "face_digest": h, "source_id": SOURCE, "source_sha256": info["sources"][SOURCE],
                              "source_identity": f"geometry digest equal to the approved assembly: whole {dg['whole_geometry_sha256'][:16]}, region digests {rn}",
                              "deviation_mm": {"p99": float(np.percentile(dist[idx], 99)), "max": float(dist[idx].max()), "n": int(len(idx))}, "tolerance_mm": IDENTITY_TOL_MM,
                              "material_uv": {"material": mname, "uv": "DECLARED:candidate04 appearance replay (texture images replaced, UV and topology identical)" if changed else "IDENTITY"}})
    domains = []
    for spec_ in authority["texture_embedded_domains"]:
        domains.append({"id": spec_["id"], "region": spec_["region"], "object": spec_["object"], "material_slot": 0, "uv_set": "UVMap", "textures": {k: {"sha256": v["sha256"]} for k, v in dom_tex.items()},
                        "geometry_digest_sha256": cen["domain_digests"]["Beeruz_Body:slot0"]["geometry_sha256"], "uv_and_topology_sha256": cen["domain_digests"]["Beeruz_Body:slot0"]["uv_and_topology_sha256"]})
    table = {"schema": CB.ATTRIBUTION_SCHEMA, "candidate_sha256": csha, "objects": objs, "total_faces": total, "partitions": parts, "overlaps": 0, "unattributed_faces": 0, "union_faces": total, "domains": domains, "measured": True}
    # ------------------------------------------------------------------ repair plan
    plan = {"schema": CB.REPAIR_PLAN_SCHEMA, "candidate_sha256": csha, "authority_sha256": info["authority_sha256"], "writers": WRITERS, "repair_regions": REPAIR_REGIONS, "frozen_regions": FROZEN_REGIONS,
            "auxiliary_sources": [{"role": "approved_hands", "source_id": HAND_SOURCE}], "defects": DEFECTS,
            "appearance": {"motif_authority_sha256": info["motif_authority_sha256"], "leaf_preservation": "FORBIDDEN", "frozen_digest_scope": "GEOMETRY_AND_WEIGHTS", "preserved_appearance": []},
            "scope": "wrist / hand / arm correction toward Blender checkpoint A on the approved assembly; head, body, cuffs, clothing and ornaments are frozen"}
    pp = out / "repair-plan.json"
    pp.write_text(json.dumps(plan, indent=1), "utf-8")
    psha, pprob, pdoc = CB.repair_plan_problems(root, item(root, pp), info, csha, set(WRITERS))
    if pprob:
        raise SystemExit("REFUSED: the repair plan is not accepted by the gate:\n  " + "\n  ".join(pprob))
    frozen = {"head": cen["region_digests"]["head"], "body": cen["region_digests"]["body"], "garments": cen["region_digests"]["garments"],
              "ornaments": hashlib.sha256(json.dumps({"textures": {k: v["sha256"] for k, v in dom_tex.items()}, "uv_and_topology": domains[0]["uv_and_topology_sha256"]}, sort_keys=True).encode()).hexdigest()}
    ev = {"schema": CB.REPAIR_PLAN_SCHEMA.replace("repair-plan", "repair-base"), "ok": not violated, "preflight": {"violated": violated, "checks": checks}, "candidate_sha256": csha, "authority_sha256": info["authority_sha256"],
          "repair_plan_sha256": psha, "recipe_version": RECIPE_VERSION, "tool_code_sha256": tool_code_sha256(), "attribution": table, "frozen_region_digests": frozen,
          "region_face_counts": cen["region_face_counts"], "census": {"json": item(root, out / "census.json"), "npz": item(root, out / "census.npz")},
          "note": "read-only measurement; the evidence authorizes only the corrective writers the plan names, never Unity, export, certification, human testing, promotion or publication"}
    (out / "evidence.json").write_text(json.dumps(ev, indent=1), "utf-8")
    # ------------------------------------------------------------------ the REAL gate functions on what was written
    attr = CB.attribution_problems(table, info, csha)
    gate = {"attribution_problems": attr, "authority_problems": bad, "plan_problems": pprob, "frozen_regions_keyed_exactly": set(frozen) == set(FROZEN_REGIONS)}
    (out / "gate-selfcheck.json").write_text(json.dumps(gate, indent=1), "utf-8")
    print(json.dumps({"ok": ev["ok"], "violated": violated, "attribution_problems": attr, "hands_vs_e98e90a6_mm": checks["hands_vs_e98e90a6_mm"], "frozen": {k: v[:12] for k, v in frozen.items()},
                      "partitions": len(parts), "faces": total, "evidence": str(out / "evidence.json")}, indent=1))
    return 0 if ev["ok"] and not attr else 1


if __name__ == "__main__":
    sys.exit(main())
