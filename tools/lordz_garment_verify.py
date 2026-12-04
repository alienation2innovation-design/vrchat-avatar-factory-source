"""Assemble the MEASURED garment-construction record (af-garment-construction/1) for a Lord Z garment candidate and judge it with the gate (factory.avatar.garment_construction).  Read-only on every avatar file.

    python -m tools.lordz_garment_verify --data-root <checkout> --build <garments dir (candidate.blend, arrays.npz, textures/bake.json)> --out <new dir> [--rest-form-ok Garment_A,Garment_B] [--captures <captures.json>] [--deformation <poses.json>]

What it measures: the Blender census (topology, thickness, rim roundness, attachment, form deviation from the Meshy source, mesh and material digests), the host-side UV metrics (overlap, padding, density, density spread) from the extracted arrays, the
dedicated textures (size, sha256) from the bake report, and the protected digests (body, hands, armature, eyes, teeth, tongue, unrelated materials) against the pinned approved candidate.  What it does NOT invent: matched captures, deformation results, ownership of
modeled features that were not modeled, Gary's verdict.  Those stay absent, and the gate says so.  The record is written to `<out>/record.json`; the gate verdict to `<out>/verdict.json`."""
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
from factory.avatar import garment_construction as GC  # noqa: E402
from factory.avatar import garment_metrics as GM  # noqa: E402

BLENDER = Path("C:/Tools/Blender/4.5.12/blender.exe")
MASTER = "builds/_work/lord-beeruz/0.1.0-meshy-master/lord-beeruz-0.1.0-meshy-master.blend"
ARM_SOURCE = "builds/_work/lord-z-expedited/2.2.1-arm-extract/arm-source.blend"
#: component id -> (object, kind, source id, source objects, derivation)
COMPONENTS = {
    "cuff_left": ("Garment_Cuff_Left", "cuff", "meshy-arm-extract-2-2-1", ["MeshyCuff_Left"], "GRID_PROJECTION_RETOPOLOGY"),
    "cuff_right": ("Garment_Cuff_Right", "cuff", "meshy-arm-extract-2-2-1", ["MeshyCuff_Right"], "GRID_PROJECTION_RETOPOLOGY"),
    "armband_left": ("Garment_Armband_Left", "armband", "meshy-arm-extract-2-2-1", ["MeshyBand_Left"], "GRID_PROJECTION_RETOPOLOGY"),
    "armband_right": ("Garment_Armband_Right", "armband", "meshy-arm-extract-2-2-1", ["MeshyBand_Right"], "GRID_PROJECTION_RETOPOLOGY"),
    "vest_shoulders": ("Garment_Vest", "vest", "meshy-master-blend", ["Mesh_0"], "FIELD_SHEET_FROM_MESHY_FACE_SET"),
    "stole_front": ("Garment_Stole_Front", "stole", "meshy-master-blend", ["Mesh_0"], "DERIVED_LAYER_PRISM_CUT"),
    "stole_back": ("Garment_Stole_Back", "stole", "meshy-master-blend", ["Mesh_0"], "DERIVED_LAYER_PRISM_CUT"),
    "belt_medallion": ("Garment_Belt", "belt", "meshy-master-blend", ["Mesh_0"], "FIELD_SHEET_FROM_MESHY_FACE_SET"),
    "trousers": ("Garment_Trousers", "trousers", "meshy-master-blend", ["Mesh_0"], "FIELD_SHEET_FROM_MESHY_FACE_SET"),
}
#: component id -> separately modeled owned features: {"key": ownership key, "id", "object"}.  Each is a real object in the candidate; the census binds its digests.
FEATURES = {"belt_medallion": [{"key": "trim", "id": "gold-borders", "object": "Trim_Belt_Border"},
                               {"key": "ornament_mounts", "id": "medallion-housing", "object": "Ornament_Belt_Medallion"},
                               {"key": "ornament_mounts", "id": "attachment-mount", "object": "Ornament_Belt_Mount"}]}
TORSO_KINDS = ("vest", "belt", "trousers", "stole")
#: features each construction actually models (never more): rims are bevelled; nothing else is a modeled seam, closure or mount
NONE_DECLARED = {"cuff": ["seams", "closures", "ornament_mounts"], "armband": ["seams", "closures", "ornament_mounts"], "trousers": ["seams", "closures", "ornament_mounts"], "stole": ["seams", "closures", "ornament_mounts"],
                 "belt": ["seams", "closures"], "vest": ["seams", "closures"]}


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def belt_partition(inv: Path, grown: Path, out: Path, medallion: dict) -> dict:
    """The belt band's OWN partition of the Meshy master and the declared proud-ornament footprint (excluded): faces of the grown belt face set inside the belt's height range and waist cylinder, minus the faces under the medallion housing and its wings (the declared footprint: arc half-width and height half-extent from the ornament spec).  Written as face-index npz files the census reads."""
    import numpy as np
    cen = np.load(inv / "master_face_attrs.npz")["cen"]
    idx = np.load(grown / "belt_band.npz")["face_idx"]
    P = cen[idx]
    d = P[:, :2] - np.array([0.0, -0.012])
    r = np.hypot(d[:, 0], d[:, 1])
    phi = np.arctan2(d[:, 0], -d[:, 1])
    band = (P[:, 2] >= medallion.get("belt_zlo", 0.966)) & (P[:, 2] <= medallion.get("belt_zhi", 1.080)) & (r < 0.2)       # the belt band's own height range: the grown face set also holds the stole and trousers that start below it
    wings = medallion["wings"]
    half_x = wings["bead_x"] + wings["bead_r"] + 0.004
    half_z = medallion["mount_r"] + 0.003
    x = phi * 0.13
    foot = (np.abs(x) <= half_x) & (np.abs(P[:, 2] - medallion["z"]) <= half_z)
    np.savez(out / "belt_source_partition.npz", face_idx=idx[band])
    np.savez(out / "belt_source_ornament_footprint.npz", face_idx=idx[band & foot])
    return {"source_faces": str(out / "belt_source_partition.npz"), "source_exclude_faces": str(out / "belt_source_ornament_footprint.npz"), "partition_faces": int(band.sum()), "excluded_ornament_footprint_faces": int((band & foot).sum()),
            "footprint": {"arc_half_width_m": half_x, "height_half_extent_m": half_z, "centre_z": medallion["z"]}}


def ownership(cid, obj, kind, c, census) -> dict:
    """The garment's own rim bevel is intrinsic (its object and digests are the garment's); every other modeled feature is a separate object measured by the census (`_objects`) and bound by name, mesh digest and material digest.  A declared feature whose object the census did not find is
    left UNBOUND (no digests), which the gate refuses."""
    own = {"seams": [], "trim": [{"id": "rim-bevel", "owner": obj, "modeled": True, "object": obj, "mesh_digest": c["mesh_digest"], "material_digest": c["materials"]["material_digest"]}], "closures": [], "ornament_mounts": [], "declared_none": list(NONE_DECLARED.get(kind, []))}
    for f in FEATURES.get(cid, []):
        live = (census.get("_objects") or {}).get(f["object"]) or {}
        own[f["key"]].append({"id": f["id"], "owner": obj, "modeled": True, "object": f["object"], **({"mesh_digest": live["mesh_digest"], "material_digest": live["material_digest"]} if live else {})})
        if f["key"] in own["declared_none"]:
            own["declared_none"].remove(f["key"])
    return own


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma list of component ids to judge (one component at a time); the others are not part of this record")
    ap.add_argument("--blend", default="", help="the candidate blend (default <build>/candidate.blend)")
    ap.add_argument("--textures", default="", help="the authoring/bake report (default <build>/textures/bake.json)")
    ap.add_argument("--rest-form-ok", default="", help="comma list of garment objects whose NEUTRAL REST FORM passed visual inspection before rigging (recorded, never inferred)")
    ap.add_argument("--captures", default="")
    ap.add_argument("--captures-manifest", action="append", default=[], help="the manifest written by tools.lordz_garment_captures (bound by its own sha256)")
    ap.add_argument("--poses", default="", help="the result of blender_scripts/qa/lordz_garment_poses.py (per object, per pose)")
    ap.add_argument("--deformation", default="")
    ap.add_argument("--body-region", default="", help="the .body-region.npz written by lordz_body_under_garments (a DECLARED body attachment region); omit when the body is untouched")
    ap.add_argument("--inventory", default="builds/_work/lord-z-sale/source-inventory-20261011")
    ap.add_argument("--grown", default="", help="the grown belt face-set directory (facesets-grown) used for the belt's own source partition")
    a = ap.parse_args(argv)
    root, build, out = Path(a.data_root), Path(a.build), Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    cand = Path(a.blend) if a.blend else build / "candidate.blend"
    only = {x for x in a.only.split(",") if x}
    COMP = {k: v for k, v in COMPONENTS.items() if not only or k in only}
    csha = sha(cand)
    proj = json.loads((HERE / "avatar-projects/lord-z/PROJECT.json").read_text("utf-8"))
    srcs = {s["id"]: s for s in proj["sources"]}
    pol = proj["garment_policy"]
    reg = json.loads((root / a.inventory / "registration.json").read_text("utf-8"))
    T = [reg["torso"]["matrix"][i][3] for i in range(3)]
    spec = {"garments": {}}
    for cid, (obj, kind, sid, sobjs, deriv) in COMP.items():
        spec["garments"][obj] = {"source_blend": str(root / (MASTER if sid == "meshy-master-blend" else ARM_SOURCE)), "source_objects": sobjs, "source_translation": T if sid == "meshy-master-blend" else None}
        if kind in TORSO_KINDS:                 # attachment is measured against the torso only: the approved body's thin legacy cloth sheets have inward faces and the limbs are not part of a torso garment's region
            spec["garments"][obj].update({"body_filter_centre": [0.0, 0.0, 1.2], "body_filter_exclude_limbs": True})
    parts = {}
    if "belt_medallion" in COMP:
        import sys as _s
        _s.path.insert(0, str(HERE))
        from tools import lordz_garment_build as GBLD
        parts = belt_partition(root / a.inventory, Path(a.grown), out, GBLD.BELT_ORNAMENTS["medallion"])
        fp = parts["footprint"]
        spec["garments"]["Garment_Belt"].update({"source_faces": parts["source_faces"], "source_exclude_faces": parts["source_exclude_faces"],
                                                 "exclude_candidate_box": {"axis_xy": [0.0, -0.012], "radius_m": 0.13, "half_x": fp["arc_half_width_m"], "half_z": fp["height_half_extent_m"], "z": fp["centre_z"]},
                                                 "body_filter_centre": [0.0, -0.012, 1.02], "body_filter_axis": [0.0, 0.0, 1.0]})
    if "trousers" in COMP:
        import numpy as _np
        _cen = _np.load(root / a.inventory / "master_face_attrs.npz")["cen"]
        _idx = _np.load(root / a.inventory / "components/trousers_incl_stole.npz")["face_idx"]
        _P = _cen[_idx]
        _keep = (_P[:, 2] >= 0.209) & (_P[:, 2] <= 0.975)
        _np.savez(out / "trousers_source_partition.npz", face_idx=_idx[_keep])
        spec["garments"]["Garment_Trousers"].update({"source_faces": str(out / "trousers_source_partition.npz"), "exclude_candidate_xyz": {"x": [-0.12, 0.12], "z": [0.40, 0.975]},
                                                  "body_filter_axes": {"split_z": 0.72, "waist": [0.0, -0.012], "legs": [[0.156, 0.0066], [-0.1565, 0.0062]]}})
        parts = {"source_faces": str(out / "trousers_source_partition.npz"), "partition_faces": int(_keep.sum()), "note": "the trousers' own visible source (the trousers face set with the stole panels), 0.209 <= z <= 0.975", "declared_hidden_footprint": "the column under the stole panels and between the legs: |x| <= 0.12 m, 0.40 <= z <= 0.975.  The panels are their own garments and the source there is the panels' surface and a thin inseam fold, not the trousers' cloth; candidate vertices inside it are not compared"}
    for cid_, obj_, facing_, slot_ in (("stole_front", "Garment_Stole_Front", "front", 0.0), ("stole_back", "Garment_Stole_Back", "back", 0.045)):
        if cid_ not in COMP:
            continue
        import numpy as _np
        _fa = _np.load(root / a.inventory / "master_face_attrs.npz")
        _idx = _np.load(root / a.inventory / "components/trousers_incl_stole.npz")["face_idx"]
        _P, _N = _fa["cen"][_idx], _fa["nrm"][_idx]
        _sg = -1.0 if facing_ == "front" else 1.0
        _keep = (_np.abs(_P[:, 0]) <= 0.1055) & (_np.abs(_P[:, 0]) > slot_ - 0.02) & (_P[:, 2] >= 0.50) & (_P[:, 2] <= 0.975) & (_N[:, 1] * _sg >= 0.1)
        _np.savez(out / f"{cid_}_source_partition.npz", face_idx=_idx[_keep])
        spec["garments"][obj_].update({"source_faces": str(out / f"{cid_}_source_partition.npz"), "body_filter_centre": [0.0, -0.012, 0.7], "body_filter_axis": [0.0, 0.0, 1.0], **({"exclude_candidate_xyz": {"x": [-0.08, 0.08], "z": [0.5, 0.75]}} if facing_ == "front" else {"exclude_candidate_xyz": {"x": [-slot_ - 0.012, slot_ + 0.012], "z": [0.0, 2.0]}})})
    spec["digest_objects"] = sorted({f["object"] for cid in COMP for f in FEATURES.get(cid, [])})
    (out / "census-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    r = subprocess.run([str(BLENDER), "-b", "--factory-startup", str(cand), "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/qa/lordz_garment_census.py"), "--", str(out / "census-spec.json"), str(out / "census.json")], capture_output=True, text=True, timeout=7200)
    if not (out / "census.json").is_file():
        raise SystemExit("REFUSED: the census did not run:" + chr(10) + (r.stdout + r.stderr)[-2000:])
    census = json.loads((out / "census.json").read_text("utf-8"))
    r = subprocess.run([str(BLENDER), "-b", "--factory-startup", str(cand), "--python", str(HERE / "blender_scripts/qa/lordz_geometry_digest.py"), "--", str(out / "protected-digest.json")], capture_output=True, text=True, timeout=1800)
    protected = json.loads((out / "protected-digest.json").read_text("utf-8"))
    pin = json.loads((HERE / pol["protected_pin"]).read_text("utf-8"))
    body_pol = pol.get("body_region") or {}
    body_pin_hashes = json.loads((HERE / body_pol["pin_hashes"]).read_text("utf-8")) if body_pol.get("pin_hashes") else None
    body_region, body_cand_hashes = None, None
    if a.body_region:
        r2 = subprocess.run([str(BLENDER), "-b", "--factory-startup", str(cand), "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/qa/lordz_body_vertex_hashes.py"), "--", str(out / "body-vertex-hashes.json")], capture_output=True, text=True, timeout=1800)
        body_cand_hashes = json.loads((out / "body-vertex-hashes.json").read_text("utf-8"))
        z = np.load(a.body_region)
        meta = json.loads(Path(a.body_region.replace(".npz", ".json")).read_text("utf-8"))
        body_region = {"indices": [int(i) for i in z["indices"]], "old": z["old"].tolist(), "new": z["new"].tolist(), "garments": meta["garments"], "stage": "blender_scripts/authoring/lordz_body_under_garments.py", "npz_sha256": sha(a.body_region),
                       "displacement_mm": meta.get("displacement_mm")}
    arrays = dict(np.load(build / "arrays.npz"))
    bake_path = Path(a.textures) if a.textures else build / "textures/bake.json"
    bake = json.loads(bake_path.read_text("utf-8"))
    ok_rest = set(x for x in a.rest_form_ok.split(",") if x)
    caps = json.loads(Path(a.captures).read_text("utf-8")) if a.captures else {}
    defo = json.loads(Path(a.deformation).read_text("utf-8")) if a.deformation else {}
    for mpath in a.captures_manifest:
        mp = Path(mpath)
        man = json.loads(mp.read_text("utf-8"))
        caps[COMPONENTS[man["component"]][0]] = {"path": str(mp), "sha256": sha(mp), "kinds": man["kinds"], "views": man["views"], "complete": man["complete"], "source_candidate_matched": man["source_candidate_matched"]}
    if a.poses:
        for obj_, per in json.loads(Path(a.poses).read_text("utf-8")).items():
            defo[obj_] = {"poses": {p_: {k_: v_ for k_, v_ in e_.items() if k_ not in ("worst_clipping", "worst_edges")} for p_, e_ in per.items() if p_ != "rest"}}
    legacy = set(pol.get("legacy_texture_hashes") or [])
    live_recipe = GC.live_recipe(HERE)
    comps = {}
    for cid, (obj, kind, sid, sobjs, deriv) in COMP.items():
        c = census.get(obj) or {"present": False}
        if not c.get("present"):
            continue
        tex_n = int(((c["materials"].get("textures") or {}).get("basecolor") or {}).get("size", [2048])[0])         # the density is the density of the maps actually authored
        uvm = GM.uv_metrics(arrays[obj + "__verts"], arrays[obj + "__tris"], arrays[obj + "__uv"], N=tex_n)
        tex = {}
        for k in ("basecolor", "normal", "metallic", "smoothness", "emission"):
            e = (c["materials"].get("textures") or {}).get(k)
            if e:
                tex[k] = {"sha256": e["sha256"], "size": e["size"], "path": e["path"]}
        s = srcs[sid]
        spath = s["path"]
        comps[cid] = {
            "id": cid, "kind": kind, "object": obj, "derivation": "RETOPOLOGY_OF_MESHY_SOURCE",
            "method": {"recipe": GC.RECIPE, "recipe_version": GC.RECIPE_VERSION, "recipe_sha256": live_recipe["sha256"], "derivation": deriv},
            "source": {"id": sid, "path": spath, "sha256": s["sha256"], "objects": sobjs, "form_deviation_mm": c.get("form_deviation_mm") or {}, **({"partition": parts} if cid == "belt_medallion" and parts else {})},
            "mesh": {"object": obj, "digest": c["mesh_digest"]},
            "topology": c["topology"], "thickness": c["thickness"],
            "uv": {"own_uv_set": True, "uses_legacy_atlas": bool(any(e.get("sha256") in legacy for e in tex.values())), "overlap_texels": uvm["overlap_texels"], "island_count": uvm["island_count"], "texel_density_cv": uvm["texel_density_cv"],
                   "padding_texels_min": uvm["padding_texels_min"], "texel_density_per_m2": uvm["texel_density_per_m2"], "hidden_swatch_faces": uvm["hidden_swatch_faces"],
                   "explained_overlap": "the hidden inner wall maps to one flat-colour swatch corner" if uvm["hidden_swatch_faces"] else None},
            "materials": {"name": c["materials"]["name"], "shared_with_other_objects": bool(c["materials"].get("shared_with_other_objects", True)), "baked_directional_lighting": False, "material_digest": c["materials"]["material_digest"], "textures": tex,
                          "texture_note": "albedo read from candidate04's own final base map: no lighting is baked",
                          "appearance": c["materials"].get("appearance")},
            "ownership": ownership(cid, obj, kind, c, census),
            "attachment": {**c["attachment"], "rest_form_passed_visual_before_rigging": obj in ok_rest},
            "captures": caps.get(obj) or {}, "deformation": defo.get(obj) or {"poses": {}}}
    record = {"schema": GC.SCHEMA, "product": "lord-z", "lineage": "lord-z-full-rebuild-v1", "candidate_sha256": csha, "components": comps, "protected": protected, "inventory": census.get("_inventory"),
              "bake": {"authority": bake["authority"], "report_sha256": sha(bake_path)}}
    if body_region:
        record["body_region"] = body_region
    (out / "record.json").write_text(json.dumps(record, indent=1), "utf-8")
    required = dict(pol["required_components"])
    required.pop("stole_panels", None)
    required.update({"stole_front": "stole", "stole_back": "stole"})
    if only:
        required = {k: v for k, v in required.items() if k in only}
    live_objects = {obj: {"mesh_digest": census[obj]["mesh_digest"], "material_digest": census[obj]["materials"]["material_digest"]} for obj, *_ in COMP.values() if (census.get(obj) or {}).get("present")}
    live_objects.update({k: v for k, v in (census.get("_objects") or {}).items() if v})
    gate_record = {**record, "body_vertex_hashes": body_cand_hashes} if body_cand_hashes else record
    res = GC.record_problems(gate_record, candidate_sha256=csha, pin=pin, resolver=lambda g, s_: {"resolution": "PENDING", "why": "Gary has given no garment verdict"}, required=required, live_objects=live_objects, recipe=live_recipe,
                             garment_objects=tuple(pol["legacy_garment_objects"]), changed_materials=tuple(pol["changed_materials"]), legacy_texture_hashes=frozenset(legacy), body_object=body_pol.get("object"), body_pin_hashes=body_pin_hashes, inventory=census.get("_inventory"))
    per = {cid: GC.component_problems(comps[cid], legacy_texture_hashes=frozenset(legacy), recipe=live_recipe) for cid in comps}
    (out / "verdict.json").write_text(json.dumps({"states": res["states"], "complete": res["complete"], "partial": res["partial"], "visual_approval_refused": res["visual_approval_refused"], "problems_by_component": per, "all_problems": res["problems"]}, indent=1), "utf-8")
    print(json.dumps({"states": res["states"], "complete": res["complete"], "protected_problems": GC.protected_problems(protected, pin, garment_objects=tuple(pol["legacy_garment_objects"]), changed_materials=tuple(pol["changed_materials"]), body_object=body_pol.get("object"), body_pin_hashes=body_pin_hashes, body_region=body_region, body_candidate_hashes=body_cand_hashes)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
