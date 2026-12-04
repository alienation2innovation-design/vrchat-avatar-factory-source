"""Driver for the Lord Z garment lane (one Blender writer, stages run in sequence).

    python -m tools.lordz_garment_build tubes --data-root <checkout> --out <new dir>

`tubes` writes the rebuilt forearm cuffs and upper-arm bands (blender_scripts/authoring/lordz_garment_tubes.py) into a NEW blend in <out>; the base (b328e382) and every other file are only read."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BLENDER = Path("C:/Tools/Blender/4.5.12/blender.exe")
BASE = "builds/_work/lord-z-replay-r1/assembly-20260928T213809Z/c5_garment_bind/rigged.blend"
ARM_SOURCE = "builds/_work/lord-z-expedited/2.2.1-arm-extract/arm-source.blend"
BASE_SHA = "b328e3823647d664a506a498e42eacf83237ebe5536e0608994bd9a02f170293"
ROOT_DEFAULT = "C:/Projects/vrchat-avatar-factory"
PROJ = "builds/_vault/appearance/lord-z/astral-diamond-candidate04/projection.json"
COMMON = {"standoff_min_m": 0.0024, "standoff_max_m": 0.0060, "body_smooth_t": 2.0, "body_smooth_th": 2.5, "smooth_t": 1.5, "smooth_th": 2.0, "rmax": 0.095, "clearance_m": 0.0004, "thickness_min_m": 0.0024, "wall_max_m": 0.0036, "rim_segments": 4, "rim_bulge": 0.5, "inset_m": 0.0015, "atlas_px": 2048, "uv_margin_px": 24}


def spec_tubes(root: Path) -> dict:
    cfg = json.loads((root / PROJ).read_text("utf-8"))
    gs = []
    for side, sgn, ci in (("Left", 1, 0), ("Right", -1, 1)):
        c = cfg["cuffs"][ci]
        gs.append({**COMMON, "name": f"Garment_Cuff_{side}", "origin": c["origin"], "axis": c["axis"], "toward_body": [-sgn, 0, 0], "source_blend": str(root / ARM_SOURCE), "source_objects": [f"MeshyCuff_{side}"], "arm_source_objects": [f"MeshyArm_{side}"], "rings": 64, "segments": 96})
        b = cfg["upperarm_allow"][ci]
        gs.append({**COMMON, "name": f"Garment_Armband_{side}", "origin": b["origin"], "axis": b["axis"], "toward_body": [-sgn, 0, 0], "source_blend": str(root / ARM_SOURCE), "source_objects": [f"MeshyBand_{side}"], "arm_source_objects": [f"MeshyArm_{side}"], "rings": 48, "segments": 96,
                   "wall_max_m": 0.0045, "rmax": 0.11, "clamp_ratio": [0.88, 1.12], "smooth_t": 2.0, "smooth_th": 3.0})
    return {"garments": gs, "remove_objects": ["LeftForearmCuff", "RightForearmCuff"]}


def run_materials(base, spec_path, cand, root=None, timeout=3600):
    """The ONLY way a candidate gets its materials (audit P0.5): the spec is rewritten so the stage (1) removes the rejected legacy cuff objects, (2) replaces every material slot of the approved body with one image-free neutral skin material (the c04-on-b328 / Meshy master slots carry rejected clothing painted into the body atlas), and (3) never swaps legacy body images in."""
    spec = json.loads(Path(spec_path).read_text("utf-8"))
    spec.pop("body_underlayer", None)
    spec["neutralize_body"] = {"object": "Beeruz_Body", "skin_reference_image": str(Path(root or ROOT_DEFAULT) / "builds/_work/lord-z-sale/c04-on-b328-20261011e/body_base.png"), "skin_groups": ["Head", "Neck", "LeftHand", "RightHand"], "min_weight": 0.7}
    spec["remove_objects"] = ["LeftForearmCuff", "RightForearmCuff"]
    Path(spec_path).write_text(json.dumps(spec, indent=1), "utf-8")
    return blender(base, "blender_scripts/authoring/lordz_garment_materials.py", spec_path, cand, timeout=timeout)


def blender(base, script, *args, timeout=3600):
    r = subprocess.run([str(BLENDER), "-b", "--factory-startup", str(base), "--python-exit-code", "1", "--python", str(HERE / script), "--", *map(str, args)], capture_output=True, text=True, timeout=timeout)
    return r


def pipeline_tubes(root: Path, out: Path) -> int:
    """geometry (writer) -> extract (read-only) -> bake (host) -> materials (writer) -> candidate.blend.  One Blender at a time."""
    geo = out / "garments-geometry.blend"
    spec = spec_tubes(root)
    (out / "tubes-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    r = blender(root / BASE, "blender_scripts/authoring/lordz_garment_tubes.py", out / "tubes-spec.json", geo)
    if not geo.is_file():
        raise SystemExit("REFUSED: geometry stage failed:\n" + (r.stdout + r.stderr)[-2000:])
    names = [g["name"] for g in spec["garments"]]
    r = blender(geo, "blender_scripts/qa/lordz_garment_extract.py", out / "arrays.npz", ",".join(names))
    if not (out / "arrays.npz").is_file():
        raise SystemExit("REFUSED: extract stage failed:\n" + (r.stdout + r.stderr)[-2000:])
    import tempfile
    c04 = Path(tempfile.gettempdir()) / "geom_c04.npz"
    if not c04.is_file():
        r = blender(root / "builds/_vault/appearance/lord-z/astral-diamond-candidate04/candidate.blend", "blender_scripts/qa/lordz_extract_c04.py", c04)
    from tools import lordz_garment_bake as GB
    rc = GB.main(["--data-root", str(root), "--arrays", str(out / "arrays.npz"), "--geom-c04", str(c04), "--out", str(out / "textures"), "--garments", ",".join(names), "--size", "2048"])
    if rc:
        raise SystemExit("REFUSED: bake failed")
    bake = json.loads((out / "textures/bake.json").read_text("utf-8"))
    rep = root / "builds/_work/lord-z-sale/c04-on-b328-20261011e"
    mspec = {"garments": {n: {"textures": {k: str(out / "textures" / v["path"]) for k, v in bake["garments"][n]["textures"].items()}} for n in names},
             "body_underlayer": {"material": "LB_Beeruz_Body", "images": {"basecolor": str(rep / "body_base.png"), "metallic": str(rep / "body_metal.png"), "roughness": str(rep / "body_roughness.png"), "normal": str(rep / "body_normal.png"), "emission": str(rep / "body_emission.png")}}}
    (out / "materials-spec.json").write_text(json.dumps(mspec, indent=1), "utf-8")
    cand = out / "candidate.blend"
    r = run_materials(geo, out / "materials-spec.json", cand, root)
    if not cand.is_file():
        raise SystemExit("REFUSED: material stage failed:\n" + (r.stdout + r.stderr)[-2000:])
    print(json.dumps({"candidate": str(cand), "garments": names}, indent=1))
    return 0


SHELL_COMMON = {"wall_m": 0.0024, "clearance_m": 0.0004, "bevel_m": 0.0006, "bevel_segments": 3, "min_component_faces": 3000, "fill_hole_sides": 120, "pre_decimate_to": 70000}
ATLAS = {"Garment_Cuff_Left": 2048, "Garment_Cuff_Right": 2048, "Garment_Armband_Left": 2048, "Garment_Armband_Right": 2048, "Garment_Belt": 2048, "Garment_Vest": 4096, "Garment_Trousers": 4096, "Garment_Stole_Front": 2048, "Garment_Stole_Back": 2048}
MASTER_BLEND = "builds/_work/lord-beeruz/0.1.0-meshy-master/lord-beeruz-0.1.0-meshy-master.blend"


def spec_shells(root: Path, inv: Path, grown: Path) -> dict:
    reg = json.loads((inv / "registration.json").read_text("utf-8"))
    T = [reg["torso"]["matrix"][i][3] for i in range(3)]
    g = lambda n: str(grown / f"{n}.npz")
    stole = {"derive_from": "Garment_Trousers", "lift_m": 0.0024, "wall_m": 0.0020, "clearance_m": 0.0004, "bevel_m": 0.0006, "bevel_segments": 3, "smooth_iters": 0, "boundary_smooth_iters": 0, "min_component_faces": 150, "peel_passes": 0, "face_sets": [g("stole_front_center")]}
    return {"master_blend": str(root / MASTER_BLEND), "master_object": "Mesh_0", "master_translation": T, "garments": [
        {**SHELL_COMMON, "name": "Garment_Trousers", "face_sets": [g("trousers_incl_stole")], "target_faces": 12000, "smooth_iters": 260, "boundary_smooth_iters": 60, "clip_z": [0.209, 0.971]},
        {**SHELL_COMMON, "name": "Garment_Belt", "face_sets": [g("belt_band")], "target_faces": 5000, "smooth_iters": 120, "boundary_smooth_iters": 60, "clip_z": [0.968, 1.076], "min_component_faces": 2000},
        {**SHELL_COMMON, "name": "Garment_Vest", "face_sets": [g("vest_and_shoulder_panels"), g("collar_gorget")], "target_faces": 9000, "smooth_iters": 160, "boundary_smooth_iters": 160, "peel_passes": 6},
        {**stole, "name": "Garment_Stole_Front", "prism": {"facing": "front", "polygon_xz": [[0.0, 0.4552], [0.0500, 0.5053], [0.1045, 0.6000], [0.1045, 0.9680], [-0.1045, 0.9680], [-0.1045, 0.6000], [-0.0500, 0.5053]]}},
        {**stole, "name": "Garment_Stole_Back", "prism": {"facing": "back", "polygon_xz": [[0.0425, 0.4975], [0.1046, 0.6015], [0.1046, 0.9680], [-0.1046, 0.9680], [-0.1046, 0.6015], [-0.0425, 0.4975]]}}]}


def pipeline_all(root: Path, out: Path, inv: Path) -> int:
    """tubes (cuffs, bands) -> torso shells (trousers, belt, vest, stole) -> extract -> bake -> materials.  One Blender at a time; every stage writes a NEW file."""
    geo = out / "garments-geometry.blend"
    spec = spec_tubes(root)
    (out / "tubes-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    r = blender(root / BASE, "blender_scripts/authoring/lordz_garment_tubes.py", out / "tubes-spec.json", geo)
    if not geo.is_file():
        raise SystemExit("REFUSED: tube stage failed:" + chr(10) + (r.stdout + r.stderr)[-2000:])
    grown = out / "facesets-grown"
    subprocess.run([sys.executable, "-I", str(HERE / "tools/lordz_garment_facesets.py"), "--inventory", str(inv), "--out", str(grown), "--rings", "14"], check=True, capture_output=True)
    sspec = spec_shells(root, inv, grown)
    (out / "shells-spec.json").write_text(json.dumps(sspec, indent=1), "utf-8")
    allgeo = out / "geometry-all.blend"
    r = blender(geo, "blender_scripts/authoring/lordz_garment_shells.py", out / "shells-spec.json", allgeo, timeout=7200)
    if not allgeo.is_file():
        raise SystemExit("REFUSED: shell stage failed:" + chr(10) + (r.stdout + r.stderr)[-2500:])
    names = [g["name"] for g in spec["garments"]] + [g["name"] for g in sspec["garments"]]
    r = blender(allgeo, "blender_scripts/qa/lordz_garment_extract.py", out / "arrays.npz", ",".join(names))
    if not (out / "arrays.npz").is_file():
        raise SystemExit("REFUSED: extract stage failed:" + chr(10) + (r.stdout + r.stderr)[-2000:])
    import tempfile
    c04 = Path(tempfile.gettempdir()) / "geom_c04.npz"
    if not c04.is_file():
        blender(root / "builds/_vault/appearance/lord-z/astral-diamond-candidate04/candidate.blend", "blender_scripts/qa/lordz_extract_c04.py", c04)
    from tools import lordz_garment_bake as GB
    rc = GB.main(["--data-root", str(root), "--arrays", str(out / "arrays.npz"), "--geom-c04", str(c04), "--out", str(out / "textures"), "--garments", ",".join(names), "--sizes", ",".join(f"{k}={v}" for k, v in ATLAS.items())])
    if rc:
        raise SystemExit("REFUSED: bake failed")
    bake = json.loads((out / "textures/bake.json").read_text("utf-8"))
    rep = root / "builds/_work/lord-z-sale/c04-on-b328-20261011e"
    mspec = {"garments": {n: {"textures": {k: str(out / "textures" / v["path"]) for k, v in bake["garments"][n]["textures"].items()}} for n in names},
             "body_underlayer": {"material": "LB_Beeruz_Body", "images": {"basecolor": str(rep / "body_base.png"), "metallic": str(rep / "body_metal.png"), "roughness": str(rep / "body_roughness.png"), "normal": str(rep / "body_normal.png"), "emission": str(rep / "body_emission.png")}}}
    (out / "materials-spec.json").write_text(json.dumps(mspec, indent=1), "utf-8")
    cand = out / "candidate.blend"
    r = run_materials(allgeo, out / "materials-spec.json", cand, root)
    if not cand.is_file():
        raise SystemExit("REFUSED: material stage failed:" + chr(10) + (r.stdout + r.stderr)[-2000:])
    print(json.dumps({"candidate": str(cand), "garments": names}, indent=1))
    return 0


TORSO_GARMENTS = {
    "vest": {"object": "Garment_Vest", "wall": 0.0025, "uv": {"centre": [0.0, 0.0, 1.2], "bone_distance": ["Spine", "Chest", "UpperChest", "Neck", "LeftShoulder", "RightShoulder", "LeftUpperArm", "RightUpperArm"], "bone_distance_mix": 1.0, "weight_smooth_iters": 25}, "texture_size": 4096},
    "skirt": {"object": "Garment_Trousers_Skirt", "wall": 0.003, "centre": [0.0, -0.012, 0.85], "axis": [0.0, 0.0, 1.0], "fit_radius": 0.035, "cylindrical": True, "ridge_only": 0.004, "max_lift": 0.03, "resolidify": True},
    "leg_l": {"object": "Garment_Trousers_LegL", "wall": 0.003, "centre": [0.156, 0.0066, 0.47], "axis": [0.0, 0.0, 1.0], "fit_radius": 0.035, "cylindrical": True, "ridge_only": 0.004, "max_lift": 0.03, "resolidify": True},
    "leg_r": {"object": "Garment_Trousers_LegR", "wall": 0.003, "centre": [-0.1565, 0.0062, 0.47], "axis": [0.0, 0.0, 1.0], "fit_radius": 0.035, "cylindrical": True, "ridge_only": 0.004, "max_lift": 0.03, "resolidify": True},
    "stole_front": {"object": "Garment_Stole_Front", "wall": 0.0025, "centre": [0.0, -0.012, 0.7], "axis": [0.0, 0.0, 1.0], "fit_radius": 0.03, "cylindrical": True, "ridge_only": 0.004, "max_lift": 0.03, "min_cell_count": 1, "texture_size": 2048,
                    "uv": {"centre": [0.0, -0.012, 0.7], "axis": [0.0, 0.0, 1.0], "margin": 0.008, "planar_uv": {"facing": "front"}, "transfer_mode": "face", "transfer_include": {"contains": ["Hips", "UpperLeg", "LowerLeg"], "min_mean": 0.5}, "final_bone_caps": {"Tail": 0.0, "Shoulder": 0.0}, "final_smooth_iters": 40, "weight_smooth_iters": 25}},
    "stole_back": {"object": "Garment_Stole_Back", "wall": 0.0025, "centre": [0.0, -0.012, 0.7], "axis": [0.0, 0.0, 1.0], "fit_radius": 0.03, "cylindrical": True, "ridge_only": 0.004, "max_lift": 0.03, "min_cell_count": 1, "texture_size": 2048,
                   "uv": {"centre": [0.0, -0.012, 0.7], "axis": [0.0, 0.0, 1.0], "margin": 0.008, "planar_uv": {"facing": "back"}, "transfer_mode": "face", "transfer_include": {"contains": ["Hips", "UpperLeg", "LowerLeg"], "min_mean": 0.5}, "final_bone_caps": {"Tail": 0.0, "Shoulder": 0.0}, "final_smooth_iters": 40, "weight_smooth_iters": 25}},
    "trousers": {"object": "Garment_Trousers", "wall": 0.003, "texture_size": 4608,
                 "uv": {"parts_uv": True, "transfer_mode": "face", "transfer_include": {"contains": ["Hips", "UpperLeg", "LowerLeg", "Foot", "Toe"], "min_mean": 0.5}, "final_bone_caps": {"Tail": 0.0, "Shoulder": 0.0, "Spine": 0.5}, "final_smooth_iters": 40, "weight_smooth_iters": 25,
                        "parts": [{"name": "skirt", "select": {"zmin": 0.72, "zmax": 2.0}, "centre": [0.0, -0.012, 0.85], "axis": [0.0, 0.0, 1.0], "radius_m": 0.17},
                                  {"name": "leg_l", "select": {"zmin": 0.0, "zmax": 0.72, "xmin": 0.0, "xmax": 2.0}, "centre": [0.156, 0.0066, 0.47], "axis": [0.0, 0.0, 1.0], "radius_m": 0.2, "band_m": 0.2},
                                  {"name": "leg_r", "select": {"zmin": 0.0, "zmax": 0.72, "xmin": -2.0, "xmax": 0.0}, "centre": [-0.1565, 0.0062, 0.47], "axis": [0.0, 0.0, 1.0], "radius_m": 0.2, "band_m": 0.2}]}},
    "belt": {"object": "Garment_Belt", "wall": 0.0040, "centre": [0.0, -0.012, 1.02], "axis": [0.0, 0.0, 1.0], "fit_radius": 0.035, "cylindrical": True, "body_behind": True,
             "uv": {"centre": [0.0, -0.012, 1.02], "axis": [0.0, 0.0, 1.0], "cylindrical_uv": {"axis_xy": [0.0, -0.012], "radius_m": 0.13}, "transfer_mode": "face", "transfer_exclude": {"contains": ["Shoulder"], "max": 0.1}, "final_bone_caps": {"UpperLeg": 0.15, "LowerLeg": 0.0, "Shoulder": 0.0}, "final_smooth_iters": 80, "weight_smooth_iters": 25}, "texture_size": 4096},
}


STOLE_PANELS = {"stole_front": {"faceset": "trousers_incl_stole", "facing": "front", "polygon": "0.0613,0.525;0.1045,0.6;0.1045,0.968", "slot": 0.0, "sigma": [9.0, 8.0]},
                "stole_back": {"faceset": "trousers_incl_stole", "facing": "back", "polygon": "0.0425,0.4975;0.1046,0.6015;0.1046,0.968", "slot": 0.045, "sigma": [14.0, 12.0]}}


def _run_field(root: Path, inv: Path, out: Path, key: str) -> Path:
    if key in STOLE_PANELS:
        pn = STOLE_PANELS[key]
        cmd = [sys.executable, "-m", "tools.lordz_panel_field", "--inventory", str(inv), "--faceset", str(inv / "components" / f"{pn['faceset']}.npz"), "--name", key, "--facing", pn["facing"], "--out", str(out / f"{key}-field"), "--polygon", pn["polygon"], "--slot-half-width", str(pn["slot"]), "--percentile", str(pn.get("percentile", 25.0)), "--min-normal-y", "0.3", "--nu", "42", "--dz", "0.005", "--sigma-u-mm", str(pn["sigma"][0]), "--sigma-z-mm", str(pn["sigma"][1])]
        sub = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE))
        if sub.returncode:
            raise SystemExit(f"REFUSED: {key} field failed:" + chr(10) + (sub.stdout + sub.stderr)[-2000:])
        return out / f"{key}-field/{key}_sheet.npz"
    if key in ("skirt", "leg_l", "leg_r"):
        cache = out / "trousers-sheets.json"
        if not cache.is_file():
            cache.write_text(json.dumps({k: str(v) for k, v in _trousers_fields(root, inv, out).items()}), "utf-8")
        return Path(json.loads(cache.read_text("utf-8"))[key])
    if key == "vest":
        cmd = [sys.executable, "-m", "tools.lordz_vest_field", "--inventory", str(inv), "--out", str(out / "vest-field")]
        sheet = out / "vest-field/vest_sheet.npz"
    elif key == "belt":
        grown = out / "facesets-grown"
        if not grown.is_dir():
            subprocess.run([sys.executable, "-I", str(HERE / "tools/lordz_garment_facesets.py"), "--inventory", str(inv), "--out", str(grown), "--rings", "14"], check=True, capture_output=True)
        cmd = [sys.executable, "-m", "tools.lordz_ring_field", "--inventory", str(inv), "--faceset", str(grown / "belt_band.npz"), "--name", "belt", "--out", str(out / "belt-field"), "--zlo", "0.968", "--zhi", "1.076", "--centre", "0,-0.012", "--protrusion-cap-mm", "3", "--support-mm", "25", "--profile-form"]
        sheet = out / "belt-field/belt_sheet.npz"
    else:
        raise SystemExit(f"REFUSED: no field builder for {key}")
    sub = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE))
    if sub.returncode:
        raise SystemExit(f"REFUSED: {key} field failed:" + chr(10) + (sub.stdout + sub.stderr)[-2000:])
    return sheet


TROUSERS_PARTS = {
    "skirt": {"object": "Garment_Trousers_Skirt", "wall": 0.003},
    "leg_l": {"object": "Garment_Trousers_LegL", "wall": 0.003},
    "leg_r": {"object": "Garment_Trousers_LegR", "wall": 0.003},
}


def _trousers_fields(root: Path, inv: Path, out: Path) -> dict:
    """the three structured sheets of the trousers: a flaring pelvis SKIRT (ring field, the cloth hidden under the stole panels takes the panel's radius less its thickness; supported by the trousers' own face set so the tail slot is not bridged) and one star-shaped tube per LEG about a
    centreline that follows the leg (the legs separate at the crotch, so a single ring cannot describe them)."""
    grown = out / "facesets-grown"
    comp = inv / "components"
    sheets = {}
    cmd = [sys.executable, "-m", "tools.lordz_ring_field", "--inventory", str(inv), "--faceset", str(comp / "trousers_excl_stole.npz"), "--fallback-faceset", str(comp / "trousers_incl_stole.npz"), "--support-faceset", str(comp / "trousers_incl_stole.npz"),
           "--name", "skirt", "--out", str(out / "skirt-field"), "--zlo", "0.72", "--zhi", "0.972", "--centre", "0,-0.012", "--protrusion-cap-mm", "3", "--support-mm", "10", "--dphi", "3", "--dz-mm", "4", "--sigma-phi", "6", "--sigma-z", "4", "--column-support", "--widen-cols", "4"]
    sub = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE))
    if sub.returncode:
        raise SystemExit("REFUSED: skirt field failed:" + chr(10) + (sub.stdout + sub.stderr)[-2000:])
    sheets["skirt"] = out / "skirt-field/skirt_sheet.npz"
    for side, key in (("L", "leg_l"), ("R", "leg_r")):
        cmd = [sys.executable, "-m", "tools.lordz_tube_field", "--inventory", str(inv), "--faceset", str(comp / "trousers_excl_stole.npz"), "--name", key, "--side", side, "--out", str(out / f"{key}-field"), "--zlo", "0.215", "--zhi", "0.72", "--support-faceset", str(comp / "trousers_incl_stole.npz"), "--fallback-faceset", str(comp / "trousers_incl_stole.npz"), "--support-mm", "500", "--cut-inner-top", "0.44,-150,-30"]
        sub = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE))
        if sub.returncode:
            raise SystemExit(f"REFUSED: {key} field failed:" + chr(10) + (sub.stdout + sub.stderr)[-2000:])
        sheets[key] = out / f"{key}-field/{key}_sheet.npz"
    return sheets


TROUSERS_FIT = {"Garment_Trousers_Skirt": {"centre": [0.0, -0.012, 0.85]}, "Garment_Trousers_LegL": {"centre": [0.156, 0.0066, 0.47]}, "Garment_Trousers_LegR": {"centre": [-0.1565, 0.0062, 0.47]}}


def trousers_fit(root: Path, src: Path, out: Path) -> int:
    """Lift the trousers parts off the body: the approved body's own trouser shell is the surface under them, so there is NO declared body region here (the body is not touched); the inner wall of each part is lifted radially (a smooth field over azimuth and height) until it clears the body by the clearance."""
    names = list(TROUSERS_FIT)
    rspec = {"garments": names, "centre": [0.0, 0.0, 0.85], "clearance_m": 0.0010, "radius_m": 0.010, "max_push_m": 0.020, "passes": 8, "field_window": 2, "field_gain": 1.05, "cylindrical": names, "radii": {n: 0.035 for n in names},
             "centres": {n: v["centre"] for n, v in TROUSERS_FIT.items()}, "axes": {n: [0.0, 0.0, 1.0] for n in names}}
    (out / "residual-fit-spec.json").write_text(json.dumps(rspec, indent=1), "utf-8")
    dst = out / "trousers-form-fit.blend"
    r = blender(src / "trousers-form.blend", "blender_scripts/authoring/lordz_garment_residual_fit.py", out / "residual-fit-spec.json", dst, timeout=3600)
    (out / "residual-fit-stage.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not dst.is_file():
        raise SystemExit("REFUSED: trousers fit failed:" + chr(10) + (r.stdout + r.stderr)[-2500:])
    print(json.dumps({"trousers_fit": str(dst), "residual_fit": json.loads((out / "trousers-form-fit.blend.residual-fit.json").read_text("utf-8"))}, indent=1)[:2500])
    return 0


def trousers_form(root: Path, inv: Path, out: Path, base: Path | None) -> int:
    """TROUSERS neutral rest form only (no body region, fit, UV, weights, textures): the three field sheets -> Solidify FIXED + Bevel on the approved base."""
    base_blend = base or (root / BASE)
    reg = json.loads((inv / "registration.json").read_text("utf-8"))
    T = [reg["torso"]["matrix"][i][3] for i in range(3)]
    sheets = _trousers_fields(root, inv, out)
    gl = [{**SHELL_COMMON, "name": p["object"], "prebuilt": str(sheets[k]), "wall_m": p["wall"], "outer_lift_m": 0.0, "smooth_iters": 0, "boundary_smooth_iters": 4, "no_fit": True, "outer_proxy": True, "form_only": True} for k, p in TROUSERS_PARTS.items()]
    spec = {"master_blend": str(root / MASTER_BLEND), "master_object": "Mesh_0", "master_translation": T, "garments": gl}
    (out / "trousers-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    geo = out / "trousers-form.blend"
    r = blender(base_blend, "blender_scripts/authoring/lordz_garment_shells.py", out / "trousers-spec.json", geo, timeout=3600)
    (out / "trousers-stage.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not geo.is_file():
        raise SystemExit("REFUSED: trousers form stage failed:" + chr(10) + (r.stdout + r.stderr)[-2500:])
    print(json.dumps({"trousers_form": str(geo)}, indent=1))
    return 0


def torso_form(root: Path, inv: Path, out: Path, base: Path | None, keys=("vest",)) -> int:
    """TORSO garments' neutral rest forms (no UV, weights, textures): structured sheets from the Meshy face sets -> Solidify FIXED + Bevel on the approved base -> ONE declared body attachment region (cumulative against the approved body) -> residual fit.
    `keys` selects the garments built together (their proxies must coexist for the region)."""
    body_npz = out / "body-world.npz"
    base_blend = base or (root / BASE)
    if not body_npz.is_file():
        blender(base_blend, "blender_scripts/qa/lordz_body_dump.py", body_npz)
    reg = json.loads((inv / "registration.json").read_text("utf-8"))
    T = [reg["torso"]["matrix"][i][3] for i in range(3)]
    gl = []
    for k in keys:
        sheet = _run_field(root, inv, out, k)
        t = TORSO_GARMENTS[k]
        gl.append({**SHELL_COMMON, "name": t["object"], "prebuilt": str(sheet), "wall_m": t["wall"], "outer_lift_m": 0.0, "smooth_iters": 0, "boundary_smooth_iters": 4, "no_fit": True, "outer_proxy": True, "form_only": True})
    spec = {"master_blend": str(root / MASTER_BLEND), "master_object": "Mesh_0", "master_translation": T, "garments": gl}
    (out / "torso-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    geo = out / "torso-form.blend"
    r = blender(base_blend, "blender_scripts/authoring/lordz_garment_shells.py", out / "torso-spec.json", geo, timeout=3600)
    (out / "torso-stage.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not geo.is_file():
        raise SystemExit("REFUSED: torso form stage failed:" + chr(10) + (r.stdout + r.stderr)[-2500:])
    names = [TORSO_GARMENTS[k]["object"] for k in keys]
    bspec = {"garments": names, "gap_m": 0.0006, "max_move_m": 0.099, "margin_m": 0.065, "full_near_m": 0.03, "passes": 8, **({"ridge_only_m": 0.004} if all(TORSO_GARMENTS[k].get("ridge_only") for k in keys) else {}), "wall_m": max(TORSO_GARMENTS[k]["wall"] for k in keys), "original_npz": str(body_npz)}
    (out / "body-region-spec.json").write_text(json.dumps(bspec, indent=1), "utf-8")
    geo2 = out / "torso-form-body-region.blend"
    r2 = blender(geo, "blender_scripts/authoring/lordz_body_under_garments.py", out / "body-region-spec.json", geo2, timeout=3600)
    (out / "body-region-stage.log").write_text((r2.stdout or "") + (r2.stderr or ""), "utf-8")
    if not geo2.is_file():
        raise SystemExit("REFUSED: body-region stage failed:" + chr(10) + (r2.stdout + r2.stderr)[-2500:])
    geo2b = geo2
    rspec = {"garments": names, "centre": [0.0, 0.0, 1.2], "clearance_m": 0.0010, "radius_m": 0.010, "max_push_m": 0.012, "passes": 6, "field_window": max(TORSO_GARMENTS[k].get("field_window", 2) for k in keys), "min_cell_count": max(TORSO_GARMENTS[k].get("min_cell_count", 1) for k in keys), "field_gain": 1.05, "cylindrical": [TORSO_GARMENTS[k]["object"] for k in keys if TORSO_GARMENTS[k].get("cylindrical")], "max_total_lift_m": {TORSO_GARMENTS[k]["object"]: TORSO_GARMENTS[k]["max_lift"] for k in keys if TORSO_GARMENTS[k].get("max_lift")}, "radii": {TORSO_GARMENTS[k]["object"]: TORSO_GARMENTS[k]["fit_radius"] for k in keys if TORSO_GARMENTS[k].get("fit_radius")},
             "centres": {TORSO_GARMENTS[k]["object"]: TORSO_GARMENTS[k]["centre"] for k in keys if TORSO_GARMENTS[k].get("centre")}, "axes": {TORSO_GARMENTS[k]["object"]: TORSO_GARMENTS[k]["axis"] for k in keys if TORSO_GARMENTS[k].get("axis")}}
    (out / "residual-fit-spec.json").write_text(json.dumps(rspec, indent=1), "utf-8")
    geo3 = out / "torso-form-fit.blend"
    r3 = blender(geo2b, "blender_scripts/authoring/lordz_garment_residual_fit.py", out / "residual-fit-spec.json", geo3, timeout=3600)
    (out / "residual-fit-stage.log").write_text((r3.stdout or "") + (r3.stderr or ""), "utf-8")
    if not geo3.is_file():
        raise SystemExit("REFUSED: residual-fit stage failed:" + chr(10) + (r3.stdout + r3.stderr)[-2500:])
    final = geo3
    for k in keys:
        if TORSO_GARMENTS[k].get("body_behind"):
            sspec = {"garment": TORSO_GARMENTS[k]["object"], "axis_xy": TORSO_GARMENTS[k]["centre"][:2], "gap_m": 0.0006, "taper_m": 0.06, "max_move_m": bspec["max_move_m"], "original_npz": str(body_npz), "garments": names, "wall_m": bspec["wall_m"], "margin_m": bspec["margin_m"]}
            (out / "slab-spec.json").write_text(json.dumps(sspec, indent=1), "utf-8")
            final = out / "torso-form-final.blend"
            r4 = blender(geo3, "blender_scripts/authoring/lordz_body_behind_ring.py", out / "slab-spec.json", out / "torso-form-final.blend", timeout=3600)
            (out / "slab-stage.log").write_text((r4.stdout or "") + (r4.stderr or ""), "utf-8")
            if not final.is_file():
                raise SystemExit("REFUSED: body-behind-ring stage failed:" + chr(10) + (r4.stdout + r4.stderr)[-2500:])
            # the ring garment is fitted once more against the body as the pull left it (the pull can leave a sloped face where a wedge vertex was capped); only that garment, the others keep their result
            rspec2 = {**rspec, "garments": [TORSO_GARMENTS[k]["object"]], "passes": 6}
            (out / "residual-fit2-spec.json").write_text(json.dumps(rspec2, indent=1), "utf-8")
            final2 = out / "torso-form-final2.blend"
            r5 = blender(final, "blender_scripts/authoring/lordz_garment_residual_fit.py", out / "residual-fit2-spec.json", final2, timeout=3600)
            (out / "residual-fit2-stage.log").write_text((r5.stdout or "") + (r5.stderr or ""), "utf-8")
            if not final2.is_file():
                raise SystemExit("REFUSED: second residual fit failed:" + chr(10) + (r5.stdout + r5.stderr)[-2500:])
            import shutil
            shutil.copyfile(str(final) + ".body-region.npz", str(final2) + ".body-region.npz")
            shutil.copyfile(str(final) + ".body-region.json", str(final2) + ".body-region.json")
            final = final2
    rs = [k for k in keys if TORSO_GARMENTS[k].get("resolidify")]
    if rs:
        rspec3 = {"garments": [{"name": TORSO_GARMENTS[k]["object"], "wall_m": TORSO_GARMENTS[k]["wall"], "centre": TORSO_GARMENTS[k]["centre"], "axis": TORSO_GARMENTS[k]["axis"]} for k in rs]}
        (out / "resolidify-spec.json").write_text(json.dumps(rspec3, indent=1), "utf-8")
        solid = out / "torso-form-solid.blend"
        r6 = blender(final, "blender_scripts/authoring/lordz_resolidify.py", out / "resolidify-spec.json", solid, timeout=3600)
        (out / "resolidify-stage.log").write_text((r6.stdout or "") + (r6.stderr or ""), "utf-8")
        if not solid.is_file():
            raise SystemExit("REFUSED: resolidify failed:" + chr(10) + (r6.stdout + r6.stderr)[-2500:])
    print(json.dumps({"torso_form": str(geo), "with_declared_body_region": str(geo2), "final_form": str(final), "garments": names, "residual_fit": json.loads((out / "torso-form-fit.blend.residual-fit.json").read_text("utf-8")),
                      "body_region": json.loads(((Path(str(final) + ".body-region.json")) if final != geo3 else out / "torso-form-body-region.blend.body-region.json").read_text("utf-8"))}, indent=1))
    return 0


def form_file(src: Path) -> Path:
    """the latest form file of a form build: re-solidified (exact wall) > second fit > fit"""
    for n in ("torso-form-solid.blend", "torso-form-final2.blend", "torso-form-fit.blend"):
        if (src / n).is_file():
            return src / n
    raise SystemExit(f"REFUSED: no form file in {src}")


def trousers_join(root: Path, src: Path, out: Path) -> int:
    """the three fitted trouser parts -> ONE object `Garment_Trousers` (separate shells in one mesh)."""
    spec = {"name": "Garment_Trousers", "parts": [TORSO_GARMENTS[k]["object"] for k in ("skirt", "leg_l", "leg_r")]}
    (out / "join-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    dst = out / "torso-form-fit.blend"
    r = blender(form_file(src), "blender_scripts/authoring/lordz_join_parts.py", out / "join-spec.json", dst, timeout=3600)
    (out / "join-stage.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not dst.is_file():
        raise SystemExit("REFUSED: join failed:" + chr(10) + (r.stdout + r.stderr)[-2500:])
    print(json.dumps({"trousers_joined": str(dst)}, indent=1))
    return 0


def torso_uv(root: Path, src: Path, out: Path, keys) -> int:
    """After the neutral rest form passed visual inspection: own UV layout + weights for the named torso garments, on a NEW copy of the form file (the form stays as it was)."""
    spec = {"garments": [{"name": TORSO_GARMENTS[k]["object"], "method": "ANGLE_BASED", "margin": 0.004, **TORSO_GARMENTS[k]["uv"]} for k in keys], "swatch": [0.995, 0.995]}
    (out / "uv-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    dst = out / "torso-uv.blend"
    r = blender(form_file(src), "blender_scripts/authoring/lordz_garment_uv_weights.py", out / "uv-spec.json", dst, timeout=3600)
    (out / "uv-stage.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not dst.is_file():
        raise SystemExit("REFUSED: uv stage failed:" + chr(10) + (r.stdout + r.stderr)[-2500:])
    print(json.dumps({"torso_uv": str(dst), "report": json.loads((out / "torso-uv.blend.uv-weights.json").read_text("utf-8"))}, indent=1))
    return 0


def torso_textured(root: Path, src: Path, out: Path, keys) -> int:
    """UV'd torso garments -> arrays -> RE-AUTHORED appearance on their own UVs (no projection from the legacy atlas, no nearest-point fallback) -> dedicated PBR materials."""
    names = [TORSO_GARMENTS[k]["object"] for k in keys]
    blend = src / "torso-uv.blend"
    r = blender(blend, "blender_scripts/qa/lordz_garment_extract.py", out / "arrays.npz", ",".join(names))
    if not (out / "arrays.npz").is_file():
        raise SystemExit("REFUSED: extract failed:" + chr(10) + (r.stdout + r.stderr)[-1500:])
    sizes = ",".join(f"{TORSO_GARMENTS[k]['object']}={TORSO_GARMENTS[k]['texture_size']}" for k in keys)
    sub = subprocess.run([sys.executable, "-m", "tools.lordz_garment_author", "--data-root", str(root), "--arrays", str(out / "arrays.npz"), "--out", str(out / "textures"), "--garments", ",".join(names), "--sizes", sizes], capture_output=True, text=True, cwd=str(HERE))
    if sub.returncode:
        raise SystemExit("REFUSED: authoring failed:" + chr(10) + (sub.stdout + sub.stderr)[-2000:])
    bake = json.loads((out / "textures/bake.json").read_text("utf-8"))
    rep = root / "builds/_work/lord-z-sale/c04-on-b328-20261011e"
    mspec = {"garments": {n: {"textures": {k: str(out / "textures" / v["path"]) for k, v in bake["garments"][n]["textures"].items()}} for n in names},
             "body_underlayer": {"material": "LB_Beeruz_Body", "images": {"basecolor": str(rep / "body_base.png"), "metallic": str(rep / "body_metal.png"), "roughness": str(rep / "body_roughness.png"), "normal": str(rep / "body_normal.png"), "emission": str(rep / "body_emission.png")}}}
    (out / "materials-spec.json").write_text(json.dumps(mspec, indent=1), "utf-8")
    cand = out / "torso-textured.blend"
    r = run_materials(blend, out / "materials-spec.json", cand, root)
    if not cand.is_file():
        raise SystemExit("REFUSED: material stage failed:" + chr(10) + (r.stdout + r.stderr)[-2000:])
    print(json.dumps({"torso_textured": str(cand), "authority": bake["authority"]}, indent=1)[:900])
    return 0


BELT_ORNAMENTS = {
    "medallion": {"phi_deg": 0.0, "z": 1.007, "step": 0.0008, "uv_half": 0.08, "mount_r": 0.0305, "mount_height": 0.0015,
                  "disc_r": 0.029, "disc_h": 0.0022, "ring_in": 0.0205, "ring_out": 0.0275, "ring_h": 0.0042, "dish_depth": 0.0012, "dome_r": 0.0185, "dome_h": 0.0022,
                  "wings": {"cx": 0.047, "a": 0.021, "b": 0.0055, "h": 0.0028, "bead_x": 0.0675, "bead_y": -0.004, "bead_r": 0.0048, "bead_h": 0.0042}},
    "border": {"z_top": 1.0705, "z_bottom": 0.9765, "r_top": 0.0017, "r_bottom": 0.0034},
}


def gold_maps(root: Path, out: Path) -> dict:
    """Dedicated PBR maps for the gold parts, from the approved art tile and candidate04's own channel rules: the mean of the gold pixels gives the base colour, metallic and smoothness follow the rules (gold -> metallic 190, smoothness 35 + 115).  Flat tangent normal."""
    import numpy as np
    from PIL import Image
    from tools import lordz_candidate04_replay as RP
    Image.MAX_IMAGE_PIXELS = None
    mf = json.loads((root / RP.MANIFEST).read_text("utf-8"))
    art = np.asarray(Image.open(root / mf["files"]["art"]["vault_path"]).convert("RGB")).astype(float)
    r, g, b = art[..., 0], art[..., 1], art[..., 2]
    green = np.clip((g - r) / 70, 0, 1) * np.clip((g - b) / 60, 0, 1)
    gold = np.clip((r - b) / 80, 0, 1) * np.clip((g - b) / 60, 0, 1) * (1 - green)
    sel = gold > 0.9
    col = np.rint(art[sel].mean(axis=0)).astype("uint8")
    out.mkdir(parents=True, exist_ok=True)
    N = 256
    res = {"gold_pixels": int(sel.sum()), "base_colour": [int(c) for c in col]}
    for key, arr in (("basecolor", np.tile(col, (N, N, 1))), ("normal", np.tile(np.array([128, 128, 255], np.uint8), (N, N, 1))), ("metallic", np.full((N, N), 190, np.uint8)), ("smoothness", np.full((N, N), 150, np.uint8))):
        f = out / f"gold_{key}.png"
        Image.fromarray(arr).save(f)
        res[key] = str(f)
    return res


def housing_maps(root: Path, out: Path, M: dict) -> dict:
    """Dedicated maps for the medallion housing: gold everywhere, and in the dish the approved diamond emblem (art tile, candidate04's channel rules: gold -> metallic, green -> emission) at half the repeat's size, on the housing's own flat top UV (local x, y over +-uv_half).  No leaf pixels exist in the art tile."""
    import numpy as np
    from PIL import Image
    from tools import lordz_candidate04_replay as RP
    from tools import lordz_garment_author as GA
    Image.MAX_IMAGE_PIXELS = None
    mf = json.loads((root / RP.MANIFEST).read_text("utf-8"))
    art = np.asarray(Image.open(root / mf["files"]["art"]["vault_path"]).convert("RGB"))
    gold = gold_maps(root, out / "housing-gold-ref")
    N, half = 2048, M["uv_half"]
    jj, ii = np.mgrid[0:N, 0:N]
    u = (ii + 0.5) / N
    v = 1.0 - (jj + 0.5) / N
    x = ((u - 0.03) / 0.94) * 2 * half - half
    y = ((v - 0.03) / 0.94) * 2 * half - half
    dish = np.hypot(x, y) < M["ring_in"] - 0.0006
    eh = 0.048
    eu = np.clip(0.5 + x / (eh * 0.065 / 0.09), 0, 1)
    ev = np.clip(0.5 - y / eh, 0, 1)
    emb = np.rint(RP.bilinear(art, eu.ravel() * 0.25, ev.ravel() * 0.25)).clip(0, 255).astype("uint8").reshape(N, N, 3)
    gcol = np.array(gold["base_colour"], np.uint8)
    base = np.where(dish[..., None], emb, gcol[None, None, :])
    em, me, sm = GA.channels(base.reshape(-1, 3))
    em = np.rint(em).clip(0, 255).astype("uint8").reshape(N, N, 3) * dish[..., None]
    metal = np.where(dish, np.rint(me).clip(0, 255).reshape(N, N), 190).astype("uint8")
    smooth = np.where(dish, np.rint(sm).clip(0, 255).reshape(N, N), 150).astype("uint8")
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for key, arr in (("basecolor", base), ("emission", em), ("metallic", metal), ("smoothness", smooth), ("normal", np.tile(np.array([128, 128, 255], np.uint8), (N, N, 1)))):
        f = out / f"housing_{key}.png"
        Image.fromarray(arr).save(f)
        res[key] = str(f)
    return res


def belt_ornaments(root: Path, src: Path, out: Path) -> int:
    """The belt assembly's separately owned parts (mount, medallion housing, gold borders) on the FINAL textured belt band."""
    maps = gold_maps(root, out / "ornament-textures")
    spec = {"belt": "Garment_Belt", "axis_xy": [0.0, -0.012], "radius_m": 0.13, **BELT_ORNAMENTS, "textures": {"default": {k: maps[k] for k in ("basecolor", "normal", "metallic", "smoothness")}, "Ornament_Belt_Medallion": housing_maps(root, out / "ornament-textures", BELT_ORNAMENTS["medallion"])}}
    (out / "ornament-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    dst = out / "belt-assembly.blend"
    r = blender(src / "torso-textured.blend", "blender_scripts/authoring/lordz_belt_ornaments.py", out / "ornament-spec.json", dst, timeout=3600)
    (out / "ornament-stage.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not dst.is_file():
        raise SystemExit("REFUSED: belt ornament stage failed:" + chr(10) + (r.stdout + r.stderr)[-2500:])
    print(json.dumps({"belt_assembly": str(dst), "maps": {k: v for k, v in maps.items() if k in ("gold_pixels", "base_colour")}}, indent=1))
    return 0


def trousers_all(root: Path, inv: Path, out: Path) -> int:
    """the trousers end to end, each stage into its own subdirectory: three part forms (skirt, left leg, right leg) with the declared ridge-only body region and fit -> join into ONE object -> own UVs (packed islands) and weights -> re-authored appearance."""
    steps = []
    for stage, sub, extra, prev in (("torso-form", "form", ["--garments", "skirt,leg_l,leg_r"], None), ("trousers-join", "join", [], "form"), ("torso-uv", "uv", ["--garments", "trousers"], "join"), ("torso-textured", "tex", ["--garments", "trousers"], "uv")):
        cmd = [sys.executable, "-m", "tools.lordz_garment_build", stage, "--data-root", str(root), "--out", str(out / sub), "--inventory", str(inv.relative_to(root))] + extra
        if prev:
            cmd += ["--from-build", str(out / prev)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE))
        (out / f"{sub}.log").write_text(r.stdout + r.stderr, "utf-8")
        if r.returncode:
            raise SystemExit(f"REFUSED: trousers stage {stage} failed:" + chr(10) + (r.stdout + r.stderr)[-1500:])
        steps.append(stage)
    print(json.dumps({"trousers": str(out / "tex/torso-textured.blend"), "stages": steps}, indent=1))
    return 0


def stole_all(root: Path, inv: Path, out: Path) -> int:
    """the stole front and back panels end to end: structured panel sheets with the ridge-only body region and fit -> own planar UVs and weights -> re-authored appearance."""
    steps = []
    for stage, sub, extra, prev in (("torso-form", "form", ["--garments", "stole_front,stole_back"], None), ("torso-uv", "uv", ["--garments", "stole_front,stole_back"], "form"), ("torso-textured", "tex", ["--garments", "stole_front,stole_back"], "uv")):
        cmd = [sys.executable, "-m", "tools.lordz_garment_build", stage, "--data-root", str(root), "--out", str(out / sub), "--inventory", str(inv.relative_to(root))] + extra
        if prev:
            cmd += ["--from-build", str(out / prev)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE))
        (out / f"{sub}.log").write_text(r.stdout + r.stderr, "utf-8")
        if r.returncode:
            raise SystemExit(f"REFUSED: stole stage {stage} failed:" + chr(10) + (r.stdout + r.stderr)[-1500:])
        steps.append(stage)
    print(json.dumps({"stole": str(out / "tex/torso-textured.blend"), "stages": steps}, indent=1))
    return 0


def cuff_proto(root: Path, out: Path, base: Path | None = None) -> int:
    """The forearm cuffs from their DESIGN CARD (avatar-projects/lord-z/designs/cuff.json), geometry-only: hidden base band + modeled rings and edge rims + placeholder gems + pale wrap, all owned objects with rigid LowerArm weights (blender_scripts/authoring/lordz_cuff_assembly.py), then the materials stage (flat placeholder colours stay; the body's legacy clothing slots are neutralized and the rejected legacy cuffs removed).  Appearance is NOT authored here (candidate04 is PENDING)."""
    meas = root / "builds/_work/lord-z-sale/cuff-source-measure-20261012/src"
    spec = {"card": str(HERE / "avatar-projects/lord-z/designs/cuff.json"), "measure_prefix": str(meas), "remove_objects": ["LeftForearmCuff", "RightForearmCuff"]}
    (out / "cuff-assembly-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    form = out / "cuffs-form.blend"
    r = blender(base or (root / BASE), "blender_scripts/authoring/lordz_cuff_assembly.py", out / "cuff-assembly-spec.json", form, timeout=7200)
    (out / "cuff-assembly.log").write_text(r.stdout + r.stderr, "utf-8")
    if not form.is_file():
        raise SystemExit("REFUSED: cuff assembly failed:" + chr(10) + (r.stdout + r.stderr)[-2500:])
    (out / "materials-spec.json").write_text(json.dumps({"garments": {}}, indent=1), "utf-8")
    cand = out / "cuffs-checkpoint.blend"
    r = run_materials(form, out / "materials-spec.json", cand, root)
    if not cand.is_file():
        raise SystemExit("REFUSED: material stage failed:" + chr(10) + (r.stdout + r.stderr)[-2000:])
    import shutil
    shutil.copyfile(str(form) + ".owned.json", str(cand) + ".owned.json")
    shutil.copyfile(str(form) + ".report.json", str(cand) + ".assembly-report.json")
    print(json.dumps({"cuffs": str(cand), "owned": json.loads(Path(str(cand) + ".owned.json").read_text("utf-8"))}, indent=1)[:700])
    return 0


def belt_all(root: Path, inv: Path, out: Path) -> int:
    """the belt assembly end to end, each stage into its own subdirectory: form (with the vest, which shares the declared body region) -> own UVs and weights -> re-authored appearance -> mount, medallion housing and gold borders."""
    steps = []
    for stage, sub, extra in (("torso-form", "form", ["--garments", "vest,belt"]), ("torso-uv", "uv", ["--garments", "belt"]), ("torso-textured", "tex", ["--garments", "belt"]), ("belt-ornaments", "ornaments", [])):
        d = out / sub
        cmd = [sys.executable, "-m", "tools.lordz_garment_build", stage, "--data-root", str(root), "--out", str(d), "--inventory", str(inv.relative_to(root))] + extra
        prev = {"torso-uv": "form", "torso-textured": "uv", "belt-ornaments": "tex"}.get(stage)
        if prev:
            cmd += ["--from-build", str(out / prev)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE))
        (out / f"{sub}.log").write_text(r.stdout + r.stderr, "utf-8")
        if r.returncode:
            raise SystemExit(f"REFUSED: belt assembly stage {stage} failed:" + chr(10) + (r.stdout + r.stderr)[-1500:])
        steps.append(stage)
    print(json.dumps({"belt_assembly": str(out / "ornaments/belt-assembly.blend"), "stages": steps}, indent=1))
    return 0


def vest_form(root: Path, inv: Path, out: Path, base: Path | None, use_host_lift: bool = False) -> int:
    return torso_form(root, inv, out, base, ("vest",))


def tubes_form(root: Path, out: Path) -> int:
    """Cuffs and armbands: structured tube solids (grid projection), rest form only, on the approved base.  Thickness and rim parameters are the CHECKPOINT values (2.4 mm walls were measured thinner than the 2.0 mm minimum at the rims)."""
    spec = spec_tubes(root)
    for g in spec["garments"]:
        g.update({"thickness_min_m": 0.0034, "wall_max_m": 0.0046, "rim_segments": 8, "rim_bulge": 0.9, "smooth_t": 0.6, "smooth_th": 1.2, "standoff_max_m": 0.0095, "standoff_axial_only": True, "body_smooth_t": 2.5, "body_smooth_th": 3.0, "fourier_tube": True, "fourier_cover": 98.0, "clearance_m": 0.0035})
    (out / "tubes-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    geo = out / "tubes-form.blend"
    r = blender(root / BASE, "blender_scripts/authoring/lordz_garment_tubes.py", out / "tubes-spec.json", geo)
    (out / "tubes-stage.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not geo.is_file():
        raise SystemExit("REFUSED: tube stage failed:" + chr(10) + (r.stdout + r.stderr)[-2000:])
    print(json.dumps({"tubes_form": str(geo)}, indent=1))
    return 0


def tubes_textured(root: Path, src: Path, out: Path) -> int:
    """tube form (own analytic UVs, weights from the approved body) -> arrays -> RE-AUTHORED appearance -> dedicated PBR materials."""
    names = ["Garment_Cuff_Left", "Garment_Cuff_Right", "Garment_Armband_Left", "Garment_Armband_Right"]
    blend = src / "tubes-form.blend"
    r = blender(blend, "blender_scripts/qa/lordz_garment_extract.py", out / "arrays.npz", ",".join(names))
    if not (out / "arrays.npz").is_file():
        raise SystemExit("REFUSED: extract failed:" + chr(10) + (r.stdout + r.stderr)[-1500:])
    sub = subprocess.run([sys.executable, "-m", "tools.lordz_garment_author", "--data-root", str(root), "--arrays", str(out / "arrays.npz"), "--out", str(out / "textures"), "--garments", ",".join(names), "--sizes", ",".join(f"{n}=2048" for n in names)], capture_output=True, text=True, cwd=str(HERE))
    if sub.returncode:
        raise SystemExit("REFUSED: authoring failed:" + chr(10) + (sub.stdout + sub.stderr)[-2000:])
    bake = json.loads((out / "textures/bake.json").read_text("utf-8"))
    rep = root / "builds/_work/lord-z-sale/c04-on-b328-20261011e"
    mspec = {"garments": {n: {"textures": {k: str(out / "textures" / v["path"]) for k, v in bake["garments"][n]["textures"].items()}} for n in names},
             "body_underlayer": {"material": "LB_Beeruz_Body", "images": {"basecolor": str(rep / "body_base.png"), "metallic": str(rep / "body_metal.png"), "roughness": str(rep / "body_roughness.png"), "normal": str(rep / "body_normal.png"), "emission": str(rep / "body_emission.png")}}}
    (out / "materials-spec.json").write_text(json.dumps(mspec, indent=1), "utf-8")
    cand = out / "tubes-textured.blend"
    r = run_materials(blend, out / "materials-spec.json", cand, root)
    if not cand.is_file():
        raise SystemExit("REFUSED: material stage failed:" + chr(10) + (r.stdout + r.stderr)[-2000:])
    print(json.dumps({"tubes_textured": str(cand)}, indent=1))
    return 0


def collar_form(root: Path, inv: Path, out: Path, base: Path | None) -> int:
    """COLLAR neutral rest form only: cylindrical band field from the Meshy collar face set -> Solidify FIXED + Bevel; `base` may be the vest's final form file so both garments stand in one file."""
    sub = subprocess.run([sys.executable, "-m", "tools.lordz_collar_field", "--inventory", str(inv), "--out", str(out / "collar-field")], capture_output=True, text=True, cwd=str(HERE))
    if sub.returncode:
        raise SystemExit("REFUSED: collar field failed:" + chr(10) + (sub.stdout + sub.stderr)[-2000:])
    reg = json.loads((inv / "registration.json").read_text("utf-8"))
    T = [reg["torso"]["matrix"][i][3] for i in range(3)]
    spec = {"master_blend": str(root / MASTER_BLEND), "master_object": "Mesh_0", "master_translation": T,
            "garments": [{**SHELL_COMMON, "name": "Garment_Collar", "prebuilt": str(out / "collar-field/collar_sheet.npz"), "wall_m": 0.003, "outer_lift_m": 0.0, "smooth_iters": 0, "boundary_smooth_iters": 4, "no_fit": True, "outer_proxy": True, "form_only": True}]}
    (out / "collar-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    geo = out / "collar-form.blend"
    r = blender(base or (root / BASE), "blender_scripts/authoring/lordz_garment_shells.py", out / "collar-spec.json", geo, timeout=3600)
    (out / "collar-stage.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not geo.is_file():
        raise SystemExit("REFUSED: collar form stage failed:" + chr(10) + (r.stdout + r.stderr)[-2500:])
    print(json.dumps({"collar_form": str(geo), "field": json.loads((out / "collar-field/collar_sheet.json").read_text("utf-8"))}, indent=1))
    return 0


def vest_textured(root: Path, src: Path, out: Path) -> int:
    """UV'd vest -> arrays -> RE-AUTHORED appearance on its own UVs (no projection from the legacy atlas) -> dedicated PBR material."""
    blend = src / "vest-uv.blend"
    r = blender(blend, "blender_scripts/qa/lordz_garment_extract.py", out / "arrays.npz", "Garment_Vest")
    if not (out / "arrays.npz").is_file():
        raise SystemExit("REFUSED: extract failed:" + chr(10) + (r.stdout + r.stderr)[-1500:])
    sub = subprocess.run([sys.executable, "-m", "tools.lordz_garment_author", "--data-root", str(root), "--arrays", str(out / "arrays.npz"), "--out", str(out / "textures"), "--garments", "Garment_Vest", "--sizes", "Garment_Vest=4096"], capture_output=True, text=True, cwd=str(HERE))
    if sub.returncode:
        raise SystemExit("REFUSED: authoring failed:" + chr(10) + (sub.stdout + sub.stderr)[-2000:])
    bake = json.loads((out / "textures/bake.json").read_text("utf-8"))
    rep = root / "builds/_work/lord-z-sale/c04-on-b328-20261011e"
    mspec = {"garments": {"Garment_Vest": {"textures": {k: str(out / "textures" / v["path"]) for k, v in bake["garments"]["Garment_Vest"]["textures"].items()}}},
             "body_underlayer": {"material": "LB_Beeruz_Body", "images": {"basecolor": str(rep / "body_base.png"), "metallic": str(rep / "body_metal.png"), "roughness": str(rep / "body_roughness.png"), "normal": str(rep / "body_normal.png"), "emission": str(rep / "body_emission.png")}}}
    (out / "materials-spec.json").write_text(json.dumps(mspec, indent=1), "utf-8")
    cand = out / "vest-textured.blend"
    r = run_materials(blend, out / "materials-spec.json", cand, root)
    if not cand.is_file():
        raise SystemExit("REFUSED: material stage failed:" + chr(10) + (r.stdout + r.stderr)[-2000:])
    print(json.dumps({"vest_textured": str(cand), "authority": bake["authority"]}, indent=1)[:900])
    return 0


def vest_uv(root: Path, src: Path, out: Path) -> int:
    """After the vest's neutral rest form passed visual inspection: own UV layout + weights on the form-with-body-region file (a NEW file; the form stays as it was)."""
    spec = {"garments": [{"name": "Garment_Vest", "method": "ANGLE_BASED", "margin": 0.004, "centre": [0.0, 0.0, 1.2], "weight_smooth_iters": 25, "bone_distance": ["Spine", "Chest", "UpperChest", "Neck", "LeftShoulder", "RightShoulder", "LeftUpperArm", "RightUpperArm"], "bone_distance_mix": 1.0}], "swatch": [0.995, 0.995]}
    (out / "uv-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    dst = out / "vest-uv.blend"
    r = blender(src / "vest-form-fit.blend", "blender_scripts/authoring/lordz_garment_uv_weights.py", out / "uv-spec.json", dst, timeout=3600)
    (out / "uv-stage.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    if not dst.is_file():
        raise SystemExit("REFUSED: uv stage failed:" + chr(10) + (r.stdout + r.stderr)[-2500:])
    print(json.dumps({"vest_uv": str(dst), "report": json.loads((out / "vest-uv.blend.uv-weights.json").read_text("utf-8"))}, indent=1))
    return 0


def rebake(root: Path, src: Path, out: Path) -> int:
    """Reuse an existing build's geometry (geometry-all.blend + arrays.npz): bake textures again with the current matcher and write a NEW candidate.  The geometry file is only read."""
    import shutil
    import tempfile
    names = [n for n in ATLAS if (src / "textures" / f"{n}_basecolor.png").is_file()]
    shutil.copy2(src / "arrays.npz", out / "arrays.npz")
    c04 = Path(tempfile.gettempdir()) / "geom_c04.npz"
    if not c04.is_file():
        blender(root / "builds/_vault/appearance/lord-z/astral-diamond-candidate04/candidate.blend", "blender_scripts/qa/lordz_extract_c04.py", c04)
    from tools import lordz_garment_bake as GB
    rc = GB.main(["--data-root", str(root), "--arrays", str(out / "arrays.npz"), "--geom-c04", str(c04), "--out", str(out / "textures"), "--garments", ",".join(names), "--sizes", ",".join(f"{k}={v}" for k, v in ATLAS.items())])
    if rc:
        raise SystemExit("REFUSED: bake failed")
    bake = json.loads((out / "textures/bake.json").read_text("utf-8"))
    rep = root / "builds/_work/lord-z-sale/c04-on-b328-20261011e"
    mspec = {"garments": {n: {"textures": {k: str(out / "textures" / v["path"]) for k, v in bake["garments"][n]["textures"].items()}} for n in names},
             "body_underlayer": {"material": "LB_Beeruz_Body", "images": {"basecolor": str(rep / "body_base.png"), "metallic": str(rep / "body_metal.png"), "roughness": str(rep / "body_roughness.png"), "normal": str(rep / "body_normal.png"), "emission": str(rep / "body_emission.png")}}}
    (out / "materials-spec.json").write_text(json.dumps(mspec, indent=1), "utf-8")
    cand = out / "candidate.blend"
    r = run_materials(src / "geometry-all.blend", out / "materials-spec.json", cand, root)
    if not cand.is_file():
        raise SystemExit("REFUSED: material stage failed:" + chr(10) + (r.stdout + r.stderr)[-2000:])
    print(json.dumps({"candidate": str(cand), "garments": names, "geometry_from": str(src / "geometry-all.blend")}, indent=1))
    return 0


def _without_scratch(args, new_out):
    """the argument list with --scratch / --scratch-quota-gb removed and --out pointing at the scratch trial directory"""
    res, skip = [], False
    for i, x in enumerate(args):
        if skip:
            skip = False
            continue
        if x == "--scratch":
            continue
        if x == "--scratch-quota-gb":
            skip = True
            continue
        if x == "--out":
            res += ["--out", new_out]
            skip = True
            continue
        res.append(x)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tubes", "pipeline-tubes", "pipeline-all", "rebake", "vest-form", "vest-uv", "vest-textured", "collar-form", "tubes-form", "tubes-textured", "torso-form", "torso-uv", "torso-textured", "belt-ornaments", "belt-all", "trousers-form", "trousers-fit", "trousers-join", "trousers-all", "stole-all", "cuff-proto"])
    ap.add_argument("--from-build", default="")
    ap.add_argument("--garments", default="vest", help="torso-form: comma list of garments built together (vest, belt)")
    ap.add_argument("--inventory", default="builds/_work/lord-z-sale/source-inventory-20261011")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", action=argparse.BooleanOptionalAction, default=True, help="DEFAULT (retention policy 2026-10-14; --no-scratch writes --out as given, for the single reported candidate): run as a disposable trial: --out is placed under the scratch root (Windows Temp), refused unless 20 GB stay free after its quota, and promoted only by tools.scratch_lifecycle")
    ap.add_argument("--scratch-quota-gb", type=float, default=2.0)
    a = ap.parse_args(argv)
    root, out = Path(a.data_root), Path(a.out)
    from factory.avatar import garment_schedule as _GS
    _GS.refuse_if_blocked(HERE / "avatar-projects/lord-z/PROJECT.json", a.stage, tuple(x for x in a.garments.split(",") if x))     # an open rejection blocks the other components BEFORE any work or any directory is made
    if a.scratch:
        from tools import scratch_lifecycle as sl
        sl.check_launch(sl.default_scratch_root(), int(a.scratch_quota_gb * sl.GB))
        out = sl.default_scratch_root() / out.name
        if out.exists():
            raise SystemExit(f"REFUSED: scratch trial {out} exists")
        rc = main(_without_scratch(list(argv if argv is not None else sys.argv[1:]), str(out)))
        sl.enforce_quota(out, int(a.scratch_quota_gb * sl.GB))
        return rc
    out.mkdir(parents=True, exist_ok=True)
    import hashlib
    h = hashlib.sha256((root / BASE).read_bytes()).hexdigest()
    if h != BASE_SHA:
        raise SystemExit("REFUSED: the geometry base does not hash to b328e382")
    if a.stage == "pipeline-tubes":
        return pipeline_tubes(root, out)
    if a.stage == "cuff-proto":
        return cuff_proto(root, out, Path(a.from_build) if a.from_build else None)
    if a.stage == "stole-all":
        return stole_all(root, root / a.inventory, out)
    if a.stage == "trousers-all":
        return trousers_all(root, root / a.inventory, out)
    if a.stage == "trousers-join":
        return trousers_join(root, Path(a.from_build), out)
    if a.stage == "trousers-fit":
        return trousers_fit(root, Path(a.from_build), out)
    if a.stage == "trousers-form":
        return trousers_form(root, root / a.inventory, out, Path(a.from_build) if a.from_build else None)
    if a.stage == "belt-all":
        return belt_all(root, root / a.inventory, out)
    if a.stage == "belt-ornaments":
        return belt_ornaments(root, Path(a.from_build), out)
    if a.stage == "torso-uv":
        return torso_uv(root, Path(a.from_build), out, tuple(a.garments.split(",")))
    if a.stage == "torso-textured":
        return torso_textured(root, Path(a.from_build), out, tuple(a.garments.split(",")))
    if a.stage == "torso-form":
        return torso_form(root, root / a.inventory, out, Path(a.from_build) if a.from_build else None, tuple(a.garments.split(",")))
    if a.stage == "tubes-textured":
        return tubes_textured(root, Path(a.from_build), out)
    if a.stage == "tubes-form":
        return tubes_form(root, out)
    if a.stage == "collar-form":
        return collar_form(root, root / a.inventory, out, Path(a.from_build) if a.from_build else None)
    if a.stage == "vest-textured":
        return vest_textured(root, Path(a.from_build), out)
    if a.stage == "vest-uv":
        return vest_uv(root, Path(a.from_build), out)
    if a.stage == "vest-form":
        return vest_form(root, (root / a.inventory), out, Path(a.from_build) if a.from_build else None)
    if a.stage == "rebake":
        return rebake(root, Path(a.from_build), out)
    if a.stage == "pipeline-all":
        return pipeline_all(root, out, root / a.inventory)
    spec = spec_tubes(root)
    (out / "tubes-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    dest = out / "garments-geometry.blend"
    if dest.exists():
        raise SystemExit(f"REFUSED: {dest} exists; builds are immutable, choose a new --out")
    r = subprocess.run([str(BLENDER), "-b", "--factory-startup", str(root / BASE), "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/authoring/lordz_garment_tubes.py"), "--", str(out / "tubes-spec.json"), str(dest)], capture_output=True, text=True, timeout=1800)
    if not dest.is_file():
        raise SystemExit("REFUSED: the garment writer did not produce a file:\n" + (r.stdout + r.stderr)[-2500:])
    print(json.dumps(json.loads(Path(str(dest) + ".report.json").read_text("utf-8")), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
