"""GATE-M1B-LANDMARKS review pack — the landmarks-2.0.0 vocabulary.

Two stages in one file (the established qa pattern):

  1. HOST:   python blender_scripts/authoring/qa_face_landmarks.py prepare
  2. RENDER: blender --background --factory-startup --python \
                 blender_scripts/authoring/qa_face_landmarks.py -- render

Output: builds/_review/m1b-s2-landmarks/ — colored landmark-group
overlays (full face + per-region close-ups), the virtual mandible
hinge axis, the facial midline, the symmetry-pair proof view,
wireframe+landmarks, `landmarks-summary.json`, REVIEW.md with the
color legend. NOTHING here modifies canonical data; the vocabulary is
purely additive and skelfit provably ignores it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
sys.path.insert(0, str(REPO_ROOT / "blender_scripts" / "authoring"))

try:
    import bpy  # noqa: F401
except ImportError:
    bpy = None

from builder.v2 import base_data, face_landmarks  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "m1b-s2-landmarks"

# group -> (color RGBA, member-set prefix list)
GROUPS = {
    "eyelids": ((0.05, 0.85, 0.90, 1.0),
                ("eyelid_upper", "eyelid_lower")),
    "eye_corners": ((0.15, 0.35, 0.95, 1.0),
                    ("eye_inner_corner", "eye_outer_corner")),
    "brow": ((0.60, 0.20, 0.90, 1.0),
             ("brow_inner", "brow_mid", "brow_outer")),
    "cheek": ((0.10, 0.80, 0.20, 1.0),
              ("cheekbone", "cheek_fullness")),
    "nasolabial": ((0.45, 0.95, 0.30, 1.0),
                   ("nasolabial_upper", "nasolabial_lower")),
    "nose": ((0.95, 0.90, 0.05, 1.0),
             ("nose_bridge", "nose_root", "nose_tip", "columella",
              "nostril", "alar")),
    "mouth": ((0.95, 0.10, 0.10, 1.0),
              ("lip_upper", "lip_lower", "lip_upper_center",
               "lip_lower_center", "philtrum")),
    "mouth_corners": ((0.95, 0.55, 0.05, 1.0), ("mouth_corner",)),
    "jaw": ((1.00, 0.80, 0.10, 1.0),
            ("jaw_hinge", "gonial", "chin")),
    "ears": ((0.10, 0.75, 0.70, 1.0),
             ("ear_base", "ear_top", "ear_bottom", "ear_front",
              "ear_back")),
    "frames": ((0.85, 0.85, 0.85, 1.0),
               ("facial_midline", "forehead")),
}
MARKER_R = 0.0016
PAIR_COLOR_L = (0.10, 0.55, 0.95, 1.0)
PAIR_COLOR_R = (0.95, 0.45, 0.10, 1.0)


def parse_out(argv):
    out = DEFAULT_OUT
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    resolved = out.resolve()
    canonical = base_data.PRODUCTION_BASE_DIR.resolve()
    if canonical == resolved or canonical in resolved.parents:
        raise SystemExit("refusing to write a review pack into canonical data")
    return resolved


def group_of(name: str) -> str:
    stem = name[:-2] if name.endswith((".L", ".R")) else name
    for gname, (_, prefixes) in GROUPS.items():
        if stem in prefixes:
            return gname
    return "frames"


def prepare(out: Path) -> None:
    doc = face_landmarks.load_face_landmarks()
    base = base_data.load_base_body()
    landmarks_v1 = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    checks = face_landmarks.validate_face_landmarks(
        doc, base, landmarks_v1, sym)
    failures = [c for c in checks if not c["ok"]]
    if failures:
        raise SystemExit(f"STOP: landmark battery failed: "
                         f"{[c['name'] for c in failures]}")
    summary = {
        "version": doc["version"],
        "hash": face_landmarks.face_landmark_hash(doc),
        "v1_sets": doc["inputs"]["landmarks_v1_set_count"],
        "new_sets": len(doc["sets"]),
        "classification_counts": {
            kind: sum(1 for c in doc["classification"].values()
                      if c == kind)
            for kind in ("fixed", "centroid", "ring", "path", "region")},
        "mandible_frame": doc["mandible_frame"],
        "omitted": doc["omitted"],
        "battery": "all pass",
        "canonical_status": f"canonical {base_data.CANONICAL_REVISION} "
                            "untouched; landmarks.json (v1, 67 sets) "
                            "untouched; skelfit provably ignores the "
                            "vocabulary",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "landmarks-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n",
        encoding="utf-8")
    legend = "\n".join(
        f"- **{g}** — RGB({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)}): "
        + ", ".join(prefixes)
        for g, (c, prefixes) in GROUPS.items())
    (out / "REVIEW.md").write_text(
        "# GATE-M1B-LANDMARKS — the landmarks-2.0.0 vocabulary\n\n"
        "PURELY ADDITIVE: the canonical r8 geometry, UVs, weights, and "
        "the frozen 67-set landmarks.json (skelfit's input) are all "
        "byte-untouched — the 55 new sets live in the sibling "
        "canonical artifact face_landmarks.json, which pins the v1 "
        "hash and the r8 mesh hash as inputs. Every bilateral set is "
        "authored on the +x side and mirrored exactly through the "
        "canonical symmetry map; centerline sets are exact x = 0.\n\n"
        "## Color legend\n\n" + legend + "\n\n"
        "- The **virtual mandible hinge axis** renders as a thick gold "
        "bar through the jaw_hinge.L/R centroids (derived metadata — "
        "NOT a bone; future M1C jaw keys rotate the lower_jaw region "
        "about it).\n"
        "- The **facial midline** renders as a light tube; the "
        "**symmetry view** colors left-set markers blue and their "
        "mirrored right twins orange — identical constellations prove "
        "the pairing.\n"
        "- The **lower_jaw region** renders as a heatmap (the shell a "
        "future jaw-open key will carry).\n\n"
        "## Look at these first\n\n"
        "1. `10_landmarks_front` — the whole vocabulary at a glance.\n"
        "2. `20_eyes_L` / `21_eyes_R` — lid rings, corners, brow trio.\n"
        "3. `24_mouth` — margin paths, corners, philtrum, centers.\n"
        "4. `26_jaw_hinge_axis` — the virtual mandible frame.\n"
        "5. `30_symmetry_pairs` — blue/orange mirror constellation.\n"
        "6. `31_lower_jaw_region` — the future jaw-motion shell.\n",
        encoding="utf-8")
    print("LANDMARKS PREPARE OK ->", out)


def render(out: Path) -> None:
    import qa_deform as qd
    import qa_knee_geometry as qk

    doc = face_landmarks.load_face_landmarks()
    base = base_data.load_base_body()
    landmarks_v1 = base_data.load_landmarks()
    verts = [tuple(v) for v in base["verts"]]
    from builder.v2 import face_audit
    head = face_audit.head_region(base, landmarks_v1)
    an = face_audit.head_anchors(base, landmarks_v1,
                                 set(head["head_verts"]))
    fr = doc["mandible_frame"]
    head_c = (0.0, -0.03, (an["eye_z"] + fr["mandible_center"][2]) / 2.0)

    def new_scene():
        qd.clean_scene()
        scene = bpy.context.scene
        qd.configure_render(scene)
        return scene

    def add_wire(thickness=0.0004):
        wire = qd.build_body(base)
        wire.name = "QAWire"
        mod = wire.modifiers.new("QAWireMod", "WIREFRAME")
        mod.thickness = thickness
        mod.use_replace = True
        mat = bpy.data.materials.new("QAWireMat")
        mat.diffuse_color = (0.05, 0.05, 0.06, 1.0)
        wire.data.materials.clear()
        wire.data.materials.append(mat)
        return wire

    def markers_for(names, radius=MARKER_R):
        for name in names:
            color = GROUPS[group_of(name)][0]
            for v in doc["sets"][name]:
                qk.build_marker(f"LM_{name}_{v}", verts[v], color, radius)

    def midline_tube():
        ml = doc["sets"]["facial_midline"]
        edges = [(ml[i], ml[i + 1]) for i in range(len(ml) - 1)]
        qk.build_edge_tubes("LM_midline", verts, edges,
                            GROUPS["frames"][0], radius=0.0008)

    def hinge_bar():
        qk.build_edge_tubes(
            "LM_hinge", [tuple(fr["hinge_l"]), tuple(fr["hinge_r"])],
            [(0, 1)], GROUPS["jaw"][0], radius=0.0022)
        qk.build_marker("LM_hingeL", tuple(fr["hinge_l"]),
                        GROUPS["jaw"][0], 0.005)
        qk.build_marker("LM_hingeR", tuple(fr["hinge_r"]),
                        GROUPS["jaw"][0], 0.005)

    all_names = [n for n in doc["sets"] if n != "lower_jaw"]

    # ---- full-face group views --------------------------------------
    scene = new_scene()
    qd.build_body(base)
    markers_for(all_names)
    midline_tube()
    hinge_bar()
    r = qd.Renderer(scene, out)
    r.shoot("10_landmarks_front",
            qd.orbit_position(head_c, (0.05, -1.0, 0.02), 0.40),
            head_c, 60.0)
    r.shoot("11_landmarks_34",
            qd.orbit_position(head_c, (0.7, -0.72, 0.06), 0.40),
            head_c, 60.0)
    r.shoot("12_landmarks_side",
            qd.orbit_position(head_c, (1.0, -0.05, 0.02), 0.40),
            head_c, 60.0)

    # wireframe + landmarks
    scene = new_scene()
    add_wire()
    markers_for(all_names)
    midline_tube()
    hinge_bar()
    r = qd.Renderer(scene, out)
    r.shoot("13_landmarks_wire",
            qd.orbit_position(head_c, (0.15, -1.0, 0.02), 0.34),
            head_c, 60.0)

    # ---- per-region close-ups ---------------------------------------
    def region_shot(tag, names, target, direction, dist, lens=70.0):
        scene = new_scene()
        qd.build_body(base)
        markers_for(names, radius=0.0012)
        r = qd.Renderer(scene, out)
        r.shoot(tag, qd.orbit_position(target, direction, dist), target,
                lens)

    eye_l = face_audit.centroid_fsum(verts, doc["sets"]["eyelid_upper.L"])
    eye_r = face_audit.centroid_fsum(verts, doc["sets"]["eyelid_upper.R"])
    eye_names = [n for n in all_names
                 if group_of(n) in ("eyelids", "eye_corners", "brow")]
    region_shot("20_eyes_L", eye_names, eye_l, (0.3, -1.0, 0.05), 0.11)
    region_shot("21_eyes_R", eye_names, eye_r, (-0.3, -1.0, 0.05), 0.11)
    cheek_names = [n for n in all_names
                   if group_of(n) in ("cheek", "nasolabial", "brow")]
    region_shot("22_brow_cheek_naso", cheek_names,
                (0.02, -0.10, (eye_l[2] + fr["mandible_center"][2]) / 2),
                (0.45, -0.9, 0.05), 0.22, 62.0)
    nose_names = [n for n in all_names if group_of(n) == "nose"]
    region_shot("23_nose", nose_names, tuple(an["nose_tip_p"]),
                (0.2, -0.95, -0.25), 0.13)
    mouth_names = [n for n in all_names
                   if group_of(n) in ("mouth", "mouth_corners")]
    seam_t = face_audit.centroid_fsum(verts, doc["sets"]["lip_upper"])
    region_shot("24_mouth", mouth_names, seam_t, (0.0, -1.0, -0.1), 0.14)
    jaw_names = [n for n in all_names if group_of(n) == "jaw"]
    chin_t = face_audit.centroid_fsum(verts, doc["sets"]["chin"])
    region_shot("25_jaw_chin", jaw_names, chin_t,
                (0.45, -0.85, -0.25), 0.18, 65.0)
    scene = new_scene()
    qd.build_body(base)
    markers_for(jaw_names, radius=0.0012)
    hinge_bar()
    r = qd.Renderer(scene, out)
    r.shoot("26_jaw_hinge_axis",
            qd.orbit_position(head_c, (0.9, -0.4, 0.0), 0.40),
            head_c, 60.0)
    ear_names = [n for n in all_names if group_of(n) == "ears"]
    ear_t = face_audit.centroid_fsum(verts, doc["sets"]["ear_base.L"])
    region_shot("27_ears_L", ear_names, ear_t, (1.0, -0.35, 0.05), 0.14)
    scene = new_scene()
    qd.build_body(base)
    midline_tube()
    markers_for(["facial_midline", "forehead", "nose_bridge",
                 "philtrum", "chin"], radius=0.0010)
    r = qd.Renderer(scene, out)
    r.shoot("28_facial_midline",
            qd.orbit_position(head_c, (0.35, -0.9, 0.1), 0.38),
            head_c, 60.0)

    # ---- symmetry pair view -----------------------------------------
    scene = new_scene()
    qd.build_body(base)
    for name in all_names:
        if name.endswith(".L"):
            for v in doc["sets"][name]:
                qk.build_marker(f"SP_L_{name}_{v}", verts[v],
                                PAIR_COLOR_L, 0.0014)
        elif name.endswith(".R"):
            for v in doc["sets"][name]:
                qk.build_marker(f"SP_R_{name}_{v}", verts[v],
                                PAIR_COLOR_R, 0.0014)
    r = qd.Renderer(scene, out)
    r.shoot("30_symmetry_pairs",
            qd.orbit_position(head_c, (0.0, -1.0, 0.02), 0.40),
            head_c, 60.0)

    # ---- lower_jaw region heat --------------------------------------
    scene = new_scene()
    body = qd.build_body(base)
    lower = set(doc["sets"]["lower_jaw"])
    qd.paint_heat(body, [0.9 if i in lower else 0.05
                         for i in range(len(verts))])
    scene.display.shading.color_type = "VERTEX"
    r = qd.Renderer(scene, out)
    r.shoot("31_lower_jaw_region",
            qd.orbit_position(head_c, (0.35, -0.9, -0.15), 0.40),
            head_c, 60.0)
    r.shoot("31b_lower_jaw_region_side",
            qd.orbit_position(head_c, (1.0, -0.1, -0.1), 0.40),
            head_c, 60.0)
    print(f"QA FACE LANDMARKS OK: {out}")


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    if not argv or argv[0] not in ("prepare", "render"):
        raise SystemExit(
            "usage: qa_face_landmarks.py prepare|render [--out DIR]")
    out = parse_out(argv)
    if argv[0] == "prepare":
        if bpy is not None:
            raise SystemExit("prepare must run on the HOST interpreter")
        prepare(out)
    else:
        if bpy is None:
            raise SystemExit("render must run inside the pinned Blender")
        out.mkdir(parents=True, exist_ok=True)
        render(out)


if __name__ == "__main__":
    main()
