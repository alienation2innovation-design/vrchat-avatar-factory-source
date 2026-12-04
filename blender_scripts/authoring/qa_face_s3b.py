"""M1B-S3-B engineering review pack — the 28-field vocabulary.

Two stages in one file (the established qa pattern):

  1. HOST:   python blender_scripts/authoring/qa_face_s3b.py prepare
  2. RENDER: blender --background --factory-startup --python \
                 blender_scripts/authoring/qa_face_s3b.py -- render

Output: builds/_review/m1b-s3b-vocabulary/ — grouped neg|neutral|pos
COMPARISON STRIPS for every new field and every region group, the
28-field stress set with landmark/mandible/neck-interface/symmetry
overlays, eye and mouth close-up integrity shots, the descriptor
coverage matrix, the beyond-envelope probe (cliff) table, and
`s3b-summary.json`. Canonical data is never touched; every morph
body is derived, ephemeral output.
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

from builder.v2 import base_data, face_landmarks, face_morphology  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "m1b-s3b-vocabulary"
PAYLOAD_FILE = "morph-payloads.json"

# per-field strip view: front for widths/vertical placement, side for
# depth/projection/length, 3/4 for jaw/cheek volume
FIELD_VIEWS = {
    "face_length": "front", "chin_width": "front",
    "cheekbone_width": "front", "brow_height": "front",
    "eye_spacing": "front", "eye_height": "front",
    "eye_slant": "front", "mouth_width": "front",
    "head_depth": "side", "cranium_shape": "side",
    "chin_length": "side", "brow_depth": "side",
    "nose_length": "side", "nose_projection": "side",
    "bridge_height": "side", "lip_balance": "side",
    "mouth_height": "side", "philtrum_length": "side",
    "neck_transition": "side",
    "jaw_angle": "34", "cheekbone_projection": "34",
    "cheek_fullness": "34",
}
GROUP_STRIPS = {
    "cranium_face": ("grp_head_volume_neg", "grp_head_volume_pos",
                     "side"),
    "jaw_chin_j": ("grp_jaw_neg", "grp_jaw_pos", "34"),
    "jaw_chin_c": ("grp_chin_neg", "grp_chin_pos", "side"),
    "cheeks": ("grp_cheek_neg", "grp_cheek_pos", "34"),
    "brows": ("grp_brow_light", "grp_brow_heavy", "side"),
    "eye_sockets": ("grp_eye_neg", "grp_eye_pos", "front"),
    "nose": ("grp_nose_neg", "grp_nose_pos", "side"),
    "mouth": ("grp_mouth_neg", "grp_mouth_pos", "front"),
}
BEYOND_MULTS = (1.5, 2.0)


def parse_out(argv):
    out = DEFAULT_OUT
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    resolved = out.resolve()
    canonical = base_data.PRODUCTION_BASE_DIR.resolve()
    if canonical == resolved or canonical in resolved.parents:
        raise SystemExit("refusing to write a review pack into canonical data")
    return resolved


def _beyond_probe(base, landmarks_v1, face_doc, sym, ctx):
    """Beyond-envelope evidence per field: run the battery at 1.5x
    and 2x each bound; record what breaks (or that nothing does
    within the tested multiple)."""
    table = {}
    for name in face_morphology.PARAM_ORDER:
        rows = {}
        for sign in (-1.0, 1.0):
            base_raw = face_morphology._raw_field_values(
                ctx, {n: (sign if n == name else 0.0)
                      for n in face_morphology.PARAM_ORDER})
            for mult in BEYOND_MULTS:
                raw = {name: base_raw[name] * mult}
                verts = face_morphology._compose(ctx, raw)
                body = dict(base)
                body["verts"] = verts
                try:
                    result = face_morphology.safety_battery(
                        base, body, landmarks_v1, face_doc, sym, ctx,
                        active_fields={name})
                    failed = [c["name"] for c in result["checks"]
                              if not c["ok"]]
                except Exception as exc:
                    failed = [f"instrument:{type(exc).__name__}"]
                rows[f"{sign:+.0f}x{mult}"] = (failed if failed
                                               else "clean")
        table[name] = rows
    return table


def _coverage(results):
    """field -> the frozen descriptor keys it moves at its + bound."""
    rest = results["neutral"]["descriptors"]
    cov = {}
    for name in face_morphology.PARAM_ORDER:
        entry = results[f"{name}_pos"]["descriptors"]
        raw = [k for k in rest["raw"]
               if abs(entry["raw"][k] - rest["raw"][k]) > 1e-6]
        norm = [k for k in rest["normalized"]
                if abs(entry["normalized"][k]
                       - rest["normalized"][k]) > 0.001]
        cov[name] = {"raw": raw, "normalized": norm}
    return cov


def prepare(out: Path) -> None:
    base = base_data.load_base_body()
    landmarks_v1 = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    face_doc = face_landmarks.load_face_landmarks()

    ctx = face_morphology.build_context(base, landmarks_v1, face_doc,
                                        sym)
    print("context built; running the 79-vector matrix ...")
    results = face_morphology.run_sweep(base, landmarks_v1, face_doc,
                                        sym, ctx=ctx, with_bodies=True)
    failing = {n: e["failed"] for n, e in results.items() if not e["ok"]}
    if failing:
        raise SystemExit(f"STOP: S3-B matrix failed: {failing}")
    if not results["neutral"]["byte_identical_to_canonical"]:
        raise SystemExit("STOP: neutral vector is not byte-identical")
    print("matrix green; probing beyond the envelopes ...")
    beyond = _beyond_probe(base, landmarks_v1, face_doc, sym, ctx)

    spec_table = {
        name: {k: v for k, v in spec.items()}
        for name, spec in sorted(face_morphology.PARAM_SPECS.items())}
    summary = {
        "version": face_morphology.FACE_MORPHOLOGY_VERSION,
        "canonical_revision": base_data.CANONICAL_REVISION,
        "fields": sorted(face_morphology.PARAM_ORDER),
        "field_count": len(face_morphology.PARAM_ORDER),
        "spec_table": spec_table,
        "s3b_stress_vector": face_morphology.S3B_STRESS_VECTOR,
        "neutral_byte_identical": True,
        "matrix": "all 79 vectors pass the full safety battery",
        "matrix_vectors": {
            n: {"ok": e["ok"],
                "checks": f"{sum(1 for c in e['checks'] if c['ok'])}"
                          f"/{len(e['checks'])}",
                "moved_verts": e["report"]["moved_verts"],
                "max_displacement_m":
                    e["report"]["max_displacement_m"]}
            for n, e in sorted(results.items())},
        "descriptor_coverage": _coverage(results),
        "beyond_envelope_probe": beyond,
        "canonical_status": f"canonical {base_data.CANONICAL_REVISION} "
                            "untouched; every morph body is derived "
                            "ephemeral output; below the neck "
                            "interface every vector is byte-identical "
                            "to canonical",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "s3b-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n",
        encoding="utf-8")

    needed = {"neutral", "s3b_stress"}
    needed.update(f"{n}_{s}" for n in face_morphology.PARAM_ORDER
                  for s in ("neg", "pos"))
    for a, b, _ in GROUP_STRIPS.values():
        needed.update((a, b))
    from builder.v2 import face_audit
    head = ctx["head"]
    an = face_audit.head_anchors(base, landmarks_v1,
                                 set(head["head_verts"]))
    payload = {
        "vectors": {n: results[n]["body"]["verts"] for n in
                    sorted(needed)},
        "ring": ctx["ring"],
        "neck_z": head["neck_interface"]["z"],
        "eye_z": an["eye_z"],
    }
    (out / PAYLOAD_FILE).write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")),
        encoding="utf-8")

    env_rows = []
    for n, s in sorted(face_morphology.PARAM_SPECS.items()):
        if "envelope_m" in s:
            lo, hi = s["envelope_m"]
            env_rows.append(f"- **{n}** — {lo * 1000:+.2f} .. "
                            f"{hi * 1000:+.2f} mm")
        else:
            lo, hi = s["envelope_deg"]
            env_rows.append(f"- **{n}** — {lo:+.1f} .. {hi:+.1f} deg")
    (out / "REVIEW.md").write_text(
        "# M1B-S3-B — the 28-field morphology vocabulary "
        "(ENGINEERING review)\n\n"
        "Every strip shows NEGATIVE | NEUTRAL | POSITIVE of one field "
        "(or one region group) side by side. The neutral vector is "
        "byte-identical to canonical m1b-r8-face; all 79 matrix "
        "vectors pass the full safety battery (r8 audit green "
        "included); below the neck interface every vector is "
        "byte-identical. This is the vocabulary pack — NOT the S3-C "
        "anchor-identity pack.\n\n"
        "## Envelopes\n\n" + "\n".join(env_rows) + "\n\n"
        "## Look at these first\n\n"
        "1. `60_grp_*` strips — each region's compound at both "
        "bounds.\n"
        "2. `24_jaw_angle_34` — the Rotate primitive (square vs "
        "sloped jaw).\n"
        "3. `13_cheek_fullness_34` — the Normal-offset primitive "
        "(full vs gaunt cheeks).\n"
        "4. `90_s3b_stress_*` — all 28 fields at risk bounds in one "
        "head.\n"
        "5. `95_mandible_stress` / `97_neck_interface_stress` — "
        "frames and isolation under full load.\n"
        "6. `70_eyes_close_*` / `72_mouth_close_*` — aperture and "
        "seam integrity under the region compounds.\n",
        encoding="utf-8")
    print("S3B PREPARE OK ->", out)


def render(out: Path) -> None:
    import qa_deform as qd
    import qa_knee_geometry as qk
    import qa_face_landmarks as qfl

    base = base_data.load_base_body()
    face_doc = face_landmarks.load_face_landmarks()
    payload = json.loads((out / PAYLOAD_FILE).read_text(encoding="utf-8"))
    vectors = payload["vectors"]
    ring = payload["ring"]
    neck_z = payload["neck_z"]
    eye_z = payload["eye_z"]
    head_c = (0.0, -0.03, (eye_z + neck_z + 0.05) / 2.0)
    neck_c = (0.0, -0.02, neck_z + 0.01)

    def body_for(name, dx=0.0, dy=0.0):
        b = dict(base)
        if dx == 0.0 and dy == 0.0:
            b["verts"] = vectors[name]
        else:
            b["verts"] = [[v[0] + dx, v[1] + dy, v[2]]
                          for v in vectors[name]]
        return b

    def new_scene():
        qd.clean_scene()
        scene = bpy.context.scene
        qd.configure_render(scene)
        return scene

    def strip(tag, neg_name, pos_name, view):
        scene = new_scene()
        if view == "front":
            offs = [(-0.28, 0.0), (0.0, 0.0), (0.28, 0.0)]
        elif view == "34":
            # offset PERPENDICULAR to the 3/4 camera direction so the
            # three heads sit at equal distance (no scale confound)
            offs = [(-0.202, -0.196), (0.0, 0.0), (0.202, 0.196)]
        else:                     # side view: separate along y
            offs = [(0.0, -0.28), (0.0, 0.0), (0.0, 0.28)]
        for (dx, dy), name in zip(offs, (neg_name, "neutral",
                                         pos_name)):
            obj = qd.build_body(body_for(name, dx, dy))
            obj.name = f"Strip_{name}_{dx}_{dy}"
        r = qd.Renderer(scene, out)
        if view == "front":
            campos = qd.orbit_position(head_c, (0.03, -1.0, 0.02), 1.45)
        elif view == "34":
            campos = qd.orbit_position(head_c, (0.7, -0.72, 0.06), 1.5)
        else:
            campos = qd.orbit_position(head_c, (1.0, -0.05, 0.02), 1.45)
        r.shoot(tag, campos, head_c, 60.0)

    # ---- neutral references -----------------------------------------
    for view, direction in (("front", (0.05, -1.0, 0.02)),
                            ("side", (1.0, -0.05, 0.02)),
                            ("34", (0.7, -0.72, 0.06))):
        scene = new_scene()
        qd.build_body(body_for("neutral"))
        r = qd.Renderer(scene, out)
        r.shoot(f"00_neutral_{view}",
                qd.orbit_position(head_c, direction, 0.40), head_c,
                60.0)

    # ---- 22 per-field strips ----------------------------------------
    for i, (field, view) in enumerate(sorted(FIELD_VIEWS.items())):
        strip(f"{10 + i}_{field}_{view}", f"{field}_neg",
              f"{field}_pos", view)

    # ---- 8 group strips ---------------------------------------------
    for i, (gname, (neg, pos, view)) in enumerate(
            sorted(GROUP_STRIPS.items())):
        strip(f"{60 + i}_grp_{gname}_{view}", neg, pos, view)

    # ---- close-up integrity shots -----------------------------------
    eye_t = (0.033, -0.115, eye_z)
    mouth_t = (0.0, -0.13, neck_z + 0.055)
    for tag, name, target, direction, dist in (
            ("70_eyes_close_grp_neg", "grp_eye_neg", eye_t,
             (0.25, -1.0, 0.05), 0.12),
            ("71_eyes_close_grp_pos", "grp_eye_pos", eye_t,
             (0.25, -1.0, 0.05), 0.12),
            ("72_mouth_close_grp_neg", "grp_mouth_neg", mouth_t,
             (0.0, -1.0, -0.1), 0.14),
            ("73_mouth_close_grp_pos", "grp_mouth_pos", mouth_t,
             (0.0, -1.0, -0.1), 0.14)):
        scene = new_scene()
        qd.build_body(body_for(name))
        r = qd.Renderer(scene, out)
        r.shoot(tag, qd.orbit_position(target, direction, dist),
                target, 70.0)

    # ---- the 28-field stress set ------------------------------------
    for view, direction in (("front", (0.05, -1.0, 0.02)),
                            ("side", (1.0, -0.05, 0.02)),
                            ("34", (0.7, -0.72, 0.06))):
        scene = new_scene()
        qd.build_body(body_for("s3b_stress"))
        r = qd.Renderer(scene, out)
        r.shoot(f"90_s3b_stress_{view}",
                qd.orbit_position(head_c, direction, 0.40), head_c,
                60.0)
    scene = new_scene()
    wire = qd.build_body(body_for("s3b_stress"))
    wire.name = "QAWire"
    mod = wire.modifiers.new("QAWireMod", "WIREFRAME")
    mod.thickness = 0.0004
    mod.use_replace = True
    mat = bpy.data.materials.new("QAWireMat")
    mat.diffuse_color = (0.05, 0.05, 0.06, 1.0)
    wire.data.materials.clear()
    wire.data.materials.append(mat)
    r = qd.Renderer(scene, out)
    r.shoot("91_s3b_stress_wire",
            qd.orbit_position(head_c, (0.15, -1.0, 0.02), 0.34),
            head_c, 60.0)

    stress_body = body_for("s3b_stress")
    sverts = [tuple(v) for v in stress_body["verts"]]
    scene = new_scene()
    qd.build_body(stress_body)
    for sname in sorted(face_doc["sets"]):
        if sname == "lower_jaw":
            continue
        color = qfl.GROUPS[qfl.group_of(sname)][0]
        for v in face_doc["sets"][sname]:
            qk.build_marker(f"LM_{sname}_{v}", sverts[v], color, 0.0014)
    r = qd.Renderer(scene, out)
    r.shoot("92_s3b_stress_landmarks",
            qd.orbit_position(head_c, (0.05, -1.0, 0.02), 0.40),
            head_c, 60.0)

    fr = face_morphology.recompute_frames(face_doc, stress_body)
    frame = fr["mandible_frame"]
    scene = new_scene()
    qd.build_body(stress_body)
    qk.build_edge_tubes(
        "MB_hinge", [tuple(frame["hinge_l"]), tuple(frame["hinge_r"])],
        [(0, 1)], (1.0, 0.8, 0.1, 1.0), radius=0.0022)
    qk.build_marker("MB_hingeL", tuple(frame["hinge_l"]),
                    (1.0, 0.8, 0.1, 1.0), 0.005)
    qk.build_marker("MB_hingeR", tuple(frame["hinge_r"]),
                    (1.0, 0.8, 0.1, 1.0), 0.005)
    r = qd.Renderer(scene, out)
    r.shoot("95_mandible_stress",
            qd.orbit_position(head_c, (0.9, -0.4, 0.0), 0.40),
            head_c, 60.0)

    scene = new_scene()
    qd.build_body(stress_body)
    for v in ring:
        qk.build_marker(f"NK_{v}", sverts[v], (0.95, 0.15, 0.15, 1.0),
                        0.0018)
    r = qd.Renderer(scene, out)
    r.shoot("97_neck_interface_stress",
            qd.orbit_position(neck_c, (0.7, -0.75, 0.15), 0.30),
            neck_c, 60.0)

    scene = new_scene()
    qd.build_body(stress_body)
    for sname in sorted(face_doc["sets"]):
        if sname.endswith(".L"):
            color = qfl.PAIR_COLOR_L
        elif sname.endswith(".R"):
            color = qfl.PAIR_COLOR_R
        else:
            continue
        for v in face_doc["sets"][sname]:
            qk.build_marker(f"SP_{sname}_{v}", sverts[v], color, 0.0014)
    r = qd.Renderer(scene, out)
    r.shoot("98_symmetry_stress",
            qd.orbit_position(head_c, (0.0, -1.0, 0.02), 0.40),
            head_c, 60.0)
    print(f"QA FACE S3B OK: {out}")


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    if not argv or argv[0] not in ("prepare", "render"):
        raise SystemExit(
            "usage: qa_face_s3b.py prepare|render [--out DIR]")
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
