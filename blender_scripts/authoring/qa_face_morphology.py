"""M1B-S3-A engineering review pack — the morphology engine core.

Two stages in one file (the established qa pattern):

  1. HOST:   python blender_scripts/authoring/qa_face_morphology.py prepare
  2. RENDER: blender --background --factory-startup --python \
                 blender_scripts/authoring/qa_face_morphology.py -- render

Output: builds/_review/m1b-s3a-core/ — the neutral head, every S3-A
field at both envelope bounds, and the authored stress vector, each
rendered front/side/3-4 (neutral + stress additionally wireframe +
landmark overlay), plus the neck-interface overlay, the recomputed
virtual-mandible overlay, the symmetry-pair proof on the stress head,
descriptor BEFORE->AFTER tables, and `s3a-summary.json`. This is an
ENGINEERING pack (does each field do exactly what its spec row says,
safely?) — NOT the S3-C anchor-identity pack. Canonical data is never
touched: every morph body is derived, ephemeral output.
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

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "m1b-s3a-core"
PAYLOAD_FILE = "morph-payloads.json"

VIEWS = {
    "front": ((0.05, -1.0, 0.02), 0.40),
    "side": ((1.0, -0.05, 0.02), 0.40),
    "34": ((0.7, -0.72, 0.06), 0.40),
}


def parse_out(argv):
    out = DEFAULT_OUT
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    resolved = out.resolve()
    canonical = base_data.PRODUCTION_BASE_DIR.resolve()
    if canonical == resolved or canonical in resolved.parents:
        raise SystemExit("refusing to write a review pack into canonical data")
    return resolved


def _descriptor_delta(rest, morphed):
    """BEFORE -> AFTER rows for every descriptor key that moved."""
    out = {"raw": {}, "normalized": {}}
    for kind in ("raw", "normalized"):
        for key in sorted(rest[kind]):
            b, a = rest[kind][key], morphed[kind][key]
            if b != a:
                out[kind][key] = {"before": b, "after": a,
                                  "delta": round(a - b, 6)}
    return out


def prepare(out: Path) -> None:
    base = base_data.load_base_body()
    landmarks_v1 = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    face_doc = face_landmarks.load_face_landmarks()

    ctx = face_morphology.build_context(base, landmarks_v1, face_doc,
                                        sym)
    print("context built; running the S3-A sweep battery ...")
    all_vectors = face_morphology.sweep_vectors()
    s3a_vectors = {n: all_vectors[n]
                   for n in face_morphology.S3A_VECTOR_NAMES}
    results = face_morphology.run_sweep(base, landmarks_v1, face_doc,
                                        sym, ctx=ctx, with_bodies=True,
                                        vectors=s3a_vectors)
    failing = {n: e["failed"] for n, e in results.items() if not e["ok"]}
    if failing:
        raise SystemExit(f"STOP: S3-A sweep battery failed: {failing}")
    if not results["neutral"]["byte_identical_to_canonical"]:
        raise SystemExit("STOP: neutral vector is not byte-identical")

    rest_desc = results["neutral"]["descriptors"]
    summary_vectors = {}
    payload_vectors = {}
    for name, entry in sorted(results.items()):
        summary_vectors[name] = {
            "params": entry["params"],
            "ok": entry["ok"],
            "checks_passed": sum(1 for c in entry["checks"] if c["ok"]),
            "checks_total": len(entry["checks"]),
            "moved_verts": entry["report"]["moved_verts"],
            "max_displacement_m": entry["report"]["max_displacement_m"],
            "mandible_span_m": entry["frames"]["span_m"],
            "descriptor_delta": _descriptor_delta(
                rest_desc, entry["descriptors"]),
        }
        payload_vectors[name] = entry["body"]["verts"]

    # this pack documents the S3-A slice: the six pilot fields
    s3a_fields = sorted({n for v in s3a_vectors.values() for n in v}
                        | {"head_width", "head_height", "jaw_width",
                           "chin_projection", "lip_fullness",
                           "nose_width"})
    spec_table = {
        name: {k: v for k, v in
               face_morphology.PARAM_SPECS[name].items()}
        for name in s3a_fields}
    summary = {
        "version": face_morphology.FACE_MORPHOLOGY_VERSION,
        "canonical_revision": base_data.CANONICAL_REVISION,
        "fields": s3a_fields,
        "spec_table": spec_table,
        "stress_vector": face_morphology.STRESS_VECTOR,
        "neutral_byte_identical": True,
        "sweep": "all vectors pass the full safety battery",
        "vectors": summary_vectors,
        "canonical_status": f"canonical {base_data.CANONICAL_REVISION} "
                            "untouched; every morph body is derived "
                            "ephemeral output; below the neck "
                            "interface every vector is byte-identical "
                            "to canonical",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "s3a-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n",
        encoding="utf-8")
    head = ctx["head"]
    payload = {
        "vectors": payload_vectors,
        "ring": ctx["ring"],
        "neck_z": head["neck_interface"]["z"],
        "eye_z": None,
    }
    from builder.v2 import face_audit
    an = face_audit.head_anchors(base, landmarks_v1,
                                 set(head["head_verts"]))
    payload["eye_z"] = an["eye_z"]
    (out / PAYLOAD_FILE).write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")),
        encoding="utf-8")
    env_rows = "\n".join(
        "- **{}** — {} .. {} mm ({})".format(
            n, round(s["envelope_m"][0] * 1000, 2),
            round(s["envelope_m"][1] * 1000, 2), s["units"])
        for n, s in sorted(spec_table.items()))
    (out / "REVIEW.md").write_text(
        "# M1B-S3-A — morphology engine core (ENGINEERING review)\n\n"
        "One topology, one deterministic engine, bounded parameter\n"
        "vectors. The neutral vector reproduces canonical m1b-r8-face\n"
        "BYTE-identically; below the neck interface every vector is\n"
        "byte-identical to canonical; every sweep vector passes the\n"
        "full safety battery (r8 audit green included). This pack\n"
        "shows each field at both envelope bounds — the question is\n"
        "whether each field does exactly what its spec row says,\n"
        "cleanly. It is NOT the anchor-identity pack (that is S3-C).\n\n"
        "## Envelopes\n\n" + env_rows + "\n\n"
        "## Look at these first\n\n"
        "1. `00_neutral_front` vs `90_stress_front` — the engine's\n"
        "   whole range in one comparison.\n"
        "2. `13_jaw_width_pos_front` / `13_jaw_width_neg_front` — the\n"
        "   bilateral gonial field.\n"
        "3. `14_lip_fullness_pos_front` / `_neg_front` + their side\n"
        "   views — the margin band moves as one surface.\n"
        "4. `10_chin_projection_pos_side` / `_neg_side` — the profile\n"
        "   field.\n"
        "5. `95_mandible_stress` — the virtual hinge recomputed on\n"
        "   morphed geometry (exactly mirrored, axis +X).\n"
        "6. `97_neck_interface_stress` — the morph dies out at the\n"
        "   ring; below it nothing ever moves.\n"
        "7. `98_symmetry_stress` — blue/orange mirror constellation\n"
        "   on the stress head.\n",
        encoding="utf-8")
    print("S3A PREPARE OK ->", out)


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

    def body_for(name):
        b = dict(base)
        b["verts"] = vectors[name]
        return b

    def new_scene():
        qd.clean_scene()
        scene = bpy.context.scene
        qd.configure_render(scene)
        return scene

    def shoot_views(name, tag, views=("front", "side", "34")):
        b = body_for(name)
        for view in views:
            scene = new_scene()
            qd.build_body(b)
            r = qd.Renderer(scene, out)
            direction, dist = VIEWS[view]
            r.shoot(f"{tag}_{view}",
                    qd.orbit_position(head_c, direction, dist),
                    head_c, 60.0)

    def shoot_wire(name, tag):
        b = body_for(name)
        scene = new_scene()
        wire = qd.build_body(b)
        wire.name = "QAWire"
        mod = wire.modifiers.new("QAWireMod", "WIREFRAME")
        mod.thickness = 0.0004
        mod.use_replace = True
        mat = bpy.data.materials.new("QAWireMat")
        mat.diffuse_color = (0.05, 0.05, 0.06, 1.0)
        wire.data.materials.clear()
        wire.data.materials.append(mat)
        r = qd.Renderer(scene, out)
        r.shoot(tag, qd.orbit_position(head_c, (0.15, -1.0, 0.02), 0.34),
                head_c, 60.0)

    def shoot_landmarks(name, tag):
        b = body_for(name)
        verts = [tuple(v) for v in b["verts"]]
        scene = new_scene()
        qd.build_body(b)
        for sname in sorted(face_doc["sets"]):
            if sname == "lower_jaw":
                continue
            color = qfl.GROUPS[qfl.group_of(sname)][0]
            for v in face_doc["sets"][sname]:
                qk.build_marker(f"LM_{sname}_{v}", verts[v], color,
                                0.0014)
        r = qd.Renderer(scene, out)
        r.shoot(tag, qd.orbit_position(head_c, (0.05, -1.0, 0.02), 0.40),
                head_c, 60.0)

    def shoot_mandible(name, tag):
        b = body_for(name)
        fr = face_morphology.recompute_frames(face_doc, b)
        frame = fr["mandible_frame"]
        scene = new_scene()
        qd.build_body(b)
        qk.build_edge_tubes(
            "MB_hinge", [tuple(frame["hinge_l"]), tuple(frame["hinge_r"])],
            [(0, 1)], (1.0, 0.8, 0.1, 1.0), radius=0.0022)
        qk.build_marker("MB_hingeL", tuple(frame["hinge_l"]),
                        (1.0, 0.8, 0.1, 1.0), 0.005)
        qk.build_marker("MB_hingeR", tuple(frame["hinge_r"]),
                        (1.0, 0.8, 0.1, 1.0), 0.005)
        r = qd.Renderer(scene, out)
        r.shoot(tag, qd.orbit_position(head_c, (0.9, -0.4, 0.0), 0.40),
                head_c, 60.0)

    def shoot_neck(name, tag):
        b = body_for(name)
        verts = [tuple(v) for v in b["verts"]]
        scene = new_scene()
        qd.build_body(b)
        for v in ring:
            qk.build_marker(f"NK_{v}", verts[v], (0.95, 0.15, 0.15, 1.0),
                            0.0018)
        r = qd.Renderer(scene, out)
        r.shoot(tag, qd.orbit_position(neck_c, (0.7, -0.75, 0.15), 0.30),
                neck_c, 60.0)

    def shoot_symmetry(name, tag):
        b = body_for(name)
        verts = [tuple(v) for v in b["verts"]]
        scene = new_scene()
        qd.build_body(b)
        for sname in sorted(face_doc["sets"]):
            if sname.endswith(".L"):
                color = qfl.PAIR_COLOR_L
            elif sname.endswith(".R"):
                color = qfl.PAIR_COLOR_R
            else:
                continue
            for v in face_doc["sets"][sname]:
                qk.build_marker(f"SP_{sname}_{v}", verts[v], color,
                                0.0014)
        r = qd.Renderer(scene, out)
        r.shoot(tag, qd.orbit_position(head_c, (0.0, -1.0, 0.02), 0.40),
                head_c, 60.0)

    # ---- neutral ----------------------------------------------------
    shoot_views("neutral", "00_neutral")
    shoot_wire("neutral", "01_neutral_wire")
    shoot_landmarks("neutral", "02_neutral_landmarks")

    # ---- the six S3-A fields at both bounds -------------------------
    s3a_fields = sorted(n for n in face_morphology.PARAM_ORDER
                        if f"{n}_neg" in vectors)
    for i, param in enumerate(s3a_fields):
        for sign in ("neg", "pos"):
            shoot_views(f"{param}_{sign}", f"{10 + i}_{param}_{sign}")

    # ---- stress -----------------------------------------------------
    shoot_views("stress", "90_stress")
    shoot_wire("stress", "91_stress_wire")
    shoot_landmarks("stress", "92_stress_landmarks")

    # ---- overlays ---------------------------------------------------
    shoot_mandible("neutral", "93_mandible_neutral")
    shoot_mandible("jaw_width_pos", "94_mandible_jaw_width_pos")
    shoot_mandible("stress", "95_mandible_stress")
    shoot_neck("neutral", "96_neck_interface_neutral")
    shoot_neck("stress", "97_neck_interface_stress")
    shoot_symmetry("stress", "98_symmetry_stress")
    print(f"QA FACE MORPHOLOGY OK: {out}")


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    if not argv or argv[0] not in ("prepare", "render"):
        raise SystemExit(
            "usage: qa_face_morphology.py prepare|render [--out DIR]")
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
