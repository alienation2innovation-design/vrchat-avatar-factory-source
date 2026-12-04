"""GATE-M1B-ANCHORS review pack — the nine anchor-identity candidates.

Two stages in one file (the established qa pattern):

  1. HOST:   python blender_scripts/authoring/qa_face_anchors.py prepare
  2. RENDER: blender --background --factory-startup --python \
                 blender_scripts/authoring/qa_face_anchors.py -- render

Output: builds/_review/m1b-s3c-anchors/ — same-camera front/side/3-4
for canonical and all NINE candidates, full close-evidence per
candidate (wireframe, landmark/mandible overlays, eye/mouth/profile
close-ups), per-family three-head comparison strips in all three
views, ONE provisional four-head strip (canonical | fem_a | masc_a |
andro_a — labeled PROVISIONAL, NOT a finalist selection), the
parameter/descriptor/separation/profile tables, and REVIEW.md with
the gate questions. All nine candidates are EQUAL-STATUS and
PENDING GATE-M1B-ANCHORS: Gary selects the finalists. Canonical data
is never touched; every candidate body is derived ephemeral output.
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

from builder.v2 import (  # noqa: E402
    base_data,
    face_landmarks,
    face_morphology,
    face_presets,
)

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "m1b-s3c-anchors"
PAYLOAD_FILE = "morph-payloads.json"

CANDIDATE_ORDER = ("fem_a", "fem_b", "fem_c",
                   "masc_a", "masc_b", "masc_c",
                   "andro_a", "andro_b", "andro_c")
FAMILY_STRIPS = {
    "feminine": ("fem_a", "fem_b", "fem_c"),
    "masculine": ("masc_a", "masc_b", "masc_c"),
    "androgynous": ("andro_a", "andro_b", "andro_c"),
}
VIEWS = ("front", "34", "side")


def parse_out(argv):
    out = DEFAULT_OUT
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    resolved = out.resolve()
    canonical = base_data.PRODUCTION_BASE_DIR.resolve()
    if canonical == resolved or canonical in resolved.parents:
        raise SystemExit("refusing to write a review pack into canonical data")
    return resolved


def prepare(out: Path) -> None:
    base = base_data.load_base_body()
    landmarks_v1 = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    face_doc = face_landmarks.load_face_landmarks()

    design = [c for c in face_presets.validate_candidate_vectors()
              if not c["ok"]]
    if design:
        raise SystemExit(f"STOP: candidate design rules failed: "
                         f"{[c['name'] for c in design]}")
    ctx = face_morphology.build_context(base, landmarks_v1, face_doc,
                                        sym)
    print("evaluating all nine candidates ...")
    ev = face_presets.evaluate_all(base, landmarks_v1, face_doc, sym,
                                   ctx=ctx, with_bodies=True)
    failing = {n: e["failed"] for n, e in ev["results"].items()
               if not e["ok"]}
    if failing:
        raise SystemExit(f"STOP: candidate safety battery failed: "
                         f"{failing}")
    if not ev["results"]["neutral"]["byte_identical_to_canonical"]:
        raise SystemExit("STOP: neutral reference not byte-identical")
    eliminated = {n: v["reasons"]
                  for n, v in ev["evaluation"]["verdicts"].items()
                  if v["eliminated"]}
    if eliminated:
        print("machine-eliminated candidates:", eliminated)

    summary = {
        "version": face_presets.FACE_PRESETS_VERSION,
        "engine": face_morphology.FACE_MORPHOLOGY_VERSION,
        "canonical_revision": base_data.CANONICAL_REVISION,
        "selection_status": face_presets.SELECTION_STATUS,
        "candidates": {
            name: {
                "family": face_presets.ANCHOR_CANDIDATES[name]["family"],
                "intent": face_presets.ANCHOR_CANDIDATES[name]["intent"],
                "params": face_presets.resolve(name),
                "safety": ("PASS" if ev["results"][name]["ok"]
                           else ev["results"][name]["failed"]),
                "moved_verts":
                    ev["results"][name]["report"]["moved_verts"],
                "max_displacement_m":
                    ev["results"][name]["report"]["max_displacement_m"],
            } for name in CANDIDATE_ORDER},
        "descriptors": ev["descriptors"],
        "separation": ev["evaluation"],
        "profiles": ev["profiles"],
        "machine_eliminated": eliminated,
        "provisional_macros": {
            "note": "PROVISIONAL rendering convenience ONLY — NOT a "
                    "finalist selection; all nine candidates are "
                    "equal-status until GATE-M1B-ANCHORS",
            "map": face_presets.PROVISIONAL_MACROS},
        "canonical_status": f"canonical {base_data.CANONICAL_REVISION} "
                            "untouched; every candidate body is "
                            "derived ephemeral output of the same "
                            "engine + a parameter vector; no "
                            "candidate-specific geometry code exists",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "anchors-summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n",
        encoding="utf-8")

    from builder.v2 import face_audit
    head = ctx["head"]
    an = face_audit.head_anchors(base, landmarks_v1,
                                 set(head["head_verts"]))
    payload = {
        "vectors": dict(
            {"canonical": ev["results"]["neutral"]["body"]["verts"]},
            **{n: ev["results"][n]["body"]["verts"]
               for n in CANDIDATE_ORDER}),
        "ring": ctx["ring"],
        "neck_z": head["neck_interface"]["z"],
        "eye_z": an["eye_z"],
    }
    (out / PAYLOAD_FILE).write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")),
        encoding="utf-8")

    (out / "REVIEW.md").write_text(
        "# GATE-M1B-ANCHORS — nine anchor-identity candidates\n\n"
        "One canonical head, one deterministic 28-field engine, nine "
        "named parameter vectors — nothing else. No candidate has "
        "its own geometry code, topology, or sculpted vertices; the "
        "vector IS the identity. All nine candidates passed the "
        "complete safety battery (r8 audit green, byte-isolation, "
        "symmetry, landmark/mandible recomputation). These labels "
        "are curated morphology/presentation presets, NOT biological "
        "classifiers.\n\n"
        "ALL NINE CANDIDATES ARE EQUAL-STATUS AND PENDING THIS GATE. "
        "The four-head sheet uses the authored A-candidates as a "
        "PROVISIONAL convenience only — it is NOT a finalist "
        "selection.\n\n"
        "The PROPOSED separation floors (max >= 0.05, >= 5 keys > "
        "0.02) are reported per pair in anchors-summary.json. "
        "Evidence for the gate: the feminine family and andro_a meet "
        "them against canonical; the masculine family does NOT — "
        "coordinated masculine morphology moves real geometry "
        "(~9 mm) but cancels in the frontal RATIO keys, and its "
        "identity carriers (brow/chin/nose projection, neck) are "
        "profile-dominant (see the profile-measure table). The "
        "floors are directionally right but their AND-form "
        "under-reads many-moderate-key separation (andro_c|fem_a: "
        "EIGHT keys over the key floor, max 0.044 -> 'fail'). "
        "Recommendation to discuss AT the gate: an OR-form or key "
        "count 4; nothing is ratified or changed in S3-C.\n\n"
        "## Answer at this gate\n\n"
        "1. Do these look like different people?\n"
        "2. Are they believable?\n"
        "3. Does any candidate still look like canonical with "
        "sliders?\n"
        "4. Is any candidate distorted merely for separation?\n"
        "5. Which feminine candidate should become the anchor?\n"
        "6. Which masculine candidate?\n"
        "7. Which androgynous candidate?\n"
        "8. Does the generator appear capable of creating additional "
        "identities?\n\n"
        "## Look at these first\n\n"
        "1. `80_family_feminine_front` / `81_..._34` / `82_..._side` "
        "— the three feminine candidates side by side (same for "
        "masculine 83-85 and androgynous 86-88).\n"
        "2. `90_PROVISIONAL_four_head_front/34/side` — canonical + "
        "the three A-candidates (PROVISIONAL, not a selection).\n"
        "3. Each candidate's `1x_*_side` — the profile identity the "
        "frontal descriptors cannot see (brow/chin/nose/neck).\n"
        "4. Close evidence per candidate: `5x_*_eye` / `6x_*_mouth` "
        "/ `7x_*_profile` — anatomy under the morphs.\n",
        encoding="utf-8")
    print("S3C PREPARE OK ->", out)


def render(out: Path) -> None:
    import qa_deform as qd
    import qa_knee_geometry as qk
    import qa_face_landmarks as qfl

    base = base_data.load_base_body()
    face_doc = face_landmarks.load_face_landmarks()
    payload = json.loads((out / PAYLOAD_FILE).read_text(encoding="utf-8"))
    vectors = payload["vectors"]
    neck_z = payload["neck_z"]
    eye_z = payload["eye_z"]
    head_c = (0.0, -0.03, (eye_z + neck_z + 0.05) / 2.0)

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

    def cam(view, dist):
        if view == "front":
            return qd.orbit_position(head_c, (0.03, -1.0, 0.02), dist)
        if view == "34":
            return qd.orbit_position(head_c, (0.7, -0.72, 0.06), dist)
        return qd.orbit_position(head_c, (1.0, -0.05, 0.02), dist)

    def single(tag, name, view, dist=0.40):
        scene = new_scene()
        qd.build_body(body_for(name))
        r = qd.Renderer(scene, out)
        r.shoot(tag, cam(view, dist), head_c, 60.0)

    def strip(tag, names, view, spacing=0.28, dist=1.45):
        scene = new_scene()
        n = len(names)
        for k, name in enumerate(names):
            off = (k - (n - 1) / 2.0) * spacing
            if view == "front":
                dx, dy = off, 0.0
            elif view == "34":
                dx, dy = off * 0.72, off * 0.70
            else:
                dx, dy = 0.0, off
            obj = qd.build_body(body_for(name, dx, dy))
            obj.name = f"Strip_{name}_{k}"
        r = qd.Renderer(scene, out)
        r.shoot(tag, cam(view, dist), head_c, 60.0)

    # ---- singles: canonical + nine candidates -----------------------
    for view in VIEWS:
        single(f"00_canonical_{view}", "canonical", view)
    for i, name in enumerate(CANDIDATE_ORDER):
        for view in VIEWS:
            single(f"{10 + i}_{name}_{view}", name, view)

    # ---- close evidence per candidate -------------------------------
    eye_t = (0.033, -0.115, eye_z)
    mouth_t = (0.0, -0.13, neck_z + 0.055)
    for i, name in enumerate(CANDIDATE_ORDER):
        b = body_for(name)
        verts = [tuple(v) for v in b["verts"]]
        # wireframe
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
        r.shoot(f"3{i}_{name}_wire",
                qd.orbit_position(head_c, (0.15, -1.0, 0.02), 0.34),
                head_c, 60.0)
        # landmark overlay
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
        r.shoot(f"4{i}_{name}_landmarks", cam("front", 0.40), head_c,
                60.0)
        # mandible overlay
        fr = face_morphology.recompute_frames(face_doc, b)
        frame = fr["mandible_frame"]
        scene = new_scene()
        qd.build_body(b)
        qk.build_edge_tubes(
            "MB_hinge",
            [tuple(frame["hinge_l"]), tuple(frame["hinge_r"])],
            [(0, 1)], (1.0, 0.8, 0.1, 1.0), radius=0.0022)
        r = qd.Renderer(scene, out)
        r.shoot(f"5{i}_{name}_mandible",
                qd.orbit_position(head_c, (0.9, -0.4, 0.0), 0.40),
                head_c, 60.0)
        # eye / mouth / profile close-ups
        scene = new_scene()
        qd.build_body(b)
        r = qd.Renderer(scene, out)
        r.shoot(f"6{i}_{name}_eye",
                qd.orbit_position(eye_t, (0.25, -1.0, 0.05), 0.12),
                eye_t, 70.0)
        scene = new_scene()
        qd.build_body(b)
        r = qd.Renderer(scene, out)
        r.shoot(f"7{i}_{name}_mouth",
                qd.orbit_position(mouth_t, (0.0, -1.0, -0.1), 0.14),
                mouth_t, 70.0)
        scene = new_scene()
        qd.build_body(b)
        r = qd.Renderer(scene, out)
        profile_t = (0.0, -0.105, head_c[2])
        r.shoot(f"2{i}_{name}_profile",
                qd.orbit_position(profile_t, (1.0, -0.02, 0.0), 0.42),
                profile_t, 58.0)

    # ---- family strips ----------------------------------------------
    strip_tags = []
    for j, (family, names) in enumerate(sorted(FAMILY_STRIPS.items())):
        for k, view in enumerate(VIEWS):
            tag = f"{80 + j * 3 + k}_family_{family}_{view}"
            strip(tag, names, view)
            strip_tags.append(tag)

    # ---- provisional four-head sheet (NOT a selection) --------------
    four = ["canonical", face_presets.PROVISIONAL_MACROS["feminine"],
            face_presets.PROVISIONAL_MACROS["masculine"],
            face_presets.PROVISIONAL_MACROS["androgynous"]]
    for view in VIEWS:
        strip(f"90_PROVISIONAL_four_head_{view}", four, view,
              spacing=0.26, dist=1.9)
    print(f"QA FACE ANCHORS OK: {out}")


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    if not argv or argv[0] not in ("prepare", "render"):
        raise SystemExit(
            "usage: qa_face_anchors.py prepare|render [--out DIR]")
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
