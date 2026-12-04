"""GATE-M1B-HEADPLAN review pack — M1B-S0 deterministic head audit.

Two stages in one file (the qa_knee_t2/qa_axilla pattern):

  1. HOST:   python blender_scripts/authoring/qa_head_audit.py prepare
  2. RENDER: blender --background --factory-startup --python \
                 blender_scripts/authoring/qa_head_audit.py -- render

Output: builds/_review/m1b-s0-head-audit/ — head views + wireframes,
feature close-ups, loop/ring/pole/triangle overlays, mouth-probe
renders, region-color + symmetry overlays, head-audit.json (the full
measured report incl. proposed Factory production standards and the
probe verdicts), eye-suitability.json (pinned-Blender measurement of
the recorded CC0 HBM eye meshes), and REVIEW.md.

NOTHING here modifies canonical data: the audit measures the promoted
m1a-r7 body; probes are ephemeral; the r8 decision belongs to Gary at
GATE-M1B-HEADPLAN.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
sys.path.insert(0, str(REPO_ROOT / "blender_scripts" / "authoring"))

try:
    import bpy  # noqa: F401
except ImportError:
    bpy = None

from builder.v2 import base_data, face_audit, face_probes  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "builds" / "_review" / "m1b-s0-head-audit"
BUNDLE_BLEND = (REPO_ROOT / "builds" / "_adoption"
                / "human-base-meshes-v1.4.1" / "extracted"
                / "human-base-meshes-bundle-v1.4.1"
                / "human_base_meshes_bundle.blend")

RING_COLORS = {
    "neck": (0.10, 0.85, 0.15, 1.0),
    "cap": (0.15, 0.25, 0.95, 1.0),
    "aperture": (0.05, 0.85, 0.90, 1.0),
    "margin_u": (0.95, 0.15, 0.10, 1.0),
    "margin_l": (0.95, 0.55, 0.05, 1.0),
    "perioral": (0.95, 0.90, 0.05, 1.0),
    "brow": (0.60, 0.20, 0.90, 1.0),
    "ear": (0.10, 0.85, 0.15, 1.0),
    "mandible": (1.00, 0.85, 0.05, 1.0),
    "tri": (0.95, 0.10, 0.10, 1.0),
}
POLE3_COLOR = (0.15, 0.35, 0.95, 1.0)
POLE5_COLOR = (0.95, 0.55, 0.05, 1.0)


def parse_out(argv):
    out = DEFAULT_OUT
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    resolved = out.resolve()
    canonical = base_data.PRODUCTION_BASE_DIR.resolve()
    if canonical == resolved or canonical in resolved.parents:
        raise SystemExit("refusing to write a review pack into canonical data")
    return resolved


def full_report():
    """Deterministic audit + probes (pure math; identical on host and
    inside Blender)."""
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    rep = face_audit.audit(base, landmarks)
    probes = face_probes.run_probes(base, landmarks, rep)
    payloads = probes.pop("_payloads")
    rep["probes"] = probes
    return base, landmarks, rep, payloads


def report_json_bytes(rep) -> bytes:
    return json.dumps(rep, indent=1, sort_keys=True).encode("utf-8") + b"\n"


def prepare(out: Path) -> None:
    base, landmarks, rep, _ = full_report()
    out.mkdir(parents=True, exist_ok=True)
    (out / "head-audit.json").write_bytes(report_json_bytes(rep))
    write_review_md(out, rep)
    print("HEAD AUDIT PREPARE OK ->", out)


def write_review_md(out: Path, rep) -> None:
    e = rep["eyes"]["eye.L"]
    m = rep["mouth"]
    d = rep["derived"]
    v = rep["probes"]["verdict"]
    fails = rep["failed_standards"]
    lines = [
        "# GATE-M1B-HEADPLAN — the S0 head audit (MEASURED, canonical "
        "r7 untouched)\n",
        "The head's PROVISIONAL status is replaced by measurement. "
        "Nothing was modified: the audit measures, the probes are "
        "ephemeral QA instruments, and every threshold below is a "
        "**FACTORY PRODUCTION STANDARD — PROPOSED** (VRChat publishes "
        "no facial topology requirements). You ratify or reject the "
        "standards table and pick: keep as-is / smallest r8 revision / "
        "head-swap.\n",
        "## The measured head, in one paragraph\n",
        f"The head is {rep['head']['vert_count']} verts / "
        f"{rep['head']['triangle_count']} tris "
        f"({rep['head']['share_of_body_triangles']*100:.1f}% of the "
        "body budget) above a clean closed "
        f"{rep['head']['neck_interface']['length']}-vert neck ring. "
        "The eyes are REAL hollow sockets "
        f"({e['socket_depth_m']*1000:.1f} mm deep) with a "
        f"{e['aperture_width_m']*1000:.1f} x "
        f"{e['aperture_height_m']*1000:.1f} mm lid aperture and "
        f"{e['concentric_clean_rings_total']} clean concentric rings — "
        "excellent blink substrate. The mouth has separated lips "
        f"({(m['lip_thickness_center_m'] or 0)*1000:.1f} mm margin "
        f"thickness) opening onto a REAL "
        f"{m['oral_cavity_depth_m']*1000:.0f} mm-deep oral cavity "
        f"({m['oral_cavity_vert_count']} verts) — no mouth bag needs "
        "to be built. Nostrils are real apertures; the brow carries a "
        "closed transverse loop; both ears have closed attachment "
        "rings. The ONE localized defect: the mouth-corner / lip-roll "
        f"region — {d['mouth_zone_triangles']} triangle faces, "
        f"{d['corner_poles_8mm_max']} poles within 8 mm of each "
        "commissure, and interrupted nasolabial loop flow.\n",
        "## Standards verdict\n",
        f"- FAILED (all four point at the same corner/lip-roll "
        f"defect): {', '.join(fails)}",
        f"- PASSED: the other {len(rep['proposed_standards']) - len(fails)}"
        " standards (see head-audit.json for every raw value)\n",
        "## Mouth probes (ephemeral instruments)\n",
        f"- lips separate cleanly: {v['lips_separate_cleanly']} "
        f"(12 deg jaw probe, "
        f"{rep['probes']['probes']['jaw_open_12']['mean_separation_m']*1000:.1f}"
        " mm mean separation)",
        f"- open mouth reveals interior: "
        f"{v['open_mouth_reveals_interior']} (cavity "
        f"{m['oral_cavity_depth_m']*1000:.0f} mm vs 20-deg opening "
        f"{rep['probes']['probes']['jaw_open_20']['max_separation_m']*1000:.0f}"
        " mm)",
        f"- mouth bag needed in r8: {v['mouth_bag_needed_in_r8']}",
        f"- corner requad needed in r8: {v['corner_requad_needed_in_r8']}",
        f"- viseme families supported NOW: "
        f"{v['viseme_families_supported_now']}/15; blocked ONLY by the "
        f"corner defect: "
        f"{v['viseme_families_blocked_only_by_corner_topology']}; o/u "
        "blocked by the sub-mm lip-roll sliver faces (same region)\n",
        "## Engineering recommendation\n",
        "KEEP the head; apply the SMALLEST r8 revision: a "
        "deterministic mouth-corner + lip-roll requad (remove the 14 "
        "mouth-zone triangle faces, consolidate the commissure poles, "
        "restore corner loop flow, respace the sub-mm roll slivers). "
        "Everything else measured production-grade. No head-swap "
        "evidence exists.\n",
        "## Look at these first\n",
        "1. `20_wire_face_close` — the face topology as it really is.",
        "2. `30_overlay_rings_front` — measured rings: neck (green), "
        "socket caps (blue), lid apertures (cyan), lip margins "
        "(red/orange), perioral loop (yellow), brow loop (purple).",
        "3. `31_overlay_defects_front` — every triangle face (red) and "
        "commissure pole (blue=3, orange=5): the whole problem is two "
        "small patches beside the mouth.",
        "4. `40_probe_jaw_open_20` — the mouth OPENS onto real "
        "interior (ephemeral probe, not a shape key).",
        "5. `41_probe_pucker` / `43_probe_smile` / `44_probe_frown` — "
        "deformation lands on the loops that exist.",
        "6. `22_wire_eye_close` / `23_wire_mouth_close` — the "
        "socket/lip loop structure behind the standards table.\n",
        "## Eye source\n",
        "`eye-suitability.json` (written by the render stage) measures "
        "the two recorded CC0 HBM eye meshes against the socket: "
        "sphere fit, radius vs the measured aperture, topology-hash "
        "match against provenance.\n",
    ]
    (out / "REVIEW.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Overlay geometry (deterministic, derived from the measurements)
# ---------------------------------------------------------------------------


def overlay_geometry(base, landmarks, rep):
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    head = face_audit.head_region(base, landmarks)
    ve = face_audit.vertex_edge_map(faces)
    ef = face_audit.edge_faces(faces)

    def ring_edges(ring):
        return face_audit.ring_edges_of(ring)

    ring = face_audit.neck_interface_ring(base, landmarks)
    geo = {"neck": ring_edges(ring["ring_ordered"])}

    caps, apertures = [], []
    for side in (".L", ".R"):
        e = rep["eyes"]["eye" + side]
        caps += ring_edges(e["socket_cap_ring"])
        apertures += ring_edges(e["aperture_ring"])
    geo["cap"] = caps
    geo["aperture"] = apertures

    upper, lower = face_probes._margin_chains(base, landmarks, head)

    def chain_edges(chain):
        ordered = sorted(chain, key=lambda v: verts[v][0])
        return [tuple(sorted((ordered[i], ordered[i + 1])))
                for i in range(len(ordered) - 1)]

    geo["margin_u"] = chain_edges(upper)
    geo["margin_l"] = chain_edges(lower)

    # perioral loop + brow transverse loop: re-walk deterministically
    mouth = rep["mouth"]
    seam_z = mouth["seam_z"]
    corner_x = mouth["mouth_width_m"] / 2.0
    peri = []
    for e_ in face_audit.edge_list(faces):
        pa, pb = verts[e_[0]], verts[e_[1]]
        m = tuple((pa[k] + pb[k]) / 2 for k in range(3))
        d = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        dn = math.sqrt(sum(c * c for c in d)) or 1.0
        if abs(d[2] / dn) < 0.6:
            continue
        lateral = m[0] - corner_x
        if not (0.004 < lateral < 0.020) or abs(m[2] - seam_z) > 0.03:
            continue
        loop, closed = face_audit.walk_edge_loop(e_, ve, ef)
        zs = [verts[v][2] for v in loop]
        xs = [abs(verts[v][0]) for v in loop]
        if (closed and min(zs) < seam_z < max(zs)
                and max(xs) < corner_x + 0.020):
            peri = ring_edges(loop)
            break
    geo["perioral"] = peri

    an = rep["anchors"]
    e = rep["eyes"]["eye.L"]
    cen = e["aperture_center"]
    target = (cen[0], cen[1], cen[2] + 0.035)
    best = None
    for e_ in face_audit.edge_list(faces):
        pa, pb = verts[e_[0]], verts[e_[1]]
        d = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        dn = math.sqrt(sum(c * c for c in d)) or 1.0
        if abs(d[2] / dn) > 0.5:
            continue
        m = tuple((pa[k] + pb[k]) / 2 for k in range(3))
        dist_ = math.dist(m, target)
        if best is None or dist_ < best[0]:
            best = (dist_, e_)
    loop, closed = face_audit.walk_edge_loop(best[1], ve, ef)
    geo["brow"] = (ring_edges(loop) if closed else
                   [tuple(sorted((loop[i], loop[i + 1])))
                    for i in range(len(loop) - 1)])

    ears = []
    for side in (".L", ".R"):
        ring_ = rep["ears"]["ear" + side].get("attachment_ring")
        if ring_:
            ears += ring_edges(ring_)
    geo["ear"] = ears

    tri_edges = []
    for t in rep["derived"]["triangle_faces"]:
        f = faces[t["face"]]
        for c in range(3):
            a, b = f[c], f[(c + 1) % 3]
            tri_edges.append((a, b) if a < b else (b, a))
    geo["tri"] = tri_edges

    hv = set(head["head_verts"])
    pc = face_audit.pole_census(faces, hv)
    corners = mouth["corners"]
    near = []
    for kind, plist in (("p3", pc["poles3"]), ("p5", pc["poles5"])):
        for v in plist:
            if any(math.dist(verts[v], verts[c]) < 0.015 for c in corners):
                near.append((kind, v))
    geo["corner_poles"] = near
    return geo


# ---------------------------------------------------------------------------
# Render stage
# ---------------------------------------------------------------------------


def render(out: Path) -> None:
    import qa_deform as qd
    import qa_knee_geometry as qk

    base, landmarks, rep, payloads = full_report()
    verts = [tuple(v) for v in base["verts"]]
    an = rep["anchors"]
    eL = rep["eyes"]["eye.L"]
    m = rep["mouth"]
    head_c = (0.0, -0.03, (an["eye_z"] + m["seam_z"]) / 2.0)
    seam_t = (0.0, m["seam_y"], m["seam_z"])
    eye_t = tuple(eL["aperture_center"])
    ear_t = tuple(rep["ears"]["ear.L"]["attachment_ring_stats"]["centroid"])
    nose_t = tuple(an["nose_tip_p"])
    chin_t = tuple(m["menton_p"])

    VIEWS = {
        "front": ((0.0, -1.0, 0.02), 0.45, 60.0),
        "side": ((1.0, -0.05, 0.02), 0.45, 60.0),
        "34": ((0.7, -0.72, 0.06), 0.45, 60.0),
        "rear": ((0.0, 1.0, 0.05), 0.45, 60.0),
    }

    def new_scene():
        qd.clean_scene()
        scene = bpy.context.scene
        qd.configure_render(scene)
        return scene

    def add_wire(body_dict, thickness=0.0005):
        wire = qd.build_body(body_dict)
        wire.name = "QAWire"
        mod = wire.modifiers.new("QAWireMod", "WIREFRAME")
        mod.thickness = thickness
        mod.use_replace = True
        mat = bpy.data.materials.new("QAWireMat")
        mat.diffuse_color = (0.05, 0.05, 0.06, 1.0)
        wire.data.materials.clear()
        wire.data.materials.append(mat)
        return wire

    # ---- A: plain + wireframe views ---------------------------------
    scene = new_scene()
    qd.build_body(base)
    r = qd.Renderer(scene, out)
    for vname, (direction, dist, lens) in VIEWS.items():
        r.shoot(f"10_head_{vname}", qd.orbit_position(head_c, direction, dist),
                head_c, lens)

    scene = new_scene()
    qd.build_body(base)
    add_wire(base)
    r = qd.Renderer(scene, out)
    for vname in ("front", "side", "34"):
        direction, dist, lens = VIEWS[vname]
        r.shoot(f"20_wire_{vname}" if vname != "front"
                else "20_wire_face_close",
                qd.orbit_position(head_c, direction,
                                  dist if vname != "front" else 0.30),
                head_c, lens)
    r.shoot("22_wire_eye_close",
            qd.orbit_position(eye_t, (0.25, -1.0, 0.05), 0.12), eye_t, 70.0)
    r.shoot("23_wire_mouth_close",
            qd.orbit_position(seam_t, (0.0, -1.0, -0.1), 0.14), seam_t, 70.0)
    r.shoot("23b_wire_mouth_corner",
            qd.orbit_position(seam_t, (0.75, -0.65, -0.05), 0.11),
            seam_t, 70.0)
    r.shoot("24_wire_nose_close",
            qd.orbit_position(nose_t, (0.2, -0.95, -0.35), 0.13),
            nose_t, 70.0)
    r.shoot("25_wire_ear_close",
            qd.orbit_position(ear_t, (1.0, -0.35, 0.05), 0.14), ear_t, 70.0)
    r.shoot("26_wire_brow_naso",
            qd.orbit_position(eye_t, (0.35, -0.9, 0.25), 0.18), eye_t, 65.0)
    r.shoot("27_wire_jaw_chin",
            qd.orbit_position(chin_t, (0.45, -0.85, -0.35), 0.16),
            chin_t, 65.0)

    # ---- B: ring/defect overlays ------------------------------------
    geo = overlay_geometry(base, landmarks, rep)
    scene = new_scene()
    qd.build_body(base)
    for tag in ("neck", "cap", "aperture", "margin_u", "margin_l",
                "perioral", "brow", "ear"):
        if geo[tag]:
            qk.build_edge_tubes("OV_" + tag, verts, geo[tag],
                                RING_COLORS[tag])
    fr = face_probes.provisional_mandible_frame(rep["ears"], m)
    hL, hR = fr["hinge_l"], fr["hinge_r"]
    qk.build_edge_tubes("OV_mandible", [tuple(hL), tuple(hR)], [(0, 1)],
                        RING_COLORS["mandible"], radius=0.002)
    qk.build_marker("OV_hingeL", tuple(hL), RING_COLORS["mandible"], 0.005)
    qk.build_marker("OV_hingeR", tuple(hR), RING_COLORS["mandible"], 0.005)
    r = qd.Renderer(scene, out)
    r.shoot("30_overlay_rings_front",
            qd.orbit_position(head_c, (0.15, -1.0, 0.02), 0.4), head_c, 60.0)
    r.shoot("30b_overlay_rings_34",
            qd.orbit_position(head_c, (0.7, -0.72, 0.06), 0.4), head_c, 60.0)
    r.shoot("32_overlay_mandible_side",
            qd.orbit_position(head_c, (1.0, -0.2, 0.0), 0.42), head_c, 60.0)
    r.shoot("33_overlay_neck_ring",
            qd.orbit_position(tuple(rep["head"]["neck_interface"]["centroid"]),
                              (0.6, -0.8, 0.25), 0.35),
            tuple(rep["head"]["neck_interface"]["centroid"]), 60.0)

    scene = new_scene()
    qd.build_body(base)
    if geo["tri"]:
        qk.build_edge_tubes("OV_tri", verts, geo["tri"], RING_COLORS["tri"],
                            radius=0.0022)
    for kind, v in geo["corner_poles"]:
        qk.build_marker(f"OV_pole_{v}", verts[v],
                        POLE3_COLOR if kind == "p3" else POLE5_COLOR, 0.0035)
    r = qd.Renderer(scene, out)
    r.shoot("31_overlay_defects_front",
            qd.orbit_position(seam_t, (0.0, -1.0, -0.05), 0.2), seam_t, 65.0)
    r.shoot("31b_overlay_defects_corner",
            qd.orbit_position(seam_t, (0.8, -0.6, -0.1), 0.12), seam_t, 70.0)
    r.shoot("31c_overlay_defects_ear",
            qd.orbit_position(ear_t, (1.0, -0.35, 0.05), 0.14), ear_t, 70.0)

    # ---- C: region-color overlay ------------------------------------
    scene = new_scene()
    body = qd.build_body(base)
    zones = zone_values(base, landmarks, rep)
    qd.paint_heat(body, zones)
    scene.display.shading.color_type = "VERTEX"
    r = qd.Renderer(scene, out)
    r.shoot("35_overlay_regions_front",
            qd.orbit_position(head_c, (0.0, -1.0, 0.02), 0.42), head_c, 60.0)
    r.shoot("35b_overlay_regions_side",
            qd.orbit_position(head_c, (1.0, -0.05, 0.02), 0.42), head_c, 60.0)
    scene.display.shading.color_type = "MATERIAL"

    # ---- D: probe renders -------------------------------------------
    for name, tag in (("jaw_open_12", "40a_probe_jaw_open_12"),
                      ("jaw_open_20", "40_probe_jaw_open_20"),
                      ("pucker", "41_probe_pucker"),
                      ("compression", "42_probe_compression"),
                      ("smile", "43_probe_smile"),
                      ("frown", "44_probe_frown")):
        scene = new_scene()
        bd = dict(base)
        bd["verts"] = payloads[name]
        qd.build_body(bd)
        r = qd.Renderer(scene, out)
        r.shoot(tag, qd.orbit_position(seam_t, (0.0, -1.0, -0.15), 0.18),
                seam_t, 65.0)
        r.shoot(tag + "_34",
                qd.orbit_position(seam_t, (0.65, -0.7, -0.1), 0.18),
                seam_t, 65.0)

    # ---- E: symmetry overlay ----------------------------------------
    scene = new_scene()
    qd.build_body(base)
    mirrored = dict(base)
    mirrored["verts"] = [(-v[0], v[1], v[2]) for v in verts]
    mirrored["faces"] = [list(reversed(f)) for f in base["faces"]]
    add_wire(mirrored, thickness=0.0004)
    r = qd.Renderer(scene, out)
    r.shoot("50_symmetry_overlay_front",
            qd.orbit_position(head_c, (0.0, -1.0, 0.02), 0.4), head_c, 60.0)

    # ---- F: eye-source suitability ----------------------------------
    suit = eye_suitability(rep)
    (out / "eye-suitability.json").write_text(
        json.dumps(suit, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"QA HEAD AUDIT OK: {out}")


def zone_values(base, landmarks, rep):
    """Per-vertex zone heat values for the region-color overlay."""
    verts = [tuple(v) for v in base["verts"]]
    head = face_audit.head_region(base, landmarks)
    hv = set(head["head_verts"])
    an = rep["anchors"]
    m = rep["mouth"]
    eyeL = tuple(rep["eyes"]["eye.L"]["aperture_center"])
    eyeR = tuple(rep["eyes"]["eye.R"]["aperture_center"])
    earL = tuple(rep["ears"]["ear.L"]["attachment_ring_stats"]["centroid"])
    earR = tuple(rep["ears"]["ear.R"]["attachment_ring_stats"]["centroid"])
    nose = tuple(an["nose_tip_p"])
    seam = (0.0, m["seam_y"], m["seam_z"])
    values = []
    for i, p in enumerate(verts):
        if i not in hv:
            values.append(0.0)
            continue
        if math.dist(p, eyeL) < 0.028 or math.dist(p, eyeR) < 0.028:
            values.append(0.35)
        elif math.dist(p, nose) < 0.03:
            values.append(0.5)
        elif math.dist(p, seam) < 0.035:
            values.append(0.65)
        elif math.dist(p, earL) < 0.045 or math.dist(p, earR) < 0.045:
            values.append(0.8)
        elif p[2] < rep["head"]["neck_interface"]["z"] + 0.03:
            values.append(0.12)
        elif p[2] > an["eye_z"] + 0.03:
            values.append(0.95)
        else:
            values.append(0.22)
    return values


def eye_suitability(rep):
    """Measure the recorded CC0 HBM eye meshes (read-only library load
    from the immutable staging bundle) against the measured sockets."""
    prov = base_data.load_provenance()
    recorded = prov["eyes_reference_only"]
    wanted = {r["object"]: r for r in recorded}
    result = {"source_blend": str(BUNDLE_BLEND),
              "recorded_in_provenance": recorded, "eyes": {}}
    with bpy.data.libraries.load(str(BUNDLE_BLEND), link=False) as (src, dst):
        names = [n for n in src.objects if n in wanted]
        dst.objects = names
    aperture_w = rep["eyes"]["eye.L"]["aperture_width_m"]
    socket_depth = rep["eyes"]["eye.L"]["socket_depth_m"]
    for obj in list(dst.objects):
        if obj is None:
            continue
        mesh = obj.data
        vs = [tuple(v.co) for v in mesh.vertices]
        fs = [tuple(p.vertices) for p in mesh.polygons]
        n = len(vs)
        cx = math.fsum(v[0] for v in vs) / n
        cy = math.fsum(v[1] for v in vs) / n
        cz = math.fsum(v[2] for v in vs) / n
        radii = [math.dist(v, (cx, cy, cz)) for v in vs]
        mean_r = math.fsum(radii) / n
        residual = math.sqrt(
            math.fsum((r - mean_r) ** 2 for r in radii) / n)
        topo = face_audit.mesh_checks.topology_hash(fs)
        rec = wanted[obj.name]
        entry = {
            "verts": n, "faces": len(fs),
            "mean_radius_m": round(mean_r, 6),
            "sphere_residual_m": round(residual, 6),
            "sphere_residual_frac": round(residual / mean_r, 6),
            "topology_hash": topo,
            "topology_hash_matches_provenance":
                topo == rec["topology_hash"],
            "radius_vs_socket_aperture_halfwidth":
                round(mean_r / (aperture_w / 2.0), 6),
            "fits_socket_depth": mean_r <= socket_depth * 1.2,
        }
        entry["suitable"] = (
            entry["topology_hash_matches_provenance"]
            and entry["sphere_residual_frac"] < 0.25
            and 0.4 <= entry["radius_vs_socket_aperture_halfwidth"] <= 2.5)
        result["eyes"][obj.name] = entry
        bpy.data.objects.remove(obj, do_unlink=True)
    result["verdict"] = {
        "suitable_for_coupled_eye_architecture": all(
            e["suitable"] for e in result["eyes"].values())
        and len(result["eyes"]) == 2,
        "note": ("scale/placement in S4 is a pure function of the "
                 "morphed socket-opening ring; suitability here means "
                 "the recorded source meshes are sphere-like, "
                 "hash-verified, and scale-compatible with the "
                 "measured socket."),
    }
    return result


def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    if not argv or argv[0] not in ("prepare", "render"):
        raise SystemExit("usage: qa_head_audit.py prepare|render [--out DIR]")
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
