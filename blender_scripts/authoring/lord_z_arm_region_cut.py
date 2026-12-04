"""CUT THE OLD ARMS OFF THE BODY, and record the two seams the cut leaves.

Gary's decision (2026-09-14): rebuild both arms from the Meshy master,
beginning beneath the vest edge on the torso side so the humeral
centre, shoulder cap, axilla, deltoid, biceps, triceps, elbow and
forearm are one region, ending at the approved wrist seam, with the
torso, the vest and the approved hand protected outside measured
transition masks.

The canonical-connector rule (docs/r14/CANONICAL-REGION-CONNECTORS.md)
is that THE BODY DEFINES THE SEAM and the replacement terminates in an
exact copy of it. This stage removes the arm region from the body and
records the two closed loops the removal leaves, so the rebuilt arm can
be resampled onto them and welded vertex i to vertex i:

  * THE WRIST SEAM is the approved hand connector's own plane
    (`0.2.1-connectors/<side>/connector.json`, `frame.origin` and
    `frame.normal`): the region is bisected there, so the hand's collar
    keeps the ring it was lofted to and not one vertex of the hand moves.
  * THE SHOULDER SEAM is not a plane. Lord Z's vest is open at the sides
    -- its front and back panels meet only over the shoulder straps --
    so no plane follows the vest edge over the acromion and also passes
    under the axilla without slicing the flank (measured: the best
    plane through the strap edges is sagittal, x = 184 mm, and would
    have taken the flank with the arm). The seam is therefore the
    BOUNDARY OF THE REGION, and the region is source-bounded: every face
    within `--reach-radii` of the measured humeral sphere's radius from
    its centre, or within `--reach-radii` of the local section radius
    from the source arm centreline, that is not the vest and not the
    hand. Where the vest strap overlies the deltoid the seam runs along
    the strap edge; under the axilla it runs where the sphere bound
    ends. Both are measurements of the source, and neither is a fraction
    of a bone.

THE REGION is a face flood from the face nearest the source elbow
landmark over the allowed faces. Garment faces are told from skin by
the base-colour classifier calibrated on this character
(`lb_retopo.common.classify_colours`); the vest is the garment
component that touches the torso, with every island it encloses
filled (the texture's highlights classify as skin in patches, and a
vest with 13,000 faces of holes in it is not a barrier); the armband
and the cuff are the garment components that live entirely inside the
arm and are cut away WITH the arm, to be rebuilt as their own objects.

Each seam loop is recorded ordered, counter-clockwise about its own
fitted normal, anchored by the hand connector's rule (vertex zero is
the loop vertex whose angle about +normal is closest to +tangent_u,
tangent_u being world +Z projected onto the loop plane), with world
coordinates, normals, UVs, weights and shape-key participation per
vertex, and its RMS distance from its fitted plane -- the wrist's is
zero by construction, the shoulder's is what it is. The removed faces
are saved as their own objects beside the socket, with their weights,
for the baseline weight transfer later; nothing outside the region
changes and the stage proves it by digest.

    python -m tools.lb_qa lord_z_arm_region_cut -- \
        --subject <rigged.blend> --out <dir> \
        --wrist-left <connector.json> --wrist-right <connector.json> \
        --shoulder-landmarks <source-shoulder-landmarks.json> \
        --landmarks <source-arm-landmarks.json> --centreline <source-arm-centreline.json>
        [--reach-radii 1.5] [--cap-reach-radii 2.4] [--cap-medial-mm 30]         [--min-garment-faces 20] [--vest-hem-mm 40] [--hem-drop-mm 30]

THE SUBJECT MUST BE A CLOSED SURFACE ALONG THE SEAMS. The seam is
"an edge of a removed face that a surviving face still uses", so a hole
touching the region boundary is a gap in the loop, and the stage
refuses with `seam_diagnostics` naming the loose ends. That is how the
budget reclaim (1.0.0) was found to have punched 99 isolated pinholes
into a body that had ZERO open edges -- one of them the quad under the
Left vest edge, another a strip across the Left wrist ring -- for 193
triangles. This stage therefore takes the closed 0.9.7 body, and the
reclaim, if it is ever applied, is applied after assembly and never as
scattered single faces.

It approves nothing; the rebuilt arm is judged by Gary at rest.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import bmesh                                             # noqa: E402
import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Vector                             # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "blender_scripts" / "qa") not in sys.path:
    sys.path.insert(0, str(REPO / "blender_scripts" / "qa"))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction('lord_z_arm_region_cut')

from blender_scripts.authoring.lb_retopo.common import MAT_CLASSES  # noqa: E402
import triangle_budget_probe as tbp                      # noqa: E402

SCHEMA = "af-arm-region-cut/1"
STAGE = "lord_z_arm_region_cut"
DEFAULT_REACH_RADII = 1.5
DEFAULT_MIN_GARMENT_FACES = 20
MAX_ISLAND_FACES = 300
PLANE_EPS_M = 1e-4       # 0.1 mm: a vertex this close to the plane is snapped onto it, not split into a sliver
NEWLINE = chr(10)

GARMENT = {cid for cid, name in MAT_CLASSES.items() if name in ("cloth_green", "cloth_dark", "gold")}
BODY_FAMILIES = ("torso", "neck", "head", "leg_left", "leg_right", "tail", "other")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _refuse(message):
    raise SystemExit("REFUSED: %s" % message)


def components(face_set, adjacency):
    """Connected components of a face set under edge adjacency."""
    seen, out = set(), []
    for start in face_set:
        if start in seen:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            f = stack.pop()
            comp.append(f)
            for g in adjacency[f]:
                if g in face_set and g not in seen:
                    seen.add(g)
                    stack.append(g)
        out.append(comp)
    return out


def fit_plane(points):
    centre = points.mean(axis=0)
    u, s, vt = np.linalg.svd(points - centre, full_matrices=False)
    normal = vt[2]
    rms = float(np.sqrt(((points - centre) @ normal) ** 2).mean())
    return centre, normal / np.linalg.norm(normal), rms


def order_loop(edge_pairs):
    """Walk boundary edges into one closed loop of vertex indices."""
    nbr = {}
    for a, b in edge_pairs:
        nbr.setdefault(a, []).append(b)
        nbr.setdefault(b, []).append(a)
    if any(len(v) != 2 for v in nbr.values()):
        bad = [k for k, v in nbr.items() if len(v) != 2]
        return None, "loop is not a simple cycle at vertices %s" % bad[:6]
    start = min(nbr)
    loop, prev, cur = [start], None, start
    while True:
        a, b = nbr[cur]
        nxt = a if a != prev else b
        if nxt == start:
            break
        loop.append(nxt)
        prev, cur = cur, nxt
        if len(loop) > len(nbr):
            return None, "loop walk did not close"
    if len(loop) != len(nbr):
        return None, "boundary is more than one loop (%d of %d vertices)" % (len(loop), len(nbr))
    return loop, None


def seam_diagnostics(edges, co, edge_count, scale_mm):
    """Why a seam is not one simple loop: every vertex whose degree in the
    seam-edge graph is not 2, with its coordinate, its seam edges and how
    many faces each of those edges still has in the socket."""
    nbr = {}
    for a, b in edges:
        nbr.setdefault(a, []).append(b)
        nbr.setdefault(b, []).append(a)
    out = {"edges": len(edges), "vertices": len(nbr), "odd": []}
    for v, ns in sorted(nbr.items()):
        if len(ns) == 2:
            continue
        out["odd"].append({
            "vertex": int(v), "degree": len(ns),
            "co_mm": [round(float(x) * scale_mm, 3) for x in co[v]],
            "edges": [{"to": int(n), "faces_in_socket": int(edge_count.get(tuple(sorted((v, n))), 0)),
                       "length_mm": round(float(np.linalg.norm(co[v] - co[n])) * scale_mm, 3)}
                      for n in ns]})
    return out


def record_loop(body, mesh, loop, origin, normal, tangent_u, tangent_v, scale_mm, keys):
    """The connector record for one seam loop, in the hand connector's shape."""
    coords = np.array([tuple(mesh.vertices[i].co) for i in loop])
    # counter-clockwise about +normal
    rel = coords - origin
    angles = np.arctan2(rel @ tangent_v, rel @ tangent_u)
    signed = 0.0
    for k in range(len(loop)):
        a, b = rel[k], rel[(k + 1) % len(loop)]
        signed += (a @ tangent_u) * (b @ tangent_v) - (a @ tangent_v) * (b @ tangent_u)
    if signed < 0:
        loop = loop[::-1]
        coords = coords[::-1]
        rel = rel[::-1]
        angles = angles[::-1]
    anchor = int(np.argmin(np.abs(np.arctan2(np.sin(angles), np.cos(angles)))))
    loop = loop[anchor:] + loop[:anchor]
    coords = np.array([tuple(mesh.vertices[i].co) for i in loop])
    gname = {g.index: g.name for g in body.vertex_groups}
    uv_layer = mesh.uv_layers.active
    uv_of = {}
    if uv_layer is not None:
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                vi = mesh.loops[li].vertex_index
                if vi not in uv_of:
                    uv_of[vi] = [round(float(v), 6) for v in uv_layer.data[li].uv]
    participation = {}
    for name, deltas in keys:
        moved = [int(i) for i in loop if float(np.linalg.norm(deltas[i])) > 1e-7]
        if moved:
            participation[name] = len(moved)
    return loop, {
        "vertex_count": len(loop),
        "anchor": {"rule": "the loop vertex whose angle about +normal is closest to "
                           "+tangent_u, where tangent_u is world +Z projected onto the cut plane",
                   "source_vertex_index": int(loop[0])},
        "winding": "counter-clockwise about +normal",
        "vertex_indices": [int(i) for i in loop],
        "world_coordinates": [[round(float(v), 7) for v in c] for c in coords],
        "local_coordinates": [[round(float(v), 7) for v in
                               ((c - origin) @ tangent_u, (c - origin) @ tangent_v,
                                (c - origin) @ normal)] for c in coords],
        "normals": [[round(float(v), 6) for v in mesh.vertices[i].normal] for i in loop],
        "uvs": [uv_of.get(int(i)) for i in loop],
        "weights": [{gname[e.group]: round(float(e.weight), 9) for e in mesh.vertices[i].groups}
                    for i in loop],
        "shape_key_participation": participation,
        "circumference_mm": round(float(sum(np.linalg.norm(coords[(k + 1) % len(loop)] - coords[k])
                                            for k in range(len(loop)))) * scale_mm, 3),
    }


def main():
    args = _args()
    for k in ("subject", "out", "wrist_left", "wrist_right", "shoulder_landmarks",
              "landmarks", "centreline"):
        if not args.get(k):
            _refuse("--%s is required" % k)
    subject = Path(args["subject"]).resolve()
    out_dir = Path(args["out"]).resolve()
    socket_out = out_dir / "socket.blend"
    if socket_out.exists():
        _refuse("%s already exists; a stage directory is written once" % socket_out)
    reach_radii = float(args.get("reach_radii", DEFAULT_REACH_RADII))
    vest_hem_m = float(args.get("vest_hem_mm", 0.0)) / 1000.0
    hem_drop_m = float(args.get("hem_drop_mm", 30.0)) / 1000.0
    cap_reach_radii = float(args.get("cap_reach_radii", 2.4))
    island_faces = int(args.get("island_faces", 40))
    cap_medial_m = float(args.get("cap_medial_mm", 30.0)) / 1000.0
    min_garment = int(args.get("min_garment_faces", DEFAULT_MIN_GARMENT_FACES))
    subject_sha = sha256_of(subject)
    shoulder_lm = json.loads(Path(args["shoulder_landmarks"]).read_text(encoding="utf-8"))
    landmarks = json.loads(Path(args["landmarks"]).read_text(encoding="utf-8"))
    centreline = json.loads(Path(args["centreline"]).read_text(encoding="utf-8"))
    offset_mm = np.array(centreline["registration"]["offset_mm"], dtype=np.float64)
    wrist_docs = {"Left": json.loads(Path(args["wrist_left"]).read_text(encoding="utf-8")),
                  "Right": json.loads(Path(args["wrist_right"]).read_text(encoding="utf-8"))}

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(args.get("mesh", "Beeruz_Body"))
    arm = bpy.data.objects.get(args.get("armature", "Beeruz_Armature"))
    if body is None or arm is None:
        _refuse("the subject lacks the body mesh or the armature")
    if body.matrix_world != body.matrix_world.Identity(4):
        _refuse("the body carries a non-identity world transform")
    mesh = body.data
    scale_mm = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    n_faces_before = len(mesh.polygons)
    n_verts_before = len(mesh.vertices)
    co = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
    keys = []
    if mesh.shape_keys:
        basis = None
        for block in mesh.shape_keys.key_blocks:
            pts = np.empty(len(block.data) * 3, dtype=np.float64)
            block.data.foreach_get("co", pts)
            pts = pts.reshape(-1, 3)
            if basis is None:
                basis = pts
                continue
            keys.append((block.name, pts - basis))
    before_rows = {v.index: tuple(sorted((g.group, round(g.weight, 9)) for g in v.groups))
                   for v in mesh.vertices}

    # ---- classes, families, adjacency ----------------------------------
    classes, mat_name = tbp.face_colour_classes(body)
    gname = {g.index: g.name for g in body.vertex_groups}
    vfam = []
    for v in mesh.vertices:
        mass = {}
        for g in v.groups:
            fam = tbp.family_of(gname[g.group])
            mass[fam] = mass.get(fam, 0.0) + g.weight
        vfam.append(max(mass, key=mass.get) if mass else "unweighted")
    face_fam = []
    for poly in mesh.polygons:
        fams = [vfam[i] for i in poly.vertices]
        face_fam.append(max(set(fams), key=fams.count))
    edge_faces = {}
    for poly in mesh.polygons:
        for e in poly.edge_keys:
            edge_faces.setdefault(e, []).append(poly.index)
    adjacency = {i: set() for i in range(len(mesh.polygons))}
    for faces in edge_faces.values():
        for a in faces:
            for b in faces:
                if a != b:
                    adjacency[a].add(b)
    centroids = np.array([co[list(p.vertices)].mean(axis=0) for p in mesh.polygons])
    vert_faces = {}
    for poly in mesh.polygons:
        for vi in poly.vertices:
            vert_faces.setdefault(int(vi), []).append(poly.index)
    garment_faces = {i for i in range(len(mesh.polygons)) if int(classes[i]) in GARMENT}
    comps = components(garment_faces, adjacency)
    comps = [c for c in comps if len(c) >= min_garment]
    vest = set()
    small = []
    for comp in comps:
        fams = {face_fam[i] for i in comp}
        if fams & set(BODY_FAMILIES) or len(comp) > 2000:
            vest |= set(comp)
        else:
            small.append(comp)
    # fill every non-vest component the vest encloses: texture highlights
    # classify as skin in patches, and a barrier with holes is not one
    non_vest = set(range(len(mesh.polygons))) - vest
    skin_comps = sorted(components(non_vest, adjacency), key=len, reverse=True)
    islands_filled = 0
    # only SMALL islands: a texture highlight is tens of faces; the exposed
    # chest and abdomen are thousands, and they are enclosed by garments
    # (vest, sash, trousers) too -- filling them took the arm's skin with them
    for comp in skin_comps[1:]:
        if len(comp) > MAX_ISLAND_FACES:
            continue
        if all(all((g in vest) or (g in comp) for g in adjacency[f]) for f in comp):
            vest |= set(comp)
            islands_filled += len(comp)

    report = {
        "schema": SCHEMA, "stage": STAGE,
        "subject": str(subject), "subject_sha256": subject_sha,
        "mesh": body.name, "armature": arm.name,
        "evidence": {
            "wrist_connectors": {s: {"path": args["wrist_%s" % s.lower()],
                                     "sha256": sha256_of(args["wrist_%s" % s.lower()])}
                                 for s in ("Left", "Right")},
            "shoulder_landmarks": {"path": args["shoulder_landmarks"],
                                   "sha256": sha256_of(args["shoulder_landmarks"])},
            "landmarks": {"path": args["landmarks"], "sha256": sha256_of(args["landmarks"])},
            "centreline": {"path": args["centreline"], "sha256": sha256_of(args["centreline"]),
                           "registration_offset_mm": offset_mm.tolist()}},
        "parameters": {"reach_radii": reach_radii, "cap_reach_radii": cap_reach_radii,
                       "cap_medial_mm": cap_medial_m * 1000.0, "vest_hem_mm": vest_hem_m * 1000.0,
                       "hem_drop_mm": hem_drop_m * 1000.0,
                       "min_garment_faces": min_garment, "basecolor_material": mat_name},
        "garments": {"vest_faces": len(vest), "vest_islands_filled": islands_filled,
                     "small_components": [len(c) for c in small]},
        "sides": {}, "refusals": [],
    }

    removed_faces = {}
    planes = {}
    for side in ("Left", "Right"):
        hum = np.array(shoulder_lm["sides"][side]["humeral_head"]["centre_candidate_mm"]) / scale_mm
        elbow = (np.array(landmarks[side]["elbow_waist"]["centre_mm"]) - offset_mm) / scale_mm
        hand_fam = "hand_%s" % side.lower()
        # --- the source bound: the humeral sphere and the arm centreline ---
        r_sphere = float(shoulder_lm["sides"][side]["humeral_head"]["radius_mm"]) / scale_mm
        stations = centreline["sides"][side]["stations"]
        st_centre = (np.array([st["centre_mm"] for st in stations]) - offset_mm) / scale_mm
        st_radius = np.array([st["equivalent_radius_mm"] for st in stations]) / scale_mm
        d_sphere = np.linalg.norm(centroids - hum, axis=1)
        d_st = np.linalg.norm(centroids[:, None, :] - st_centre[None, :, :], axis=2)
        nearest = np.argmin(d_st, axis=1)
        in_sphere = d_sphere <= reach_radii * r_sphere
        in_tube = d_st[np.arange(len(centroids)), nearest] <= reach_radii * st_radius[nearest]
        # THE SHOULDER CAP. The vest edge lies 1.6-2.2 humeral radii from
        # the humeral centre; at --reach-radii 1.5 the flood stops on the
        # deltoid skin a finger's width below it and the seam leaves a
        # strip of old skin under the old sleeve edge (the "torn" band
        # Gary saw). Faces above the axilla and lateral of the torso are
        # allowed out to --cap-reach-radii; the pectoral, medial of the
        # humeral centre, is not.
        in_cap = ((d_sphere <= cap_reach_radii * r_sphere)
                  & (centroids[:, 2] >= hum[2] - hem_drop_m)
                  & ((centroids[:, 2] >= hum[2])                       # above the centre: the cap itself
                     | (np.abs(centroids[:, 0]) >= abs(hum[0]) - cap_medial_m)))   # below: not the pectoral
        wd = wrist_docs[side]
        w_origin = np.array(wd["frame"]["origin"], dtype=np.float64)
        w_normal = np.array(wd["frame"]["normal"], dtype=np.float64)
        w_normal /= np.linalg.norm(w_normal)
        # the wrist normal points distal (toward the hand) in the connector frame
        # --- the flood ---------------------------------------------------
        seed = int(np.argmin(np.linalg.norm(centroids - elbow, axis=1)))
        allowed = np.array([(i not in vest) and (face_fam[i] != hand_fam)
                            and (in_sphere[i] or in_tube[i] or in_cap[i])
                            and ((centroids[i] - w_origin) @ w_normal < 0.0)
                            for i in range(len(mesh.polygons))])
        if not allowed[seed]:
            _refuse("%s: the seed face at the elbow is not an allowed face" % side)
        region, stack = {seed}, [seed]
        while stack:
            f = stack.pop()
            for g in adjacency[f]:
                if allowed[g] and g not in region:
                    region.add(g)
                    stack.append(g)
        fams = {}
        for i in region:
            fams[face_fam[i]] = fams.get(face_fam[i], 0) + 1
        allowed_fams = {}
        for i in np.flatnonzero(allowed):
            allowed_fams[face_fam[i]] = allowed_fams.get(face_fam[i], 0) + 1
        # what stopped the flood: allowed faces adjacent to the region that are not in it
        # cannot exist by construction; so count the region's neighbours by reason
        blocked = {"vest": 0, "hand": 0, "outside_bound": 0, "distal_of_wrist": 0}
        for i in region:
            for g in adjacency[i]:
                if g in region:
                    continue
                if g in vest:
                    blocked["vest"] += 1
                elif face_fam[g] == hand_fam:
                    blocked["hand"] += 1
                elif not (in_sphere[g] or in_tube[g] or in_cap[g]):
                    blocked["outside_bound"] += 1
                elif (centroids[g] - w_origin) @ w_normal >= 0.0:
                    blocked["distal_of_wrist"] += 1
        # --- the vest hem: a measured transition mask on the vest -------------
        # Gary (2026-09-15): the vest-to-deltoid transition is torn and
        # jagged. The old retopo's sleeve edge is a thin sheet of 13 mm
        # quads; the master's is a rolled hem. So the region takes the
        # vest faces within --vest-hem-mm of the sleeve edge it borders
        # (Euclidean, face centroid to the edge vertices), above the
        # axilla (centroid z within --hem-drop-mm below the humeral
        # centre) and inside the humeral bound, so the seam lands on the
        # smooth vest cap and the hem itself is rebuilt from the master.
        hem_faces = set()
        hem_diag = {}
        if vest_hem_m > 0.0:
            # measured from EVERY vertex of the region, not only where the
            # flood met the vest: the vest's panel edges hang beside the
            # arm without touching it, and they are the torn edge
            edge_verts = {int(vi) for i in region for vi in mesh.polygons[i].vertices}
            hem_diag = {"edge_vertices": len(edge_verts), "within_distance": 0, "above_floor": 0, "in_bound": 0}
            if edge_verts:
                from mathutils.kdtree import KDTree
                kd = KDTree(len(edge_verts))
                for k, vi in enumerate(sorted(edge_verts)):
                    kd.insert(Vector(co[vi].tolist()), k)
                kd.balance()
                edge_pts = None
                z_floor = hum[2] - hem_drop_m
                for i in vest:
                    vco = co[list(mesh.polygons[i].vertices)]
                    # by the face's nearest vertex, not its centroid: a collapsed
                    # panel face can touch the edge with a centroid far away
                    dmin = min(kd.find(Vector(v.tolist()))[2] for v in vco)
                    if dmin > vest_hem_m:
                        continue
                    hem_diag["within_distance"] += 1
                    if vco[:, 2].max() < z_floor:
                        continue
                    hem_diag["above_floor"] += 1
                    if np.min(np.linalg.norm(vco - hum, axis=1)) > cap_reach_radii * r_sphere:
                        continue
                    hem_diag["in_bound"] += 1
                    hem_faces.add(int(i))
                # only the hem faces connected to the region through hem faces
                grown, stack = set(), [i for i in region]
                reach = set(region) | hem_faces
                seen = set(region)
                while stack:
                    f = stack.pop()
                    for g in adjacency[f]:
                        if g in reach and g not in seen:
                            seen.add(g)
                            stack.append(g)
                            if g in hem_faces:
                                grown.add(g)
                hem_faces = grown
                region |= hem_faces
        # --- one simple boundary: fill enclosed islands, open pinches --------
        # A region grown by distance can enclose a face or two it did not
        # take (a second boundary loop) and can touch itself at a vertex
        # (a boundary vertex of degree four). Both make the seam
        # unrecordable, so islands up to --island-faces are taken and at
        # a pinch every face around the vertex is taken, up to three
        # rounds; what was taken is recorded.
        repair = {"islands_filled": 0, "pinch_faces_taken": 0, "rounds": 0}
        for _round in range(3):
            changed = False
            outside = set(range(len(mesh.polygons))) - region
            for comp in components(outside, adjacency):
                if len(comp) > island_faces:
                    continue
                cs = set(comp)
                if all(all((g in region) or (g in cs) for g in adjacency[f]) for f in comp)                         and not any(face_fam[f] == hand_fam for f in comp):
                    region |= cs
                    repair["islands_filled"] += len(cs)
                    changed = True
            degree = {}
            for f in region:
                for g in adjacency[f]:
                    if g in region:
                        continue
                    shared = set(mesh.polygons[f].vertices) & set(mesh.polygons[g].vertices)
                    if len(shared) >= 2:
                        for vi in shared:
                            degree[vi] = degree.get(vi, 0) + 1
            pinched = [vi for vi, d in degree.items() if d > 2]
            for vi in pinched:
                for f in vert_faces.get(vi, ()):
                    if f not in region and face_fam[f] != hand_fam                             and (centroids[f] - w_origin) @ w_normal < 0.0:
                        region.add(f)
                        repair["pinch_faces_taken"] += 1
                        changed = True
            repair["rounds"] = _round + 1
            if not changed:
                break
        removed_faces[side] = region
        planes[side] = {"wrist": (w_origin, w_normal)}
        report["sides"][side] = {
            "seed_face": seed,
            "region_faces_before_cut": len(region),
            "region_families": fams,
            "allowed_faces_by_family": allowed_fams,
            "region_neighbours_blocked_by": blocked,
            "region_bbox_mm": [[round(float(v) * scale_mm, 1) for v in centroids[list(region)].min(axis=0)],
                               [round(float(v) * scale_mm, 1) for v in centroids[list(region)].max(axis=0)]],
            "region_garment_faces": int(sum(1 for i in region if int(classes[i]) in GARMENT)),
            "vest_hem_faces_taken": len(hem_faces),
            "boundary_repair": repair,
            "vest_hem_diagnostics": hem_diag,
            "vest_hem_mm": vest_hem_m * scale_mm,
            "region_bound": {"humeral_sphere_radius_mm": round(r_sphere * scale_mm, 3),
                             "reach_radii": reach_radii,
                             "faces_in_sphere": int(in_sphere.sum()),
                             "faces_in_tube": int(in_tube.sum()),
                             "source": "within reach_radii x the humeral sphere radius of its "
                                       "centre, or reach_radii x the local section radius of "
                                       "the source arm centreline"},
            "wrist_plane": {"origin_m": [round(float(v), 7) for v in w_origin],
                            "normal": [round(float(v), 7) for v in w_normal],
                            "source": "the approved hand connector's frame"},
            "humeral_centre_m": [round(float(v), 6) for v in hum],
        }

    # ---- the cut, both sides, one bmesh --------------------------------
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    old_index = bm.verts.layers.int.new("af_old_index")
    for v in bm.verts:
        v[old_index] = v.index
    side_tag = bm.faces.layers.int.new("af_arm_side")   # 0 body, 1 Left, 2 Right
    for k, side in enumerate(("Left", "Right"), start=1):
        for i in removed_faces[side]:
            bm.faces[i][side_tag] = k
    for k, side in enumerate(("Left", "Right"), start=1):
        for which in ("wrist",):
            origin, normal = planes[side][which]
            faces = [f for f in bm.faces if f[side_tag] == k]
            verts = {v for f in faces for v in f.verts}
            edges = {e for f in faces for e in f.edges}
            geom = list(verts) + list(edges) + faces
            bmesh.ops.bisect_plane(bm, geom=geom, dist=PLANE_EPS_M,
                                   plane_co=Vector(origin.tolist()),
                                   plane_no=Vector(normal.tolist()),
                                   use_snap_center=False, clear_outer=False, clear_inner=False)
            bm.faces.ensure_lookup_table()
    # remove the faces strictly between the planes; keep the rest of the region on the body
    doomed = []
    for f in bm.faces:
        k = f[side_tag]
        if k == 0:
            continue
        side = ("Left", "Right")[k - 1]
        c = np.array(f.calc_center_median())
        wo, wn = planes[side]["wrist"]
        if (c - wo) @ wn < 0.0:
            doomed.append(f)
    # save the doomed faces as their own meshes first (with weights)
    removed_meshes = {}
    for k, side in enumerate(("Left", "Right"), start=1):
        sub = [f for f in doomed if f[side_tag] == k]
        vmap = {}
        rm = bmesh.new()
        dl = rm.verts.layers.deform.verify()
        src_dl = bm.verts.layers.deform.active
        for f in sub:
            vs = []
            for v in f.verts:
                if v not in vmap:
                    nv = rm.verts.new(v.co)
                    if src_dl is not None:
                        for gi, w in v[src_dl].items():
                            nv[dl][gi] = w
                    vmap[v] = nv
                vs.append(vmap[v])
            try:
                rm.faces.new(vs)
            except ValueError:
                pass
        me = bpy.data.meshes.new("Beeruz_ArmRemoved_%s" % side)
        rm.to_mesh(me)
        rm.free()
        ob = bpy.data.objects.new("Beeruz_ArmRemoved_%s" % side, me)
        for g in body.vertex_groups:
            ob.vertex_groups.new(name=g.name)
        bpy.context.scene.collection.objects.link(ob)
        ob.hide_render = True
        removed_meshes[side] = ob
        report["sides"][side]["removed_faces"] = len(sub)
        report["sides"][side]["removed_triangles"] = int(sum(max(1, len(f.verts) - 2) for f in sub))
    # THE SEAM EDGES ARE THE EDGES THE CUT CREATES: an edge of a doomed face
    # that a surviving face still uses. Recorded by coordinates before the
    # deletion, because indices change with it, and because the socket has
    # other open edges of its own (the budget reclaim, the mouth) that are
    # not seams.
    doomed_set = set(doomed)
    seam_keys = {}
    for k, side in enumerate(("Left", "Right"), start=1):
        keys_side = set()
        for f in doomed:
            if f[side_tag] != k:
                continue
            for e in f.edges:
                if any(g not in doomed_set for g in e.link_faces):
                    a = tuple(round(float(v), 7) for v in e.verts[0].co)
                    b = tuple(round(float(v), 7) for v in e.verts[1].co)
                    keys_side.add(tuple(sorted((a, b))))
        seam_keys[side] = keys_side
    bmesh.ops.delete(bm, geom=doomed, context="FACES_ONLY")
    orphans = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=orphans, context="VERTS")
    bm.to_mesh(mesh)
    mesh.update()
    bm.free()
    # shape keys: restore explicitly for surviving OLD vertices; NEW vertices
    # (created by the bisect, index -1 in the layer... bmesh gives new verts
    # the layer default 0, so tag them by coordinate instead)
    old_attr = mesh.attributes.get("af_old_index")
    old_idx = np.empty(len(mesh.vertices), dtype=np.int32)
    old_attr.data.foreach_get("value", old_idx)
    new_co = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
    is_old = np.array([np.linalg.norm(new_co[k] - co[old_idx[k]]) < 1e-9
                       for k in range(len(mesh.vertices))])
    keys_socket = []          # the same deltas, indexed by the SOCKET's vertices
    if mesh.shape_keys:
        blocks = list(mesh.shape_keys.key_blocks)
        base_pts = np.empty(len(blocks[0].data) * 3, dtype=np.float64)
        blocks[0].data.foreach_get("co", base_pts)
        base_pts = base_pts.reshape(-1, 3)
        for block, (name, deltas) in zip(blocks[1:], keys):
            if block.name != name:
                _refuse("shape key order changed across the cut")
            target = base_pts.copy()
            target[is_old] += deltas[old_idx[is_old]]
            block.data.foreach_set("co", target.reshape(-1))
            keys_socket.append((name, target - base_pts))
    mesh.update()

    # ---- the loops: the wrist on its plane, the shoulder as what is left ----
    edge_count = {}
    for poly in mesh.polygons:
        for e in poly.edge_keys:
            edge_count[e] = edge_count.get(e, 0) + 1
    new_co = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
    key_of = {tuple(round(float(v), 7) for v in new_co[i]): i for i in range(len(new_co))}
    connectors = {}
    claimed = set()
    for side in ("Left", "Right"):
        connectors[side] = {}
        hum = np.array(report["sides"][side]["humeral_centre_m"])
        w_origin, w_normal = planes[side]["wrist"]
        near_side = []
        for a, b in seam_keys[side]:
            ia, ib = key_of.get(a), key_of.get(b)
            if ia is None or ib is None:
                continue
            near_side.append(tuple(sorted((ia, ib))))
        report["sides"][side]["seam_edges_created"] = len(near_side)
        report["sides"][side]["seam_edges_open_in_socket"] = int(
            sum(1 for e in near_side if edge_count.get(e, 0) == 1))
        wrist_edges = [e for e in near_side
                       if abs((new_co[e[0]] - w_origin) @ w_normal) < 1e-5
                       and abs((new_co[e[1]] - w_origin) @ w_normal) < 1e-5
                       and np.linalg.norm(new_co[e[0]] - w_origin) < 0.15]
        shoulder_edges = [e for e in near_side if e not in set(wrist_edges) and e not in claimed]
        for which, edges in (("wrist", wrist_edges), ("shoulder", shoulder_edges)):
            loop, why = order_loop(edges)
            if loop is None:
                report["refusals"].append("%s %s seam: %s" % (side, which, why))
                report["sides"][side].setdefault("seam_diagnostics", {})[which] =                     seam_diagnostics(edges, new_co, edge_count, scale_mm)
                continue
            claimed |= set(edges)
            pts = new_co[loop]
            if which == "wrist":
                origin, normal, rms = w_origin, w_normal, 0.0
            else:
                origin, normal, rms = fit_plane(pts)
                if (hum - origin) @ normal < 0:
                    normal = -normal
            tangent_u = np.array([0.0, 0.0, 1.0]) - normal * normal[2]
            if np.linalg.norm(tangent_u) < 1e-6:
                tangent_u = np.array([1.0, 0.0, 0.0]) - normal * normal[0]
            tangent_u /= np.linalg.norm(tangent_u)
            tangent_v = np.cross(normal, tangent_u)
            loop, rec = record_loop(body, mesh, loop, origin, normal, tangent_u, tangent_v,
                                    scale_mm, keys_socket)
            rec["frame"] = {"origin_m": [round(float(v), 7) for v in origin],
                            "normal": [round(float(v), 7) for v in normal],
                            "tangent_u": [round(float(v), 7) for v in tangent_u],
                            "tangent_v": [round(float(v), 7) for v in tangent_v],
                            "planar": which == "wrist",
                            "rms_from_plane_mm": round(rms * scale_mm, 3)}
            connectors[side][which] = rec
        report["sides"][side]["seams"] = {
            which: {"vertex_count": rec["vertex_count"],
                    "circumference_mm": rec["circumference_mm"],
                    "rms_from_plane_mm": rec["frame"]["rms_from_plane_mm"],
                    "shape_key_participation": rec["shape_key_participation"]}
            for which, rec in connectors[side].items()}
        stray = [e for e in near_side if e not in claimed]
        report["sides"][side]["stray_boundary_edges"] = len(stray)
        if stray:
            report["refusals"].append("%s: %d boundary edges belong to neither seam"
                                      % (side, len(stray)))

    # ---- prove nothing outside the regions changed ------------------------
    surviving_moved = int((~is_old).sum())      # new vertices are only on the planes
    weight_changed = 0
    for k in range(len(mesh.vertices)):
        if not is_old[k]:
            continue
        row = tuple(sorted((g.group, round(g.weight, 9)) for g in mesh.vertices[k].groups))
        if row != before_rows[int(old_idx[k])]:
            weight_changed += 1
    report["unchanged"] = {"old_vertices_kept": int(is_old.sum()),
                           "new_vertices_on_seams": surviving_moved,
                           "old_vertex_weight_rows_changed": weight_changed,
                           "faces_before": n_faces_before, "faces_after": len(mesh.polygons),
                           "vertices_before": n_verts_before, "vertices_after": len(mesh.vertices)}
    if weight_changed:
        report["refusals"].append("%d surviving weight rows changed" % weight_changed)
    mesh.attributes.remove(old_attr)
    if report["refusals"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "arm_region_cut.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
            encoding="utf-8", newline="\n")
        _refuse("; ".join(report["refusals"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(socket_out))
    report["output"] = stage_report.output_record(socket_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        socket_out, stage=STAGE,
        extra={"schema": SCHEMA, "subject": report["subject"], "subject_sha256": subject_sha,
               "sides": {s: {k: v for k, v in r.items()} for s, r in report["sides"].items()},
               "unchanged": report["unchanged"]}))
    (out_dir / "arm-connectors.json").write_text(
        json.dumps({"schema": "af-arm-connectors/1", "subject": str(subject),
                    "subject_sha256": subject_sha, "socket": report["output"],
                    "sides": connectors}, indent=1, sort_keys=True, default=float) + NEWLINE,
        encoding="utf-8", newline="\n")
    (out_dir / "arm_region_cut.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
        encoding="utf-8", newline="\n")
    print(json.dumps({s: {k: v for k, v in r.items() if k not in ("seed_face",)}
                      for s, r in report["sides"].items()}, indent=1, sort_keys=True, default=float))
    print(json.dumps({"garments": report["garments"], "unchanged": report["unchanged"],
                      "output": report["output"]}, indent=1, sort_keys=True, default=float))
    print("<<<ARM_REGION_CUT_OK>>>")


if __name__ == "__main__":
    main()
