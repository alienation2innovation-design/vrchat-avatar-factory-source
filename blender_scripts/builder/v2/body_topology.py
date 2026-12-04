"""LB-1B0 reusable BODY loop-insertion engine (pure math, no bpy).

The generalized sibling of knee_topology/axilla_topology: deterministic
edge-loop insertion in MEASURED clean quad bands of the m1b-r8 body,
producing the `lb1-r9-body` revision. GATE-LB-TOPO APPROVED
(2026-08-26, reviewed candidate commit 01b4111): the promotion chain
(builder.v2.promotion) applies this engine to the archived m1b-r8
stage and byte-verifies the result against the reviewed candidate
hashes below — lb1-r9-body is now the canonical reusable
production-body topology.

EXPLICIT INSERTION-REGION RECORD (the four approved regions):
thigh, shin, waist/abdomen, hip/glute (INSERTION_REGIONS below; also
carried verbatim in every insertion record and the promotion
provenance).

MEASURED FOUNDATION (loop-walk ground truth on canonical r8; the walks
are re-verified with STOP checks on every run):

  THIGH  hip->knee axis: aligned closed 18-vertex rings at mean t
         0.4125 / 0.5087 / 0.6057 / 0.7012 / 0.7934 — four clean belly
         bands of 33.1-34.8 mm, the REAL axial deficiency behind
         thigh_length / thigh_mass. The 0.7934->0.8810 band is the r6
         knee approach (distal protected) and is NEVER touched.
  SHIN   knee->ankle axis: rings every 13-27 mm; the two largest belly
         bands (mean t 0.312->0.384->0.457, 26.4 / 26.6 mm) carry the
         shin_length absorption reinforcement.
  TORSO  horizontal 32-vertex loops; front-centreline gaps 987->1026
         (39.1 mm), 1026->1067 (40.6 mm), 1067->1096 (29.1 mm) are the
         waist/abdomen + upper-abdomen deficiency (torso_length, waist
         width/depth, waist_definition, abdominal transition); the
         back-centreline 818.9->851.5 band (32.6 mm) is the glute/hip
         transition (hip morphology, glute_mass).

MEASURED DEVIATIONS from the approved LB-1B plan (disclosed):
  * UPPER ARM: NO insertion (plan: +4/side). Direct loop walking shows
    existing belly loops every 17.6-19.2 mm — already at the <=20 mm
    morphology-active target. LB-1A's "2 stations / 69 mm" was an
    INSTRUMENT ARTIFACT of axial-projection clustering: the arm rings
    tilt (each spans ~26 mm along the axis), so adjacent rings'
    projections overlap and chain-merge into phantom sparse stations.
    The same artifact produced the phantom 81 mm shin band. Adding arm
    rings would violate the no-redundant-loops rule.
  * THIGH: +4/side (plan: +6). Four clean belly bands exist; one mid
    split each reaches 16.6-17.4 mm. A fifth loop would land in the
    protected knee-approach band; a sixth is redundant.
  * SHIN: +2/side in the two largest REAL belly bands (the plan placed
    them in the phantom 81 mm band, which does not exist).
  * TORSO: +4 rings exactly as planned.

HARD CONTRACT (identical to the knee/axilla engines, test-enforced):
  APPEND-ONLY vertices (original indices + positions byte-identical);
  band quads rewritten in place with distal halves appended, all other
  faces byte-identical; UVs are FACE-CORNER data (seams preserved,
  original corners byte-identical, new corners interpolate at the band
  fraction); the partner map is extended append-only with exact-mirror
  new coordinates (torso rings self-mirror through the centreline
  columns); frozen v1 landmarks untouched and skelfit-2.0.0 output
  BIT-identical on the candidate.
"""

from __future__ import annotations

import math

from builder.v2 import base_data, body_audit, face_audit

BODY_TOPOLOGY_VERSION = "body-topology-1.0.0"
CANDIDATE_REVISION = "lb1-r9-body"
GATE = "GATE-LB-TOPO"

# Frozen candidate identity (double-run byte-identical; the topology
# hash is also pinned as base_data.R9_CANDIDATE_TOPOLOGY_HASH for the
# EXPECTATIONS battery).
R9_MESH_HASH = ("76caaa93d10c4d8509a1335d4105d46e"
                "efd1e460756f3ece306d2344d2b28d92")
R9_UV_HASH = ("1e08bae6d01c53d0fc403b24e4031f26"
              "c070111ad0ecfa8b9b8dc2c6fa05cb61")
R9_SYMMETRY_HASH = ("ffc09484148a72058280105643b01138"
                    "be7bb351c5e0fc159cc260846aa4beb7")

# The GATE-LB-TOPO approval (recorded in briefs/lord-beeruz.md; the
# reviewed candidate hashes are the R9_* pins above).
BODY_APPROVAL = {
    "gate": GATE,
    "decision": "APPROVED",
    "approved_by": "Gary Barrios",
    "date": "2026-08-26",
    "candidate": CANDIDATE_REVISION,
    "reviewed_commit": "01b4111",
    "review_pack": "builds/_review/lb1b0-topology",
    "record": "briefs/lord-beeruz.md",
    "scope": "topology reinforcement only — NOT Lord Beeruz "
             "appearance (the candidate is visually neutral)",
}

# ---- the pinned insertion plan (measured stations, see header) ------
# Every band inserts one ring at fraction 0.5 of the current strip.
# Sided regions are authored on the left loop stack and mirrored to
# the right through the frozen partner map inside the same step.
REGIONS = (
    {
        "name": "thigh",
        "purpose": "thigh_length absorption + future thigh_mass",
        "sided": True,
        "members": "leg",
        "axis": ("hip.L", "knee.L"),
        "seed_s": 0.4125,
        "ring_len": 18,
        "bands": ((0.5,), (0.5,), (0.5,), (0.5,)),
        "insert_window": (0.40, 0.78),
    },
    {
        "name": "shin",
        "purpose": "shin_length absorption (mid-belly depth)",
        "sided": True,
        "members": "leg",
        "axis": ("knee.L", "ankle.L"),
        "seed_s": 0.312,
        "ring_len": 18,
        "bands": ((0.5,), (0.5,)),
        "insert_window": (0.30, 0.46),
    },
    {
        "name": "waist_abdomen",
        "purpose": "torso_length absorption + waist width/depth + "
                   "future waist_definition / abdominal transition",
        "sided": False,
        "members": "torso",
        "seed_z": 0.987,
        "column": "front",
        "ring_len": 32,
        "bands": ((0.5,), (0.5,), (0.5,)),
        "insert_window": (0.99, 1.09),
    },
    {
        "name": "hip_glute",
        "purpose": "hip morphology + future glute_mass transition",
        "sided": False,
        "members": "torso",
        "seed_z": 0.8189,
        "column": "back",
        "ring_len": 32,
        "bands": ((0.5,),),
        "insert_window": (0.82, 0.87),
    },
)

# The explicit insertion-region record (documentation contract; the
# geometry is exactly the REGIONS table above — approved at
# GATE-LB-TOPO and never altered by this record).
INSERTION_REGIONS = ("thigh", "shin", "waist_abdomen", "hip_glute")

# Budget: thigh 4x18x2 + shin 2x18x2 + torso (3+1)x32 = 344.
EXPECTED_NEW_VERTS = 344
EXPECTED_NEW_FACES = 344

# The morphology-active spacing DESIGN TARGET under evaluation for the
# Factory (NOT a ratified standard, NOT a VRChat requirement): axial
# station spacing <= ~0.020 m in morphology-active regions. Regions
# within a few mm of it (pec 20.3, calf 20.5, shin belly 23-27 mm,
# forearm 15-18 mm, upper arm 17.6-19.2 mm) are deliberately NOT
# reinforced (no loops merely to round a number down).
SPACING_TARGET_M = 0.020


class BodyTopologyError(RuntimeError):
    """STOP: measured structure deviates from the pinned plan."""


def _centroid(verts, landmarks, name):
    return face_audit.centroid_fsum(verts, landmarks["sets"][name])


def _axis_s(verts, landmarks, a_name, b_name):
    a = _centroid(verts, landmarks, a_name)
    b = _centroid(verts, landmarks, b_name)
    axis = tuple(b[k] - a[k] for k in range(3))
    ln = math.sqrt(sum(x * x for x in axis))
    u = tuple(x / ln for x in axis)

    def s(v):
        return sum((verts[v][k] - a[k]) * u[k] for k in range(3)) / ln

    return s, ln


def _seed_loop(verts, adj, ve, ef, members, s, s0, ring_len, tag):
    """The measured closed ring nearest scalar station s0, walked from
    the deterministic seed edge; STOP-checked to the pinned length
    (ring_len=None skips the length pin — measurement use)."""
    v0 = min(members, key=lambda v: (abs(s(v) - s0), v))
    w0 = min((w for w in adj[v0] if w in members),
             key=lambda w: (abs(s(w) - s(v0)), w))
    seed = (v0, w0) if v0 < w0 else (w0, v0)
    loop, closed = face_audit.walk_edge_loop(seed, ve, ef)
    if not closed:
        raise BodyTopologyError(f"{tag}: seed loop is not closed — STOP")
    if ring_len is not None and len(loop) != ring_len:
        raise BodyTopologyError(
            f"{tag}: seed loop length {len(loop)} != pinned {ring_len} — STOP")
    if any(v not in members for v in loop):
        raise BodyTopologyError(f"{tag}: seed loop leaves its component — STOP")
    return loop


def _upper_loop(loop, adj, members, s, tag):
    """The unique aligned next loop in ascending s; STOP on any
    structural deviation (the axilla `_proximal_loop` pattern)."""
    lset = set(loop)
    out = []
    for v in loop:
        cands = [n for n in adj[v] if n not in lset and s(n) > s(v)]
        if len(cands) != 1:
            raise BodyTopologyError(
                f"{tag}: vertex {v} has {len(cands)} ascending "
                "neighbours, expected exactly 1 — STOP")
        out.append(cands[0])
    if len(set(out)) != len(loop):
        raise BodyTopologyError(f"{tag}: ascending loop is not a loop — STOP")
    if any(v not in members for v in out):
        raise BodyTopologyError(
            f"{tag}: ascending loop leaves its component — STOP")
    return out


def _band_quads(faces, lo_loop, hi_loop, tag):
    lo_set, hi_set = set(lo_loop), set(hi_loop)
    out = []
    for fi, face in enumerate(faces):
        if len(face) != 4:
            continue
        nlo = sum(1 for v in face if v in lo_set)
        nhi = sum(1 for v in face if v in hi_set)
        if nlo == 2 and nhi == 2:
            out.append(fi)
    if len(out) != len(lo_loop):
        raise BodyTopologyError(
            f"{tag}: band has {len(out)} quads, expected {len(lo_loop)} — STOP")
    return out


def _rotate_lo_lo_hi_hi(face, corner_uvs, lo_set, tag):
    for r in range(4):
        rot = face[r:] + face[:r]
        uvs = corner_uvs[r:] + corner_uvs[:r]
        member = [v in lo_set for v in rot]
        if member == [True, True, False, False]:
            return rot, uvs
    raise BodyTopologyError(
        f"{tag}: band quad {face} does not span the loops cleanly — STOP")


def _split_step(verts, faces, face_uvs, partner, loop_pairs, fraction,
                tag):
    """Insert one ring at `fraction` of the strip bounded by each
    aligned (lo, hi) loop pair (one pair for a self-mirrored torso
    ring, two pairs for a left+right limb step). Returns the new rings
    aligned to each pair's lo order. Mirror-exactness is enforced:
    every new vertex's partner is the new vertex of the partner edge,
    with exactly mirrored coordinates."""
    nd = base_data.ROUND_DECIMALS
    edge_of = {}
    for lo, hi in loop_pairs:
        for a, b in zip(lo, hi):
            key = (a, b) if a < b else (b, a)
            if key in edge_of:
                raise BodyTopologyError(f"{tag}: duplicate band edge — STOP")
            edge_of[key] = (a, b)
    for a, b in edge_of:
        mk = tuple(sorted((partner[a], partner[b])))
        if mk not in edge_of:
            raise BodyTopologyError(
                f"{tag}: band edges are not mirror-closed — STOP")

    ordered = sorted(edge_of)
    new_of = {}
    for key in ordered:
        a, b = edge_of[key]  # a on the lo loop, b on the hi loop
        nx = round(verts[a][0] + fraction * (verts[b][0] - verts[a][0]), nd)
        ny = round(verts[a][1] + fraction * (verts[b][1] - verts[a][1]), nd)
        nz = round(verts[a][2] + fraction * (verts[b][2] - verts[a][2]), nd)
        new_of[key] = len(verts)
        verts.append([nx, ny, nz])
    partner.extend([-1] * len(ordered))
    for key in ordered:
        a, b = edge_of[key]
        mk = tuple(sorted((partner[a], partner[b])))
        partner[new_of[key]] = new_of[mk]
    for key in ordered:
        v = new_of[key]
        p = partner[v]
        if p < 0 or partner[p] != v:
            raise BodyTopologyError(f"{tag}: partner extension broken — STOP")
        if (verts[p][0] != -verts[v][0] or verts[p][1] != verts[v][1]
                or verts[p][2] != verts[v][2]):
            raise BodyTopologyError(
                f"{tag}: inserted vertex is not exactly mirrored — STOP")

    for lo, hi in loop_pairs:
        lo_set = set(lo)
        band = _band_quads(faces, lo, hi, tag)
        for fi in sorted(band):
            face = faces[fi]
            cuv = face_uvs[fi]
            (b0, b1, t1, t0), (ub0, ub1, ut1, ut0) = \
                _rotate_lo_lo_hi_hi(face, cuv, lo_set, tag)
            e1 = (b1, t1) if b1 < t1 else (t1, b1)
            e0 = (b0, t0) if b0 < t0 else (t0, b0)
            m1, m0 = new_of[e1], new_of[e0]
            um1 = [round(ub1[k] + fraction * (ut1[k] - ub1[k]), nd)
                   for k in range(2)]
            um0 = [round(ub0[k] + fraction * (ut0[k] - ub0[k]), nd)
                   for k in range(2)]
            faces[fi] = [b0, b1, m1, m0]
            face_uvs[fi] = [ub0, ub1, um1, um0]
            faces.append([m0, m1, t1, t0])
            face_uvs.append([list(um0), list(um1), ut1, ut0])

    return [[new_of[(a, b) if a < b else (b, a)]
             for a, b in zip(lo, hi)] for lo, hi in loop_pairs]


def _torso_column(verts, torso, landmarks, column):
    waist_y = _centroid(verts, landmarks, "waist")[1]
    if column == "front":
        return [v for v in torso
                if verts[v][0] == 0.0 and verts[v][1] < waist_y]
    return [v for v in torso
            if verts[v][0] == 0.0 and verts[v][1] > waist_y]


def insert_body_loops(base: dict, sym: dict,
                      landmarks: dict) -> tuple[dict, list[int], dict]:
    """Insert the pinned LB-1B0 reinforcement rings into a copy of the
    canonical r8 body. Returns (candidate_base, extended_partner,
    insertion_record). Deterministic; byte-identical on re-run.

    The loop stacks are walked entirely on the ORIGINAL topology
    (adjacency built from the r8 faces before surgery), so every
    bounding loop is original geometry; only the strips between them
    are split."""
    src_verts = [tuple(v) for v in base["verts"]]
    src_faces = [tuple(f) for f in base["faces"]]
    verts = [list(v) for v in base["verts"]]
    faces = [list(f) for f in base["faces"]]
    partner = list(sym["partner"])

    uvs_flat = base["uv"]["uvs"]
    face_uvs: list[list] = []
    cursor = 0
    for face in faces:
        face_uvs.append([list(uvs_flat[cursor + c]) for c in range(len(face))])
        cursor += len(face)
    if cursor != len(uvs_flat):
        raise BodyTopologyError("uv loop count does not match faces — STOP")

    adj = face_audit.vertex_adjacency(src_faces)
    ve = face_audit.vertex_edge_map(src_faces)
    ef = face_audit.edge_faces(src_faces)
    regions = body_audit.body_regions(base, landmarks)
    original_vert_count = len(verts)

    record = {"version": BODY_TOPOLOGY_VERSION,
              "revision": CANDIDATE_REVISION,
              "insertion_regions": list(INSERTION_REGIONS),
              "regions": []}

    for spec in REGIONS:
        tag = spec["name"]
        if spec["sided"]:
            members = set(regions["components"][spec["members"] + ".L"])
            members_r = set(regions["components"][spec["members"] + ".R"])
            s, seg_len = _axis_s(src_verts, landmarks, *spec["axis"])
            seed_s = spec["seed_s"]
        else:
            members = set(regions["components"]["torso"])
            members_r = None
            s = lambda v: src_verts[v][2]  # noqa: E731
            seg_len = 1.0
            seed_s = spec["seed_z"]

        loop = _seed_loop(src_verts, adj, ve, ef, members, s, seed_s,
                          spec["ring_len"], tag)
        if not spec["sided"]:
            column = _torso_column(src_verts, members, landmarks,
                                   spec["column"])
            v0 = min(column,
                     key=lambda v: (abs(src_verts[v][2] - seed_s), v))
            if v0 not in loop:
                raise BodyTopologyError(
                    f"{tag}: seed loop misses the {spec['column']} "
                    "centreline column — STOP")

        region_rec = {"name": tag, "purpose": spec["purpose"],
                      "bands": []}
        for band_idx, fractions in enumerate(spec["bands"]):
            btag = f"{tag}/band{band_idx}"
            hi = _upper_loop(loop, adj, members, s, btag)
            lo_mean = math.fsum(s(v) for v in loop) / len(loop)
            hi_mean = math.fsum(s(v) for v in hi) / len(hi)
            cur_lo = loop
            if spec["sided"]:
                if any(partner[v] not in members_r for v in loop):
                    raise BodyTopologyError(
                        f"{btag}: mirrored loop leaves the right "
                        "component — STOP")
                cur_lo_r = [partner[v] for v in cur_lo]
                hi_r = [partner[v] for v in hi]
            inserted_here = []
            for fraction in fractions:
                pairs = [(cur_lo, hi)]
                if spec["sided"]:
                    pairs.append((cur_lo_r, hi_r))
                new_rings = _split_step(verts, faces, face_uvs, partner,
                                        pairs, fraction, btag)
                # window guard on the authored ring (gross-mislocation
                # STOP; s of a new vertex via raw coordinates)
                if spec["sided"]:
                    a = _centroid(src_verts, landmarks, spec["axis"][0])
                    b = _centroid(src_verts, landmarks, spec["axis"][1])
                    ax = tuple(b[k] - a[k] for k in range(3))
                    ln2 = sum(x * x for x in ax)
                    svals = [sum((verts[v][k] - a[k]) * ax[k]
                                 for k in range(3)) / ln2
                             for v in new_rings[0]]
                else:
                    svals = [verts[v][2] for v in new_rings[0]]
                lo_w, hi_w = spec["insert_window"]
                if min(svals) < lo_w or max(svals) > hi_w:
                    raise BodyTopologyError(
                        f"{btag}: inserted ring leaves its window "
                        f"[{lo_w}, {hi_w}]: "
                        f"[{min(svals):.4f}, {max(svals):.4f}] — STOP")
                inserted_here.append(
                    {"fraction": fraction,
                     "mean_s": round(math.fsum(svals) / len(svals), 6)})
                cur_lo = new_rings[0]
                if spec["sided"]:
                    cur_lo_r = new_rings[1]
            region_rec["bands"].append({
                "band": band_idx,
                "bounds_mean_s": [round(lo_mean, 6), round(hi_mean, 6)],
                "band_span_mm": round((hi_mean - lo_mean) * seg_len
                                      * 1000, 2),
                "rings": inserted_here,
                "ring_len": spec["ring_len"],
                "rings_inserted": len(fractions)
                * (2 if spec["sided"] else 1),
            })
            loop = hi
        record["regions"].append(region_rec)

    added = len(verts) - original_vert_count
    if added != EXPECTED_NEW_VERTS:
        raise BodyTopologyError(
            f"inserted {added} vertices, expected {EXPECTED_NEW_VERTS} — STOP")
    if len(faces) - len(src_faces) != EXPECTED_NEW_FACES:
        raise BodyTopologyError("face budget violated — STOP")
    for i, v in enumerate(src_verts):
        if tuple(verts[i]) != v:
            raise BodyTopologyError(
                f"append-only contract violated at vertex {i} — STOP")
    if partner[:original_vert_count] != sym["partner"]:
        raise BodyTopologyError(
            "symmetry-map extension is not append-only — STOP")

    new_uvs = []
    for cuv in face_uvs:
        new_uvs.extend([list(u) for u in cuv])

    refined = dict(base)
    refined["verts"] = verts
    refined["faces"] = faces
    refined["uv"] = {"layer": base["uv"]["layer"], "uvs": new_uvs}
    record["added"] = {"verts": added,
                       "faces": len(faces) - len(src_faces),
                       "triangles": 2 * (len(faces) - len(src_faces))}
    return refined, partner, record


def extended_symmetry(sym: dict, partner: list[int]) -> dict:
    out = dict(sym)
    out["partner"] = partner
    out["extended"] = {
        "by": BODY_TOPOLOGY_VERSION,
        "revision": CANDIDATE_REVISION,
        "note": "append-only extension for the LB-1B0 body "
                "reinforcement rings; original entries unchanged; full "
                "topological proof battery re-run on the extended map",
    }
    return out


def candidate_documents(base: dict | None = None,
                        sym: dict | None = None,
                        landmarks: dict | None = None) -> dict:
    """Replay the reviewed GATE-LB-TOPO derivation: archived m1b-r8
    stage -> insert_body_loops -> the lb1-r9-body document set (body +
    extended symmetry + regenerated weights + derivation record).
    Post-promotion this is the standing replay proof: its outputs are
    byte-identical to the reviewed candidate (pinned hashes) and to
    the promoted canonical artifacts (test-enforced). Never writes."""
    from builder.v2 import weights3

    if base is None:
        base = base_data.load_base_body(base_data.R8_STAGE_DIR)
    if sym is None:
        sym = base_data.load_symmetry_map(base_data.R8_STAGE_DIR)
    if landmarks is None:
        landmarks = base_data.load_landmarks()
    prov8 = base_data.load_provenance(base_data.R8_STAGE_DIR)

    body9, partner9, record = insert_body_loops(base, sym, landmarks)
    sym9 = extended_symmetry(sym, partner9)
    overrides = weights3.load_overrides()
    generated = weights3.generate(
        body9, landmarks, sym9, overrides,
        knee_profile=weights3.CANONICAL_KNEE_PROFILE,
        axilla_profile=weights3.CANONICAL_AXILLA_PROFILE)

    prov9 = {
        "asset": "lb1-r9-body candidate provenance",
        "geometry_revision": CANDIDATE_REVISION,
        "gate": {"name": GATE, "status": "APPROVED",
                 "approver": "Gary Barrios",
                 "approval": BODY_APPROVAL,
                 "note": "GATE-LB-TOPO approved 2026-08-26 (reviewed "
                         "commit 01b4111); this document set is the "
                         "standing replay of the reviewed derivation "
                         "from the archived m1b-r8 stage — the "
                         "promoted canonical artifacts are written "
                         "only by promote_base.py."},
        "candidate": {
            "vert_count": len(body9["verts"]),
            "face_count": len(body9["faces"]),
            "loop_count": sum(len(f) for f in body9["faces"]),
            "triangle_count":
                base_data.EXPECTATIONS[CANDIDATE_REVISION]["triangles"],
            "topology_hash": base_data.R9_CANDIDATE_TOPOLOGY_HASH,
            "canonical_mesh_hash": base_data.canonical_mesh_hash(body9),
            "uv_hash": base_data.uv_hash(body9),
            "symmetry_map_hash": base_data.symmetry_map_hash(sym9),
            "landmark_hash": base_data.landmark_hash(landmarks),
        },
        "chain": [
            "m1b-r8-face stage (byte-frozen at data/production_base/"
            "history/m1b-r8/)",
            f"LB-1B0 body reinforcement ({BODY_TOPOLOGY_VERSION}, "
            "host): thigh +4 rings/side, shin +2 rings/side, "
            "waist/abdomen +3 rings, hip/glute +1 ring "
            "(+344 verts / +344 faces / +688 triangles)",
        ],
        "insertion_record": record,
        "previous": {
            "revision": "m1b-r8-face",
            "canonical_mesh_hash":
                prov8["canonical"]["canonical_mesh_hash"],
            "symmetry_map_hash":
                prov8["canonical"]["symmetry_map_hash"],
            "uv_hash": prov8["canonical"]["uv_hash"],
            "topology_hash": prov8["canonical"]["topology_hash"],
        },
        "weights_note": "the unchanged weights3 generator rules over "
                        "the reinforced topology (weights3-2.4.0 "
                        "production version); hand/finger, foot, head, "
                        "neck-interface and axilla weights are "
                        "byte-identical on original vertices "
                        "(measured); the smoothing halo around the "
                        "inserted rings redistributes torso weights "
                        "by <= 0.077 and leg weights by <= 0.0094 "
                        "per bone (knee zone <= 0.002, hinge contract "
                        "re-verified).",
    }
    return {
        "base_body": body9,
        "symmetry_map": sym9,
        "provenance": prov9,
        "weights": generated["weights_doc"],
        "weight_provenance": generated["provenance_doc"],
        "layout": generated["layout"],
        "record": record,
    }


def station_report(base: dict, landmarks: dict, tag: str) -> dict:
    """Loop-walk density evidence per morphology region (mean station
    position in mm + gap per aligned loop pair). Runs on r8 and on the
    candidate; the QA pack serializes both as the density table. This
    is the corrected instrument: it measures actual aligned loops, not
    axial projections (the LB-1A projection clustering chain-merged
    tilted rings into phantom sparse stations — disclosed)."""
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    adj = face_audit.vertex_adjacency(faces)
    ve = face_audit.vertex_edge_map(faces)
    ef = face_audit.edge_faces(faces)
    regions = body_audit.body_regions(base, landmarks)

    def walk_stack(members, s, seg_len, s0, s_limit, tag2):
        mem = set(members)
        loop = _seed_loop(verts, adj, ve, ef, mem, s, s0, None, tag2)
        rows = []
        while True:
            mean = math.fsum(s(v) for v in loop) / len(loop)
            rows.append({"mean_s": round(mean, 6),
                         "mm": round(mean * seg_len * 1000, 2),
                         "len": len(loop)})
            if mean >= s_limit:
                break
            loop = _upper_loop(loop, adj, mem, s, tag2)
        for i in range(len(rows) - 1):
            rows[i]["gap_mm"] = round(rows[i + 1]["mm"] - rows[i]["mm"],
                                      2)
        return rows

    out = {"tag": tag, "spacing_target_m": SPACING_TARGET_M,
           "regions": {}}
    specs = (
        ("upperarm", "arm", ("shoulder.L", "elbow.L"), 0.26, 0.95),
        ("forearm", "arm", ("elbow.L", "wrist.L"), 0.10, 0.90),
        ("thigh", "leg", ("hip.L", "knee.L"), 0.4125, 0.79),
        ("shin", "leg", ("knee.L", "ankle.L"), 0.05, 0.87),
    )
    for name, comp, axis, s0, s_lim in specs:
        members = regions["components"][comp + ".L"]
        s, seg_len = _axis_s(verts, landmarks, *axis)
        out["regions"][name] = walk_stack(members, s, seg_len, s0,
                                          s_lim, name)
    torso = regions["components"]["torso"]
    sz = lambda v: verts[v][2]  # noqa: E731
    out["regions"]["torso_abdomen"] = walk_stack(
        torso, sz, 1.0, 0.963, 1.135, "torso_abdomen")
    out["regions"]["torso_glute"] = walk_stack(
        torso, sz, 1.0, 0.8189, 0.885, "torso_glute")
    return out
