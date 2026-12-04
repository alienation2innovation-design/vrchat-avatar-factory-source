"""landmarks-2.0.0 — the M1B-S2 production facial-landmark vocabulary
(pure math, no bpy).

ADDITIVE upgrade of the frozen 67-set landmark contract: the original
`landmarks.json` (skelfit's input, hash-pinned in provenance, in the
T-pose calibration inputs, and in every byte-frozen stage archive) is
NEVER rewritten — the new vocabulary lives in the sibling canonical
artifact `face_landmarks.json`, which pins the v1 hash as an input.
`skeleton_fit` reads only the v1 file, so the fit is byte-identical by
construction and cannot silently consume new sets.

Every set is defined from STABLE audited structures (the S0/S1
face-audit instruments): the eye aperture rings, the measured lip
margin chains, the 21-vert ear attachment rings, the nose apertures,
bounded-region extrema, and exact-centerline membership. Bilateral
sets are authored on the +x side and mirrored through the canonical
symmetry partner map (exact correspondence proven by the battery);
centerline sets contain only x == 0 self-paired vertices.

Each set carries a MORPHOLOGY-READINESS classification recorded in
the artifact:
  fixed    — fixed-topology vertex set (indices are the meaning)
  centroid — small set consumed as an fsum centroid/frame anchor
  ring     — a closed topological ring (audited)
  path     — an ordered topological path/chain
  region   — regional membership (bounded rule)
The virtual mandible frame is DERIVED geometry metadata (no bone, no
vertex set): it recomputes deterministically from the jaw_hinge
centroids and is serialized for future M1C jaw-open authoring.

Deliberately NOT added (recorded, so the omission is a decision):
  cupid_bow.L/R    — measured: the upper-margin z relief at the
                     cupid's-bow window is sub-0.5 mm on this
                     topology; no stable deterministic peak exists.
  oral_aperture    — redundant with lip_upper + lip_lower.
  chin_left/right  — no stable bilateral chin feature; `chin` +
                     `gonial.L/R` cover the mandible line.
  cranium_front/back — no deterministic anatomical need yet; the
                     head_top/head_base v1 sets cover the cranium.
"""

from __future__ import annotations

import math

from builder.v2 import base_data, face_audit, face_probes

# 2.0.0: authored on the m1b-r8 canonical revision (M1B-S2).
# 2.0.1: the lb1-r9-body promotion re-issue — SETS, classifications,
# virtual points and the mandible frame are byte-identical to 2.0.0
# (the face is untouched by the body-only reinforcement); only the
# input pins (geometry revision / mesh / topology hashes) change.
# The 2.0.0 artifact is preserved byte-exact at history/m1b-r8/.
FACE_LANDMARKS_VERSION = "landmarks-2.0.1"
FACE_LANDMARKS_FILE = "face_landmarks.json"

# ---- deterministic definition constants (methodology) --------------------
K_SMALL = 3        # centroid-anchor sets
K_MEDIUM = 5       # feature-mass sets
BROW_Z_BAND = (0.006, 0.028)        # above the aperture top
BROW_WINDOWS = ((-0.020, -0.008), (-0.006, 0.006), (0.008, 0.020))
HINGE_FORWARD_M = face_probes.HINGE_FORWARD_M
HINGE_DOWN_M = face_probes.HINGE_DOWN_M
CENTERLINE_X = 0.0


class FaceLandmarkError(RuntimeError):
    pass


def _k_by(verts, candidates, key, k):
    """The k smallest by (key(v), v) — deterministic tie-breaks."""
    return sorted(sorted(candidates, key=lambda v: (key(v), v))[:k])


def load_face_landmarks(base_dir=None):
    import json
    directory = (base_data.PRODUCTION_BASE_DIR if base_dir is None
                 else base_dir)
    return json.loads((directory / FACE_LANDMARKS_FILE)
                      .read_text(encoding="utf-8"))


def face_landmark_hash(doc: dict) -> str:
    return base_data.sha256_of_canonical(
        {"sets": doc["sets"], "virtual": doc["virtual"],
         "mandible_frame": doc["mandible_frame"]})


def generate(base: dict, landmarks_v1: dict, sym: dict) -> dict:
    """The landmarks-2.0.0 document, deterministically from the
    canonical r8 body + the frozen v1 landmarks + the symmetry map."""
    verts = [tuple(v) for v in base["verts"]]
    partner = sym["partner"]
    head = face_audit.head_region(base, landmarks_v1)
    hv = set(head["head_verts"])
    an = face_audit.head_anchors(base, landmarks_v1, hv)
    eyes = face_audit.eye_measurements(base, landmarks_v1, head)
    mouth = face_audit.mouth_measurements(base, landmarks_v1, head)
    nose = face_audit.nose_measurements(base, landmarks_v1, head)
    ears = face_audit.ear_measurements(base, landmarks_v1, head)
    upper_chain, lower_chain = face_probes._margin_chains(
        base, landmarks_v1, head)

    sets: dict[str, list[int]] = {}
    cls: dict[str, str] = {}

    def add(name, indices, kind):
        idx = sorted(set(int(i) for i in indices))
        if not idx:
            raise FaceLandmarkError(f"landmark set {name} is empty")
        sets[name] = idx
        cls[name] = kind

    def mirror_of(name_l, name_r):
        add(name_r, [partner[i] for i in sets[name_l]], cls[name_l])

    # ---- eyes / eyelids (from the audited aperture rings; .L = +x) --
    eL = eyes["eye.L"]
    ring = eL["aperture_ring"]
    cen = eL["aperture_center"]
    upper = [v for v in ring if verts[v][2] > cen[2]]
    lower = [v for v in ring if verts[v][2] <= cen[2]]
    add("eyelid_upper.L", upper, "ring")
    add("eyelid_lower.L", lower, "ring")
    # .L is the +x eye: inner corner faces the nose (min x), outer max
    add("eye_inner_corner.L",
        _k_by(verts, ring, lambda v: verts[v][0], 1), "fixed")
    add("eye_outer_corner.L",
        _k_by(verts, ring, lambda v: -verts[v][0], 1), "fixed")
    for name, (wlo, whi) in zip(
            ("brow_inner.L", "brow_mid.L", "brow_outer.L"), BROW_WINDOWS):
        z_lo = cen[2] + BROW_Z_BAND[0]
        z_hi = cen[2] + BROW_Z_BAND[1]
        cands = [i for i in hv
                 if z_lo < verts[i][2] < z_hi
                 and wlo < verts[i][0] - cen[0] < whi]
        if not cands:
            raise FaceLandmarkError(f"{name}: empty brow window")
        add(name, _k_by(verts, cands, lambda v: verts[v][1], K_SMALL),
            "centroid")
    for l, r in (("eyelid_upper.L", "eyelid_upper.R"),
                 ("eyelid_lower.L", "eyelid_lower.R"),
                 ("eye_inner_corner.L", "eye_inner_corner.R"),
                 ("eye_outer_corner.L", "eye_outer_corner.R"),
                 ("brow_inner.L", "brow_inner.R"),
                 ("brow_mid.L", "brow_mid.R"),
                 ("brow_outer.L", "brow_outer.R")):
        mirror_of(l, r)

    # ---- cheeks / nasolabial ----------------------------------------
    eye_z = an["eye_z"]
    seam_z = mouth["seam_z"]
    cheekband = [i for i in hv
                 if eye_z - 0.025 < verts[i][2] < eye_z + 0.005
                 and verts[i][1] < -0.075 and verts[i][0] > 0.0]
    add("cheekbone.L",
        _k_by(verts, cheekband, lambda v: -verts[v][0], K_MEDIUM),
        "centroid")
    fullband = [i for i in hv
                if seam_z + 0.010 < verts[i][2] < eye_z - 0.015
                and 0.020 < verts[i][0] < 0.050]
    add("cheek_fullness.L",
        _k_by(verts, fullband, lambda v: verts[v][1], K_MEDIUM),
        "centroid")
    # alar anchor for the nasolabial bands (+x wing of the nose)
    tip = verts[an["nose_tip"]]
    nose_zone = [i for i in hv
                 if math.dist(verts[i], tip) < face_audit.NOSE_ZONE_RADIUS]
    alar_l = _k_by(verts, [i for i in nose_zone if verts[i][0] > 0.004],
                   lambda v: -verts[v][0], K_MEDIUM)
    alar_c = face_audit.centroid_fsum(verts, alar_l)
    naso_up = [i for i in hv
               if 0.004 < verts[i][0] - alar_c[0] < 0.014
               and abs(verts[i][2] - alar_c[2]) < 0.008]
    add("nasolabial_upper.L",
        _k_by(verts, naso_up, lambda v: verts[v][1], K_SMALL), "centroid")
    corner_l = max(mouth["corners"], key=lambda v: verts[v][0])
    cp = verts[corner_l]
    naso_lo = [i for i in hv
               if 0.004 < verts[i][0] - cp[0] < 0.012
               and 0.005 < verts[i][2] - cp[2] < 0.015]
    add("nasolabial_lower.L",
        _k_by(verts, naso_lo, lambda v: verts[v][1], K_SMALL), "centroid")
    for l, r in (("cheekbone.L", "cheekbone.R"),
                 ("cheek_fullness.L", "cheek_fullness.R"),
                 ("nasolabial_upper.L", "nasolabial_upper.R"),
                 ("nasolabial_lower.L", "nasolabial_lower.R")):
        mirror_of(l, r)

    # ---- nose --------------------------------------------------------
    glabella = nose["glabella"]
    glabella_z = verts[glabella][2]
    center = [i for i in hv if verts[i][0] == CENTERLINE_X]
    bridge = sorted(
        (i for i in center
         if tip[2] + 0.015 < verts[i][2] < glabella_z - 0.005
         and verts[i][1] < -0.120),
        key=lambda i: (verts[i][2], i))
    add("nose_bridge", bridge, "path")
    root = [i for i in center
            if glabella_z - 0.008 < verts[i][2] <= glabella_z
            and verts[i][1] < -0.120]
    add("nose_root", _k_by(verts, root, lambda v: verts[v][1], K_SMALL),
        "centroid")
    tipband = [i for i in center
               if abs(verts[i][2] - tip[2]) < 0.006
               and verts[i][1] < -0.140]
    add("nose_tip", _k_by(verts, tipband, lambda v: verts[v][1], K_SMALL),
        "centroid")
    # nostril underside membership (audited apertures), split by side;
    # the z band keeps the true aperture and excludes the down-facing
    # upper-lip overhang the radial nose zone also contains
    under = set()
    faces = [tuple(f) for f in base["faces"]]
    nose_zone_set = set(nose_zone)
    for fi, f in enumerate(faces):
        if all(v in nose_zone_set for v in f):
            c = face_audit.centroid_fsum(verts, f)
            if c[2] < tip[2] - 0.012:
                continue
            _, n = face_audit.mesh_checks.face_area_normal(verts, f)
            if n[2] < face_audit.NOSTRIL_NORMAL_NZ:
                under.update(f)
    nostril_l = [v for v in under if verts[v][0] > 0.002]
    add("nostril.L", nostril_l, "region")
    add("alar.L", alar_l, "centroid")
    columella = [i for i in center
                 if i in under or (
                     tip[2] - 0.014 < verts[i][2] < tip[2] - 0.002
                     and verts[i][1] < -0.140)]
    add("columella", columella, "centroid")
    for l, r in (("nostril.L", "nostril.R"), ("alar.L", "alar.R")):
        mirror_of(l, r)

    # ---- mouth / lips (the measured margin chains + commissures) ----
    add("mouth_corner.L", [corner_l], "fixed")
    add("mouth_corner.R", [partner[corner_l]], "fixed")
    add("lip_upper", upper_chain, "path")
    add("lip_lower", lower_chain, "path")
    up_center = [i for i in upper_chain if abs(verts[i][0]) < 0.003]
    lo_center = [i for i in lower_chain if abs(verts[i][0]) < 0.003]
    add("lip_upper_center", up_center, "centroid")
    add("lip_lower_center", lo_center, "centroid")
    philtrum = [i for i in center
                if seam_z + 0.006 < verts[i][2] < tip[2] - 0.004
                and verts[i][1] < -0.145]
    add("philtrum", philtrum, "path")

    # ---- jaw / chin --------------------------------------------------
    ear_l = ears["ear.L"]
    ring_c = ear_l["attachment_ring_stats"]["centroid"]
    hinge_pt = (ring_c[0], ring_c[1] - HINGE_FORWARD_M,
                ring_c[2] - HINGE_DOWN_M)
    hinge_cands = [i for i in hv if math.dist(verts[i], hinge_pt) < 0.020]
    add("jaw_hinge.L",
        _k_by(verts, hinge_cands,
              lambda v: math.dist(verts[v], hinge_pt), K_MEDIUM),
        "centroid")
    menton_z = mouth["menton_p"][2]
    gon = [i for i in hv
           if menton_z < verts[i][2] < menton_z + 0.025
           and verts[i][1] < -0.075 and verts[i][0] > 0.0]
    add("gonial.L", _k_by(verts, gon, lambda v: -verts[v][0], K_MEDIUM),
        "centroid")
    chin_band = [i for i in center
                 if menton_z + 0.004 < verts[i][2] < seam_z - 0.012
                 and verts[i][1] < -0.10]
    add("chin", _k_by(verts, chin_band, lambda v: verts[v][1], K_MEDIUM),
        "centroid")
    for l, r in (("jaw_hinge.L", "jaw_hinge.R"), ("gonial.L", "gonial.R")):
        mirror_of(l, r)
    # lower-jaw regional membership: the outer-skin shell that follows
    # a virtual jaw opening (the S1 probe rule at full weight, on the
    # canonical geometry, bag included — it rides the jaw floor)
    mouth_full = dict(mouth)
    frame_seed = face_probes.provisional_mandible_frame(ears, mouth_full)
    w = face_probes.jaw_membership(
        verts, hv, frame_seed, mouth_full,
        mouth_full["oral_cavity_verts"], lower_chain, upper_chain)
    add("lower_jaw", [v for v, wv in w.items() if wv >= 0.999], "region")

    # ---- ears --------------------------------------------------------
    add("ear_base.L", ear_l["attachment_ring"], "ring")
    faces_all = faces
    adj = face_audit.vertex_adjacency(faces_all)
    ear_comp = face_audit._component_without(
        adj, set(ear_l["attachment_ring"]), ear_l["ear_tip"])
    add("ear_top.L", _k_by(verts, ear_comp,
                           lambda v: -verts[v][2], K_SMALL), "centroid")
    add("ear_bottom.L", _k_by(verts, ear_comp,
                              lambda v: verts[v][2], K_SMALL), "centroid")
    add("ear_front.L", _k_by(verts, ear_comp,
                             lambda v: verts[v][1], K_SMALL), "centroid")
    add("ear_back.L", _k_by(verts, ear_comp,
                            lambda v: -verts[v][1], K_SMALL), "centroid")
    for l, r in (("ear_base.L", "ear_base.R"), ("ear_top.L", "ear_top.R"),
                 ("ear_bottom.L", "ear_bottom.R"),
                 ("ear_front.L", "ear_front.R"),
                 ("ear_back.L", "ear_back.R")):
        mirror_of(l, r)

    # ---- head / face frames -----------------------------------------
    midline = sorted(
        (i for i in center
         if verts[i][1] < -0.090
         and menton_z - 0.010 < verts[i][2] < glabella_z + 0.040),
        key=lambda i: (verts[i][2], i))
    add("facial_midline", midline, "path")
    forehead = [i for i in center
                if glabella_z + 0.010 < verts[i][2] < glabella_z + 0.045
                and verts[i][1] < -0.09]
    add("forehead", _k_by(verts, forehead, lambda v: verts[v][1],
                          K_MEDIUM), "centroid")

    # ---- virtual points + the mandible frame ------------------------
    hinge_l = face_audit.centroid_fsum(verts, sets["jaw_hinge.L"])
    hinge_r = face_audit.centroid_fsum(verts, sets["jaw_hinge.R"])
    seam_pt = (0.0, mouth["seam_y"], mouth["seam_z"])
    eye_mid = tuple((eyes["eye.L"]["aperture_center"][k]
                     + eyes["eye.R"]["aperture_center"][k]) / 2.0
                    for k in range(3))
    face_center = tuple(
        round((eye_mid[k] + seam_pt[k]) / 2.0, 6) for k in range(3))
    virtual = {
        "face_center": list(face_center),
        "note": "derived frame points recompute from the sets; they "
                "are not vertex indices and never consumed by skelfit",
    }
    mandible = {
        "version": FACE_LANDMARKS_VERSION,
        "hinge_l": [round(c, 6) for c in hinge_l],
        "hinge_r": [round(c, 6) for c in hinge_r],
        "mandible_center": [
            round((hinge_l[k] + hinge_r[k]) / 2.0, 6) for k in range(3)],
        "axis": [1.0, 0.0, 0.0],
        "derived_from": "fsum centroids of jaw_hinge.L/R (exactly "
                        "mirrored sets, so the axis is exactly +X)",
        "lower_jaw_set": "lower_jaw",
        "chin_set": "chin",
        "mouth_corner_sets": ["mouth_corner.L", "mouth_corner.R"],
        "lip_lower_set": "lip_lower",
        "usage": "future M1C jaw-open shape keys bake rotation-derived "
                 "deltas of the lower_jaw region about this hinge axis "
                 "— an arc about a stable hinge, never a downward "
                 "stretch; NO Jaw bone exists or is added",
    }

    return {
        "asset": "production-base face landmarks",
        "version": FACE_LANDMARKS_VERSION,
        "inputs": {
            "geometry_revision": base_data.CANONICAL_REVISION,
            "canonical_mesh_hash": base_data.canonical_mesh_hash(base),
            "topology_hash": base_data.CANONICAL_TOPOLOGY_HASH,
            "landmarks_v1_hash": base_data.landmark_hash(landmarks_v1),
            "landmarks_v1_set_count": len(landmarks_v1["sets"]),
            "symmetry_map_hash": base_data.symmetry_map_hash(sym),
        },
        "sets": sets,
        "classification": cls,
        "virtual": virtual,
        "mandible_frame": mandible,
        "omitted": {
            "cupid_bow.L/R": "no stable deterministic peak: the "
                             "upper-margin z relief in the cupid's-bow "
                             "window is sub-0.5 mm on this topology",
            "oral_aperture": "redundant with lip_upper + lip_lower",
            "chin_left/right": "no stable bilateral chin feature; chin "
                               "+ gonial.L/R cover the mandible line",
            "cranium_front/back": "no deterministic anatomical need "
                                  "yet; head_top/head_base (v1) cover "
                                  "the cranium",
        },
    }


# ---------------------------------------------------------------------------
# Validation battery (permanent)
# ---------------------------------------------------------------------------

EXPECTED_SETS = (
    "eyelid_upper.L", "eyelid_upper.R", "eyelid_lower.L", "eyelid_lower.R",
    "eye_inner_corner.L", "eye_inner_corner.R",
    "eye_outer_corner.L", "eye_outer_corner.R",
    "brow_inner.L", "brow_inner.R", "brow_mid.L", "brow_mid.R",
    "brow_outer.L", "brow_outer.R",
    "cheekbone.L", "cheekbone.R", "cheek_fullness.L", "cheek_fullness.R",
    "nasolabial_upper.L", "nasolabial_upper.R",
    "nasolabial_lower.L", "nasolabial_lower.R",
    "nose_bridge", "nose_root", "nose_tip", "columella",
    "nostril.L", "nostril.R", "alar.L", "alar.R",
    "mouth_corner.L", "mouth_corner.R", "lip_upper", "lip_lower",
    "lip_upper_center", "lip_lower_center", "philtrum",
    "jaw_hinge.L", "jaw_hinge.R", "gonial.L", "gonial.R",
    "lower_jaw", "chin",
    "ear_base.L", "ear_base.R", "ear_top.L", "ear_top.R",
    "ear_bottom.L", "ear_bottom.R", "ear_front.L", "ear_front.R",
    "ear_back.L", "ear_back.R",
    "facial_midline", "forehead",
)


def validate_face_landmarks(doc, base, landmarks_v1, sym) -> list[dict]:
    verts = [tuple(v) for v in base["verts"]]
    partner = sym["partner"]
    sets = doc["sets"]
    checks: list[dict] = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok),
                       "expected": expected, "actual": actual})

    check("version", doc["version"] == FACE_LANDMARKS_VERSION,
          FACE_LANDMARKS_VERSION, doc["version"])
    check("v1_hash_pinned",
          doc["inputs"]["landmarks_v1_hash"]
          == base_data.landmark_hash(landmarks_v1),
          "frozen v1 landmark hash", doc["inputs"]["landmarks_v1_hash"])
    check("geometry_pinned",
          doc["inputs"]["canonical_mesh_hash"]
          == base_data.canonical_mesh_hash(base),
          "canonical r8 mesh hash", "recomputed")

    missing = [n for n in EXPECTED_SETS if n not in sets]
    check("all_expected_sets_present", not missing, [], missing)
    extra = [n for n in sets if n not in EXPECTED_SETS]
    check("no_unexpected_sets", not extra, [], extra)
    clash = [n for n in sets if n in landmarks_v1["sets"]]
    check("no_v1_name_collisions", not clash, [], clash)
    empty = [n for n, idx in sets.items() if not idx]
    check("no_empty_sets", not empty, [], empty)
    bad_idx = [n for n, idx in sets.items()
               if any(not (0 <= i < len(verts)) for i in idx)]
    check("indices_in_range", not bad_idx, [], bad_idx)
    unsorted_ = [n for n, idx in sets.items() if idx != sorted(set(idx))]
    check("indices_sorted_unique", not unsorted_, [], unsorted_)
    uncls = [n for n in sets if n not in doc["classification"]]
    check("every_set_classified", not uncls, [], uncls)
    bad_cls = [n for n, c in doc["classification"].items()
               if c not in ("fixed", "centroid", "ring", "path", "region")]
    check("classification_vocabulary", not bad_cls, [], bad_cls)

    mirror_bad = []
    for name in sorted(sets):
        if not name.endswith(".L"):
            continue
        twin = name[:-2] + ".R"
        if twin not in sets:
            mirror_bad.append((name, "missing twin"))
        elif sorted(partner[i] for i in sets[name]) != sets[twin]:
            mirror_bad.append((name, "mirror mismatch"))
    check("bilateral_pairs_mirror_exactly", not mirror_bad, [], mirror_bad)

    center_bad = []
    for name in ("nose_bridge", "nose_root", "nose_tip", "columella",
                 "lip_upper_center", "lip_lower_center", "philtrum",
                 "chin", "facial_midline", "forehead"):
        if any(verts[i][0] != 0.0 for i in sets[name]):
            center_bad.append(name)
    check("centerline_sets_exactly_x0", not center_bad, [], center_bad)
    self_bad = []
    for name in ("lip_upper", "lip_lower", "lower_jaw"):
        if sorted(partner[i] for i in sets[name]) != sets[name]:
            self_bad.append(name)
    check("centerline_spanning_sets_self_mirror", not self_bad, [],
          self_bad)

    # audited-structure anchoring
    head = face_audit.head_region(base, landmarks_v1)
    eyes = face_audit.eye_measurements(base, landmarks_v1, head)
    mouth = face_audit.mouth_measurements(base, landmarks_v1, head)
    ears = face_audit.ear_measurements(base, landmarks_v1, head)
    ring = set(eyes["eye.L"]["aperture_ring"])
    check("eyelids_are_the_audited_aperture_ring",
          set(sets["eyelid_upper.L"]) | set(sets["eyelid_lower.L"])
          == ring, len(ring),
          len(sets["eyelid_upper.L"]) + len(sets["eyelid_lower.L"]))
    corner_l = max(mouth["corners"], key=lambda v: verts[v][0])
    check("mouth_corners_are_the_commissures",
          sets["mouth_corner.L"] == [corner_l]
          and sets["mouth_corner.R"] == [partner[corner_l]],
          [corner_l], sets["mouth_corner.L"])
    check("ear_base_is_the_audited_attachment_ring",
          sets["ear_base.L"] == sorted(ears["ear.L"]["attachment_ring"]),
          len(ears["ear.L"]["attachment_ring"]),
          len(sets["ear_base.L"]))
    check("lip_paths_are_the_measured_margins",
          sets["lip_upper"] != sets["lip_lower"]
          and len(sets["lip_upper"]) >= 15
          and len(sets["lip_lower"]) >= 13,
          ">= 15 / >= 13 stations",
          [len(sets["lip_upper"]), len(sets["lip_lower"])])
    nz = [i for i in sets["nostril.L"]]
    check("nostrils_map_to_real_apertures", len(nz) >= 6, ">= 6", len(nz))

    # virtual mandible frame
    fr = doc["mandible_frame"]
    hl, hr = fr["hinge_l"], fr["hinge_r"]
    check("hinge_exactly_mirrored",
          hl[0] == -hr[0] and hl[1:] == hr[1:], "exact mirror",
          [hl, hr])
    check("hinge_axis_plus_x", fr["axis"] == [1.0, 0.0, 0.0],
          [1.0, 0.0, 0.0], fr["axis"])
    check("hinge_ordering_stable", hl[0] > 0.0 > hr[0],
          "hinge_l on +x", [hl[0], hr[0]])
    span = math.dist(hl, hr)
    check("frame_non_degenerate", span > 0.08, "> 0.08 m",
          round(span, 6))
    check("lower_jaw_region_populated",
          len(sets["lower_jaw"]) > 200, "> 200", len(sets["lower_jaw"]))
    return checks
