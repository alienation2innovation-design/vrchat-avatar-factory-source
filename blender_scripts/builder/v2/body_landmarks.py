"""body-landmarks-1.0.0 — the LB-1A additive BODY landmark
vocabulary (pure math, no bpy).

ADDITIVE sibling of the frozen 67-set v1 contract, following the
landmarks-2.0.0 (face) pattern exactly: the frozen `landmarks.json`
(skelfit's input, hash-pinned across provenance/calibration/stage
archives) is NEVER rewritten — the body vocabulary lives in
`body_landmarks.json`, which pins the v1 hash + the r8 mesh/
topology/symmetry hashes as inputs. skelfit is provably blind to it
(test-enforced).

Every set derives from the LB-1A audited structures: the topological
ARM/LEG boundary rings (the ear/neck-ring walker technique), the
measured dimension bands, the girth slabs, and exact-centerline
membership. Bilateral sets are +x-authored and mirrored through the
canonical symmetry map; centerline sets are exact x == 0.

Deliberately NOT added (recorded decisions):
  pelvis_center      — the v1 'pelvis' set already serves it
  clavicle_outer.L/R — v1 'clavicle' + the new shoulder_outer cover
                       the clavicle line
  wrist/ankle_boundary rings — the v1 wrist/ankle joint sets are the
                       refit anchors; boundary rings there add no
                       morphology capability in v1 (hand/foot blocks
                       cut at the joint centroids)
  foot_outer.L/R     — foot bounds are measured dimensions; the
                       rigid foot block needs no surface anchor
"""

from __future__ import annotations

import math

from builder.v2 import base_data, body_audit, face_audit

# 1.0.0: the LB-1A artifact over the m1b-r8 canonical revision —
# frozen historical evidence, preserved byte-exact at
# history/m1b-r8/body_landmarks.json and reproducible from the
# archived stage with explicit version arguments (test-enforced).
# 1.1.0: the lb1-r9-body promotion (GATE-LB-TOPO) — the same
# generator over the reinforced topology; 10 sets adapt into the
# inserted rings (waist/ribcage sides, glutes, chest_lower,
# abdomen_midline, calf bellies), all other sets and the
# neck-interface derived frame identical to 1.0.0.
BODY_LANDMARKS_VERSION = "body-landmarks-1.1.0"
BODY_LANDMARKS_FILE = "body_landmarks.json"

K_SMALL = 3
K_MEDIUM = 5


class BodyLandmarkError(RuntimeError):
    pass


def _k_by(candidates, key, k):
    return sorted(sorted(candidates, key=lambda v: (key(v), v))[:k])


def load_body_landmarks(base_dir=None):
    import json
    directory = (base_data.PRODUCTION_BASE_DIR if base_dir is None
                 else base_dir)
    return json.loads((directory / BODY_LANDMARKS_FILE)
                      .read_text(encoding="utf-8"))


def body_landmark_hash(doc: dict) -> str:
    return base_data.sha256_of_canonical(
        {"sets": doc["sets"], "derived_frames": doc["derived_frames"]})


def generate(base: dict, landmarks_v1: dict, sym: dict, *,
             version: str = BODY_LANDMARKS_VERSION,
             revision: str | None = None,
             topology_hash: str | None = None) -> dict:
    """Default arguments produce the current production artifact
    over the canonical revision. The keyword overrides exist for
    explicitly-versioned historical/candidate derivations (e.g. the
    frozen 1.0.0 artifact regenerates from the archived m1b-r8 stage
    with version="body-landmarks-1.0.0", revision="m1b-r8-face",
    topology_hash=base_data.R8_TOPOLOGY_HASH — test-enforced): a
    historical artifact is never rewritten under its own version."""
    verts = [tuple(v) for v in base["verts"]]
    partner = sym["partner"]
    regions = body_audit.body_regions(base, landmarks_v1)
    torso = regions["components"]["torso"]
    arm_l = regions["components"]["arm.L"]
    leg_l = regions["components"]["leg.L"]

    c = lambda n: face_audit.centroid_fsum(  # noqa: E731
        verts, landmarks_v1["sets"][n])
    chest = c("chest")
    upperchest = c("upperchest")
    waist = c("waist")
    hip = c("hip.L")
    sh, el, wr = c("shoulder.L"), c("elbow.L"), c("wrist.L")
    knee, ankle = c("knee.L"), c("ankle.L")
    neck_base = c("neck_base")
    rib_z = (chest[2] + waist[2]) / 2.0
    neck_z = (neck_base[2] + regions["neck_interface"]["z"]) / 2.0

    sets: dict[str, list[int]] = {}
    cls: dict[str, str] = {}

    def add(name, indices, kind):
        idx = sorted(set(int(i) for i in indices))
        if not idx:
            raise BodyLandmarkError(f"landmark set {name} is empty")
        sets[name] = idx
        cls[name] = kind

    def mirror_of(name_l, name_r):
        add(name_r, [partner[i] for i in sets[name_l]], cls[name_l])

    def band(members, z, half=body_audit.BAND_HALF_M):
        return [v for v in members if abs(verts[v][2] - z) < half]

    def slab(members, a, b, t):
        for half in (body_audit.SLAB_HALF_M,
                     2 * body_audit.SLAB_HALF_M,
                     3 * body_audit.SLAB_HALF_M,
                     4 * body_audit.SLAB_HALF_M):
            s, _, _ = body_audit._axis_slab(verts, members, a, b, t,
                                            half)
            if len(s) >= 8:
                return s
        raise BodyLandmarkError("empty landmark slab")

    both_arms = sorted(set(arm_l)
                       | set(regions["components"]["arm.R"]))
    shoulder_members = sorted(set(torso) | set(both_arms))

    # ---- shoulder / torso (+x authored) -----------------------------
    sh_band = [v for v in band(shoulder_members, sh[2])
               if verts[v][0] > 0.0]
    add("shoulder_outer.L",
        _k_by(sh_band, lambda v: -verts[v][0], K_MEDIUM), "centroid")
    chest_band = band(torso, chest[2])
    add("pec.L",
        _k_by([v for v in chest_band
               if 0.03 < verts[v][0] < 0.12],
              lambda v: verts[v][1], K_MEDIUM), "centroid")
    center = [v for v in torso if verts[v][0] == 0.0]
    add("sternum",
        _k_by([v for v in center
               if abs(verts[v][2] - chest[2]) < 0.025],
              lambda v: verts[v][1], K_SMALL), "centroid")
    add("chest_upper",
        _k_by([v for v in center
               if abs(verts[v][2] - upperchest[2]) < 0.025],
              lambda v: verts[v][1], K_SMALL), "centroid")
    add("chest_lower",
        _k_by([v for v in center
               if abs(verts[v][2] - rib_z) < 0.025],
              lambda v: verts[v][1], K_SMALL), "centroid")
    rib_band = band(torso, rib_z)
    add("ribcage_side.L",
        _k_by([v for v in rib_band if verts[v][0] > 0.0],
              lambda v: -verts[v][0], K_MEDIUM), "centroid")
    waist_band = band(torso, waist[2])
    add("waist_side.L",
        _k_by([v for v in waist_band if verts[v][0] > 0.0],
              lambda v: -verts[v][0], K_MEDIUM), "centroid")
    hip_band = band(torso, hip[2])
    add("hip_outer.L",
        _k_by([v for v in hip_band if verts[v][0] > 0.0],
              lambda v: -verts[v][0], K_MEDIUM), "centroid")
    add("glute.L",
        _k_by([v for v in hip_band if verts[v][0] > 0.02],
              lambda v: -verts[v][1], K_MEDIUM), "centroid")
    midline = sorted(
        (v for v in center
         if verts[v][1] < waist[1]
         and waist[2] - 0.02 < verts[v][2] < chest[2] + 0.01),
        key=lambda v: (verts[v][2], v))
    add("abdomen_midline", midline, "path")
    neck_band = band(torso, neck_z, 0.012)
    add("neck_side.L",
        _k_by([v for v in neck_band if verts[v][0] > 0.0],
              lambda v: -verts[v][0], K_SMALL), "centroid")

    # ---- arms -------------------------------------------------------
    add("deltoid.L",
        _k_by(slab(arm_l, sh, el, 0.14),
              lambda v: -verts[v][0], K_MEDIUM), "centroid")
    add("biceps_belly.L",
        _k_by(slab(arm_l, sh, el, 0.5),
              lambda v: verts[v][1], K_MEDIUM), "centroid")
    add("forearm_belly.L",
        _k_by(slab(arm_l, el, wr, 0.4),
              lambda v: verts[v][1], K_MEDIUM), "centroid")
    add("arm_boundary.L", regions["rings"]["arm.L"], "ring")

    # ---- legs -------------------------------------------------------
    add("thigh_belly.L",
        _k_by(slab(leg_l, hip, knee, 0.5),
              lambda v: verts[v][1], K_MEDIUM), "centroid")
    add("calf_belly.L",
        _k_by(slab(leg_l, knee, ankle, 0.35),
              lambda v: -verts[v][1], K_MEDIUM), "centroid")
    add("leg_boundary.L", regions["rings"]["leg.L"], "ring")
    foot = [v for v in leg_l if verts[v][2] < ankle[2]]
    add("heel.L", _k_by(foot, lambda v: -verts[v][1], K_SMALL),
        "centroid")

    for l_name in ("shoulder_outer.L", "pec.L", "ribcage_side.L",
                   "waist_side.L", "hip_outer.L", "glute.L",
                   "neck_side.L", "deltoid.L", "biceps_belly.L",
                   "forearm_belly.L", "arm_boundary.L",
                   "thigh_belly.L", "calf_belly.L", "leg_boundary.L",
                   "heel.L"):
        mirror_of(l_name, l_name[:-2] + ".R")

    interface = body_audit.neck_interface_spec(
        base, landmarks_v1, topology_hash=topology_hash)
    return {
        "asset": "production-base body landmarks",
        "version": version,
        "inputs": {
            "geometry_revision": revision or base_data.CANONICAL_REVISION,
            "canonical_mesh_hash": base_data.canonical_mesh_hash(base),
            "topology_hash": (topology_hash
                              or base_data.CANONICAL_TOPOLOGY_HASH),
            "landmarks_v1_hash": base_data.landmark_hash(landmarks_v1),
            "landmarks_v1_set_count": len(landmarks_v1["sets"]),
            "symmetry_map_hash": base_data.symmetry_map_hash(sym),
        },
        "sets": sets,
        "classification": cls,
        "derived_frames": {
            "neck_interface": interface,
            "note": "derived frames recompute from geometry; never "
                    "consumed by skelfit",
        },
        "omitted": {
            "pelvis_center": "the frozen v1 'pelvis' set serves it",
            "clavicle_outer.L/R": "v1 clavicle + shoulder_outer "
                                  "cover the clavicle line",
            "wrist/ankle_boundary": "v1 joint sets are the refit "
                                    "anchors; hand/foot blocks cut "
                                    "at the joint centroids in the "
                                    "planned architecture",
            "foot_outer.L/R": "foot bounds are measured dimensions; "
                              "the rigid foot block needs no "
                              "surface anchor",
        },
    }


EXPECTED_SETS = (
    "shoulder_outer.L", "shoulder_outer.R", "pec.L", "pec.R",
    "sternum", "chest_upper", "chest_lower",
    "ribcage_side.L", "ribcage_side.R",
    "waist_side.L", "waist_side.R", "hip_outer.L", "hip_outer.R",
    "glute.L", "glute.R", "abdomen_midline",
    "neck_side.L", "neck_side.R",
    "deltoid.L", "deltoid.R", "biceps_belly.L", "biceps_belly.R",
    "forearm_belly.L", "forearm_belly.R",
    "arm_boundary.L", "arm_boundary.R",
    "thigh_belly.L", "thigh_belly.R", "calf_belly.L", "calf_belly.R",
    "leg_boundary.L", "leg_boundary.R", "heel.L", "heel.R",
)


def validate_body_landmarks(doc, base, landmarks_v1, sym, *,
                            expected_version=BODY_LANDMARKS_VERSION
                            ) -> list[dict]:
    verts = [tuple(v) for v in base["verts"]]
    partner = sym["partner"]
    sets = doc["sets"]
    checks: list[dict] = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok),
                       "expected": expected, "actual": actual})

    check("version", doc["version"] == expected_version,
          expected_version, doc["version"])
    check("v1_hash_pinned",
          doc["inputs"]["landmarks_v1_hash"]
          == base_data.landmark_hash(landmarks_v1),
          "frozen v1 landmark hash", "recomputed")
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
    bad_cls = [n for n, c2 in doc["classification"].items()
               if c2 not in ("fixed", "centroid", "ring", "path",
                             "region")]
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
    check("bilateral_pairs_mirror_exactly", not mirror_bad, [],
          mirror_bad)

    center_bad = []
    for name in ("sternum", "chest_upper", "chest_lower",
                 "abdomen_midline"):
        if any(verts[i][0] != 0.0 for i in sets[name]):
            center_bad.append(name)
    check("centerline_sets_exactly_x0", not center_bad, [], center_bad)

    # audited-structure anchoring
    regions = body_audit.body_regions(base, landmarks_v1)
    check("arm_boundary_is_the_audited_ring",
          sets["arm_boundary.L"]
          == sorted(regions["rings"]["arm.L"]),
          len(regions["rings"]["arm.L"]),
          len(sets["arm_boundary.L"]))
    check("leg_boundary_is_the_audited_ring",
          sets["leg_boundary.L"]
          == sorted(regions["rings"]["leg.L"]),
          len(regions["rings"]["leg.L"]),
          len(sets["leg_boundary.L"]))
    torso = set(regions["components"]["torso"])
    arm = set(regions["components"]["arm.L"])
    leg = set(regions["components"]["leg.L"])
    misplaced = []
    for name, comp in (("pec.L", torso), ("waist_side.L", torso),
                       ("glute.L", torso), ("biceps_belly.L", arm),
                       ("forearm_belly.L", arm),
                       ("thigh_belly.L", leg), ("calf_belly.L", leg),
                       ("heel.L", leg)):
        if not set(sets[name]) <= comp:
            misplaced.append(name)
    check("sets_live_in_their_audited_components", not misplaced, [],
          misplaced)

    fr = doc["derived_frames"]["neck_interface"]
    check("interface_ring_pinned",
          fr["ring_indices"]
          == sorted(regions["neck_interface"]["ring"]),
          regions["neck_interface"]["length"],
          len(fr["ring_indices"]))
    check("interface_geometry_sane",
          fr["width_m"] > 0.06 and fr["depth_m"] > 0.05
          and fr["z_max"] > fr["z_min"],
          "width>0.06, depth>0.05, span>0",
          [fr["width_m"], fr["depth_m"]])
    span = math.dist(fr["centroid"], [0.0, fr["centroid"][1],
                                      fr["centroid"][2]])
    check("interface_centered", span < 1e-6, "centroid x == 0", span)
    return checks
