"""Host-side candidate generation. No Blender, no bpy, milliseconds.

`limbjob survey` dumps the subject's rest geometry, its weights and the
rig's own skinning matrices for five poses. This module replays that
skinning over a candidate field, so AUTHOR -> MEASURE -> REJECT ->
REFINE runs at the speed of thought instead of at the speed of a 27 MB
file open. The survey records the maximum disagreement between this
replay and Blender's own evaluated mesh; on `z5_basis_repair.blend` it
is 0.00036 mm, which is float32 noise, and every number here rests on
that control.

WHAT IT MEASURES, and why there are two instruments rather than one.

`half_width_rows` — the campaign's instrument, and the one every
number Gary has been shown comes from — is `max |x|` in a 12 mm slab at
nine fixed fractions of stature, in the HANG pose the concept sheet's
own rows are defined in. It is not touched here.

The arm's own frame is the second instrument, and it exists because the
first one cannot see an arm. Measured on this subject, the nine stature
rows land on this rig's anatomy roughly two stations out of place: the
row named `deltoid crest` samples the shoulder slope 186 mm above the
glenohumeral joint, and the row named `mid humerus` samples the deltoid
cap. Those are facts about the rig, recorded in the survey's own
`row_provenance`, and they are the reason a station profile in the
arm's frame is reported beside the stature rows rather than instead of
them.
"""

from __future__ import annotations

import json
from pathlib import Path

from blender_scripts.authoring.limb import limbfield as lf

SOLVE_VERSION = "limb-solve-1.0.0"

#: The candidate's shape, as radial offset in mm at amplitude 1.0
#: against the chain station `s` (0 = glenohumeral joint, 1 = elbow,
#: 2 = wrist), with the isotropy that says how much of it applies all
#: the way round.
#:
#: EVERY KNOT IS DERIVED FROM THE SUBJECT'S OWN MEASURED PROFILE, which
#: `survey.json` carries and `docs/r14/ZYVRAX-LIMB-CANDIDATE.md`
#: tabulates. The upper arm's maximum radius runs 74.1 mm at s = 0.40
#: to 64.9 mm at the elbow — a 9 mm taper over 190 mm — and the forearm
#: 65 mm to 56 mm. Both segments are constant-radius tubes, which is
#: exactly the "long thin tube" the authority hierarchy records against
#: the master, and the offsets below are what turns each of them into a
#: belly and a taper.
#:
#: The cap knots are SMALL AND NEGATIVE on purpose. The deltoid's
#: measured 117.6 mm against a 67.1 mm supracondylar is a ratio of
#: 1.75, which is `docs/r10` section 5.3's spec exactly. A cap that is
#: already on the sheet's own number is not the defect, and enlarging
#: it to chase a stature-row residual that is measured on the
#: trapezius would break the one ratio this subject already satisfies.
PROFILE = (
    # s     girth  isotropy  anterior  posterior
    (0.12,    0.0,     1.00,      0.0,       0.0),
    (0.35,    4.0,     1.00,      2.0,       2.0),
    (0.50,   12.0,     1.00,      8.0,       6.0),
    (0.62,   11.0,     1.00,      7.0,       7.0),
    (0.75,    6.0,     1.00,      2.0,       6.0),
    (0.88,   -1.0,     1.00,      0.0,       3.0),
    (0.96,   -2.5,     1.00,      0.0,       1.0),
    (1.04,    0.0,     1.00,      0.0,       0.0),
    (1.12,    3.5,     1.00,      1.0,       1.0),
    (1.25,    9.0,     1.00,      5.0,       3.0),
    (1.45,    5.0,     1.00,      2.0,       1.0),
    (1.62,   -2.0,     1.00,      0.0,       0.0),
    (1.78,   -6.0,     1.00,      0.0,       0.0),
    (1.92,   -3.0,     1.00,      0.0,       0.0),
    (2.00,    0.0,     1.00,      0.0,       0.0),
)

#: THE PROFILE STARTS AT s = 0.12 AND THE CAP CARRIES NOTHING, which
#: is a decision and not an omission. The deltoid's measured maximum
#: radius on this subject is 117.6 mm against a 67.1 mm supracondylar:
#: a ratio of 1.75, which is `docs/r10` section 5.3's spec for
#: `deltoid_over_supracondylar` EXACTLY. The cap is the one proportion
#: this subject already satisfies. An earlier pass trimmed it 3-4 mm to
#: chase the stature `deltoid crest` residual; it moved that residual
#: by 0.000 mm — because that row is measured 186 mm above the
#: glenohumeral joint on 0.34-share shoulder slope, not on the cap —
#: and it cost 69 turned normals at the axilla. Starting at 0.12 leaves
#: the cap, the axilla and the chest-to-deltoid seam untouched, which
#: is what items 3, 4 and 5 turn out to require on this subject.

#: WHY THE UPPER ARM CARRIES LOBES AND THE WRIST DOES NOT. The first
#: pass of this lane put the whole upper-arm offset in the girth
#: channel. It measured well — the tube ratio went 1.049 to 1.365
#: against the sheet's 1.45 — and it RENDERED as one smooth sausage,
#: because a ring is muscular fullness and item 6 asks for a biceps and
#: a triceps. The girth channel is now roughly two thirds of the peak
#: and the rest is an anterior lobe and a slightly more distal
#: posterior one, which is where those two heads are. The upper arm
#: ends up deeper front-to-back than it is wide side-to-side, which is
#: the anatomy and was not true of the ring.
#:
#: The forearm's lobes are smaller and the wrist's are zero. A wrist
#: with a biceps on it is not a refinement.

#: One architecture, three intensities — the same lineup discipline
#: `axilla_anatomy.CANDIDATES` uses, so the choice put in front of a
#: human is between amounts of one idea rather than between three
#: different ideas nobody can compare.
CANDIDATES = {
    "c1-subtle": 0.60,
    "c2-balanced": 1.00,
    "c3-strong": 1.40,
}

#: Full effect inside this radius of the arm's own axis, nothing
#: outside it plus the fade. DERIVED: the deltoid's own maximum radius
#: on this subject is 117.6 mm and the surface that sets the stature
#: `deltoid crest` row sits at 161-193 mm, on vertices 0.30-0.65
#: driven by the arm. 0.16 m with a 0.04 m fade therefore contains the
#: whole arm shell and reaches NOTHING on the shoulder slope or the
#: garment mantle over it.
ROI_RADIUS_M = 0.16
ROI_FADE_M = 0.04

#: Where the arm's own profile is quoted. Not the section-6 stature
#: rows: these are stations on the arm, so a number quoted at
#: `biceps` is taken on the biceps.
ARM_STATIONS = (
    (0.20, "deltoid"),
    (0.35, "deltoid taper"),
    (0.50, "biceps / triceps belly"),
    (0.65, "mid humerus"),
    (0.80, "distal humerus"),
    (0.92, "supracondylar"),
    (1.00, "elbow"),
    (1.25, "forearm belly"),
    (1.45, "mid forearm"),
    (1.62, "distal forearm"),
    (1.78, "wrist"),
)


class Survey:
    """One survey dump, with the arrays the solver works over."""

    def __init__(self, json_path):
        import numpy as np

        self.path = Path(json_path)
        self.meta = json.loads(self.path.read_text(encoding="utf-8"))
        self.data = np.load(self.path.with_suffix(".npz"))
        self.rest = self.data["rest"]
        self.weights = self.data["weights"]
        self.regions = self.data["regions"]
        self.shares = self.data["shares"]
        self.groups = self.meta["vertex_groups"]
        self.bone_order = self.meta["bone_order"]
        self.sole_z = self.meta["sole_z_m"]
        self.chains = {}
        bones = self.meta["bones"]
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            self.chains[side] = lf.Chain(
                [c / 1000.0 for c in bones[side + "UpperArm"]["head_mm"]],
                [c / 1000.0 for c in bones[side + "LowerArm"]["head_mm"]],
                [c / 1000.0 for c in bones[side + "Hand"]["head_mm"]],
                (sign, 0.0, 0.0))
        self._station = None

    def matrices(self, pose_id):
        rows = self.data[f"pose__{pose_id}"]
        return {name: rows[i] for i, name in enumerate(self.bone_order)}

    def posed(self, rest, pose_id):
        return lf.skin(rest, self.weights, self.groups,
                       self.matrices(pose_id), self.data["mesh_mw"],
                       self.data["arm_mw"])

    def stations(self):
        """`(s, r_mm, side_index)` per vertex, computed once."""
        import numpy as np

        if self._station is None:
            s = np.zeros(len(self.rest))
            r = np.zeros(len(self.rest))
            side = np.zeros(len(self.rest), dtype=np.int8)
            for i, p in enumerate(self.rest):
                best = None
                for k, (name, chain) in enumerate(sorted(
                        self.chains.items())):
                    projected = chain.project(tuple(p))
                    if projected is None:
                        continue
                    if best is None or projected[1] < best[1][1]:
                        best = (k, projected)
                if best is None:
                    r[i] = float("inf")
                    continue
                s[i], r[i], side[i] = (best[1][0], best[1][1] * 1000.0,
                                       best[0])
            self._station = (s, r, side)
        return self._station


def knots(amplitude, profile=PROFILE):
    """The profile at one intensity. Isotropy is NOT scaled.

    Scaling isotropy with amplitude would make the subtle candidate a
    different SHAPE from the strong one rather than a smaller amount of
    the same one, and a lineup of three different ideas cannot be
    compared.
    """
    out = []
    for row in profile:
        s, girth, isotropy = row[0], row[1], row[2]
        anterior = row[3] if len(row) > 3 else 0.0
        posterior = row[4] if len(row) > 4 else 0.0
        out.append((s, girth * amplitude, isotropy,
                    anterior * amplitude, posterior * amplitude))
    return tuple(out)


def field(survey, amplitude, roi_radius_m=ROI_RADIUS_M,
          fade_m=ROI_FADE_M):
    """The displacement of every vertex, in metres, plus the tally."""
    import numpy as np

    k = knots(amplitude)
    _s_all, r_all, side_all = survey.stations()
    names = sorted(survey.chains)
    delta = np.zeros_like(survey.rest)
    tally = {"applied": 0, "clamped": 0, "worst_clamp_mm": 0.0,
             "max_mm": 0.0, "max_vertex": None,
             "max_by_region": {"0": 0.0, "1": 0.0, "2": 0.0},
             "per_side": {}, "moved_by_region": {"0": 0, "1": 0, "2": 0}}
    for i in range(len(survey.rest)):
        if survey.regions[i] == lf.REGION_IMMUTABLE:
            continue
        if r_all[i] >= roi_radius_m * 1000.0:
            continue
        side = names[int(side_all[i])]
        vector, record = lf.displacement_mm(
            tuple(survey.rest[i]), survey.chains[side], k,
            int(survey.regions[i]), float(survey.shares[i]),
            roi_radius_m=roi_radius_m, fade_m=fade_m)
        if record["reason"] != "APPLIED":
            continue
        if record["clamped"]:
            tally["clamped"] += 1
            tally["worst_clamp_mm"] = max(
                tally["worst_clamp_mm"],
                abs(record["offset_mm"]) - abs(record["applied_mm"]))
        magnitude = lf.length(vector)
        delta[i] = [c * 0.001 for c in vector]
        tally["applied"] += 1
        tally["per_side"][side] = tally["per_side"].get(side, 0) + 1
        key = str(int(survey.regions[i]))
        tally["moved_by_region"][key] += 1
        tally["max_by_region"][key] = max(tally["max_by_region"][key],
                                          magnitude)
        if magnitude > tally["max_mm"]:
            tally["max_mm"] = magnitude
            tally["max_vertex"] = i
    tally["max_mm"] = round(tally["max_mm"], 6)
    tally["worst_clamp_mm"] = round(tally["worst_clamp_mm"], 6)
    tally["max_by_region"] = {k2: round(v, 6)
                              for k2, v in tally["max_by_region"].items()}
    return delta, tally


def arm_profile(survey, rest, stations=ARM_STATIONS, half_width=0.03,
                radius_cap_mm=ROI_RADIUS_M * 1000.0):
    """Maximum arm-shell radius at each arm station, per side.

    The maximum over a band of the chain parameter, restricted to
    vertices the region contract calls limb geometry, so the number is
    the ARM's radius and not the radius of whatever the slab also
    caught. `station_extents` in `limb_silhouette_probe` measures the
    same idea with anatomical direction; it is reported beside this and
    not replaced by it.

    `radius_cap_mm` IS NOT COSMETIC. Without it the `deltoid` station
    reads 192.4 mm on this subject, because a band at s = 0.20 also
    contains the shoulder slope and the garment mantle over it, which
    stand 161-193 mm off the arm's axis. The cap is the field's own
    ROI: the profile then reports the radius of the shell the field can
    reach, which is the only shell a candidate can be held to.
    """
    import numpy as np

    s_all, r_all, side_all = survey.stations()
    names = sorted(survey.chains)
    out = {}
    for k, side in enumerate(names):
        rows = []
        for s0, label in stations:
            band = ((side_all == k) & (s_all >= s0 - half_width)
                    & (s_all < s0 + half_width)
                    & (r_all < radius_cap_mm)
                    & (survey.regions >= lf.REGION_BUFFER))
            radii = []
            chain = survey.chains[side]
            for i in np.where(band)[0]:
                projected = chain.project(tuple(rest[i]))
                if projected is not None:
                    radii.append(projected[1] * 1000.0)
            rows.append({"s": s0, "station": label,
                         "vertices": int(band.sum()),
                         "max_radius_mm": (round(max(radii), 3)
                                           if radii else None),
                         "median_radius_mm": (
                             round(float(np.median(radii)), 3)
                             if radii else None)})
        out[side] = rows
    return out


def profile_ratios(rows):
    """`docs/r10` section 5.3's three ratios, on this profile.

    Taken on MAXIMUM ARM RADIUS at the arm's own stations, which is not
    the lateral extent `station_ratios` uses, and the difference is
    stated rather than left for a reader to discover: on a shell that
    is not circular the two disagree, and quoting one under the other's
    name is how a spec number stops meaning anything. Both are
    reported; neither is relabelled.
    """
    by = {r["station"]: r["max_radius_mm"] for r in rows}

    def ratio(a, b):
        na, nb = by.get(a), by.get(b)
        if na is None or nb in (None, 0):
            return None
        return round(na / nb, 4)

    return {
        "deltoid_over_supracondylar": {
            "measured": ratio("deltoid", "supracondylar"), "spec": 1.75},
        "biceps_over_supracondylar": {
            "measured": ratio("biceps / triceps belly", "supracondylar"),
            "spec": 1.45},
        "forearm_belly_over_wrist": {
            "measured": ratio("forearm belly", "wrist"), "spec": 1.85},
        "a_tube_reads": 1.00,
        "basis": ("maximum arm radius at the arm's own stations, NOT the "
                  "lateral extent docs/r10 5.3 and "
                  "limb_silhouette_probe.station_ratios are defined on"),
    }


def silhouette(survey, rest, pose_id):
    """The campaign's own stature rows, on a candidate, in one pose."""
    from blender_scripts.authoring.motion import limb_silhouette_probe as p

    posed = survey.posed(rest, pose_id)
    rows = p.half_width_rows([tuple(q) for q in posed], survey.sole_z,
                             p.RIG_STATURE_MM)
    crest = p.crest_row(rows)
    return {"pose": pose_id,
            "silhouette_pose": _pose_label(pose_id),
            "rows": rows,
            "crest_half_width_mm": crest["half_width_mm"],
            "bideltoid_mm": p.bideltoid_mm(crest["half_width_mm"])}


def _pose_label(pose_id):
    from blender_scripts.authoring.motion import shoulder_candidates as sc

    return sc.POSE_LIBRARY[pose_id]["silhouette_pose"]


def measure(survey, amplitude, poses=("arms_down", "tpose")):
    """One candidate, measured on both instruments."""
    import numpy as np

    delta, tally = field(survey, amplitude)
    rest = survey.rest + delta
    before = arm_profile(survey, survey.rest)
    after = arm_profile(survey, rest)
    record = {
        "amplitude": amplitude,
        "knots": [list(k) for k in knots(amplitude)],
        "roi": {"radius_m": ROI_RADIUS_M, "fade_m": ROI_FADE_M},
        "tally": tally,
        "arm_profile_before": before,
        "arm_profile_after": after,
        "ratios_before": {s: profile_ratios(rows)
                          for s, rows in before.items()},
        "ratios_after": {s: profile_ratios(rows)
                         for s, rows in after.items()},
        "silhouette_before": {p: silhouette(survey, survey.rest, p)
                              for p in poses},
        "silhouette_after": {p: silhouette(survey, rest, p)
                             for p in poses},
    }
    record["displacement_norm_max_mm"] = round(
        float(np.linalg.norm(delta, axis=1).max() * 1000.0), 6)
    return delta, record


def mirror_error_mm(survey, amplitude, samples=None):
    """Is the right side the exact mirror of the left, as a FIELD?

    A vertex-index partner map is not available on this mesh — it is
    not vertex-symmetric, and the survey's own crest rows put the left
    widest vertex at y 44.260 mm against the right's 63.357 mm. What IS
    exactly symmetric is the rig: `LeftUpperArm.head` and
    `RightUpperArm.head` are exact negatives in x. So the mirror is
    proved where it exists — evaluate the field at a point and at its
    reflection and require the displacements to be reflections to
    machine precision.
    """
    k = knots(amplitude)
    worst = 0.0
    rows = []
    for point in (samples or _mirror_samples(survey)):
        mirrored = (-point[0], point[1], point[2])
        left, _a = lf.displacement_mm(point, survey.chains["Left"], k,
                                      lf.REGION_MUTABLE, 1.0,
                                      roi_radius_m=ROI_RADIUS_M)
        right, _b = lf.displacement_mm(mirrored, survey.chains["Right"], k,
                                       lf.REGION_MUTABLE, 1.0,
                                       roi_radius_m=ROI_RADIUS_M)
        error = max(abs(left[0] + right[0]), abs(left[1] - right[1]),
                    abs(left[2] - right[2]))
        worst = max(worst, error)
        rows.append({"point_m": [round(c, 6) for c in point],
                     "left_mm": [round(c, 9) for c in left],
                     "right_mm": [round(c, 9) for c in right],
                     "mirror_error_mm": error})
    return {"worst_mirror_error_mm": worst, "samples": len(rows),
            "rows": rows[:8]}


def _mirror_samples(survey):
    """Points on the left arm, spread over the chain and around it."""
    chain = survey.chains["Left"]
    out = []
    for s in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.92, 1.0, 1.25, 1.45,
              1.62, 1.78, 1.95):
        if s <= 1.0:
            base = lf.add(chain.shoulder, lf.scale(chain.u1, s * chain.l1))
            axis = chain.u1
        else:
            base = lf.add(chain.elbow,
                          lf.scale(chain.u2, (s - 1.0) * chain.l2))
            axis = chain.u2
        # two independent directions perpendicular to the axis
        ref = (0.0, 0.0, 1.0) if abs(axis[2]) < 0.9 else (0.0, 1.0, 0.0)
        e1 = lf.normalise(lf.sub(ref, lf.scale(axis, lf.dot(ref, axis))))
        e2 = lf.normalise((axis[1] * e1[2] - axis[2] * e1[1],
                           axis[2] * e1[0] - axis[0] * e1[2],
                           axis[0] * e1[1] - axis[1] * e1[0]))
        for step in range(8):
            angle = step / 8.0
            # eight directions without a transcendental: the unit
            # square's perimeter, normalised.
            u = 1.0 - 4.0 * abs(angle - 0.5)
            v = 1.0 - 4.0 * abs(((angle + 0.25) % 1.0) - 0.5)
            direction = lf.normalise(lf.add(lf.scale(e1, u),
                                            lf.scale(e2, v)))
            out.append(lf.add(base, lf.scale(direction, 0.06)))
    return out


def write_plan(survey, amplitude, candidate_id, out_json, subject_sha256):
    """A candidate as a plan the Blender job can apply, plus its digest."""
    import numpy as np

    delta, record = measure(survey, amplitude)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_json.with_suffix(".npz"), delta_m=delta)
    plan = {
        "schema": "af-limb-plan/1",
        "solve_version": SOLVE_VERSION,
        "field_version": lf.FIELD_VERSION,
        "candidate_id": candidate_id,
        "subject": str(survey.meta["source"]),
        "subject_sha256": subject_sha256,
        "amplitude": amplitude,
        "knots": record["knots"],
        "roi": record["roi"],
        "vertices": int(len(survey.rest)),
        "tally": record["tally"],
        "delta_npz": str(out_json.with_suffix(".npz")),
    }
    plan["plan_digest"] = lf.plan_digest(plan)
    with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    return plan, record


def residual_table(record, pose_id="arms_down"):
    """Stature rows before and after, side by side, with the residual."""
    before = {r["station"]: r
              for r in record["silhouette_before"][pose_id]["rows"]}
    rows = []
    for row in record["silhouette_after"][pose_id]["rows"]:
        b = before[row["station"]]
        rows.append({
            "station": row["station"],
            "spec_half_width_mm": row["spec_half_width_mm"],
            "before_mm": b["half_width_mm"],
            "after_mm": row["half_width_mm"],
            "moved_mm": round(row["half_width_mm"] - b["half_width_mm"], 3),
            "residual_before_mm": round(b["half_width_mm"]
                                        - b["spec_half_width_mm"], 3),
            "residual_after_mm": round(row["half_width_mm"]
                                       - row["spec_half_width_mm"], 3),
        })
    return rows


def bideltoid_verdict(value_mm):
    """The band, quoted the way the ruling states it. No midpoint."""
    from blender_scripts.authoring.motion import shoulder_candidates as sc

    return sc.bideltoid_verdict(value_mm)


def smoothness(profile=PROFILE):
    """The largest jump in applied offset between adjacent stations.

    A field that is smooth in `s` cannot produce a crease, and this is
    the number that says so: the profile is sampled densely and the
    biggest step between consecutive samples reported. `math.sqrt` and
    smoothstep are the only operations in the field, so it is C1 by
    construction; this measures it anyway.
    """
    worst = 0.0
    where = None
    step = 0.002
    s = -0.30
    previous = None
    while s <= 2.05:
        value, _iso, ant, post = lf.profile(profile, s)
        value = value + max(ant, post)
        if previous is not None:
            jump = abs(value - previous)
            if jump > worst:
                worst, where = jump, round(s, 4)
        previous = value
        s += step
    return {"max_step_mm_per_0_002_s": round(worst, 6), "at_s": where,
            "sampled_from": -0.30, "sampled_to": 2.05,
            "note": ("the profile at amplitude 1.0; a candidate at "
                     "amplitude a scales this by a")}
