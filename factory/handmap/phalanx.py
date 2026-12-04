"""The declared phalanx template: where an invisible joint goes when the
sculpt carries no crease for it.

WHY THIS EXISTS. The strict crease census proved that hand4-a carries
exactly two cross-sectional waists on Index, Middle and Ring, one on the
Little and one on the Thumb, and that no positive prominence floor
recovers another: in the distal window there is either no perimeter
minimum at all, or minima of exactly 0.0000 mm prominence. A crease that
is not in the surface cannot be measured out of it.

Gary's RIG-AUTHORITY AMENDMENT (2026-09-13) rules that this is not a
reason to ship a two-joint finger:

    Where a crease is absent, place the invisible joint using a declared
    anatomical phalanx template fitted between that digit's measured
    base and fingertip.

So this module declares that template. It declares it ONCE, as ratios,
and every placement it makes is fitted to the MEASURED geometry of the
digit being placed -- that digit's own anchor joints, its own
cross-section series, its own pulp end and its own fingertip. No
coordinate is ever copied from another finger or from the opposite hand,
which is the amendment's item 5; the left/right agreement that comes out
the far end is therefore a validation and not a construction.

WHAT THE TEMPLATE IS FITTED BETWEEN, AND WHY IT IS NOT THE FINGERTIP.
The obvious span to divide is anchor -> fingertip. It is the wrong one.
These fingertips are CLAWS: the digit's own mean cross-section radius
collapses to 1.02 mm (Index), 1.61 mm (Middle) and 0.76 mm (Ring) at the
last station, where a rounded human pulp would still be 6-8 mm. A claw
is a rigid horn carried on the end of the distal phalanx, so a span that
includes it is longer than the phalanx chain that has to fill it, and
dividing it puts every joint too far out. The template divides
anchor -> PULP END instead.

The fingertip is still the last joint of the rig: the distal bone runs
from the template's joint all the way to the MEASURED tip, so the claw
is carried rigidly by the distal phalanx -- which is what a claw is.

WHY THE CREASE IS THE JOINT AND THE KNUCKLE BULGE IS NOT. Each finger's
smoothed perimeter series runs waist, bulge, waist, bulge, taper, and
the two readings are separated by about 9 mm. They give the SAME
proximal phalanx length, because the offset is the same at both
features; what they disagree about is everything distal. Measured
against the declared reference below, and with the claw excluded, the
waists put PP / (MP + DP) inside the human family -- residuals -0.077,
-0.052 and -0.015 -- and the bulges put it at 1.81 to 2.37, a proximal
phalanx nearly twice the rest of the finger, residuals +0.80 to +1.38.
The verdict does not depend on the pulp fraction: it was checked across
0.25 to 0.60 and the waists win at every one of them. The
waists are also the only joint evidence this surface actually carries:
they are the accepted minima of the census. So the waists are the
joints, the bulges are the condylar crowns just distal of them, and
`docs/r14/evidence/lord-z-digit-measurement/phalanx-template.json`
records both readings with their residuals rather than only the winner.

THE DECLARED REFERENCE, AND EXACTLY WHAT IT IS ALLOWED TO DO.
`BUCHHOLZ_LINK_LENGTHS` is anthropometry, cited. It is used for two
things and no others: to CHOOSE between competing readings of the
sculpt's own cross-section series, and to supply the one FRACTION that
the sculpt cannot supply, for a joint it carries no crease for. It is
never a length. No reference number is ever multiplied by a hand length,
and every span it divides is the digit's own -- so a digit that is
nothing like a human digit still gets a chain scaled to itself.

Be precise about what is fitted and what is quoted, because the
distinction is the whole honesty of this module. FITTED to this sculpt:
the reading (waists, not bulges), each digit's anchor joints, each
digit's pulp end, each digit's tip, and the one free parameter
`PULP_RADIUS_FRACTION`. QUOTED from the reference: the interior fraction
alone. There is no third crease anywhere on this surface, so nothing
measured on it can say where a DIP sits between a PIP and a pulp end;
claiming that fraction was measured here would be inventing evidence.
"""
import numpy as np

TEMPLATE_ID = "lord-z-phalanx-1"

# Buchholz, B., Armstrong, T. J., & Goldstein, S. A. (1992).
# "Anthropometric data for describing the kinematics of the human hand."
# Ergonomics, 35(3), 261-273. Link lengths as a fraction of hand length.
# Quoted here as the DECLARED REFERENCE, not as the operative template.
BUCHHOLZ_CITATION = (
    "Buchholz, Armstrong & Goldstein (1992), Anthropometric data for "
    "describing the kinematics of the human hand, Ergonomics 35(3) 261-273; "
    "link lengths as a fraction of hand length")
BUCHHOLZ_LINK_LENGTHS = {
    "Thumb":  {"metacarpal": 0.251, "proximal": 0.196, "distal": 0.158},
    "Index":  {"metacarpal": 0.374, "proximal": 0.265, "middle": 0.143,
               "distal": 0.097},
    "Middle": {"metacarpal": 0.363, "proximal": 0.277, "middle": 0.170,
               "distal": 0.108},
    "Ring":   {"metacarpal": 0.336, "proximal": 0.259, "middle": 0.165,
               "distal": 0.107},
    "Little": {"metacarpal": 0.307, "proximal": 0.206, "middle": 0.117,
               "distal": 0.093},
}


def reference_interior_fraction(digit):
    """Where the reference puts the distal interior joint.

    For a finger: the PIP -> pulp-end span is the middle plus the distal
    phalanx, and the DIP sits at middle / (middle + distal) of it. For
    the thumb the same shape of question with the proximal and distal
    phalanges: the IP sits at proximal / (proximal + distal) of the
    MCP -> pulp-end span.
    """
    link = BUCHHOLZ_LINK_LENGTHS[digit]
    if digit == "Thumb":
        near, far = link["proximal"], link["distal"]
    else:
        near, far = link["middle"], link["distal"]
    return near / (near + far)


def reference_proximal_ratio(digit):
    """PP / (everything distal of it), by the reference.

    This is the quantity that separates the waist reading of this sculpt
    from the bulge reading, because the two readings share a proximal
    phalanx and disagree about the remainder.
    """
    link = BUCHHOLZ_LINK_LENGTHS[digit]
    if digit == "Thumb":
        return link["metacarpal"] / (link["proximal"] + link["distal"])
    return link["proximal"] / (link["middle"] + link["distal"])


# The pulp end: the most distal station at which the digit is still
# flesh rather than claw. Declared as a fraction of the digit's OWN
# maximum cross-section radius, so it is scale-free and per-digit.
#
# This is the template's ONE free parameter, and it is fitted rather than
# asserted: least squares on the three digits that measured both interior
# creases, minimising PP / (MP + DP) against the reference. The fit used
# no claw length, and the claw allowance it implies comes out at
# 12.7-17.3% of digit length on all FIVE digits, including the two it
# never saw. Residuals and the sweep are in phalanx-template.json.
PULP_RADIUS_FRACTION = 0.490

# A template joint may never be placed within this fraction of the span
# of either neighbour: a zero-length bone is not a joint.
MIN_SPAN_FRACTION = 0.08


class TemplateError(ValueError):
    """The template could not be fitted to this digit's own geometry."""

    def __init__(self, message, measurement=None):
        super().__init__(message)
        self.measurement = dict(measurement or {})


def radius_series(points, vertices, base, axis, stations, length,
                  band_stations=3.0):
    """The digit's own mean cross-section radius, station by station.

    Deliberately built from the tube's OWN vertices and not from the
    swept contour: a contour is chosen near the tube and can still
    enclose web or palm -- which is exactly why the proximal perimeters
    read a flat ~86 mm on every finger -- while the flood-filled lobe
    cannot be anything but the digit.
    """
    own = np.asarray(points)[np.asarray(vertices)] - np.asarray(base)
    axis = np.asarray(axis, dtype=np.float64)
    along = own @ axis
    radial = np.linalg.norm(own - np.outer(along, axis), axis=1)
    half = 0.5 * float(length) / int(stations) * float(band_stations)
    out = []
    for k in range(int(stations)):
        s = float(length) * (k + 0.5) / int(stations)
        band = np.abs(along - s) <= half
        out.append(float(radial[band].mean()) if band.any() else None)
    return out


def pulp_station(radii, fraction=PULP_RADIUS_FRACTION):
    """The LAST down-crossing of the pulp threshold, as a station index.

    Last, not first: a digit's radius series is not monotonic -- a
    knuckle is wider than the shaft before it -- so the first crossing
    of any threshold can land mid-finger. What ends the flesh is the
    crossing after which the series never comes back.
    """
    known = [(i, r) for i, r in enumerate(radii) if r is not None]
    if not known:
        raise TemplateError("the digit has no measured cross-section radius",
                            {"stations": len(radii)})
    r_max = max(r for _i, r in known)
    if not (r_max > 0.0):
        raise TemplateError("the digit's maximum cross-section radius is zero",
                            {"max_radius_m": r_max})
    threshold = float(fraction) * r_max
    last = None
    for i, r in known:
        if r >= threshold:
            last = i
    if last is None:
        raise TemplateError(
            "no station reaches the pulp threshold %.6f m (max radius "
            "%.6f m): this is not a digit-shaped tube"
            % (threshold, r_max),
            {"threshold_m": threshold, "max_radius_m": r_max})
    return last, threshold, r_max


def station_m(index, stations, length):
    return float(length) * (int(index) + 0.5) / int(stations)


def fit_interior(anchor_m, pulp_m, fraction):
    """The template's one arithmetic act: a fraction of anchor -> pulp."""
    span = float(pulp_m) - float(anchor_m)
    if not (span > 0.0):
        raise TemplateError(
            "the pulp end is not distal of the anchor joint (anchor "
            "%.6f m, pulp %.6f m); the template has nothing to divide"
            % (anchor_m, pulp_m),
            {"anchor_station_m": float(anchor_m),
             "pulp_station_m": float(pulp_m)})
    placed = float(anchor_m) + float(fraction) * span
    if (placed - anchor_m) < MIN_SPAN_FRACTION * span or \
            (pulp_m - placed) < MIN_SPAN_FRACTION * span:
        raise TemplateError(
            "the template places the joint %.6f m into a %.6f m span, "
            "inside the %.0f%% minimum of a neighbour"
            % (placed - anchor_m, span, 100.0 * MIN_SPAN_FRACTION),
            {"anchor_station_m": float(anchor_m),
             "pulp_station_m": float(pulp_m),
             "fraction": float(fraction),
             "placed_station_m": placed})
    return placed


def nearest_station(profile, target_m):
    """The measured station whose centroid the joint will sit on.

    The template chooses a DISTANCE; the digit chooses the POINT. The
    joint is put on the measured centreline -- the cross-section centroid
    of the nearest station that actually has one -- and never at a
    synthesised coordinate off the surface's own axis.
    """
    best = None
    for i, row in enumerate(profile):
        if row.get("centroid") is None:
            continue
        d = abs(float(row["station_m"]) - float(target_m))
        if best is None or d < best[0]:
            best = (d, i)
    if best is None:
        raise TemplateError("no station carries a cross-section centroid",
                            {"target_station_m": float(target_m)})
    return best[1]
# ------------------------------------------------------- the loaded template
class Template:
    """The declared template, loaded from its evidence file.

    The file and this module carry the same numbers twice on purpose, and
    `load_template` refuses them if they ever disagree. The file is what a
    reviewer reads and what a run records; the module is what the code
    computes with. A campaign that edited one and not the other would
    otherwise ship a rig fitted by numbers nobody approved.
    """

    def __init__(self, doc):
        self.doc = doc
        self.template_id = doc["template_id"]
        rules = doc["rules"]
        self.pulp_fraction = float(rules["pulp_fraction"]["value"])
        self.min_span_fraction = float(rules["min_span_fraction"])
        self.interior = dict(rules["interior_fraction"]["fingers"])
        self.interior["Thumb"] = float(rules["interior_fraction"]["thumb"])
        little = rules["interior_fraction"]["little_two_joints"]
        self.two_joint = (float(little["pip"]), float(little["dip"]))
        self.subject = doc.get("subject", {})
        self.reference_citation = doc["reference"]["citation"]

    def fraction(self, digit):
        return self.interior[digit]


def load_template(doc, tolerance=1e-9):
    """Load the evidence file, and refuse it if it has drifted from here."""
    if doc.get("template_id") != TEMPLATE_ID:
        raise TemplateError(
            "phalanx template %r is not the declared %r"
            % (doc.get("template_id"), TEMPLATE_ID),
            {"template_id": doc.get("template_id")})
    t = Template(doc)
    checks = [("pulp_fraction", t.pulp_fraction, PULP_RADIUS_FRACTION),
              ("min_span_fraction", t.min_span_fraction, MIN_SPAN_FRACTION)]
    # Little joined on 2026-09-26 (Gary: its single-missing-DIP case, revision
    # 2 of the evidence file); it is held to the SAME tolerance as the others
    for digit in ("Index", "Middle", "Ring", "Little", "Thumb"):
        if digit not in t.interior:
            raise TemplateError(
                "the phalanx template declares no interior fraction for %s" % digit,
                {"digit": digit})
        checks.append(("interior_fraction[%s]" % digit, t.fraction(digit),
                       reference_interior_fraction(digit)))
    link = BUCHHOLZ_LINK_LENGTHS["Little"]
    total = link["proximal"] + link["middle"] + link["distal"]
    checks.append(("little_pip", t.two_joint[0], link["proximal"] / total))
    checks.append(("little_dip", t.two_joint[1],
                   (link["proximal"] + link["middle"]) / total))
    drift = [(name, a, b) for name, a, b in checks if abs(a - b) > tolerance]
    if drift:
        raise TemplateError(
            "the phalanx template evidence and %s disagree: %s. One of them "
            "was edited without the other, and a rig fitted by numbers that "
            "are not the ones on record is not evidence of anything"
            % (__name__, "; ".join("%s file %.9f code %.9f" % d for d in drift)),
            {"drift": [{"name": n, "file": a, "code": b} for n, a, b in drift]})
    if t.reference_citation != BUCHHOLZ_CITATION:
        raise TemplateError(
            "the phalanx template cites %r and this module cites %r"
            % (t.reference_citation, BUCHHOLZ_CITATION),
            {"citation": t.reference_citation})
    return t


# ------------------------------------------------------------- the fit itself
FINGER_CHAIN = ("MCP", "PIP", "DIP", "TIP")
THUMB_CHAIN = ("CMC", "MCP", "IP", "TIP")


def chain_names(digit):
    return THUMB_CHAIN if digit == "Thumb" else FINGER_CHAIN


def fit_digit_chain(digit, accepted, radii, stations, length, template):
    """The complete four-joint chain of ONE digit, from its OWN measurement.

    `accepted` is that digit's accepted interior perimeter minima --
    (station_index, perimeter_m, prominence_m), in station order. They are
    the creases, and the first one distal of the base is the MCP: a
    digit-independent rule, so no digit's classification depends on
    another's, which is amendment item 5. `radii` is this digit's own
    cross-section radius series and supplies its own pulp end.

    Returns four entries, proximal first. Each names where its position
    comes from -- the junction ring (`base`), a measured station
    (`station`), or the measured tip (`tip`) -- and carries its own
    provenance, so the record says exactly which joints were
    crease-supported and which were template-fitted (amendment item 7).

    The thumb is not a short finger and is not treated as one. Its base
    IS its CMC anchor, so its measured crease is the MCP and the template
    supplies the IP. A finger's base is the web/palm junction and is not a
    VRChat joint at all, so the chain starts at its first crease.
    """
    names = chain_names(digit)
    pulp_i, threshold, r_max = pulp_station(radii, template.pulp_fraction)
    pulp_m = station_m(pulp_i, stations, length)
    creases = [(station_m(i, stations, length), i, v, p) for i, v, p in accepted]
    creases.sort()

    interior_expected = 2 if digit == "Thumb" else 3
    if digit == "Thumb":
        head = [{"joint": "CMC", "source": "base", "provenance": "MEASURED",
                 "rule": "junction ring centroid: the thumb lobe's own "
                         "separation from the palm, which is its CMC anchor"}]
        want = ["MCP", "IP"]
    else:
        head = []
        want = ["MCP", "PIP", "DIP"]

    if not creases:
        raise TemplateError(
            "digit %s: no accepted interior perimeter minimum at all. The "
            "template fits joints BETWEEN measured landmarks and it has "
            "none to anchor on; it may not invent a whole digit."
            % digit,
            {"digit": digit, "accepted": 0, "expected_interior": interior_expected,
             "pulp_station_m": pulp_m, "max_radius_m": r_max})
    if len(creases) > len(want):
        raise TemplateError(
            "digit %s: %d accepted interior minima for a %d-joint chain "
            "%s. More creases than joints is not a template problem; the "
            "measurement has to be resolved before anything is fitted."
            % (digit, len(creases), len(want), "/".join(want)),
            {"digit": digit, "accepted": len(creases),
             "detected_station_m": [c[0] for c in creases],
             "detected_prominence_m": [c[3] for c in creases]})

    body = []
    for k, joint in enumerate(want):
        if k < len(creases):
            s_m, i, v, prom = creases[k]
            body.append({"joint": joint, "source": "station",
                         "station_index": i, "station_m": s_m,
                         "perimeter_m": v, "prominence_m": prom,
                         "provenance": "MEASURED",
                         "rule": "accepted perimeter minimum %d distal of the "
                                 "junction ring, classified %s"
                                 % (k + 1, joint)})
        else:
            body.append(None)

    missing = [k for k, row in enumerate(body) if row is None]
    if missing:
        anchor_m = body[missing[0] - 1]["station_m"]
        span = pulp_m - anchor_m
        if len(missing) == 1:
            fractions = [template.fraction(digit)]
        elif len(missing) == 2 and digit != "Thumb":
            fractions = list(template.two_joint)
        else:
            raise TemplateError(
                "digit %s: %d of %d interior joints are template-fitted and "
                "no declared fraction covers that case"
                % (digit, len(missing), len(want)),
                {"digit": digit, "missing": [want[k] for k in missing]})
        for k, fraction in zip(missing, fractions):
            placed = fit_interior(anchor_m, pulp_m, fraction)
            body[k] = {
                "joint": want[k], "source": "station", "station_m": placed,
                "provenance": "DERIVED",
                "rule": "declared phalanx template %s: %.6f of this digit's "
                        "own %s -> pulp-end span"
                        % (template.template_id, fraction, body[missing[0] - 1]["joint"]),
                "derived_from": {
                    "template_id": template.template_id,
                    "reference": template.reference_citation,
                    "fraction": float(fraction),
                    "anchor_joint": body[missing[0] - 1]["joint"],
                    "anchor_station_m": float(anchor_m),
                    "pulp_station_index": int(pulp_i),
                    "pulp_station_m": float(pulp_m),
                    "pulp_fraction": float(template.pulp_fraction),
                    "pulp_threshold_m": float(threshold),
                    "max_mean_radius_m": float(r_max),
                    "span_m": float(span),
                    "why": "this digit carries no crease for %s; the joint is "
                           "invisible on the surface and is placed by the "
                           "declared template, never borrowed or mirrored"
                           % want[k]}}

    tail = [{"joint": "TIP", "source": "tip", "provenance": "MEASURED",
             "rule": "maximum geodesic from the junction ring; the distal bone "
                     "carries the claw rigidly, which is what a claw is"}]
    chain = head + body + tail
    assert [row["joint"] for row in chain] == list(names), chain
    for a, b in zip(chain, chain[1:]):
        if a.get("station_m") is not None and b.get("station_m") is not None \
                and not (b["station_m"] > a["station_m"]):
            raise TemplateError(
                "digit %s: %s at %.6f m is not distal of %s at %.6f m"
                % (digit, b["joint"], b["station_m"], a["joint"], a["station_m"]),
                {"digit": digit,
                 "stations_m": [row.get("station_m") for row in chain]})
    return chain, {"pulp_station_index": int(pulp_i),
                   "pulp_station_m": float(pulp_m),
                   "pulp_threshold_m": float(threshold),
                   "max_mean_radius_m": float(r_max),
                   "crease_supported": [row["joint"] for row in chain
                                        if row["provenance"] == "MEASURED"
                                        and row["source"] == "station"],
                   "template_fitted": [row["joint"] for row in chain
                                       if row["provenance"] == "DERIVED"]}
