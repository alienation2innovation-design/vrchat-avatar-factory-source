"""The import boundary, measured on both sides, failing closed on each.

WHAT AN IMPORTER IS ALLOWED TO DO, AND WHAT IT IS NOT.

A glTF importer legitimately RENUMBERS vertices, and legitimately
DUPLICATES them -- a vertex sitting on a UV seam becomes several, one per
distinct attribute combination. Both are ordinary and both must pass.
What must never pass, and what looks identical to a healthy import in
every count-based check, is MERGING: two distinct source indices that
happen to share a coordinate arriving as one destination vertex. The
counts stay plausible. The mesh still renders. A seam that was open is
now welded, and the first thing to notice is a deformation defect three
stages later.

So the correspondence here is a MAPPING, not a tally:

  every destination vertex maps to exactly ONE source index
  the duplicates of a source vertex exactly PARTITION its corner
    incidences -- no corner lost, none counted twice
  face-corner cycles map bijectively, with WINDING preserved
  distinct source indices are never merged, even when coincident

Anything else is `UNMEASURED` and refuses.

PBR IS COMPARED, NOT COPIED. A certificate assembled from the SOURCE's
fields records what the file said. That is true, and it is not evidence
that anything arrived. This compares the GLB's declarations against what
Blender actually built, because the interesting failures are exactly the
disagreements.

`minFilter` AND THE CONSEQUENCE. Blender 4.5.12 collapses all four
mipmap min-filters at `blender/imp/texture.py:214-233`: 9984 and 9986
become NEAREST, 9985 and 9987 become LINEAR, and the mipmap information
is gone. Writing `9987` into a certificate field would faithfully record
that the source said it -- RETAINING A REPRESENTATION IS NOT
PRESERVATION -- so the field is `UNMEASURED` and refuses, until an
end-to-end downstream representation actually consumes and verifies it.

The consequence is stated rather than engineered around: the accepted
hand GLB uses `minFilter: 9987` on all three of its samplers, so in
Tranche 1 it has NO accepting certificate path. That is the correct
answer and the one it would be most tempting to soften.

Pure: stdlib only. No `bpy`. A Blender probe hands this module a plain
description of what it observed, so there is one implementation of each
comparison rather than two.
"""
from __future__ import annotations

from factory.fidelity import certificate as _certificate
from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused

#: Min-filters Blender 4.5.12 collapses on import. All four, not only the
#: one the accepted hand GLB happens to use: pinning that one alone
#: leaves the other three to be discovered by whoever ships them.
#: `io/com/constants.py:108-114` names them; `blender/imp/texture.py`
#: maps 9984/9986 -> NEAREST and 9985/9987 -> LINEAR.
DROPPED_MIN_FILTERS = {
    9984: "NEAREST_MIPMAP_NEAREST",
    9985: "LINEAR_MIPMAP_NEAREST",
    9986: "NEAREST_MIPMAP_LINEAR",
    9987: "LINEAR_MIPMAP_LINEAR",
}

#: These survive: they mean the same thing on both sides of the import,
#: so they are ordinary comparisons and must not be swept into UNMEASURED
#: along with the ones that do not.
SURVIVING_MIN_FILTERS = {9728: "NEAREST", 9729: "LINEAR"}

SCOPE = {
    "name": _certificate.CERTIFICATE_SCHEMA,
    "covers": [
        "vertex correspondence across the import, as a mapping",
        "face-corner cycles and winding",
        "declared PBR factors and textures against what Blender built",
        "the declared coordinate transform, verified exactly",
    ],
    "excludes": [
        "ANY visual judgement. This is not a visual verdict and may "
        "never be cited as one; Gary judges appearance.",
        "anything the importer does inside C that the addon source does "
        "not describe",
        "mipmap min-filter behaviour, which Blender drops and which is "
        "therefore UNMEASURED rather than compared",
        "whether the artefact is fit for any purpose",
    ],
    "warning": (
        "A numeric PASS here is not an anatomy PASS and not a visual "
        "PASS. It says the bytes that arrived are the bytes that left, "
        "under a transform somebody declared."
    ),
}


# --- topology ----------------------------------------------------------

def _corner_incidences(faces) -> dict:
    """Which FACES each vertex touches, with multiplicity.

    Face INDEX, deliberately, not (face, slot). An importer is free to
    normalise where a face's cycle begins -- [0,1,2] and [1,2,0] are the
    same face wound the same way -- so a slot-sensitive comparison would
    report a corner partition failure for every rotated face and never
    reach the winding check that is the real question. Winding is checked
    separately, by `_same_cycle`, which is where it belongs.
    """
    out = {}
    for face_index, face in enumerate(faces):
        for vertex in face:
            out.setdefault(vertex, []).append(face_index)
    return out


def _same_cycle(source_cycle, destination_cycle) -> bool:
    """Same cyclic order, same direction. A ROTATION is the same face.

    [0,1,2] and [1,2,0] are one cycle wound one way; refusing that would
    fail every importer that normalises where a face begins. [2,1,0] is
    the same set and the other direction, which is a normal pointing the
    wrong way and no count sees it.
    """
    if len(source_cycle) != len(destination_cycle):
        return False
    n = len(source_cycle)
    if n == 0:
        return False
    doubled = list(source_cycle) * 2
    for start in range(n):
        if doubled[start:start + n] == list(destination_cycle):
            return True
    return False


def topology_correspondence(source, destination) -> dict:
    """Verify the vertex mapping, the corner partition and the winding.

    Refuses (raises) on a malformed mapping -- there is nothing to
    measure. REPORTS `verified: False` on a mapping that is well formed
    and wrong, so a caller can put the reason in a certificate.
    """
    source_faces = list(source.get("faces") or [])
    source_vertices = list(source.get("vertices") or [])
    destination_faces = list(destination.get("faces") or [])
    mapping = list(destination.get("vertex_source_index") or [])

    if not source_vertices or not mapping:
        raise FidelityRefused(
            "nothing to compare: the source has %d vertices and the "
            "destination declares %d source indices. An empty comparison "
            "set is not agreement -- a preservation probe in this repository "
            "once compared a hand against zero source vertices and reported "
            "0.000000 mm, a better number than the run that measured it."
            % (len(source_vertices), len(mapping)))

    for index, entry in enumerate(mapping):
        if entry is None:
            raise FidelityRefused(
                "destination vertex %d maps to no source vertex. A vertex "
                "that appeared from nowhere is not a renumbering." % index)
        if not isinstance(entry, int) or isinstance(entry, bool):
            raise FidelityRefused(
                "destination vertex %d maps to %r; every destination vertex "
                "must map to exactly one source index, and a list of "
                "candidates means the correspondence was guessed."
                % (index, entry))
        if not (0 <= entry < len(source_vertices)):
            raise FidelityRefused(
                "destination vertex %d maps to source index %d, which does "
                "not exist" % (index, entry))

    if len(destination_faces) != len(source_faces):
        return {"verified": False, "duplicated_vertices": 0,
                "why": ("face count changed across the import: %d before, %d "
                        "after" % (len(source_faces), len(destination_faces)))}

    # MERGING. Two source indices arriving as one destination vertex is
    # the failure that survives every count-based check, and coincident
    # coordinates are exactly when it happens and exactly when it is
    # hardest to see.
    source_corners = _corner_incidences(source_faces)
    destination_corners = _corner_incidences(destination_faces)
    copies = {}
    for destination_index, source_index in enumerate(mapping):
        copies.setdefault(source_index, []).append(destination_index)

    # EVERY SOURCE VERTEX MUST STILL BE REPRESENTED -- and there are two
    # quite different ways for one not to be, which a single message
    # would blur into "something went wrong".
    #
    # MERGED: the vertex is gone AND its corners are now held by a
    # destination vertex belonging to a DIFFERENT source. Two distinct
    # source indices arrived as one. This is the failure that survives
    # every count-based check, it is likeliest exactly where the two
    # coordinates coincide, and its visible consequence is a seam that
    # was open being silently welded.
    #
    # VANISHED: the vertex is gone and its corners went with it.
    #
    # A destination->source mapping cannot represent a merge directly --
    # each destination vertex names one source -- so a merge can ONLY be
    # seen this way, by asking who is standing in the missing vertex's
    # corners now.
    absent = sorted(set(range(len(source_vertices))) - set(mapping))
    if absent:
        merged = []
        for source_index in absent:
            for face_index in source_corners.get(source_index, []):
                for destination_index in destination_faces[face_index]:
                    if mapping[destination_index] != source_index:
                        merged.append((source_index,
                                       mapping[destination_index]))
                        break
                break
        if merged:
            return {"verified": False, "duplicated_vertices": 0,
                    "why": ("source vertices %s are gone and their corners "
                            "are now held by destination vertices belonging "
                            "to other sources: distinct source indices were "
                            "merged. Every count still looks plausible and a "
                            "seam that was open is now welded."
                            % sorted({row[0] for row in merged})[:8])}
        return {"verified": False, "duplicated_vertices": 0,
                "why": ("source vertices %s are absent after the import; a "
                        "vertex that vanished is not a renumbering"
                        % absent[:8])}

    for source_index, destination_indices in sorted(copies.items()):
        want = source_corners.get(source_index, [])
        got = []
        for destination_index in destination_indices:
            got.extend(destination_corners.get(destination_index, []))
        if sorted(got) != sorted(want):
            return {"verified": False,
                    "duplicated_vertices": 0,
                    "why": ("the copies of source vertex %d do not partition "
                            "its corner incidences: it touched faces %r and "
                            "its %d cop%s touch %r"
                            % (source_index, sorted(want),
                               len(destination_indices),
                               "y" if len(destination_indices) == 1 else "ies",
                               sorted(got)))}
        empty = [d for d in destination_indices
                 if not destination_corners.get(d)]
        if empty and len(destination_indices) > 1:
            return {"verified": False,
                    "duplicated_vertices": 0,
                    "why": ("source vertex %d was duplicated into %d "
                            "destination vertices and %d of them hold no "
                            "corner at all, so the copies do not partition "
                            "anything. A duplicate that partitions nothing "
                            "is not a duplication; it is a vertex the import "
                            "invented and left floating."
                            % (source_index, len(destination_indices),
                               len(empty)))}

    # Winding, per face, after mapping every corner back to its source.
    for face_index, destination_face in enumerate(destination_faces):
        translated = [mapping[v] for v in destination_face]
        if not _same_cycle(source_faces[face_index], translated):
            return {"verified": False, "duplicated_vertices": 0,
                    "why": ("face %d does not map to its source cycle with "
                            "winding preserved: %r became %r. A reversed "
                            "cycle is a normal pointing the other way and no "
                            "count sees it."
                            % (face_index, list(source_faces[face_index]),
                               translated))}

    duplicated = sum(1 for indices in copies.values() if len(indices) > 1)
    return {"verified": True, "duplicated_vertices": duplicated,
            "why": ("every destination vertex maps to exactly one source "
                    "index, %d source vertices were duplicated and each "
                    "duplication partitions its corners, and every face "
                    "cycle maps with winding preserved" % duplicated)}


# --- PBR ---------------------------------------------------------------

def pbr_comparison(source_gltf, observed) -> dict:
    """Compare what the GLB DECLARED against what Blender actually built.

    Both sides are required. Handing only the source is refused rather
    than half-answered: a certificate built from the source's own fields
    records what the file said, which is true and is not evidence that
    anything arrived.
    """
    if not isinstance(source_gltf, dict) or not isinstance(observed, dict):
        raise FidelityRefused(
            "a PBR comparison needs both sides -- the GLB's declarations "
            "AND what Blender observed after import. One side alone is a "
            "transcript, not a comparison.")

    refusals, unmeasured = [], []

    for index, sampler in enumerate(source_gltf.get("samplers") or []):
        value = sampler.get("minFilter")
        if value in DROPPED_MIN_FILTERS:
            unmeasured.append(
                "sampler %d declares minFilter %d (%s), which Blender "
                "4.5.12 collapses at blender/imp/texture.py:214-233 -- the "
                "mipmap information is dropped and nothing downstream "
                "consumes it. Recording the number here would faithfully "
                "state what the source said and is not preservation, so it "
                "is UNMEASURED."
                % (index, value, DROPPED_MIN_FILTERS[value]))
        elif value is not None and value not in SURVIVING_MIN_FILTERS:
            unmeasured.append(
                "sampler %d declares minFilter %r, which is not a value this "
                "module knows; an unknown filter is UNMEASURED rather than "
                "assumed to survive" % (index, value))

    source_materials = list(source_gltf.get("materials") or [])
    observed_materials = {m.get("name"): m
                          for m in (observed.get("materials") or [])}

    for material in source_materials:
        name = material.get("name")
        landed = observed_materials.get(name)
        if landed is None:
            refusals.append(
                "material %r is declared in the GLB and no material of that "
                "name arrived in Blender" % name)
            continue
        pbr = material.get("pbrMetallicRoughness") or {}
        for field, observed_key in (("metallicFactor", "metallic"),
                                    ("roughnessFactor", "roughness"),
                                    ("baseColorFactor", "base_color")):
            if field not in pbr:
                continue
            want, got = pbr[field], landed.get(observed_key)
            if want != got:
                refusals.append(
                    "material %r declares %s %r and Blender built %s %r"
                    % (name, field, want, observed_key, got))
        if "baseColorTexture" in pbr and not landed.get("base_color_texture"):
            refusals.append(
                "material %r declares a baseColorTexture and no image node "
                "reached its Base Color socket" % name)

    source_images = list(source_gltf.get("images") or [])
    observed_images = list(observed.get("images") or [])
    if len(source_images) != len(observed_images):
        refusals.append(
            "the GLB embeds %d image%s and %d arrived in Blender"
            % (len(source_images), "" if len(source_images) == 1 else "s",
               len(observed_images)))

    return {"verified": not refusals and not unmeasured,
            "refusals": refusals, "unmeasured": unmeasured}


# --- the certificate ---------------------------------------------------

def issue_certificate(*, subject, topology, pbr, transform, utc) -> dict:
    """Turn the stage reports into one `af-fidelity-import-certificate/1`.

    THE VERDICT IS THE WEAKEST STAGE, and `UNMEASURED` is not a milder
    `REFUSED`. They are different facts -- one says a check failed, the
    other says no check happened -- and both deny adoption, which is the
    only question that matters here.
    """
    stages = {"topology": topology, "pbr": pbr, "transform": transform}
    present = {name: report for name, report in stages.items()
               if isinstance(report, dict)}
    if not present:
        raise FidelityRefused(
            "no stage was measured, so there is nothing to certify. Issuing "
            "on nothing would produce a document that validates.")

    refusals, unmeasured = [], []
    for name, report in sorted(present.items()):
        if report.get("unmeasured"):
            detail = report.get("unmeasured")
            if detail is True or not isinstance(detail, list):
                detail = [report.get("why") or "%s is unmeasured" % name]
            unmeasured.extend("%s: %s" % (name, row) for row in detail)
        if report.get("verified") is False and not report.get("unmeasured"):
            rows = report.get("refusals") or [report.get("why")
                                              or "%s did not verify" % name]
            refusals.extend("%s: %s" % (name, row) for row in rows)

    if unmeasured:
        verdict = _certificate.UNMEASURED
    elif refusals:
        verdict = _certificate.REFUSED
    else:
        verdict = _certificate.SUPPORTED

    # A SUPPORTED verdict may carry no refusals -- `certificate.py`
    # refuses that combination -- and the unmeasured rows are folded into
    # the refusal list precisely so the document cannot claim both.
    body = {
        "schema": _certificate.CERTIFICATE_SCHEMA,
        "verdict": verdict,
        "refusals": sorted(refusals + unmeasured),
        "scope": dict(SCOPE),
        "subject": dict(subject or {}),
        "measurements": {name: report for name, report in present.items()},
        "utc": utc,
    }
    if not body["subject"]:
        raise FidelityRefused(
            "a certificate names no subject; a verdict about nothing in "
            "particular attaches to whatever the reader happens to hold")
    return sealed.seal(body)
