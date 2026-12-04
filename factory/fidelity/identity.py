"""Which parent a candidate actually came from, and what its digest means.

TWO DIGESTS, NEVER ONE, AND EACH CARRIES ITS SCOPE.

The export fingerprint at `blender_scripts/authoring/lb_unity/u0_export.py:165`
hashes names, counts, UV layer names and bone names, and its own scope object
says so in as many words: *"no coordinate, no shape delta and no bone transform
in it."* It is a perfectly good answer to "is this the same INVENTORY?" and no
answer at all to "did the geometry move?" -- and it travelled beside geometry
claims until somebody read the scope.

The repair there was not a better hash. It was `FINGERPRINT_SCOPE` and
`GEOMETRY_SCOPE` written into the artefact NEXT TO the number, plus an auditor
that fails a report carrying a bare digest with no scope. This module
generalises that discipline and makes it the default: every digest returned
here comes back paired with the scope that says what it covers, what it
excludes, and what it therefore cannot be used to prove.

A DIGEST IS NOT AN IDENTITY TEST BY ITSELF. `geometry_digest` is quantised at
one micrometre, so float noise is not a finding; that also means it cannot
resolve a change smaller than the quantum, and the scope says so rather than
leaving a reader to assume.

THE IMPORT IS A STAGE LIKE ANY OTHER. A GLB reaching Blend with a component,
a UV layer or a material binding missing is a loss that every later stage will
faithfully measure on the survivor. `import_certificate` compares the two sides
of that boundary and returns every reason at once -- there is deliberately no
severity field and no warning tier, in the house style of
`factory/connector/canonical.py` and `factory/attach/contract.py`.

Pure: stdlib and `numpy` only. No `bpy`. A Blender probe hands this module a
plain description of a scene, so there is one implementation of each number
rather than two.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

#: Coordinates are quantised to this before hashing, in metres. Matches
#: `u0_export.py:151`. Float noise below it is not a finding; a real
#: change below it is not resolvable, and GEOMETRY_SCOPE says so.
GEOMETRY_QUANTUM_M = 1e-6

#: How many decimal places that quantum implies.
_PLACES = 6


class FidelityRefused(Exception):
    """A fact that cannot be established. Never downgraded to a warning."""


FINGERPRINT_SCOPE = {
    "name": "af-fidelity-inventory/1",
    "covers": [
        "object names and types",
        "component counts (objects, vertices, polygons)",
        "UV layer names",
        "material slot names and the material bound to each",
        "vertex group names",
        "shape key names",
        "parent hierarchy",
        "material names and the images they bind",
    ],
    "excludes": [
        "vertex coordinates",
        "polygon index structure",
        "shape key deltas",
        "bone transforms",
        "UV coordinates",
        "weights",
        "normals",
    ],
    "warning": (
        "This answers 'is this the same INVENTORY?'. It is not a geometry "
        "proof and may never be cited as one: every vertex can move without "
        "moving this number."
    ),
}

GEOMETRY_SCOPE = {
    "name": "af-fidelity-geometry/1",
    "covers": [
        "vertex coordinates, quantised to %g m" % GEOMETRY_QUANTUM_M,
        "polygon index structure",
    ],
    "excludes": [
        "object names",
        "material names",
        "UV layer names",
        "object ordering",
    ],
    "warning": (
        "Quantised at %g m: a change smaller than that is not resolvable "
        "here, and this number cannot be used to argue one did not happen."
        % GEOMETRY_QUANTUM_M
    ),
}


def _digest(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False).encode("utf-8")).hexdigest()


def _quantise(value) -> float:
    """Round to the quantum, and normalise -0.0 to 0.0.

    Without the normalisation two coordinates that are numerically equal
    hash differently, which would make the digest report a change nobody
    made.
    """
    out = round(float(value) / GEOMETRY_QUANTUM_M) * GEOMETRY_QUANTUM_M
    return round(out, _PLACES) + 0.0


def sha256_file(path) -> str:
    """Streaming, because a master is 200 MB and a 19 GB tree is nearby."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_identity(path, expected_sha256: str | None = None) -> dict:
    """What this file actually is, measured, before anything is derived.

    REFUSES AT THE DOOR. A hash quoted from a record is a record; this
    reads the bytes. When `expected_sha256` is given and disagrees, the
    refusal happens here rather than after a measurement that was taken
    against the wrong parent -- because such a measurement is not wrong
    in a way anyone can see afterwards.
    """
    path = Path(path)
    if not path.is_file():
        raise FidelityRefused("source %s does not exist; there is nothing to "
                              "measure and nothing to compare against" % path)
    actual = sha256_file(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise FidelityRefused(
            "source sha256 %s does not match the expected %s for %s. This is "
            "refused before any measurement, because a deviation measured "
            "against the wrong parent looks exactly like a faithful one."
            % (actual, expected_sha256, path))
    return {
        "path": path.as_posix(),
        "sha256": actual,
        "bytes": path.stat().st_size,
        "verified_from_disk": True,
    }


def _objects(subject) -> list:
    return list(subject.get("objects") or [])


def semantic_fingerprint(subject) -> tuple:
    """Inventory identity. Returns `(digest, FINGERPRINT_SCOPE)`."""
    rows = []
    for obj in _objects(subject):
        rows.append({
            "name": obj.get("name"),
            "type": obj.get("type"),
            "vertices": len(obj.get("vertices") or []),
            "polygons": len(obj.get("polygons") or []),
            "uv_layers": list(obj.get("uv_layers") or []),
            "material_slots": [
                {"name": s.get("name"), "material": s.get("material")}
                for s in (obj.get("material_slots") or [])],
            "vertex_groups": sorted(obj.get("vertex_groups") or []),
            "shape_keys": list(obj.get("shape_keys") or []),
            "parent": obj.get("parent"),
        })
    payload = {
        "objects": sorted(rows, key=lambda r: (str(r["name"]), r["vertices"])),
        "materials": sorted(
            ({"name": m.get("name"), "images": sorted(m.get("images") or [])}
             for m in (subject.get("materials") or [])),
            key=lambda m: str(m["name"])),
    }
    return _digest(payload), dict(FINGERPRINT_SCOPE)


def geometry_digest(subject) -> tuple:
    """Coordinate identity. Returns `(digest, GEOMETRY_SCOPE)`.

    NAME-BLIND AND ORDER-BLIND BY CONSTRUCTION. Each object's geometry is
    digested on its own and the digests are then sorted, so renaming an
    object or reordering the scene cannot move this number -- which is
    what makes it a genuine complement to the inventory fingerprint
    rather than a second version of it.
    """
    per_object = []
    for obj in _objects(subject):
        verts = [[_quantise(c) for c in v]
                 for v in (obj.get("vertices") or [])]
        faces = [list(map(int, f)) for f in (obj.get("polygons") or [])]
        per_object.append(_digest({"vertices": verts, "polygons": faces}))
    return _digest(sorted(per_object)), dict(GEOMETRY_SCOPE)


def audit(report) -> list:
    """Every reason this report's digests cannot be read, at once.

    A bare digest is a number whose meaning each reader supplies for
    themselves, and one of them is wrong. Modelled on the auditor at
    `u0_export.py:209-236`, which refuses the same thing.
    """
    out = []
    if not isinstance(report, dict):
        return ["the report is not an object"]
    for key, value in sorted(report.items()):
        if not (key.endswith("_digest") or "fingerprint" in key):
            continue
        if value in (None, ""):
            out.append("%s is empty: an unmeasured digest is not a digest"
                       % key)
            continue
        scope_key = key.replace("_digest", "_scope")
        if "fingerprint" in key and scope_key == key:
            scope_key = key + "_scope"
        scope = report.get(scope_key)
        if scope is None:
            out.append(
                "%s has no scope beside it (%s): a digest with no statement "
                "of what it covers is a number nobody can read, and every "
                "reader supplies a different assumption"
                % (key, scope_key))
            continue
        if not isinstance(scope, dict):
            out.append("%s is not an object" % scope_key)
            continue
        if not scope.get("covers"):
            out.append("%s covers nothing: a scope that claims no coverage "
                       "cannot justify the digest beside it" % scope_key)
        if "excludes" not in scope:
            out.append("%s does not say what it EXCLUDES, which is the half "
                       "a reader gets wrong" % scope_key)
    return out


#: The ONLY coordinate changes an import may make and still be called
#: preservation. Each one is EXACT -- a component permutation and a sign
#: flip, no arithmetic -- which is why it can be verified by equality
#: rather than against a tolerance somebody chose.
#:
#: Derived from the pinned Blender 4.5.12 glTF importer rather than
#: assumed: `blender/imp/blender_gltf.py:84-91` swaps columns 1 and 2 in
#: place and negates the new column 1, and skips the unit multiply
#: entirely when `scene.unit_settings.scale_length == 1.0`. On that path
#: the importer performs ZERO rounding operations on a float32 POSITION,
#: so the residual is not "small". It is zero.
DECLARED_TRANSFORMS = {
    "identity": lambda v: (v[0], v[1], v[2]),
    "gltf_y_up_to_z_up": lambda v: (v[0], -v[2], v[1]),
}

#: Named so a refusal can say WHY a transform it was handed is not
#: verifiable here, instead of just declining it.
UNVERIFIABLE_TRANSFORMS = {
    "unit_scale": (
        "a unit scale other than 1.0 multiplies in float32, and which "
        "numpy ufunc loop performs that multiply is not pinned by the "
        "importer source -- 'round the scalar to float32 then multiply' "
        "and 'multiply in float64 then round' differ by up to one ulp"),
    "skinned": (
        "a skinned mesh is baked into bind pose through mathutils "
        "matrices whose element precision is not stated anywhere in the "
        "addon, and through an np.matmul whose accumulation order is not "
        "determined by the source"),
    "draco": (
        "Draco decoding happens inside extern_draco.dll and its "
        "dequantisation is opaque"),
}


def explained_by_transform(before, after, transform) -> dict:
    """Is EVERY destination coordinate the declared transform of its source?

    ALL POINTS, NOT A SAMPLE. A sampled check passes on a mesh with one
    moved vertex roughly as often as it does on an intact one, and the
    single moved vertex is exactly the defect this exists to catch.

    Returns a report; it does not raise, so a caller can put the count of
    unexplained points into a refusal rather than only the first.
    """
    if transform in UNVERIFIABLE_TRANSFORMS:
        return {"verified": False, "transform": transform,
                "unmeasured": True,
                "why": UNVERIFIABLE_TRANSFORMS[transform],
                "unexplained": None, "checked": None}
    apply = DECLARED_TRANSFORMS.get(transform)
    if apply is None:
        return {"verified": False, "transform": transform, "unmeasured": True,
                "why": ("%r is not a declared transform. Known and exactly "
                        "verifiable: %s. Known and NOT verifiable here: %s."
                        % (transform, ", ".join(sorted(DECLARED_TRANSFORMS)),
                           ", ".join(sorted(UNVERIFIABLE_TRANSFORMS)))),
                "unexplained": None, "checked": None}

    unexplained, checked = [], 0
    for obj_before, obj_after in zip(_objects(before), _objects(after)):
        source = obj_before.get("vertices") or []
        landed = obj_after.get("vertices") or []
        if len(source) != len(landed):
            return {"verified": False, "transform": transform,
                    "unmeasured": False,
                    "why": ("vertex count changed (%d -> %d), so there is no "
                            "correspondence to verify a transform against"
                            % (len(source), len(landed))),
                    "unexplained": None, "checked": checked}
        for index, (src, dst) in enumerate(zip(source, landed)):
            checked += 1
            want = apply(tuple(float(c) for c in src))
            got = tuple(float(c) for c in dst)
            # EXACT. The declared transforms are permutations and sign
            # flips, which are bit-exact in IEEE-754, so any difference
            # at all is a difference somebody made.
            if want != got:
                unexplained.append({"object": obj_before.get("name"),
                                    "vertex": index,
                                    "expected": list(want),
                                    "found": list(got)})
                if len(unexplained) >= 8:
                    break
        if len(unexplained) >= 8:
            break

    if checked == 0:
        # A VACUOUS PASS IS NOT A PASS. A preservation probe in this
        # repository once compared a hand against ZERO source vertices
        # and reported 0.000000 mm -- a BETTER number than the run that
        # measured it, clearing its tolerance with room to spare.
        return {"verified": False, "transform": transform, "unmeasured": True,
                "why": ("no vertices were compared, so nothing was verified. "
                        "An empty comparison set is not agreement."),
                "unexplained": None, "checked": 0}

    return {"verified": not unexplained, "transform": transform,
            "unmeasured": False, "checked": checked,
            "unexplained": unexplained,
            "why": ("every one of %d vertices is the exact %s of its source"
                    % (checked, transform)) if not unexplained else
                   ("%d vertex position%s cannot be explained by %s"
                    % (len(unexplained), "" if len(unexplained) == 1 else "s",
                       transform))}


def import_certificate(before, after, declared_transform=None) -> dict:
    """Did the import preserve what it was supposed to preserve?

    A1' -- THIS FUNCTION SHIPPED WITH THE HOLE IT EXISTS TO CLOSE.
    Committed in `ae7ec50`, it REPORTED a geometry change and passed it:
    `semantically_preserved` stayed True while every vertex was free to
    move. Its own test moved one vertex to an arbitrary value and
    asserted exactly that. The reasoning was "an importer may
    legitimately bake a transform", which is true -- and it does not
    follow that an UNEXPLAINED coordinate change is legitimate.

    The repair is not a tolerance. A coordinate change passes only when a
    DECLARED transform explains EVERY point, checked by equality, because
    the transforms an import may legitimately apply on the pinned
    importer's default path are exact: a component permutation and a
    sign flip, with zero rounding operations. A transform whose
    arithmetic is not derivable from the importer source -- a unit scale
    other than 1.0, a skinned bake, Draco -- is `UNMEASURED` and refuses
    rather than being verified against a number somebody picked.

    With no declared transform, a geometry change is a REFUSAL. Silence
    was the defect.
    """
    refusals = []
    before_objs = _objects(before)
    after_objs = _objects(after)

    if len(before_objs) != len(after_objs):
        refusals.append(
            "component count changed across the import: %d before, %d after. "
            "Every later stage would measure the survivor faithfully."
            % (len(before_objs), len(after_objs)))

    by_name = {o.get("name"): o for o in after_objs}
    for obj in before_objs:
        name = obj.get("name")
        landed = by_name.get(name)
        if landed is None:
            if len(before_objs) == len(after_objs):
                refusals.append("component %r is absent after the import"
                                % name)
            continue
        want_uv = list(obj.get("uv_layers") or [])
        got_uv = list(landed.get("uv_layers") or [])
        if want_uv != got_uv:
            refusals.append(
                "UV layer set changed on %r: %r before, %r after" %
                (name, want_uv, got_uv))
        want_mat = [s.get("material") for s in (obj.get("material_slots") or [])]
        got_mat = [s.get("material")
                   for s in (landed.get("material_slots") or [])]
        if want_mat != got_mat:
            refusals.append(
                "material binding changed on %r: %r before, %r after" %
                (name, want_mat, got_mat))

    before_geo, _ = geometry_digest(before)
    after_geo, _ = geometry_digest(after)
    before_inv, _ = semantic_fingerprint(before)
    after_inv, _ = semantic_fingerprint(after)

    geometry_changed = before_geo != after_geo
    transform_report = None
    if geometry_changed:
        if declared_transform is None:
            refusals.append(
                "the geometry changed across the import and no transform was "
                "declared to explain it. An unexplained coordinate change is "
                "not preservation, and reporting it while passing is how "
                "this certificate shipped with the hole it exists to close.")
        else:
            transform_report = explained_by_transform(before, after,
                                                      declared_transform)
            if transform_report["unmeasured"]:
                refusals.append(
                    "the declared transform %r cannot be verified here, so "
                    "the geometry change is UNMEASURED: %s"
                    % (declared_transform, transform_report["why"]))
            elif not transform_report["verified"]:
                refusals.append(
                    "the geometry changed in a way the declared transform %r "
                    "does not explain: %s. First unexplained: %r"
                    % (declared_transform, transform_report["why"],
                       (transform_report["unexplained"] or [None])[0]))
    elif declared_transform not in (None, "identity"):
        # Not a refusal, and worth saying: a declared transform that
        # moved nothing means either the transform was not applied or it
        # was the identity, and the difference matters to the next stage.
        transform_report = {"verified": True, "transform": declared_transform,
                            "unmeasured": False, "checked": 0,
                            "unexplained": [],
                            "why": ("the geometry digest did not move, so "
                                    "the declared transform %r either was "
                                    "not applied or is the identity on this "
                                    "geometry" % declared_transform)}

    return {
        "schema": "af-fidelity-import-certificate/1",
        "refusals": refusals,
        "semantically_preserved": not refusals,
        "geometry_changed": geometry_changed,
        "declared_transform": declared_transform,
        "transform_verification": transform_report,
        "inventory_changed": before_inv != after_inv,
        "before": {"geometry_digest": before_geo,
                   "geometry_scope": dict(GEOMETRY_SCOPE),
                   "inventory_fingerprint": before_inv,
                   "inventory_fingerprint_scope": dict(FINGERPRINT_SCOPE)},
        "after": {"geometry_digest": after_geo,
                  "geometry_scope": dict(GEOMETRY_SCOPE),
                  "inventory_fingerprint": after_inv,
                  "inventory_fingerprint_scope": dict(FINGERPRINT_SCOPE)},
        "what_geometry_changed_does_not_mean": (
            "It is not enough that an importer MAY legitimately bake a "
            "transform. A coordinate change passes here only when a declared "
            "transform explains EVERY point exactly; an unexplained one is a "
            "refusal, and a transform whose arithmetic is not derivable from "
            "the importer source is UNMEASURED and also refuses."),
    }
