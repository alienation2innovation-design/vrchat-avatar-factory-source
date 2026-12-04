"""Source identity, and the four ways a derivative can lie about its parent.

THE CLASS OF LIE THIS FILE PREVENTS. A candidate says it came from the
approved master. Four things can be false about that sentence and none
of them is visible in a rendered picture:

  * the SOURCE was not the one named -- a hash was quoted from a record
    rather than measured off the file;
  * the IMPORT lost something -- a GLB reached Blend with a component,
    a UV layer or a material binding missing, and every later stage
    measured the survivor faithfully;
  * the DIGEST answered a different question than the reader thought --
    an inventory hash over names and counts, read as proof that
    coordinates did not move;
  * the DIGEST had no scope beside it at all, so nobody could tell
    which of those two it was.

The fourth is the one this repository has already paid for. The export
fingerprint at `lb_unity/u0_export.py:165` hashes names, counts, UV
layer names and bone names -- "no coordinate, no shape delta and no
bone transform in it" -- and it travelled beside geometry claims. The
repair there was not a better hash; it was `FINGERPRINT_SCOPE` and
`GEOMETRY_SCOPE` written into the artefact next to the number, and an
auditor that FAILS a report carrying a bare digest with no scope. This
module is that discipline, generalised and made the default.

Nothing here reads a path under `builds/`.
"""
from __future__ import annotations

import copy

import pytest

from factory.fidelity import identity as I


def _subject():
    """A small, complete scene in the shape a Blender probe hands over.

    Pure data on purpose: the digests are arithmetic over a description,
    so they can be tested without launching Blender and so there is one
    implementation of each number rather than two.
    """
    return {
        "objects": [
            {
                "name": "Mesh_0",
                "type": "MESH",
                "vertices": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                             [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "polygons": [[0, 1, 2], [0, 1, 3]],
                "uv_layers": ["UVMap"],
                "material_slots": [{"name": "Material_0",
                                    "material": "Material_0"}],
                "vertex_groups": [],
                "shape_keys": [],
                "parent": None,
            },
        ],
        "materials": [{"name": "Material_0",
                       "images": ["Image_0", "Image_1", "Image_2"]}],
    }


# --- the two digests answer different questions ----------------------

def test_a_moved_vertex_changes_the_geometry_digest():
    before, _ = I.geometry_digest(_subject())
    moved = _subject()
    moved["objects"][0]["vertices"][1][0] = 1.5
    after, _ = I.geometry_digest(moved)
    assert before != after


def test_a_renamed_object_does_not_change_the_geometry_digest():
    """Coordinates are the subject; a name is not one of them."""
    before, _ = I.geometry_digest(_subject())
    renamed = _subject()
    renamed["objects"][0]["name"] = "Beeruz_Body"
    after, _ = I.geometry_digest(renamed)
    assert before == after


def test_a_renamed_object_does_change_the_inventory_fingerprint():
    """The complement, so neither digest can be vacuous."""
    before, _ = I.semantic_fingerprint(_subject())
    renamed = _subject()
    renamed["objects"][0]["name"] = "Beeruz_Body"
    after, _ = I.semantic_fingerprint(renamed)
    assert before != after


def test_a_moved_vertex_does_not_change_the_inventory_fingerprint():
    """The other half of the same point, and the reason a fingerprint
    was once read as a geometry proof."""
    before, _ = I.semantic_fingerprint(_subject())
    moved = _subject()
    moved["objects"][0]["vertices"][1][0] = 1.5
    after, _ = I.semantic_fingerprint(moved)
    assert before == after


def test_an_inventory_fingerprint_is_not_a_geometry_digest():
    """They must never be interchangeable, even by accident."""
    inventory, inv_scope = I.semantic_fingerprint(_subject())
    geometry, geo_scope = I.geometry_digest(_subject())
    assert inventory != geometry
    assert inv_scope["name"] != geo_scope["name"]
    assert "coordinate" in " ".join(inv_scope["excludes"]).lower()
    assert "coordinate" in " ".join(geo_scope["covers"]).lower()


def test_a_coordinate_change_below_the_quantum_does_not_move_the_digest():
    """BOUNDARY. Quantised at 1 um, so float noise is not a finding."""
    before, _ = I.geometry_digest(_subject())
    nudged = _subject()
    nudged["objects"][0]["vertices"][1][0] += I.GEOMETRY_QUANTUM_M / 100.0
    after, _ = I.geometry_digest(nudged)
    assert before == after


# --- a digest with no scope beside it --------------------------------

def test_a_digest_with_no_scope_beside_it_is_refused():
    """THE FIXTURE THAT WOULD HAVE FOOLED IT.

    A report carrying a number and no statement of what the number
    covers. Every reader then supplies their own assumption, and one of
    them is wrong.
    """
    report = {"geometry_digest": "abc123"}
    problems = I.audit(report)
    assert problems, "a bare digest was accepted"
    assert any("scope" in p for p in problems)


def test_a_digest_with_its_scope_beside_it_is_accepted():
    """BOUNDARY, or the auditor above could be refusing everything."""
    digest, scope = I.geometry_digest(_subject())
    assert I.audit({"geometry_digest": digest,
                    "geometry_scope": scope}) == []


def test_a_scope_that_claims_no_coverage_is_refused():
    digest, scope = I.geometry_digest(_subject())
    empty = dict(scope, covers=[])
    problems = I.audit({"geometry_digest": digest, "geometry_scope": empty})
    assert any("covers" in p for p in problems)


# --- the source itself -----------------------------------------------

def test_a_wrong_source_hash_refuses_before_anything_is_measured(tmp_path):
    """Order matters. A source that is not the named source is refused
    at the door, not diagnosed after a measurement that was taken
    against the wrong parent."""
    path = tmp_path / "master.blend"
    path.write_bytes(b"not the master")
    with pytest.raises(I.FidelityRefused, match="sha256"):
        I.source_identity(path, expected_sha256="0" * 64)


def test_a_matching_source_hash_is_accepted_and_records_what_it_read(tmp_path):
    """BOUNDARY."""
    path = tmp_path / "master.blend"
    path.write_bytes(b"the master")
    row = I.source_identity(path)
    again = I.source_identity(path, expected_sha256=row["sha256"])
    assert again["sha256"] == row["sha256"]
    assert again["bytes"] == len(b"the master")
    assert again["verified_from_disk"] is True


# --- the importer certificate ----------------------------------------

def test_an_import_certificate_refuses_a_changed_component_count():
    """A GLB that reached Blend with a component missing. Every later
    stage would have measured the survivor perfectly."""
    before = _subject()
    after = copy.deepcopy(before)
    after["objects"] = []
    cert = I.import_certificate(before, after)
    assert cert["refusals"], "a deleted component was accepted"
    assert any("component" in r for r in cert["refusals"])


def test_an_import_certificate_refuses_a_changed_uv_layer_set():
    before = _subject()
    after = copy.deepcopy(before)
    after["objects"][0]["uv_layers"] = []
    cert = I.import_certificate(before, after)
    assert any("uv" in r.lower() for r in cert["refusals"])


def test_an_import_certificate_refuses_a_dropped_material_binding():
    before = _subject()
    after = copy.deepcopy(before)
    after["objects"][0]["material_slots"] = [{"name": "", "material": None}]
    cert = I.import_certificate(before, after)
    assert any("material" in r.lower() for r in cert["refusals"])


def test_a_faithful_import_certificate_is_accepted():
    """BOUNDARY. An import that changed nothing semantic must pass, or
    the three refusals above are indistinguishable from a check that
    refuses every import."""
    before = _subject()
    after = copy.deepcopy(before)
    cert = I.import_certificate(before, after)
    assert cert["refusals"] == []
    assert cert["semantically_preserved"] is True


def test_an_unexplained_coordinate_change_refuses():
    """A1'. THIS TEST USED TO ASSERT THE OPPOSITE, AND IT PASSED.

    Committed in `ae7ec50` as
    `test_an_import_that_only_moved_coordinates_is_still_reported`, it
    moved one vertex to an arbitrary value and asserted
    `semantically_preserved is True`. The reasoning was "an importer may
    legitimately bake a transform" -- true, and it does not follow that
    an UNEXPLAINED coordinate change is legitimate. That is the exact
    failure this module exists to prevent, encoded as a passing test.
    """
    before = _subject()
    after = copy.deepcopy(before)
    after["objects"][0]["vertices"][1][0] = 2.0
    cert = I.import_certificate(before, after)
    assert cert["geometry_changed"] is True
    assert cert["semantically_preserved"] is False
    assert any("no transform was declared" in r for r in cert["refusals"])


def test_a_declared_transform_that_explains_every_point_passes():
    """BOUNDARY, and the whole reason the refusal above is not a wall.

    A real axis conversion moves every vertex and is still preservation.
    It is checked by EQUALITY, not against a tolerance: on the pinned
    importer's default path the conversion is a component permutation and
    a sign flip with zero rounding operations, so the residual is not
    small -- it is zero.
    """
    before = _subject()
    after = copy.deepcopy(before)
    for obj in after["objects"]:
        obj["vertices"] = [[v[0], -v[2], v[1]] for v in obj["vertices"]]
    cert = I.import_certificate(before, after,
                                declared_transform="gltf_y_up_to_z_up")
    assert cert["geometry_changed"] is True
    assert cert["semantically_preserved"] is True
    assert cert["transform_verification"]["verified"] is True
    assert cert["transform_verification"]["checked"] > 0


def test_one_moved_vertex_inside_a_real_transform_is_still_caught():
    """THE FIXTURE THAT WOULD HAVE FOOLED A SAMPLED CHECK.

    Every vertex is genuinely converted, and then ONE is nudged. A check
    that sampled would pass this at roughly the rate it passes an intact
    mesh, and the single moved vertex is the entire defect.
    """
    before = _subject()
    after = copy.deepcopy(before)
    for obj in after["objects"]:
        obj["vertices"] = [[v[0], -v[2], v[1]] for v in obj["vertices"]]
    after["objects"][0]["vertices"][1][0] += 0.001
    cert = I.import_certificate(before, after,
                                declared_transform="gltf_y_up_to_z_up")
    assert cert["semantically_preserved"] is False
    assert cert["transform_verification"]["verified"] is False
    assert len(cert["transform_verification"]["unexplained"]) == 1


@pytest.mark.parametrize("transform", ["unit_scale", "skinned", "draco"])
def test_a_transform_whose_arithmetic_is_not_derivable_is_unmeasured(
        transform):
    """Named individually, from the pinned importer's own source.

    A unit scale other than 1.0 multiplies in float32 through a numpy
    ufunc whose loop selection the importer does not pin; a skinned bake
    goes through mathutils matrices of unstated precision and an
    np.matmul of unstated accumulation order; Draco decodes inside a
    DLL. None of the three can be verified here, so none of them passes
    here.
    """
    before = _subject()
    after = copy.deepcopy(before)
    after["objects"][0]["vertices"][1][0] = 2.0
    cert = I.import_certificate(before, after, declared_transform=transform)
    assert cert["semantically_preserved"] is False
    assert cert["transform_verification"]["unmeasured"] is True
    assert any("UNMEASURED" in r for r in cert["refusals"])


def test_an_invented_transform_is_refused_rather_than_assumed_exact():
    before = _subject()
    after = copy.deepcopy(before)
    after["objects"][0]["vertices"][1][0] = 2.0
    cert = I.import_certificate(before, after,
                                declared_transform="whatever_blender_did")
    assert cert["semantically_preserved"] is False
    assert "not a declared transform" in cert["transform_verification"]["why"]


def test_an_empty_comparison_set_is_not_agreement():
    """A preservation probe in this repository once compared a hand
    against ZERO source vertices and reported 0.000000 mm -- a BETTER
    number than the run that measured it, clearing its 0.05 mm gate with
    room to spare."""
    report = I.explained_by_transform(
        {"objects": [{"name": "empty", "vertices": []}]},
        {"objects": [{"name": "empty", "vertices": []}]},
        "gltf_y_up_to_z_up")
    assert report["verified"] is False
    assert report["checked"] == 0
    assert "not agreement" in report["why"]


def test_an_unchanged_import_needs_no_declared_transform():
    """BOUNDARY. The common case must not have become harder."""
    before = _subject()
    cert = I.import_certificate(before, copy.deepcopy(before))
    assert cert["refusals"] == []
    assert cert["geometry_changed"] is False
    assert cert["semantically_preserved"] is True
