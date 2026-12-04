"""What survived the import, checked on both sides of the boundary.

THREE THINGS THIS FILE PINS, AND ONE CONSEQUENCE IT REFUSES TO ENGINEER
AROUND.

TOPOLOGY. A glTF importer legitimately RENUMBERS vertices and legitimately
DUPLICATES them -- a vertex on a UV seam becomes several, one per distinct
attribute combination. Both are fine. What is not fine, and looks
identical in every count-based check, is MERGING: two distinct source
indices that happen to sit at the same coordinate arriving as one
destination vertex. Counts still look plausible, the mesh still renders,
and a seam that was open is now welded. So the correspondence is checked
as a mapping: every destination vertex maps to exactly one source index,
the duplicates of a source vertex exactly partition its corner
incidences, and face-corner cycles map bijectively with winding preserved.

PBR, ON BOTH SIDES. Not a list of fields copied out of the source. The
certificate compares what the GLB DECLARES against what Blender actually
built -- nodes, materials, images -- because the interesting failures are
precisely the ones where the two disagree.

`minFilter = 9987`, AND THE CONSEQUENCE. Blender 4.5.12 collapses
LINEAR_MIPMAP_LINEAR to LINEAR at `blender/imp/texture.py:214-233`; the
mipmap information is dropped. Copying `9987` into a certificate field
would record that the source said it, which is TRUE and is not
preservation. It is `UNMEASURED` and it refuses.

The consequence is stated rather than worked around: the accepted hand
GLB uses `minFilter: 9987` on all three of its samplers, so it has NO
accepting certificate path in Tranche 1. That is the correct answer and
the one that would be most tempting to soften.

Nothing here requires Blender, and nothing reads a path under `builds/`
except one optional check that skips when the artefact is absent.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.fidelity import certificate as CERT
from factory.fidelity import glbcert as G
from factory.fidelity.identity import FidelityRefused

REPO = Path(__file__).resolve().parents[3]
UTC = "2026-09-10T00:00:00Z"


# --- a tiny quad, and the ways an import can render it ----------------

def _source():
    """Two triangles sharing an edge. Four vertices, six corners."""
    return {
        "vertices": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                     [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        "faces": [[0, 1, 2], [0, 2, 3]],
    }


def _destination(vertex_source_index, faces, vertices=None):
    return {
        "vertices": vertices or [[0.0, 0.0, 0.0]] * len(vertex_source_index),
        "faces": faces,
        "vertex_source_index": vertex_source_index,
    }


# --- topology: the accepted cases -------------------------------------

def test_an_identical_import_corresponds():
    """BOUNDARY. Without it, a checker that refused everything would pass
    every negative case below."""
    report = G.topology_correspondence(
        _source(), _destination([0, 1, 2, 3], [[0, 1, 2], [0, 2, 3]]))
    assert report["verified"] is True
    assert report["duplicated_vertices"] == 0


def test_renumbering_alone_corresponds():
    """The importer is free to reorder. Nothing about identity depends on
    a vertex keeping its index."""
    report = G.topology_correspondence(
        _source(), _destination([3, 2, 1, 0], [[3, 2, 1], [3, 1, 0]]))
    assert report["verified"] is True


def test_seam_duplication_corresponds_when_it_partitions_the_corners():
    """A UV seam splits vertex 0 into two, and each copy takes one of its
    two corner incidences. That is a partition, and it is preservation."""
    report = G.topology_correspondence(
        _source(),
        _destination([0, 1, 2, 3, 0], [[0, 1, 2], [4, 2, 3]]))
    assert report["verified"] is True
    assert report["duplicated_vertices"] == 1


# --- topology: the refusals -------------------------------------------

def test_distinct_coincident_source_indices_are_never_merged():
    """THE FIXTURE THAT WOULD HAVE FOOLED IT, and the reason this is a
    mapping check rather than a count check.

    Two source vertices sit at exactly the same coordinate -- an open
    seam, which is a real and deliberate thing for a mesh to have -- and
    the import brings them back as ONE. Every count still looks
    plausible. The seam is now welded and nothing else would notice.
    """
    source = _source()
    source["vertices"][3] = [0.0, 0.0, 0.0]      # coincident with vertex 0
    report = G.topology_correspondence(
        source, _destination([0, 1, 2], [[0, 1, 2], [0, 2, 0]]))
    assert report["verified"] is False
    assert "merged" in report["why"]


def test_a_destination_vertex_mapping_to_two_sources_refuses():
    with pytest.raises(FidelityRefused, match="exactly one source"):
        G.topology_correspondence(
            _source(),
            {"vertices": [[0.0, 0.0, 0.0]] * 4,
             "faces": [[0, 1, 2], [0, 2, 3]],
             "vertex_source_index": [[0, 1], 1, 2, 3]})


def test_a_destination_vertex_mapping_to_no_source_refuses():
    with pytest.raises(FidelityRefused, match="no source"):
        G.topology_correspondence(
            _source(),
            _destination([0, 1, 2, None], [[0, 1, 2], [0, 2, 3]]))


def test_a_source_vertex_that_vanished_refuses():
    """An ISOLATED source vertex, silently dropped.

    This is the only shape "vanished" can take while the face count
    holds: a vertex that occupied corners cannot disappear without its
    faces going too, and that is caught earlier and by name. An isolated
    vertex leaves no hole a count would notice -- which is exactly why it
    needs its own check rather than being assumed away as harmless.
    """
    source = _source()
    source["vertices"].append([2.0, 2.0, 2.0])   # in no face at all
    report = G.topology_correspondence(
        source, _destination([0, 1, 2, 3], [[0, 1, 2], [0, 2, 3]]))
    assert report["verified"] is False
    assert "absent after the import" in report["why"]


def test_dropping_a_face_is_caught_before_the_vertex_bookkeeping():
    """The earlier, blunter check, recorded so the next reader knows
    which one fires. Both are correct; only one of them is first."""
    report = G.topology_correspondence(
        _source(), _destination([0, 1, 2], [[0, 1, 2]]))
    assert report["verified"] is False
    assert "face count changed" in report["why"]


def test_a_duplicate_that_holds_no_corner_refuses():
    """Vertex 0 is duplicated and the copy takes NOTHING.

    The face count is right, every corner of source vertex 0 is still
    occupied, and the total tallies -- so a count-based check passes.
    What arrived is an extra vertex belonging to nothing, which is not a
    duplication; a UV-seam split gives each copy a share.
    """
    report = G.topology_correspondence(
        _source(),
        _destination([0, 1, 2, 3, 0], [[0, 1, 2], [0, 2, 3]]))
    assert report["verified"] is False
    assert "partition" in report["why"]


def test_a_duplicate_that_takes_more_corners_than_existed_refuses():
    """The other direction: the copies together touch a face the source
    vertex never touched."""
    report = G.topology_correspondence(
        _source(),
        _destination([0, 1, 2, 3, 0], [[0, 1, 2], [4, 2, 3], [4, 0, 1]]))
    assert report["verified"] is False


def test_a_reversed_winding_refuses():
    """A face-corner cycle that maps bijectively and BACKWARDS is a
    normal pointing the other way, and no count sees it."""
    report = G.topology_correspondence(
        _source(), _destination([0, 1, 2, 3], [[2, 1, 0], [0, 2, 3]]))
    assert report["verified"] is False
    assert "winding" in report["why"]


def test_a_rotated_face_cycle_is_accepted():
    """BOUNDARY for the winding check. [0,1,2] and [1,2,0] are the same
    cycle with the same winding; refusing that would fail every importer
    that normalises where a face starts."""
    report = G.topology_correspondence(
        _source(), _destination([0, 1, 2, 3], [[1, 2, 0], [2, 3, 0]]))
    assert report["verified"] is True


def test_a_changed_face_count_refuses():
    report = G.topology_correspondence(
        _source(), _destination([0, 1, 2, 3], [[0, 1, 2]]))
    assert report["verified"] is False
    assert "face" in report["why"]


def test_an_empty_destination_is_not_a_pass():
    """An empty comparison set is not agreement -- the same rule that a
    preservation probe in this repository broke by comparing a hand
    against zero source vertices and reporting 0.000000 mm."""
    with pytest.raises(FidelityRefused, match="nothing to compare"):
        G.topology_correspondence(_source(), _destination([], []))


# --- PBR, measured on both sides --------------------------------------

def _gltf(**over):
    doc = {
        "materials": [{
            "name": "hand",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.5,
                "baseColorTexture": {"index": 0},
            },
        }],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9729,
                      "wrapS": 10497, "wrapT": 10497}],
        "images": [{"mimeType": "image/jpeg", "bufferView": 0}],
    }
    doc.update(over)
    return doc


def _observed(**over):
    doc = {
        "materials": [{
            "name": "hand",
            "base_color": [1.0, 1.0, 1.0, 1.0],
            "metallic": 0.0,
            "roughness": 0.5,
            "base_color_texture": {"interpolation": "Linear",
                                   "colorspace": "sRGB"},
        }],
        "images": [{"mimeType": "image/jpeg"}],
    }
    doc.update(over)
    return doc


def test_a_matching_surface_is_measured_on_both_sides():
    """BOUNDARY."""
    report = G.pbr_comparison(_gltf(), _observed())
    assert report["verified"] is True
    assert report["unmeasured"] == []


def test_a_metallic_factor_that_did_not_arrive_is_a_refusal():
    report = G.pbr_comparison(_gltf(), _observed(materials=[
        dict(_observed()["materials"][0], metallic=1.0)]))
    assert report["verified"] is False
    assert any("metallic" in row for row in report["refusals"])


def test_a_material_that_did_not_arrive_at_all_is_a_refusal():
    report = G.pbr_comparison(_gltf(), _observed(materials=[]))
    assert report["verified"] is False
    assert any("material" in row for row in report["refusals"])


def test_a_source_field_list_alone_is_not_a_comparison():
    """Handing only one side is refused rather than half-answered: a
    certificate built from the SOURCE's fields records what the file
    said, which is true, and is not evidence that anything arrived."""
    with pytest.raises(FidelityRefused, match="both sides"):
        G.pbr_comparison(_gltf(), None)


def test_an_image_that_did_not_arrive_is_a_refusal():
    report = G.pbr_comparison(_gltf(), _observed(images=[]))
    assert report["verified"] is False
    assert any("image" in row for row in report["refusals"])


# --- minFilter 9987, and the consequence ------------------------------

def test_minfilter_9987_is_unmeasured_and_refuses():
    report = G.pbr_comparison(
        _gltf(samplers=[{"magFilter": 9729, "minFilter": 9987}]), _observed())
    assert report["verified"] is False
    assert report["unmeasured"], "a dropped field must be UNMEASURED"
    assert any("9987" in row for row in report["unmeasured"])


@pytest.mark.parametrize("value,name", [
    (9984, "NEAREST_MIPMAP_NEAREST"),
    (9985, "LINEAR_MIPMAP_NEAREST"),
    (9986, "NEAREST_MIPMAP_LINEAR"),
    (9987, "LINEAR_MIPMAP_LINEAR"),
])
def test_every_mipmap_minfilter_is_unmeasured(value, name):
    """All four collapse in `blender/imp/texture.py:214-233`. Pinning only
    the one the hand GLB happens to use would leave the other three to be
    discovered by whoever ships them."""
    report = G.pbr_comparison(
        _gltf(samplers=[{"magFilter": 9729, "minFilter": value}]),
        _observed())
    rows = [row for row in report["unmeasured"] if str(value) in row]
    assert rows, name
    # NAMED, not merely flagged. Falling through to the generic "unknown
    # filter" branch would also produce an UNMEASURED row and would be
    # fail-closed -- but it would mean this module had stopped knowing
    # WHY the value does not survive, and the refusal would stop saying
    # so. A mutation removing the DROPPED_MIN_FILTERS branch entirely was
    # caught only by a message assertion until this line existed.
    assert name in rows[0], (
        "%d is flagged but not identified as %s; the refusal has to say "
        "that Blender COLLAPSES it, not merely that nobody recognised it"
        % (value, name))
    assert "collapses" in rows[0]


@pytest.mark.parametrize("value", [9728, 9729])
def test_a_non_mipmap_minfilter_is_measurable(value):
    """BOUNDARY. NEAREST and LINEAR survive the import, so they are
    ordinary comparisons and must not be swept into UNMEASURED."""
    report = G.pbr_comparison(
        _gltf(samplers=[{"magFilter": value, "minFilter": value}]),
        _observed(materials=[dict(
            _observed()["materials"][0],
            base_color_texture={"interpolation":
                                "Closest" if value == 9728 else "Linear",
                                "colorspace": "sRGB"})]))
    assert report["unmeasured"] == []


def test_copying_a_dropped_field_into_a_record_is_not_preservation():
    """THE PRINCIPLE, as its own test.

    A certificate that carried `source_min_filter: 9987` would be
    entirely truthful -- the source really does say that -- and would
    record nothing about whether the value survived. Retaining a
    representation of a dropped value is not preserving it, and the
    difference is the whole subject.
    """
    report = G.pbr_comparison(
        _gltf(samplers=[{"magFilter": 9729, "minFilter": 9987}]), _observed())
    assert "source_min_filter" not in json.dumps(report)
    assert any("not preservation" in row for row in report["unmeasured"])


# --- the consequence, stated ------------------------------------------

def test_the_real_hand_glb_has_no_accepting_path_today():
    """NAMED, NOT HIDDEN.

    The accepted hand GLB declares `minFilter: 9987` on all three of its
    samplers. Blender drops the mipmap information, so the field is
    UNMEASURED, so the certificate cannot reach SUPPORTED, so the artefact
    cannot be adopted in Tranche 1. That is the correct answer and it is
    the one that would be most tempting to soften.
    """
    surface = {"materials": [], "textures": [],
               "samplers": [{"minFilter": 9987, "magFilter": 9729}] * 3,
               "images": [{"mimeType": "image/jpeg"}] * 3}
    report = G.pbr_comparison(surface, {"materials": [], "images":
                                        [{"mimeType": "image/jpeg"}] * 3})
    assert report["verified"] is False
    assert len(report["unmeasured"]) >= 1

    cert = G.issue_certificate(
        subject={"source_sha256": "a" * 64}, topology=None, pbr=report,
        transform=None, utc=UTC)
    assert cert["verdict"] != CERT.SUPPORTED
    assert CERT.supports_adoption(cert) is False


def test_an_uncalculable_transform_stage_is_unmeasured():
    for stage in ("unit_scale", "skinned", "draco"):
        cert = G.issue_certificate(
            subject={"source_sha256": "a" * 64},
            topology={"verified": True, "why": "ok"},
            pbr={"verified": True, "refusals": [], "unmeasured": []},
            transform={"verified": False, "unmeasured": True,
                       "transform": stage, "why": "not derivable"},
            utc=UTC)
        assert cert["verdict"] == CERT.UNMEASURED, stage
        assert CERT.supports_adoption(cert) is False


# --- the certificate it issues ----------------------------------------

def test_a_fully_verified_import_issues_a_supporting_certificate():
    """BOUNDARY. Without it the issuer could return UNMEASURED always."""
    cert = G.issue_certificate(
        subject={"source_sha256": "a" * 64},
        topology={"verified": True, "why": "every corner corresponds"},
        pbr={"verified": True, "refusals": [], "unmeasured": []},
        transform={"verified": True, "unmeasured": False,
                   "transform": "gltf_y_up_to_z_up", "why": "exact"},
        utc=UTC)
    assert cert["verdict"] == CERT.SUPPORTED
    assert cert["refusals"] == []
    assert CERT.validate_certificate(cert) is cert
    assert CERT.supports_adoption(cert) is True


def test_a_refused_stage_produces_refusals_and_never_supports():
    cert = G.issue_certificate(
        subject={"source_sha256": "a" * 64},
        topology={"verified": False, "why": "two source indices were merged"},
        pbr={"verified": True, "refusals": [], "unmeasured": []},
        transform={"verified": True, "unmeasured": False,
                   "transform": "identity", "why": "exact"},
        utc=UTC)
    assert cert["verdict"] == CERT.REFUSED
    assert cert["refusals"]
    assert CERT.supports_adoption(cert) is False


def test_unmeasured_outranks_refused_is_false_and_both_deny_adoption():
    """Neither ordering matters for the only question that counts."""
    for topology in ({"verified": False, "why": "merged"},
                     {"verified": True, "why": "ok"}):
        cert = G.issue_certificate(
            subject={"source_sha256": "a" * 64}, topology=topology,
            pbr={"verified": False, "refusals": [],
                 "unmeasured": ["minFilter 9987 is dropped"]},
            transform={"verified": True, "unmeasured": False,
                       "transform": "identity", "why": "exact"},
            utc=UTC)
        assert CERT.supports_adoption(cert) is False


def test_a_certificate_with_no_measured_stage_at_all_refuses_to_issue():
    """Issuing on nothing would produce a document that validates."""
    with pytest.raises(FidelityRefused, match="no stage"):
        G.issue_certificate(subject={"source_sha256": "a" * 64},
                            topology=None, pbr=None, transform=None, utc=UTC)


def test_the_issued_certificate_states_what_it_excludes():
    cert = G.issue_certificate(
        subject={"source_sha256": "a" * 64},
        topology={"verified": True, "why": "ok"},
        pbr={"verified": True, "refusals": [], "unmeasured": []},
        transform={"verified": True, "unmeasured": False,
                   "transform": "identity", "why": "exact"},
        utc=UTC)
    excludes = " ".join(cert["scope"]["excludes"])
    assert "visual" in excludes.lower()


# --- against the real artefact, if it is present ----------------------

def test_the_accepted_hand_glb_really_does_use_9987_if_it_is_here():
    """The recorded fact, re-measured rather than quoted -- when the
    artefact is available. `builds/` is gitignored, so this skips rather
    than failing on a clean checkout."""
    candidates = sorted((REPO / "builds").rglob("*.glb")) \
        if (REPO / "builds").is_dir() else []
    hands = [p for p in candidates if "hand" in p.name.lower()]
    if not hands:
        pytest.skip("no hand GLB present in this checkout (builds/ is "
                    "gitignored)")
    from factory.generation.providers.fixture import glb as fixture_glb
    doc = fixture_glb.read_gltf_json(hands[0])
    samplers = doc.get("samplers") or []
    if not samplers:
        pytest.skip("%s declares no samplers" % hands[0].name)
    assert any(s.get("minFilter") in G.DROPPED_MIN_FILTERS
               for s in samplers), (
        "the recorded fact was that every sampler uses minFilter 9987; "
        "measured here: %r" % [s.get("minFilter") for s in samplers])
