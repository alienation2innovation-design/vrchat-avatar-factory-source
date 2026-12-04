"""The Wrap adapter: a preparation packet and a return verifier.

FACEFORM WRAP IS NOT INSTALLED AND IS NOT LAUNCHED HERE. Every test in
this file drives fixtures on disk. Nothing probes, downloads, installs,
signs into or spends anything, and nothing imports `bpy`.

Wrap is an INTERACTIVE HUMAN TOOL. The adapter therefore produces an
operator packet -- what to open, what to wrap to, which landmarks and
exclusions apply, what must be preserved, where to export -- and then
verifies what came back. It never clicks anything.

The refusals below are the ones that matter, and two of them are this
repository's own recorded failures:

  * MIRRORED LANDMARKS. A fabricated Left thumb was once mirrored onto
    the Right and nothing refused it. Landmarks that are identical
    across sides are borrowed anatomy, so the refusal says
    "side-specific".

  * AN UNDECLARED TOPOLOGY CHANGE. A `PRESERVED` return whose vertex
    count, polygon indices or vertex order moved silently invalidates
    every rig, weight, UV and shape key bound to the base.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.dcc import wrap

from factory.dcc.attempts import AttemptRecord, seal_return
from factory.dcc.exchange import build_exchange
from factory.dcc.model import DccContractError
from factory.dcc.wrap import (CAPABILITY, EXCLUDED_FROM_ORGANIC_FIT,
                              REQUIRED_ROLES, REQUIREMENTS_PATH, VERDICT,
                              OperatorPacket, load_requirements,
                              prepare_wrap_attempt, topology_identity,
                              verify_wrap_return)

WRAP_MODULE = Path(__file__).resolve().parents[3] / "factory" / "dcc" / \
    "wrap.py"

# The base: four vertices, two triangles, one named object. Small
# enough to read, big enough that a protected interface can be held
# still while the rest of the surface moves.
BASE_OBJ = """o lord-z-base
v 0.000000 0.000000 0.000000
v 1.000000 0.000000 0.000000
v 1.000000 1.000000 0.000000
v 0.000000 1.000000 0.000000
f 1 2 3
f 1 3 4
"""

# What a good wrap returns: vertices 3 and 4 have moved onto the
# target, vertices 1 and 2 (the protected interface) have not, and the
# face index stream is byte-for-byte the base's.
WRAPPED_OBJ = """o lord-z-base
v 0.000000 0.000000 0.000000
v 1.000000 0.000000 0.000000
v 1.512000 1.204000 0.100000
v -0.203000 1.111000 0.050000
f 1 2 3
f 1 3 4
"""


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


def _json(path: Path, document) -> Path:
    return _write(path, json.dumps(document, indent=2) + "\n")


def _landmarks(mirrored: bool = False, single_sided: bool = False) -> dict:
    right = [-0.030, 0.020, 0.100] if mirrored else [0.030, 0.020, 0.100]
    rows = [
        {"name": "eye_outer", "side": "LEFT", "point": [-0.030, 0.020, 0.100]},
        {"name": "eye_outer", "side": "RIGHT", "point": right},
        {"name": "nose_tip", "side": "CENTER", "point": [0.0, 0.050, 0.120]},
    ]
    if single_sided:
        rows = [row for row in rows if row["side"] != "RIGHT"]
    return {"schema": "af-dcc-landmarks/1", "landmarks": rows}


def _operation(operation_id: str = "op-wrap-a", **over) -> dict:
    document = {
        "operation_id": operation_id,
        "avatar_id": "lord-z",
        "mission_id": "lord-z-phase-2",
        "lineage_id": "lord-z-full-rebuild-v1",
        "candidate_id": "lord-z-dcc-pilot",
        "parent_candidate_sha256": "b" * 64,
        "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED",
        "units": "METERS",
        "tool_capability": CAPABILITY,
        "tool_version_required": "unpinned-evaluation",
        "permitted_changes": ["VERTEX_POSITIONS"],
        "frozen_properties": ["VERTEX_ORDER", "POLYGON_INDICES"],
    }
    document.update(over)
    return document


def _sources(tmp_path: Path, *, drop: str | None = None,
             landmarks: dict | None = None) -> list[dict]:
    src = tmp_path / "src"
    rows = [
        {"role": "target_mesh",
         "source": _write(src / "target.obj",
                          BASE_OBJ.replace("lord-z-base", "lord-z-target"))},
        {"role": "base_mesh", "source": _write(src / "base.obj", BASE_OBJ)},
        {"role": "landmarks",
         "source": _json(src / "landmarks.json",
                         landmarks if landmarks is not None else _landmarks())},
        {"role": "exclusion_masks",
         "source": _json(src / "exclusions.json",
                         {"schema": "af-dcc-exclusions/1",
                          "excluded": list(EXCLUDED_FROM_ORGANIC_FIT)})},
        {"role": "protected_interfaces",
         "source": _json(src / "protected.json",
                         {"schema": "af-dcc-protected-interfaces/1",
                          "interfaces": [{"name": "neck_seam",
                                          "vertex_indices": [0, 1]}]})},
        {"role": "cameras",
         "source": _json(src / "cameras.json",
                         {"schema": "af-dcc-cameras/1",
                          "cameras": ["front", "side", "three_quarter"]})},
        {"role": "target_board",
         "source": _write(src / "target-front-clay.png", "PNG target board")},
        # A SECOND review image on purpose. Without it, dropping
        # `target_board` would be refused upstream by the exchange
        # builder for having no picture at all, and the Wrap adapter's
        # own requirement would never be the thing under test.
        {"role": "reference_render",
         "source": _write(src / "reference-three-quarter.png",
                          "PNG reference render")},
    ]
    return [row for row in rows if row["role"] != drop]


def _exchange(tmp_path: Path, operation_id: str = "op-wrap-a", **kwargs):
    return build_exchange(
        tmp_path, _operation(operation_id, **kwargs.pop("operation", {})),
        _sources(tmp_path, **kwargs),
        tmp_path / "packages" / operation_id / "exchange")


def _prepare(tmp_path: Path, attempt_id: str = "attempt-001",
             **kwargs) -> OperatorPacket:
    record = _exchange(tmp_path, **kwargs)
    return prepare_wrap_attempt(tmp_path, record.manifest_path, attempt_id)


def _return_files(tmp_path: Path, *, mesh: str = WRAPPED_OBJ,
                  drop: str | None = None,
                  declared: dict | None = None) -> dict:
    out = tmp_path / "from-wrap"
    files = {
        "wrapped_organic_mesh": _write(out / "wrapped-organic.obj", mesh),
        "wrap_project": _write(out / "lord-z.wrap", "wrap project bytes"),
        "operator_note": _write(out / "note.md",
                                "Wrapped the organic head onto the target.\n"),
        "front_capture": _write(out / "front_capture.png", "PNG front"),
        "side_capture": _write(out / "side_capture.png", "PNG side"),
        "three_quarter_capture": _write(out / "three_quarter_capture.png",
                                        "PNG three quarter"),
    }
    if declared is not None:
        files["declared_topology"] = _json(out / "declared-topology.json",
                                           declared)
    if drop is not None:
        files.pop(drop)
    return files


def _seal(packet: OperatorPacket, files: dict, *,
          topology_mode: str = "PRESERVED") -> AttemptRecord:
    manifest = {
        "schema": "af-dcc-return/1",
        "exchange_sha256": packet.attempt.exchange_sha256,
        "attempt_id": packet.attempt.attempt_id,
        "operator": "gary",
        "topology_mode": topology_mode,
        "authoring_note": "Wrapped the reusable base onto the approved "
                          "target; eyes, teeth and garments excluded.",
        "tool": "faceform-wrap",
    }
    seal_return(packet.attempt, manifest, files)
    return packet.attempt


def _declared_for(tmp_path: Path, mesh_text: str) -> dict:
    mesh = _write(tmp_path / "scratch" / "declared.obj", mesh_text)
    identity = topology_identity(mesh)
    return {
        "schema": "af-dcc-declared-topology/1",
        "vertex_count": identity["vertex_count"],
        "polygon_count": identity["polygon_count"],
        "topology_sha256": identity["topology_sha256"],
        "object_names": list(identity["object_names"]),
        "protected_interfaces": ["neck_seam"],
    }


# ------------------------------------------------- the contract is data


def test_return_requirements_are_declared_as_data():
    """The rules live in a committed contract, not only in code."""
    requirements = load_requirements()
    assert REQUIREMENTS_PATH.is_file()
    assert requirements["capability"] == CAPABILITY
    assert set(requirements["preservation_rules"]) == {
        "PRESERVED", "DECLARED_REPLACEMENT"}
    assert "wrapped_organic_mesh" in requirements["required_return_roles"]


def test_required_exchange_roles_match_the_contract():
    """Code and contract name the same seven roles or the pair is a lie."""
    assert REQUIRED_ROLES == {
        "target_mesh", "base_mesh", "landmarks", "exclusion_masks",
        "protected_interfaces", "cameras", "target_board"}
    assert set(load_requirements()["required_exchange_roles"]) \
        == set(REQUIRED_ROLES)


def test_the_adapter_is_host_side_only():
    """No `bpy`, no `.blend`, no Blender launch lives in this adapter."""
    source = WRAP_MODULE.read_text(encoding="utf-8")
    assert "import bpy" not in source
    assert "bpy." not in source


# ------------------------------------------------------ the preparation


def test_prepare_writes_an_operator_packet(tmp_path: Path):
    packet = _prepare(tmp_path)
    assert packet.path.is_file()
    written = json.loads(packet.path.read_text(encoding="utf-8"))
    assert written == packet.instructions
    assert packet.instructions["must_preserve"] == [
        "vertex_count", "polygon_indices", "vertex_order"]
    assert packet.instructions["export"] == "return/wrapped-organic.obj"
    assert packet.instructions["open"].endswith("base.obj")
    assert packet.instructions["wrap_to"].endswith("target.obj")
    assert packet.attempt.capability == CAPABILITY


def test_packet_excludes_eyes_teeth_tongue_garments_and_props(tmp_path: Path):
    """The organic fit may not absorb an eye, a tooth or a garment."""
    packet = _prepare(tmp_path)
    excluded = set(packet.instructions["excluded_from_organic_fit"])
    assert {"eyes", "teeth", "tongue", "garments", "jewellery",
            "props"} <= excluded


def test_packet_never_claims_automation(tmp_path: Path):
    """Wrap is driven by a human. The packet says so and claims nothing."""
    packet = _prepare(tmp_path)
    assert packet.instructions["invocation"]["mode"] == "INTERACTIVE_HUMAN"
    assert packet.instructions["invocation"]["automated_by_factory"] is False
    assert packet.instructions["invocation"]["tool_launched"] is False


def test_prepare_refuses_a_missing_exclusion_mask(tmp_path: Path):
    with pytest.raises(DccContractError, match="exclusion_masks"):
        _prepare(tmp_path, drop="exclusion_masks")


def test_prepare_refuses_a_missing_target_board(tmp_path: Path):
    """No picture of the approved target is no visual handoff."""
    with pytest.raises(DccContractError, match="target_board"):
        _prepare(tmp_path, drop="target_board")


def test_prepare_refuses_missing_protected_interfaces(tmp_path: Path):
    with pytest.raises(DccContractError, match="protected_interfaces"):
        _prepare(tmp_path, drop="protected_interfaces")


def test_prepare_refuses_mirrored_landmarks(tmp_path: Path):
    """Identical Left and Right landmark data is borrowed anatomy."""
    with pytest.raises(DccContractError, match="side-specific"):
        _prepare(tmp_path, landmarks=_landmarks(mirrored=True))


def test_prepare_refuses_single_sided_landmarks(tmp_path: Path):
    """A side with no landmarks at all gets its anatomy from the other."""
    with pytest.raises(DccContractError, match="side-specific"):
        _prepare(tmp_path, landmarks=_landmarks(single_sided=True))


def test_prepare_refuses_an_exchange_for_another_capability(tmp_path: Path):
    with pytest.raises(DccContractError, match=CAPABILITY):
        _prepare(tmp_path,
                 operation={"tool_capability": "TOPOLOGY_TRANSFER"})


def test_prepare_refuses_a_reused_attempt_id(tmp_path: Path):
    record = _exchange(tmp_path)
    prepare_wrap_attempt(tmp_path, record.manifest_path, "attempt-001")
    with pytest.raises(DccContractError, match="already exists"):
        prepare_wrap_attempt(tmp_path, record.manifest_path, "attempt-001")


# ------------------------------------------------ preserved-topology returns


def test_a_good_preserved_return_verifies_for_zbrush_handoff(tmp_path: Path):
    packet = _prepare(tmp_path)
    attempt = _seal(packet, _return_files(tmp_path))
    result = verify_wrap_return(tmp_path, attempt.path)
    assert result["verdict"] == VERDICT
    assert result["topology_mode"] == "PRESERVED"


def test_verification_is_never_visual_approval(tmp_path: Path):
    """A machine can prove files exist. It cannot say Gary approved."""
    packet = _prepare(tmp_path)
    attempt = _seal(packet, _return_files(tmp_path))
    result = verify_wrap_return(tmp_path, attempt.path)
    assert result["visual_approval"] == "VISUAL_REVIEW_REQUIRED"
    assert result["verdict"] != "APPROVED"


def test_preserved_return_refuses_a_changed_vertex_count(tmp_path: Path):
    packet = _prepare(tmp_path)
    grown = WRAPPED_OBJ.replace("f 1 2 3",
                                "v 0.500000 0.500000 0.900000\nf 1 2 3")
    attempt = _seal(packet, _return_files(tmp_path, mesh=grown))
    with pytest.raises(DccContractError, match="topology"):
        verify_wrap_return(tmp_path, attempt.path)


def test_preserved_return_refuses_changed_polygon_indices(tmp_path: Path):
    packet = _prepare(tmp_path)
    retriangulated = WRAPPED_OBJ.replace("f 1 3 4", "f 2 3 4")
    attempt = _seal(packet, _return_files(tmp_path, mesh=retriangulated))
    with pytest.raises(DccContractError, match="topology"):
        verify_wrap_return(tmp_path, attempt.path)


def test_preserved_return_refuses_reordered_vertices(tmp_path: Path):
    """Same count, same polygons, different vertex order: still refused.

    Vertices 1 and 2 are swapped and the faces renumbered to match, so
    the surface is identical and every shape key, weight and UV bound
    by index is not.
    """
    packet = _prepare(tmp_path)
    reordered = """o lord-z-base
v 1.000000 0.000000 0.000000
v 0.000000 0.000000 0.000000
v 1.512000 1.204000 0.100000
v -0.203000 1.111000 0.050000
f 2 1 3
f 2 3 4
"""
    attempt = _seal(packet, _return_files(tmp_path, mesh=reordered))
    with pytest.raises(DccContractError, match="topology"):
        verify_wrap_return(tmp_path, attempt.path)


def test_preserved_return_refuses_a_moved_protected_interface(tmp_path: Path):
    """The neck seam is frozen. A wrap that moved it broke the joint."""
    packet = _prepare(tmp_path)
    moved = WRAPPED_OBJ.replace("v 1.000000 0.000000 0.000000",
                                "v 1.040000 0.000000 0.000000")
    attempt = _seal(packet, _return_files(tmp_path, mesh=moved))
    with pytest.raises(DccContractError, match="protected interface"):
        verify_wrap_return(tmp_path, attempt.path)


def test_preserved_return_refuses_an_undeclared_owned_object(tmp_path: Path):
    """An eyeball that arrived inside the organic return is undeclared."""
    packet = _prepare(tmp_path)
    smuggled = WRAPPED_OBJ.replace("f 1 3 4", "o eyeball_L\nf 1 3 4")
    attempt = _seal(packet, _return_files(tmp_path, mesh=smuggled))
    with pytest.raises(DccContractError, match="undeclared"):
        verify_wrap_return(tmp_path, attempt.path)


# ------------------------------------------------------- required return roles


def test_return_without_the_wrap_project_is_refused(tmp_path: Path):
    packet = _prepare(tmp_path)
    attempt = _seal(packet, _return_files(tmp_path, drop="wrap_project"))
    with pytest.raises(DccContractError, match="wrap_project"):
        verify_wrap_return(tmp_path, attempt.path)


def test_return_without_the_three_quarter_capture_is_refused(tmp_path: Path):
    packet = _prepare(tmp_path)
    attempt = _seal(packet,
                    _return_files(tmp_path, drop="three_quarter_capture"))
    with pytest.raises(DccContractError, match="three_quarter_capture"):
        verify_wrap_return(tmp_path, attempt.path)


def test_return_without_an_operator_note_is_refused(tmp_path: Path):
    packet = _prepare(tmp_path)
    attempt = _seal(packet, _return_files(tmp_path, drop="operator_note"))
    with pytest.raises(DccContractError, match="operator_note"):
        verify_wrap_return(tmp_path, attempt.path)


def test_verify_refuses_a_return_whose_bytes_changed(tmp_path: Path):
    """A sealed digest is a claim; the bytes are the measurement."""
    packet = _prepare(tmp_path)
    attempt = _seal(packet, _return_files(tmp_path))
    sealed = attempt.return_directory / "wrapped-organic.obj"
    with open(sealed, "a", encoding="utf-8", newline="\n") as handle:
        handle.write("# edited after sealing\n")
    with pytest.raises(DccContractError, match="changed since it was sealed"):
        verify_wrap_return(tmp_path, attempt.path)


_REPLACEMENT_OBJ = """o lord-z-retopo
v 0.000000 0.000000 0.000000
v 1.000000 0.000000 0.000000
v 1.000000 1.000000 0.000000
f 1 2 3
"""


# ------------------------------------------------- declared-replacement returns
#
# THE CONVENTION IS PROPOSED, NOT RATIFIED. `declared_topology` was
# proposed inside this lane and answered in a commit message headed
# "LEAD RULING"; a commit message is not a ratification mechanism and
# nothing reads it. `verify_wrap_return` therefore REFUSES every
# DECLARED_REPLACEMENT return. The rule's logic is still exercised
# below, behind `ratified`, which flips the status in a TEMPORARY copy
# of the contract -- so the checked-in contract never claims a
# ratification nobody gave.


@pytest.fixture()
def ratified(tmp_path, monkeypatch):
    """Exercise the proposed rule without ratifying it in the tree."""
    document = json.loads(
        wrap.REQUIREMENTS_PATH.read_text(encoding="utf-8"))
    document["preservation_rules"]["DECLARED_REPLACEMENT"]["status"] = \
        wrap.RATIFIED
    path = tmp_path / "ratified-requirements.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(wrap, "REQUIREMENTS_PATH", path)
    # load_requirements is lru_cached, so the path swap alone changes
    # nothing -- and a fixture that silently fails to take effect is
    # how a gated rule gets tested as though it were open.
    wrap.load_requirements.cache_clear()
    yield path
    wrap.load_requirements.cache_clear()


def test_declared_replacement_is_refused_while_unratified(tmp_path: Path):
    """The gate itself. A proposal that executes is a decision.

    Nothing in the approved plan or the design spec establishes the
    `declared_topology` return role -- the plan's only occurrence of the
    string is the test function name
    `test_undeclared_topology_change_is_refused`.
    """
    packet = _prepare(tmp_path)
    replacement = _REPLACEMENT_OBJ
    files = _return_files(tmp_path, mesh=replacement,
                          declared=_declared_for(tmp_path, replacement))
    attempt = _seal(packet, files, topology_mode="DECLARED_REPLACEMENT")
    with pytest.raises(DccContractError, match="PROPOSED_NOT_RATIFIED"):
        verify_wrap_return(tmp_path, attempt.path)


def test_the_checked_in_contract_does_not_claim_a_ratification():
    """The negative fixture for the fixture above."""
    document = json.loads(
        wrap.REQUIREMENTS_PATH.read_text(encoding="utf-8"))
    rule = document["preservation_rules"]["DECLARED_REPLACEMENT"]
    assert rule["status"] == "PROPOSED_NOT_RATIFIED"
    assert rule["ratified_by"] is None
    assert document["provenance"]["authority"] == "NONE"
    assert document["provenance"]["authored_by"] == "SUBAGENT"



def test_declared_replacement_without_a_declared_identity_is_refused(
        tmp_path: Path, ratified):
    """Replacing topology silently is the failure the mode exists to stop."""
    packet = _prepare(tmp_path)
    attempt = _seal(packet, _return_files(tmp_path),
                    topology_mode="DECLARED_REPLACEMENT")
    with pytest.raises(DccContractError, match="topology"):
        verify_wrap_return(tmp_path, attempt.path)


def test_declared_replacement_with_a_matching_identity_verifies(
        tmp_path: Path, ratified):
    packet = _prepare(tmp_path)
    replacement = """o lord-z-retopo
v 0.000000 0.000000 0.000000
v 1.000000 0.000000 0.000000
v 1.000000 1.000000 0.000000
f 1 2 3
"""
    files = _return_files(tmp_path, mesh=replacement,
                          declared=_declared_for(tmp_path, replacement))
    attempt = _seal(packet, files, topology_mode="DECLARED_REPLACEMENT")
    result = verify_wrap_return(tmp_path, attempt.path)
    assert result["verdict"] == VERDICT
    assert result["topology_mode"] == "DECLARED_REPLACEMENT"
    assert result["visual_approval"] == "VISUAL_REVIEW_REQUIRED"


def test_declared_replacement_refuses_an_identity_the_mesh_contradicts(
        tmp_path: Path, ratified):
    packet = _prepare(tmp_path)
    replacement = """o lord-z-retopo
v 0.000000 0.000000 0.000000
v 1.000000 0.000000 0.000000
v 1.000000 1.000000 0.000000
f 1 2 3
"""
    declared = _declared_for(tmp_path, replacement)
    declared["topology_sha256"] = "f" * 64
    files = _return_files(tmp_path, mesh=replacement, declared=declared)
    attempt = _seal(packet, files, topology_mode="DECLARED_REPLACEMENT")
    with pytest.raises(DccContractError, match="topology"):
        verify_wrap_return(tmp_path, attempt.path)


def test_declared_replacement_must_still_carry_every_protected_interface(
        tmp_path: Path, ratified):
    packet = _prepare(tmp_path)
    replacement = """o lord-z-retopo
v 0.000000 0.000000 0.000000
v 1.000000 0.000000 0.000000
v 1.000000 1.000000 0.000000
f 1 2 3
"""
    declared = _declared_for(tmp_path, replacement)
    declared["protected_interfaces"] = []
    files = _return_files(tmp_path, mesh=replacement, declared=declared)
    attempt = _seal(packet, files, topology_mode="DECLARED_REPLACEMENT")
    with pytest.raises(DccContractError, match="protected interface"):
        verify_wrap_return(tmp_path, attempt.path)


# --------------------------------------------------------- topology identity


def test_topology_identity_ignores_coordinates(tmp_path: Path):
    """Wrap MOVES vertices. That is not a topology change."""
    base = _write(tmp_path / "id" / "base.obj", BASE_OBJ)
    moved = _write(tmp_path / "id" / "moved.obj", WRAPPED_OBJ)
    assert topology_identity(base)["topology_sha256"] \
        == topology_identity(moved)["topology_sha256"]


def test_topology_identity_refuses_a_face_index_out_of_range(tmp_path: Path):
    broken = _write(tmp_path / "id" / "broken.obj",
                    BASE_OBJ.replace("f 1 3 4", "f 1 3 9"))
    with pytest.raises(DccContractError, match="out of range"):
        topology_identity(broken)


def test_topology_identity_refuses_a_non_obj_file(tmp_path: Path):
    other = _write(tmp_path / "id" / "mesh.fbx", "not an obj")
    with pytest.raises(DccContractError, match="OBJ"):
        topology_identity(other)
