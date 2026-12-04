"""The ZBrush human-authoring checkpoint.

ZBRUSH IS WHERE A HUMAN FIXES A SPECIFIC VISIBLE DEFECT, and every test
here defends that sentence against the three ways it rots:

  * A SCULPT WITH NO NAMED DEFECT. "Improve it" is not a brief. The
    working unit in this repository is `exact candidate -> readable
    renders -> a SPECIFIC visible defect -> a scoped correction ->
    a MATCHED rerender`, and a packet that cannot name the defect
    cannot produce the fourth step or judge the fifth.
  * A SILENT TOPOLOGY CHANGE. ZBrush will happily hand back a mesh
    whose vertex order no longer matches, which invalidates every UV,
    weight and shape key bound to the base by index -- without saying
    anything.
  * IMAGES READ AS APPROVAL. The return carries four captures. Four
    captures prove four files exist.

ZBrush is NOT installed and nothing here installs, probes, launches or
spends. No bpy, no .blend, no Blender.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.dcc import zbrush
from factory.dcc.attempts import AttemptRecord, seal_return
from factory.dcc.exchange import build_exchange
from factory.dcc.model import DccContractError
from factory.dcc.wrap import topology_identity
from factory.dcc.zbrush import (APPROVES, CAPABILITY, REQUIRED_EXCHANGE_ROLES,
                                TECHNICAL_VERDICT, VISUAL_VERDICT,
                                ZBRUSH_RETURN_ROLES, OperatorPacket,
                                prepare_zbrush_attempt, verify_zbrush_return)

ZBRUSH_MODULE = (Path(__file__).resolve().parents[3] / "factory" / "dcc"
                 / "zbrush.py")

#: What Wrap handed on: the game-resolution mesh ZBrush sculpts.
GAME_OBJ = """o lord-z-base
v 0.000000 0.000000 0.000000
v 1.000000 0.000000 0.000000
v 1.512000 1.204000 0.100000
v -0.203000 1.111000 0.050000
f 1 2 3
f 1 3 4
"""

#: A good ZBrush return: the collar vertices moved, the protected neck
#: seam (vertices 0 and 1) did not, and the face index stream is
#: byte-for-byte what Wrap handed over.
SCULPTED_OBJ = """o lord-z-base
v 0.000000 0.000000 0.000000
v 1.000000 0.000000 0.000000
v 1.604000 1.298000 0.140000
v -0.244000 1.203000 0.090000
f 1 2 3
f 1 3 4
"""

DEFECT = ("the neck_seam collar is flattened on the left; restore the "
          "rolled profile without moving the seam itself")


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


def _json(path: Path, document) -> Path:
    return _write(path, json.dumps(document, indent=2) + "\n")


def _operation(operation_id: str = "op-zb-a", **over) -> dict:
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


def _sources(tmp_path: Path, *, drop: str | None = None) -> list[dict]:
    src = tmp_path / "src"
    rows = [
        # the WRAP OUTPUT is what ZBrush sculpts; it is the base here
        {"role": "base_mesh", "source": _write(src / "game.obj", GAME_OBJ)},
        {"role": "high_resolution_target",
         "source": _write(src / "target-highres.obj",
                          GAME_OBJ.replace("lord-z-base", "lord-z-target"))},
        {"role": "protected_interfaces",
         "source": _json(src / "protected.json",
                         {"schema": "af-dcc-protected-interfaces/1",
                          "interfaces": [{"name": "neck_seam",
                                          "vertex_indices": [0, 1]}]})},
        {"role": "cameras",
         "source": _json(src / "cameras.json",
                         {"schema": "af-dcc-cameras/1",
                          "cameras": ["front", "rear", "side",
                                      "three_quarter"]})},
        {"role": "target_board",
         "source": _write(src / "target-front-clay.png", "PNG target board")},
        {"role": "reference_render",
         "source": _write(src / "reference.png", "PNG reference")},
    ]
    return [row for row in rows if row["role"] != drop]


def _exchange(tmp_path: Path, operation_id: str = "op-zb-a", **kwargs):
    return build_exchange(
        tmp_path, _operation(operation_id), _sources(tmp_path, **kwargs),
        tmp_path / "packages" / operation_id / "exchange")


def _prepare(tmp_path: Path, attempt_id: str = "zb-001", *,
             defect_brief: str = DEFECT, **kwargs) -> OperatorPacket:
    record = _exchange(tmp_path, **kwargs)
    return prepare_zbrush_attempt(tmp_path, record.manifest_path, attempt_id,
                                  defect_brief=defect_brief)


def _return_files(tmp_path: Path, *, mesh: str = SCULPTED_OBJ,
                  drop: str | None = None,
                  declared: dict | None = None) -> dict:
    out = tmp_path / "from-zbrush"
    files = {
        "zbrush_project": _write(out / "lord-z.ztl", "ztool bytes"),
        "game_mesh": _write(out / "game-mesh.obj", mesh),
        "high_sculpt": _write(out / "high-sculpt.obj", mesh),
        "front_capture": _write(out / "front_capture.png", "PNG front"),
        "rear_capture": _write(out / "rear_capture.png", "PNG rear"),
        "side_capture": _write(out / "side_capture.png", "PNG side"),
        "three_quarter_capture": _write(out / "three_quarter_capture.png",
                                        "PNG three quarter"),
        "authoring_note": _write(out / "note.md",
                                 "Restored the rolled collar profile.\n"),
    }
    if declared is not None:
        files["declared_topology"] = _json(out / "declared-topology.json",
                                           declared)
    if drop is not None:
        files.pop(drop)
    return files


def _seal(packet: OperatorPacket, files: dict, *,
          topology_mode: str = "PRESERVED", **over) -> AttemptRecord:
    manifest = {
        "schema": "af-dcc-return/1",
        "exchange_sha256": packet.attempt.exchange_sha256,
        "attempt_id": packet.attempt.attempt_id,
        "operator": "gary",
        "topology_mode": topology_mode,
        "authoring_note": "Restored the rolled collar profile on the left.",
        "tool": "zbrush",
    }
    manifest.update(over)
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


# ------------------------------------------------------- the defect brief

def test_zbrush_requires_a_specific_visible_defect(tmp_path: Path):
    with pytest.raises(DccContractError, match="visible defect"):
        _prepare(tmp_path, defect_brief="")


def test_a_whitespace_brief_is_not_a_brief(tmp_path: Path):
    with pytest.raises(DccContractError, match="visible defect"):
        _prepare(tmp_path, defect_brief="   \n\t ")


def test_a_brief_naming_no_surface_in_this_operation_is_refused(
        tmp_path: Path):
    """"Improve it" cannot produce a scoped correction or a matched
    rerender, and it cannot be judged afterwards either."""
    with pytest.raises(DccContractError, match="names no surface"):
        _prepare(tmp_path, defect_brief="the thing looks a bit wrong")


def test_the_refusal_says_which_surfaces_it_would_have_accepted(
        tmp_path: Path):
    with pytest.raises(DccContractError) as caught:
        _prepare(tmp_path, defect_brief="make it better")
    assert "lord-z-base" in str(caught.value)
    assert "neck_seam" in str(caught.value)


def test_a_brief_naming_a_protected_interface_is_accepted(tmp_path: Path):
    """The control. A gate that refuses every brief protects nothing."""
    packet = _prepare(tmp_path)
    assert packet.instructions["visible_defect"] == DEFECT


# ------------------------------------------------------------ the packet

def test_the_packet_names_what_to_open_and_what_to_return(tmp_path: Path):
    packet = _prepare(tmp_path)
    assert isinstance(packet, OperatorPacket)
    instructions = packet.instructions
    assert instructions["capability"] == CAPABILITY
    assert set(instructions["required_return_roles"]) == ZBRUSH_RETURN_ROLES
    assert instructions["invocation"]["mode"] == "INTERACTIVE_HUMAN"
    assert instructions["invocation"]["automated_by_factory"] is False
    assert instructions["invocation"]["tool_launched"] is False


def test_the_packet_is_written_once_and_never_rewritten(tmp_path: Path):
    packet = _prepare(tmp_path)
    assert packet.path.is_file()
    with pytest.raises(Exception):
        prepare_zbrush_attempt(tmp_path, packet.attempt.exchange_path,
                               packet.attempt.attempt_id,
                               defect_brief=DEFECT)


@pytest.mark.parametrize("role", sorted(REQUIRED_EXCHANGE_ROLES))
def test_every_required_exchange_role_is_required(tmp_path: Path, role):
    with pytest.raises(DccContractError, match=role):
        _prepare(tmp_path, drop=role)


def test_a_refusal_does_not_burn_an_attempt_id(tmp_path: Path):
    """Refuse BEFORE opening the attempt, or a typo costs an id.

    ONE exchange, two prepares. An exchange package is immutable, so
    building a second one at the same destination is refused for an
    unrelated reason and would have hidden what this test is asking.
    """
    record = _exchange(tmp_path)
    with pytest.raises(DccContractError):
        prepare_zbrush_attempt(tmp_path, record.manifest_path, "zb-001",
                               defect_brief="")
    packet = prepare_zbrush_attempt(tmp_path, record.manifest_path, "zb-001",
                                    defect_brief=DEFECT)
    assert packet.attempt.attempt_id == "zb-001"


# ----------------------------------------------------------- the return

def test_a_clean_return_verifies_for_ingest_and_approves_nothing(
        tmp_path: Path):
    packet = _prepare(tmp_path)
    attempt = _seal(packet, _return_files(tmp_path))
    result = verify_zbrush_return(tmp_path, attempt.path)
    assert result["technical_verdict"] == TECHNICAL_VERDICT
    assert result["visual_verdict"] == VISUAL_VERDICT
    assert result["approves"] == APPROVES
    assert len(result["return_sha256"]) == 64


def test_images_do_not_create_visual_approval(tmp_path: Path):
    """Four captures prove four files exist."""
    packet = _prepare(tmp_path)
    attempt = _seal(packet, _return_files(tmp_path))
    result = verify_zbrush_return(tmp_path, attempt.path)
    assert result["visual_verdict"] == "VISUAL_REVIEW_REQUIRED"
    assert result["approves"] == "NOTHING"
    assert "VISUAL_APPROVAL" in result["not_granted"]
    assert "HUMAN_TEST_READY" in result["not_granted"]
    assert "PROMOTION" in result["not_granted"]


@pytest.mark.parametrize("role", sorted(ZBRUSH_RETURN_ROLES))
def test_every_required_return_role_is_required(tmp_path: Path, role):
    packet = _prepare(tmp_path)
    attempt = _seal(packet, _return_files(tmp_path, drop=role))
    with pytest.raises(DccContractError, match=role):
        verify_zbrush_return(tmp_path, attempt.path)


def test_a_return_sealed_for_another_capability_is_refused(tmp_path: Path):
    """A Wrap attempt is not a ZBrush attempt, whatever it contains."""
    from factory.dcc.attempts import create_attempt

    record = _exchange(tmp_path, "op-zb-b")
    other = create_attempt(tmp_path, record.manifest_path, "faceform-wrap",
                           "not-zbrush")
    with pytest.raises(DccContractError, match=CAPABILITY):
        verify_zbrush_return(tmp_path, other.path)


def test_an_unsealed_attempt_is_work_in_progress_not_evidence(
        tmp_path: Path):
    packet = _prepare(tmp_path)
    with pytest.raises(DccContractError, match="no sealed return"):
        verify_zbrush_return(tmp_path, packet.attempt.path)


# -------------------------------------------------------------- topology

def test_undeclared_topology_change_is_refused(tmp_path: Path):
    """PRESERVED is measured against what WRAP handed over.

    Not against the original base: ZBrush receives the wrapped mesh,
    and comparing to the wrong parent would pass a real corruption.
    """
    packet = _prepare(tmp_path)
    changed = SCULPTED_OBJ.replace("f 1 3 4", "f 2 3 4")
    attempt = _seal(packet, _return_files(tmp_path, mesh=changed))
    with pytest.raises(DccContractError, match="topology changed"):
        verify_zbrush_return(tmp_path, attempt.path)


def test_a_dropped_vertex_is_a_topology_change(tmp_path: Path):
    packet = _prepare(tmp_path)
    fewer = """o lord-z-base
v 0.000000 0.000000 0.000000
v 1.000000 0.000000 0.000000
v 1.604000 1.298000 0.140000
f 1 2 3
"""
    attempt = _seal(packet, _return_files(tmp_path, mesh=fewer))
    with pytest.raises(DccContractError, match="topology changed"):
        verify_zbrush_return(tmp_path, attempt.path)


def test_moving_vertices_is_not_a_topology_change(tmp_path: Path):
    """The control. Sculpting MOVES vertices; that is the whole job."""
    packet = _prepare(tmp_path)
    attempt = _seal(packet, _return_files(tmp_path))
    assert verify_zbrush_return(tmp_path, attempt.path)[
        "technical_verdict"] == TECHNICAL_VERDICT


def test_a_moved_protected_interface_is_refused(tmp_path: Path):
    packet = _prepare(tmp_path)
    moved = SCULPTED_OBJ.replace("v 0.000000 0.000000 0.000000",
                                 "v 0.004000 0.000000 0.000000")
    attempt = _seal(packet, _return_files(tmp_path, mesh=moved))
    with pytest.raises(DccContractError, match="protected interface"):
        verify_zbrush_return(tmp_path, attempt.path)


# ------------------------------------- the convention nobody ratified

def test_declared_replacement_is_refused_while_unratified(tmp_path: Path):
    """T6 does NOT pick a convention on its own.

    Where a DECLARED_REPLACEMENT states its new topology is an open
    ruling. The Wrap adapter refuses it for that reason and ZBrush
    refuses it the same way, so the two adapters cannot drift apart
    while the question is unanswered.
    """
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
    with pytest.raises(DccContractError, match="PROPOSED_NOT_RATIFIED"):
        verify_zbrush_return(tmp_path, attempt.path)


def test_both_adapters_refuse_the_same_unratified_convention():
    """The two contracts agree, by test rather than by convention."""
    from factory.dcc import wrap

    for module in (wrap, zbrush):
        rule = json.loads(
            module.REQUIREMENTS_PATH.read_text(encoding="utf-8"))[
                "preservation_rules"]["DECLARED_REPLACEMENT"]
        assert rule["status"] == "PROPOSED_NOT_RATIFIED"
        assert rule["ratified_by"] is None


def test_the_zbrush_contract_declares_its_own_provenance():
    document = json.loads(
        zbrush.REQUIREMENTS_PATH.read_text(encoding="utf-8"))
    assert document["provenance"]["authority"] == "NONE"
    assert document["provenance"]["ratified_by"] is None


# --------------------------------------------- nothing is launched here

def test_the_module_never_imports_bpy_or_launches_anything():
    source = ZBRUSH_MODULE.read_text(encoding="utf-8")
    for forbidden in ("import bpy", "subprocess", "Popen", "os.system",
                      "webbrowser"):
        assert forbidden not in source, forbidden


def test_zbrush_is_not_probed_installed_or_spent_on():
    """CODE, not prose.

    An earlier version of this test scanned the whole file for the
    word "install" and failed on the module's own docstring, which says
    nothing here installs anything. A scanner that reads documentation
    as behaviour is measuring something other than what it claims --
    the recurring defect in this tree -- so this one reads only the
    lines that could execute.
    """
    code = [line for line in
            ZBRUSH_MODULE.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith(("#", '"', "'"))]
    source = "\n".join(code)
    for forbidden in ("probe_one", "probe_all", "load_pins", "install(",
                      "pip ", "winget", "requests.", "httpx."):
        assert forbidden not in source, forbidden
