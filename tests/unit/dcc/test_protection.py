"""`factory.dcc.protection`: the protection maps the FACTORY builds from
an indexed triangle mesh and the walls it raises when a simplified
output failed to preserve them.

gltfpack cannot be told about per-vertex locks, priorities, protect
flags or attribute weights (only `-slb`, a border lock), so nothing
about a frozen interface, a jewellery region or a material seam reaches
the tool. The factory therefore builds the map from the INPUT and
verifies the OUTPUT against it, post hoc. Every wall here is tested
independently on a hand-mutated copy of a fixture: a verifier that
believes everything it reads passes the positive tests just as happily.
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from factory.dcc import protection as pr
from factory.dcc.model import DccContractError

FIXTURES_DIR = (Path(__file__).resolve().parents[2] / "fixtures" / "dcc"
                / "meshoptimizer")
FIXTURES = json.loads((FIXTURES_DIR / "fixtures.json").read_text(
    encoding="utf-8"))["fixtures"]

#: Exact counts from the generator, recorded by hand so a regenerated
#: fixtures.json cannot quietly move them.
EXPECTED_COUNTS = {
    "broad_surface": dict(vertices=962, triangles=1920, components=1, boundary=0),
    "two_owners": dict(vertices=404, triangles=800, components=2, boundary=0),
    "interface_ring": dict(vertices=640, triangles=1216, components=1, boundary=64),
    "seamed_body": dict(vertices=642, triangles=1280, components=1, boundary=0),
    "folded_cuff": dict(vertices=1271, triangles=2400, components=1, boundary=140),
}


# ------------------------------------------------------------ helpers
# An OBJ parse independent of the adapter's reader.


def _load(fixture: str) -> pr.IndexedMesh:
    vertices, faces, owners, materials = [], [], [], []
    group = material = None
    for line in (FIXTURES_DIR / FIXTURES[fixture]["file"]).read_text(
            encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(t) for t in parts[1:4]])
        elif parts[0] == "g":
            group = parts[1]
        elif parts[0] == "usemtl":
            material = parts[1]
        elif parts[0] == "f":
            faces.append([int(t.split("/")[0]) - 1 for t in parts[1:4]])
            owners.append(group)
            materials.append(material)
    return pr.IndexedMesh(positions=np.asarray(vertices, dtype=np.float64),
                          faces=np.asarray(faces, dtype=np.int64),
                          face_owner=tuple(owners), face_material=tuple(materials))


def _regions(fixture: str, kind: str) -> dict[str, set[int]]:
    return {name: set(rows) for name, rows in
            FIXTURES[fixture]["regions"][kind].items()}


def _map(fixture: str, **over) -> tuple[pr.IndexedMesh, pr.ProtectionMap]:
    mesh = _load(fixture)
    kwargs = dict(frozen_regions=_regions(fixture, "frozen"),
                  priority_regions=_regions(fixture, "priority"),
                  fold_regions=_regions(fixture, "fold"))
    kwargs.update(over)
    return mesh, pr.build_protection(mesh, **kwargs)


def _moved(mesh: pr.IndexedMesh, indices, delta) -> pr.IndexedMesh:
    positions = mesh.positions.copy()
    positions[list(indices)] += np.asarray(delta, dtype=np.float64)
    return dataclasses.replace(mesh, positions=positions)


def _walls(fixture: str, after: pr.IndexedMesh, **over) -> list[str]:
    mesh, built = _map(fixture)
    kwargs = dict(locked_tolerance=1e-4, priority_tolerance=1e-2)
    kwargs.update(over)
    return pr.verify_protection(built, mesh, after, **kwargs)


def _tags(walls) -> set[str]:
    return {w.split("]")[0] + "]" for w in walls}


# ========================================================== the model

def test_the_classes_are_the_five_named_ones_in_precedence_order():
    assert pr.CLASSES == (pr.LOCKED, pr.BORDER, pr.SEAM, pr.PRIORITY, pr.FREE)
    assert pr.CLASSES == ("LOCKED", "BORDER", "SEAM", "PRIORITY", "FREE")


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_the_fixtures_load_with_the_recorded_counts(fixture):
    mesh = _load(fixture)
    want = EXPECTED_COUNTS[fixture]
    assert mesh.vertex_count == want["vertices"] == FIXTURES[fixture]["vertices"]
    assert mesh.face_count == want["triangles"] == FIXTURES[fixture]["triangles"]
    assert pr.component_count(mesh) == want["components"]
    assert len(pr.boundary_edges(mesh)) == want["boundary"]
    assert set(pr.owners(mesh)) == set(FIXTURES[fixture]["group_names"])
    assert mesh.bbox[0].tolist() == pytest.approx(FIXTURES[fixture]["bbox_min"])
    assert mesh.bbox[1].tolist() == pytest.approx(FIXTURES[fixture]["bbox_max"])


def test_indexed_mesh_validates_its_own_shape():
    positions = np.zeros((3, 3))
    faces = np.asarray([[0, 1, 2]])
    pr.IndexedMesh(positions, faces, ("a",), ("m",))
    with pytest.raises(DccContractError):
        pr.IndexedMesh(positions, np.asarray([[0, 1, 3]]), ("a",), ("m",))
    with pytest.raises(DccContractError):
        pr.IndexedMesh(positions, np.asarray([[0, 1, 2, 2]]), ("a",), ("m",))
    with pytest.raises(DccContractError):
        pr.IndexedMesh(positions, faces, ("a", "b"), ("m",))
    with pytest.raises(DccContractError):
        pr.IndexedMesh(positions, faces, ("a",), ())
    with pytest.raises(DccContractError):
        pr.IndexedMesh(np.zeros((3, 2)), faces, ("a",), ("m",))
    with pytest.raises(DccContractError):
        pr.IndexedMesh(positions, faces, ("",), ("m",))
    with pytest.raises(DccContractError):
        pr.IndexedMesh(np.asarray([[0, 0, float("nan")], [0, 0, 0], [1, 0, 0]]),
                       faces, ("a",), ("m",))


# ===================================================== boundary & seams

def test_boundary_loops_match_the_generator_ring_for_ring():
    for fixture in ("interface_ring", "folded_cuff"):
        mesh = _load(fixture)
        found = pr.boundary_loops(mesh)
        recorded = FIXTURES[fixture]["boundary_loops"]
        assert sorted(sorted(r) for r in found) == sorted(sorted(r) for r in recorded)
        assert pr.boundary_loops(mesh) == found        # canonical order
        assert pr.boundary_vertices(mesh) == {v for r in recorded for v in r}
    for fixture in ("broad_surface", "two_owners", "seamed_body"):
        assert pr.boundary_loops(_load(fixture)) == []


def test_boundary_loops_refuse_a_pinch_vertex():
    mesh = pr.IndexedMesh(
        positions=np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                              [2, 1, 0], [2, 2, 0], [1, 2, 0]], dtype=float),
        faces=np.asarray([[0, 1, 2], [0, 2, 3], [2, 4, 5], [2, 5, 6]]),
        face_owner=("a",) * 4, face_material=("m",) * 4)
    with pytest.raises(DccContractError, match="other than two boundary"):
        pr.boundary_loops(mesh)


def test_seam_vertices_are_exactly_those_touching_both_materials():
    mesh = _load("seamed_body")
    seams = pr.seam_vertices(mesh)
    assert seams
    touched: dict[int, set[str]] = {}
    for face, material in zip(mesh.faces.tolist(), mesh.face_material):
        for v in face:
            touched.setdefault(v, set()).add(material)
    assert seams == {v for v, mats in touched.items() if len(mats) > 1}
    assert pr.seam_vertices(_load("broad_surface")) == set()


def test_uv_seam_flags_add_seam_vertices():
    mesh = _load("broad_surface")
    flagged = dataclasses.replace(mesh, uv_seam_vertices=frozenset({5, 6, 7}))
    assert pr.seam_vertices(flagged) == {5, 6, 7}


def test_owner_of_vertex_refuses_a_vertex_shared_by_two_owners():
    mesh = _load("two_owners")
    owners = pr.owner_of_vertex(mesh)
    assert len(owners) == mesh.vertex_count
    assert set(owners) == {"left", "right"}
    bridged = dataclasses.replace(
        mesh, faces=np.vstack([mesh.faces, [[0, 1, mesh.vertex_count - 1]]]),
        face_owner=mesh.face_owner + ("left",),
        face_material=mesh.face_material + ("gold",))
    with pytest.raises(DccContractError) as caught:
        pr.owner_of_vertex(bridged)
    assert "owner" in str(caught.value) and "left" in str(caught.value) \
        and "right" in str(caught.value)


def test_components_by_owner_counts_shells_per_owner():
    assert pr.components_by_owner(_load("two_owners")) == {"left": 1, "right": 1}
    assert pr.components_by_owner(_load("seamed_body")) == {"body": 1}


# ================================================================ dihedral

def test_the_fold_region_has_a_90_degree_dihedral_and_the_flat_sheet_none():
    mesh = _load("folded_cuff")
    crease = set(FIXTURES["folded_cuff"]["regions"]["fold"]["cuff_fold"])
    assert pr.max_dihedral_deg(mesh, crease) == pytest.approx(90.0, abs=1e-6)
    flat = {v for v in range(mesh.vertex_count) if mesh.positions[v][0] < -0.3}
    assert pr.max_dihedral_deg(mesh, flat) == pytest.approx(0.0, abs=1e-6)


def test_max_dihedral_of_a_region_with_no_interior_edge_is_zero():
    mesh = _load("folded_cuff")
    assert pr.max_dihedral_deg(mesh, {0}) == 0.0
    assert pr.max_dihedral_deg(mesh, set()) == 0.0


# ======================================================= intersections

@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_no_fixture_self_intersects(fixture):
    assert pr.self_intersection_count(_load(fixture)) == 0


def test_two_crossing_triangles_count_once_and_touching_ones_do_not():
    crossing = pr.IndexedMesh(
        positions=np.asarray([[0, 0, 0], [2, 0, 0], [0, 2, 0],
                              [0.5, 0.5, -1], [1.0, 0.5, 1], [0.5, 1.0, 1]],
                             dtype=float),
        faces=np.asarray([[0, 1, 2], [3, 4, 5]]),
        face_owner=("a", "a"), face_material=("m", "m"))
    assert pr.self_intersection_count(crossing) == 1
    # sharing a vertex is adjacency, not intersection
    adjacent = pr.IndexedMesh(
        positions=np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                             dtype=float),
        faces=np.asarray([[0, 1, 2], [0, 1, 3]]),
        face_owner=("a", "a"), face_material=("m", "m"))
    assert pr.self_intersection_count(adjacent) == 0
    # coplanar overlap is NOT counted (documented limitation)
    coplanar = pr.IndexedMesh(
        positions=np.asarray([[0, 0, 0], [2, 0, 0], [0, 2, 0],
                              [0.5, 0.5, 0], [2.5, 0.5, 0], [0.5, 2.5, 0]],
                             dtype=float),
        faces=np.asarray([[0, 1, 2], [3, 4, 5]]),
        face_owner=("a", "a"), face_material=("m", "m"))
    assert pr.self_intersection_count(coplanar) == 0
    # far apart: pruned by the bounding boxes
    apart = dataclasses.replace(
        crossing, positions=np.vstack([crossing.positions[:3],
                                       crossing.positions[3:] + [10, 0, 0]]))
    assert pr.self_intersection_count(apart) == 0


def test_a_spike_pushed_through_the_blob_intersects():
    mesh = _load("broad_surface")
    positions = mesh.positions.copy()
    source = int(np.argmax(positions[:, 0]))
    target = int(np.argmax(-positions[:, 0] + positions[:, 1]))
    positions[source] = positions[target] * 1.15
    pierced = dataclasses.replace(mesh, positions=positions)
    assert pr.self_intersection_count(pierced) > 0


# ============================================================ the map

def test_open_boundaries_are_locked_by_default_and_border_otherwise():
    mesh, built = _map("interface_ring")
    rings = FIXTURES["interface_ring"]["boundary_loops"]
    wrist = set(FIXTURES["interface_ring"]["regions"]["frozen"]["wrist_interface"])
    assert wrist == set(rings[0])
    assert set(built.vertices_of(pr.LOCKED)) == set(rings[0]) | set(rings[1])
    assert built.vertices_of(pr.BORDER) == []
    assert built.lock_boundaries is True
    assert built.counts()[pr.LOCKED] == 64
    assert built.counts()[pr.FREE] == mesh.vertex_count - 64

    _mesh, unlocked = _map("interface_ring", lock_boundaries=False)
    assert set(unlocked.vertices_of(pr.LOCKED)) == wrist
    assert set(unlocked.vertices_of(pr.BORDER)) == set(rings[1])


def test_classes_take_the_strongest_membership():
    mesh = _load("seamed_body")
    seams = pr.seam_vertices(mesh)
    some_seam = sorted(seams)[:5]
    built = pr.build_protection(mesh, frozen_regions={"ring": set(some_seam[:2])},
                                priority_regions={"soft": set(some_seam[2:])})
    classes = built.classes
    assert all(classes[v] == pr.LOCKED for v in some_seam[:2])
    assert all(classes[v] == pr.SEAM for v in some_seam[2:])      # seam beats priority
    assert all(classes[v] == pr.SEAM for v in seams - set(some_seam))
    others = set(range(mesh.vertex_count)) - seams
    assert all(classes[v] == pr.FREE for v in others)


def test_the_mole_is_priority_and_the_crease_is_a_fold():
    mesh, built = _map("broad_surface")
    mole = set(FIXTURES["broad_surface"]["regions"]["priority"]["mole"])
    assert set(built.vertices_of(pr.PRIORITY)) == mole
    assert built.priority_regions == {"mole": tuple(sorted(mole))}
    _mesh, folded = _map("folded_cuff")
    fold = folded.fold_regions["cuff_fold"]
    assert fold["min_dihedral_deg"] == 60.0
    assert fold["input_max_dihedral_deg"] == pytest.approx(90.0, abs=1e-6)
    assert list(fold["vertices"]) == FIXTURES["folded_cuff"]["regions"]["fold"]["cuff_fold"]


def test_build_refuses_bad_regions():
    mesh = _load("broad_surface")
    with pytest.raises(DccContractError, match="out of range"):
        pr.build_protection(mesh, frozen_regions={"x": {mesh.vertex_count}},
                            priority_regions={})
    with pytest.raises(DccContractError, match="name"):
        pr.build_protection(mesh, frozen_regions={"": {1}}, priority_regions={})
    with pytest.raises(DccContractError, match="empty"):
        pr.build_protection(mesh, frozen_regions={"x": set()}, priority_regions={})
    with pytest.raises(DccContractError, match="fold"):
        # a "fold" on the flat part of the sheet is not folded in the input
        sheet = _load("folded_cuff")
        flat = {v for v in range(sheet.vertex_count) if sheet.positions[v][0] < -0.3}
        pr.build_protection(sheet, frozen_regions={}, priority_regions={},
                            fold_regions={"nope": flat})
    with pytest.raises(DccContractError, match="owner"):
        bridged = _load("two_owners")
        bridged = dataclasses.replace(
            bridged, faces=np.vstack([bridged.faces, [[0, 1, bridged.vertex_count - 1]]]),
            face_owner=bridged.face_owner + ("left",),
            face_material=bridged.face_material + ("gold",))
        pr.build_protection(bridged, frozen_regions={}, priority_regions={})


def test_the_map_round_trips_through_its_document():
    for fixture in sorted(FIXTURES):
        _mesh, built = _map(fixture)
        document = built.to_document()
        text = json.dumps(document)
        again = pr.ProtectionMap.from_document(json.loads(text))
        assert again == built
        assert document["schema"] == pr.PROTECTION_SCHEMA
        assert document["counts"] == built.counts()
    with pytest.raises(DccContractError):
        pr.ProtectionMap.from_document({"schema": "other"})


# ============================================================ the walls

@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_an_identical_output_raises_no_wall(fixture):
    mesh, built = _map(fixture)
    report = pr.measure_preservation(built, mesh, mesh, locked_tolerance=1e-4,
                                     priority_tolerance=1e-2)
    assert report.walls == []
    assert report.measurements["locked_checked"] == built.counts()[pr.LOCKED]
    assert report.measurements["self_intersections"] == (0, 0)
    assert report.measurements["accumulated_error"]["max"] == 0.0
    assert pr.verify_protection(built, mesh, mesh, locked_tolerance=1e-4,
                                priority_tolerance=1e-2) == []


def test_wall_protected_moved():
    mesh = _load("interface_ring")
    wrist = FIXTURES["interface_ring"]["regions"]["frozen"]["wrist_interface"]
    after = _moved(mesh, wrist[:3], (0.0, 0.0, 0.01))
    walls = _walls("interface_ring", after)
    assert "[protected-moved]" in _tags(walls)
    moved = next(w for w in walls if w.startswith("[protected-moved]"))
    assert "3 of 64" in moved and "wrist_interface" in moved
    # the ring's vertices moved, so the ring is also no longer met: crack
    assert "[crack]" in _tags(walls)
    # a tolerance that covers the shift clears both
    assert _walls("interface_ring", after, locked_tolerance=0.02) == []


def test_wall_protected_moved_names_the_region_for_an_interior_lock():
    mesh = _load("broad_surface")
    mole = FIXTURES["broad_surface"]["regions"]["priority"]["mole"]
    built = pr.build_protection(mesh, frozen_regions={"jewel": set(mole)},
                                priority_regions={})
    after = _moved(mesh, mole[:1], (0.02, 0.0, 0.0))
    walls = pr.verify_protection(built, mesh, after, locked_tolerance=1e-4,
                                 priority_tolerance=1e-2)
    assert _tags(walls) == {"[protected-moved]"}
    assert "jewel" in walls[0] and "1 of 7" in walls[0]


def test_wall_crack_on_a_closed_component():
    mesh = _load("broad_surface")
    keep = np.ones(mesh.face_count, dtype=bool)
    keep[500] = False
    after = dataclasses.replace(
        mesh, faces=mesh.faces[keep],
        face_owner=tuple(o for o, k in zip(mesh.face_owner, keep) if k),
        face_material=tuple(m for m, k in zip(mesh.face_material, keep) if k))
    walls = _walls("broad_surface", after)
    assert "[crack]" in _tags(walls)
    crack = next(w for w in walls if w.startswith("[crack]"))
    assert "3 new boundary edge" in crack and "closed" in crack


def test_wall_crack_inside_an_open_component_and_a_lost_ring():
    mesh = _load("interface_ring")
    keep = np.ones(mesh.face_count, dtype=bool)
    keep[600] = False
    after = dataclasses.replace(
        mesh, faces=mesh.faces[keep],
        face_owner=mesh.face_owner[:-1], face_material=mesh.face_material[:-1])
    walls = _walls("interface_ring", after)
    assert "[crack]" in _tags(walls)
    assert "[protected-moved]" not in _tags(walls)
    # a ring whose vertices are all gone: drop the whole z=0 ring's faces
    ring = set(FIXTURES["interface_ring"]["regions"]["frozen"]["wrist_interface"])
    keep = np.asarray([not (set(f) & ring) for f in mesh.faces.tolist()])
    used = sorted({v for f in mesh.faces[keep].tolist() for v in f})
    remap = {v: i for i, v in enumerate(used)}
    shorter = pr.IndexedMesh(
        positions=mesh.positions[used],
        faces=np.asarray([[remap[v] for v in f] for f in mesh.faces[keep].tolist()]),
        face_owner=tuple(o for o, k in zip(mesh.face_owner, keep) if k),
        face_material=tuple(m for m, k in zip(mesh.face_material, keep) if k))
    walls = _walls("interface_ring", shorter)
    assert {"[crack]", "[protected-moved]"} <= _tags(walls)
    assert any("32 of 64" in w for w in walls)


def test_wall_owner_merged_by_relabel_and_by_a_bridging_face():
    mesh = _load("two_owners")
    relabelled = dataclasses.replace(mesh, face_owner=("left",) * mesh.face_count)
    walls = _walls("two_owners", relabelled)
    assert "[owner-merged]" in _tags(walls)
    assert "right" in " ".join(walls)
    bridged = dataclasses.replace(
        mesh, faces=np.vstack([mesh.faces, [[0, 1, mesh.vertex_count - 1]]]),
        face_owner=mesh.face_owner + ("left",),
        face_material=mesh.face_material + ("gold",))
    walls = _walls("two_owners", bridged)
    assert "[owner-merged]" in _tags(walls)
    assert "two owners" in " ".join(walls) or "2 owners" in " ".join(walls)


def test_wall_owner_merged_when_an_owner_loses_a_shell():
    mesh = _load("two_owners")
    right = [i for i, o in enumerate(mesh.face_owner) if o == "right"]
    keep = np.ones(mesh.face_count, dtype=bool)
    keep[right] = False
    after = dataclasses.replace(
        mesh, faces=mesh.faces[keep],
        face_owner=tuple(o for o, k in zip(mesh.face_owner, keep) if k),
        face_material=tuple(m for m, k in zip(mesh.face_material, keep) if k))
    walls = _walls("two_owners", after)
    assert "[owner-merged]" in _tags(walls)
    assert any("right" in w and "0" in w for w in walls)


def test_wall_material_changed_by_relabel_and_by_share_drift():
    mesh = _load("seamed_body")
    dropped = dataclasses.replace(
        mesh, face_material=tuple("skin" for _m in mesh.face_material))
    walls = _walls("seamed_body", dropped)
    assert "[material-changed]" in _tags(walls)
    assert "cloth" in " ".join(walls)
    # the pairs survive but 15% of the cloth faces became skin
    materials = list(mesh.face_material)
    cloth = [i for i, m in enumerate(materials) if m == "cloth"]
    for i in cloth[: int(0.15 * mesh.face_count)]:
        materials[i] = "skin"
    drifted = dataclasses.replace(mesh, face_material=tuple(materials))
    walls = _walls("seamed_body", drifted)
    assert _tags(walls) == {"[material-changed]"}
    assert "share" in walls[0]
    assert _walls("seamed_body", drifted, material_share_tolerance=0.2) == []


def test_wall_intersections_increased():
    mesh = _load("broad_surface")
    positions = mesh.positions.copy()
    source = int(np.argmax(positions[:, 0]))
    target = int(np.argmax(-positions[:, 0] + positions[:, 1]))
    positions[source] = positions[target] * 1.15
    walls = _walls("broad_surface", dataclasses.replace(mesh, positions=positions))
    assert "[intersections-increased]" in _tags(walls)
    assert any(re.search(r"\d+ > 0", w) for w in walls)


def test_wall_priority_lost():
    mesh = _load("broad_surface")
    mole = FIXTURES["broad_surface"]["regions"]["priority"]["mole"]
    centre = mesh.positions[mole].mean(axis=0)
    apex = mole[int(np.argmax(np.linalg.norm(mesh.positions[mole] - centre, axis=1)))]
    positions = mesh.positions.copy()
    positions[apex] = np.mean([mesh.positions[v] for v in mole if v != apex], axis=0)
    walls = _walls("broad_surface", dataclasses.replace(mesh, positions=positions))
    assert "[priority-lost]" in _tags(walls)
    assert any("mole" in w and "1 of 7" in w for w in walls)
    # a priority vertex may move a LITTLE: within tolerance is no wall
    nudged = _moved(mesh, [apex], (0.0, 0.0, 0.005))
    assert "[priority-lost]" not in _tags(_walls("broad_surface", nudged))


def test_wall_fold_flattened():
    mesh = _load("folded_cuff")
    crease = FIXTURES["folded_cuff"]["regions"]["fold"]["cuff_fold"]
    positions = mesh.positions.copy()
    neighbours: dict[int, set[int]] = {}
    for face in mesh.faces.tolist():
        for v in face:
            neighbours.setdefault(v, set()).update(face)
    for v in crease:
        others = [u for u in neighbours[v] if u != v and u not in crease]
        positions[v] = mesh.positions[others].mean(axis=0)
    flattened = dataclasses.replace(mesh, positions=positions)
    walls = _walls("folded_cuff", flattened)
    assert "[fold-flattened]" in _tags(walls)
    fold = next(w for w in walls if w.startswith("[fold-flattened]"))
    assert "cuff_fold" in fold and "60" in fold
    assert math.isclose(float(re.search(r"input (\d+\.\d+)", fold).group(1)), 90.0, abs_tol=0.01)


def test_accumulated_error_is_vertex_to_vertex():
    mesh = _load("two_owners")
    same = pr.accumulated_error(mesh, mesh)
    assert same["max"] == 0.0 and same["mean"] == 0.0
    assert same["kind"] == "nearest-vertex"
    moved = _moved(mesh, [0], (0.0, 0.0, 0.05))
    error = pr.accumulated_error(mesh, moved)
    assert error["max"] == pytest.approx(0.05, abs=1e-9)
    assert 0.0 < error["mean"] < 0.05
    assert error["relative_max"] == pytest.approx(0.05 / error["bbox_diagonal"])


def test_every_wall_is_collected_in_one_pass():
    """Cracked, merged and drifted at once: one list, every tag."""
    mesh = _load("two_owners")
    positions = mesh.positions.copy() * 1.5
    keep = np.ones(mesh.face_count, dtype=bool)
    keep[10] = False
    after = dataclasses.replace(
        mesh, positions=positions, faces=mesh.faces[keep],
        face_owner=("left",) * int(keep.sum()),
        face_material=tuple(m for m, k in zip(mesh.face_material, keep) if k))
    walls = _walls("two_owners", after)
    assert {"[crack]", "[owner-merged]", "[material-changed]"} <= _tags(walls)


def test_verify_refuses_a_map_built_for_another_mesh():
    mesh, built = _map("two_owners")
    other = _load("seamed_body")
    with pytest.raises(DccContractError, match="another mesh"):
        pr.verify_protection(built, other, other, locked_tolerance=1e-4,
                             priority_tolerance=1e-2)


# ============================================================= the source

def test_the_module_never_launches_and_never_touches_blender():
    source = inspect.getsource(pr)
    for forbidden in ("subprocess", "Popen", "os.system", "import bpy",
                      "from bpy", "shutil.which", "WriterLease"):
        assert forbidden not in source, forbidden
    assert not re.search(r"\bbpy\b", source)
    assert "bpy" not in sys.modules
    text = (pr.__doc__ or "").lower()
    assert "post hoc" in text or "after the fact" in text
    assert "-slb" in text
