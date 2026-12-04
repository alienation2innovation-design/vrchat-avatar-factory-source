"""Facial interior/lid READ-ONLY probe: pure geometry helpers (no bpy), refusals, and the host launcher's protocol. Blender is not run here;
what the probe reports on the real 28fc7569 blend is root's run."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from blender_scripts.qa import facial_interior_probe as pr
from tools.af import facial_finish_dev as dev

REPO = Path(__file__).resolve().parents[3]
SCRIPT = (REPO / "blender_scripts" / "qa" / "facial_interior_probe.py").read_text(encoding="utf-8")


def disc(n=8):
    """A flagged fan disc (centre 0, inner ring 1..n) inside an unflagged outer ring (n+1..2n). Returns face_verts, flags."""
    faces, flags = [], []
    for i in range(n):
        a, b = 1 + i, 1 + (i + 1) % n
        faces.append([0, a, b])
        flags.append(True)
    for i in range(n):
        a, b = 1 + i, 1 + (i + 1) % n
        faces.append([a, b, n + 1 + (i + 1) % n, n + 1 + i])
        flags.append(False)
    return faces, flags


def test_components_are_edge_connected_and_never_cross_an_unflagged_face():
    faces, flags = disc()
    assert [len(c) for c in pr.components(faces, flags)] == [8]
    # a second flagged patch far away is a second component
    faces2 = faces + [[100, 101, 102], [101, 102, 103]]
    flags2 = flags + [True, True]
    assert sorted(len(c) for c in pr.components(faces2, flags2)) == [2, 8]
    # two flagged triangles that touch ONLY at a vertex are two components (edge connectivity, not vertex)
    assert len(pr.components([[0, 1, 2], [2, 3, 4]], [True, True])) == 2


def test_boundary_loop_is_one_ordered_cycle_or_refused():
    faces, flags = disc()
    loop = pr.boundary_loop(faces, flags, pr.components(faces, flags)[0])
    assert sorted(loop) == list(range(1, 9)) and len(loop) == 8
    assert all(abs(loop[(i + 1) % 8] - loop[i]) in (1, 7) for i in range(8)), "consecutive vertices are neighbours on the ring"
    with pytest.raises(pr.ProbeRefused, match="no boundary"):
        pr.boundary_loop([[0, 1, 2]], [True], [0])
    # two cycles: a flagged annulus between two unflagged regions has an inner AND an outer boundary
    ring_faces = [[1, 2, 10, 9], [2, 3, 11, 10], [3, 4, 12, 11], [4, 1, 9, 12],            # flagged annulus
                  [1, 2, 6, 5], [2, 3, 7, 6], [3, 4, 8, 7], [4, 1, 5, 8],                  # inner unflagged
                  [9, 10, 14, 13], [10, 11, 15, 14], [11, 12, 16, 15], [12, 9, 13, 16]]    # outer unflagged
    flags_r = [True] * 4 + [False] * 8
    with pytest.raises(pr.ProbeRefused, match="more than one cycle"):
        pr.boundary_loop(ring_faces, flags_r, [0, 1, 2, 3])


def ellipse(n, a=1.0, b=0.4, phase=0.0):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False) + phase
    return np.c_[a * np.cos(t), b * np.sin(t), np.zeros(n)]


def test_corners_are_the_unique_farthest_pair_and_a_tie_is_refused():
    pts = ellipse(16)
    i, j = pr.corners(pts)
    assert {i, j} == {0, 8}
    with pytest.raises(pr.ProbeRefused, match="not unique"):
        pr.corners(ellipse(16, a=1.0, b=1.0))                      # a circle: every antipodal pair ties


def test_arcs_split_between_corners_and_both_run_corner_a_to_corner_b():
    pts = ellipse(16)
    loop = list(range(100, 116))
    fwd, back = pr.arcs(loop, pts)
    assert fwd[0] == back[0] and fwd[-1] == back[-1] and len(fwd) + len(back) == 18
    assert set(fwd) & set(back) == {fwd[0], fwd[-1]}


def test_arclength_pairing_measures_the_gap_between_unequal_vertex_counts():
    """The mismatch that makes a closed blink serrated: 5 upper vs 9 lower vertices on the SAME curve pair to ~0 gap; an offset curve pairs to the offset."""
    s = np.linspace(0, 1, 9)
    lower = np.c_[s * 2 - 1, np.zeros(9), np.zeros(9)]
    su = np.linspace(0, 1, 5)
    upper_same = np.c_[su * 2 - 1, np.zeros(5), np.zeros(5)]
    gaps = [g for _, g in pr.pair_by_arclength(upper_same, lower)]
    assert max(gaps) < 1e-9 and len(gaps) == 5
    raised = upper_same + np.array([0, 0, 0.0012])
    assert [round(g, 6) for _, g in pr.pair_by_arclength(raised, lower)] == [0.0012] * 5
    params = [p for p, _ in pr.pair_by_arclength(raised, lower)]
    assert params[0] == 0.0 and params[-1] == pytest.approx(1.0)


def test_ring_levels_count_edge_hops_from_the_rim_and_refuse_unreachable_vertices():
    faces, flags = disc()
    comp = pr.components(faces, flags)[0]
    edges = {(min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)])) for f in faces for k in range(len(f))}
    verts = sorted({v for fi in comp for v in faces[fi]})
    lv = pr.ring_levels(verts, edges, list(range(1, 9)))
    assert lv[0] == 1 and all(lv[v] == 0 for v in range(1, 9))
    with pytest.raises(pr.ProbeRefused, match="not reachable"):
        pr.ring_levels(verts + [99], edges, list(range(1, 9)))


def test_sphere_fit_recovers_centre_and_radius():
    rng = np.random.default_rng(3)
    d = rng.normal(size=(200, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    c, r, rms, worst = pr.sphere_fit(np.array([1.0, 2.0, 3.0]) + 0.0115 * d)
    assert np.allclose(c, [1, 2, 3], atol=1e-9) and r == pytest.approx(0.0115) and rms < 1e-9 and worst < 1e-9


def test_classification_needs_three_components_a_clear_mouth_and_opposite_sided_eyes():
    ok = pr.classify([[0, 0, 1.5], [0.03, 0, 1.62], [-0.03, 0, 1.62]], [0.0, 0.03, -0.03])
    assert ok == {"mouth": 0, "eye_left_positive_x": 1, "eye_right_negative_x": 2}
    with pytest.raises(pr.ProbeRefused, match="exactly 3"):
        pr.classify([[0, 0, 1.5]] * 4, [0, 1, 2, 3])
    with pytest.raises(pr.ProbeRefused, match="same side"):
        pr.classify([[0, 0, 1.5], [0.03, 0, 1.62], [0.04, 0, 1.62]], [0.0, 0.03, 0.04])
    with pytest.raises(pr.ProbeRefused, match="ambiguous"):
        pr.classify([[0, 0, 1.5], [0.03, 0, 1.5], [-0.03, 0, 1.62]], [0.0, 0.03, -0.03])


def test_digest_is_deterministic_and_sensitive():
    a = np.arange(12, dtype=np.float64).reshape(4, 3)
    assert pr.digest(a) == pr.digest(a.copy()) and pr.digest(a) != pr.digest(a + 1e-3)


# ---------------------------------------------------------------------------------------------------- the Blender script itself

def _ast_facts(source=None):
    """What the probe's CODE (AST, not prose) calls, imports and assigns."""
    import ast
    tree = ast.parse(SCRIPT if source is None else source)
    calls, imports, attr_assigns, bpy_chains = set(), set(), [], set()

    def chain(node):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(node.id)
        return ".".join(reversed(parts))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            calls.add(chain(node.func) if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", ""))
        elif isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module or "")
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            attr_assigns += [chain(t) for t in targets if isinstance(t, ast.Attribute)]
        if isinstance(node, ast.Attribute):
            bpy_chains.add(chain(node))
    return calls, imports, attr_assigns, bpy_chains


def test_the_probe_code_never_saves_or_mutates_by_ast():
    calls, imports, attr_assigns, chains = _ast_facts()
    assert "bpy.ops.wm.open_mainfile" in calls, "the source is opened (read)"
    for name in calls:
        leaf = name.rsplit(".", 1)[-1]
        assert leaf not in {"save_mainfile", "save_as_mainfile", "write_mainfile", "foreach_set", "remove", "new", "update", "unlink", "link", "clear", "save", "write"} or name in {
            "out.write_text", "h.update", "sys.stderr.write"}, name                          # only the JSON report write and hashlib update
    assert [c for c in calls if c.startswith("bpy.ops.")] == ["bpy.ops.wm.open_mainfile"], "no other operator is called"
    assert "bmesh" not in imports and not any(i.startswith("bmesh") for i in imports)
    assert attr_assigns == [], "no attribute assignment anywhere (nothing is written to Blender data): %s" % attr_assigns
    assert not any(c.startswith("bpy.data.") and c.rsplit(".", 1)[-1] in {"remove", "new", "load", "write"} for c in chains)


def test_the_ast_check_bites_on_a_mutating_script():
    nl = chr(10)
    marker = "    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)"
    assert marker in SCRIPT
    bad = SCRIPT.replace(marker, marker + nl + "    bpy.ops.wm.save_mainfile()" + nl + "    body.name = 'x'")
    calls, _, attr_assigns, _ = _ast_facts(bad)
    assert "bpy.ops.wm.save_mainfile" in calls and "body.name" in attr_assigns


def test_the_probe_declares_its_frame_ids_and_named_refusals():
    for refusal in ("carries no `lb_interior` attribute", "expected FACE/INT", "need exactly one", "required shape key", "eye bone", "more than one armature", "do not separate in world z",
                    "authorization is bound to different inputs", "is not the spec's"):
        assert refusal in SCRIPT, refusal
    assert '"world": "Blender world, Z up' in SCRIPT and '"matrix_world"' in SCRIPT and "scale_length" in SCRIPT
    for field in ("rim_loop_vertex_ids", "upper_arc_vertex_ids", "lower_arc_vertex_ids", "corner_vertex_ids", "face_indices_sha256", "interior_vertex_ids_sha256", "apex_vertex_ids",
                  "delta_sha256", "vertices_local_external", "eye_sphere_world", "material_index_faces", "has_custom_normals", "sharp_edges", "inventory", "paired_gap"):
        assert field in SCRIPT, field
    assert "PROBE REFUSED" in SCRIPT and "raise SystemExit(17)" in SCRIPT


def test_no_fallback_is_behavioural_a_missing_or_ambiguous_fact_stops_the_helpers():
    """The no-fallback guarantee is the helpers' refusals (above): missing boundary, multi-cycle boundary, tied corners, wrong component count, same-side eyes,
    ambiguous mouth, unreachable ring vertices. Here: an eye pair that a mirror/fraction fallback would have accepted is REFUSED, and arcs that do not separate."""
    with pytest.raises(pr.ProbeRefused):
        pr.classify([[0, 0, 1.5], [0.03, 0, 1.62], [0.031, 0, 1.62]], [0.0, 0.03, 0.031])       # would "mirror" the second eye; refused instead
    with pytest.raises(pr.ProbeRefused):
        pr.classify([[0, 0, 1.5], [0.03, 0, 1.62]], [0.0, 0.03])                                 # a missing socket is not synthesised
    with pytest.raises(pr.ProbeRefused):
        pr.corners(ellipse(12, 1.0, 1.0))
    with pytest.raises(pr.ProbeRefused):
        pr.arc_params(np.zeros((3, 3)))                                                            # a zero-length arc has no parameterisation


# ---------------------------------------------------------------------------------------------------- the host launcher

GOOD = {"source_sha256": "a" * 64, "writer_iteration": "it1", "body_object": "Beeruz_Body", "eye_objects": {"Left": "LeftEye", "Right": "RightEye"},
        "eye_bones": {"Left": "LeftEye", "Right": "RightEye"}}


@pytest.mark.parametrize("mutate", [
    lambda s: s.pop("writer_iteration"), lambda s: s.pop("eye_bones"), lambda s: s["eye_objects"].pop("Right"), lambda s: s["eye_bones"].update(Left=""),
    lambda s: s.update(body_object=""), lambda s: s.update(source_sha256="abc"), lambda s: s["eye_objects"].update(Extra="x"),
])
def test_a_spec_must_declare_every_name(mutate):
    import copy
    s = copy.deepcopy(GOOD)
    mutate(s)
    with pytest.raises(ValueError):
        dev.validate_spec(s)
    assert dev.validate_spec(copy.deepcopy(GOOD))


def _setup(tmp_path, **over):
    src = tmp_path / "c.blend"
    src.write_bytes(b"blend-bytes")
    spec = dict(GOOD, source_sha256=hashlib.sha256(b"blend-bytes").hexdigest())
    spec.update(over)
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec), encoding="utf-8")
    return src, sp


def _fakes(writer_iteration="it1", report=None, returncode=0, calls=None):
    calls = calls if calls is not None else []

    def require_open(repo, product, expect):
        calls.append(("require_open", expect))
        return {"iteration_id": writer_iteration}

    def run(script, args, **kw):
        calls.append(("run", Path(script).name, args, kw["stage"], kw["launcher"]))
        if report is not None:
            Path(args[args.index("--out") + 1]).write_text(json.dumps(report), encoding="utf-8")
        return {"stage": kw["stage"], "returncode": returncode}

    return dict(run=run, require_open=require_open, headroom=lambda: {"free_gib": 50.0}, admit=lambda free: (True, "ok")), calls


def test_probe_checks_authority_before_and_after_and_binds_the_authorization(tmp_path, capsys):
    src, sp = _setup(tmp_path)
    fakes, calls = _fakes(report={"status": "PROBE_OK"})
    out = tmp_path / "run1"
    assert dev.probe(src, sp, out, **fakes) == 0
    assert [c[0] for c in calls] == ["require_open", "run", "require_open"]
    assert calls[1][1] == "facial_interior_probe.py" and calls[1][3] == "facial_interior_probe" and calls[1][4] == "tools/af/facial_finish_dev.py"
    auth = json.loads((out / "authorization.json").read_text(encoding="utf-8"))
    assert auth["mode"] == "READ_ONLY_PROBE" and auth["iteration_id"] == "it1" and auth["source_sha256"] == GOOD["source_sha256"].replace("a" * 64, hashlib.sha256(b"blend-bytes").hexdigest())
    assert json.loads((out / "launch.json").read_text(encoding="utf-8"))["report_status"] == "PROBE_OK"


def test_probe_refuses_wrong_source_wrong_writer_existing_out_and_a_success_without_a_report(tmp_path):
    src, sp = _setup(tmp_path, source_sha256="b" * 64)
    fakes, calls = _fakes(report={"status": "PROBE_OK"})
    with pytest.raises(ValueError, match="Source hash mismatch"):
        dev.probe(src, sp, tmp_path / "o1", **fakes)
    assert not calls and not (tmp_path / "o1").exists(), "nothing ran and nothing was created"
    src, sp = _setup(tmp_path)
    fakes, _ = _fakes(writer_iteration="other", report={"status": "PROBE_OK"})
    with pytest.raises(ValueError, match="Wrong writer iteration"):
        dev.probe(src, sp, tmp_path / "o2", **fakes)
    (tmp_path / "o3").mkdir()
    with pytest.raises(FileExistsError):
        dev.probe(src, sp, tmp_path / "o3", **_fakes(report={"status": "PROBE_OK"})[0])
    fakes, _ = _fakes(report=None, returncode=0)
    assert dev.probe(src, sp, tmp_path / "o4", **fakes) == 3, "exit 0 with no PROBE_OK report is not a pass"
    fakes, _ = _fakes(report={"status": "RUNNING"}, returncode=0)
    assert dev.probe(src, sp, tmp_path / "o5", **fakes) == 3
    fakes, _ = _fakes(report=None, returncode=17)
    assert dev.probe(src, sp, tmp_path / "o6", **fakes) == 17


def test_the_probe_subcommand_runs_the_read_only_probe_script():
    text = (REPO / "tools" / "af" / "facial_finish_dev.py").read_text(encoding="utf-8")
    assert 'add_parser("probe"' in text
    assert dev.PROBE.name == "facial_interior_probe.py" and dev.PROBE.is_file()
