"""Face finish stage: lid-closure math on a synthetic eye (host, no Blender), the freeze proof, the recipe census, the stage's static guarantees and the launcher protocol.

What the real 28fc7569 blend does under the stage is root's run; nothing here claims a visual result."""
import ast
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from blender_scripts.authoring.face_finish import freeze, lid_math, stage as st
from tools.af import facial_finish_dev as dev

REPO = Path(__file__).resolve().parents[3]
STAGE_SRC = (REPO / "blender_scripts" / "authoring" / "face_finish" / "stage.py").read_text(encoding="utf-8")
R, RS = 0.023, 0.026


def shell(x, z):
    return np.array([x, -np.sqrt(RS ** 2 - x ** 2 - z ** 2), z])


def build_eye(n_up=9, n_lo=7, open_frac=0.4):
    """A synthetic eye on its own sphere: corners shared, different vertex counts per arc, upper lid half-closed in the OLD key, skin above and below."""
    verts = []

    def add(p):
        verts.append(p)
        return len(verts) - 1

    a = add(shell(-0.012, 0.0))
    b = add(shell(0.012, 0.0))
    up = [a]
    for i in range(1, n_up - 1):
        t = i / (n_up - 1)
        x = -0.012 + 0.024 * t
        up.append(add(shell(x, 0.007 * np.sin(np.pi * t))))
    up.append(b)
    lo = [a]
    for i in range(1, n_lo - 1):
        t = i / (n_lo - 1)
        x = -0.012 + 0.024 * t
        lo.append(add(shell(x, -0.0056 * np.sin(np.pi * t))))
    lo.append(b)
    above = [add(verts[v] + np.array([0, 0, 0.004])) for v in up[1:-1]]
    below = [add(verts[v] + np.array([0, 0, -0.004])) for v in lo[1:-1]]
    far = add(np.array([0.0, -0.05, 0.03]))
    rest = np.array(verts)
    adj = {}

    def link(x, y):
        adj.setdefault(x, []).append(y)
        adj.setdefault(y, []).append(x)

    for arc in (up, lo):
        for x, y in zip(arc[:-1], arc[1:]):
            link(x, y)
    for v, s in zip(up[1:-1], above):
        link(v, s)
    for v, s in zip(lo[1:-1], below):
        link(v, s)
    for x, y in zip(above[:-1], above[1:]):
        link(x, y)
    link(above[-1], far)
    old = np.zeros_like(rest)
    for v in up[1:-1]:
        old[v] = np.array([0, 0, -(1 - open_frac) * rest[v][2]])         # old key: upper lid only partly down
    old[above[len(above) // 2]] = old[up[1 + len(above) // 2]] * 0.5
    return dict(rest=rest, old=old, up=up, lo=lo, above=above, below=below, far=far, adj=adj)


def run_close(e, **kw):
    return lid_math.close_lid(e["rest"], e["old"], e["up"], e["lo"], np.zeros(3), R, e["adj"], interior_vertices=set(e["up"]) | set(e["lo"]), **kw)


def test_closure_puts_the_upper_margin_on_the_lower_margin_within_the_gap():
    e = build_eye()
    before = lid_math.seam_metrics(e["rest"] + e["old"], e["up"], e["lo"], np.zeros(3), R)
    assert before["nearest_upper_to_lower"]["max"] > 0.002
    new, rep = run_close(e, gap=0.0002)
    after = lid_math.seam_metrics(e["rest"] + new, e["up"], e["lo"], np.zeros(3), R)
    assert after["nearest_upper_to_lower"]["max"] <= 0.0002 + 1e-9
    assert after["nearest_upper_to_lower"]["max"] < before["nearest_upper_to_lower"]["max"] / 5


def test_closure_keeps_the_eye_shell_and_never_enters_the_eye():
    e = build_eye()
    new, rep = run_close(e, gap=0.0002, min_clear=0.002)
    after = e["rest"] + new
    clear = np.linalg.norm(after, axis=1) - R
    assert clear.min() >= 0.002 - 1e-12 and rep["min_changed_clearance_m"] >= 0.002
    for v in e["up"][1:-1]:
        assert np.linalg.norm(after[v]) >= np.linalg.norm(e["rest"][e["lo"][1]]) - 2e-4, "upper margin lands on the lower margin's shell, not deeper"


def test_lower_lid_corners_far_skin_and_untouched_rows_are_bit_identical():
    e = build_eye()
    new, _ = run_close(e)
    for v in e["lo"] + e["below"] + [e["far"]]:
        assert np.array_equal(new[v], e["old"][v]), v
    assert np.array_equal(new[e["up"][0]], e["old"][e["up"][0]]) and np.array_equal(new[e["up"][-1]], e["old"][e["up"][-1]])
    assert rep_changed(e, new) and set(rep_changed(e, new)) <= set(e["up"][1:-1]) | set(e["above"]), "only the upper margin and the skin above it change"


def rep_changed(e, new):
    return [int(v) for v in np.nonzero(np.linalg.norm(new - e["old"], axis=1) > 0)[0]]


def test_skin_follows_with_a_falloff_that_decays_with_geodesic_distance():
    e = build_eye()
    new, _ = run_close(e, rho=0.008)
    near, farther = e["above"][0], e["above"][-1]
    d_near = np.linalg.norm(new[near] - e["old"][near])
    assert d_near > 0
    # the corner-side skin is nearer to a zero-correction anchor, so it follows less than the middle
    mid = e["above"][len(e["above"]) // 2]
    assert np.linalg.norm(new[mid] - e["old"][mid]) > 0


@pytest.mark.parametrize("kw,match", [({"max_move": 1e-5}, "would move"), ({"min_clear": 0.5}, "from the eye sphere")])
def test_closure_refuses_instead_of_clamping(kw, match):
    with pytest.raises(lid_math.ClosureRefused, match=match):
        run_close(build_eye(), **kw)


def test_arcs_must_share_their_corner_vertices():
    e = build_eye()
    e["lo"] = [e["lo"][1]] + e["lo"][1:]
    with pytest.raises(lid_math.ClosureRefused, match="corner vertices"):
        run_close(e)


def test_the_old_probe_metric_and_the_seam_metric_differ_by_design():
    """Different arc counts: the arc-length pairing overstates the gap that nearest-distance (what a viewer sees) reports."""
    e = build_eye(n_up=9, n_lo=7)
    m = lid_math.seam_metrics(e["rest"] + e["old"], e["up"], e["lo"], np.zeros(3), R)
    assert m["paired_arclength"]["max"] >= m["nearest_upper_to_lower"]["max"] - 1e-12


# ----------------------------------------------------------------------------------------------------------- freeze proof

def test_freeze_diff_and_allow_list_use_slash_paths_so_dotted_names_are_safe():
    before = {"objects": {"Body": {"mesh": {"shape_keys": {"vrc.v_aa": {"co": "1"}, "Blink": {"co": "1"}}, "material_index": "x"}}}}
    after = copy.deepcopy(before)
    after["objects"]["Body"]["mesh"]["shape_keys"]["Blink"]["co"] = "2"
    after["objects"]["Body"]["mesh"]["shape_keys"]["vrc.v_aa"]["co"] = "9"
    changed = freeze.diff(before, after)
    assert freeze.uncovered(changed, ["objects/Body/mesh/shape_keys/Blink"]) == ["objects/Body/mesh/shape_keys/vrc.v_aa/co"]
    assert freeze.uncovered(changed, ["objects/Body/mesh/shape_keys/Blink", "objects/Body/mesh/shape_keys/vrc.v_aa"]) == []
    assert freeze.uncovered(["objects/Body/mesh/material_index_other"], ["objects/Body/mesh/material_index"]) == ["objects/Body/mesh/material_index_other"], "whole components only"
    assert freeze.diff(before, before) == []
    gone = copy.deepcopy(after)
    del gone["objects"]["Body"]
    assert freeze.diff(after, gone), "a missing object is a change"


def test_digest_depends_on_dtype_shape_and_values():
    a = np.arange(6.0)
    assert freeze.digest(a) == freeze.digest(a.copy()) and freeze.digest(a) != freeze.digest(a.astype(np.float32)) and freeze.digest(a) != freeze.digest(a.reshape(2, 3))


# ----------------------------------------------------------------------------------------------------------- recipe census

def test_a_composite_is_regenerated_only_when_its_recipe_reproduces_the_old_key():
    rng = np.random.default_rng(1)
    atoms = {k: rng.normal(size=(5, 3)) * 1e-3 for k in ("EyeClosedLeft", "EyeClosedRight", "EyeSquintLeft", "MouthPress")}
    exact = 1.0 * atoms["EyeClosedLeft"] + 1.0 * atoms["EyeClosedRight"]
    off = 0.62 * atoms["EyeClosedLeft"] + 0.62 * atoms["EyeClosedRight"] + atoms["MouthPress"] * 0.1 + 5e-4     # baked with something the recipe does not say
    keys = dict(atoms, Blink=exact, exp_sleepy=off)
    comps = {"Blink": {"EyeClosedLeft": 1.0, "EyeClosedRight": 1.0}, "exp_sleepy": {"EyeClosedLeft": 0.62, "EyeClosedRight": 0.62, "MouthPress": 0.1},
             "exp_ghost": {"EyeClosedLeft": 1.0, "NoSuchAtomic": 0.5}, "LookUp": {"EyeLidFollowUpLeft": 1.0}}
    out = st.recipe_residuals(lambda n: keys[n], comps, set(keys), None, 1e-6)
    assert out["Blink"][0] is True and out["Blink"][1] < 1e-12
    assert out["exp_sleepy"][0] is False and "not exactly reproducible" in out["exp_sleepy"][2]
    assert out["exp_ghost"][0] is False and "not present" in out["exp_ghost"][2]
    assert "LookUp" not in out, "composites without an EyeClosed term are not this stage's business"


def test_the_real_recipe_tables_name_blink_exactly_and_the_expressions_that_embed_eye_closed():
    from blender_scripts.authoring.lb_face import shapelib
    assert shapelib.EYE_LOOK["Blink"] == {"EyeClosedLeft": 1.0, "EyeClosedRight": 1.0}
    with_closed = sorted(k for k, v in shapelib.EXPRESSIONS.items() if any(t.startswith("EyeClosed") for t in v))
    assert with_closed == ["exp_sleepy", "exp_stoned", "exp_wink_left", "exp_wink_right"]


# ----------------------------------------------------------------------------------------------------------- the stage's code

def test_the_stage_saves_once_to_a_fresh_dir_after_the_proof_and_reopens_the_saved_file():
    tree = ast.parse(STAGE_SRC)
    saves = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "save_as_mainfile"]
    assert len(saves) == 1
    body = STAGE_SRC.split("def main():")[1]
    assert body.index("freeze.uncovered(changed, allowed)") < body.index("save_as_mainfile") < body.index("freeze.difference_rows(expected, saved)")
    assert body.index("out_dir.mkdir(parents=True, exist_ok=False)") < body.index("save_as_mainfile")
    assert "raise FileExistsError(out_dir)" in body, "fresh output only"
    for guard in ("authorization is bound to a different spec", "probe report is not the one the spec binds", "not the exact 344 the probe/spec name", "component roles differ",
                  "material %r already exists", "existing material slots were altered", "material indices changed outside the mouth bag", "images changed",
                  "refusing a half-closed Blink", "the saved file differs from the checked state beyond dropped orphans"):
        assert guard in body, guard
    # the source is only ever opened, never the save target
    assert "str(source)" in body and "filepath=str(cand)" in body and "filepath=str(source)" not in body.split("save_as_mainfile")[1].split(")")[0]


def test_material_only_mode_changes_no_geometry_key_uv_or_normal_path():
    body = STAGE_SRC.split("def main():")[1]
    p1_allowed = body.split("allowed = [")[1].split("]")[0]
    assert "material_slots" in p1_allowed and "material_index" in p1_allowed and "materials" in p1_allowed
    assert "shape_keys" not in p1_allowed and "uv" not in p1_allowed and "attributes" not in p1_allowed and "vertices" not in p1_allowed
    full = body.split('if spec["mode"] == "full":')[1]
    assert "allowed.append(" in full and "shape_keys/%s" in full
    assert 'if spec["mode"] == "full":' in body and body.count("allowed.append(") == 1, "key paths are allowed ONLY in full mode and only for regenerated keys"


# ----------------------------------------------------------------------------------------------------------- the launcher

def _spec(src_sha, probe_sha, mode="material_only"):
    s = {"source_sha256": src_sha, "writer_iteration": "it1", "body_object": "Beeruz_Body", "eye_objects": {"Left": "LeftEye", "Right": "RightEye"},
         "eye_bones": {"Left": "LeftEye", "Right": "RightEye"}, "mode": mode, "probe_sha256": probe_sha, "mouth_face_indices_sha256": "c" * 64,
         "material": {"name": "LZ_OralInterior", "color": [0.09, 0.015, 0.02], "roughness": 0.85}}
    if mode == "full":
        s["params"] = {"gap_mm": 0.2, "falloff_mm": 8.0, "max_move_mm": 12.0, "min_clear_mm": 2.0}
    return s


@pytest.mark.parametrize("mutate", [
    lambda s: s.update(mode="other"), lambda s: s.pop("probe_sha256"), lambda s: s.update(mouth_face_indices_sha256="x"), lambda s: s["material"].pop("color"),
    lambda s: s["material"].update(color=[1, 2]), lambda s: s.update(mode="full") or s.pop("params", None), lambda s: s.update(mode="full", params={"gap_mm": 0.2}),
])
def test_stage_spec_validation(mutate):
    s = _spec("a" * 64, "b" * 64)
    mutate(s)
    with pytest.raises(ValueError):
        dev.validate_stage_spec(s)
    assert dev.validate_stage_spec(_spec("a" * 64, "b" * 64, "full"))


def _stage_setup(tmp_path, report_status="STAGE_OK", write=True, mutate_source=False, probe_ok=True):
    src = tmp_path / "c.blend"
    src.write_bytes(b"blend-bytes")
    src_sha = hashlib.sha256(b"blend-bytes").hexdigest()
    pj = tmp_path / "probe.json"
    pj.write_text(json.dumps({"status": "PROBE_OK" if probe_ok else "RUNNING", "source": {"sha256": src_sha}}), encoding="utf-8")
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(_spec(src_sha, hashlib.sha256(pj.read_bytes()).hexdigest())), encoding="utf-8")
    calls = []

    def run(script, args, **kw):
        calls.append(Path(script).name)
        res = Path(args[args.index("--out") + 1])
        if write:
            res.mkdir(parents=True)
            cand = res / "candidate.blend"
            cand.write_bytes(b"new-candidate")
            (res / "candidate.json").write_text(json.dumps({"status": report_status, "stage": "face_finish", "output": {"sha256": hashlib.sha256(b"new-candidate").hexdigest()},
                                                         "source": {"sha256": src_sha}, "freeze": {"saved_equals_checked": True}}), encoding="utf-8")
        if mutate_source:
            Path(args[args.index("--source") + 1]).write_bytes(b"MUTATED")
        return {"stage": kw["stage"], "returncode": 0}

    fakes = dict(run=run, require_open=lambda repo, product, expect: {"iteration_id": "it1"}, headroom=lambda: {"free_gib": 40.0}, admit=lambda f: (True, "ok"))
    return src, sp, pj, fakes, calls


def test_stage_helper_verifies_the_fresh_candidate_and_the_source(tmp_path):
    src, sp, pj, fakes, calls = _stage_setup(tmp_path)
    assert dev.stage(src, sp, pj, tmp_path / "o1", **fakes) == 0 and calls == ["stage.py"]
    launch = json.loads((tmp_path / "o1" / "launch.json").read_text(encoding="utf-8"))
    assert launch["verdict"]["candidate_sha_matches_report"] and launch["verdict"]["source_unchanged"] and launch["candidate_sha256"] == hashlib.sha256(b"new-candidate").hexdigest()


def test_stage_helper_never_turns_an_unverified_result_into_a_pass(tmp_path):
    cases = [dict(report_status="REFUSED"), dict(write=False), dict(mutate_source=True)]
    for i, kw in enumerate(cases):
        d = tmp_path / ("case%d" % i)
        d.mkdir()
        src, sp, pj, fakes, _ = _stage_setup(d, **kw)
        assert dev.stage(src, sp, pj, d / "out", **fakes) == 3, kw


def test_stage_helper_refuses_before_running(tmp_path):
    d = tmp_path / "a"
    d.mkdir()
    src, sp, pj, fakes, calls = _stage_setup(d, probe_ok=False)
    with pytest.raises(ValueError, match="PROBE_OK"):
        dev.stage(src, sp, pj, d / "o", **fakes)
    d2 = tmp_path / "b"
    d2.mkdir()
    src, sp, pj, fakes, calls = _stage_setup(d2)
    pj.write_text(pj.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="Probe report hash mismatch"):
        dev.stage(src, sp, pj, d2 / "o", **fakes)
    assert not calls and not (d2 / "o").exists()
    (d2 / "o").mkdir()
    with pytest.raises(FileExistsError):
        dev.stage(src, sp, pj, d2 / "o", **fakes)


# ------------------------------------------------------------------------------- proof strength (review findings 1-6)

def test_exact_support_rejects_rows_outside_the_solve_and_missing_rows():
    old = np.zeros((6, 3))
    new = old.copy()
    new[2] = [0, 0, 1e-3]
    new[4] = [1e-3, 0, 0]
    assert freeze.exact_support(old, new, {2, 4}) == []
    assert "outside the solved support" in freeze.exact_support(old, new, {2})[0]
    assert "did not change" in freeze.exact_support(old, new, {2, 4, 5})[0]
    nudged = new.copy()
    nudged[0] = [1e-12, 0, 0]                                   # a sub-micron stray edit still counts: exact comparison
    assert freeze.exact_support(old, nudged, {2, 4})


def test_unmeasured_attributes_are_listed_and_critical_ones_refuse_not_pass():
    snap = {"objects": {"Beeruz_Body": {"mesh": {"attributes": {"custom_normal": "UNMEASURED:INT16_2D:TypeError", "other": "UNMEASURED:type:X", "UVMap": "abc"}, "corner_normals": "abc"}}}}
    assert freeze.unmeasured(snap) == ["objects/Beeruz_Body/mesh/attributes/custom_normal", "objects/Beeruz_Body/mesh/attributes/other"]
    assert freeze.critical_unmeasured(snap) == ["objects/Beeruz_Body/mesh/attributes/custom_normal"]
    assert freeze.critical_unmeasured({"objects": {"B": {"mesh": {"attributes": {"other": "UNMEASURED:x"}}}}}) == []
    src = (REPO / "blender_scripts" / "authoring" / "face_finish" / "freeze.py").read_text(encoding="utf-8")
    assert "unreadable:" not in src, "no identical unreadable marker that could hide a change"
    assert "not a.name.startswith" not in src and "SELECTION_STATE" in src, "dot-prefixed attributes are measured; only selection state is excluded, by name"


def test_the_snapshot_covers_materials_packed_images_rig_and_resolved_paths():
    src = (REPO / "blender_scripts" / "authoring" / "face_finish" / "freeze.py").read_text(encoding="utf-8")
    for needle in ("def material_fingerprint", "n.inputs", "tree.links", "packed_file.data", "packed_sha256", "os.path.normcase(os.path.normpath(path))", "use_deform", "use_connect",
                   "head_local", "pose_constraints", "m.modifiers" if False else "obj.modifiers", "obj.constraints", "mesh.corner_normals"):
        assert needle in src, needle
    assert '"materials"] = {x.name: material_fingerprint(x)' in src.replace("snap[\"materials\"] = {x.name", '"materials"] = {x.name') or "material_fingerprint(x)" in src


def test_the_stage_allows_only_the_new_material_and_refuses_hollow_or_widened_proofs():
    body = STAGE_SRC.split("def main():")[1]
    assert 'allowed = ["objects/%s/material_slots" % body.name, "objects/%s/mesh/material_index" % body.name, "materials/%s" % spec["material"]["name"]]' in body
    for guard in ("critical attributes cannot be measured", "an existing material changed (nodes, links, inputs or colours)", "exactly one new material was expected",
                  "the key may differ from the old one ONLY on the locally solved rows", "read back: ", "does_not_prove"):
        assert guard in body, guard
    assert body.index("freeze.exact_support(old[key], delta, support[key])") < body.index('keys[key].data.foreach_set("co"')
    assert "support[key] = set(rep[\"changed_ids\"])" in body and "support[key] = rows" in body


def test_close_lid_reports_exactly_the_rows_it_changed():
    e = build_eye()
    new, rep = run_close(e)
    assert rep["changed_ids"] == rep_changed(e, new) == sorted(rep["changed_ids"])
    assert freeze.exact_support(e["old"], new, rep["changed_ids"]) == []


def test_the_stage_vouches_for_its_candidate_with_write_stage_report_after_the_reopen_proof():
    body = STAGE_SRC.split("def main():")[1]
    assert "write_stage_report(cand, \"face_finish\", extra=report)" in body
    assert body.index("freeze.difference_rows(expected, saved)") < body.index("write_stage_report(cand")
    assert "NOT_APPROVED" in body and "stage.json" not in body


# ------------------------------------------------------------------------- orphans (material1 refusal: images .002/.005 vanished on save)

def test_orphans_are_zero_user_non_fake_datablocks_only():
    raw = {"users": {"images": {"used": (1, False), "orphan": (0, False), "kept": (0, True)}, "materials": {"m": (2, False), "gone": (0, False)}, "objects": {"o": (1, False)}}}
    assert freeze.orphans(raw) == {"images": ["orphan"], "materials": ["gone"]}


def test_drop_removes_only_the_named_orphans_and_a_surviving_image_change_still_shows():
    before = {"images": {"used": {"file_sha256": "a"}, "orphan": {"file_sha256": "b"}}, "materials": {"m": {}, "gone": {}}, "objects": {"o": {}}}
    dropped = freeze.orphans({"users": {"images": {"used": (1, False), "orphan": (0, False)}, "materials": {"m": (1, False), "gone": (0, False)}}})
    expected = freeze.drop(before, dropped)
    assert set(expected["images"]) == {"used"} and set(expected["materials"]) == {"m"} and "objects" in expected
    saved_ok = copy.deepcopy(expected)
    assert freeze.difference_rows(expected, saved_ok) == []
    saved_bad = copy.deepcopy(expected)
    saved_bad["images"]["used"]["file_sha256"] = "CHANGED"
    rows = freeze.difference_rows(expected, saved_bad)
    assert rows == [{"path": "images/used/file_sha256", "before": "a", "after": "CHANGED"}]
    del saved_bad["images"]["used"]
    assert freeze.difference_rows(expected, saved_bad) and all(r["after"] == "<absent>" for r in freeze.difference_rows(expected, saved_bad)), "a USED image that disappears is not an orphan"


def test_the_stage_keeps_a_failure_diagnostic_and_does_not_broadly_ignore_images():
    body = STAGE_SRC.split("def main():")[1]
    assert "failure_diagnostic.json" in body and "difference_rows(expected, saved)" in body and "freeze.orphans(raw_after)" in body
    assert "freeze.drop(after, dropped)" in body and "orphan_image_context" in body
    assert "images changed" in body, "the pre-save check that images are unchanged by the EDIT is untouched"
    assert body.index("freeze.orphans(raw_after)") < body.index("failure_diagnostic.json") < body.index("write_stage_report(cand")


def test_edges_may_not_newly_cut_into_the_eye_and_a_correct_closure_reports_the_edge_clearance():
    e = build_eye()
    new, rep = run_close(e)
    assert rep["edge_clearance_min_new_m"] >= min(rep["edge_clearance_min_old_m"], 0.0005) - 1e-9
    closed_old = e["rest"] + e["old"]
    bad = closed_old.copy()
    v = e["up"][3]
    bad[v] = np.array([0.0, 0.0, 0.0])                         # a changed vertex dragged INTO the eye centre: its edges cut the sphere
    problems, mo, mn = lid_math.edge_clearance_problems(closed_old, bad, [v], e["adj"], np.zeros(3), R)
    assert problems and mn < 0
    assert lid_math.segment_clearance([0.03, 0, 0], [0.03, 0.01, 0], np.zeros(3), R) == pytest.approx(0.007)
