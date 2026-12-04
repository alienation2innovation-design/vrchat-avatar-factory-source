"""Cycle-3 corrections to the trousers fit chain (2026-10-25), each with the adversarial case that motivated it:
  * the standoff push fades out toward the owned tail root instead of stretching the shell where nearest-sample normals disagree,
  * the envelope cap never pushes cloth through the body (a thick lip beside hugging cloth carried its displacement across),
  * the silhouette stage's depth target is continuous at the corridor start (a 27 mm step tore a band at the back)."""
import numpy as np
import pytest

from tests.unit.pipeline import trousers_fixtures as X
from tests.unit.pipeline.test_s6_hybrid import tube
from tools.phase import s6_hybrid as HY
from tools.phase import s6t_envelope as EV
from tools.phase import s6t_shape as SHP


def cylinder_body():
    BV, BF = tube(0.10, 0.0, 1.2, nz=61, nth=96)
    return BV, BF, HY.BodyOffset(BV, BF)


def cloth_with_lip(lip_r=0.18, hug_r=0.104):
    """A cloth tube that hugs the body on the +x side and stands 80 mm off it on the -x side, with a narrow transition."""
    nz, nth = 41, 192
    zs = np.linspace(0.6, 1.0, nz)
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    V = []
    for z in zs:
        for t in th:
            a = np.clip((np.cos(t) + 0.05) / 0.1, 0, 1)
            r = lip_r + (hug_r - lip_r) * a * a * (3 - 2 * a)
            V.append([r * np.cos(t), r * np.sin(t), z])
    F = []
    for i in range(nz - 1):
        for j in range(nth):
            a, b, c, d = i * nth + j, i * nth + (j + 1) % nth, (i + 1) * nth + j, (i + 1) * nth + (j + 1) % nth
            F += [[a, b, d], [a, d, c]]
    return np.array(V), np.array(F)


def test_the_bounded_cap_never_pushes_cloth_below_the_lesser_of_its_standoff_and_the_floor_while_the_unbounded_cap_does():
    BV, BF, bo = cylinder_body()
    V, F = cloth_with_lip()
    knots = [(0.55, 0.05), (0.7, 0.01), (0.9, 0.004)]
    sd0 = bo.standoff(V)
    from tools.phase import deformation_integrity as DI
    real = DI.require_intact
    DI.require_intact = lambda *a, **k: {"pass": True}                         # the stage's own integrity check is not what is under test
    try:
        free, _ = EV.cap_outer_standoff(V, bo, knots, faces=F)
        bound, info = EV.cap_outer_standoff(V, bo, knots, faces=F, floor_m=0.0038, integrity_kwargs=None)
    finally:
        DI.require_intact = real
    deeper = lambda P: int((bo.standoff(P) < np.minimum(sd0, 0.0038) - 0.001).sum())      # noqa: E731
    assert deeper(free) > 0, "fixture: the unbounded cap does push hugging cloth into the body"
    assert deeper(bound) == 0 and info["floor_m"] == 0.0038
    assert np.linalg.norm(bound - V, axis=1).max() > 0.05, "the cap still does its work on the lip"


def creased_body():
    """A square-section prism (four flat walls, creases at the corners): the nearest-sample normal jumps 90 degrees across each crease."""
    nz = 21
    zs = np.linspace(0.0, 1.0, nz)
    ring = np.array([[0.1, -0.1], [0.1, 0.1], [-0.1, 0.1], [-0.1, -0.1]])
    pts = []
    for z in zs:
        for k in range(4):
            a, b = ring[k], ring[(k + 1) % 4]
            for t in np.linspace(0, 1, 11, endpoint=False):
                pts.append([*(a + (b - a) * t), z])
    V = np.array(pts)
    m = 44
    F = []
    for i in range(nz - 1):
        for j in range(m):
            a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m
            F += [[a, b, d], [a, d, c]]
    return V, np.array(F)


def test_the_smoothed_normal_field_changes_direction_gradually_across_a_body_crease_and_pushes_cloth_consistently():
    V, F = creased_body()
    raw, smooth = HY.BodyOffset(V, F), HY.BodyOffset(V, F, smooth_m=0.03)
    p = lambda off: np.array([[0.1 + off, 0.1 - 0.012, 0.5], [0.1 - 0.012 + off, 0.1 + off, 0.5]])      # two cloth points 17 mm apart, one on each side of the corner      # noqa: E731
    pts = p(0.004)
    angle = lambda bo: float(np.degrees(np.arccos(np.clip((bo.normal(pts)[0] * bo.normal(pts)[1]).sum(), -1, 1))))      # noqa: E731
    assert angle(raw) > 45, "fixture: the raw nearest-sample normals jump across the crease"
    assert angle(smooth) < 0.6 * angle(raw), "the smoothed direction field turns gradually across the same 17 mm"
    assert np.allclose(np.linalg.norm(smooth.normal(pts), axis=1), 1.0)
    on_wall = np.array([[0.1, 0.0, 0.5]])
    assert abs(float(smooth.standoff(on_wall)[0])) < 1e-3, "the positions stay the body's: a point on a wall is still at zero standoff"


@pytest.mark.skipif(not X.real_available(), reason="real Lord Z body absent")
def test_the_depth_target_is_continuous_at_the_corridor_start_with_the_blend_and_steps_without_it():
    BV, BF, parts, _ = X.load_body()
    z_cuff, z_crotch = 0.165, 0.8318
    zs = np.round(np.arange(0.70, 0.86, 0.002), 4)

    def shell(depth, r=0.20):
        nz = 500
        zz = np.linspace(0.5, 1.0, nz)
        th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        V = np.array([[r * np.cos(t), depth * np.sin(t), z] for z in zz for t in th])
        F = []
        for i in range(nz - 1):
            for j in range(96):
                a, b, c, d = i * 96 + j, i * 96 + (j + 1) % 96, (i + 1) * 96 + j, (i + 1) * 96 + (j + 1) % 96
                F += [[a, b, d], [a, d, c]]
        return V, np.array(F)

    sV, sF = shell(0.106)
    rV, _ = shell(0.133)                                                         # the raw generation is 27 mm deeper at the back than the kept shell
    base = {"z0": 0.78, "z1": 0.95, "hug_m": 0.0038, "grid_step_m": 0.002, "window_m": 0.002, "passes": 3, "law": "SMOOTHSTEP_SHEET_TO_BODY_HUG"}

    def back_target(ease):
        T = SHP.build_targets(zs, sV, BV, parts, rV, z_crotch, z_cuff, ease=ease, BF=BF, shell_F=sF)
        return T["tgt"][:, 2]

    step = lambda t: float(np.max(np.abs(np.diff(t))))                            # noqa: E731
    assert step(back_target(base)) > 0.02, "fixture: the target steps by the raw/shell depth difference at z0"
    assert step(back_target({**base, "depth_blend_m": 0.06})) < 0.01


def test_the_guard_scope_drops_only_faces_the_planned_rim_cut_removes_and_still_catches_damage_below_it():
    from tools.phase import deformation_integrity as DI
    from tools.phase.s6t_run import scoped_faces
    V = np.array([[0, 0, 0.90], [0.01, 0, 0.90], [0, 0.01, 0.90],            # a face below the cut
                  [0, 0, 1.02], [0.01, 0, 1.02], [0, 0.01, 1.02],            # above the cut
                  [0.02, 0, 1.00], [0.03, 0, 1.00], [0.02, 0.01, 1.03]], float)    # straddles it: any vertex above removes the face
    F = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    z_band = 1.012
    assert scoped_faces(V, F, z_band).tolist() == [[0, 1, 2]]
    hurt_above = V.copy()
    hurt_above[3:6, 1] = 0.0                                                    # collapse the face that will be cut away
    DI.require_intact(V, hurt_above, scoped_faces(hurt_above, F, z_band), stage="x")
    hurt_below = V.copy()
    hurt_below[0:3, 1] = 0.0                                                    # collapse the face that stays
    with pytest.raises(DI.DeformationError):
        DI.require_intact(V, hurt_below, scoped_faces(hurt_below, F, z_band), stage="x")


def test_the_back_may_move_in_through_the_fitted_waistband_when_the_plan_extends_the_free_window_and_not_above_the_corridor_otherwise():
    zs = np.round(np.arange(0.90, 1.03, 0.005), 4)
    cur = np.column_stack((np.full(len(zs), 0.15), np.full(len(zs), -0.15), np.full(len(zs), 0.127), np.full(len(zs), -0.12)))
    tgt = cur.copy()
    tgt[:, 2] = 0.104                                                           # the hug target is 23 mm in at the back all the way up
    T = {"zs": zs, "cur": cur, "tgt": tgt, "axis_x": np.zeros(len(zs))}
    P = np.column_stack((np.zeros(len(zs)), np.full(len(zs), 0.127), zs))
    ease = {"z0": 0.78, "z1": 0.95}
    z_out = (1.012, 1.022)
    out0, _ = SHP.shape_to_profile(P, T, 0.0, z_out=z_out, ease=ease)
    out1, _ = SHP.shape_to_profile(P, T, 0.0, z_out=z_out, ease={**ease, "z_free_hi": 1.012})
    above = zs > 0.96
    assert np.allclose(out0[above & (zs < 1.0), 1], 0.127), "without the extension the back cannot move in above the corridor end (the step at z1)"
    assert np.all(out1[above & (zs < 1.0), 1] < 0.110), "with it the whole fitted waistband reaches the hug"


def test_harmonic_spread_attains_the_seed_displacement_vanishes_at_the_radius_and_does_not_tear_when_the_seed_move_is_smoothed_along_the_loop():
    from tests.unit.pipeline.test_leg_support import flat_patch
    from tools.phase import deformation_integrity as DI
    from tools.phase.s6t_run import harmonic_spread, loop_smooth
    V, F = flat_patch(side=0.12, step=0.001)
    n = 121
    row = np.array([j * n + i for j in (60,) for i in range(20, 101)])                       # a line of seeds 80 mm long through the middle
    x = V[row, 0]
    rough = np.zeros((len(row), 3))
    rough[:, 2] = np.where(np.arange(len(row)) % 6 < 3, 0.020, 0.008)                         # per-vertex targets that jump 12 mm between neighbours (the rim rule's raw move)
    smooth = loop_smooth(rough, 9)
    H = harmonic_spread(V, F, row, smooth, 0.04)
    assert np.allclose(H[row], smooth, atol=1e-9), "the seeds attain the displacement"
    from scipy.spatial import cKDTree
    far = cKDTree(V[row]).query(V)[0] >= 0.04
    assert far.any() and np.abs(H[far]).max() < 1e-12, "and nothing moves beyond the radius"
    moved = V + H
    r = DI.require_intact(V, moved, F, stage="x", collapse_budget_m2=1e-4)
    assert r["pass"], "a smooth field of up to 20 mm over 40 mm is not a tear"
    torn = V + harmonic_spread(V, F, row, rough, 0.04)
    with pytest.raises(DI.DeformationError):
        DI.require_intact(V, torn, F, stage="x", collapse_budget_m2=1e-4)                       # neighbouring seeds 12 mm apart in displacement still tear along the seed line: the move is smoothed along the loop first


def test_the_clearance_repair_field_lifts_cloth_out_of_the_body_without_tearing_and_leaves_the_excluded_zone_to_the_port_rule(monkeypatch):
    from tools.phase import clearance as CL
    from tools.phase import s2_garment_derive as D_
    monkeypatch.setattr(D_, "install_robust_sign", lambda: None)
    monkeypatch.setattr(CL, "signed_clearance", lambda P, BV_, BF_: np.hypot(P[:, 0], P[:, 1]) - 0.10)             # the analytic clearance to the cylinder body (the real one needs a closed anatomical body)
    from tools.phase import deformation_integrity as DI
    from tools.phase.s6t_run import clearance_repair_field
    BV, BF = tube(0.10, 0.0, 1.2, nz=61, nth=96)
    nz, nth = 60, 120
    zs = np.linspace(0.4, 0.8, nz)
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    V = np.array([[(0.100 - 0.006 * np.exp(-((t - 1.0) / 0.5) ** 2)) * np.cos(t), (0.100 - 0.006 * np.exp(-((t - 1.0) / 0.5) ** 2)) * np.sin(t), z] for z in zs for t in th])     # cloth 6 mm inside the body on a patch
    F = []
    for i in range(nz - 1):
        for j in range(nth):
            a, b, c, d = i * nth + j, i * nth + (j + 1) % nth, (i + 1) * nth + j, (i + 1) * nth + (j + 1) % nth
            F += [[a, b, d], [a, d, c]]
    F = np.array(F)
    law = {"clear_cell_m": 0.01, "clear_gain": 3.0, "clear_rounds": 20}
    idx = np.arange(len(V))
    before = CL.signed_clearance(V, BV, BF) * 1000
    assert before.min() < -4.0, "fixture: part of the cloth is inside the body"
    out, left = clearance_repair_field(V, idx, BV, BF, law)
    after = CL.signed_clearance(out, BV, BF) * 1000
    assert after.min() > 2.0 and left < 0.02 * len(V)
    assert DI.require_intact(V, out, F, stage="clearance")["pass"], "the lift is a smooth field, not a band"
    zone = np.arctan2(V[:, 1], V[:, 0]) > 0.9
    held, _ = clearance_repair_field(V, idx, BV, BF, law, exclude=zone & (np.arctan2(V[:, 1], V[:, 0]) < 1.1))
    assert (CL.signed_clearance(held, BV, BF) * 1000).min() < after.min(), "an excluded zone is not repaired by its own need"


def test_loop_smooth_removes_a_rim_kink_without_moving_the_mean_and_is_circular():
    from tools.phase.s6t_run import loop_smooth
    n = 40
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    d = np.column_stack((np.zeros(n), np.zeros(n), 0.004 + 0.012 * (np.arange(n) == 17)))                       # a 12 mm spike on one rim vertex
    s = loop_smooth(d, 9)
    assert s[:, 2].max() < 0.006 and abs(s[:, 2].mean() - d[:, 2].mean()) < 1e-12, "the spike is spread, nothing is created or lost"
    d2 = d.copy(); d2[0, 2] += 0.02
    assert loop_smooth(d2, 9)[-1, 2] > loop_smooth(d2, 9)[n // 2, 2], "the window wraps round the loop"


def test_the_clearance_repair_reports_the_penetration_it_did_not_cure_instead_of_claiming_success(monkeypatch):
    from tools.phase import clearance as CL
    from tools.phase import s2_garment_derive as D_
    from tools.phase.s6t_run import clearance_repair_field
    monkeypatch.setattr(D_, "install_robust_sign", lambda: None)
    monkeypatch.setattr(CL, "signed_clearance", lambda P, BV_, BF_: np.hypot(P[:, 0], P[:, 1]) - 0.10)
    BV, BF = tube(0.10, 0.0, 1.2, nz=61, nth=96)
    th = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    V = np.array([[0.094 * np.cos(t), 0.094 * np.sin(t), z] for z in np.linspace(0.4, 0.8, 40) for t in th])         # the whole band 6 mm inside the body
    out, left = clearance_repair_field(V, np.arange(len(V)), BV, BF, {"clear_cell_m": 0.01, "clear_gain": 0.2, "clear_rounds": 1})
    assert left > 0.9 * len(V), "one weak round leaves the penetration, and says so"
    out2, left2 = clearance_repair_field(V, np.arange(len(V)), BV, BF, {"clear_cell_m": 0.01, "clear_gain": 3.0, "clear_rounds": 20})
    assert left2 < left and (np.hypot(out2[:, 0], out2[:, 1]) - 0.10).min() > 0.0


def _stub_finish(monkeypatch, tmp_path):
    from tools.phase import s6t_run as T
    import tools.phase.writer_gate as WG
    prefit = tmp_path / "trousers.prefit.npz"
    np.savez(prefit, V=np.zeros((3, 3), np.float32), F=np.array([[0, 1, 2]], np.int32))
    up = tmp_path / "a2"
    up.mkdir()
    for n in ("trousers.source.npz", "trousers.fitted_source.npz", "trousers_source_albedo.png"):
        (up / n).write_bytes(b"x")
    glb = tmp_path / "m.glb"
    glb.write_bytes(b"g")
    calls = []
    monkeypatch.setattr(WG, "begin", lambda *a, **k: calls.append(k))
    monkeypatch.setattr(T, "preflight", lambda **k: (_ for _ in ()).throw(RuntimeError("stop after the gate decision")))
    return T, prefit, up, glb, calls


def test_finish_from_prefit_refuses_wrong_bytes_takes_no_gate_when_dry_and_takes_it_first_when_live(monkeypatch, tmp_path):
    T, prefit, up, glb, calls = _stub_finish(monkeypatch, tmp_path)
    sha = T.S6.sha256_file(prefit)
    with pytest.raises(ValueError, match="not the authorized"):
        T.finish_from_prefit(prefit, "0" * 64, up, tmp_path / "out", glb, 10500, "x", dry_run=False)
    assert calls == [], "a wrong prefit is refused before the writer gate"
    with pytest.raises(RuntimeError, match="stop after"):
        T.finish_from_prefit(prefit, sha, up, tmp_path / "out", glb, 10500, "x", dry_run=True)
    assert calls == [] and not (tmp_path / "out").exists(), "the replay takes no gate and writes nothing"
    with pytest.raises(RuntimeError, match="stop after"):
        T.finish_from_prefit(prefit, sha, up, tmp_path / "out", glb, 10500, "x", dry_run=False)
    assert len(calls) == 1 and calls[0]["derivation"]["kind"] == "SOURCE_SURFACE_RETOPOLOGY", "the attempt counts from the gate, taken before any work"


def test_finish_from_prefit_needs_a_fresh_output_and_the_upstream_files(monkeypatch, tmp_path):
    T, prefit, up, glb, calls = _stub_finish(monkeypatch, tmp_path)
    sha = T.S6.sha256_file(prefit)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "old.npz").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        T.finish_from_prefit(prefit, sha, up, tmp_path / "out", glb, 10500, "x", dry_run=False)
    (up / "trousers.fitted_source.npz").unlink()
    with pytest.raises(FileNotFoundError):
        T.finish_from_prefit(prefit, sha, up, tmp_path / "fresh", glb, 10500, "x", dry_run=True)
    assert calls == []
