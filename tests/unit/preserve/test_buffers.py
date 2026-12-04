# tests/unit/preserve/test_buffers.py
import numpy as np
import pytest

from tests.fixtures.preserve.synthetic import gen


def _host_buffers(V, F, cam_right=(1, 0, 0), cam_up=(0, 0, 1), size=96, bounds=None):
    """Host stand-in for the Blender stage: rasterised depth + owner id."""
    from factory.rc1 import silhouette as S
    p2 = S.project_orthographic(V, cam_right, cam_up)
    view = -np.cross(np.asarray(cam_right, float), np.asarray(cam_up, float))
    depth_v = V @ view
    mask, frame = S.rasterise(p2, F, size, bounds=bounds)
    m2, depth = S.rasterise_depth(p2, depth_v, F, size, S.frame_bounds(frame))
    return {"depth": depth, "mask": m2, "frame": frame}


def test_render_noise_needs_five_repeats_and_is_the_max_pixel_difference():
    from factory.preserve import buffers
    V, F, fc, _ = gen.featured_sheet()
    b = _host_buffers(V, F)
    reps = [{"depth_front_0": b["depth"] + k * 1e-7} for k in range(5)]
    noise = buffers.render_noise(reps)
    assert np.isclose(noise["depth"], 4e-7)
    with pytest.raises(ValueError):
        buffers.render_noise(reps[:3])


def test_identity_within_noise_and_local_loss_outside():
    from factory.preserve import buffers
    V, F, fc, feats = gen.featured_sheet()
    a = _host_buffers(V, F)
    same = _host_buffers(V, F, bounds=None)
    Vl = gen.local_loss(V, F, feats["landmarks"]["bump_a"], 0.12, 0.025)
    from factory.rc1 import silhouette as S
    lost = _host_buffers(Vl, F, bounds=S.frame_bounds(a["frame"]))
    noise = {"depth": 1e-6, "normal_deg": 0.01, "iou": 1e-6}
    ok = buffers.compare({"depth_front": a["depth"], "mask_front": a["mask"]},
                         {"depth_front": same["depth"], "mask_front": same["mask"]}, noise=noise)
    assert buffers.within_noise(ok, noise)
    bad = buffers.compare({"depth_front": a["depth"], "mask_front": a["mask"]},
                          {"depth_front": lost["depth"], "mask_front": lost["mask"]}, noise=noise)
    assert not buffers.within_noise(bad, noise)
    assert bad["front"]["depth_max_m"] > 0.01


def _regional_buffers(with_normals):
    out = {"depth_front": np.ones((2, 2)),
           "mask_front": np.ones((2, 2), dtype=bool),
           "face_front": np.array([[0, 0], [1, 1]], dtype=np.int64)}
    if with_normals:
        out["normal_front"] = np.broadcast_to([0., 0., 1.], (2, 2, 3)).copy()
    return out


@pytest.mark.parametrize("with_normals", [False, True])
def test_region_identity_uses_integer_face_ids_with_optional_normals(with_normals):
    from factory.preserve import buffers
    original = _regional_buffers(with_normals)
    noise = {"depth": 1e-6, "normal_deg": 0.01, "iou": 1e-6}
    result = buffers.compare(original, original, noise=noise,
                             regions_a=np.array([7, 9], dtype=np.int64))
    assert buffers.within_noise(result, noise)
    rows = result["front"]["per_region"]
    assert set(rows) == {"7", "9"}
    for row in rows.values():
        assert row["pixels"] == 2
        assert row["depth_max_m"] == 0
        assert ("normal_p95_deg" in row) is with_normals
        if with_normals:
            assert row["normal_p95_deg"] == 0


def test_local_buffer_defect_is_not_hidden_or_assigned_to_other_region():
    from factory.preserve import buffers
    original = _regional_buffers(True)
    changed = {name: value.copy() for name, value in original.items()}
    changed["depth_front"][1] += .02
    angle = np.deg2rad(30.)
    changed["normal_front"][1] = [np.sin(angle), 0., np.cos(angle)]
    noise = {"depth": 1e-6, "normal_deg": .01, "iou": 1e-6}
    result = buffers.compare(original, changed, noise=noise,
                             regions_a=np.array([7, 9], dtype=np.int64))
    assert not buffers.within_noise(result, noise)
    rows = result["front"]["per_region"]
    assert rows["7"]["depth_max_m"] == 0
    assert rows["7"]["normal_p95_deg"] == 0
    assert rows["9"]["depth_max_m"] == pytest.approx(.02)
    assert rows["9"]["normal_p95_deg"] == pytest.approx(30.)
