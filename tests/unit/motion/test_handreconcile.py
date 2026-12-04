"""z34 -- the instruments this lane's conclusions rest on.

Every test here is aimed at a way one of those conclusions could be
WRONG, because this campaign's two most expensive errors were both a
correct measurement with an incorrect inference hung on it: z29's
triangulation hypothesis reported as a conclusion, and the Lead's
"0.4681 is a distinguished plane" read off a surface of revolution
whose rings are ALL planar.

So the anisotropy tests pin the cases where the number must NOT fire
(a rotated similarity map, which is the only UV map that cannot
stripe) as hard as the case where it must.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from blender_scripts.authoring.hand import handreconcile as hr

MODULE = Path(hr.__file__)


# ---------------------------------------------------------------------
# the lane authors nothing -- asserted from the AST, not from prose
# ---------------------------------------------------------------------

def test_the_module_contains_no_writer_call():
    """z34 measures. A save, an export or a bake here would make this
    lane an authoring lane, which it is not permitted to be."""
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    banned = {"save_as_mainfile", "save_mainfile", "fbx", "obj", "gltf",
              "bake", "write_some_data"}
    seen = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in banned:
            seen.append(node.attr)
        if isinstance(node, ast.Call):
            fn = node.func
            name = getattr(fn, "attr", getattr(fn, "id", ""))
            if name in banned:
                seen.append(name)
    assert seen == [], "z34 may not author: {0}".format(seen)


def test_the_module_never_assigns_a_material_slot():
    """The clay control belongs to z30 and is not re-run here. A
    material assignment in a measuring lane is an authored render."""
    src = MODULE.read_text(encoding="utf-8")
    assert "slot.material =" not in src
    assert "materials.new" not in src


# ---------------------------------------------------------------------
# uv anisotropy -- the striping instrument
# ---------------------------------------------------------------------

def test_a_similarity_map_has_anisotropy_exactly_one():
    """Rotation plus uniform scale. This is the ONLY family of UV maps
    that cannot stripe, so if it does not read 1.0 the instrument is
    measuring something else."""
    p0, p1, p2 = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    k, th = 3.7, 0.6
    c, s = math.cos(th), math.sin(th)

    def m(p):
        return (k * (c * p[0] - s * p[1]), k * (s * p[0] + c * p[1]))

    a = hr.uv_anisotropy(p0, p1, p2, m(p0), m(p1), m(p2))
    assert a == pytest.approx(1.0, abs=1e-9)


def test_a_pure_axial_stretch_reads_its_own_ratio():
    p0, p1, p2 = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)

    def m(p):
        return (5.0 * p[0], 1.25 * p[1])

    a = hr.uv_anisotropy(p0, p1, p2, m(p0), m(p1), m(p2))
    assert a == pytest.approx(4.0, rel=1e-9)


def test_anisotropy_is_independent_of_how_the_triangle_sits_in_space():
    """The same map, on a triangle rotated arbitrarily in world space.

    If this failed, every anisotropy number would be a function of the
    hand's pose rather than of its UVs, and comparing the thumb with the
    palm would be comparing two orientations."""
    def rot(p):
        # a fixed, ugly, non-axis-aligned rotation
        x, y, z = p
        return (0.36 * x - 0.48 * y + 0.8 * z,
                0.8 * x + 0.6 * y + 0.0 * z,
                -0.48 * x + 0.64 * y + 0.6 * z)

    p0, p1, p2 = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    uv = [(0.0, 0.0), (5.0, 0.0), (0.0, 1.25)]
    flat = hr.uv_anisotropy(p0, p1, p2, *uv)
    turned = hr.uv_anisotropy(rot(p0), rot(p1), rot(p2), *uv)
    assert turned == pytest.approx(flat, rel=1e-9)
    assert flat == pytest.approx(4.0, rel=1e-9)


def test_a_collapsed_uv_triangle_is_infinite_not_merely_large():
    """A face whose UV image has zero area has no inverse. Returning a
    big float would let it average away inside a mean; `inf` cannot."""
    a = hr.uv_anisotropy((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                         (0.2, 0.2), (0.9, 0.2), (0.5, 0.2))
    assert math.isinf(a)


def test_a_degenerate_3d_triangle_is_none_not_a_number():
    assert hr.uv_anisotropy((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                            (2.0, 0.0, 0.0),
                            (0.0, 0.0), (1.0, 0.0), (2.0, 0.0)) is None


def test_singulars_come_back_largest_first_and_in_uv_per_metre():
    sv = hr.uv_jacobian_singulars(
        (0.0, 0.0, 0.0), (0.002, 0.0, 0.0), (0.0, 0.002, 0.0),
        (0.0, 0.0), (0.1, 0.0), (0.0, 0.4))
    assert sv[0] >= sv[1]
    # 0.4 uv over 0.002 m = 200; 0.1 over 0.002 = 50
    assert sv[0] == pytest.approx(200.0, rel=1e-9)
    assert sv[1] == pytest.approx(50.0, rel=1e-9)


# ---------------------------------------------------------------------
# bucket_stats -- one degenerate face must not blind a whole region
# ---------------------------------------------------------------------

def test_one_infinite_member_does_not_destroy_the_mean():
    st = hr.bucket_stats([1.0, 1.0, 1.0, float("inf")], 2.0)
    assert st["n"] == 3
    assert st["degenerate"] == 1
    assert st["mean"] == pytest.approx(1.0)
    assert st["over_2.0"] == 1
    assert st["over_fraction"] == pytest.approx(0.25)


def test_an_all_degenerate_region_reports_no_mean_rather_than_zero():
    st = hr.bucket_stats([float("inf"), None], 2.0)
    assert st["n"] == 0
    assert "mean" not in st
    assert st["degenerate"] == 1
    assert st["undefined"] == 1


# ---------------------------------------------------------------------
# thumb emergence -- the sign convention is the whole risk
# ---------------------------------------------------------------------

def _basis():
    return hr.palm_basis((0.0, 0.0, 0.0), (0.1, 0.0, 0.0),
                         (0.0, 0.02, 0.0), (0.0, -0.02, 0.0))


def test_palm_basis_is_orthonormal_and_right_handed_in_its_own_terms():
    b = _basis()
    for k in "fsn":
        assert hr._norm(b[k]) == pytest.approx(1.0, abs=1e-12)
    assert hr._dot(b["f"], b["s"]) == pytest.approx(0.0, abs=1e-12)
    assert hr._dot(b["f"], b["n"]) == pytest.approx(0.0, abs=1e-12)


def test_a_thumb_tucked_under_the_little_knuckle_reads_volar_positive():
    """The measurement `ZYVRAX-THUMB-FLESH.md` 5.2 item 1 records. Built
    here on the LEFT, where `n = f x s` points DORSALLY, so a palm-side
    thumb has a NEGATIVE n component and the reported volar_mm must
    still come out positive."""
    b = _basis()
    n = b["n"]
    heads = {"LeftLittleProximal": (0.05, -0.02, 0.0),
             "LeftThumbProximal": (0.05 - 0.0, -0.02 + n[1] * -0.03,
                                   -0.02 + n[2] * -0.03)}
    heads["LeftThumbProximal"] = tuple(
        heads["LeftLittleProximal"][i] - n[i] * 0.03 for i in range(3))
    e = hr.thumb_emergence(heads, "Left", b, "Little")
    assert e["volar_mm"] == pytest.approx(30.0, abs=1e-6)
    assert e["n_sign_applied"] == -1.0


def test_the_right_hand_uses_the_opposite_n_sign():
    """`n = f x s` is LEFT-handed on the right hand -- already recorded
    in this repository after two probes flipped `n` alone and moved
    coordinates 137.6 mm on the Right and 0.0 on the Left. A single
    shared sign would report the Right's thumb as DORSAL of the knuckle
    while the picture shows it underneath."""
    b = _basis()
    n = b["n"]
    heads = {"RightLittleProximal": (0.05, -0.02, 0.0)}
    heads["RightThumbProximal"] = tuple(
        heads["RightLittleProximal"][i] + n[i] * 0.03 for i in range(3))
    e = hr.thumb_emergence(heads, "Right", b, "Little")
    assert e["n_sign_applied"] == 1.0
    assert e["volar_mm"] == pytest.approx(30.0, abs=1e-6)


def test_emergence_is_none_when_the_bones_are_absent_rather_than_zero():
    """A hand with no thumb must report NOTHING, not 0.0 mm. A zero here
    reads as "the thumb emerges exactly at the knuckle", which is a
    measurement, and there is no measurement."""
    assert hr.thumb_emergence({}, "Left", _basis(), "Little") is None


def test_the_default_adjacent_digit_is_little_not_index():
    """Measured along the Hand bone the roots run Thumb 86.03, Little
    107.69, Middle 121.47, Index 130.01 mm, so Little is the digit the
    thumb sits under. `contracts/` elects the opposition axis toward the
    FURTHEST digit; that disagreement is recorded and is not this
    function's to resolve, but the default must match the anatomy."""
    import inspect
    sig = inspect.signature(hr.thumb_emergence)
    assert sig.parameters["adjacent"].default == "Little"


# ---------------------------------------------------------------------
# image instruments
# ---------------------------------------------------------------------

def _frame(bg=(0.216, 0.216, 0.235), size=64):
    np = pytest.importorskip("numpy")
    a = np.zeros((size, size, 3), dtype=np.float64)
    a[:] = bg
    return a


def test_the_subject_mask_excludes_a_grey_background():
    """The first pass of this analysis thresholded on luminance, put
    810,000 backdrop pixels into the subject, and produced a ratio that
    pointed the WRONG WAY. The background here is grey, not black."""
    np = pytest.importorskip("numpy")
    a = _frame()
    a[20:40, 20:40] = (0.6, 0.5, 0.7)
    m, bg = hr.subject_mask(a)
    assert int(m.sum()) == 400
    assert np.allclose(bg, (0.216, 0.216, 0.235), atol=1e-9)


def test_headroom_is_positive_for_an_underexposed_subject():
    """z30's clay control is shot at -5.0 stops and its subject peaks
    around a fifth of full scale. An under-exposed control hides shading
    exactly as effectively as a clipped one, so the instrument has to
    name it rather than the reader having to notice."""
    a = _frame()
    a[10:50, 10:50] = 0.5          # sRGB 0.5 -> linear ~0.218
    m, _ = hr.subject_mask(a)
    h = hr.headroom_stops(a, m)
    assert h["subject_px"] == 1600
    assert h["headroom_stops"] > 2.0
    assert h["clipped_px"] == 0


def test_headroom_reports_clipping_at_the_other_end():
    a = _frame()
    a[10:50, 10:50] = 1.0
    m, _ = hr.subject_mask(a)
    h = hr.headroom_stops(a, m)
    assert h["headroom_stops"] == pytest.approx(0.0, abs=1e-6)
    assert h["clipped_px"] == 1600


def test_local_cv_is_invariant_to_a_global_exposure_gain():
    """This is what lets a textured frame at -1.0 stops be compared with
    a clay frame at -5.0 without re-rendering either. If it were not
    invariant, every textured-versus-clay ratio in this lane's report
    would be a statement about exposure."""
    np = pytest.importorskip("numpy")
    a = _frame(bg=(0.0, 0.0, 0.0))
    rng = np.random.default_rng(4)
    a[8:56, 8:56] = rng.uniform(0.3, 0.8, size=(48, 48, 1))
    m, _ = hr.subject_mask(a)
    cv_a, lit_a = hr.local_cv(a, m)
    b = np.clip((np.asarray(a) ** 2.2 * 0.25) ** (1 / 2.2), 0, 1)
    m_b, _ = hr.subject_mask(b)
    cv_b, _ = hr.local_cv(b, m_b)
    assert cv_a[lit_a].mean() == pytest.approx(cv_b[lit_a].mean(), rel=1e-6)


def test_frame_delta_calls_two_identical_images_identical():
    """Twelve of z30's 120 frames are pixel-identical and every one of
    the 120 has a different sha256. A digest answers "same bytes"; the
    campaign's question is "does this look different"."""
    a = _frame()
    a[10:50, 10:50] = 0.4
    d = hr.frame_delta(a, a.copy())
    assert d["rms_levels"] == 0.0
    assert d["max_levels"] == 0
    assert d["px_over_2"] == 0


def test_frame_delta_counts_only_pixels_that_actually_moved():
    a = _frame()
    b = a.copy()
    b[0, 0] = (1.0, 1.0, 1.0)
    d = hr.frame_delta(a, b)
    assert d["px_over_2"] == 1
    assert d["max_levels"] > 190


# ---------------------------------------------------------------------
# axial_fraction -- the instrument that separates "the whole digit is
# striped" from "only its rebuilt tip is"
# ---------------------------------------------------------------------

def test_axial_fraction_is_a_projection_not_a_distance():
    """A point off to the side of the chain, level with its midpoint,
    is at 0.5. If this measured distance from the root instead, every
    fat part of a digit would read as further along than it is and the
    tip-versus-shaft question would be unanswerable."""
    t = hr.axial_fraction((0.05, 0.03, 0.0), (0.0, 0.0, 0.0),
                          (0.1, 0.0, 0.0))
    assert t == pytest.approx(0.5, abs=1e-12)


def test_axial_fraction_clamps_rather_than_running_off_the_end():
    assert hr.axial_fraction((-1.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                             (0.1, 0.0, 0.0)) == 0.0
    assert hr.axial_fraction((9.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                             (0.1, 0.0, 0.0)) == 1.0


def test_a_zero_length_chain_is_none_not_zero():
    assert hr.axial_fraction((1.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                             (0.0, 0.0, 0.0)) is None


# ---------------------------------------------------------------------
# dihedral
# ---------------------------------------------------------------------

def test_coplanar_faces_are_zero_degrees():
    assert hr.dihedral_deg((0.0, 0.0, 1.0), (0.0, 0.0, 2.0)) == \
        pytest.approx(0.0, abs=1e-9)


def test_a_right_angle_fold_reads_ninety():
    assert hr.dihedral_deg((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)) == \
        pytest.approx(90.0, abs=1e-9)


def test_a_zero_length_normal_is_none_not_zero():
    assert hr.dihedral_deg((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)) is None
