"""Gates of the functional-eye authoring iteration: every must-fail fixture fails for the stated reason, every must-pass control passes."""
import numpy as np

from factory.dcc import relay_blink_frames as BF
from factory.qa import eye_author as Q


def _rim(n=33, amp=0.0, y=0.0):
    x = np.linspace(-0.015, 0.015, n)
    z = 0.002 * np.cos(x / 0.015 * np.pi / 2)
    yy = y + amp * ((-1.0) ** np.arange(n))
    return np.stack([x, yy, z], 1)


def test_inventory_pass_and_duplicate_shell_fails():
    assert Q.check_eyeball_inventory([("Relay_LeftEye", "left"), ("Relay_RightEye", "right")], {"left": 0, "right": 0}) == []
    dup = Q.check_eyeball_inventory([("Relay_LeftEye", "left"), ("Relay_LeftEye2", "left"), ("Relay_RightEye", "right")], {"left": 0, "right": 0})
    assert any("2 eyeball objects for the left" in p for p in dup)
    old = Q.check_eyeball_inventory([("Relay_LeftEye", "left"), ("Relay_RightEye", "right")], {"left": 68, "right": 0})
    assert any("68 face-body triangles" in p for p in old)
    missing = Q.check_eyeball_inventory([("Relay_LeftEye", "left")], {"left": 0, "right": 0})
    assert any("0 eyeball objects for the right" in p for p in missing)


def test_void_gate():
    assert Q.check_void(dict(total=1000, background=0, back_face=0), "x") == []
    assert Q.check_void(dict(total=1000, background=3, back_face=0), "x")
    assert Q.check_void(dict(total=1000, background=0, back_face=1), "x")


def test_static_exact_eyebrow_moved_fails():
    assert Q.check_static_exact(np.zeros((5, 10)), "eyebrow") == []
    d = np.zeros((5, 10))
    d[3, 4] = 1e-9
    assert Q.check_static_exact(d, "eyebrow")


def test_exterior_identical():
    ref = np.random.default_rng(0).normal(size=(50, 3)).astype(np.float32)
    ring = np.zeros(50, bool)
    ring[:10] = True
    new = ref.copy()
    new[:10] += 1.0                                         # inside the ring: allowed
    assert Q.check_exterior_identical(new, ref, ring) == []
    new[30, 0] += 1e-6                                      # outside the ring: refused
    assert Q.check_exterior_identical(new, ref, ring)
    assert Q.check_exterior_identical(new[:40], ref, ring)


def test_band_membership_stationary_band_fails():
    assert Q.check_band_membership(1.0, 0.0) == []
    assert Q.check_band_membership(0.5, 0.0)                # a band that stays on the skin
    assert Q.check_band_membership(1.0, 3.0)                # texture changed by the cut


def test_clearance_lid_penetrating_eyeball_fails():
    ok = {0.25: 0.6, 0.5: 0.6, 1.0: 0.6}
    assert Q.check_clearance(ok, "lid") == []
    bad = dict(ok)
    bad[1.0] = -0.4                                         # lid inside the eyeball
    p = Q.check_clearance(bad, "lid")
    assert p and "1.0" in p[0]


def test_lid_lid_crossing_fails():
    assert Q.check_lid_lid({0.5: 0.0, 1.0: -0.1}) == []
    assert Q.check_lid_lid({0.5: 0.0, 1.0: -0.5})


def test_seam_closed_passes_and_one_side_unclosed_and_corrugation_fail():
    u = _rim()
    assert Q.check_seam(u, u.copy(), "left closure") == []
    low = u.copy()
    low[:, 1] -= 0.001                                      # one lid stays 1 mm open
    assert Q.check_seam(u, low, "right closure")
    corr = _rim(amp=0.0004)                                 # corrugated seam
    assert Q.check_seam(corr, corr.copy(), "left closure")


def test_no_collapse_no_inversion():
    area = np.full(100, 0.5)
    ok_ratio = np.full(100, 1.0)
    ok_dot = np.full(100, 0.9)
    assert Q.check_no_collapse(ok_ratio, ok_dot, area) == []
    ratio = ok_ratio.copy()
    ratio[5] = 0.001
    assert any("collapse" in p for p in Q.check_no_collapse(ratio, ok_dot, area))
    dot = ok_dot.copy()
    dot[7] = -0.5                                           # triangle inversion
    assert any("invert" in p for p in Q.check_no_collapse(ok_ratio, dot, area))
    tiny = area.copy()
    tiny[7] = 1e-5                                          # degenerate in the reviewed interface: not judged
    assert Q.check_no_collapse(ok_ratio, dot, tiny) == []
    stretched = ok_ratio.copy()
    stretched[1] = 500.0
    assert any("stretch" in p for p in Q.check_no_collapse(stretched, ok_dot, area))


def test_fidelity():
    assert Q.check_fidelity(np.full(1000, 1.0)) == []
    assert Q.check_fidelity(np.full(1000, 40.0))
    assert Q.check_fidelity([])


def test_blink_names():
    assert Q.check_blink_names(BF.NAMES) == []
    assert Q.check_blink_names(list(BF.NAMES)[::-1])
    assert Q.check_blink_names(["AF_Blink_025", "Blink"])


def test_margin_order_gate():
    x = np.linspace(-0.015, 0.015, 40)
    good = {t: np.stack([x + 0.0001 * t * np.sin(x * 300), 0.002 * t + 0 * x, 0 * x], 1) for t in (0.0, 0.5, 1.0)}
    assert Q.check_margin_order(good, "left upper") == []
    crossed = {0.0: good[0.0], 1.0: good[1.0].copy()}
    crossed[1.0][10:14, 0] = crossed[1.0][10:14, 0][::-1]                    # four vertices swap order: a crossing
    assert any("backwards" in p for p in Q.check_margin_order(crossed, "left upper"))
    dup = {0.0: good[0.0], 1.0: good[1.0].copy()}
    dup[1.0][20] = dup[1.0][21]                                              # two vertices land on one seam target
    assert any("duplicated" in p for p in Q.check_margin_order(dup, "left upper"))
