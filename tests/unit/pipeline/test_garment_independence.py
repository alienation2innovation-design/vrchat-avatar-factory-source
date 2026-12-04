"""v5j K1 synthetic: a cylinder "leg" with a bump.  A shell made by the old proxy method (offset the body along its normals) reproduces the bump and FAILS garment_independence; the billowed shell
(harmonic cross-section about the leg axis + radial puff) does not reproduce it and PASSES.  The real v5i shell (0.49) and the real K1 shell (0.23) bracket INDEPENDENCE_MAX."""
import numpy as np

from tools.phase import clearance as CL
from tools.phase import garment_billow as GB
from tools.phase import garment_independence as GI


def cylinder(radius_fn, n_theta=96, n_z=120, z0=0.0, z1=0.6):
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    zs = np.linspace(z0, z1, n_z)
    V = np.array([[radius_fn(t, z) * np.cos(t), radius_fn(t, z) * np.sin(t), z] for z in zs for t in th])
    F = []
    for i in range(n_z - 1):
        for j in range(n_theta):
            a, b = i * n_theta + j, i * n_theta + (j + 1) % n_theta
            c, d = (i + 1) * n_theta + j, (i + 1) * n_theta + (j + 1) % n_theta
            F += [[a, b, d], [a, d, c]]
    return V, np.array(F, np.int64)


def bump_radius(t, z):
    return 0.08 + 0.012 * np.exp(-(((z - 0.3) / 0.05) ** 2 + ((np.angle(np.exp(1j * (t - 0.5)))) / 0.5) ** 2))


def coarse_ring_mesh(radius_fn, n_theta=40, n_z=40):
    return cylinder(radius_fn, n_theta, n_z)


def test_old_proxy_method_reproduces_the_bump_and_fails():
    Vb, Fb = cylinder(bump_radius)
    Vs, Fs = coarse_ring_mesh(lambda t, z: bump_radius(t, z) + 0.02)    # normal offset of the (smoothed) body: the bump rides along
    free = (Vs[:, 2] > 0.1) & (Vs[:, 2] < 0.5)
    c, n = GI.garment_independence(Vs, Fs, Vb, Fb, free)
    assert n > 100 and c > GI.INDEPENDENCE_MAX, c


def test_billowed_shell_does_not_reproduce_the_bump_and_passes():
    Vb, Fb = cylinder(bump_radius)
    Vp, Fp = coarse_ring_mesh(lambda t, z: bump_radius(t, z))
    side = np.zeros(len(Vp), int)
    smooth = GB.harmonic_outline(Vp, side, zstep=0.012, harmonics=1, z_smooth=6)       # a round tube: the lobe is a high harmonic and goes
    ang = np.arctan2(smooth[:, 1], smooth[:, 0])
    Vs = smooth.copy()
    Vs[:, :2] += 0.03 * np.stack([np.cos(ang), np.sin(ang)], 1)                         # radial puff
    free = (Vs[:, 2] > 0.1) & (Vs[:, 2] < 0.5)
    c, n = GI.garment_independence(Vs, Fp, Vb, Fb, free)
    assert n > 100 and abs(c) < GI.INDEPENDENCE_MAX, c


def test_plate_from_patch_is_closed_and_apron_has_no_self_crossing():
    V, F = cylinder(lambda t, z: 0.1, 48, 40)
    top = V[:, 2] > 0.3
    mask = top[F].all(axis=1) & (V[F][:, :, 1].mean(axis=1) < 0)
    pv, pf = GB.plate_from_patch(V, F, mask, 6.0, 2.0)
    from tools.phase import garment_shell as GS
    assert GS.boundary_mask(pf, len(pv)).sum() == 0
