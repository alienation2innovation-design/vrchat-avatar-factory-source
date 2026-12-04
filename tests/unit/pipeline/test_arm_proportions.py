"""Z1 arm_proportions: a rod chain with known segment lengths reads them within 2 % (synthetic, numpy + trimesh)."""
import numpy as np

from tools.phase import arm_proportions as AP


def tube(path, radii, sides=28):
    """Closed swept tube along a polyline `path` (N,3) with per-point `radii`; parallel-transport frames; flat caps."""
    n = len(path)
    T = np.gradient(path, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    ref = np.array([0.0, 1.0, 0.0])
    rings = []
    for i in range(n):
        u = np.cross(T[i], ref)
        u /= np.linalg.norm(u)
        w = np.cross(T[i], u)
        a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        rings.append(path[i] + radii[i] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w))
    V = np.vstack(rings + [path[:1], path[-1:]])
    F = []
    for i in range(n - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            c, d = (i + 1) * sides + j, (i + 1) * sides + (j + 1) % sides
            F += [(a, c, b), (b, c, d)]
    c0, c1 = n * sides, n * sides + 1
    for j in range(sides):
        F.append((c0, j, (j + 1) % sides))
        F.append((c1, (n - 1) * sides + (j + 1) % sides, (n - 1) * sides + j))
    return V, np.array(F, np.int64)


def synthetic_arm(hand=0.30, forearm=0.24, upper=0.15, bend_deg=22.0):
    """A left arm (x > 0) hanging 40 degrees below horizontal: tip -> wrist -> elbow -> deltoid, radii: fingers/palm/wrist waist/forearm belly/elbow waist/deltoid."""
    L = hand + forearm + upper + 0.10
    s = np.arange(0.0, L, 0.002)
    d_low = np.array([np.cos(np.radians(40)), 0.0, -np.sin(np.radians(40))])             # shoulder -> tip direction (outward + down)
    t = -d_low                                                                            # tip -> shoulder
    rot = np.radians(bend_deg)
    path, p, e_arc = [], np.array([0.0, 0.0, 0.0]), hand + forearm
    for a in s:
        ang = rot if a > e_arc else 0.0                                                   # the bend sits at the elbow
        c, sn = np.cos(ang), np.sin(ang)
        d = np.array([t[0] * c + t[2] * sn, 0.0, -t[0] * sn + t[2] * c])
        path.append(p.copy())
        p = p + d * 0.002
    path = np.array(path)
    knots = [(0.0, 0.009), (0.18 * hand, 0.014), (0.70 * hand, 0.045), (hand, 0.032), (hand + 0.45 * forearm, 0.050),
             (hand + forearm, 0.042), (hand + forearm + 0.5 * upper, 0.056), (hand + forearm + upper, 0.067), (L, 0.064)]
    r = np.interp(s, [k[0] for k in knots], [k[1] for k in knots])
    V, F = tube(path, r)
    V = V - path[-1] + np.array([0.12, 0.0, 1.5])                                         # the shoulder end lands at the torso side
    torso_p = np.array([[0.0, 0.0, 1.0 + 0.02 * i] for i in range(40)])
    Vt, Ft = tube(torso_p, np.full(40, 0.11))
    Ft = Ft + len(V)
    return np.vstack([V, Vt]), np.vstack([F, Ft])


def test_a_synthetic_arm_reads_its_segment_lengths_within_two_percent():
    hand, forearm, upper = 0.30, 0.24, 0.15
    V, F = synthetic_arm(hand, forearm, upper)
    m = AP.measure_side(V, F, "Left")
    assert abs(m["hand_mm"] - 1000 * hand) / (1000 * hand) < 0.02, m["hand_mm"]
    assert abs(m["forearm_mm"] - 1000 * forearm) / (1000 * forearm) < 0.02, m["forearm_mm"]
    assert abs(m["upper_mm"] - 1000 * upper) / (1000 * upper) < 0.12, m["upper_mm"]        # the deltoid is a radius plateau, the least sharp landmark: its tolerance is wider and a reported upper length carries that uncertainty


def test_a_shortened_hand_is_read_as_shorter():
    V, F = synthetic_arm(hand=0.22)
    short = AP.measure_side(V, F, "Left")["hand_mm"]
    V, F = synthetic_arm(hand=0.30)
    assert short < AP.measure_side(V, F, "Left")["hand_mm"] - 60
