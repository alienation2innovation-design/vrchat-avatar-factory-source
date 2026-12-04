"""Shared machinery for the Lord Beeruz PC retopology stages.

Everything here runs inside the pinned Blender. Three rules the whole
stage set obeys and this module enforces mechanically:

1. THE MASTER IS READ-ONLY. ``open_master`` opens the approved 0.1.0
   .blend and immediately forgets its path, so no later ``save_mainfile``
   can land on it. The driver re-hashes the master after every stage.

2. THE SOURCE MESH IS NEVER MUTATED. Welding, normal repair and
   decimation happen on COPIES that live in the 0.2.0 namespace. The
   welded copy is called the PROXY and is the retopology's reference
   surface -- the master's own 383 UV-seam shells are left exactly as
   Gary approved them.

3. MEASUREMENT IS NOT REPAIR. Numbers reported by a stage are taken
   before that stage's own corrections, or on a throwaway copy.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

#: Replay R1 runs these stages from a `git archive` code snapshot whose root is
#: NOT the repository, so a data path derived from `__file__` would point into
#: the snapshot. The replay driver writes this marker at the snapshot root
#: naming the real data root; imports still come from the snapshot.
CODE_SNAPSHOT_MARKER = ".af-code-snapshot.json"


def _data_root(code_root: Path) -> Path:
    marker = code_root / CODE_SNAPSHOT_MARKER
    if marker.is_file():
        return Path(json.loads(marker.read_text(encoding="utf-8"))["data_root"])
    return code_root


DATA_ROOT = _data_root(REPO_ROOT)

MASTER_BLEND = (
    DATA_ROOT / "builds" / "_work" / "lord-beeruz" / "0.1.0-meshy-master"
    / "lord-beeruz-0.1.0-meshy-master.blend"
)
MASTER_SHA256 = "7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5cf941ec03d1f"
MASTER_GLB_SHA256 = (
    "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037")
MESHY_TASK_ID = "01a051c4-38f2-7539-a87d-8887d2bd5ded"

WORK_ROOT = DATA_ROOT / "builds" / "_work" / "lord-beeruz" / "0.2.0-pc-retopo"

SOURCE_OBJECT = "Mesh_0"
PROXY_OBJECT = "beeruz_proxy"
SHELL_OBJECT = "Beeruz_Body"
EYE_L_OBJECT = "LeftEye"
EYE_R_OBJECT = "RightEye"
TEETH_UP_OBJECT = "Beeruz_TeethUpper"
TEETH_LO_OBJECT = "Beeruz_TeethLower"
TONGUE_OBJECT = "Beeruz_Tongue"

#: Region ids stored on the proxy as the integer attribute ``lb_region``.
REGIONS = {
    0: "unassigned",
    1: "head",
    2: "ear_left",
    3: "ear_right",
    4: "torso",
    5: "arm_left",
    6: "arm_right",
    7: "hand_left",
    8: "hand_right",
    9: "leg_left",
    10: "leg_right",
    11: "foot_left",
    12: "foot_right",
    13: "tail",
    14: "neck",
}
REGION_ID = {name: rid for rid, name in REGIONS.items()}

#: Material classes stored as the integer attribute ``lb_matclass``.
MAT_CLASSES = {
    0: "skin",
    1: "cloth_green",
    2: "cloth_dark",
    3: "gold",
    4: "eye",
    5: "mouth_line",
    6: "other",
}
MAT_CLASS_ID = {name: cid for cid, name in MAT_CLASSES.items()}


# =====================================================================
# tiny helpers
# =====================================================================


def job_from_argv() -> dict:
    """Read the job JSON handed over after Blender's ``--`` separator."""
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("no job: expected  blender ... -- --job <path>")
    tail = argv[argv.index("--") + 1:]
    if "--job" not in tail:
        raise SystemExit("no --job in the trailing arguments")
    job = json.loads(
        Path(tail[tail.index("--job") + 1]).read_text(encoding="utf-8"))
    _JOB.clear()
    _JOB.update(job)
    # WHICH CODE RAN. A replay runs these stages from a pinned snapshot; a
    # stale sys.path or module cache would silently run today's tree instead,
    # so the driver reads this line and refuses a stage whose code came from
    # anywhere but the snapshot it launched.
    sys.stdout.write("<<<LBCODE>>>" + Path(__file__).resolve().as_posix()
                     + "<<<END>>>\n")
    sys.stdout.flush()
    return job


#: The job this Blender process was handed, kept so the scene entry points
#: of the downstream families (`lb_rig.open_frozen`, `lb_face.open_rig`) can
#: read a BOUND input without every stage threading the job through.
_JOB: dict = {}


def bound_input(default):
    """The blend a stage family derives from: the job's `input_blend` when the
    job binds one, otherwise `default` (the historical frozen file).

    Replay R1 (2026-09-26): the families used to open a hard-coded frozen
    path, so a replay that only changed `--out-dir` would have rigged the OLD
    retopology while writing into the new namespace. A bound input must name
    its sha256 and must hash to it -- a declared input that is absent or
    different is refused, never replaced by the default."""
    path = _JOB.get("input_blend")
    if not path:
        return Path(default)
    want = str(_JOB.get("input_sha256") or "")
    path = Path(path)
    if len(want) != 64:
        raise SystemExit(f"the job binds input {path} without a full "
                         f"input_sha256; an unhashed input is refused")
    if not path.is_file():
        raise SystemExit(f"the bound input does not exist: {path}")
    got = sha256_file(path)
    if got != want:
        raise SystemExit(f"BOUND INPUT MISMATCH: {path.name} hashes to "
                         f"{got[:12]}, the job binds {want[:12]}")
    return path


def bound_input_record():
    """{path, sha256} of the bound input, or None for a historical run."""
    if not _JOB.get("input_blend"):
        return None
    return {"path": str(_JOB["input_blend"]),
            "sha256": str(_JOB.get("input_sha256")),
            "candidate_lineage": _JOB.get("candidate_lineage")}


def write_json(path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def sha256_file(path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def announce(payload) -> None:
    """Stage result, fished out of Blender's noisy stdout by the driver."""
    sys.stdout.write("<<<LBRETOPO>>>" + json.dumps(payload) + "<<<END>>>\n")
    sys.stdout.flush()


# =====================================================================
# scene entry points
# =====================================================================


def open_master():
    """Open the approved master READ-ONLY and return its mesh object.

    Blender will not write a file it merely opened, ``save_as`` below
    refuses the master's path outright, and the driver re-hashes the
    master before and after every stage. ``bpy.data.filepath`` cannot be
    cleared -- it is read-only -- so the guard is those three, not a
    forgotten path.
    """
    import bpy

    if not MASTER_BLEND.is_file():
        raise SystemExit(f"approved master missing: {MASTER_BLEND}")
    bpy.ops.wm.open_mainfile(filepath=str(MASTER_BLEND), load_ui=False)
    for name in ("audit_key", "audit_fill", "audit_rim", "audit_cam"):
        obj = bpy.data.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
    obj = bpy.data.objects.get(SOURCE_OBJECT)
    if obj is None:
        raise SystemExit(f"{SOURCE_OBJECT} not found in the master")
    return obj


def open_stage(path):
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)


def save_as(path) -> str:
    """Save the current scene to ``path``; refuses to touch the master."""
    import bpy

    path = Path(path).resolve()
    if path == MASTER_BLEND.resolve():
        raise SystemExit("refusing to write the approved master")
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=False,
                                copy=False)
    return str(path)


def only(objects) -> None:
    """Leave exactly ``objects`` in the scene collection, delete the rest."""
    import bpy

    keep = {o.name for o in objects}
    for obj in list(bpy.data.objects):
        if obj.name not in keep:
            bpy.data.objects.remove(obj, do_unlink=True)


def activate(obj) -> None:
    import bpy
    for other in bpy.context.view_layer.objects:
        other.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


# =====================================================================
# numpy views over a mesh
# =====================================================================


def verts_array(obj):
    """(N,3) float64 world-space vertex positions."""
    import numpy as np

    mesh = obj.data
    n = len(mesh.vertices)
    flat = np.empty(n * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", flat)
    co = flat.reshape(n, 3)
    m = np.array(obj.matrix_world, dtype=np.float64)
    return co @ m[:3, :3].T + m[:3, 3]


def set_verts(obj, co_world) -> None:
    """Write (N,3) WORLD positions back through the object's transform."""
    import numpy as np

    m = np.array(obj.matrix_world, dtype=np.float64)
    inv = np.linalg.inv(m)
    local = np.asarray(co_world, dtype=np.float64) @ inv[:3, :3].T + inv[:3, 3]
    obj.data.vertices.foreach_set("co", local.reshape(-1))
    obj.data.update()


def triangle_count(obj) -> int:
    return sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)


def face_class_counts(obj) -> dict:
    tris = quads = ngons = 0
    for poly in obj.data.polygons:
        n = len(poly.vertices)
        if n == 3:
            tris += 1
        elif n == 4:
            quads += 1
        else:
            ngons += 1
    return {"tris": tris, "quads": quads, "ngons": ngons}


def world_bounds(objs) -> dict:
    import numpy as np

    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for obj in objs:
        if obj.type != "MESH" or not len(obj.data.vertices):
            continue
        pts = verts_array(obj)
        lo = np.minimum(lo, pts.min(axis=0))
        hi = np.maximum(hi, pts.max(axis=0))
    return {
        "min": [round(float(v), 6) for v in lo],
        "max": [round(float(v), 6) for v in hi],
        "size": [round(float(hi[i] - lo[i]), 6) for i in range(3)],
        "height_z_m": round(float(hi[2] - lo[2]), 6),
        "width_x_m": round(float(hi[0] - lo[0]), 6),
        "depth_y_m": round(float(hi[1] - lo[1]), 6),
        "centre_xy": [round(float((lo[0] + hi[0]) / 2), 6),
                      round(float((lo[1] + hi[1]) / 2), 6)],
        "lowest_z_m": round(float(lo[2]), 6),
        "frame": "BLENDER world space, Z up, -Y forward, metres",
    }


# =====================================================================
# base-colour sampling
# =====================================================================


def image_array(image):
    """(H,W,C) float32 view of a packed Blender image."""
    import numpy as np

    w, h = image.size
    buf = np.empty(w * h * image.channels, dtype=np.float32)
    image.pixels.foreach_get(buf)
    return buf.reshape(h, w, image.channels)


def sample_vertex_colours(obj, image):
    """Per-VERTEX base colour, averaged over the loops that touch it.

    UV seams give a vertex several UVs; averaging is the honest read for
    classification and it is what makes the eye/mouth landmark search
    stable across the master's seam-split shells.
    """
    import numpy as np

    mesh = obj.data
    uv_layer = mesh.uv_layers.active
    if uv_layer is None:
        raise SystemExit("the mesh has no active UV layer")

    n_loops = len(mesh.loops)
    uv = np.empty(n_loops * 2, dtype=np.float64)
    uv_layer.data.foreach_get("uv", uv)
    uv = uv.reshape(n_loops, 2)

    loop_vert = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vert)

    pix = image_array(image)
    h, w = pix.shape[0], pix.shape[1]
    px = np.clip((uv[:, 0] % 1.0) * w, 0, w - 1).astype(np.int32)
    py = np.clip((uv[:, 1] % 1.0) * h, 0, h - 1).astype(np.int32)
    loop_rgb = pix[py, px, :3].astype(np.float64)

    n_verts = len(mesh.vertices)
    acc = np.zeros((n_verts, 3), dtype=np.float64)
    cnt = np.zeros(n_verts, dtype=np.float64)
    np.add.at(acc, loop_vert, loop_rgb)
    np.add.at(cnt, loop_vert, 1.0)
    cnt[cnt == 0] = 1.0
    return acc / cnt[:, None]


def classify_colours(rgb):
    """Map per-vertex base colour onto :data:`MAT_CLASSES`.

    Every threshold below is read off Lord Beeruz's OWN measured
    palette -- the eight k-means centres in ``s0_proxy.json`` -- and not
    off generic colour theory. The first pass at this used generic
    "skin is bright and desaturated" rules and classified 2% of the
    character as skin, because his lavender sits at value 0.42 and
    saturation 0.31, on the wrong side of both generic thresholds.

    What the palette actually says:

        0.044 0.063 0.036  28%   near-black cloth (a very dark green)
        0.308 0.212 0.326  22%   skin, mid lavender
        0.396 0.290 0.417  20%   skin, lit lavender
        0.187 0.217 0.074   8%   cannabis leaf, shadowed
        0.354 0.396 0.111   7%   cannabis leaf, lit
        0.744 0.645 0.308   6%   gold
        0.563 0.503 0.222   5%   gold, shadowed
        0.902 0.798 0.418   4%   gold, specular

    The separating fact is CHANNEL ORDER, not brightness: skin is the
    only family with blue >= red > green, gold and leaf are both
    green > blue, and gold is the only one with red > green > blue.
    """
    import numpy as np

    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    mx = rgb.max(axis=1)
    mn = rgb.min(axis=1)
    val = mx
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)

    out = np.full(len(rgb), MAT_CLASS_ID["other"], dtype=np.int32)

    # Applied in increasing priority; the last write wins.
    green = (g >= r * 1.02) & (g > b * 1.20)
    out[green] = MAT_CLASS_ID["cloth_green"]

    dark = val < 0.13
    out[dark] = MAT_CLASS_ID["cloth_dark"]

    gold = (r > g * 1.05) & (g > b * 1.25) & (sat > 0.30) & (val > 0.30)
    out[gold] = MAT_CLASS_ID["gold"]

    skin = (b > g * 1.20) & (r > g * 1.15) & (b > r * 0.85) & (val > 0.12)
    out[skin] = MAT_CLASS_ID["skin"]
    return out, sat, val


# =====================================================================
# attributes
# =====================================================================


def set_int_attribute(obj, name, values) -> None:
    import numpy as np

    mesh = obj.data
    attr = mesh.attributes.get(name)
    if attr is not None:
        mesh.attributes.remove(attr)
    attr = mesh.attributes.new(name=name, type="INT", domain="POINT")
    attr.data.foreach_set("value", np.asarray(values, dtype=np.int32))


def get_int_attribute(obj, name):
    import numpy as np

    mesh = obj.data
    attr = mesh.attributes.get(name)
    if attr is None:
        return None
    out = np.empty(len(mesh.vertices), dtype=np.int32)
    attr.data.foreach_get("value", out)
    return out


def set_float_attribute(obj, name, values) -> None:
    import numpy as np

    mesh = obj.data
    attr = mesh.attributes.get(name)
    if attr is not None:
        mesh.attributes.remove(attr)
    attr = mesh.attributes.new(name=name, type="FLOAT", domain="POINT")
    attr.data.foreach_set("value", np.asarray(values, dtype=np.float32))


def get_float_attribute(obj, name):
    import numpy as np

    attr = obj.data.attributes.get(name)
    if attr is None:
        return None
    out = np.empty(len(obj.data.vertices), dtype=np.float32)
    attr.data.foreach_get("value", out)
    return out


def set_colour_attribute(obj, name, rgb) -> None:
    import numpy as np

    mesh = obj.data
    attr = mesh.attributes.get(name)
    if attr is not None:
        mesh.attributes.remove(attr)
    attr = mesh.attributes.new(name=name, type="FLOAT_COLOR", domain="POINT")
    rgba = np.ones((len(mesh.vertices), 4), dtype=np.float32)
    rgba[:, :3] = np.asarray(rgb, dtype=np.float32)
    attr.data.foreach_set("color", rgba.reshape(-1))


def get_colour_attribute(obj, name):
    import numpy as np

    attr = obj.data.attributes.get(name)
    if attr is None:
        return None
    out = np.empty(len(obj.data.vertices) * 4, dtype=np.float32)
    attr.data.foreach_get("color", out)
    return out.reshape(-1, 4)[:, :3].astype(np.float64)


# =====================================================================
# the density warp
# =====================================================================


class RadialBump:
    """An invertible, COMPACTLY SUPPORTED radial expansion about a point.

    QuadriFlow's density is uniform in object space, and a uniform 11 mm
    quad is fine on a thigh and useless on an eyelid. So the surface is
    pushed through a smooth bijection of R^3 that INFLATES the regions
    that need topology, is remeshed while inflated, and is pushed back
    through the exact inverse.

    The map is p -> c + (p-c) * f(r)/r with f' > 0, so it is a bijection
    of R^3 and cannot fold the surface through itself.

    WHY COMPACT SUPPORT, measured the hard way. The first version used
    f(r) = integral of 1 + (gain-1)*exp(-(r/R)^2) unnormalised. That
    function is asymptotically r + K with K = (gain-1)*R*sqrt(pi)/2, so
    it does not decay: it shifts the ENTIRE space outward by K and
    magnifies everything at distance r by 1 + K/r. Twelve such bumps
    inflated Lord Beeruz's 3.02 m^2 of surface to 23.01 m^2, and since
    QuadriFlow spends a fixed face budget over whatever it is given, the
    density the bumps were supposed to concentrate was spread over an
    inflated everywhere instead. The hands came out at a 18.6 mm median
    edge -- COARSER than the 10.7 mm torso they were supposed to beat.

    So f is now renormalised to f(R_out) = R_out and pinned to the
    identity beyond it. Inflating a region now COMPRESSES the annulus
    around it, which is the honest trade: quads have to come from
    somewhere, and taking them from the neighbourhood is the point.

    ``gain`` is f'(0), the linear magnification at the centre, and the
    amplitude that achieves it is solved for rather than assumed. It is
    bounded by support/(sqrt(pi)/2) and a request past that raises.
    """

    SAMPLES = 4096

    def __init__(self, centre, radius: float, gain: float,
                 support: float = 5.0):
        import numpy as np

        self.centre = np.asarray(centre, dtype=np.float64)
        self.radius = float(radius)
        self.gain = float(gain)
        self.support = float(support)
        self.rmax = self.radius * self.support

        grid = np.linspace(0.0, self.rmax, self.SAMPLES)
        kernel = np.exp(-(grid / self.radius) ** 2)
        step = grid[1] - grid[0]
        j = float(np.sum((kernel[1:] + kernel[:-1]) * 0.5 * step))
        limit = self.rmax / j
        if self.gain >= limit:
            raise ValueError(
                f"gain {self.gain} is unreachable for radius {self.radius} "
                f"at support {self.support}: the ceiling is {limit:.3f}")
        amplitude = (self.rmax * (self.gain - 1.0)
                     / (self.rmax - self.gain * j))
        speed = 1.0 + amplitude * kernel
        raw = np.concatenate([[0.0], np.cumsum(
            (speed[1:] + speed[:-1]) * 0.5 * step)])
        self._r = grid
        self._f = raw * (self.rmax / raw[-1])
        self._speed = speed * (self.rmax / raw[-1])
        self.amplitude = amplitude

    def _f_of(self, r):
        import numpy as np
        return np.where(r >= self.rmax, r, np.interp(r, self._r, self._f))

    def _f_inv(self, s):
        import numpy as np
        return np.where(s >= self.rmax, s, np.interp(s, self._f, self._r))

    def _apply(self, points, scale_of):
        import numpy as np
        d = np.atleast_2d(np.asarray(points, dtype=np.float64)) - self.centre
        r = np.linalg.norm(d, axis=1)
        safe = np.maximum(r, 1e-12)
        out = self.centre + d * (scale_of(r) / safe)[:, None]
        return out if np.ndim(points) > 1 else out[0]

    def forward(self, points):
        return self._apply(points, self._f_of)

    def inverse(self, points):
        return self._apply(points, self._f_inv)

    def anisotropy(self):
        """(max radial-over-tangential, min radial-over-tangential)."""
        import numpy as np
        r = self._r[1:]
        ratio = self._speed[1:] / (self._f[1:] / r)
        return float(np.max(ratio)), float(np.min(ratio))

    def describe(self) -> dict:
        hi, lo = self.anisotropy()
        return {
            "centre": [round(float(v), 5) for v in self.centre],
            "radius_m": round(self.radius, 5),
            "support_m": round(self.rmax, 5),
            "gain_at_centre": round(self.gain, 4),
            "amplitude": round(self.amplitude, 4),
            "anisotropy_max": round(hi, 4),
            "anisotropy_min": round(lo, 4),
            "identity_beyond_m": round(self.rmax, 5),
        }


def resolve_bumps(bumps):
    """Move each bump's centre through the bumps applied before it.

    The bumps compose, so by the time bump k runs, bumps 1..k-1 have
    already moved the surface. Specifying every centre in the ORIGINAL
    frame silently aimed each bump at where its target used to be: the
    hand bump in the first run fired into empty space roughly half a
    metre from the hand it was meant to refine.

    Composing bijections stays a bijection whatever the centres are, so
    resolving them like this costs nothing and makes each bump land on
    the thing it names.
    """
    resolved = []
    for bump in bumps:
        centre = bump.centre
        for done in resolved:
            centre = done.forward(centre)
        resolved.append(RadialBump(centre, bump.radius, bump.gain,
                                   bump.support))
    return resolved


def warp_forward(points, bumps):
    for bump in bumps:
        points = bump.forward(points)
    return points


def warp_inverse(points, bumps):
    for bump in reversed(bumps):
        points = bump.inverse(points)
    return points


# =====================================================================
# rendering
# =====================================================================

RENDER_PX = 1000


def setup_world(scene=None, colour=(0.05, 0.05, 0.06, 1.0)):
    import bpy

    scene = scene or bpy.context.scene
    world = bpy.data.worlds.get("lb_world") or bpy.data.worlds.new("lb_world")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = colour
    bg.inputs[1].default_value = 1.0
    return world


def add_lights(bounds: dict, prefix: str = "lb"):
    """The SAME three-point rig the approved 0.1.0 audit renders used.

    Reused deliberately: a side-by-side that changes the lighting is
    comparing two lightings, not two meshes.
    """
    import bpy
    from mathutils import Vector

    centre = Vector(((bounds["min"][0] + bounds["max"][0]) / 2,
                     (bounds["min"][1] + bounds["max"][1]) / 2,
                     (bounds["min"][2] + bounds["max"][2]) / 2))
    height = max(1e-6, bounds["height_z_m"])
    rig = [("key", (-1.2, -1.6, 1.1), 900.0),
           ("fill", (1.6, -1.1, 0.2), 350.0),
           ("rim", (0.3, 1.7, 1.3), 600.0)]
    made = []
    for name, offset, power in rig:
        data = bpy.data.lights.new(f"{prefix}_{name}", type="AREA")
        data.energy = power * height * height
        data.size = height * 0.9
        obj = bpy.data.objects.new(f"{prefix}_{name}", data)
        obj.location = centre + Vector(offset) * height
        obj.rotation_euler = (centre - obj.location).to_track_quat(
            "-Z", "Y").to_euler()
        bpy.context.collection.objects.link(obj)
        made.append(obj)
    return made


def make_camera(bounds, direction, *, focus_z=None, span=None, offset_x=0.0,
                offset_y=0.0, name="lb_cam"):
    """Orthographic camera. ``focus_z`` is a fraction of height from the feet."""
    import bpy
    from mathutils import Vector

    centre = Vector(((bounds["min"][0] + bounds["max"][0]) / 2,
                     (bounds["min"][1] + bounds["max"][1]) / 2,
                     (bounds["min"][2] + bounds["max"][2]) / 2))
    height = max(1e-6, bounds["height_z_m"])
    if focus_z is not None:
        centre.z = bounds["min"][2] + height * focus_z
    centre.x += offset_x
    centre.y += offset_y
    extent = span * height if span else height * 1.08

    data = bpy.data.cameras.new(name)
    data.type = "ORTHO"
    data.ortho_scale = extent
    cam = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(cam)
    cam.location = centre + Vector(direction).normalized() * (height * 4.0)
    cam.rotation_euler = (centre - cam.location).to_track_quat(
        "-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    return cam, extent


def render_to(path, camera, *, px=RENDER_PX, transparent=False,
              engine="BLENDER_EEVEE_NEXT", samples=32, exposure=0.0):
    import bpy

    scene = bpy.context.scene
    scene.camera = camera
    scene.render.engine = engine
    if engine == "BLENDER_EEVEE_NEXT":
        scene.eevee.taa_render_samples = samples
    scene.render.resolution_x = px
    scene.render.resolution_y = px
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = transparent
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    # The audit's three-point rig is aimed at the body centre and is
    # measurably too hot on the head: the master's own face renders
    # blown to white under it, and so does anything put beside it. Close
    # -up boards pull the exposure down; both sides of a pair always get
    # the same number, so the comparison stays a comparison.
    scene.view_settings.exposure = exposure
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(Path(path).resolve())
    bpy.ops.render.render(write_still=True)
    return str(Path(path).resolve())


#: The four canonical checkpoint views every R-stage must produce.
STANDARD_VIEWS = (
    ("front", (0.0, -1.0, 0.0)),
    ("three_quarter", (-0.7071, -0.7071, 0.0)),
    ("profile", (-1.0, 0.0, 0.0)),
    ("back", (0.0, 1.0, 0.0)),
)


def alpha_mask(path):
    """Boolean silhouette from a transparent render's ALPHA channel.

    Measured lesson carried forward from the QA lane: Workbench paints a
    vertical GRADIENT behind the subject, so luma thresholding cannot
    extract a silhouette. Alpha can.
    """
    import bpy
    import numpy as np

    img = bpy.data.images.load(str(Path(path).resolve()), check_existing=False)
    w, h = img.size
    buf = np.empty(w * h * img.channels, dtype=np.float32)
    img.pixels.foreach_get(buf)
    buf = buf.reshape(h, w, img.channels)
    mask = buf[:, :, 3] > 0.5
    bpy.data.images.remove(img)
    return mask


def contact_sheet(out_path, panel_paths, *, columns=4, label_rows=None):
    """Tile PNGs into one sheet. Pure numpy; no compositor, no UI."""
    import bpy
    import numpy as np

    tiles = []
    for p in panel_paths:
        img = bpy.data.images.load(str(Path(p).resolve()), check_existing=False)
        w, h = img.size
        buf = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(buf)
        tiles.append(buf.reshape(h, w, img.channels)[:, :, :4].copy())
        bpy.data.images.remove(img)
    if not tiles:
        return None

    tile_h = max(t.shape[0] for t in tiles)
    tile_w = max(t.shape[1] for t in tiles)
    rows = int(math.ceil(len(tiles) / columns))
    sheet = np.zeros((rows * tile_h, columns * tile_w, 4), dtype=np.float32)
    sheet[:, :, 3] = 1.0
    for index, tile in enumerate(tiles):
        r, c = divmod(index, columns)
        th, tw = tile.shape[0], tile.shape[1]
        top = r * tile_h
        left = c * tile_w
        sheet[top:top + th, left:left + tw, :tile.shape[2]] = tile
        if tile.shape[2] < 4:
            sheet[top:top + th, left:left + tw, 3] = 1.0

    out = bpy.data.images.new("lb_sheet", width=sheet.shape[1],
                              height=sheet.shape[0], alpha=True,
                              float_buffer=False)
    out.pixels.foreach_set(sheet.reshape(-1))
    out.filepath_raw = str(Path(out_path).resolve())
    out.file_format = "PNG"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.save()
    bpy.data.images.remove(out)
    return str(Path(out_path).resolve())
