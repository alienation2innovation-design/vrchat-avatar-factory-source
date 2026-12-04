# blender_scripts/authoring/preserve_probe_stage.py
"""Stage: source scene -> welded proxy arrays, face classes, reachability.

    blender --background --factory-startup --python-exit-code 17
        --python blender_scripts/_attest_child.py --
        --af-stage blender_scripts/authoring/preserve_probe_stage.py
        -- --job <job.json>

launched by `tools.lb_qa.run_stage("preserve_probe_stage", ["--job", ...])`.
Read-only: it saves nothing and modifies no file on disk.

`inputs.object` may be `null`, meaning THE only MESH object in the scene --
refused if the scene holds none or several, because "the mesh" is not a thing
a stage may pick between.

`inputs.face_attribute_filter` ({"name", "value"}) keeps the faces an integer
attribute labels. The stage RESOLVES THE DOMAIN FROM THE FILE rather than
being told it: `lb_region`, the attribute this was written for, is an INT
POINT attribute (`lb_retopo.common.set_int_attribute` creates every integer
attribute with `domain="POINT"`), so a FACE-only reader would have refused
every real subject. A POINT attribute selects a face by the majority rule
`probe.majority_face_class` already uses for colour classes; a FACE attribute
is read straight through `origin`. The resolved domain and the counts are
recorded in the package meta, so a reader can see which rule was applied.

`inputs.basecolor_image` is a name (which must agree with the object's own
material), `null` (resolve it from that material), or `false` -- THE SUBJECT
CARRIES NO BASE-COLOUR MAP. `false` is checked, never believed: if an sRGB
image is found anyway the stage refuses, because a job that is wrong about its
subject must not quietly produce a package. On a genuinely unmapped subject the
package OMITS `rgb` and `face_class` and the meta records
`colour_classes: "UNMEASURED..."`. It does not invent a class. The i004
candidate is such a subject: `lord_z/iterations/torso_back_pelvis/
i004_source_bound_torso.py:805-823` gives `LZ_torso-back-pelvis` a flat
`LZ_skin` Principled material and samples the master's map on the SOURCE side
only, so there is no candidate-side colour to classify and never was.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("preserve_probe_stage")

import numpy as np  # noqa: E402
import bpy  # noqa: E402

from blender_scripts.authoring.lb_retopo import common as lbc  # noqa: E402
from blender_scripts.authoring.preserve import bpyio, job as J, probe  # noqa: E402
from factory.preserve import formats  # noqa: E402


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _basecolor_image(obj, expected_name):
    """The sRGB image the object's OWN material samples; a typed name must
    agree with it, so the job cannot classify a body by another mesh's map.

    `expected_name is False` declares the subject carries no base-colour map,
    and returns None -- but only after looking: a declaration that disagrees
    with the file is refused in BOTH directions."""
    declared_absent = expected_name is False
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            img = getattr(node, "image", None)
            if img is not None and img.colorspace_settings.name == "sRGB":
                if declared_absent:
                    raise J.JobError(f"the job declares {obj.name} carries no base-colour map, "
                                     f"but its material samples {img.name!r}")
                if expected_name and img.name != expected_name:
                    raise J.JobError(f"{obj.name}'s material samples {img.name!r}, "
                                     f"the job names {expected_name!r}")
                return img
    if declared_absent:
        return None
    raise J.JobError(f"{obj.name} carries no material with an sRGB image")


def _subject(inputs) -> object:
    """The named object, or THE single MESH object when the job names none."""
    name = inputs.get("object")
    if name is not None:
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise J.JobError(f"the scene carries no object named {name!r}")
        if obj.type != "MESH":
            raise J.JobError(f"{name!r} is a {obj.type}, not a MESH")
        return obj
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if len(meshes) != 1:
        raise J.JobError(f"inputs.object is null, which means THE mesh of the scene, and this scene "
                         f"holds {len(meshes)} MESH objects ({sorted(o.name for o in meshes)}); "
                         f"name the one you mean")
    return meshes[0]


def _attribute_keep(proxy, F, origin, spec):
    """Face indices an integer attribute labels `value`, and the report of how.

    The DOMAIN IS MEASURED, not declared: an INT POINT attribute selects a face
    by majority vertex label (the rule this stage already applies to colour
    classes), an INT FACE attribute is read straight through `origin`."""
    name, value = spec.get("name"), spec.get("value")
    if not isinstance(name, str) or not isinstance(value, int) or isinstance(value, bool):
        raise J.JobError("face_attribute_filter needs a string name and an integer value")
    attr = proxy.data.attributes.get(name)
    if attr is None:
        raise J.JobError(f"{proxy.name} carries no attribute {name!r} "
                         f"(it has {sorted(a.name for a in proxy.data.attributes)})")
    if attr.data_type != "INT" or attr.domain not in ("POINT", "FACE"):
        raise J.JobError(f"attribute {name!r} is {attr.data_type} on {attr.domain}; "
                         f"this filter reads INT POINT or INT FACE")
    raw = np.empty(len(attr.data), dtype=np.int64)
    attr.data.foreach_get("value", raw)
    if attr.domain == "POINT":
        per_face = probe.majority_face_class(F, raw)
        rule = "majority vertex label"
    else:
        per_face = raw[np.asarray(origin, dtype=np.int64)]
        rule = "face label through origin"
    keep = np.flatnonzero(per_face == value).astype(np.int64)
    if keep.size == 0:
        raise J.JobError(f"attribute {name!r} labels no face {value}; the filter would empty the package")
    return keep, {"name": name, "value": int(value), "domain": attr.domain, "rule": rule,
                  "kept": int(keep.size), "of": int(len(F))}


def main() -> None:
    job = J.load_job(J.job_path_from_argv())
    inputs, outputs = job["inputs"], job["outputs"]
    scene = Path(inputs["scene"])
    actual = _sha(scene)
    if actual != inputs["scene_sha256"]:
        raise J.JobError(f"scene hashes {actual}, job binds {inputs['scene_sha256']}")
    bpy.ops.wm.open_mainfile(filepath=str(scene), load_ui=False)
    src = _subject(inputs)
    proxy = probe.welded_proxy(src, float(inputs["weld_distance_m"]))
    V, F, origin = bpyio.mesh_arrays(proxy)
    image = _basecolor_image(src, inputs.get("basecolor_image"))
    if image is not None:
        rgb = np.asarray(lbc.sample_vertex_colours(proxy, image), dtype=np.float64)
        vertex_class = np.asarray(lbc.classify_colours(rgb)[0], dtype=np.int64)  # (classes, sat, val)
        face_class = probe.majority_face_class(F, vertex_class)
    else:
        # NOT class 6 ("other") for every face: that is a measurement this
        # subject does not support. The arrays are absent and the meta says so.
        rgb = face_class = None
    reachable = probe.reachability(proxy, probe.direction_set(int(inputs["directions"])))
    reachable = reachable[origin]
    keep, filter_report = inputs.get("face_ids"), None
    spec = inputs.get("face_attribute_filter")
    if spec is not None:
        if keep is not None:
            raise J.JobError("face_ids and face_attribute_filter both select faces; "
                             "give one, so the package's face set has one stated origin")
        keep, filter_report = _attribute_keep(proxy, F, origin, spec)
    if keep is not None:
        keep = np.asarray(keep, dtype=np.int64)
        F = F[keep]; reachable = reachable[keep]; origin = origin[keep]
        if face_class is not None:
            face_class = face_class[keep]
    src_v = np.empty(len(src.data.vertices) * 3); src.data.vertices.foreach_get("co", src_v)
    prox_v = np.empty(len(proxy.data.vertices) * 3); proxy.data.vertices.foreach_get("co", prox_v)
    # every proxy vertex coincides with some source vertex: welding moves nothing
    from mathutils.kdtree import KDTree
    tree = KDTree(len(src.data.vertices))
    for i, co in enumerate(src_v.reshape(-1, 3)):
        tree.insert(co, i)
    tree.balance()
    max_move = max(tree.find(co)[2] for co in prox_v.reshape(-1, 3))
    # ONLY when a filter ran. An unfiltered probe's meta must stay what it was,
    # or the committed probe_digest 6dd3abef... stops being reproducible by the
    # code that produced it -- and contracts/preserve/lord-z/{torso-crop,
    # spike-crops}.json both bind that digest.
    extra = {"face_attribute_filter": filter_report} if filter_report else {}
    arrays = {"V": V, "F": F, "rgb": rgb, "face_class": face_class,
              "reachable": reachable, "source_face": origin}
    if image is None:
        del arrays["rgb"], arrays["face_class"]
        extra["colour_classes"] = ("UNMEASURED: the subject carries no material with an sRGB "
                                   "image, so there is no colour to classify; `rgb` and "
                                   "`face_class` are absent rather than invented")
    formats.write_package(Path(outputs["package"]), arrays,
                          {"kind": "preserve-probe", "source_sha256": job["source_sha256"],
                           "scene_sha256": actual, "object": src.name,
                           "weld_distance_m": float(inputs["weld_distance_m"]),
                           "directions": int(inputs["directions"]),
                           "basecolor_image": image.name if image is not None else None,
                           "proxy_vs_source_max_m": float(max_move),
                           "blender_version": bpy.app.version_string, **extra})


main()
