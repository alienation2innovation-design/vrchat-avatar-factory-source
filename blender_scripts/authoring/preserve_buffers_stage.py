# blender_scripts/authoring/preserve_buffers_stage.py
"""Stage: subject -> geometry buffers (depth, normal, owner id, face
correspondence) and clay RGB from a declared camera set, `repeats` times
each, in ONE sealed array package (spec 7.2-7.4).

    blender --background --factory-startup --python-exit-code 17
        --python blender_scripts/_attest_child.py --
        --af-stage blender_scripts/authoring/preserve_buffers_stage.py
        -- --job <job.json>

launched by `tools.lb_qa.run_stage("preserve_buffers_stage", ["--job", ...])`.
Saves no .blend and modifies no file on disk but the package it writes.

Job (`action: "buffers"`):
    inputs  = {"subject": "<candidate package path>" | {"scene": <blend>, "object": <name>},
               "cameras": [{"name", "right", "up", "size_px"}], "ortho_scale_m": float,
               "centre": [x, y, z], "repeats": int, "textured": bool,
               "inspection_state": {"id": str, "kind": <INSPECTION_KINDS>, "hide_owner": [int]}}
    outputs = {"package": path}

`inputs.inspection_state` is OPTIONAL and EXPOSES ONLY: the owner domains it
names are not rendered, so a buried draft can be SEEN. It is recorded verbatim
in the package meta as `inspection_state`, its `kind` must be one of
`factory.preserve.states.INSPECTION_KINDS`, and no classification code reads a
buffers package -- an inspection render is evidence for a human and can never
become a face class. The `face_{c}_{k}` correspondence buffer keeps the
SUBJECT's original face numbering, so hiding changes what is visible and
nothing about what an index means.

Package arrays per camera `c` and repeat `k`: `depth_{c}_{k}` (H,W float32,
NaN background, metres along the view axis), `normal_{c}_{k}` (H,W,3
float32, NaN background), `id_{c}_{k}` (H,W int32 owner domain, -1
background), `face_{c}_{k}` (H,W int32 subject face index, -1 background:
the per-pixel correspondence buffer; the host resolves face -> origin ->
sub-region), `rgb_{c}_{k}` (H,W,3 uint8 clay) and, when `textured`,
`tex_{c}_{k}`. Meta: `camera_digest`, `render_digest`, `repeats`,
`blender_version`, `subject`.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("preserve_buffers_stage")

import numpy as np  # noqa: E402
import bpy  # noqa: E402

from blender_scripts.authoring.preserve import bpyio, job as J, render as R  # noqa: E402
from factory.fidelity import sealed  # noqa: E402
from factory.preserve import cameras as CAM, formats  # noqa: E402
from factory.preserve.states import INSPECTION_KINDS  # noqa: E402

PASSES = ("rgb", "depth", "normal", "id", "face")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _inspection(inputs: dict):
    """The declared inspection state, validated. Returns `(state, hidden)`
    where `hidden` is the set of owner domains to leave out of the render, or
    `(None, set())` when the job declares none."""
    state = inputs.get("inspection_state")
    if state is None:
        return None, set()
    if not isinstance(state, dict) or not state.get("id"):
        raise J.JobError("inspection_state must be an object carrying an id")
    if state.get("kind") not in INSPECTION_KINDS:
        raise J.JobError(f"inspection_state kind {state.get('kind')!r} is not one of {list(INSPECTION_KINDS)}; "
                         "a buffers render may only be labelled with an inspection kind")
    hidden = state.get("hide_owner", [])
    if not isinstance(hidden, list) or any(not isinstance(v, int) or isinstance(v, bool) for v in hidden):
        raise J.JobError("inspection_state.hide_owner must be a list of integer owner domains")
    return state, {int(v) for v in hidden}


def _keep_mask(owner: np.ndarray, hidden: set) -> np.ndarray:
    keep = ~np.isin(owner, sorted(hidden))
    if not keep.any():
        raise J.JobError("inspection state hides every face "
                         f"(owners {sorted(int(o) for o in np.unique(owner))})")
    return keep


def _hide_faces(obj, owner: np.ndarray, face_index: np.ndarray, hidden: set):
    """Remove the hidden owners' faces from the RENDERED COPY. Vertices are
    kept, so point attributes stay valid, and the surviving faces carry their
    ORIGINAL indices out in `face_index` -- the correspondence buffer must mean
    the same thing whether or not a state hid anything."""
    import bmesh
    keep = _keep_mask(owner, hidden)
    if keep.all():
        return owner, face_index
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    doomed = [f for i, f in enumerate(bm.faces) if not keep[i]]
    bmesh.ops.delete(bm, geom=doomed, context="FACES_ONLY")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    if len(obj.data.polygons) != int(keep.sum()):
        raise J.JobError(f"hiding left {len(obj.data.polygons)} faces, expected {int(keep.sum())}")
    return owner[keep], face_index[keep]


def _subject(inputs: dict, hidden: set):
    """The object to render, its per-polygon owner domain, the ORIGINAL face
    index of every rendered polygon, and how it was bound. A package subject is
    built from arrays; a scene subject is opened read-only."""
    subject = inputs["subject"]
    if isinstance(subject, str):
        arrays, meta = formats.read_package(Path(subject))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        faces = np.asarray(arrays["F"])
        owner = np.asarray(arrays["owner_face"], dtype=np.int64) if "owner_face" in arrays \
            else np.zeros(len(faces), dtype=np.int64)
        face_index = np.arange(len(faces), dtype=np.int64)
        if hidden:
            keep = _keep_mask(owner, hidden)
            faces, owner, face_index = faces[keep], owner[keep], face_index[keep]
        obj = bpyio.object_from_arrays("PRESERVE_subject", arrays["V"], faces,
                                       {"owner_domain": owner})
        if "origin_face" in arrays:
            attr = obj.data.attributes.new("origin_face", "INT", "POINT")
            attr.data.foreach_set("value", np.asarray(arrays["origin_face"], dtype=np.int32))
        bound = {"kind": "package", "path": Path(subject).as_posix(), "package_digest": meta["digest"],
                 "source_sha256": meta.get("source_sha256")}
        return obj, owner, face_index, bound
    scene = Path(subject["scene"])
    actual = _sha(scene)
    expected = subject.get("scene_sha256")
    if expected and actual != expected:
        raise J.JobError(f"scene hashes {actual}, job binds {expected}")
    bpy.ops.wm.open_mainfile(filepath=str(scene), load_ui=False)
    obj = bpy.data.objects[subject["object"]]
    for other in bpy.data.objects:
        if other.type == "MESH" and other is not obj:
            other.hide_render = True
    try:
        owner = bpyio.face_int_attribute(obj, "owner_domain")
    except KeyError:
        owner = np.zeros(len(obj.data.polygons), dtype=np.int64)
    face_index = np.arange(len(obj.data.polygons), dtype=np.int64)
    if hidden:
        owner, face_index = _hide_faces(obj, owner, face_index, hidden)
    bound = {"kind": "scene", "path": scene.as_posix(), "scene_sha256": actual, "object": obj.name}
    return obj, owner, face_index, bound


def _polygon_normals(obj) -> np.ndarray:
    mesh = obj.data
    n = np.empty(len(mesh.polygons) * 3, dtype=np.float64)
    mesh.polygons.foreach_get("normal", n)
    n = n.reshape(-1, 3)
    m = np.array(obj.matrix_world, dtype=np.float64)[:3, :3]
    n = n @ np.linalg.inv(m).T
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(norm > 1e-18, norm, 1.0)


def _has_texture(obj) -> bool:
    for slot in obj.material_slots:
        mat = slot.material
        if mat is not None and mat.use_nodes and any(
                getattr(n, "image", None) is not None for n in mat.node_tree.nodes):
            return True
    return False


def main() -> None:
    job = J.load_job(J.job_path_from_argv())
    if job["action"] != "buffers":
        raise J.JobError(f"action is {job['action']!r}, this stage renders buffers")
    inputs, outputs = job["inputs"], job["outputs"]
    package_out = Path(outputs["package"])
    if package_out.with_suffix(".npz").exists() or package_out.with_suffix(".json").exists():
        raise J.JobError(f"{package_out} exists; a buffer package is never overwritten")
    repeats = int(inputs["repeats"])
    if repeats < 1:
        raise J.JobError("repeats must be at least 1")
    cams = CAM.camera_set(inputs["cameras"])
    if not cams:
        raise J.JobError("no cameras declared")
    centre = [float(c) for c in inputs["centre"]]
    ortho_scale = float(inputs["ortho_scale_m"])
    textured = bool(inputs.get("textured", False))

    inspection, hidden = _inspection(inputs)
    obj, owner, face_ids, bound = _subject(inputs, hidden)
    scene = bpy.context.scene
    world_rgb = (0.0, 0.0, 0.0)
    R.configure_deterministic(scene, world_rgb=world_rgb)
    original_materials = [slot.material for slot in obj.material_slots]
    can_texture = textured and _has_texture(obj)
    if textured and not can_texture:
        raise J.JobError("textured buffers requested but the subject carries no image material")

    n_faces = len(obj.data.polygons)
    if n_faces != len(face_ids):
        raise J.JobError(f"{n_faces} rendered faces carry {len(face_ids)} subject indices")
    normals = _polygon_normals(obj)
    R.attribute_colour(obj, "preserve_normal", R.encode_normals(normals))
    R.attribute_colour(obj, "preserve_owner", R.encode_ids(owner))
    R.attribute_colour(obj, "preserve_face", R.encode_ids(face_ids))
    shading = scene.display.shading
    tmp = package_out.parent / f"{package_out.name}.exr-tmp"

    arrays: dict = {}
    per_camera = []
    for cam in cams:
        R.orthographic_camera(f"preserve_cam_{cam.name}", centre, cam.right, cam.up, ortho_scale, cam.size_px)
        per_camera.append({"name": cam.name, "right": list(cam.right), "up": list(cam.up),
                           "size_px": cam.size_px})
        for k in range(repeats):
            tag = f"{cam.name}-{k}"
            # clay: material colour under studio light; the depth pass rides along
            if can_texture:
                for slot, mat in zip(obj.material_slots, original_materials):
                    slot.material = mat
            R.clay_material(obj)
            shading.light = "STUDIO"; shading.color_type = "MATERIAL"
            clay = R.render_buffers(tmp, f"{tag}-clay")
            arrays[f"depth_{cam.name}_{k}"] = clay["depth"].astype(np.float32)
            arrays[f"rgb_{cam.name}_{k}"] = R.to_srgb8(clay["rgba"][..., :3])
            # attribute renders: flat light, exact colours, no anti-aliasing
            shading.light = "FLAT"; shading.color_type = "VERTEX"
            for attr_name, key in (("preserve_normal", "normal"), ("preserve_owner", "id"),
                                   ("preserve_face", "face")):
                obj.data.color_attributes.active_color = obj.data.color_attributes[attr_name]
                index = list(obj.data.color_attributes).index(obj.data.color_attributes[attr_name])
                obj.data.color_attributes.active_color_index = index
                obj.data.color_attributes.render_color_index = index
                out = R.render_buffers(tmp, f"{tag}-{key}")
                rgb, alpha = out["rgba"][..., :3], out["alpha"]
                if key == "normal":
                    arrays[f"normal_{cam.name}_{k}"] = R.decode_normals(rgb, alpha)
                else:
                    arrays[f"{key}_{cam.name}_{k}"] = R.decode_ids(rgb, alpha)
            if can_texture:
                for slot, mat in zip(obj.material_slots, original_materials):
                    slot.material = mat
                shading.light = "STUDIO"; shading.color_type = "TEXTURE"
                tex = R.render_buffers(tmp, f"{tag}-tex")
                arrays[f"tex_{cam.name}_{k}"] = R.to_srgb8(tex["rgba"][..., :3])
    for exr in tmp.glob("*.exr"):
        exr.unlink()
    try:
        tmp.rmdir()
    except OSError:
        pass

    passes = list(PASSES) + (["tex"] if can_texture else [])
    render_body = R.render_digest_body(
        engine=scene.render.engine, size_px=max(c.size_px for c in cams), world_rgb=world_rgb,
        view_transform=scene.view_settings.view_transform, passes=passes,
        render_aa=scene.display.render_aa, light="STUDIO/FLAT", blender_version=bpy.app.version_string)
    formats.write_package(package_out, arrays,
                          {"kind": "preserve-buffers", "source_sha256": job["source_sha256"],
                           "subject": bound, "cameras": per_camera, "centre": centre,
                           "ortho_scale_m": ortho_scale, "repeats": repeats, "textured": can_texture,
                           "camera_digest": CAM.camera_digest(cams),
                           "render_digest": sealed.digest_of(render_body), "render": render_body,
                           "faces": int(n_faces), "domains": sorted(int(d) for d in np.unique(owner)),
                           "inspection_state": inspection,
                           "blender_version": bpy.app.version_string})


main()
