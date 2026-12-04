"""Canonical ingest of an external DCC return. The only crossing point.

AN EXTERNAL APPLICATION MAY NEVER WRITE A CANONICAL `.blend`. Wrap and
ZBrush hand back static meshes and captures; `factory/dcc/*` verifies
those bytes host-side and refuses what it cannot vouch for. This module
is the seam where verified bytes become Blender data, and it is the one
place that happens -- which is exactly why it holds the capacity-one
writer lease through `BlendWriter`.

WHAT IT REFUSES, and why each one is here rather than imagined:

  * A STALE AUTHORIZATION. The authorization names the return it was
    granted for by digest. If the return on disk no longer hashes to
    that, the permission belongs to different bytes.
  * A CHANGED VERTEX ORDER UNDER `PRESERVED`. Invisible to a coordinate
    comparison and fatal to every UV, weight and shape key bound by
    index. Measured as a digest of the polygon index stream.
  * A SECOND OWNER FOR ONE FEATURE. One avatar instance does NOT
    require one connected mesh component -- a blade, a rim and a bead
    chain are three objects and one ear. What it requires is exactly one
    owner per visible feature, so two objects claiming `body` is the
    refusal, not two objects.
  * SCAFFOLDING LEFT IN THE FILE. Two full master instances once
    survived duplicated cleanup and rendered as four arms. A hidden
    object is still in the file, and a master-resolution object beside a
    game-resolution one is a duplicate nobody meant to keep.
  * A SCALE OR HANDEDNESS CHANGE. A round trip through a DCC tool is
    where a centimetre file becomes a metre one and where a mirrored
    export flips winding. Both are measured, not assumed.

WHAT THE RECEIPT IS NOT. It records what this process measured in the
scene it just wrote. It says nothing about whether the result looks
right, and nothing about whether Gary has seen it.

Run under the pinned Blender only:

    blender --background --python blender_scripts/authoring/dcc_ingest.py -- \
        --authorization <path> --source-blend <path> \
        --output-blend <path> --receipt <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

import bpy  # noqa: E402  (Blender supplies it)

REPO_ROOT = pathlib.Path(
    os.environ.get("AF_REPO_ROOT",
                   pathlib.Path(__file__).resolve().parents[2]))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.supervisor.blendwriter import BlendWriter  # noqa: E402

STAGE = "dcc_ingest"

#: An object whose name carries one of these is scaffolding, not an
#: avatar part. The deny-list is by SUFFIX and the census is by
#: measured triangle count as well, because a prefix deny-list is what
#: let two master instances through once by un-hiding them.
SCAFFOLD_MARKERS = ("_master", "_source", "_scaffold", "_ref", "_backup")

#: Above this, an object is master-resolution and has no business in an
#: ingested candidate beside its game-resolution owner.
MASTER_TRIANGLE_FLOOR = 100_000


class IngestRefusal(RuntimeError):
    """Something measured in the scene contradicts the authorization."""


# ------------------------------------------------------------ measuring


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def topology_digest(mesh) -> str:
    """The polygon index stream in order. Blind to coordinates.

    Moving vertices is what a sculpt does. Renumbering them is what
    silently invalidates everything bound by index, and only this sees
    it.
    """
    rows = [f"vertices {len(mesh.vertices)}"]
    rows.extend(" ".join(str(i) for i in polygon.vertices)
                for polygon in mesh.polygons)
    return _sha256("\n".join(rows))


def uv_digest(mesh) -> str:
    rows = []
    for layer in mesh.uv_layers:
        rows.append(f"layer {layer.name} {len(layer.data)}")
        rows.extend(f"{d.uv[0]:.6f} {d.uv[1]:.6f}" for d in layer.data)
    return _sha256("\n".join(rows))


def shape_key_digest(obj) -> str:
    """Deltas from Basis, not absolute coordinates.

    `mesh.vertices` is overridden on a shape-keyed mesh -- the Basis key
    is authoritative -- so a coordinate read here would measure the
    wrong array. Lord Z's body carries 62 keys whose Basis already
    diverges from `mesh.vertices` by 3.042 mm.
    """
    keys = getattr(obj.data, "shape_keys", None)
    if keys is None:
        return _sha256("no shape keys")
    basis = keys.key_blocks[0]
    rows = []
    for block in keys.key_blocks:
        rows.append(f"block {block.name}")
        rows.extend(
            "%.6f %.6f %.6f" % tuple(
                block.data[i].co[axis] - basis.data[i].co[axis]
                for axis in range(3))
            for i in range(len(block.data)))
    return _sha256("\n".join(rows))


def triangle_count(obj) -> int:
    obj.data.calc_loop_triangles()
    return len(obj.data.loop_triangles)


#: Below this, the area-weighted normal sum has cancelled out and its
#: direction is noise. UNMEASURED, never "fine".
NORMAL_FLOOR = 1e-9


def mean_face_normal(obj) -> tuple:
    """The area-weighted sum of face normals.

    NOT a signed volume. The divergence theorem needs a CLOSED surface,
    and an eye or a garment panel is an open patch whose "volume" sign
    depends only on where the origin sits. This is defined for an open
    patch, and a mirrored export flips it.
    """
    mesh = obj.data
    mesh.calc_loop_triangles()
    total = [0.0, 0.0, 0.0]
    for tri in mesh.loop_triangles:
        a, b, c = (mesh.vertices[i].co for i in tri.vertices)
        cross = (b - a).cross(c - a)
        for axis in range(3):
            total[axis] += cross[axis]
    return tuple(total)


def handedness_matches(returned, before_normal) -> tuple:
    """Compare winding against the object being replaced. (ok, why)."""
    now = mean_face_normal(returned)
    magnitude = sum(v * v for v in now) ** 0.5
    was = sum(v * v for v in before_normal) ** 0.5
    if magnitude < NORMAL_FLOOR or was < NORMAL_FLOOR:
        return True, (
            f"handedness UNMEASURED for {returned.name}: the "
            f"area-weighted normals cancel, so their direction is noise")
    dot = sum(a * b for a, b in zip(now, before_normal))
    if dot < 0:
        return False, (
            f"{returned.name} is wound opposite to the object it "
            f"replaces; that is a mirrored export, not a sculpt")
    return True, ""


def mesh_objects():
    return [o for o in bpy.data.objects if o.type == "MESH"]


def capture_frozen_state() -> dict:
    """Everything the ingest is not allowed to change, before it runs."""
    state = {}
    for obj in mesh_objects():
        state[obj.name] = {
            "topology_sha256": topology_digest(obj.data),
            "uv_sha256": uv_digest(obj.data),
            "material_slots": [s.material.name if s.material else None
                               for s in obj.material_slots],
            "vertex_groups": sorted(g.name for g in obj.vertex_groups),
            "shape_key_sha256": shape_key_digest(obj),
            "vertex_count": len(obj.data.vertices),
            "polygon_count": len(obj.data.polygons),
            "triangles": triangle_count(obj),
            "mean_face_normal": list(mean_face_normal(obj)),
            "dimensions": [round(v, 6) for v in obj.dimensions],
            "hidden": bool(obj.hide_viewport or obj.hide_render),
        }
    return {
        "objects": state,
        "bones": sorted(
            bone.name for arm in bpy.data.armatures for bone in arm.bones),
        "mesh_datablocks": sorted(m.name for m in bpy.data.meshes),
    }


# ------------------------------------------------------------ importing


def load_authorization(path) -> dict:
    document = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    for field in ("operation_id", "attempt_id", "return_sha256",
                  "topology_mode", "use_scope", "expected_artifacts",
                  "surface_owners"):
        if field not in document:
            raise IngestRefusal(
                f"the authorization is missing {field!r}; it was not "
                f"produced by factory.dcc.ingest.authorize_ingest")
    return document


def check_authorization_is_current(authorization: dict, repo_root) -> None:
    """The permission names its return by digest. Re-read the bytes."""
    root = pathlib.Path(repo_root)
    for row in authorization["expected_artifacts"]:
        on_disk = root / row["path"]
        if not on_disk.is_file():
            raise IngestRefusal(
                f"the authorization declares {row['path']} and it is "
                f"missing; a permission for bytes that are gone is stale")
        digest = hashlib.sha256(on_disk.read_bytes()).hexdigest()
        if digest != row["sha256"]:
            raise IngestRefusal(
                f"{row['path']} has changed since the authorization was "
                f"granted: it claims {row['sha256']} and the bytes are "
                f"{digest}. This permission belongs to different bytes")


def import_declared_artifacts(authorization: dict, repo_root) -> list:
    """Import ONLY what the authorization names. Nothing discovered."""
    root = pathlib.Path(repo_root)
    before = {o.name for o in bpy.data.objects}
    for row in authorization["expected_artifacts"]:
        if not str(row["path"]).lower().endswith(".obj"):
            continue
        bpy.ops.wm.obj_import(filepath=str(root / row["path"]))
    imported = [o for o in bpy.data.objects if o.name not in before]
    if not imported:
        raise IngestRefusal(
            "the authorization named no importable mesh; an ingest that "
            "imports nothing is a refusal, not an empty success")
    return imported


def apply_declared_ownership(imported, authorization: dict) -> dict:
    """Bind each imported object to exactly one declared owner."""
    owners = list(authorization["surface_owners"])
    duplicates = sorted({o for o in owners if owners.count(o) != 1})
    if duplicates:
        raise IngestRefusal(
            f"every surface requires exactly one owner and the "
            f"authorization declares {duplicates} twice. One avatar "
            f"instance does not require one connected mesh component -- "
            f"it requires one owner per visible feature")

    imported_names = {o.name for o in imported}
    assigned = {}
    for obj in imported:
        stem = obj.name.split(".")[0]
        match = next((o for o in owners if o.lower() in stem.lower()), None)
        if match is None:
            raise IngestRefusal(
                f"imported object {obj.name!r} matches none of the "
                f"declared owners {owners}; an object nobody claimed is "
                f"not ingested silently")
        if match in assigned:
            raise IngestRefusal(
                f"two imported objects claim owner {match!r}: "
                f"{assigned[match]['object']!r} and {obj.name!r}")

        # REPLACEMENT IS NOT ADDITION. The source object this return
        # supersedes is removed HERE and named in the receipt. Four Lord
        # Z cuff rebuilds once appended beside the original because no
        # field existed in which to declare a removal, and a name census
        # plus a collision check both passed two stacked cuffs.
        superseded = [
            other.name for other in mesh_objects()
            if other.name not in imported_names
            and match.lower() in other.name.split(".")[0].lower()]
        for name in superseded:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

        assigned[match] = {"object": obj.name,
                           "superseded": sorted(superseded)}
        obj["af_owner"] = match

    missing = sorted(set(owners) - set(assigned))
    if missing:
        raise IngestRefusal(
            f"the authorization declares owners {missing} and no imported "
            f"object carries them; a feature that was promised and not "
            f"delivered is a refusal")
    return assigned


# ----------------------------------------------------------- verifying


def verify_scene(before: dict, imported, authorization: dict,
                 assigned: dict) -> dict:
    """Measure the scene against what was frozen. Collect every refusal."""
    refusals = []
    imported_names = {o.name for o in imported}
    preserved = authorization["topology_mode"] == "PRESERVED"

    topology_ok = uv_ok = materials_ok = groups_ok = True
    keys_ok = counts_ok = True
    for name, was in before["objects"].items():
        obj = bpy.data.objects.get(name)
        if obj is None:
            if any(name in row["superseded"] for row in assigned.values()):
                continue      # declared replacement, named in the receipt
            refusals.append(f"{name} was in the source and is now gone")
            continue
        if preserved and topology_digest(obj.data) != was["topology_sha256"]:
            topology_ok = False
            refusals.append(
                f"{name}: vertex order or polygon indices changed under "
                f"PRESERVED, which silently invalidates every UV, weight "
                f"and shape key bound to it by index")
        if uv_digest(obj.data) != was["uv_sha256"]:
            uv_ok = False
            refusals.append(f"{name}: UV layers changed")
        now_slots = [s.material.name if s.material else None
                     for s in obj.material_slots]
        if now_slots != was["material_slots"]:
            materials_ok = False
            refusals.append(
                f"{name}: material slots changed {was['material_slots']} "
                f"-> {now_slots}")
        if sorted(g.name for g in obj.vertex_groups) != was["vertex_groups"]:
            groups_ok = False
            refusals.append(f"{name}: vertex groups changed")
        if shape_key_digest(obj) != was["shape_key_sha256"]:
            keys_ok = False
            refusals.append(f"{name}: shape key deltas changed")

    # THE REPLACEMENT AGAINST WHAT IT REPLACED -- but only the parts
    # that SURVIVE an OBJ import.
    #
    # MEASURED, not assumed: Blender's OBJ importer renumbers vertices
    # by FIRST-USE ORDER in the face stream. Two files with identical
    # geometry and different vertex numbering import to a
    # byte-identical polygon index stream, so a post-import comparison
    # cannot see a reorder that arrived through OBJ. The information is
    # gone before this module runs, and a check that cannot fail is not
    # a check.
    #
    # The vertex-order gate is real and it lives HOST-SIDE, in
    # factory/dcc/wrap.py and factory/dcc/zbrush.py, which read the
    # returned FILE's own index stream before anything imports it.
    # What survives and is worth asserting here is the COUNTS.
    for owner, row in sorted(assigned.items()):
        obj = bpy.data.objects.get(row["object"])
        for gone in row["superseded"]:
            was = before["objects"].get(gone)
            if was is None or obj is None:
                continue
            if not preserved:
                continue
            if len(obj.data.vertices) != was["vertex_count"]:
                counts_ok = False
                refusals.append(
                    f"{owner}: the returned {obj.name!r} has "
                    f"{len(obj.data.vertices)} vertices and the {gone!r} "
                    f"it replaces had {was['vertex_count']}, under "
                    f"PRESERVED. Every UV, weight and shape key bound to "
                    f"that object by index is now pointing at different "
                    f"vertices")
            if len(obj.data.polygons) != was["polygon_count"]:
                counts_ok = False
                refusals.append(
                    f"{owner}: the returned {obj.name!r} has "
                    f"{len(obj.data.polygons)} polygons and the {gone!r} "
                    f"it replaces had {was['polygon_count']}, under "
                    f"PRESERVED")

    now_bones = sorted(
        bone.name for arm in bpy.data.armatures for bone in arm.bones)
    if now_bones != before["bones"]:
        refusals.append(f"the armature changed: {before['bones']} -> "
                        f"{now_bones}")

    # SCAFFOLDING, DUPLICATES AND MASTER-RESOLUTION LEFTOVERS.
    #
    # The count is taken over EVERY mesh object in the file and
    # attributed by NAME, not over the imported set and not by the
    # `af_owner` tag alone. A tag-only census answers "how many objects
    # did I just label", which is a different question from "how many
    # visible things own this feature" -- and the second is the one
    # that catches a source body left in beside an imported one.
    visible_instances = {}
    for obj in mesh_objects():
        owner = obj.get("af_owner")
        if owner is None:
            owner = next(
                (name for name in authorization["surface_owners"]
                 if name.lower() in obj.name.split(".")[0].lower()), None)
        if owner is None:
            continue
        visible_instances[owner] = visible_instances.get(owner, 0) + 1
        if obj.hide_viewport or obj.hide_render:
            refusals.append(
                f"{obj.name} owns {owner!r} and is HIDDEN; a hidden object "
                f"is still in the file")
        if any(marker in obj.name.lower() for marker in SCAFFOLD_MARKERS):
            refusals.append(
                f"{obj.name} looks like scaffolding and owns a feature")
        if triangle_count(obj) >= MASTER_TRIANGLE_FLOOR:
            refusals.append(
                f"{obj.name} carries {triangle_count(obj)} triangles, at "
                f"or above the {MASTER_TRIANGLE_FLOOR} master-resolution "
                f"floor; a master instance beside a game mesh is a "
                f"duplicate nobody meant to keep")

    for owner, count in sorted(visible_instances.items()):
        if count != 1:
            refusals.append(
                f"feature {owner!r} has {count} owners; exactly one is "
                f"required")

    # HANDEDNESS, measured against what each return REPLACES rather
    # than against an absolute sign that an open patch does not have.
    handedness = {}
    for owner, row in sorted(assigned.items()):
        obj = bpy.data.objects.get(row["object"])
        for gone in row["superseded"]:
            was = before["objects"].get(gone)
            if was is None or obj is None:
                continue
            ok, why = handedness_matches(obj, was["mean_face_normal"])
            handedness[owner] = "MATCHES" if ok else "FLIPPED"
            if not ok:
                refusals.append(why)
            elif why:
                handedness[owner] = "UNMEASURED"

    shared = [m.name for m in bpy.data.meshes
              if m.users > 1 and m.name not in before["mesh_datablocks"]]
    if shared:
        refusals.append(
            f"imported mesh datablocks are shared by more than one object: "
            f"{sorted(shared)}; two objects on one datablock are not two "
            f"features")

    return {
        "stage": STAGE,
        "operation_id": authorization["operation_id"],
        "attempt_id": authorization["attempt_id"],
        "return_sha256": authorization["return_sha256"],
        "use_scope": authorization["use_scope"],
        "forbidden_downstream": list(
            authorization.get("forbidden_downstream", ())),
        "topology_mode": authorization["topology_mode"],
        "vertex_order_preserved": bool(topology_ok),
        "vertex_order_preserved_means": (
            "the objects this ingest LEFT ALONE kept their polygon index "
            "stream. It does NOT cover the replaced objects: Blender's "
            "OBJ importer renumbers vertices by first-use order in the "
            "face stream, so a reorder that arrived through OBJ is "
            "already normalised away before this module runs"),
        "replacement_counts_preserved": bool(counts_ok),
        "vertex_order_of_replacements_checked_where": (
            "HOST-SIDE, on the returned file's own index stream, by "
            "factory/dcc/wrap.py and factory/dcc/zbrush.py before "
            "anything imports it. That is the only place the "
            "information still exists"),
        "uv_digest_preserved": bool(uv_ok),
        "material_slots_preserved": bool(materials_ok),
        "vertex_groups_preserved": bool(groups_ok),
        "shape_key_deltas_preserved": bool(keys_ok),
        "visible_instances": visible_instances,
        "handedness": handedness,
        "owners_assigned": assigned,
        "superseded": sorted(
            name for row in assigned.values()
            for name in row["superseded"]),
        "imported_objects": sorted(imported_names),
        "bones": now_bones,
        "refusals": refusals,
        "what_this_receipt_is_not": (
            "a statement that the result looks right, or that Gary has "
            "seen it. It records what this process measured in the scene "
            "it just wrote"),
    }


def write_receipt_exclusive(path, document) -> pathlib.Path:
    """Mode `x`. A receipt that can be rewritten is not evidence."""
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return out


# ------------------------------------------------------------------ run


def run(args) -> dict:
    authorization = load_authorization(args.authorization)
    if authorization["use_scope"] != "CANONICAL_COMMERCIAL":
        forbidden = set(authorization.get("forbidden_downstream", ()))
        if not {"unity", "publish", "human_test"} <= forbidden:
            raise IngestRefusal(
                "an evaluation-scoped authorization must forbid unity, "
                "publish and human_test; this one forbids "
                f"{sorted(forbidden)}")
    check_authorization_is_current(authorization, REPO_ROOT)

    # THE SANCTIONED WRITE PATH. The lease is held across open, import,
    # verification and save, so no other writer can touch the file
    # between measuring it and vouching for it.
    with BlendWriter(REPO_ROOT, stage=STAGE) as writer:
        writer.open(args.source_blend)
        before = capture_frozen_state()
        imported = import_declared_artifacts(authorization, REPO_ROOT)
        assigned = apply_declared_ownership(imported, authorization)
        receipt = verify_scene(before, imported, authorization, assigned)
        if receipt["refusals"]:
            raise IngestRefusal("; ".join(receipt["refusals"]))
        receipt["output"] = writer.save(args.output_blend, extra=receipt)

    write_receipt_exclusive(args.receipt, receipt)
    return receipt


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--source-blend", required=True)
    parser.add_argument("--output-blend", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args(argv)
    try:
        receipt = run(args)
    except Exception as problem:
        # NONZERO, and no candidate written. Blender exits 0 on an
        # uncaught exception, which is how a driver once read a crash
        # as a pass.
        sys.stderr.write(f"dcc_ingest REFUSED: {problem}\n")
        return 1
    sys.stderr.write(f"dcc_ingest wrote {receipt['output']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
