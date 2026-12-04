"""Remove material slots that no face uses -- and prove nothing else moved.

Replay R1 (2026-09-26). Joining the P-8k hands carried the donor body's
material slots onto the candidate: three slots with ZERO faces, two of them
bound to the HISTORICAL 0.2.0 textures. An export would ship those images
and empty sub-materials into Unity. This stage removes only slots no face
references, remaps every face's slot index exactly, and refuses unless the
coordinates, every UV layer, the weights and the per-face MATERIAL NAME are
byte-identical before and after.

    blender -b --python blender_scripts/authoring/hand/prune_material_slots.py -- \
        --subject <blend> --out <dir> [--mesh Beeruz_Body]

Writes <out>/candidate.blend and <out>/candidate.json (whose output.sha256 is
what `LB_CANDIDATE_MASTER` verifies).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digests(obj):
    me = obj.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    out = {"coordinates": hashlib.sha256(co.tobytes()).hexdigest(), "uv_layers": {}}
    for layer in me.uv_layers:
        uv = np.empty(len(me.loops) * 2, dtype=np.float32)
        layer.data.foreach_get("uv", uv)
        out["uv_layers"][layer.name] = hashlib.sha256(uv.tobytes()).hexdigest()
    h = hashlib.sha256()
    for v in me.vertices:
        for g in v.groups:
            h.update(np.array([v.index, g.group], dtype=np.int64).tobytes())
            h.update(np.array([g.weight], dtype=np.float32).tobytes())
    out["weights"] = h.hexdigest()
    names = [(me.materials[p.material_index].name if me.materials[p.material_index] else "")
             for p in me.polygons]
    out["face_material_names"] = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()
    return out


def mechanics_digest(objects):
    """Hash all meshes and rig mechanics, not just the mesh whose slots change.

    Material-slot indexes intentionally become per-face material names: pruning
    unused slots may renumber them. Shader wiring and image paths are handled by
    the pixel checks below, outside this mechanics fingerprint.
    """
    def matrix(value):
        return [list(row) for row in value]

    def animation(ob):
        ad = getattr(ob, "animation_data", None)
        if not ad:
            return None
        # Cleanup never authors animation. Refuse an animated input instead of
        # claiming a snapshot of one frame preserves its full action/driver graph.
        if ad.action or list(getattr(ad, "nla_tracks", [])) or list(getattr(ad, "drivers", [])):
            return {"animated": True, "action": getattr(ad.action, "name", None)}
        return None

    def constraints(items):
        result = []
        for con in items:
            values = {}
            for prop in con.bl_rna.properties:
                if prop.identifier == 'rna_type':
                    continue
                value = getattr(con, prop.identifier)
                if prop.type == 'POINTER':
                    value = getattr(value, 'name', None)
                elif prop.type == 'COLLECTION':
                    raise ValueError('Constraint collections need an explicit preservation adapter')
                elif getattr(prop, 'is_array', False):
                    value = list(value)
                values[prop.identifier] = value
            result.append(values)
        return result

    records = []
    for ob in sorted(objects, key=lambda o: o.name):
        if ob.type not in {'MESH', 'ARMATURE'}:
            continue
        row = {'name': ob.name, 'type': ob.type, 'world': matrix(ob.matrix_world),
               'parent': getattr(ob.parent, 'name', None), 'animation': animation(ob)}
        if ob.type == 'MESH':
            me = ob.data
            row.update(coordinates=[list(v.co) for v in me.vertices],
                       faces=[list(p.vertices) for p in me.polygons],
                       face_materials=[getattr(me.materials[p.material_index], 'name', None)
                                       if len(me.materials) else None for p in me.polygons],
                       uv={l.name: [list(p.uv) for p in l.data] for l in me.uv_layers},
                       groups=[(g.index, g.name) for g in ob.vertex_groups],
                       weights=[[(g.group, g.weight) for g in v.groups] for v in me.vertices])
            row['modifiers'] = []
            for mod in ob.modifiers:
                if mod.type != 'ARMATURE':
                    raise ValueError('Non-armature modifier needs an explicit preservation adapter: '+mod.type)
                row['modifiers'].append({'name': mod.name, 'type': mod.type,
                    'object': getattr(mod.object, 'name', None), 'vertex_group': mod.vertex_group,
                    'use_vertex_groups': mod.use_vertex_groups, 'use_bone_envelopes': mod.use_bone_envelopes,
                    'preserve_volume': mod.use_deform_preserve_volume,
                    'show_viewport': mod.show_viewport, 'show_render': mod.show_render})
            keys = me.shape_keys
            row['shape_keys'] = None if not keys else {
                'relative': keys.use_relative, 'eval_time': keys.eval_time, 'animation': animation(keys),
                'blocks': [{'name': k.name, 'value': k.value, 'mute': k.mute,
                            'relative_key': getattr(k.relative_key, 'name', None),
                            'coordinates': [list(p.co) for p in k.data]} for k in keys.key_blocks]}
        else:
            row['pose_position'] = ob.data.pose_position
            row['bones'] = [{'name': b.name, 'parent': getattr(b.parent, 'name', None),
                'rest': matrix(b.matrix_local), 'head': list(b.head_local), 'tail': list(b.tail_local),
                'deform': b.use_deform} for b in ob.data.bones]
            row['pose'] = [{'name': p.name, 'basis': matrix(p.matrix_basis),
                           'rotation_mode': p.rotation_mode, 'constraints': constraints(p.constraints)}
                          for p in ob.pose.bones]
        records.append(row)
    encoded = json.dumps(records, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    import bpy
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
    subject, out = Path(a["subject"]).resolve(), Path(a["out"]).resolve()
    if (out / 'candidate.blend').exists() or (out / 'candidate.json').exists():
        raise FileExistsError('Export preparation needs a fresh output directory')
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    mechanics_before = mechanics_digest(bpy.data.objects)
    for data in list(bpy.data.objects) + list(bpy.data.shape_keys):
        ad = data.animation_data
        if ad and (ad.action or ad.nla_tracks or ad.drivers):
            raise ValueError('Export preparation requires a neutral, unanimated candidate')
    obj = bpy.data.objects[a.get("mesh", "Beeruz_Body")]
    me = obj.data
    before = digests(obj)
    used = {p.material_index for p in me.polygons}
    slots = [(i, (m.name if m else None)) for i, m in enumerate(me.materials)]
    removed = [{"slot": i, "material": n} for i, n in slots if i not in used]
    # remap: keep used slots in order
    keep = [i for i, _n in slots if i in used]
    remap = {old: new for new, old in enumerate(keep)}
    idx = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", idx)
    kept_mats = [me.materials[i] for i in keep]
    me.materials.clear()
    for m in kept_mats:
        me.materials.append(m)
    # materials.clear() resets every face to slot 0 (a recorded trap): set them back
    me.polygons.foreach_set("material_index", np.array([remap[int(i)] for i in idx], dtype=np.int32))
    me.update()
    after = digests(obj)
    refusals = [k for k in before if before[k] != after[k]]

    # EXTERNALISE PACKED IMAGES the kept materials use. The FBX exporter's
    # COPY path mode writes only images that live in files, so the packed P-8k
    # hand atlas never reached the Unity sidecar (Replay R1 export 194237Z:
    # hands untextured). Each packed image's exact bytes are written beside
    # the candidate and the image is pointed at that file; the bytes are
    # compared, so no pixel changes.
    externalised = []
    used_images = set()
    for m in me.materials:
        if m and m.use_nodes:
            for n in m.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image is not None:
                    used_images.add(n.image)
    tex_dir = out / "textures"
    # SPLIT A PACKED METALLIC-ROUGHNESS MAP INTO THE TWO MAPS FBX CAN CARRY. The
    # P-8k hands read metallic (B) and roughness (G) from ONE image through a
    # Separate Color node, which the FBX exporter drops: Unity got the hands
    # with no metallic or roughness (export 194324Z). Each channel is written
    # losslessly as its own image and wired straight into the same input --
    # the body material's own arrangement -- and verified pixel for pixel.
    # bpy structs are compared with ==: every access builds a NEW Python wrapper,
    # so `is` between two nodes or sockets is always False
    split = []
    for m in me.materials:
        if not (m and m.use_nodes):
            continue
        nt = m.node_tree
        for sep in [n for n in nt.nodes if n.type == "SEPARATE_COLOR"]:
            src = next((l.from_node for l in nt.links if l.to_node == sep
                        and l.from_node.type == "TEX_IMAGE"), None)
            if src is None or src.image is None:
                continue
            w, h = src.image.size
            px = np.empty(w * h * 4, dtype=np.float32)
            src.image.pixels.foreach_get(px)
            px = px.reshape(-1, 4)
            outs = {}
            for l in list(nt.links):
                if l.from_node == sep and l.to_socket.name in ("Metallic", "Roughness"):
                    outs[l.to_socket.name] = ({"Red": 0, "Green": 1, "Blue": 2}[l.from_socket.name],
                                              l.to_socket)
            for socket_name, (ch, to_socket) in sorted(outs.items()):
                name = "%s_%s" % (src.image.name, socket_name.lower())
                img = bpy.data.images.new(name, w, h, alpha=False, float_buffer=False)
                img.colorspace_settings.name = "Non-Color"
                gray = np.repeat(px[:, ch:ch + 1], 3, axis=1)
                img.pixels.foreach_set(np.hstack([gray, np.ones((len(gray), 1), np.float32)]).ravel())
                tex_dir.mkdir(parents=True, exist_ok=True)
                path = tex_dir / (name + ".png")
                img.filepath_raw = str(path)
                img.file_format = "PNG"
                img.save()
                node = nt.nodes.new("ShaderNodeTexImage")
                node.image = img
                for l in list(nt.links):
                    if l.to_socket == to_socket:
                        nt.links.remove(l)
                nt.links.new(node.outputs["Color"], to_socket)
                back = np.empty(w * h * 4, dtype=np.float32)
                bpy.data.images.load(str(path), check_existing=False).pixels.foreach_get(back)
                back = back.reshape(-1, 4)
                worst = float(np.abs(back[:, 0] - px[:, ch]).max())
                split.append({"material": m.name, "from": src.image.name, "channel": "RGB"[ch],
                              "to": socket_name, "file": path.as_posix(), "sha256": _sha(path),
                              "max_channel_error": worst})
                if worst > 1.0 / 255.0 + 1e-6:
                    refusals.append("%s %s channel changed by %.5f" % (m.name, socket_name, worst))
            nt.nodes.remove(sep)
            used_images.discard(src.image)
            if src.image.users <= 1:
                nt.nodes.remove(src)
    for im in sorted(used_images, key=lambda i: i.name):
        if not im.packed_file:
            continue
        data = bytes(im.packed_file.data)
        ext = {"PNG": ".png", "JPEG": ".jpg", "TARGA": ".tga"}.get(im.file_format, ".png")
        # the image's own name: the FBX exporter names sidecar files by it
        path = tex_dir / (im.name + ext)
        tex_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        im.filepath = str(path)
        im.unpack(method="USE_ORIGINAL")
        same = hashlib.sha256(path.read_bytes()).hexdigest() == hashlib.sha256(data).hexdigest()
        externalised.append({"image": im.name, "file": path.as_posix(), "sha256": _sha(path),
                             "bytes_identical_to_packed": same})
        if not same:
            refusals.append("the externalised %s differs from its packed bytes" % im.name)
    mechanics_after = mechanics_digest(bpy.data.objects)
    if mechanics_before != mechanics_after:
        refusals.append('all-mesh/rig mechanics fingerprint')
    report = {"schema": "af-prune-material-slots/1",
              "arm_mechanics_preservation": {"before": mechanics_before, "after": mechanics_after},
              "subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
              "removed_slots": removed, "kept": [slots[i][1] for i in keep],
              "externalised_images": externalised,
              "split_metallic_roughness": split,
              "unchanged": {k: before[k] == after[k] for k in before}, "digests_before": before,
              "refusals": ["%s changed" % k for k in refusals]}
    if not refusals:
        blend = out / "candidate.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
        bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
        reloaded = mechanics_digest(bpy.data.objects)
        report['arm_mechanics_preservation']['reloaded'] = reloaded
        if reloaded != mechanics_before:
            report['refusals'].append('saved candidate changed all-mesh/rig mechanics')
            (out / 'candidate.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
            return 1
        # the report IS the stage report: candidate.json beside candidate.blend,
        # whose output.sha256 is what LB_CANDIDATE_MASTER verifies
        from blender_scripts.authoring import stage_report
        stage_report.write_stage_report(blend, stage="hand prune_material_slots", extra=report)
    else:
        (out / "candidate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"removed": removed, "refusals": report["refusals"]}))
    return 1 if refusals else 0


if __name__ == "__main__":
    raise SystemExit(main())
