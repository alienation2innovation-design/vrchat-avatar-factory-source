"""AN IMAGE WITH NO FILEPATH IS INVISIBLE TO THE FBX EXPORTER.

WHAT WAS MEASURED. The adopted candidate's hand material,
`LB_Beeruz_Hands`, wires three maps:

    Image Texture      basecolor_corrected           -> Base Color
    Image Texture.001  metallic_roughness_corrected  -> Separate Color
                       Separate Color.Green          -> Roughness
                       Separate Color.Blue           -> Metallic
    Image Texture.002  normal                        -> Normal Map -> Normal

The exported FBX at 0.8.0 references exactly FIVE textures -- the four
frozen body maps and the hand's base colour. Counted in the file's own
bytes: `metallic_roughness` appears 0 times, and every occurrence of
`normal.png` belongs to `beeruz_normal.png`. The `.fbm` sidecar holds
five files for the same reason. So the hand arrives in Unity with base
colour only: no crease detail and a default roughness.

AND THE EXPORT REPORT DID NOT SAY SO. `u0_export.json` records
`textures.all_present_and_identical: true`. That claim is TRUE about
the four frozen body maps and SILENT about all three hand maps -- its
frozen-texture set is the pre-hand Zyvrax four. The hand's base
colour, which IS in the sidecar, is reported the other way round, as
`unexpected_files_in_sidecar` with a warning that the sidecar "carries
files that are not approved textures". The instrument predates the
hand material and scores a set that no longer describes the subject.
Same class as the four instruments in CLAUDE.md that report more than
they measured.

WHY THE NORMAL WAS DROPPED, WHICH IS NOT WHY THE ORM WAS. They are two
different causes and only one of them is fixable without authoring.

  The NORMAL image is PACKED WITH AN EMPTY `filepath`. Blender's FBX
  exporter resolves every texture through `io_utils.path_reference`,
  which derives the written name from `image.filepath`; with no path
  there is no name, so the texture is skipped. The pixels were in the
  .blend the whole time. Nothing about the image is wrong except that
  it has no name to be written under.

  The ORM image is dropped for an unrelated reason: it feeds a
  `Separate Color` node, and the exporter reads materials through
  `node_shader_utils.PrincipledBSDFWrapper`, which follows an image
  into a BSDF socket and does not follow one through a channel split.
  Giving it a filepath would not help. Repacking its channels WOULD --
  Unity's Standard shader wants `_MetallicGlossMap` as R=metallic,
  A=smoothness, and this is glTF ORM with G=roughness, B=metallic, so
  they do not correspond channel for channel either way. That is
  authoring a new texture, which THE RIG-AUTHORITY AMENDMENT does not
  grant, so this stage REPORTS the ORM and does not touch it.

WHAT THIS STAGE CHANGES, AND WHAT IT IS CAREFUL NOT TO. It sets ONE
string on ONE image datablock. Not a vertex, not a polygon, not a
weight, not a bone, not a node, not a link, not a pixel, not a
material. Amendment item 1 forbids "sculpt, topology, scale, material
or wrist changes" and none of those is a datablock's file path. The
appearance this restores is the appearance already approved: without
it the exterior that reaches Unity is a DIFFERENT one, flat where the
Meshy creases were baked.

THE PIXELS ARE PROVED IDENTICAL BEFORE THE PATH IS SET. The candidate
file is `0.3.2-hand-bake/textures/normal.png`, the output of the bake
the packed block came from. This stage loads it, forces the same
colour space, and compares all 16,777,216 channel values against the
packed block. Anything but a maximum absolute delta of exactly 0.0 is
a refusal. A path that points at a different image would silently swap
the hand's surface detail, which is precisely the class of substitution
the hand campaign exists to refuse -- the original thumb was 49.34 mm
BORROWED, and nothing refused it.

NOTHING UNDER AN EXISTING BUILD DIRECTORY IS WRITTEN, AND THE FIRST
VERSION OF THIS STAGE GOT THAT WRONG. `builds/` is immutable, and
`Image.unpack(method='USE_ORIGINAL')` writes the packed bytes out when
the target is missing. The first run assigned an absolute path to
`image.filepath` while the SUBJECT was still the open file; Blender
relativises an assigned path against the open blend, so it became
`//normal.png`, the unpack found nothing there, and it created
`0.6.1-weight-region-repair/normal.png` inside a frozen stage
directory. The file was removed and 0.6.1 verified back to its
recorded sha256 `e8aa5a51...fda7`; the blend itself was never touched,
so the adoption record and the 0.8.0 export provenance both still hold.

TWO THINGS CHANGED AS A RESULT, and the second matters more.

  The blend is SAVED INTO THIS STAGE'S DIRECTORY BEFORE ANY PATH IS
  ASSIGNED, so `//` already means this stage, and the path is written
  through `filepath_raw` so Blender stores what was meant instead of
  re-deriving it. The proved-identical file is copied into this stage's
  own `textures/` directory first, so the unpack can only ever meet a
  file that already exists, and the resolved path is asserted to BE
  that copy.

  The guard now watches THE WHOLE TREE. The first one hashed the one
  source file it had read, found it untouched, and reported
  `source_untouched: true` -- a true statement about the file it was
  aimed at, and no evidence at all about the file that was actually
  written. Every file under the output's parent is inventoried by size
  and mtime before and after, and any creation, modification or removal
  outside this stage's own directory is a refusal. A guard aimed at one
  file cannot see a write to another.

WHAT IT DOES NOT DO. It does not approve anything, it does not claim
the hand's roughness reaches Unity -- it does not -- and it does not
claim the body's separate metallic and roughness maps bind correctly
either. Those are findings for Gary, recorded here and in the stage
report, not corrections this authorisation covers.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction('lord_z_hand_texture_bind')


#: image datablock name -> the file whose pixels must match it exactly.
#: Relative to the repository root. One entry, deliberately: a table
#: is how the next missing map gets bound with the same proof instead
#: of by hand.
BINDINGS = {
    "normal": "builds/_work/lord-z-expedited/0.3.2-hand-bake/"
              "textures/normal.png",
}

#: the material whose maps this stage is accountable for.
HAND_MATERIAL = "LB_Beeruz_Hands"

#: a pixel comparison passes at EXACTLY zero. Not a tolerance -- these
#: are the same bytes decoded twice, and anything else is a different
#: image wearing the right name.
PIXEL_DELTA_MAX = 0.0


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def pixels_of(image):
    buf = np.empty(len(image.pixels), dtype=np.float32)
    image.pixels.foreach_get(buf)
    return buf


def geometry_digest():
    """Every coordinate, polygon, weight, bone and shape key, as one hash.

    Computed before and after so "nothing else changed" is a comparison
    rather than an assurance.
    """
    h = hashlib.sha256()
    for obj in sorted((o for o in bpy.data.objects if o.type == "MESH"),
                      key=lambda o: o.name):
        mesh = obj.data
        h.update(obj.name.encode("utf-8"))
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        h.update(co.tobytes())
        loops = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loops)
        h.update(loops.tobytes())
        h.update(str(len(mesh.polygons)).encode("utf-8"))
        for slot in obj.material_slots:
            h.update((slot.material.name if slot.material
                      else "-").encode("utf-8"))
        for group in obj.vertex_groups:
            h.update(group.name.encode("utf-8"))
        for vert in mesh.vertices:
            for elem in vert.groups:
                h.update(("%d:%d:%.9f" % (vert.index, elem.group,
                                          elem.weight)).encode("utf-8"))
        keys = mesh.shape_keys
        if keys:
            for block in keys.key_blocks:
                h.update(block.name.encode("utf-8"))
                pts = np.empty(len(block.data) * 3, dtype=np.float64)
                block.data.foreach_get("co", pts)
                h.update(pts.tobytes())
    for arm in sorted((o for o in bpy.data.objects if o.type == "ARMATURE"),
                      key=lambda o: o.name):
        for bone in arm.data.bones:
            h.update(bone.name.encode("utf-8"))
            h.update(np.array(bone.matrix_local, dtype=np.float64).tobytes())
    return h.hexdigest()


def material_digest():
    """Node names, node types and every link, for every material."""
    h = hashlib.sha256()
    for mat in sorted(bpy.data.materials, key=lambda m: m.name):
        h.update(mat.name.encode("utf-8"))
        if not mat.use_nodes:
            continue
        for node in sorted(mat.node_tree.nodes, key=lambda n: n.name):
            h.update(("%s|%s" % (node.name, node.type)).encode("utf-8"))
        for link in sorted(mat.node_tree.links,
                           key=lambda k: (k.from_node.name,
                                          k.from_socket.name,
                                          k.to_node.name,
                                          k.to_socket.name)):
            h.update(("%s.%s>%s.%s" % (link.from_node.name,
                                       link.from_socket.name,
                                       link.to_node.name,
                                       link.to_socket.name))
                     .encode("utf-8"))
    return h.hexdigest()


def tree_snapshot(root, skip):
    """Every file under `root`, by size and modification time.

    THE FIRST VERSION OF THIS STAGE GUARDED THE WRONG FILE. It hashed
    the ONE source it read, found it untouched, and reported
    `source_untouched: true` -- while `unpack` had written a brand new
    `normal.png` into the immutable 0.6.1 directory, because at that
    moment the open blend was still the SUBJECT and Blender had
    relativised the assigned path to `//normal.png` against it. A guard
    aimed at one file cannot see a write to another, so this one watches
    the whole tree instead. Same class as the drift measured against
    nothing that reported 0.0.
    """
    skip = Path(skip).resolve()
    out = {}
    for path in Path(root).rglob("*"):
        if not path.is_file():
            continue
        resolved = path.resolve()
        if resolved == skip or skip in resolved.parents:
            continue
        stat = resolved.stat()
        out[str(resolved)] = (stat.st_size, stat.st_mtime_ns)
    return out


def main():
    args = _args()
    subject = Path(args["subject"]).resolve()
    out_dir = Path(args["out"]).resolve()
    if out_dir.exists():
        raise SystemExit(
            "REFUSED: %s already exists and builds are immutable" % out_dir)
    guard_root = out_dir.parent
    before_tree = tree_snapshot(guard_root, out_dir)
    out_dir.mkdir(parents=True)
    tex_dir = out_dir / "textures"
    tex_dir.mkdir()
    blend_out = out_dir / "rigged.blend"

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)

    report = {
        "schema": "af-hand-texture-bind/1",
        "subject": str(subject),
        "subject_sha256": sha256_of(subject),
        "hand_material": HAND_MATERIAL,
        "bindings": {},
        "findings": [],
        "refusals": [],
    }

    before_geometry = geometry_digest()
    before_material = material_digest()
    before_pixels = {img.name: hashlib.sha256(pixels_of(img).tobytes())
                     .hexdigest()
                     for img in bpy.data.images if img.source == "FILE"}

    # --- 1. what the hand material actually wires ---------------------
    mat = bpy.data.materials.get(HAND_MATERIAL)
    if mat is None or not mat.use_nodes:
        raise SystemExit("the subject carries no %s nodes" % HAND_MATERIAL)
    wired = {}
    for node in mat.node_tree.nodes:
        if node.type != "TEX_IMAGE" or node.image is None:
            continue
        dests = sorted("%s.%s" % (lk.to_node.name, lk.to_socket.name)
                       for out in node.outputs for lk in out.links)
        wired[node.image.name] = dests
    report["hand_material_images"] = wired

    # --- 2. bind each declared image, pixels first --------------------
    pending = []
    for image_name, relative in sorted(BINDINGS.items()):
        image = bpy.data.images.get(image_name)
        if image is None:
            report["refusals"].append(
                "the subject carries no image named %r" % image_name)
            continue
        if image_name not in wired:
            report["refusals"].append(
                "%r is not wired into %s, so binding it would ship a "
                "texture nothing reads" % (image_name, HAND_MATERIAL))
            continue

        source = (REPO / relative).resolve()
        if not source.is_file():
            report["refusals"].append("%s does not exist" % relative)
            continue
        source_sha_before = sha256_of(source)

        existing = str(image.filepath or "")
        if existing:
            report["findings"].append(
                "%r already carries the path %r; this stage rebinds only "
                "images with no path" % (image_name, existing))
            report["bindings"][image_name] = {"action": "left alone",
                                              "filepath": existing}
            continue

        # THE PIXELS DECIDE, NOT THE NAME.
        candidate = bpy.data.images.load(str(source))
        candidate.colorspace_settings.name = image.colorspace_settings.name
        want, got = pixels_of(image), pixels_of(candidate)
        row = {
            "candidate": relative,
            "candidate_sha256": source_sha_before,
            "packed_size": list(image.size),
            "candidate_size": list(candidate.size),
            "colorspace": image.colorspace_settings.name,
            "channels_compared": int(want.size),
            "wired_into": wired[image_name],
        }
        if want.size != got.size:
            row["identical"] = False
            row["why"] = "different resolution"
            report["refusals"].append(
                "%s is %s where the packed %r is %s"
                % (relative, list(candidate.size), image_name,
                   list(image.size)))
            report["bindings"][image_name] = row
            bpy.data.images.remove(candidate)
            continue
        delta = float(np.abs(want - got).max())
        row["max_abs_pixel_delta"] = delta
        row["identical"] = delta <= PIXEL_DELTA_MAX
        bpy.data.images.remove(candidate)
        if not row["identical"]:
            report["refusals"].append(
                "%s differs from the packed %r by %s; binding it would "
                "swap the hand's surface detail"
                % (relative, image_name, delta))
            report["bindings"][image_name] = row
            continue

        # A NEW DIRECTORY, SO THE UNPACK CANNOT WRITE INTO builds/.
        local = tex_dir / source.name
        shutil.copyfile(source, local)
        row["copied_to"] = str(local.relative_to(REPO)).replace("\\", "/")
        row["copy_sha256"] = sha256_of(local)
        if row["copy_sha256"] != source_sha_before:
            report["refusals"].append(
                "the copy of %s does not hash to its source" % relative)
            report["bindings"][image_name] = row
            continue

        pending.append((image, source, local, source_sha_before, row))
        report["bindings"][image_name] = row

    # --- 2b. SAVE FIRST, THEN NAME. `//` is relative to the OPEN file,
    # so a path assigned while the subject is still loaded resolves into
    # the SUBJECT's directory -- which is how the first run of this stage
    # unpacked a file into an immutable build. Saving here moves `//` to
    # this stage's own directory before any path is written, and
    # `filepath_raw` is used so Blender stores exactly what is meant
    # rather than re-deriving it.
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

    for image, source, local, source_sha_before, row in pending:
        want_raw = "//textures/%s" % local.name
        image.filepath_raw = want_raw
        # UNPACK REWRITES THE PATH, so it is used for one thing only:
        # dropping the packed block. `USE_LOCAL` is the method whose
        # convention is `//textures/<name>`, which is where the proved
        # copy already sits, so it reads that file rather than writing
        # one. Whatever it then leaves in `filepath` is overwritten
        # below and the result is asserted, because the first version
        # of this stage trusted an assigned path and Blender had
        # quietly re-derived it. `USE_ORIGINAL` is wrong here: it
        # follows the PackedFile's own stored name, which for this
        # image is bare `normal.png`.
        image.unpack(method="USE_LOCAL")
        stray = out_dir / local.name
        if stray.is_file() and stray.resolve() != local.resolve():
            stray.unlink()
            row["removed_stray_unpack"] = str(stray)
        image.filepath_raw = want_raw
        resolved = Path(bpy.path.abspath(image.filepath)).resolve()
        row["action"] = "bound"
        row["filepath"] = str(image.filepath)
        row["resolves_to"] = str(resolved)
        row["resolves_inside_this_stage"] = (resolved == local.resolve())
        row["still_packed"] = bool(image.packed_file)
        row["source_sha256_after"] = sha256_of(source)
        row["source_untouched"] = (row["source_sha256_after"]
                                   == source_sha_before)
        if not row["resolves_inside_this_stage"]:
            report["refusals"].append(
                "%r resolves to %s, which is not this stage's own copy"
                % (image.name, resolved))
        if not row["source_untouched"]:
            report["refusals"].append(
                "%s was modified by the unpack; builds/ is immutable"
                % row["candidate"])

    # --- 3. what is still not reaching Unity, reported not fixed ------
    for image_name, dests in sorted(wired.items()):
        image = bpy.data.images.get(image_name)
        through_split = any(d.startswith("Separate Color.") for d in dests)
        if through_split:
            report["findings"].append(
                "%r feeds %s and will NOT be exported: the FBX material "
                "writer follows an image into a BSDF socket, not through "
                "a channel split. Its channels are glTF ORM (G=roughness, "
                "B=metallic) and Unity Standard wants R=metallic, "
                "A=smoothness, so they do not correspond either. "
                "Repacking is authoring a new texture and is NOT done "
                "here." % (image_name, dests))
        elif image is not None and not str(image.filepath or ""):
            report["findings"].append(
                "%r still carries no filepath and will not be exported"
                % image_name)

    # --- 4. nothing else moved ----------------------------------------
    after_pixels = {img.name: hashlib.sha256(pixels_of(img).tobytes())
                    .hexdigest()
                    for img in bpy.data.images if img.source == "FILE"}
    changed_pixels = sorted(
        k for k in set(before_pixels) | set(after_pixels)
        if before_pixels.get(k) != after_pixels.get(k))
    after_geometry = geometry_digest()
    after_material = material_digest()
    report["unchanged"] = {
        "geometry_digest": after_geometry,
        "geometry_identical": after_geometry == before_geometry,
        "material_digest": after_material,
        "material_identical": after_material == before_material,
        "images_with_changed_pixels": changed_pixels,
        "is": "a path is a name, not a surface; anything else here is a "
              "sculpt or a material change and raises",
    }
    if after_geometry != before_geometry:
        report["refusals"].append(
            "the geometry digest changed; this stage may not move a vertex, "
            "a weight, a bone or a shape key")
    if after_material != before_material:
        report["refusals"].append(
            "the material digest changed; this stage may not add, remove "
            "or rewire a node")
    if changed_pixels:
        report["refusals"].append(
            "these images' pixels changed: %s" % changed_pixels)

    # --- 5. nothing outside this stage's own directory was written ----
    after_tree = tree_snapshot(guard_root, out_dir)
    added = sorted(set(after_tree) - set(before_tree))
    modified = sorted(k for k in set(after_tree) & set(before_tree)
                      if after_tree[k] != before_tree[k])
    removed = sorted(set(before_tree) - set(after_tree))
    report["immutability"] = {
        "guard_root": str(guard_root),
        "files_watched": len(before_tree),
        "added": added,
        "modified": modified,
        "removed": removed,
        "is": "builds are immutable; this stage may write only inside "
              "its own new output directory",
    }
    for label, paths in (("created", added), ("modified", modified),
                         ("removed", removed)):
        if paths:
            report["refusals"].append(
                "this stage %s %d file(s) outside its own directory, "
                "and builds are immutable: %s" % (label, len(paths), paths))

    report["approves"] = ("NOTHING. It binds a name to pixels it proved "
                          "identical; whether the exported hand looks "
                          "right is measured by the export and judged by "
                          "Gary.")

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage="lord_z_hand_texture_bind",
        extra={"schema": report["schema"],
               "subject": report["subject"],
               "subject_sha256": report["subject_sha256"],
               "bindings": report["bindings"],
               "unchanged": report["unchanged"]}))

    (out_dir / "hand_texture_bind.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in
                      ("bindings", "findings", "unchanged", "immutability",
                       "refusals")},
                     indent=2, sort_keys=True, default=float))
    if report["refusals"]:
        raise SystemExit("REFUSED: %s" % "; ".join(report["refusals"]))
    print("<<<HAND_TEXTURE_BIND_OK>>>")


if __name__ == "__main__":
    main()
