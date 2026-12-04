"""RECOVERY PACKAGE for a saved version whose texture files were overwritten on disk.  The original saved file is only READ.  Its three objects are read from it, the
two candidate images are pointed at the RECOVERED texture bytes (already hash-verified copies in candidate/deps/<version>-recovered/), and the result is written as a
NEW file candidate/recovery_<version>/<stem>_RECOVERED_NOT_APPLIED.blend.  The new file is then read back from disk: its geometry and weights must equal the original
file's exactly, and every image it references must resolve to an existing file, the two candidate images to the recovered bytes.  A manifest binds the new file to all
of them (owned + shared).  The session's own candidate objects are renamed for the moment of the write and renamed back; nothing else in the session changes.
ARGS: name=<original file stem, e.g. lord-z-arm-a-v005>  albedo_sha256=<expected>  normal_sha256=<expected>"""
import hashlib
import sys
import numpy as np
if "C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration" not in sys.path:
    sys.path.insert(0, "C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration")
from pathlib import Path as _P
from factory.avatar import candidate_dependencies as CDEP
import importlib
CDEP = importlib.reload(CDEP)
OUT = D / "candidate"
stem = str(ARGS["name"]); version = stem.rsplit("-", 1)[-1]
src_file = OUT / (stem + "_NOT_APPLIED.blend")
rver = version + "-recovered"
vdir = CDEP.version_dir(OUT / "deps", rver).resolve()
dst = OUT / ("recovery_" + version) / (stem + "_RECOVERED_NOT_APPLIED.blend")
assert src_file.is_file() and not dst.exists(), "the original must exist and the recovery file must be new"
src_sha = hashlib.sha256(src_file.read_bytes()).hexdigest()
want = {"albedo": str(ARGS["albedo_sha256"]), "normal": str(ARGS["normal_sha256"])}
rec = {k: vdir / ("arm_a_%s_%s.png" % (k, rver)) for k in want}
for k, p_ in rec.items():
    assert CDEP.sha256_file(p_) == want[k], "recovered %s does not have the expected bytes" % k
NAMES = ("ARM_A_Armature", "ARM_A_Body", "ARM_A_Garments")


def arrays(o):
    me = o.data; b = np.empty(len(me.vertices) * 3, np.float32)
    (me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices).foreach_get("co", b)
    w = sorted((v.index, o.vertex_groups[g.group].name, round(g.weight, 6)) for v in me.vertices for g in v.groups)
    return hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest(), hashlib.sha256(repr(w).encode()).hexdigest(), len(me.vertices)


def load(path):
    with bpy.data.libraries.load(str(path), link=False) as (s_, d_):
        d_.objects = list(NAMES)
    return dict(zip(NAMES, d_.objects))


def drop(objs):
    for o in objs.values():
        d_ = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if d_.users == 0:
            (bpy.data.armatures if isinstance(d_, bpy.types.Armature) else bpy.data.meshes).remove(d_)


before_imgs = set(bpy.data.images)
orig = load(src_file)
orig_arr = {n: arrays(orig[n]) for n in NAMES[1:]}
orig_bones = sorted((b.name, tuple(round(x, 6) for x in b.head_local), tuple(round(x, 6) for x in b.tail_local)) for b in orig["ARM_A_Armature"].data.bones)
repointed = []
for o in (orig["ARM_A_Body"], orig["ARM_A_Garments"]):
    for m in o.data.materials:
        if m and m.use_nodes:
            for n in m.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image:
                    ip = _P(bpy.path.abspath(n.image.filepath)).resolve()
                    if ip.parent == (OUT / "textures").resolve():           # the legacy shared location a later version overwrote
                        kind = "albedo" if "albedo" in ip.name else "normal"
                        old = str(ip)
                        n.image.filepath = str(rec[kind]); n.image.reload()
                        repointed.append({"image": n.image.name, "node": n.name, "material": m.name, "was": old, "now": str(rec[kind])})
assert len({r["now"] for r in repointed}) == 2, "expected the two candidate images: %s" % repointed
live = {n: bpy.data.objects.get(n) for n in NAMES}
try:
    for n, o in live.items():
        if o is not None:
            o.name = n + "__live"
    for n in NAMES:
        orig[n].name = n
    dst.parent.mkdir(parents=True, exist_ok=True)
    bpy.data.libraries.write(str(dst), set(orig.values()), fake_user=True)
finally:
    for n in NAMES:
        orig[n].name = n + "__recovery_tmp"
    for n, o in live.items():
        if o is not None:
            o.name = n
drop(orig)
new_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
# read the NEW file back from disk
for n, o in live.items():
    if o is not None:
        o.name = n + "__live"
try:
    rb = load(dst)
    rb_arr = {n: arrays(rb[n]) for n in NAMES[1:]}
    rb_bones = sorted((b.name, tuple(round(x, 6) for x in b.head_local), tuple(round(x, 6) for x in b.tail_local)) for b in rb["ARM_A_Armature"].data.bones)
    for n in NAMES:
        rb[n].name = n + "__recovery_tmp"
finally:
    for n, o in live.items():
        if o is not None:
            o.name = n
drop(rb)
with bpy.data.libraries.load(str(dst), link=False) as (s_, d_):
    d_.images = list(s_.images)
file_images = [{"image": im.name, "source": im.source, "packed": bool(im.packed_file), "path": str(_P(bpy.path.abspath(im.filepath)).resolve()) if im.filepath else None,
                "has_data_when_loaded": bool(im.size[0] > 0 and im.size[1] > 0), "size": list(im.size)} for im in d_.images if im is not None]
for im in [i for i in bpy.data.images if i not in before_imgs]:
    if im.users == 0:
        bpy.data.images.remove(im)
refs = sorted({r["path"] for r in file_images if r["path"] and not r["packed"] and r["source"] == "FILE"})
owned = sorted(r for r in refs if _P(r).parent == vdir)
shared = sorted(r for r in refs if OUT.resolve() not in _P(r).parents)
stray = sorted(set(refs) - set(owned) - set(shared))
manifest = CDEP.bind(dst, rver, OUT / "deps", owned, shared=shared) if not stray else None
rep = {"schema": "lead-arm-candidate-recovery-package/1", "recovers": {"file": src_file.name, "sha256": src_sha, "untouched_after": hashlib.sha256(src_file.read_bytes()).hexdigest() == src_sha},
       "recovery_file": {"path": str(dst), "sha256": new_sha, "bytes": dst.stat().st_size}, "images_repointed": repointed, "images_in_the_recovery_file": file_images,
       "references_outside_the_recovery_folder_or_shared": stray,
       "equals_the_original_file": {n: {"positions": orig_arr[n][0] == rb_arr[n][0], "weights": orig_arr[n][1] == rb_arr[n][1], "vertices": [orig_arr[n][2], rb_arr[n][2]]} for n in NAMES[1:]},
       "bones_equal_the_original_file": orig_bones == rb_bones,
       "recovered_textures": {k: {"path": str(p_), "sha256": CDEP.sha256_file(p_), "expected_sha256": want[k], "referenced_by_the_recovery_file": str(p_) in refs} for k, p_ in rec.items()},
       "every_reference_resolves": all(_P(r).is_file() for r in refs) and all(r["has_data_when_loaded"] for r in file_images if r["path"]),
       "legacy_path_still_referenced": any(_P(r).parent == (OUT / "textures").resolve() for r in refs)}
if manifest is not None:
    rep["unbound_references"] = CDEP.reference_problems(refs, manifest)
    rep["manifest_problems_now"] = CDEP.verify(manifest)
    CDEP.write_once(vdir / "MANIFEST.json", json.dumps(manifest, indent=1).encode())
    rep["dependency_digest"] = manifest["dependency_digest"]
rep["usable_rollback"] = bool(manifest is not None and not stray and rep["every_reference_resolves"] and not rep["legacy_path_still_referenced"] and all(v["referenced_by_the_recovery_file"] for v in rep["recovered_textures"].values())
                              and all(v["positions"] and v["weights"] for v in rep["equals_the_original_file"].values()) and rep["bones_equal_the_original_file"] and rep["recovers"]["untouched_after"]
                              and not rep.get("unbound_references") and not rep.get("manifest_problems_now"))
(dst.parent / "RECOVERY_PACKAGE.json").write_text(json.dumps(rep, indent=1))
