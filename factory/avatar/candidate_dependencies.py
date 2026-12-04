"""Version-specific dependencies of a saved candidate file (textures and any other file the candidate reads at display time).

Why this exists: on 2026-11-17 a candidate's texture copies were written under the same file names as the previous version's, so the earlier version's saved file kept its
bytes and still changed its appearance.  A file hash alone does not identify what a candidate looks like; the files it reads are part of its identity.

Rules enforced here (callers must not re-implement them):
  * a dependency lives under ``<root>/<version>/`` and is written ONCE: a second write with different bytes is refused, never performed;
  * a manifest binds the candidate file's sha256 to every dependency's path, size and sha256, and carries one digest over all of them;
  * two versions may not name the same dependency file (a later version could then change an earlier one);
  * evidence (captures, reviews, read-backs) carries the digest it was made against, and stops counting the moment the candidate file or any dependency no longer matches.

Two kinds of dependency (added 2026-11-18; a manifest entry with no "kind" is "owned", so older manifests read and verify exactly as before):
  * owned   the candidate's own file, inside ``<root>/<version>/``, written once by this version;
  * shared  an explicit IMMUTABLE SHARED binding: a file outside the version's folder that the candidate reads but does not own (a parent's garment texture).  It is
            recorded with path, size and sha256, is part of the digest, is verified live like any other entry, and is never written by the candidate.
A file the saved candidate reads that is in neither list is UNBOUND (`reference_problems`): its bytes can change without any record noticing.

Where this is enforced: `factory.qa.approval_readiness.status` REQUIRES the inventory of every subject whose saved file can read external files
(`external_reference_capability`), on every readiness read (so on every approval request, which all go through it).  A save step writes it with `write_inventory`.
A candidate that reads nothing outside itself shows that affirmatively: a zero-dependency manifest plus a bound read-back listing zero external references.

Nothing here deletes or overwrites.  Pure standard library; usable inside an application's Python as well as in the factory."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

SCHEMA = "af-candidate-dependencies/1"
OWNED, SHARED = "owned", "shared"
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class DependencyRefused(Exception):
    """a write or a binding that would let one version change another"""


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def version_dir(root, version: str) -> Path:
    if not _VERSION.match(str(version)):
        raise DependencyRefused("version %r is not a plain version label" % (version,))
    return Path(root) / str(version)


def versioned_path(root, version: str, name: str) -> Path:
    name = str(name)
    if not name or Path(name).name != name:
        raise DependencyRefused("dependency name %r must be a bare file name" % (name,))
    return version_dir(root, version) / name


def write_once(path, data: bytes) -> dict:
    """write `data` to `path` unless a file is already there.  The same bytes already present is a no-op; different bytes present is refused (nothing is written)."""
    path = Path(path)
    new = hashlib.sha256(data).hexdigest()
    if path.exists():
        old = sha256_file(path)
        if old != new:
            raise DependencyRefused("%s already holds other bytes (%s); a dependency is written once per version, never replaced" % (path, old[:12]))
        return {"path": str(path), "sha256": old, "bytes": path.stat().st_size, "written": False}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:                                       # exclusive: a race cannot replace a file either
        f.write(data)
    return {"path": str(path), "sha256": new, "bytes": len(data), "written": True}


def kind_of(entry) -> str:
    """an entry with no "kind" is the candidate's own file (every manifest written before shared bindings existed)"""
    return str(entry.get("kind", OWNED)) if isinstance(entry, dict) else ""


def _key(path) -> str:
    """one spelling per file, for comparing a reference with a bound path (the file need not exist)"""
    return os.path.normcase(str(Path(str(path)).resolve()))


def digest(entries) -> str:
    """one value over the candidate's dependencies: names and content, independent of order and of where the folder sits.  A shared binding has no folder of its own, so it
    enters under its full path and its kind (an owned file and a shared file can never stand in for each other); owned-only manifests keep the digest they always had."""
    rows = sorted(("shared:" + str(e["path"]), str(e["sha256"])) if kind_of(e) == SHARED else (str(e["name"]), str(e["sha256"])) for e in entries)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def bind(candidate_file, version: str, root, dependencies, shared=()) -> dict:
    """manifest for one saved candidate.  `dependencies`: paths of the files it reads and OWNS; every one must sit inside this version's own folder under `root`.
    `shared`: paths of files it reads but does not own (explicit immutable shared bindings); each must exist and sit OUTSIDE this version's own folder.  Nothing is written."""
    vdir = version_dir(root, version).resolve()
    entries = []
    for p in dependencies:
        p = Path(p).resolve()
        if p.parent != vdir:
            raise DependencyRefused("%s is not inside this version's own folder %s" % (p, vdir))
        if not p.is_file():
            raise DependencyRefused("dependency %s is missing" % p)
        entries.append({"name": p.name, "path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size})
    if len({e["name"] for e in entries}) != len(entries):
        raise DependencyRefused("a dependency is named twice")
    seen = set()
    for p in shared:
        p = Path(p).resolve()
        if p.parent == vdir or vdir in p.parents:
            raise DependencyRefused("%s is inside this version's own folder %s: it is the candidate's own file, not a shared binding" % (p, vdir))
        if not p.is_file():
            raise DependencyRefused("shared dependency %s is missing" % p)
        if _key(p) in seen:
            raise DependencyRefused("shared dependency %s is bound twice" % p)
        seen.add(_key(p))
        entries.append({"name": p.name, "path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size, "kind": SHARED})
    cf = Path(candidate_file)
    return {"schema": SCHEMA, "version": str(version), "candidate_file": str(cf), "candidate_sha256": sha256_file(cf), "candidate_bytes": cf.stat().st_size,
            "dependencies": sorted(entries, key=lambda e: (kind_of(e), e["name"], e["path"])), "dependency_digest": digest(entries)}


def verify(manifest: dict) -> list:
    """problems with the LIVE files against a manifest ([] = the candidate still is what the manifest says).  The record is never trusted on its own."""
    out = []
    if manifest.get("schema") != SCHEMA:
        return ["manifest schema is %r, not %s" % (manifest.get("schema"), SCHEMA)]
    cf = Path(manifest.get("candidate_file", ""))
    if not cf.is_file():
        out.append("candidate file %s is missing" % cf)
    elif sha256_file(cf) != manifest.get("candidate_sha256"):
        out.append("candidate file %s no longer matches its bound sha256" % cf)
    for e in manifest.get("dependencies", []):
        p = Path(e.get("path", ""))
        if kind_of(e) not in (OWNED, SHARED):
            out.append("dependency %s has unknown kind %r" % (p, e.get("kind")))
        if not p.is_file():
            out.append("dependency %s is missing" % p)
        elif sha256_file(p) != e.get("sha256"):
            out.append("dependency %s no longer matches its bound sha256 (the candidate's appearance has changed)" % p)
    try:
        same = digest(manifest.get("dependencies", [])) == manifest.get("dependency_digest")
    except (KeyError, TypeError, AttributeError):
        same = False
    if not same:
        out.append("dependency digest does not match the listed dependencies")
    return out


def versioning_problems(manifest: dict) -> list:
    """INCORRECTLY VERSIONED entries of a manifest ([] = none): an owned file that does not sit in a folder named after the manifest's own version (another version, or a
    common folder, could then change this candidate), and a shared binding that sits inside the version's own folder (that file is the candidate's own)."""
    out, version = [], str(manifest.get("version"))
    own_dirs = {_key(Path(str(e.get("path", ""))).parent) for e in manifest.get("dependencies", []) if kind_of(e) == OWNED and Path(str(e.get("path", ""))).parent.name == version}
    for e in manifest.get("dependencies", []):
        p = Path(str(e.get("path", "")))
        if kind_of(e) == OWNED and p.parent.name != version:
            out.append("incorrectly versioned dependency: %s is bound as the candidate's own but is not inside its version folder %s" % (p, version))
        elif kind_of(e) == SHARED and (p.parent.name == version or _key(p.parent) in own_dirs):
            out.append("incorrectly versioned dependency: %s is bound as shared but sits inside the candidate's own version folder %s" % (p, version))
    return out


def reference_problems(references, manifest: dict) -> list:
    """`references`: the absolute paths of the external files actually READ BACK from the saved candidate file (its image references; packed data is not a reference).
    Returns a problem for every reference the manifest does not bind (UNBOUND dependency: owned or shared, it must be listed) and for every incorrectly versioned entry
    (`versioning_problems`).  [] = everything the saved file reads is bound, and bound in the right place.  Whether the bound bytes still match is `verify`'s question."""
    bound = {_key(e.get("path", "")) for e in manifest.get("dependencies", []) if isinstance(e, dict) and e.get("path")}
    out = []
    for r in references:
        r = str(r)
        if r.startswith("//") or not os.path.isabs(r):                   # "//..." is an application-relative path (Blender), not a location on disk
            out.append("unbound dependency: the saved file reads %r, which is not an absolute path and cannot be matched to a bound file" % r)
        elif _key(r) not in bound:
            out.append("unbound dependency: the saved file reads %s, which the manifest does not bind" % r)
    return sorted(set(out)) + versioning_problems(manifest)


def shared_dependency_problems(manifests) -> list:
    """two versions OWNING one file: whoever writes it next changes both.  An explicit shared binding is not ownership (the candidate never writes it) and is not reported."""
    seen, out = {}, []
    for m in manifests:
        for e in m.get("dependencies", []):
            if kind_of(e) == SHARED:
                continue
            key = str(Path(e["path"]).resolve()).lower()
            if key in seen and seen[key] != m.get("version"):
                out.append("versions %s and %s both read %s" % (seen[key], m.get("version"), e["path"]))
            seen.setdefault(key, m.get("version"))
    return out


# ---- which saved files can read external files at all (2026-11-18: the inventory is REQUIRED for these, it is no longer something an author may choose to declare) ----

DECLARATION = "af-candidate-dependency-declaration/1"
SAVED_REFERENCES = "af-saved-file-references/1"
CARRIES, SELF_CONTAINED_FORMAT, UNESTABLISHED = "YES", "NO", "UNKNOWN"
# scene / model / engine formats: every one of them can name a texture or another file that lives outside it
_CARRIER_SUFFIX = {".blend": "blend", ".blend1": "blend", ".fbx": "fbx", ".glb": "glb", ".gltf": "gltf", ".vrm": "glb", ".obj": "obj", ".mtl": "obj", ".dae": "dae",
                   ".usd": "usd", ".usda": "usd", ".usdc": "usd", ".usdz": "usd", ".unitypackage": "unity", ".prefab": "unity", ".unity": "unity", ".mat": "unity", ".asset": "unity"}
_CARRIER_MAGIC = ((b"BLENDER", "blend"), (b"Kaydara FBX Binary", "fbx"), (b"; FBX", "fbx"), (b"glTF", "glb"))
# plain data: arrays and single images.  They hold values, not references to other files.  The NAME alone never proves it: the first bytes must be that format's.
_DATA_SUFFIX = {".npz": ("npz", (b"PK\x03\x04", b"PK\x05\x06")), ".npy": ("npy", (b"\x93NUMPY",)), ".png": ("png", (b"\x89PNG\r\n\x1a\n",)),
                ".jpg": ("jpeg", (b"\xff\xd8\xff",)), ".jpeg": ("jpeg", (b"\xff\xd8\xff",))}


def external_reference_capability(path) -> tuple:
    """(CARRIES | SELF_CONTAINED_FORMAT | UNESTABLISHED, file type) for one saved file, decided by what the file IS and never by what anyone declared about it.

      CARRIES                 its name OR its first bytes are those of a scene / model / engine format (.blend, .fbx, .glb, .gltf, .vrm, .obj, .dae, .usd*, Unity assets).  Such
                              a file can read textures that live outside it, so it owes a dependency inventory (`inventory`), even when that inventory is empty.
      SELF_CONTAINED_FORMAT   its name AND its first bytes are those of a plain data format (.npz, .npy, .png, .jpg): numbers or one image, no reference to another file.
      UNESTABLISHED           anything else, a missing or unreadable file included.  Not knowing is never read as "has no dependencies"."""
    p = Path(str(path))
    try:
        with open(p, "rb") as f:
            head = f.read(32)
    except OSError:
        return UNESTABLISHED, "unreadable"
    suffix = p.suffix.lower()
    for magic, kind in _CARRIER_MAGIC:
        if head.startswith(magic):
            return CARRIES, kind
    if suffix in _CARRIER_SUFFIX:
        return CARRIES, _CARRIER_SUFFIX[suffix]
    if suffix in _DATA_SUFFIX and head.startswith(_DATA_SUFFIX[suffix][1]):
        return SELF_CONTAINED_FORMAT, _DATA_SUFFIX[suffix][0]
    return UNESTABLISHED, suffix.lstrip(".") or "no file type"


def inventory(candidate_file, version: str, root, references, shared=()) -> dict:
    """THE SAVE-SIDE STEP.  Build the dependency inventory of one saved candidate from its READ-BACK.  Nothing is written (see `write_inventory`).

    `references`: what the save step read back FROM THE SAVED FILE after saving it: one row per image / external file reference, as an absolute path, or as
    [name, path, packed] / {"path", "packed"} (packed data lives inside the file and is not a reference).  `shared`: the references the candidate reads but does not own.
    Every external reference must be either inside this version's own folder `<root>/<version>/` (owned) or named in `shared`; anything else is refused:
      * a path that is not absolute (an application-relative "//..." path cannot be matched to a file);
      * a file in another version's folder or a common folder that `shared` does not name (unbound, or wrongly versioned: another save could change this candidate);
      * a missing file.
    A read-back with NO external reference gives the explicit self-contained form: a manifest with zero dependencies bound to the candidate's bytes, and a read-back record
    bound to the same bytes listing zero external references.  That pair, not a missing declaration, is the evidence that a candidate reads nothing outside itself.

    Returns {"manifest": af-candidate-dependencies/1, "saved_file_references": af-saved-file-references/1, "self_contained": bool}."""
    vdir = version_dir(root, version).resolve()
    shared_keys = {_key(p) for p in shared}
    rows, owned, used_shared = [], [], []
    for r in references:
        if isinstance(r, str):
            name, path, packed = Path(r).name, r, False
        elif isinstance(r, (list, tuple)) and len(r) >= 2 and isinstance(r[1], str):
            name, path, packed = str(r[0]), r[1], len(r) > 2 and r[2] is True
        elif isinstance(r, dict) and isinstance(r.get("path") or r.get("filepath"), str):
            path = r.get("path") or r.get("filepath")
            name, packed = str(r.get("name") or Path(path).name), r.get("packed") is True
        else:
            raise DependencyRefused("a read-back reference cannot be read: %r" % (r,))
        rows.append([name, path, packed])
        if packed:
            continue
        if path.startswith("//") or not os.path.isabs(path):
            raise DependencyRefused("unbound dependency: the saved file reads %r, which is not an absolute path and cannot be matched to a file" % path)
        p = Path(path).resolve()
        if p.parent == vdir:
            owned.append(p)
        elif _key(p) in shared_keys:
            used_shared.append(p)
        elif vdir.parent in p.parents:
            raise DependencyRefused("incorrectly versioned dependency: the saved file reads %s, which is under %s but not in this version's own folder %s" % (p, vdir.parent, vdir))
        else:
            raise DependencyRefused("unbound dependency: the saved file reads %s, which is neither in this version's own folder %s nor named as a shared binding" % (p, vdir))
    unread = sorted(k for k in shared_keys if k not in {_key(p) for p in used_shared})
    if unread:
        raise DependencyRefused("a shared binding is named that the saved file does not read: %s" % ", ".join(unread))
    dedupe = lambda paths: [Path(k) for k in dict.fromkeys(str(p) for p in paths)]  # noqa: E731  -- one image may be read by several datablocks
    manifest = bind(candidate_file, version, root, dedupe(owned), shared=dedupe(used_shared))
    readback = {"schema": SAVED_REFERENCES, "candidate_file": manifest["candidate_file"], "candidate_sha256": manifest["candidate_sha256"], "version": str(version), "images": rows}
    return {"manifest": manifest, "saved_file_references": readback, "self_contained": not manifest["dependencies"]}


def write_inventory(candidate_file, version: str, root, references, shared=()) -> dict:
    """`inventory`, written once beside the candidate's dependencies (`<root>/<version>/MANIFEST.json` and `SAVED-FILE-REFERENCES.json`; the same bytes again is a no-op,
    other bytes already there are refused), plus the declaration a product files at `avatar-projects/<product>/candidate-dependencies/<candidate sha256>.json` so the
    approval-readiness read finds the inventory for these exact bytes.  Returns {"manifest": {path, sha256}, "saved_file_references": {path, sha256}, "declaration": {...},
    "self_contained": bool}.  The declaration is returned, not filed: the product's own records are written by whoever owns them."""
    inv = inventory(candidate_file, version, root, references, shared)
    vdir = version_dir(root, version)
    refs = {}
    for key, name in (("manifest", "MANIFEST.json"), ("saved_file_references", "SAVED-FILE-REFERENCES.json")):
        w = write_once(vdir / name, (json.dumps(inv[key], indent=1) + "\n").encode("utf-8"))
        refs[key] = {"path": str(Path(w["path"]).resolve()), "sha256": w["sha256"]}
    return {**refs, "self_contained": inv["self_contained"],
            "declaration": {"schema": DECLARATION, "candidate_sha256": inv["manifest"]["candidate_sha256"], **refs}}


def evidence_binding(manifest: dict) -> dict:
    """what a capture, review or read-back record must carry to stay tied to this exact candidate and its dependencies"""
    return {"candidate_sha256": manifest["candidate_sha256"], "dependency_digest": manifest["dependency_digest"], "version": manifest["version"]}


def binding_problems(evidence: dict, manifest: dict) -> list:
    """the record half of `evidence_problems`: [] only when the evidence carries a binding to this manifest's candidate file and dependency digest (no live file is read)"""
    b = evidence.get("candidate_binding") if isinstance(evidence, dict) else None
    if not isinstance(b, dict) or not b.get("candidate_sha256") or not b.get("dependency_digest"):
        return ["evidence carries no candidate and dependency binding"]
    out = []
    if b["candidate_sha256"] != manifest.get("candidate_sha256"):
        out.append("evidence was made against another candidate file")
    if b["dependency_digest"] != manifest.get("dependency_digest"):
        out.append("evidence was made against other dependencies")
    return out


def evidence_problems(evidence: dict, manifest: dict) -> list:
    """[] only while the evidence was made against this manifest AND the live files still match it.  Missing binding never defaults to valid."""
    out = binding_problems(evidence, manifest)
    if out == ["evidence carries no candidate and dependency binding"]:
        return out
    return out + ["evidence invalid: " + p for p in verify(manifest)]
