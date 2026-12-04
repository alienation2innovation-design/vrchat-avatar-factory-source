"""Bind the AF Review to the EXACT assembled face prefab: write its identity json and positively verify the prefab's own descriptor.

    python -m tools.af.unity_review.face_identity manifests/lord-z-arm-v4-face.json [--project <unity project>] [--check]

The review's identity rows re-hash blend / factory FBX / imported FBX / prefab from disk and show MATCH or MISMATCH. For the face lineage those
paths must be THIS manifest's (never the lord-z-arm-v4 defaults). Identity hashes alone say "these bytes", not "these bytes carry a speaking
face", so this also PREFLIGHTS (a text scan, not resolved-binding proof) the prefab's serialized VRCAvatarDescriptor and refuses a prefab that does not carry what the manifest declares:
lip sync mode VisemeBlendShape with the declared renderer and 15 shape names, Eye Look enabled with both eye bones, the eyelid mapping, and an
FX layer that points at the face controller (by the asset's GUID). It exits non-zero and writes nothing otherwise.

Output: <project>/Assets/AFReview/Data/identity-face.json, and the exact launch arguments for the review editor. It does not start Unity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from factory.avatar import facial  # noqa: E402
from tools.af.unity_review.paths import PROJECT, REPO  # noqa: E402

SDK_LIP_SYNC_VISEME_BLEND_SHAPE = 3      # VRC_AvatarDescriptor.LipSyncStyle: Default 0, JawFlapBone 1, JawFlapBlendShape 2, VisemeBlendShape 3, VisemeParameterOnly 4


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _scalar(text: str, key: str):
    m = re.search(r"^\s*%s: (.*)$" % re.escape(key), text, re.M)
    return m.group(1).strip() if m else None


def _list_items(text: str, key: str) -> list[str]:
    """The `- item` lines under a serialized YAML sequence `key:` (an empty `key: []` is an empty list)."""
    m = re.search(r"^(\s*)%s:(?: \[\])?\s*$" % re.escape(key), text, re.M)
    if not m:
        return []
    out = []
    for line in text[m.end():].splitlines()[1:] if False else text[m.end():].lstrip("\r\n").splitlines():
        item = re.match(r"^\s*- (.*)$", line)
        if not item:
            break
        out.append(item.group(1).strip())
    return out


def decode_int_array(hex_text: str) -> list[int]:
    """Unity serializes a primitive int array (eyelidsBlendshapes) as packed little-endian int32 hex, e.g. `2e0000002f00000030000000` = [46, 47, 48].

    Malformed text (non-hex, a length that is not a whole number of int32s) raises ValueError; a negative element is returned as negative
    so the caller can reject it.
    """
    text = (hex_text or "").strip()
    if len(text) % 8 or not re.fullmatch(r"[0-9a-fA-F]*", text):
        raise ValueError("not a packed int32 array: %r" % hex_text)
    values = []
    for i in range(0, len(text), 8):
        v = int.from_bytes(bytes.fromhex(text[i:i + 8]), "little", signed=True)
        values.append(v)
    return values


FX_LAYER_TYPE = 5      # measured in a serialized lord-z.prefab: base layers are types 0,2,3,4,5 and the FX controller sat on 5


def _docs(text: str) -> dict:
    """{fileID: (classID, body)} for every YAML document of a serialized Unity asset (`--- !u!<class> &<fileID>`)."""
    out, heads = {}, list(re.finditer(r"^--- !u!(\d+) &(-?\d+)(?: stripped)?\s*$", text, re.M))
    for i, m in enumerate(heads):
        out[m.group(2)] = (int(m.group(1)), text[m.end(): heads[i + 1].start() if i + 1 < len(heads) else len(text)])
    return out


def _target_name(docs: dict, file_id: str, want_class: int):
    """The GameObject name that the component/transform with `file_id` hangs on, or None if the id points nowhere / at the wrong kind."""
    doc = docs.get(file_id)
    if not doc or doc[0] != want_class:
        return None
    go = re.search(r"m_GameObject: \{fileID: (-?\d+)\}", doc[1])
    owner = docs.get(go.group(1)) if go else None
    if not owner or owner[0] != 1:
        return None
    name = re.search(r"^\s*m_Name: (.*)$", owner[1], re.M)
    return name.group(1).strip() if name else None


def _ref(prefab_text: str, key: str):
    m = re.search(r"^\s*%s: \{fileID: (-?\d+)\}" % key, prefab_text, re.M)
    return m.group(1) if m and m.group(1) != "0" else None


def _fx_layer(prefab_text: str):
    """(enabled, default, guid) of the FX entry of baseAnimationLayers as actually serialized, or None."""
    m = re.search(r"^  baseAnimationLayers:\s*$", prefab_text, re.M)
    if not m:
        return None
    block = re.split(r"^  \w", prefab_text[m.end():], maxsplit=1, flags=re.M)[0]
    for entry in re.split(r"^  - ", block, flags=re.M)[1:]:
        entry = re.sub(r",\s*\n\s+", ", ", entry)
        if _scalar("  " + entry, "type") != str(FX_LAYER_TYPE):
            continue
        guid = re.search(r"animatorController: \{[^}]*guid: ([0-9a-f]{32})", entry)
        return (_scalar("  " + entry, "isEnabled") == "1", _scalar("  " + entry, "isDefault") == "1", guid.group(1) if guid else None)
    return None


def verify_prefab_text(prefab_text: str, descriptor: dict, controller_guid: str | None) -> list[str]:
    """PREFLIGHT ONLY: a text scan of the serialized prefab against the declared face. It is NOT resolved-binding verification.

    It resolves each non-zero fileID to a document inside this prefab and compares the owning GameObject's name with the declared
    bone/renderer, reads the FX entry of baseAnimationLayers as serialized (enabled, non-default, controller GUID) and decodes the packed
    eyelid array. The authoritative checks are Test.cs's read-back of the live descriptor (humantest) and the review's live guard.
    """
    out: list[str] = []
    lip, eye = descriptor.get("lip_sync") or {}, descriptor.get("eye_look") or {}
    docs = _docs(prefab_text)
    if lip.get("mode") == "VisemeBlendShape":
        if _scalar(prefab_text, "lipSync") != str(SDK_LIP_SYNC_VISEME_BLEND_SHAPE):
            out.append("prefab lipSync is %r, declared VisemeBlendShape (%d)" % (_scalar(prefab_text, "lipSync"), SDK_LIP_SYNC_VISEME_BLEND_SHAPE))
        names = _list_items(prefab_text, "VisemeBlendShapes")
        if names != list(lip.get("viseme_blend_shapes") or []):
            out.append("prefab VisemeBlendShapes %s is not the declared 15-name list" % names)
        ref = _ref(prefab_text, "VisemeSkinnedMesh")
        if not ref or _target_name(docs, ref, 137) != lip.get("mesh"):
            out.append("prefab VisemeSkinnedMesh (fileID %s) does not resolve to the declared renderer %r" % (ref, lip.get("mesh")))
    if eye.get("enabled") is True:
        if _scalar(prefab_text, "enableEyeLook") != "1":
            out.append("prefab enableEyeLook is %r, declared enabled" % _scalar(prefab_text, "enableEyeLook"))
        left, right = _ref(prefab_text, "leftEye"), _ref(prefab_text, "rightEye")
        if not left or not right or left == right:
            out.append("prefab eye bones are unbound or the same object (leftEye=%s rightEye=%s)" % (left, right))
        else:
            for key, ref, want in (("leftEye", left, eye.get("left_eye_bone")), ("rightEye", right, eye.get("right_eye_bone"))):
                if _target_name(docs, ref, 4) != want:
                    out.append("prefab %s (fileID %s) does not resolve to the declared bone %r" % (key, ref, want))
        if eye.get("eyelid_type") == "Blendshapes":
            ref = _ref(prefab_text, "eyelidsSkinnedMesh")
            if not ref or _target_name(docs, ref, 137) != eye.get("eyelids_mesh"):
                out.append("prefab eyelidsSkinnedMesh (fileID %s) does not resolve to the declared renderer %r" % (ref, eye.get("eyelids_mesh")))
            if _scalar(prefab_text, "eyelidType") != "2":
                out.append("prefab eyelidType is %r, declared Blendshapes (2)" % _scalar(prefab_text, "eyelidType"))
            try:
                lids = decode_int_array(_scalar(prefab_text, "eyelidsBlendshapes") or "")
            except ValueError as exc:
                lids = None
                out.append("prefab eyelidsBlendshapes is malformed: %s" % exc)
            if lids is not None and (len(lids) != 3 or any(i < 0 for i in lids) or len(set(lids)) != 3):
                out.append("prefab eyelidsBlendshapes %s is not 3 distinct non-negative blend-shape indices (Blink, LookUp, LookDown)" % lids)
    if lip.get("companion_controller"):
        fx = _fx_layer(prefab_text)
        if not controller_guid:
            out.append("the face controller asset %s has no .meta/GUID on disk" % lip["companion_controller"])
        if _scalar(prefab_text, "customizeAnimationLayers") != "1":
            out.append("prefab customizeAnimationLayers is not 1: the FX slot is not custom")
        if fx is None:
            out.append("prefab serializes no FX base animation layer (type %d)" % FX_LAYER_TYPE)
        else:
            enabled, default, guid = fx
            if not enabled or default:
                out.append("prefab FX layer is %s: needs an enabled, non-default layer" % ("default" if default else "disabled"))
            if controller_guid and guid != controller_guid:
                out.append("prefab FX layer controller GUID is %s, not the generated face controller %s" % (guid, controller_guid))
    return out


def build(manifest_path: Path, project: Path, repo: Path = REPO, write: bool = True) -> dict:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    avatar, unity, src = manifest["avatar"], manifest["unity"], manifest["source_assets"]
    blend = repo / avatar["blend_source"]
    export = repo / src["fbx"]
    fbx_asset = "%s/%s" % (unity["import_root"], src["fbx_as"])
    problems: list[str] = []
    for label, path in (("blend", blend), ("factory FBX", export), ("imported FBX", project / fbx_asset), ("prefab", project / unity["prefab"])):
        if not Path(path).is_file():
            problems.append("%s missing: %s (assemble the face lineage first)" % (label, path))
    if problems:
        return {"ok": False, "problems": problems}
    if sha256(export) != sha256(project / fbx_asset):
        problems.append("the imported FBX is not byte-identical to the factory export")
    controller = (manifest.get("descriptor") or {}).get("lip_sync", {}).get("companion_controller")
    guid = None
    if controller and (project / (controller + ".meta")).is_file():
        m = re.search(r"^guid: ([0-9a-f]{32})", (project / (controller + ".meta")).read_text(encoding="utf-8"), re.M)
        guid = m.group(1) if m else None
    prefab_text = (project / unity["prefab"]).read_text(encoding="utf-8", errors="replace")
    problems += verify_prefab_text(prefab_text, manifest.get("descriptor") or {}, guid)
    problems += facial.problems(manifest.get("descriptor"))
    identity = {
        "lineage": avatar["id"],
        "statement": "exact face-successor candidate; NOT approved for release; descriptor/FX text PREFLIGHT passed (not resolved-binding proof; the live descriptor read-back and review guard are authoritative), runtime behaviour UNVERIFIED",
        "blend_path": avatar["blend_source"], "blend_sha256": sha256(blend),
        "fbx_export_path": src["fbx"], "imported_fbx": fbx_asset, "fbx_sha256": sha256(export),
        "prefab": unity["prefab"], "prefab_sha256": sha256(project / unity["prefab"]),
        "baseline": "bfaf584b", "expected_source": "manifest %s; hashes read from disk by face_identity at %s" % (Path(manifest_path).name, "write time"),
    }
    out_path = project / "Assets" / "AFReview" / "Data" / "identity-face.json"
    result = {"ok": not problems, "problems": problems, "identity": identity, "identity_asset": "Assets/AFReview/Data/identity-face.json",
              "prefab_asset": unity["prefab"], "scene_asset": "Assets/AFReview/AFReview-%s.unity" % avatar["id"],
              "launch_args": ["-afReviewIdentity", "Assets/AFReview/Data/identity-face.json"]}
    if write and not problems:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8", newline="\n")
        result["written"] = str(out_path)
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest")
    ap.add_argument("--project", default=str(PROJECT))
    ap.add_argument("--check", action="store_true", help="verify only; write nothing")
    a = ap.parse_args(argv)
    result = build(Path(a.manifest), Path(a.project), write=not a.check)
    print(json.dumps(result, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
