"""The sanctioned DIAGNOSTIC-REVIEW route, and the wall that keeps it diagnostic.

WHY THIS EXISTS. `armprocess.require_arm_process` refuses to assemble, build,
test or publish a candidate whose arm weights/bones carry no visual approval of
their own. That refusal is correct and stays. But repair lanes must SEE an
unapproved candidate in the ORIGINAL Unity renderer (same Humanoid avatar
construction, same muscles, same materials) before Gary can judge it, and the
only Unity route that builds that avatar is the assembly pipeline the gate
guards.

So there is a second, narrower route that never touches the pipeline: the
candidate FBX is imported into the REVIEW project only (`Assets/AFReview/
Variants/<name>/`), as a viewer prefab, by `Assets/AFReview/Editor/
AFReviewDiagnostic.cs`, which calls the assembly's own humanoid builder and
writes nothing outside that folder. A RECEIPT (this module) records what was
imported and says `diagnostic_only: true`.

WHAT THE RECEIPT IS NOT. It is not an approval, not an assemble report, not a
build, and not evidence for any gate. Nothing here is ever a substitute for
`af-arm-visual-approval/1`.

THE WALL. `diagnostic_refusal` names every way a diagnostic artifact could
leak toward a build, and `refuse_diagnostic` is called from every delivery
entry point: `require_arm_process` (assemble/build/test/publish-*),
`factory.avatar.manifest.load` (every `af-avatar` command, so human-test,
certify-release, publish staging and check-manifest), `humantest.certify`,
`certify.certify_release` and `factory.build.run_build`. The tests in
`tests/unit/limbs/test_armdiagnostic.py` fail if any of them stops refusing.

A leak is any of:
  * a manifest/spec carrying `diagnostic_only` or `diagnostic_receipt`;
  * any string in it that names a path inside the review project's
    `Assets/AFReview/` tree;
  * a source FBX whose sha256 is the sha256 of a diagnostic-export FBX
    recorded in a receipt (the BLEND is deliberately not compared: the
    sanctioned pipeline exports the same candidate blend and that path is
    governed by its own approval);
  * the receipt (or the diagnostic manifest) itself offered as the manifest.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

RECEIPT_SCHEMA = "af-diagnostic-review-receipt/1"
IMPORT_RESULT_SCHEMA = "af-diagnostic-review-import/1"
VERB = "diagnostic-review"
#: where variants live, relative to a review Unity project
VARIANTS_REL = "Assets/AFReview/Variants"
#: every receipt, wherever the review project is
RECEIPT_GLOB = "builds/_unity/*/" + VARIANTS_REL + "/*/receipt.json"
#: keys that mark a document as diagnostic wherever they appear
DIAGNOSTIC_KEYS = frozenset({"diagnostic_only", "diagnostic_receipt"})
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")
RESERVED_NAMES = frozenset({"current", "baseline", "candidate", "master"})
BANNER = "UNAPPROVED DIAGNOSTIC - not buildable / not testable / not publishable"
_SHA = re.compile(r"[0-9a-f]{64}")


class DiagnosticError(ValueError):
    """A diagnostic-review request that must not proceed."""


class DiagnosticLeak(DiagnosticError):
    """A diagnostic artifact reached a path that builds, tests or publishes."""


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm(text: str) -> str:
    return str(text).replace("\\", "/").lower()


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


def _keys(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k, v
            yield from _keys(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _keys(v)


def is_diagnostic_path(text) -> bool:
    """True when a path/string names the review project's AFReview tree."""
    n = _norm(text)
    return "assets/afreview/" in n or n.rstrip("/").endswith("assets/afreview") or "/afreview/variants" in n


def load_receipts(repo_root) -> list:
    """Every readable diagnostic receipt under the repo's review projects."""
    found = []
    for path in sorted(Path(repo_root).glob(RECEIPT_GLOB)):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict) and doc.get("schema") == RECEIPT_SCHEMA:
            doc["_path"] = str(path)
            found.append(doc)
    return found


def diagnostic_refusal(repo_root, document):
    """The reason `document` (a manifest or a build spec) is diagnostic, or None.

    Never raises for an ordinary document and never reads anything outside the
    document's own declared FBX path and the receipt files."""
    if not isinstance(document, dict):
        return None
    if document.get("schema") == RECEIPT_SCHEMA or document.get("schema") == IMPORT_RESULT_SCHEMA:
        return "a diagnostic-review receipt/import record was offered as the manifest"
    for key, value in _keys(document):
        if key in DIAGNOSTIC_KEYS and value not in (None, False, "", [], {}):
            return f"the document carries `{key}`: it describes a diagnostic-review artifact"
    for text in _strings(document):
        if is_diagnostic_path(text):
            return f"the document references the diagnostic review tree: {text!r}"
    fbx = (document.get("source_assets") or {}).get("fbx") if isinstance(document.get("source_assets"), dict) else None
    if isinstance(fbx, str) and fbx.strip():
        path = Path(fbx)
        path = path if path.is_absolute() else Path(repo_root) / path
        try:
            digest = sha256_file(path) if path.is_file() else None
        except OSError:
            digest = None
        if digest:
            for receipt in load_receipts(repo_root):
                if shared_fbx_is_verified(repo_root, receipt):
                    continue
                if digest == (receipt.get("fbx") or {}).get("sha256"):
                    return (f"source FBX {digest[:12]} is the diagnostic-review export "
                            f"{receipt.get('name')!r}: it was never assembled, approved or certified")
    return None


def refuse_diagnostic(repo_root, document, *, verb="?"):
    reason = diagnostic_refusal(repo_root, document)
    if reason:
        raise DiagnosticLeak(f"diagnostic review: refused for {verb}: {reason}. "
                             "Diagnostic-review artifacts are viewer-only.")


def shared_fbx_is_verified(repo_root, receipt) -> bool:
    """Whether a receipt's `shared_fbx_with` claim is TRUE, re-checked here at wall time.

    A receipt is data: a hand-edited one could name any manifest and stand the FBX-sha rule down for a genuinely
    unapproved FBX. The rule stands down only when ALL of these hold: (1) the receipt's diagnostic content is
    something other than mesh bytes -- authored human limits, a gesture layer or normal-map import changes
    (mesh-only variants never qualify); (2) every listed manifest exists under manifests/, is not itself a diagnostic-review artifact, and
    its source FBX file hashes to the receipt's FBX sha256 right now; (3) the list is non-empty."""
    listed = receipt.get("shared_fbx_with")
    if not isinstance(listed, list) or not listed:
        return False
    if not (receipt.get("human_limits_override") or receipt.get("gesture_layer") or receipt.get("normal_map_textures")):
        return False
    want = (receipt.get("fbx") or {}).get("sha256")
    if not isinstance(want, str) or not want:
        return False
    for entry in listed:
        if not isinstance(entry, str) or not entry.strip():
            return False
        path = Path(entry)
        if not path.is_absolute():
            # a bare file name means manifests/<name>; anything else is repo-relative
            path = Path(repo_root) / ("manifests" / path if len(path.parts) == 1 else path)
        try:
            resolved = path.resolve()
            if Path(repo_root).resolve() / "manifests" not in resolved.parents or not resolved.is_file():
                return False
            doc = json.loads(resolved.read_text(encoding="utf-8"))
            fbx_rel = (doc.get("source_assets") or {}).get("fbx")
            if not isinstance(fbx_rel, str) or not fbx_rel:
                return False
            fbx_path = Path(fbx_rel)
            fbx_path = fbx_path if fbx_path.is_absolute() else Path(repo_root) / fbx_path
            if not fbx_path.is_file() or sha256_file(fbx_path) != want:
                return False
        except (OSError, ValueError):
            return False
        if is_diagnostic_path(str(fbx_rel)) or is_diagnostic_path(entry):
            return False
    return True


# -------------------------------------------------------------------- receipt

def _need(condition, message):
    if not condition:
        raise DiagnosticError("diagnostic review: " + message)


def make_receipt(*, name, blend, fbx, source, purpose, review_project, manifest_template,
                 human_limits=None, imported_fbx=None, now=None, label=None, prepared_blend=None, textures=None,
                 shared_fbx_with=None, gesture_layer=None, note=None, normal_map_textures=None,
                 normal_map_policy="default", normal_map_reason=None):
    """The receipt for one diagnostic import. Every hash is recomputed from disk.

    `blend`/`fbx`/`source` are paths; `manifest_template` is the (read-only)
    manifest whose humanoid rig description the import copies."""
    _need(isinstance(name, str) and NAME_RE.fullmatch(name), f"variant name {name!r} must match {NAME_RE.pattern}")
    _need(name not in RESERVED_NAMES, f"variant name {name!r} is reserved")
    _need(isinstance(purpose, str) and purpose.strip(), "a purpose is required")
    _need(normal_map_policy in ("default", "as-imported"), "normal_map_policy must be 'default' or 'as-imported'")
    _need(normal_map_policy == "default" or (isinstance(normal_map_reason, str) and normal_map_reason.strip()), "an 'as-imported' variant must record why")
    blend, fbx = Path(blend), Path(fbx)
    for what, p in (("blend", blend), ("fbx", fbx)):   # NOT `label`: that is a parameter (it once became "fbx")
        _need(p.is_file(), f"{what} not found: {p}")
    if now is None:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "diagnostic_only": True,
        "name": name,
        "label": label or name,
        "banner": BANNER,
        "purpose": purpose.strip(),
        "created_utc": now,
        "source": str(source),
        "blend": {"path": str(blend), "sha256": sha256_file(blend)},
        "fbx": {"path": str(fbx), "sha256": sha256_file(fbx)},
        "imported_fbx": imported_fbx,
        "prepared_blend": ({"path": str(prepared_blend), "sha256": sha256_file(prepared_blend)} if prepared_blend else None),
        "textures": textures,
        # FBX bytes identical to a factory manifest's source FBX: what makes this variant diagnostic is then its humanoid
        # configuration / gesture controller and its location in the review tree, NOT its mesh bytes, so the FBX-sha rule
        # of the wall (which would otherwise refuse that real manifest) stands down for this receipt. The path and flag
        # rules still refuse the variant's own prefab, receipt and manifest copy.
        "shared_fbx_with": list(shared_fbx_with or []),
        "gesture_layer": gesture_layer,
        "note": note,
        "normal_map_textures": list(normal_map_textures or []),
        # the importer corrects EVERY texture bound as _BumpMap inside the variant folder (NormalMap, sRGB off) unless this says "as-imported"
        "normal_map_policy": normal_map_policy,
        "normal_map_reason": normal_map_reason,
        "review_project": str(review_project),
        "variant_root": f"{VARIANTS_REL}/{name}",
        "manifest_template": {"path": str(manifest_template["path"]), "sha256": manifest_template["sha256"]},
        "human_limits_override": human_limits,
        "not": ["assembled", "built", "tested", "approved", "certified", "publishable", "human-testable"],
        "grants": "NOTHING: viewer prefab in the review project only; no gate accepts this record",
    }
    return receipt


def write_receipt(path, receipt):
    """Write a NEW receipt (LF, immutable)."""
    path = Path(path)
    _need(receipt.get("schema") == RECEIPT_SCHEMA and receipt.get("diagnostic_only") is True,
          "only a diagnostic_only receipt can be written")
    _need(not path.exists(), f"{path} exists: receipts are immutable (use a new variant name)")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    return {"path": str(path), "sha256": sha256_file(path)}


def review_receipt(repo_root, manifest, *, receipt_path):
    """What `require_arm_process(..., verb='diagnostic-review')` returns.

    It verifies the receipt file is a well-formed diagnostic receipt and hands
    back a status that grants nothing."""
    path = Path(receipt_path)
    _need(path.is_file(), f"receipt missing: {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    _need(doc.get("schema") == RECEIPT_SCHEMA and doc.get("diagnostic_only") is True,
          "not a diagnostic-review receipt")
    for key in ("blend", "fbx"):
        _need(isinstance(doc.get(key), dict) and _SHA.fullmatch(str(doc[key].get("sha256", ""))),
              f"receipt {key} sha256 missing")
    return {"status": "DIAGNOSTIC_REVIEW_ONLY", "diagnostic_only": True, "name": doc.get("name"),
            "blend_sha256": doc["blend"]["sha256"], "fbx_sha256": doc["fbx"]["sha256"],
            "banner": BANNER,
            "scope": "Viewer prefab in the review project only. Not an approval; assemble, build, test, "
                     "human-test, certify-release and publish all still refuse this candidate."}
