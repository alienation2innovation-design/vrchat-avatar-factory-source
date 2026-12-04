"""A candidate-bound DIAGNOSTIC exception to the arm-mechanics delivery guard, for Windows LOCAL_BUILD_TEST (Build & Test on this machine) only.

WHY.  `armprocess.require_arm_process` refuses every delivery verb for a Humanoid manifest that has no complete arm-mechanics process evidence and Gary's explicit arm visual approval.  The ship
lineage has none, so no ship candidate could be loaded into this machine's own client to check the runtime features (microphone lip sync, automatic blink, contact-driven correctives).  Gary
ruled (recorded in the exception file, in his words) that ONE exact candidate may be built and tested locally without arm approval, as a diagnostic.

WHAT IT IS NOT.  It approves nothing: `arm_visual_approval` stays UNAPPROVED and `arm_process_evidence` stays MISSING_UNRESOLVED in every receipt it produces.  It is not an exemption for a family of
candidates, a platform, a verb or a time period:

  * honoured for the verb `test` only (Build & Test).  `assemble`, `build`, `publish-preflight`, `publish-upload` and `diagnostic-review` never see it;
  * honoured only while EVERY binding still matches the files on disk: the manifest, the FBX named by the manifest, the staged FBX inside the Unity project, the runtime prefab, the FX controller and
    the expression-parameters asset.  Any change (a successor, a corrected face, a re-export) makes `check` raise, and the guard then refuses with the ordinary arm-mechanics refusal plus the reason;
  * a successor never inherits it: the file names its avatar id and hashes, and a new candidate needs its own explicit record (`successors_inherit` must be false);
  * `refuse_if_active` is the one call every publishing / upload / promotion / release-acceptance path makes: while an exception file exists for the avatar those paths refuse.
Standard library only; nothing here names an avatar."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "af-local-test-exception/1"
RECEIPT_SCHEMA = "af-local-test-exception-receipt/1"
EXCEPTION_DIR = Path("contracts") / "pipeline" / "local-test-exceptions"
HONOURED_VERBS = frozenset({"test"})
REQUIRED_FORBIDS = frozenset({"publish", "upload", "promotion", "release_acceptance"})
STATUS = "DIAGNOSTIC_EXCEPTION"


class ExceptionError(ValueError):
    """The exception does not apply (or may not be used here)."""


def _sha(path):
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def _abs(repo_root, value) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else Path(repo_root) / p


def documents_for(repo_root, avatar_id) -> list:
    d = Path(repo_root) / EXCEPTION_DIR
    out = []
    if d.is_dir():
        for f in sorted(d.glob("*.json")):
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(doc, dict) and (doc.get("bound") or {}).get("avatar_id") == avatar_id:
                doc["_file"] = str(f)
                out.append(doc)
    return out


def active_for(repo_root, avatar_id) -> bool:
    return bool(documents_for(repo_root, avatar_id))


def refuse_if_active(repo_root, avatar_id, *, what):
    """Publishing, uploading, promotion and release acceptance call this: a diagnostic candidate is never any of them."""
    docs = documents_for(repo_root, avatar_id)
    if docs:
        raise ExceptionError(
            f"{what} refused: avatar {avatar_id!r} carries a DIAGNOSTIC local-test exception ({docs[0].get('id')}); arm visual approval is UNAPPROVED and arm-process evidence is "
            f"MISSING_UNRESOLVED. That exception never covers {what}.")


def _well_formed(doc) -> list:
    problems = []
    if doc.get("schema") != SCHEMA:
        problems.append("schema is not " + SCHEMA)
    scope = doc.get("scope") or {}
    if list(scope.get("verbs") or []) != ["test"]:
        problems.append("scope.verbs must be exactly ['test']")
    if scope.get("platform") not in ("pc", "Windows"):
        problems.append("scope.platform must be pc/Windows")
    if scope.get("environment") != "LOCAL_BUILD_TEST":
        problems.append("scope.environment must be LOCAL_BUILD_TEST")
    if doc.get("successors_inherit") is not False:
        problems.append("successors_inherit must be false")
    if not REQUIRED_FORBIDS <= set(doc.get("forbids") or []):
        problems.append("forbids must name publish, upload, promotion and release_acceptance")
    if doc.get("arm_visual_approval") != "UNAPPROVED":
        problems.append("arm_visual_approval must stay UNAPPROVED")
    if doc.get("arm_process_evidence") != "MISSING_UNRESOLVED":
        problems.append("arm_process_evidence must stay MISSING_UNRESOLVED")
    auth = doc.get("authority") or {}
    if not (isinstance(auth.get("words"), str) and auth["words"].strip() and auth.get("by") and auth.get("recorded")):
        problems.append("authority (by, words, recorded) is missing")
    return problems


def measure(repo_root, manifest) -> dict:
    """The current identity of every bound artefact, read from the files."""
    repo_root = Path(repo_root)
    avatar_id = (manifest.get("avatar") or {}).get("id")
    unity = manifest.get("unity") or {}
    project = _abs(repo_root, unity.get("project", ""))
    prefab_rel = unity.get("prefab", "")
    prefab = project / prefab_rel
    referenced = {}
    bases = {}
    if prefab.is_file():
        guid_to_asset = {}                    # every asset in the project, by guid, through its .meta
        for meta in (project / "Assets").rglob("*.meta"):
            for line in meta.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("guid:"):
                    guid_to_asset[line.split(":", 1)[1].strip()] = meta.with_suffix("")
                    break
        # the runtime prefab may be a VARIANT of the authored prefab: follow m_SourcePrefab links, binding every prefab in the chain
        queue, seen, texts = [prefab], set(), []
        while queue:
            cur = queue.pop()
            if cur in seen or not cur.is_file():
                continue
            seen.add(cur)
            text = cur.read_text(encoding="utf-8", errors="replace")
            texts.append(text)
            if cur != prefab:
                bases[str(cur.relative_to(project)).replace("\\", "/")] = _sha(cur)
            for m in re.finditer(r"m_SourcePrefab:\s*\{[^}]*guid:\s*([0-9a-f]{32})", text):
                nxt = guid_to_asset.get(m.group(1))
                if nxt is not None:
                    queue.append(nxt)
        blob = "\n".join(texts)
        for guid, asset in guid_to_asset.items():
            if asset.suffix in (".controller", ".asset") and guid in blob:
                referenced[str(asset.relative_to(project)).replace("\\", "/")] = _sha(asset)
    sa = manifest.get("source_assets") or {}
    fbx = sa.get("fbx")
    staged = None
    if fbx and unity.get("import_root"):
        staged = _sha(project / unity["import_root"] / (sa.get("fbx_as") or Path(fbx).name))
    return {"avatar_id": avatar_id, "manifest_sha256": _sha(repo_root / "manifests" / f"{avatar_id}.json"), "fbx_sha256": _sha(_abs(repo_root, fbx)) if fbx else None,
            "staged_fbx_sha256": staged, "prefab": prefab_rel, "prefab_sha256": _sha(prefab), "base_prefabs": bases, "referenced_controllers_and_assets": referenced}


def check(repo_root, manifest, *, verb, platform="pc"):
    """None when no exception applies to this avatar or verb; a receipt when one applies AND every binding matches; ExceptionError when one exists but no longer binds."""
    avatar_id = (manifest.get("avatar") or {}).get("id")
    docs = documents_for(repo_root, avatar_id)
    if not docs or verb not in HONOURED_VERBS:
        return None
    doc = docs[0]
    problems = _well_formed(doc)
    if platform not in ("pc", "Windows"):
        problems.append(f"platform {platform!r} is not covered (Windows only)")
    bound = doc.get("bound") or {}
    now = measure(repo_root, manifest)
    for key in ("avatar_id", "manifest_sha256", "fbx_sha256", "staged_fbx_sha256", "prefab", "prefab_sha256"):
        if not now.get(key) or bound.get(key) != now.get(key):
            problems.append(f"{key}: bound {bound.get(key)!r}, now {now.get(key)!r}")
    if (bound.get("base_prefabs") or {}) != now["base_prefabs"]:
        problems.append(f"base_prefabs: bound {bound.get('base_prefabs')!r}, now {now['base_prefabs']!r}")
    want = bound.get("referenced_controllers_and_assets") or {}
    got = now["referenced_controllers_and_assets"]
    if not want:
        problems.append("referenced_controllers_and_assets is not bound")
    for path, sha in want.items():
        if got.get(path) != sha:
            problems.append(f"{path}: bound {sha!r}, now {got.get(path)!r}")
    for path in got:
        if path not in want:
            problems.append(f"{path}: referenced by the prefab but not bound")
    if problems:
        raise ExceptionError(f"the local-test exception {doc.get('id', '?')} does not bind this candidate: " + "; ".join(problems))
    return {"schema": RECEIPT_SCHEMA, "status": STATUS, "exception_id": doc["id"], "exception_file": doc["_file"], "verb": verb, "platform": platform,
            "environment": "LOCAL_BUILD_TEST", "arm_visual_approval": "UNAPPROVED", "arm_process_evidence": "MISSING_UNRESOLVED",
            "verified_bindings": now, "restrictions": sorted(doc["forbids"]), "successors_inherit": False,
            "checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "note": "diagnostic only: this is not an arm approval, a promotion, a release acceptance, or permission to publish or upload"}
