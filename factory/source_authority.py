"""Resolve an avatar's Meshy construction source from generation evidence.

Source authority is created by the generation pipeline, at vault import.  A
candidate becomes authority only when it was requested from the avatar's
approved blueprint plates and its plate-match prescreen passed.  Failed
generations are retained as ``REJECTED_GENERATION`` evidence.  Human visual
approval is deliberately absent from this mechanism.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_VIEWS = ("front", "left", "back", "right")
REQUIRED_SCOPE = (
    "the LOOK and the body anatomy as source surface; not topology, rig, "
    "budget or commercial use"
)
REGISTRY_NAME = "source-authority.jsonl"
SCHEMA = "af-generation-source-authority/1"


class SourceAuthorityRefused(RuntimeError):
    """No unique, live, byte-verified generation source exists."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(value) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False) + "\n").encode("utf-8")


def _record_digest(row: dict) -> str:
    payload = {key: value for key, value in row.items()
               if key != "record_digest"}
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _path(root: Path, value) -> Path:
    path = Path(str(value or ""))
    return path if path.is_absolute() else root / path


def _record_path(root: Path, path: Path) -> str:
    """Keep repository-owned evidence portable across checkouts."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def registry_path(repo_root, avatar_id: str) -> Path:
    return (Path(repo_root) / "avatar-projects" / avatar_id / "generation" /
            REGISTRY_NAME)


def _campaign_path(root: Path, campaign_id: str) -> Path:
    return root / "agents" / "campaigns" / f"{campaign_id}.json"


def _read_json(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SourceAuthorityRefused(f"source authority refused: {label} is unreadable: {exc}") from exc
    if not isinstance(value, dict):
        raise SourceAuthorityRefused(f"source authority refused: {label} is not an object")
    return value


def _campaign(root: Path, campaign_id: str, avatar_id: str) -> tuple[Path, dict]:
    path = _campaign_path(root, campaign_id)
    campaign = _read_json(path, f"campaign {campaign_id}")
    config = campaign.get("source_authority")
    if (campaign.get("campaign_id") != campaign_id or
            not isinstance(config, dict) or
            config.get("avatar_id") != avatar_id):
        raise SourceAuthorityRefused(
            f"source authority refused: campaign {campaign_id!r} is not a pipeline request for {avatar_id!r}")
    if config.get("scope") != REQUIRED_SCOPE:
        raise SourceAuthorityRefused(
            f"source authority refused: campaign {campaign_id!r} has the wrong source scope")
    return path, campaign


def _verify_plates(root: Path, campaign: dict, plates: dict) -> dict:
    if not isinstance(plates, dict):
        raise SourceAuthorityRefused("source authority refused: blueprint_plates is missing")
    expected = dict((campaign.get("reference") or {}).get("expected_view_digests") or {})
    verified = {}
    for view in REQUIRED_VIEWS:
        item = plates.get(view)
        if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
            raise SourceAuthorityRefused(
                f"source authority refused: {view} blueprint plate binding is missing")
        path = _path(root, item["path"])
        if not path.is_file():
            raise SourceAuthorityRefused(
                f"source authority refused: {view} blueprint plate is missing: {path}")
        actual = _sha256(path)
        if actual != item["sha256"]:
            raise SourceAuthorityRefused(
                f"source authority refused: {view} blueprint plate hashes to {actual}, not {item['sha256']}")
        campaign_digest = expected.get(f"base_{view}", expected.get(view))
        if campaign_digest != actual:
            raise SourceAuthorityRefused(
                f"source authority refused: {view} plate was not the byte pinned by the pipeline request")
        verified[view] = {"path": _record_path(root, path), "sha256": actual}
    return verified


def _verify_prescreen(root: Path, prescreen: dict, *, avatar_id: str,
                      campaign_id: str, task_id: str, glb_sha256: str,
                      plate_sha256s: dict) -> dict:
    if not isinstance(prescreen, dict):
        raise SourceAuthorityRefused("source authority refused: plate-match prescreen is missing")
    verdict = prescreen.get("verdict")
    if verdict not in ("PRESCREEN_PASS", "PRESCREEN_FAIL"):
        raise SourceAuthorityRefused(
            f"source authority refused: unknown plate-match verdict {verdict!r}")
    path = _path(root, prescreen.get("evidence_path"))
    if not path.is_file():
        raise SourceAuthorityRefused(
            f"source authority refused: prescreen evidence is missing: {path}")
    actual = _sha256(path)
    if actual != prescreen.get("evidence_sha256"):
        raise SourceAuthorityRefused(
            f"source authority refused: prescreen evidence hashes to {actual}, not {prescreen.get('evidence_sha256')}")
    report = _read_json(path, "plate-match prescreen evidence")
    expected = {
        "avatar_id": avatar_id, "campaign_id": campaign_id,
        "task_id": task_id, "glb_sha256": glb_sha256, "verdict": verdict,
        "blueprint_plate_sha256s": plate_sha256s,
    }
    wrong = [key for key, value in expected.items() if report.get(key) != value]
    if wrong:
        raise SourceAuthorityRefused(
            f"source authority refused: plate-match prescreen does not bind {wrong}")
    return {"verdict": verdict, "evidence_path": _record_path(root, path),
            "evidence_sha256": actual}


def build_import_record(*, repo_root, avatar_id: str, campaign_id: str,
                        slot_id: str, task_id: str, glb_path, glb_sha256: str,
                        blueprint_plates: dict, prescreen: dict, scope: str,
                        recorded_utc: str | None = None,
                        supersedes_sha256s=()) -> dict:
    """Build and verify one immutable vault-import authority record."""
    root = Path(repo_root)
    if scope != REQUIRED_SCOPE:
        raise SourceAuthorityRefused("source authority refused: source scope is not exact")
    campaign_path, campaign = _campaign(root, campaign_id, avatar_id)
    glb = _path(root, glb_path)
    if not glb.is_file():
        raise SourceAuthorityRefused(f"source authority refused: GLB is missing: {glb}")
    actual_glb = _sha256(glb)
    if actual_glb != glb_sha256:
        raise SourceAuthorityRefused(
            f"source authority refused: GLB at {glb} hashes to {actual_glb}, not {glb_sha256}")
    plates = _verify_plates(root, campaign, blueprint_plates)
    plate_sha256s = {name: item["sha256"] for name, item in plates.items()}
    checked = _verify_prescreen(
        root, prescreen, avatar_id=avatar_id, campaign_id=campaign_id,
        task_id=task_id, glb_sha256=actual_glb,
        plate_sha256s=plate_sha256s)
    stamp = recorded_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    identity = f"{avatar_id}\0{campaign_id}\0{slot_id}\0{task_id}\0{actual_glb}\0{stamp}"
    row = {
        "schema": SCHEMA,
        "record_id": str(uuid.uuid5(uuid.NAMESPACE_URL, identity)),
        "recorded_utc": stamp,
        "avatar_id": avatar_id,
        "provider": campaign.get("provider"),
        "campaign_id": campaign_id,
        "campaign_path": _record_path(root, campaign_path),
        "campaign_sha256": _sha256(campaign_path),
        "slot_id": slot_id,
        "meshy_task_id": task_id,
        "glb_path": str(glb),
        "glb_sha256": actual_glb,
        "blueprint_plates": plates,
        "blueprint_plate_sha256s": plate_sha256s,
        "plate_match_prescreen": checked,
        "disposition": ("SOURCE_AUTHORITY" if checked["verdict"] == "PRESCREEN_PASS"
                        else "REJECTED_GENERATION"),
        "scope": scope,
        "supersedes_sha256s": sorted(set(str(v) for v in supersedes_sha256s)),
        "authority_basis": "pipeline_requested_approved_blueprint_plates_plus_plate_match_prescreen",
        "human_generation_approval_required": False,
    }
    row["record_digest"] = _record_digest(row)
    return row


def _read_registry(root: Path, avatar_id: str) -> list[dict]:
    path = registry_path(root, avatar_id)
    if not path.is_file():
        return []
    rows = []
    for number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SourceAuthorityRefused(
                f"source authority refused: registry line {number} is invalid JSON") from exc
        if row.get("schema") != SCHEMA or row.get("avatar_id") != avatar_id:
            raise SourceAuthorityRefused(
                f"source authority refused: registry line {number} has foreign schema or avatar")
        if row.get("record_digest") != _record_digest(row):
            raise SourceAuthorityRefused(
                f"source authority refused: registry line {number} failed its record digest")
        rows.append(row)
    return rows


def _live_passes(rows: list[dict]) -> list[dict]:
    superseded = {sha for row in rows for sha in row.get("supersedes_sha256s", [])}
    return [row for row in rows
            if row.get("disposition") == "SOURCE_AUTHORITY"
            and (row.get("plate_match_prescreen") or {}).get("verdict") == "PRESCREEN_PASS"
            and row.get("glb_sha256") not in superseded]


def _append_row(root: Path, avatar_id: str, row: dict) -> dict:
    rows = _read_registry(root, avatar_id)
    duplicate = next((old for old in rows
                      if old.get("record_id") == row.get("record_id")), None)
    if duplicate is not None:
        if duplicate != row:
            raise SourceAuthorityRefused(
                "source authority refused: record id already exists with different bytes")
        return duplicate
    path = registry_path(root, avatar_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = b"".join(_canonical(old) for old in rows + [row])
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    return row


def record_vault_import(*, repo_root, **values) -> dict:
    """Append a generation result and atomically supersede older passed sources."""
    root = Path(repo_root)
    rows = _read_registry(root, values["avatar_id"])
    supplied = set(values.pop("supersedes_sha256s", ()))
    if (values.get("prescreen") or {}).get("verdict") == "PRESCREEN_PASS":
        supplied.update(row["glb_sha256"] for row in _live_passes(rows))
    row = build_import_record(repo_root=root,
                              supersedes_sha256s=sorted(supplied), **values)
    return _append_row(root, values["avatar_id"], row)


def _load_callable(spec: str):
    try:
        module_name, name = spec.split(":", 1)
        value = getattr(importlib.import_module(module_name), name)
    except (ValueError, ImportError, AttributeError) as exc:
        raise SourceAuthorityRefused(
            f"source authority refused: plate-match prescreen callable {spec!r} cannot be loaded") from exc
    if not callable(value):
        raise SourceAuthorityRefused(
            f"source authority refused: plate-match prescreen {spec!r} is not callable")
    return value


def make_vault_import_hook(*, repo_root, campaign: dict, slot_record: dict,
                           blueprint_plates: dict, prescreen_runner=None):
    """Return the pre-finalize hook for one source-authority campaign.

    The hook writes both the prescreen and the immutable classification into
    the vault.  ``admit_vault_record`` is called only after provenance has
    completed and VAULTED is durable.
    """
    root = Path(repo_root)
    config = campaign.get("source_authority")
    if not isinstance(config, dict):
        return None
    avatar_id = str(config.get("avatar_id") or "")
    campaign_id = str(campaign.get("campaign_id") or "")
    runner = prescreen_runner or _load_callable(str(config.get("plate_match_prescreen") or ""))
    task_id = str(slot_record.get("remote_task_id") or "")
    slot_id = str(slot_record.get("slot_id") or "")

    def _hook(outcome):
        vault_dir = Path(outcome.layout.vault_dir)
        glb = vault_dir / "model.glb"
        if not glb.is_file():
            raise SourceAuthorityRefused(
                f"source authority refused: vault import has no model.glb at {glb}")
        glb_sha = _sha256(glb)
        report = runner(
            repo_root=root, outcome=outcome, avatar_id=avatar_id,
            campaign_id=campaign_id, slot_id=slot_id, task_id=task_id,
            glb_path=glb, glb_sha256=glb_sha,
            blueprint_plates=blueprint_plates)
        if not isinstance(report, dict):
            raise SourceAuthorityRefused(
                "source authority refused: plate-match prescreen returned no report")
        evidence_path = vault_dir / "plate-match-prescreen.json"
        evidence_path.write_bytes(_canonical(report))
        existing = _read_registry(root, avatar_id)
        supersedes = ([row["glb_sha256"] for row in _live_passes(existing)]
                      if report.get("verdict") == "PRESCREEN_PASS" else [])
        row = build_import_record(
            repo_root=root, avatar_id=avatar_id, campaign_id=campaign_id,
            slot_id=slot_id, task_id=task_id, glb_path=glb,
            glb_sha256=glb_sha, blueprint_plates=blueprint_plates,
            prescreen={"verdict": report.get("verdict"),
                       "evidence_path": str(evidence_path),
                       "evidence_sha256": _sha256(evidence_path)},
            scope=str(config.get("scope") or ""),
            supersedes_sha256s=supersedes)
        (vault_dir / "source-authority.json").write_bytes(_canonical(row))

    return _hook


def admit_vault_record(*, repo_root, record_path) -> dict:
    """Admit a checksum-covered vault classification into the live registry."""
    root = Path(repo_root)
    path = Path(record_path)
    row = _read_json(path, "vault source-authority record")
    if row.get("record_digest") != _record_digest(row):
        raise SourceAuthorityRefused(
            "source authority refused: vault source-authority record failed its digest")
    rebuilt = build_import_record(
        repo_root=root, avatar_id=row.get("avatar_id"),
        campaign_id=row.get("campaign_id"), slot_id=row.get("slot_id"),
        task_id=row.get("meshy_task_id"), glb_path=row.get("glb_path"),
        glb_sha256=row.get("glb_sha256"),
        blueprint_plates=row.get("blueprint_plates"),
        prescreen=row.get("plate_match_prescreen"), scope=row.get("scope"),
        recorded_utc=row.get("recorded_utc"),
        supersedes_sha256s=row.get("supersedes_sha256s", ()))
    if rebuilt != row:
        raise SourceAuthorityRefused(
            "source authority refused: vault record does not reproduce from its bound bytes")
    current = _live_passes(_read_registry(root, row["avatar_id"]))
    if row["disposition"] == "SOURCE_AUTHORITY":
        missing = {old["glb_sha256"] for old in current} - set(row["supersedes_sha256s"])
        if missing:
            raise SourceAuthorityRefused(
                f"source authority refused: passing vault import omitted live supersessions {sorted(missing)}")
    return _append_row(root, row["avatar_id"], row)


def resolve(avatar_id: str, *, repo_root=None) -> dict:
    """Return the one live pipeline-bound generation or refuse."""
    root = Path(repo_root or Path(__file__).resolve().parents[1])
    rows = _read_registry(root, avatar_id)
    live = _live_passes(rows)
    if not live:
        raise SourceAuthorityRefused(
            "source authority refused: no generation passed the approved-blueprint plate-match prescreen")
    if len(live) != 1:
        raise SourceAuthorityRefused(
            f"source authority refused: {len(live)} unrejected passed candidates exist; the importer did not record an unambiguous supersession")
    row = live[0]
    campaign_path, campaign = _campaign(root, row["campaign_id"], avatar_id)
    if _sha256(campaign_path) != row.get("campaign_sha256"):
        raise SourceAuthorityRefused("source authority refused: generation campaign bytes changed")
    glb = _path(root, row.get("glb_path"))
    if not glb.is_file():
        raise SourceAuthorityRefused(f"source authority refused: GLB is missing: {glb}")
    actual_glb = _sha256(glb)
    if actual_glb != row.get("glb_sha256"):
        raise SourceAuthorityRefused(
            f"source authority refused: GLB at {glb} hashes to {actual_glb}, not {row.get('glb_sha256')}")
    plates = _verify_plates(root, campaign, row.get("blueprint_plates"))
    plate_sha256s = {name: item["sha256"] for name, item in plates.items()}
    prescreen = _verify_prescreen(
        root, row.get("plate_match_prescreen"), avatar_id=avatar_id,
        campaign_id=row["campaign_id"], task_id=row["meshy_task_id"],
        glb_sha256=actual_glb, plate_sha256s=plate_sha256s)
    if prescreen["verdict"] != "PRESCREEN_PASS":
        raise SourceAuthorityRefused("source authority refused: live generation did not pass prescreen")
    return {
        "glb_path": str(glb),
        "glb_sha256": actual_glb,
        "meshy_task_id": row["meshy_task_id"],
        "blueprint_plate_sha256s": plate_sha256s,
        "blueprint_plates": plates,
        "binding_record_id": row["record_id"],
        "bound_utc": row["recorded_utc"],
        "prescreen_verdict": prescreen["verdict"],
        "prescreen_evidence_path": prescreen["evidence_path"],
        "prescreen_evidence_sha256": prescreen["evidence_sha256"],
        "scope": row["scope"],
    }


def require_matches(avatar_id: str, given_sha256: str, *, repo_root=None) -> dict:
    resolved = resolve(avatar_id, repo_root=repo_root)
    if given_sha256 != resolved["glb_sha256"]:
        raise SourceAuthorityRefused(
            "source authority refused: caller supplied "
            f"{given_sha256}, resolved authority is {resolved['glb_sha256']}")
    return resolved
