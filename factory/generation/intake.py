"""Controlled Meshy -> Blender intake: bring one ALREADY-VAULTED Meshy model into Blender as an isolated, inspected source scene -- once.

WHY (Gary, 2026-11-05).  The published "Meshy inside MCP for Blender" operation (mcp-for-blender >= 2.2.1, `generate_3d`) submits, waits and imports in one call.  It cannot be adopted as published: default port 9876
with no authentication, telemetry on by default, fallback to other generators, one image only, upstream auto-sizing -- each against this factory's bridge policy (tools/mcp/policy.json), its paid-submit controls and
its raw-frame import rule.  What IS adopted is the capability, behind the factory's own boundaries:

  submit / poll / download   stay where they are: factory/generation/providers/meshy (multi-view stays available), the campaign ledger (idempotency key, one submit attempt, reconcile for an unknown outcome),
                             spendgate.PaidRun and netguard.  This module NEVER submits, polls or downloads and holds no credential; a Claude session cannot reach Meshy at all (netguard).  `status()` reads the
                             ledger and the vault and says what the operator route must do next.
  import                     here: one leased Blender job (factory.avatar.blender_lock) imports the exact vaulted GLB into a NEW working blend -- empty scene, metric, scale 1.0, the pinned glTF flags, one
                             isolated collection, nothing rescaled, remeshed, rigged or repainted -- and the host compares what arrived with the vault's own validation of the file.
  identity                   the receipt binds product, provider, task id, the GLB sha256, the vault's provenance, the importer version and flags, the recorded transform and the output blend.  A second
                             request for the same (task, GLB sha256) returns the receipt: nothing is imported twice, nothing is bought twice.

A clean import is REVIEW_REQUIRED source material (docs/MESHY-SOURCE-COMPARISON.md).  It is not a rig, not an approval and not a candidate; it never replaces a retained candidate or a current preview."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

SCHEMA = "af-meshy-intake/1"
PROVIDER = "meshy"
GLTF_FLAGS = {"merge_vertices": False, "import_shading": "NORMALS", "import_pack_images": True, "import_unused_materials": True, "import_merge_material_slots": False}
IMPORT_SCRIPT = "tools/phase/meshy_intake_import.py"
#: what each ledger state means for the intake (the ledger's own state names; factory/generation/remote_contract.RemoteState)
NEXT = {"VAULTED": "IMPORT", "PREPARED": "NOT_SUBMITTED", "AUTHORIZED": "NOT_SUBMITTED", "SUBMITTING": "OPERATOR_RECONCILE", "SUBMISSION_OUTCOME_UNKNOWN": "OPERATOR_RECONCILE",
        "ASSETS_EXPIRED": "ASSETS_EXPIRED", "REFUSED": "REFUSED", "FAILED_REMOTE": "FAILED_REMOTE"}


class IntakeRefused(Exception):
    """The intake did not happen; nothing was imported, bought or changed."""


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _jload(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def builds(repo):
    return Path(repo) / "builds"


def ledger_slot(repo, task_id):
    """The campaign-ledger slot that owns this remote task id ({campaign_id, slot_id, state, submit_attempts, idempotency_key, path}), or None.  Read-only."""
    root = builds(repo) / "_ledger" / "generation"
    for p in sorted(root.glob("*/slots/*.json")) if root.is_dir() else []:
        d = _jload(p) or {}
        if d.get("remote_task_id") == task_id and d.get("provider", PROVIDER) == PROVIDER:
            return {"campaign_id": d.get("campaign_id"), "slot_id": d.get("slot_id"), "state": d.get("state"), "submit_attempts": d.get("submit_attempts"), "idempotency_key": d.get("idempotency_key"),
                    "endpoint": d.get("endpoint_key"), "path": str(p).replace("\\", "/")}
    return None


def vault_asset(repo, task_id):
    """{complete, verified, glb, sha256, bytes, validation, provenance, problems[]} of the vaulted model for a task.  The vault is re-hashed against its own manifest now (factory.generation.vault.verify_vault)."""
    from factory.generation import vault as V
    layout = V.VaultLayout(V.default_vault_root(repo), PROVIDER, task_id)
    glb = layout.vault_dir / "model.glb"
    out = {"vault_dir": layout.vault_dir.as_posix(), "complete": layout.is_complete(), "verified": False, "glb": glb.as_posix(), "problems": []}
    if not layout.vault_dir.is_dir():
        out["problems"].append("no vault directory for task %s" % task_id)
        return out
    if not out["complete"]:
        out["problems"].append("the vault directory is not complete (no provenance.json): the download never finished")
    ver = V.verify_vault(layout)
    out["verified"] = bool(ver.get("verified"))
    out["problems"] += list(ver.get("reasons") or [])
    if glb.is_file():
        out.update({"sha256": _sha(glb), "bytes": glb.stat().st_size})
        listed = ((_jload(layout.checksums_path) or {}).get("files") or {}).get("model.glb") or {}
        if listed.get("sha256") != out["sha256"]:
            out["problems"].append("model.glb does not hash to the sha256 its vault manifest records")
    else:
        out["problems"].append("model.glb is missing from the vault")
    out["validation"] = _jload(layout.vault_dir / "glb_validation.json")
    out["provenance"] = _jload(layout.provenance_path)
    return out


def product_binds(repo, product, task_id, glb_sha256):
    """True when the product's own PROJECT.json names this task id or this GLB sha256 among its sources, or its source-authority registry resolves to exactly this task and file
    (a model of another avatar is never imported under this product's name)."""
    p = Path(repo) / "avatar-projects" / product / "PROJECT.json"
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return False
    if task_id in text or (bool(glb_sha256) and glb_sha256 in text):
        return True
    try:                                                                  # ...or its source-authority registry binds exactly this task and file (avatar-projects/<product>/generation/source-authority.jsonl)
        from factory import source_authority as SA
        res = SA.resolve(product, repo_root=repo)
        return res.get("meshy_task_id") == task_id and bool(glb_sha256) and res.get("glb_sha256") == glb_sha256
    except Exception:  # noqa: BLE001  -- no registry, or one that does not resolve, binds nothing
        return False


def intake_dir(repo, product, task_id, glb_sha256):
    return builds(repo) / "_intake" / product / task_id / glb_sha256[:12]


def receipt_of(repo, product, task_id, glb_sha256):
    d = intake_dir(repo, product, task_id, glb_sha256)
    r = _jload(d / "receipt.json")
    if not isinstance(r, dict) or r.get("schema") != SCHEMA:
        return None
    blend = Path((r.get("out_blend") or {}).get("path") or "")
    r["intact"] = bool(r.get("state") == "IMPORTED" and blend.is_file() and _sha(blend) == (r.get("out_blend") or {}).get("sha256") and (r.get("glb") or {}).get("sha256") == glb_sha256)
    return r


def status(repo, product, task_id):
    """Where this task stands and what happens next.  Never submits, polls or downloads.
    next: IMPORT | ALREADY_IMPORTED | OPERATOR_POLL_DOWNLOAD (submitted, not vaulted: the operator route `af-meshy` polls and downloads; resuming never submits again) | OPERATOR_RECONCILE (a submit whose
    outcome is unknown: the ledger's reconcile decides; never a second purchase) | NOT_SUBMITTED | ASSETS_EXPIRED | REFUSED | FAILED_REMOTE | UNKNOWN_TASK | VAULT_PROBLEM | WRONG_PRODUCT"""
    slot = ledger_slot(repo, task_id)
    asset = vault_asset(repo, task_id)
    out = {"schema": SCHEMA, "product": product, "provider": PROVIDER, "task_id": task_id, "ledger": slot, "vault": {k: asset.get(k) for k in ("vault_dir", "complete", "verified", "sha256", "bytes", "problems")}}
    state = (slot or {}).get("state")
    if asset.get("complete") and asset.get("verified") and asset.get("sha256") and not asset["problems"]:
        if not product_binds(repo, product, task_id, asset["sha256"]):
            out["next"] = "WRONG_PRODUCT"
            out["why"] = "avatar-projects/%s/PROJECT.json names neither this task id nor this model's sha256" % product
            return out
        rec = receipt_of(repo, product, task_id, asset["sha256"])
        out["receipt"] = ({k: rec.get(k) for k in ("state", "review", "out_blend", "imported_utc", "intact")} if rec else None)
        out["next"] = "ALREADY_IMPORTED" if (rec and rec["intact"]) else "IMPORT"
        return out
    if slot is None and not Path(asset["vault_dir"]).is_dir():
        out["next"] = "UNKNOWN_TASK"
        out["why"] = "no ledger slot and no vault directory name this task"
    elif state in NEXT and state != "VAULTED":
        out["next"] = NEXT[state]
    elif state and state != "VAULTED":
        out["next"] = "OPERATOR_POLL_DOWNLOAD"
    else:
        out["next"] = "VAULT_PROBLEM"
        out["why"] = "; ".join(asset["problems"]) or "the vault is not complete"
    return out


def generate(*_a, **_k):
    """There is no paid path here, on purpose.  A generation is prepared, authorized, submitted once, polled and downloaded by the existing campaign route (`af-meshy`: provider + ledger + spendgate.PaidRun),
    which is the only code that may reach Meshy; this intake takes over when the task is VAULTED.  Calling this always refuses."""
    raise IntakeRefused("the intake never submits a generation: a paid task needs a bounded spend authorization and goes through the campaign ledger (af-meshy); give this intake the vaulted task id instead")


def expected_from_vault(asset):
    """What the import must reproduce, from the vault's own validation of the file: vertex and triangle counts, the bounding box carried through the documented glTF -> Blender axis map (x, y, z) -> (x, -z, y),
    and the number of embedded images."""
    v = asset.get("validation") or {}
    bbox = v.get("bbox")
    exp = {"vertices": v.get("vertices"), "triangles": v.get("faces"), "images": ((v.get("textures") or {}).get("embedded_images") if isinstance((v.get("textures") or {}).get("embedded_images"), int) else None)}
    if isinstance(bbox, list) and len(bbox) == 2:
        (x0, y0, z0), (x1, y1, z1) = bbox
        exp["bounds_blender"] = [[x0, -z1, y0], [x1, -z0, y1]]
    return exp


def import_problems(report, expected, tolerance=1e-4):
    """Why an import is NOT a faithful copy of the vaulted file ([] when it is): geometry counts, bounds, unit scale, object transforms, materials and textures."""
    probs = []
    if report.get("unit_system") != "METRIC" or abs(float(report.get("unit_scale", 0)) - 1.0) > 1e-9:
        probs.append("the scene is not metric at scale 1.0")
    objs = report.get("objects") or []
    meshes = [o for o in objs if o.get("type") == "MESH"]
    if not meshes:
        probs.append("no mesh object was imported")
    if expected.get("vertices") is not None and sum(o.get("vertices", 0) for o in meshes) != expected["vertices"]:
        probs.append("vertex count %d differs from the file's %d" % (sum(o.get("vertices", 0) for o in meshes), expected["vertices"]))
    if expected.get("triangles") is not None and sum(o.get("triangles", 0) for o in meshes) != expected["triangles"]:
        probs.append("triangle count %d differs from the file's %d" % (sum(o.get("triangles", 0) for o in meshes), expected["triangles"]))
    for o in objs:
        if any(abs(float(s) - 1.0) > 1e-6 for s in (o.get("scale") or [1, 1, 1])):
            probs.append("object %s was imported with a non-unit scale %s (nothing may be resized at intake)" % (o.get("name"), o.get("scale")))
    if expected.get("bounds_blender") and report.get("bounds"):
        for a, b in zip(sum(expected["bounds_blender"], []), sum(report["bounds"], [])):
            if abs(float(a) - float(b)) > tolerance:
                probs.append("bounds %s differ from the file's bounds through the axis map %s" % (report["bounds"], expected["bounds_blender"]))
                break
    mats = report.get("materials") or []
    if any(o.get("material_slots", 0) == 0 for o in meshes):
        probs.append("a mesh arrived with no material")
    imgs = [i for m in mats for i in (m.get("images") or [])]
    if expected.get("images") is not None and len({i.get("sha256") or i.get("name") for i in imgs}) < expected["images"]:
        probs.append("%d texture image(s) arrived, the file embeds %d" % (len({i.get('sha256') or i.get('name') for i in imgs}), expected["images"]))
    if any(not i.get("packed") or not i.get("size") or min(i["size"]) <= 0 for i in imgs):
        probs.append("a texture image is not packed or has no pixels")
    if report.get("collection_objects") is not None and report["collection_objects"] != len(objs):
        probs.append("%d object(s) in the intake collection, %d imported" % (report["collection_objects"], len(objs)))
    return probs


def part_scans(repo, product, task_id):
    """The source_comparison_intake step of this intake: identify and scan every body part the avatar declares, in the original vaulted file, with no application
    (factory.generation.part_scan.intake_scans).  {region: {state SCANNED | REUSED | FAILED, ...}}; {} for an avatar that declares none.  Never raises: a scan that cannot be made is
    reported here and keeps that region's request with the Lead (approval readiness reads the requirement itself), it does not undo a verified import."""
    try:
        from factory.generation import part_scan
        return part_scan.intake_scans(repo, product, task_id)
    except Exception as exc:  # noqa: BLE001
        return {"_error": "%s: %s" % (type(exc).__name__, str(exc)[:300])}


def _default_runner(repo, job_path):
    from factory.avatar import blender_lock as BL
    from factory.blender_locator import locate_blender
    exe = locate_blender(Path(repo) / "config/factory.toml").exe
    cmd = [str(exe), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(Path(repo) / IMPORT_SCRIPT), "--", str(job_path)]
    r = BL.run_registered(cmd, "meshy-intake-import", repo_root=repo, wait=True, capture_output=True, text=True, cwd=str(repo))     # the capacity-one Blender queue: a held lease means this waits (bounded) or refuses
    return {"returncode": r.returncode, "tail": ((r.stdout or "") + (r.stderr or ""))[-600:]}


def import_asset(repo, product, task_id, *, runner=None):
    """Import the vaulted model of `task_id` into a new working blend for `product`, once.  Returns the receipt (state IMPORTED, or reused: True for an earlier intact import).  Raises IntakeRefused -- and
    leaves no receipt, no blend and no change anywhere -- when the task is not vaulted and verified, belongs to another product, or the import does not reproduce the file."""
    repo = Path(repo)
    st = status(repo, product, task_id)
    if st["next"] == "ALREADY_IMPORTED":
        rec = receipt_of(repo, product, task_id, st["vault"]["sha256"])
        return {**rec, "reused": True, "part_scans": part_scans(repo, product, task_id)}          # a resume: the import is not repeated; the owed part scans are run or reused
    if st["next"] != "IMPORT":
        raise IntakeRefused("task %s cannot be imported for %s: %s%s" % (task_id, product, st["next"], (" (%s)" % st["why"]) if st.get("why") else ""))
    asset = vault_asset(repo, task_id)
    glb, glb_sha = Path(asset["glb"]), asset["sha256"]
    d = intake_dir(repo, product, task_id, glb_sha)
    stamp, k = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), 0
    work = d.with_name(d.name + ".work-%s" % stamp)               # the job runs in a work directory; only a verified import is published as the intake directory
    while work.exists():
        k += 1
        work = d.with_name(d.name + ".work-%s-%d" % (stamp, k))
    work.mkdir(parents=True, exist_ok=False)
    job = {"schema": SCHEMA, "product": product, "provider": PROVIDER, "task_id": task_id, "glb": glb.as_posix(), "glb_sha256": glb_sha, "out_blend": (work / "intake.blend").as_posix(),
           "report": (work / "import-report.json").as_posix(), "collection": "INTAKE_%s" % task_id[:8], "gltf_flags": GLTF_FLAGS}
    (work / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    res = (runner or _default_runner)(repo, work / "job.json")
    report = _jload(work / "import-report.json")
    blend = work / "intake.blend"
    problems = []
    if res.get("returncode") != 0 or not isinstance(report, dict) or not blend.is_file():
        problems.append("the Blender import did not complete: %s" % str(res.get("tail", ""))[-300:])
    else:
        if _sha(glb) != glb_sha:
            problems.append("the vaulted file changed during the import")
        if report.get("glb_sha256") != glb_sha:
            problems.append("the importer read another file than the vaulted one")
        problems += import_problems(report, expected_from_vault(asset))
    if problems:
        (work / "REJECTED.json").write_text(json.dumps({"schema": SCHEMA, "state": "IMPORT_REJECTED", "problems": problems, "job": job}, indent=1), encoding="utf-8")
        raise IntakeRefused("the import of %s was rejected and is not published (%s): %s" % (task_id, work.as_posix(), "; ".join(problems)[:600]))
    if d.exists():
        raise IntakeRefused("an intake directory already exists for this task and file (%s) but its receipt is not intact; it is not overwritten" % d.as_posix())
    work.rename(d)                                                # publish: one rename, after verification
    prov = asset.get("provenance") or {}
    receipt = {"schema": SCHEMA, "state": "IMPORTED", "review": "REVIEW_REQUIRED", "product": product, "provider": PROVIDER, "task_id": task_id,
               "glb": {"path": glb.as_posix(), "sha256": glb_sha, "bytes": asset.get("bytes")},
               "source": {"campaign_id": prov.get("campaign_id"), "slot_id": prov.get("slot_id"), "endpoint": prov.get("endpoint"), "policy": (prov.get("policy") or {}).get("policy_id"),
                          "model_ids": prov.get("model_ids"), "reference_pack_digest": ((prov.get("reference") or {}).get("pack_digest") or (prov.get("reference") or {}).get("reference_pack_digest")),
                          "provenance_sha256": _sha(Path(asset["vault_dir"]) / "provenance.json") if (Path(asset["vault_dir"]) / "provenance.json").is_file() else None},
               "importer": {"blender": report.get("blender_version"), "gltf_importer": report.get("gltf_importer_version"), "flags": GLTF_FLAGS, "script": IMPORT_SCRIPT,
                            "script_sha256": _sha(repo / IMPORT_SCRIPT) if (repo / IMPORT_SCRIPT).is_file() else None},
               "transform": {"unit_system": report.get("unit_system"), "unit_scale": report.get("unit_scale"), "axis_map": "glTF (x, y, z) -> Blender (x, -z, y); UV (u, v) -> (u, 1 - v)",
                             "applied_scale": 1.0, "origin": "as authored in the file (nothing recentred)", "upstream_auto_size": "not used"},
               "inventory": {"objects": report.get("objects"), "materials": report.get("materials"), "bounds": report.get("bounds"), "collection": job["collection"]},
               "checks": {"against": "the vault's own validation of model.glb", "expected": expected_from_vault(asset), "problems": []},
               "out_blend": {"path": (d / "intake.blend").as_posix(), "sha256": _sha(d / "intake.blend")}, "imported_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "not": "a rig, an approval, a candidate or a runtime verdict; nothing was remeshed, rerigged, repainted or resized"}
    (d / "receipt.json").write_text(json.dumps(receipt, indent=1), encoding="utf-8")
    return {**receipt, "reused": False, "part_scans": part_scans(repo, product, task_id)}
