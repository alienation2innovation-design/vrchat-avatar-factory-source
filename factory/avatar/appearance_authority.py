"""Fail-closed APPEARANCE-AUTHORITY gate: when a project has an EXACT REVIEWED appearance candidate, a preview or writer that touches appearance must bind that candidate's and its materials' hashes, and may not substitute a motif
name, a swatch, a tile, a scale or any synthesized approximation.

Why (2026-10-11): Lord Z's reviewed Astral Diamond candidate (candidate04) existed and was recoverable, but a preview was built from the motif tile with a hue mask and invented scales; Gary rejected it ("looks nothing like the original
candidate").  A motif name or tile is not the reviewed design.

The exact candidate is declared in the project's `appearance_policy.exact_appearance_candidate` (manifest path + sha256).  The manifest pins the candidate blend, the five material maps, the authoring record and the Unity FBX/prefab by sha256;
every file is RE-HASHED here on every check.  Nothing in this module writes, regenerates or approximates appearance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

#: keys that declare an appearance SUBSTITUTION or an appearance-touching request; their presence demands the exact binding, and the substitution keys are refused outright
APPEARANCE_KEYS = frozenset({"motif", "motif_name", "swatch", "tile", "tile_period", "periods_m", "scale_m", "hue_mask", "approximation", "synthesized", "diamond", "appearance_binding", "appearance_preview"})
SUBSTITUTION_KEYS = frozenset({"motif_name", "swatch", "tile", "tile_period", "periods_m", "scale_m", "hue_mask", "approximation", "synthesized", "diamond"})


class AppearanceAuthorityRefused(RuntimeError):
    pass


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def policy(repo_root, product) -> dict | None:
    f = Path(repo_root) / "avatar-projects" / str(product) / "PROJECT.json"
    try:
        return (json.loads(f.read_text("utf-8")).get("appearance_policy") or {}).get("exact_appearance_candidate")
    except (OSError, ValueError, AttributeError):
        return None


def exact_binding(repo_root, product) -> dict | None:
    """The live binding a preview or writer must carry, or None when the project has no exact reviewed appearance candidate.  Raises when the declared candidate cannot be verified NOW."""
    pol = policy(repo_root, product)
    if not pol:
        return None
    root = Path(repo_root)
    mf = root / str(pol.get("manifest") or "")
    if not mf.is_file() or _sha(mf) != pol.get("manifest_sha256"):
        raise AppearanceAuthorityRefused("the exact appearance candidate's manifest is missing or does not hash to the project's policy")
    doc = json.loads(mf.read_text("utf-8"))
    bad = []
    for key, f in (doc.get("files") or {}).items():
        p = root / f["vault_path"]
        if not p.is_file():
            bad.append(f"{key}: {f['vault_path']} is missing")
        elif _sha(p) != f["sha256"]:
            bad.append(f"{key}: {f['vault_path']} no longer hashes to {f['sha256'][:12]}")
    if bad:
        raise AppearanceAuthorityRefused("the exact appearance candidate does not verify: " + "; ".join(bad))
    if doc.get("candidate_blend_sha256") != pol.get("candidate_blend_sha256") or doc.get("material_maps") != pol.get("material_maps"):
        raise AppearanceAuthorityRefused("the manifest's candidate or material hashes differ from the project's appearance policy")
    return {"manifest_sha256": pol["manifest_sha256"], "candidate_blend_sha256": doc["candidate_blend_sha256"], "material_maps": dict(doc["material_maps"]), "authoring": dict(doc["authoring"]),
            "unity_fbx_sha256": doc["unity_fbx_sha256"], "unity_prefab_sha256": doc["unity_prefab_sha256"]}


def _keys(obj, depth=0) -> set:
    out = set()
    if depth > 12:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(str(k).lower())
            out |= _keys(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            out |= _keys(v, depth + 1)
    return out


def touches_appearance(obj) -> bool:
    return bool(_keys(obj) & APPEARANCE_KEYS)


def problems(repo_root, product, obj) -> list:
    """Reasons `obj` (a preview identity or a writer job) may not touch appearance.  Empty when the project has no exact candidate or `obj` does not touch appearance."""
    try:
        live = exact_binding(repo_root, product)
    except AppearanceAuthorityRefused as exc:
        return [str(exc)] if touches_appearance(obj) else []
    if live is None or not touches_appearance(obj):
        return []
    out = []
    ks = _keys(obj)
    subs = sorted(ks & SUBSTITUTION_KEYS)
    if subs:
        out.append(f"substitution keys {subs}: a motif name, swatch, tile, scale, hue mask or synthesized approximation may not stand in for the exact reviewed appearance candidate")
    got = obj.get("appearance_binding") if isinstance(obj, dict) else None
    if not isinstance(got, dict):
        out.append("no `appearance_binding`: an appearance preview or writer must bind the exact candidate and material hashes")
    else:
        for field in ("manifest_sha256", "candidate_blend_sha256", "material_maps", "authoring", "unity_fbx_sha256", "unity_prefab_sha256"):
            if got.get(field) != live[field]:
                out.append(f"appearance_binding.{field} is not the live exact candidate's")
        extra = sorted(set(got) - set(live))
        if extra:
            out.append(f"appearance_binding carries unknown fields {extra}")
    return out


def require(repo_root, product, obj, *, where) -> None:
    p = problems(repo_root, product, obj)
    if p:
        raise AppearanceAuthorityRefused(f"{where}: " + "; ".join(p))
