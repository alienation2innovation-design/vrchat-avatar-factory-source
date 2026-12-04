"""Fail-closed REGIONAL-AUTHORITY composition check.

Why (2026-10-11): the candidate04 preview applied the exact reviewed clothing, but on candidate04's OWN mesh, whose hands are legacy geometry, so it did not show the approved Lord Z hands.  Gary rejected it as a whole-character preview.  An
appearance authority (candidate04: MATERIAL_APPEARANCE_ONLY) had silently become the geometry of the whole avatar.

The rule, declared per product in `PROJECT.json#/regional_authority`:
  * every region has exactly ONE authority (hands, wrists, cuffs and every non-clothing object: the pinned geometry base; clothing appearance: the exact reviewed appearance candidate's replayed maps);
  * selecting an appearance authority may never replace geometry outside its authorized material domains;
  * a WHOLE-AVATAR preview must prove every region resolves to its current authority, or it must label itself PARTIAL, state why, and is then refused for any Gary approval or production designation.

Proof is by re-hash and by a geometry digest of the EXACT previewed file (blender_scripts/qa/lordz_geometry_digest.py) compared with the digest pinned for the geometry base.  This module reads files and compares; it writes nothing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEMA = "af-composition/1"
KINDS = ("WHOLE_AVATAR", "PARTIAL")
DIGEST_KEYS = ("hands_wrists", "cuffs", "non_body_objects")
AUTHORITIES = ("geometry_base", "exact_appearance_candidate")


class RegionalAuthorityRefused(RuntimeError):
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
        return json.loads(f.read_text("utf-8")).get("regional_authority") or None
    except (OSError, ValueError, AttributeError):
        return None


def _file_problem(root: Path, rel: str, want: str, what: str) -> str | None:
    p = root / rel
    if not p.is_file():
        return f"{what} is missing: {rel}"
    if _sha(p) != want:
        return f"{what} no longer hashes to {want[:12]}: {rel}"
    return None


def _pinned_digest(root: Path, pol: dict):
    gd = pol["geometry_base"]["geometry_digest"]
    bad = _file_problem(root, gd["path"], gd["sha256"], "the pinned geometry-base digest")
    if bad:
        raise RegionalAuthorityRefused(bad)
    pin = json.loads((root / gd["path"]).read_text("utf-8"))
    if pin.get("blend_file_sha256") != pol["geometry_base"]["sha256"]:
        raise RegionalAuthorityRefused("the pinned digest was not computed on the declared geometry base")
    return pin


def composition_problems(repo_root, product, comp, *, candidate_sha256=None) -> list:
    """Reasons `comp` (a preview's composition declaration) is not a valid statement about the previewed file.  Empty when the product declares no regional authority."""
    root = Path(repo_root)
    pol = policy(root, product)
    if pol is None:
        return []
    if not isinstance(comp, dict) or comp.get("schema") != SCHEMA:
        return ["no `composition` declaration: a preview of this product must declare WHOLE_AVATAR (with proofs) or label itself PARTIAL"]
    kind = comp.get("kind")
    if kind not in KINDS:
        return [f"composition kind {kind!r} is not one of {list(KINDS)}"]
    out = []
    if kind == "PARTIAL":
        if not str(comp.get("label", "")).startswith("PARTIAL"):
            out.append("a PARTIAL composition must carry a label beginning 'PARTIAL'")
        if not comp.get("partial_reasons"):
            out.append("a PARTIAL composition must say why it is partial")
        if comp.get("approval") != "REFUSED":
            out.append("a PARTIAL composition must declare approval REFUSED")
        return out
    # ------------------------------------------------------------------ WHOLE_AVATAR: every region proved
    if comp.get("approval") not in ("NOT_APPROVED",):
        out.append("a WHOLE_AVATAR composition declares approval NOT_APPROVED (approval is Gary's, recorded elsewhere)")
    gr = pol.get("garment_rebuild") or {}
    if pol.get("rejected_garment_authorities") and gr.get("status") != "COMPLETE":
        out.append("garments: the legacy clothing and both cuffs were REJECTED (Gary, 2026-10-11) and the rebuilt garments are not all COMPLETED_GARMENT: a WHOLE_AVATAR composition is refused; label the preview PARTIAL "
                   "(a texture region or an extracted body shell never satisfies a garment: factory/avatar/garment_construction.py)")
    try:
        pin = _pinned_digest(root, pol)
    except RegionalAuthorityRefused as exc:
        return out + [str(exc)]
    gb = pol["geometry_base"]
    for what, spec in (("geometry base", gb), ("hand/wrist provenance", pol["hand_wrist_provenance"])):
        bad = _file_problem(root, spec["path"], spec["sha256"], what)
        if bad:
            out.append(bad)
    if (comp.get("geometry_base") or {}).get("sha256") != gb["sha256"]:
        out.append("composition.geometry_base is not the declared geometry base")
    if (comp.get("hand_wrist_provenance") or {}).get("sha256") != pol["hand_wrist_provenance"]["sha256"]:
        out.append("composition.hand_wrist_provenance is not the declared approved hand/wrist candidate")
    # --- regions: every required region present and resolving to its policy authority
    regions = comp.get("regions") or {}
    for name in pol["required_for_whole_avatar"]:
        want = "exact_appearance_candidate" if name == "clothing" else pol["regions"][name]["geometry"]
        if name not in regions:
            out.append(f"region {name} is not resolved: a WHOLE_AVATAR composition must contain every current regional authority")
        elif regions[name] not in AUTHORITIES:
            out.append(f"region {name} names unknown authority {regions[name]!r}")
        elif regions[name] != want:
            out.append(f"region {name} resolves to {regions[name]!r}; its authority is {want!r}")
    # --- the digest record of the EXACT previewed file
    rec = comp.get("digest_record") or {}
    dp = (rec.get("path") or "")
    p = Path(dp)
    if not p.is_file() or _sha(p) != rec.get("sha256"):
        return out + ["composition.digest_record is missing or does not hash to its declared sha256"]
    dg = json.loads(p.read_text("utf-8"))
    if candidate_sha256 is not None and dg.get("blend_file_sha256") != candidate_sha256:
        out.append("the geometry digest was not computed on the previewed candidate's bytes")
    from_script = Path(__file__).resolve().parents[2] / "blender_scripts/qa/lordz_geometry_digest.py"   # the tool this code ships with
    if dg.get("digest_script_sha256") != _sha(from_script):
        out.append("the geometry digest was not produced by the current digest tool")
    if dg.get("blend_file_sha256") == (policy_appearance_blend(root, product) or ""):
        out.append("the previewed file IS the appearance candidate's own blend: a MATERIAL_APPEARANCE_ONLY authority is not whole-avatar geometry")
    for k in DIGEST_KEYS:
        if dg.get(k) != pin.get(k):
            out.append(f"geometry of region {k} differs from the geometry base")
    if dg.get("whole_geometry_sha256") != pin.get("whole_geometry_sha256"):
        out.append("whole-file geometry digest differs from the geometry base: an appearance authority replaced geometry")
    # --- materials: only authorized domains may differ, and everything else must equal the pin
    authorized = set()
    for sc in pol["appearance_scopes"].values():
        authorized |= set(sc["authorized_material_domains"])
    mats, pmats = dg.get("materials") or {}, pin.get("materials") or {}
    changed = {m for m in set(mats) | set(pmats) if mats.get(m) != pmats.get(m)}
    for m in sorted(changed):
        if m not in authorized:
            out.append(f"material {m} differs from the geometry base but is outside every authorized appearance domain")
    for m in pol["unchanged_materials"]:
        if mats.get(m) != pmats.get(m):
            out.append(f"material {m} must be unchanged")
    # --- the appearance side: exact candidate binding + the replay that put it on this geometry
    from factory.avatar import appearance_authority as AA
    try:
        live = AA.exact_binding(root, product)
    except AA.AppearanceAuthorityRefused as exc:
        return out + [str(exc)]
    ap = comp.get("appearance") or {}
    out += AA.problems(root, product, {"appearance_binding": ap.get("binding")})
    rp = ap.get("replay") or {}
    rf = Path(rp.get("path") or "")
    if not rf.is_file() or _sha(rf) != rp.get("sha256"):
        return out + ["composition.appearance.replay is missing or does not hash to its declared sha256"]
    replay = json.loads(rf.read_text("utf-8"))
    auth = replay.get("authority") or {}
    mf = json.loads((root / AA.policy(root, product)["manifest"]).read_text("utf-8"))["files"]
    if auth.get("manifest_sha256") != (live or {}).get("manifest_sha256"):
        out.append("the replay was not made from the live exact appearance candidate manifest")
    for field, key in (("author_py", "author_py"), ("projection_json", "projection_json"), ("art_sha256", "art")):
        if auth.get(field) != mf[key]["sha256"]:
            out.append(f"the replay's {field} is not the preserved candidate04 authoring input")
    outputs = {k: v.get("sha256") for k, v in (replay.get("outputs") or {}).items() if isinstance(v, dict) and v.get("sha256")}
    produced = set(outputs.values())
    pin_images = {e.split("|")[1][5:] for m in changed & authorized for e in pmats.get(m, []) if e.split("|")[1].startswith("file:")}
    for m in sorted(changed & authorized):
        for e in mats.get(m, []):
            name, h = e.split("|")[0], e.split("|")[1]
            if not h.startswith("file:") or (h[5:] not in produced and h[5:] not in pin_images):
                out.append(f"material {m} image {name} is neither a replay output nor the geometry base's own texture")
    base = Path(rf).parent
    for k, h in outputs.items():
        f = base / k
        if f.is_file() and _sha(f) != h:
            out.append(f"replay output {k} no longer hashes to its record")
    return out


def policy_appearance_blend(root, product):
    try:
        from factory.avatar import appearance_authority as AA
        return (AA.policy(root, product) or {}).get("candidate_blend_sha256")
    except Exception:
        return None


def partial_composition(reasons, label="PARTIAL AUTHORITY - NOT A WHOLE-CHARACTER PREVIEW") -> dict:
    """The honest declaration for a preview that does not contain every current regional authority: labelled, reasoned, refused for any approval."""
    return {"schema": SCHEMA, "kind": "PARTIAL", "label": label, "partial_reasons": list(reasons), "approval": "REFUSED"}


def require_preview(repo_root, product, ident) -> None:
    """Called by the live-preview publisher: a preview of a product with regional authority must carry a valid composition (WHOLE_AVATAR proved, or PARTIAL labelled)."""
    probs = composition_problems(repo_root, product, ident.get("composition"), candidate_sha256=ident.get("candidate_sha256"))
    if probs:
        raise RegionalAuthorityRefused("regional authority: " + "; ".join(probs))


def approval_problems(repo_root, product, candidate_sha256) -> list:
    """Reasons a Gary approval / production designation of these bytes is refused: a preview of them declared itself PARTIAL (or none ever proved WHOLE_AVATAR)."""
    pol = policy(repo_root, product)
    if pol is None or not candidate_sha256:
        return []
    from factory.avatar import livepreview as lp
    seen = [r for r in lp.previews(repo_root, product) if (r.get("identity") or {}).get("candidate_sha256") == candidate_sha256]
    partial = [r["preview_id"] for r in seen if ((r["identity"].get("composition") or {}).get("kind") == "PARTIAL")]
    if partial:
        return [f"{candidate_sha256[:12]} was previewed as PARTIAL ({', '.join(partial)}): a partial-authority composition cannot be approved or designated"]
    return []


# --------------------------------------------------------------------------- preservation of completed parts (audit 2026-11-05)
# A job may change ONLY what it was authorized to change: a component, a data type inside it, and (for per-vertex data) the exact rows.  "hand_left is mutable" is not a scope: a weights-only repair of 14 rows must
# leave every position, polygon, UV, material, normal and shape key unchanged -- inside the left hand too -- and every other weight row identical.  The comparison is recomputed from the two files
# (tools/phase/component_digest.compare); nothing here reads what a writer says it changed.
SCOPE_ROWS_ALL = "all"


def scope_problems(mutable_scope, known_components=None):
    """Malformed scope entries: every entry names a component, at least one known data type, and rows that are "all" or {object: [vertex ids]}."""
    from tools.phase.component_digest import DATA_TYPES
    probs = []
    if not isinstance(mutable_scope, (list, tuple)):
        return ["mutable_scope must be a list of {component, data_types, rows}"]
    for i, e in enumerate(mutable_scope):
        if not isinstance(e, dict) or not e.get("component"):
            probs.append("scope entry %d names no component" % i)
            continue
        if known_components is not None and e["component"] not in known_components:
            probs.append("scope entry %d names an unknown component %r" % (i, e["component"]))
        types = e.get("data_types") or []
        if not types or any(t not in DATA_TYPES for t in types):
            probs.append("scope entry %d (%s): data_types must be a non-empty subset of %s" % (i, e["component"], list(DATA_TYPES)))
        rows = e.get("rows", None)
        if rows != SCOPE_ROWS_ALL and not (isinstance(rows, dict) and all(isinstance(v, (list, tuple)) for v in rows.values())):
            probs.append("scope entry %d (%s): rows must be \"all\" or {object: [vertex ids]}" % (i, e["component"]))
    return probs


def preservation_problems(comparison, mutable_scope):
    """[] when every difference between the two candidates lies inside the authorized scope; otherwise one line per part / data type / rows that changed without authorization.
    `comparison` is tools/phase/component_digest.compare(before, after, membership); `mutable_scope` is the job's [{component, data_types, rows}]."""
    comps = comparison.get("components") or {}
    probs = scope_problems(mutable_scope or [], set(comps))
    if probs:
        return probs
    allowed = {}
    for e in mutable_scope or []:
        for t in e["data_types"]:
            cur = allowed.get((e["component"], t))
            rows = e["rows"]
            if cur == SCOPE_ROWS_ALL or rows == SCOPE_ROWS_ALL:
                allowed[(e["component"], t)] = SCOPE_ROWS_ALL
            else:
                merged = {o: set(v) for o, v in (cur or {}).items()}
                for o, v in rows.items():
                    merged.setdefault(o, set()).update(int(x) for x in v)
                allowed[(e["component"], t)] = merged
    for cid in sorted(comps):
        for t, f in comps[cid].items():
            if f.get("identical"):
                continue
            what = "; ".join(f.get("detail") or []) or "changed"
            ok = allowed.get((cid, t))
            if ok is None:
                probs.append("%s: %s changed outside the authorized scope (%d rows): %s" % (cid, t, f.get("row_count", 0), what))
            elif ok != SCOPE_ROWS_ALL:
                extra = {o: sorted(set(r) - ok.get(o, set())) for o, r in (f.get("rows") or {}).items()}
                extra = {o: r for o, r in extra.items() if r}
                if extra:
                    n = sum(len(r) for r in extra.values())
                    first = ", ".join("%s %s" % (o, r[:8]) for o, r in sorted(extra.items()))
                    probs.append("%s: %s changed in %d rows the job did not name (%s): %s" % (cid, t, n, first, what))
    for name in comparison.get("objects_added") or []:
        probs.append("object %s was added; no scope authorizes a new object" % name)
    for name in comparison.get("objects_removed") or []:
        probs.append("object %s was removed" % name)
    topo_ok = {o for (cid, t), v in allowed.items() if t == "topology" for o in (comparison.get("component_objects") or {}).get(cid, [])}
    for name, ids in (comparison.get("new_vertices") or {}).items():
        if ids and name not in topo_ok:
            probs.append("%s: %d new vertices, and no scope entry authorizes a topology change in that object" % (name, len(ids)))
    return probs
