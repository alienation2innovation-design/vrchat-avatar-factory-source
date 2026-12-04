"""COMPONENT-authority checks for the universal baseline gate (legacy component-built avatars such as Lord Z).  Pure host logic; imported by ``factory.avatar.carrier_baseline``.

Nothing here is an exemption and nothing is a visual PASS.  It supplies three live joins:

  authority_check      the hash-bound component authority manifest (``af-component-baseline-authority/2``) against the LIVE project package.  The REQUIRED source set is DERIVED from the project (the 3D sources of
                       its non-historical geometry writers, its 3D ``role: component`` sources), every one of which must be in the project's ``source_approval``; the manifest may add approved sources but can never
                       omit a required one.  The target is the project's rank-1 target.  Every required region (head, body, arms, hands, garments, ornaments) must map to a manifest source or to a declared, bounded transition.
  attribution_problems the reproducible ATTRIBUTION TABLE generated from the written candidate: every face of every object appears in exactly one partition (source or bounded transition); recomputed here from the face
                       ranges, so a scalar ``unattributed_faces: 0`` proves nothing.
  repair_plan_problems the scoped REPAIR PLAN of the constrained REPAIR_BASE_READY state: exact corrective writers (listed in the stage policy), a known-defect inventory and the frozen regions.

All malformed types fail closed (a problem string, never an exception)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

COMPONENT_SCHEMA = "af-component-baseline-authority/2"
ATTRIBUTION_SCHEMA = "af-component-attribution/1"
REPAIR_PLAN_SCHEMA = "af-component-repair-plan/1"
COVERAGE_SCHEMA = "af-component-coverage/1"
REQUIRED_REGIONS = ("head", "body", "arms", "hands", "garments", "ornaments")
TRANSITION_MAX_FRACTION = 0.02            # all declared transition partitions together may hold at most this fraction of the candidate's faces
GEOMETRY_DERIVATIONS = ("EXACT_SOURCE_EXTRACTION", "SOURCE_SURFACE_TRANSFER", "SOURCE_SURFACE_RETOPOLOGY", "TARGET_AUTHORING", "RECIPE_REPLAY", "DIAGNOSTIC_SCENE_ASSEMBLY")
_HEX = set("0123456789abcdef")


def _sha(x) -> bool:
    return isinstance(x, str) and len(x) == 64 and not set(x) - _HEX


def _file_sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _is_str(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def approved_source_ids(project) -> set:
    """The project's applicable source approvals (a dict or a list of dicts, each with ``source_ids``)."""
    sa = project.get("source_approval")
    blocks = [sa] if isinstance(sa, dict) else [b for b in (sa or []) if isinstance(b, dict)]
    return {sid for b in blocks for sid in (b.get("source_ids") or []) if isinstance(sid, str)}


def required_source_ids(project) -> set:
    """DERIVED from the live project package, never chosen by the manifest."""
    src = {s.get("id"): s for s in project.get("sources") or [] if isinstance(s, dict)}
    need = set()
    for w in (project.get("writers") or {}).values():
        if not isinstance(w, dict) or w.get("status") in ("HISTORICAL", "REFUSED") or w.get("derivation") not in GEOMETRY_DERIVATIONS:
            continue
        for sid in list(w.get("source_ids") or []) + list(w.get("appearance_source_ids") or []):
            if isinstance(sid, str) and (src.get(sid) or {}).get("kind") == "3d":
                need.add(sid)
    need |= {sid for sid, s in src.items() if s.get("kind") == "3d" and s.get("role") == "component"}
    # a source the project itself records as a refused or known CANDIDATE is never construction authority: it is neither required nor admissible (authority_check refuses it if a manifest lists it)
    cands = project.get("candidates") or {}
    dead = set(cands.get("all_known", [])) | {x.get("sha256") for x in cands.get("refused", []) if isinstance(x, dict)}
    return {sid for sid in need if src[sid].get("sha256") not in dead}


def schema_problems(doc) -> list:
    """Complete schema validation of the authority manifest; malformed types are problems, not crashes."""
    if not isinstance(doc, dict):
        return ["the authority manifest is not a JSON object"]
    out = []
    if doc.get("schema") != COMPONENT_SCHEMA:
        out.append(f"the authority manifest is not {COMPONENT_SCHEMA}")
    for k in ("product", "lineage", "appearance_target"):
        if not _is_str(doc.get(k)):
            out.append(f"{k} must be a non-empty string")
    if not _sha(doc.get("candidate_sha256")):
        out.append("candidate_sha256 must be a full sha256")
    cs = doc.get("construction_sources")
    if not isinstance(cs, list) or not cs or not all(_is_str(x) for x in cs) or len(set(cs)) != len(cs):
        out.append("construction_sources must be a non-empty list of distinct source ids")
    ce = doc.get("chain_evidence", [])
    if not isinstance(ce, list) or not all(isinstance(e, dict) and _is_str(e.get("path")) and _sha(e.get("sha256")) for e in ce):
        out.append("chain_evidence must be a list of {path, sha256} objects")
    tr = doc.get("transitions", [])
    if not isinstance(tr, list) or not all(isinstance(t, dict) and _is_str(t.get("id")) and t.get("region") in REQUIRED_REGIONS and _is_str(t.get("object")) and _int(t.get("max_faces")) and t["max_faces"] > 0 for t in tr):
        out.append("transitions must be a list of {id, region (a required region), object, max_faces > 0}: an unbounded 'transition' label cannot absorb faces")
    elif len({t["id"] for t in tr}) != len(tr):
        out.append("transition ids must be distinct")
    rg = doc.get("regions")
    if not isinstance(rg, dict) or any(not isinstance(v, dict) or sorted(v) not in (["source"], ["transition"], ["domain"]) or not _is_str(next(iter(v.values()), None)) for v in rg.values()):
        out.append("regions must map each region to exactly {source: id}, {transition: id} or {domain: id}")
    dm = doc.get("texture_embedded_domains", [])
    if not isinstance(dm, list) or not all(_domain_ok(d) for d in dm):
        out.append("texture_embedded_domains must be a list of {id, region (garments or ornaments), object, material, material_slot, uv_set, geometry_source, textures {name: {path, sha256}}}: "
                   "clothing and ornaments painted into a texture are bound to the exact mesh, UV set, material slot and texture hashes; this authorizes material work and claims no separately constructed garment")
    elif len({d["id"] for d in dm}) != len(dm):
        out.append("texture-embedded domain ids must be distinct")
    elif isinstance(rg, dict):
        ids = {d["id"]: d for d in dm}
        for r, v in rg.items():
            if "domain" in v and (v["domain"] not in ids or ids[v["domain"]]["region"] != r):
                out.append(f"region {r!r} maps to domain {v['domain']!r}, which is not declared for that region")
    return out


def _domain_ok(d) -> bool:
    return (isinstance(d, dict) and _is_str(d.get("id")) and d.get("region") in ("garments", "ornaments") and _is_str(d.get("object")) and _is_str(d.get("material")) and _int(d.get("material_slot"))
            and _is_str(d.get("uv_set")) and _is_str(d.get("geometry_source")) and isinstance(d.get("textures"), dict) and bool(d["textures"])
            and all(isinstance(t, dict) and _is_str(t.get("path")) and _sha(t.get("sha256")) for t in d["textures"].values()))


def authority_check(repo_root, product, scope, authority_item, cand_sha) -> tuple:
    """(info, problems).  info = {authority_sha256, component_sources_digest, appearance_target_sha256, sources {id: sha}, transitions {id: spec}, regions}."""
    from factory.avatar import project as P
    from factory.qa import packet_guard as PG
    root = Path(repo_root)
    p = Path(authority_item["path"])
    p = p if p.is_absolute() else root / p
    if not p.is_file():
        return None, [f"the component authority manifest {authority_item['path']} is missing"]
    sha = _file_sha(p)
    out = []
    if sha != authority_item["sha256"]:
        out.append("the component authority manifest changed since the operation")
    try:
        doc = json.loads(p.read_text("utf-8"))
        project = P.load_project(repo_root, product)
    except (ValueError, P.ProjectError) as exc:
        return None, out + [f"the component authority or the project package cannot be read: {exc}"]
    bad = schema_problems(doc)
    if bad:
        return None, out + bad
    if doc["product"] != scope["product"] or doc["lineage"] != scope["lineage"]:
        out.append("the authority manifest is for another product or lineage")
    if doc["candidate_sha256"] != cand_sha:
        out.append("the authority manifest was written for different candidate bytes")
    need = required_source_ids(project)
    if not need:
        out.append("the project package names no applicable 3D construction source: the required component set cannot be derived")
    listed = set(doc["construction_sources"])
    if need - listed:
        out.append(f"the authority omits required component sources {sorted(need - listed)} (derived from the project's writers and component sources; the manifest cannot choose a subset)")
    approved = approved_source_ids(project)
    known = set((project.get("candidates") or {}).get("all_known", []))
    bound, shas, paths = [], {}, {}
    for sid in sorted(listed | need):
        try:
            src = P.source(project, sid)
            if src.get("kind") != "3d":
                out.append(f"construction source {sid!r} is {src.get('kind')}, not 3D")
                continue
            b = P.verify_source(repo_root, src)
        except P.ProjectError as exc:
            out.append(f"construction source {sid!r} cannot be resolved: {exc}")
            continue
        if sid not in approved:
            out.append(f"construction source {sid!r} is not in the project's applicable source_approval")
        if b["sha256"] in known:
            out.append(f"construction source {sid!r} is a recorded candidate, not an approved source")
        ruled = PG.rejection_ruling(repo_root, product, b["sha256"])
        if ruled:
            out.append(f"construction source {sid!r} carries a standing {ruled.get('ruling')} ruling")
        shas[sid] = b["sha256"]
        paths[sid] = b["path"]
        bound.append(f"{sid}:{b['sha256']}")
    # the appearance target is resolved through the CANONICAL rank-one target contract (factory.chronicle.iteration.reference_target), never by list position
    from factory.chronicle import iteration as IT
    tgt_sha, rt = None, None
    policy = project.get("appearance_policy") if isinstance(project.get("appearance_policy"), dict) else None
    motif = ((policy or {}).get("current_motif_authority") or {}).get("sha256") if policy else None
    superseded = set((policy or {}).get("superseded_appearance_sources") or [])
    forbidden = {x.get("sha256") for x in (policy or {}).get("forbidden_appearance_sources", []) if isinstance(x, dict)}
    if doc["appearance_target"] in superseded:
        out.append(f"the appearance target {doc['appearance_target']!r} is an appearance-superseded source: a leaf-bearing source can never be the current appearance authority")
    app_srcs = doc.get("appearance_sources", [])
    if not isinstance(app_srcs, list) or not all(isinstance(x, str) for x in app_srcs):
        out.append("appearance_sources must be a list of source ids")
    elif set(app_srcs) & superseded:
        out.append(f"appearance_sources {sorted(set(app_srcs) & superseded)} are appearance-superseded; they may be construction sources only")
    try:
        rt = IT.reference_target(repo_root, product)
    except IT.IterationError as exc:
        out.append(f"the rank-1 reference contract cannot be honoured: {exc}")
    else:
        if rt is None:
            out.append("the product has no rank-1 reference target contract")
        else:
            if rt.get("lineage_id") not in (None, scope["lineage"]):
                out.append(f"the reference contract is for lineage {rt.get('lineage_id')!r}, not the live {scope['lineage']!r}")
            tsrc = next((s_ for s_ in project.get("sources") or [] if isinstance(s_, dict) and s_.get("id") == doc["appearance_target"]), None)
            if tsrc is None or tsrc.get("sha256") != rt["sha256"]:
                out.append(f"the appearance target {doc['appearance_target']!r} is not the contract's rank-1 target {rt['sha256'][:12]}")
            elif doc["appearance_target"] not in (project.get("targets") or []):
                out.append(f"the appearance target {doc['appearance_target']!r} is not a target of the project package")
            else:
                try:
                    tgt_sha = P.verify_source(repo_root, tsrc)["sha256"]
                except P.ProjectError as exc:
                    out.append(f"appearance target {doc['appearance_target']!r} cannot be resolved: {exc}")
                else:
                    if tgt_sha in forbidden:
                        out.append("the appearance target is a forbidden appearance source (negative control only)")
                    if motif is not None and tgt_sha != motif:
                        out.append("the rank-1 target is not the project's current motif authority (appearance policy)")
                    bound.append(f"{doc['appearance_target']}:{tgt_sha}")
                    bound.append(f"reference-contract:{rt['contract_path']}:{rt['contract_sha256']}")
    trans = {t["id"]: t for t in doc.get("transitions", [])}
    regions = doc["regions"]
    for r in REQUIRED_REGIONS:
        m = regions.get(r)
        if m is None:
            out.append(f"required region {r!r} has no authority: it maps neither to a component source nor to a declared transition")
        elif "source" in m and m["source"] not in listed:
            out.append(f"region {r!r} maps to source {m['source']!r}, which is not a construction source of the authority")
        elif "transition" in m and (m["transition"] not in trans or trans[m["transition"]]["region"] != r):
            out.append(f"region {r!r} maps to transition {m['transition']!r}, which is not declared for that region")
    domains = {}
    for d in doc.get("texture_embedded_domains", []):
        if d["geometry_source"] not in listed:
            out.append(f"texture-embedded domain {d['id']!r} is bound to geometry source {d['geometry_source']!r}, which is not a construction source of the authority")
        for name, t in d["textures"].items():
            f = root / t["path"]
            if not f.is_file() or _file_sha(f) != t["sha256"]:
                out.append(f"texture-embedded domain {d['id']!r}: texture {name} is missing or no longer hashes to its bound sha256")
        domains[d["id"]] = d
    for e in doc.get("chain_evidence", []):
        f = root / e["path"]
        if not f.is_file() or _file_sha(f) != e["sha256"]:
            out.append(f"chain evidence {e['path']} is missing or changed (supporting evidence only)")
    if out:
        return None, out
    digest = hashlib.sha256("\n".join(sorted(bound)).encode("utf-8")).hexdigest()
    return {"authority_sha256": sha, "component_sources_digest": digest, "appearance_target_sha256": tgt_sha, "motif_authority_sha256": motif, "superseded_sources": sorted(superseded), "reference_contract_path": rt["contract_path"], "reference_contract_sha256": rt["contract_sha256"], "sources": shas,
            "source_paths": paths, "transitions": trans, "regions": regions, "domains": domains}, []


def attribution_problems(table, info, cand_sha) -> list:
    """Recompute the attribution from the table's face ranges: exactly-once coverage, bounded transitions, live source identity.  The table's own counters must agree with the recomputation and be zero."""
    if not isinstance(table, dict):
        return ["no attribution table: a scalar unattributed_faces count proves nothing"]
    out = []
    if table.get("schema") != ATTRIBUTION_SCHEMA:
        out.append(f"the attribution table is not {ATTRIBUTION_SCHEMA}")
    if table.get("candidate_sha256") != cand_sha:
        out.append("the attribution table was generated for different candidate bytes")
    objs, parts = table.get("objects"), table.get("partitions")
    if not isinstance(objs, list) or not objs or not all(isinstance(o, dict) and _is_str(o.get("name")) and _int(o.get("faces")) and o["faces"] > 0 for o in objs):
        return out + ["objects must be a non-empty list of {name, faces > 0}"]
    if len({o["name"] for o in objs}) != len(objs):
        return out + ["object names must be distinct"]
    if not isinstance(parts, list) or not parts:
        return out + ["the attribution table has no partitions"]
    faces = {o["name"]: o["faces"] for o in objs}
    total = sum(faces.values())
    if table.get("total_faces") != total:
        out.append(f"total_faces {table.get('total_faces')} is not the sum of the objects' faces {total}")
    seen_ids, covered, trans_faces = set(), {n: [] for n in faces}, 0
    regions_seen = set()
    for pt in parts:
        if not isinstance(pt, dict) or not _is_str(pt.get("id")):
            out.append("a partition is malformed (no id)")
            continue
        pid = pt["id"]
        if pid in seen_ids:
            out.append(f"partition id {pid!r} is duplicated")
        seen_ids.add(pid)
        rngs = pt.get("face_ranges")
        if pt.get("object") not in faces or not isinstance(rngs, list) or not rngs or not all(isinstance(r, list) and len(r) == 2 and _int(r[0]) and _int(r[1]) and 0 <= r[0] < r[1] <= faces.get(pt.get("object"), 0) for r in rngs):
            out.append(f"partition {pid!r} has an unknown object or malformed face ranges")
            continue
        n = sum(r[1] - r[0] for r in rngs)
        if pt.get("face_count") != n:
            out.append(f"partition {pid!r} claims {pt.get('face_count')} faces but its ranges hold {n}")
        if not _sha(pt.get("face_digest")):
            out.append(f"partition {pid!r} has no face digest")
        if pt.get("region") not in REQUIRED_REGIONS:
            out.append(f"partition {pid!r} names no required region")
        regions_seen.add(pt.get("region"))
        if pt.get("kind") == "source" and "deviation_mm" in pt:
            dv, tol = pt.get("deviation_mm"), pt.get("tolerance_mm")
            if not (isinstance(dv, dict) and all(isinstance(dv.get(k), (int, float)) and not isinstance(dv.get(k), bool) for k in ("p99", "max")) and isinstance(tol, (int, float)) and not isinstance(tol, bool) and tol >= 0):
                out.append(f"partition {pid!r} carries a malformed deviation_mm / tolerance_mm")
            elif dv["p99"] > tol:
                out.append(f"partition {pid!r}: the measured deviation from its source (p99 {dv['p99']} mm) exceeds its declared tolerance {tol} mm")
        mu = pt.get("material_uv")
        if not (isinstance(mu, dict) and _is_str(mu.get("material")) and (mu.get("uv") == "IDENTITY" or (isinstance(mu.get("uv"), str) and mu["uv"].startswith("DECLARED:") and len(mu["uv"]) > 9))):
            out.append(f"partition {pid!r} declares no material/UV identity (IDENTITY or DECLARED:<transformation>)")
        covered[pt["object"]] += [(r[0], r[1], pid) for r in rngs]
        if pt.get("kind") == "source":
            if pt.get("source_id") not in info["sources"] or pt.get("source_sha256") != info["sources"].get(pt.get("source_id")):
                out.append(f"partition {pid!r} cites a source that is not a live authority source at its current hash")
            if not _is_str(pt.get("source_identity")):
                out.append(f"partition {pid!r} names no source face/region identity")
            m = info["regions"].get(pt.get("region"))
            if m is not None and "source" in m and m["source"] != pt.get("source_id") and pt.get("kind") == "source":
                out.append(f"partition {pid!r} attributes region {pt.get('region')!r} to source {pt.get('source_id')!r}, but the authority maps it to {m['source']!r}")
        elif pt.get("kind") == "transition":
            spec = info["transitions"].get(pt.get("transition_id"))
            if spec is None or spec["region"] != pt.get("region") or spec["object"] != pt.get("object"):
                out.append(f"partition {pid!r} names a transition that is not declared for this region and object")
            elif n > spec["max_faces"]:
                out.append(f"transition partition {pid!r} holds {n} faces, above its declared bound {spec['max_faces']}")
            trans_faces += n
        else:
            out.append(f"partition {pid!r} is neither a source nor a declared transition")
    union = overlaps = 0
    for name, spans in covered.items():
        spans.sort()
        end = 0
        for a, b, pid in spans:
            if a < end:
                overlaps += min(b, end) - a
            end = max(end, b)
            union += b - a
        # exact coverage per object: sum of lengths minus overlaps must equal the object's faces
    covered_unique = 0
    for name, spans in covered.items():
        cur, tot = 0, 0
        for a, b, _ in sorted(spans):
            a2 = max(a, cur)
            if b > a2:
                tot += b - a2
                cur = b
        covered_unique += tot
    unattributed = total - covered_unique
    if overlaps:
        out.append(f"{overlaps} faces appear in more than one partition")
    if unattributed:
        out.append(f"{unattributed} candidate faces appear in no partition")
    for key, want in (("overlaps", overlaps), ("unattributed_faces", unattributed), ("union_faces", covered_unique)):
        if table.get(key) != want:
            out.append(f"the table's {key} ({table.get(key)}) differs from the recomputation ({want})")
    if trans_faces > TRANSITION_MAX_FRACTION * total:
        out.append(f"transition partitions hold {trans_faces} of {total} faces, above the declared bound {TRANSITION_MAX_FRACTION}")
    doms = table.get("domains", [])
    if not isinstance(doms, list):
        out.append("domains must be a list")
        doms = []
    for dm in doms:
        spec = info.get("domains", {}).get(dm.get("id")) if isinstance(dm, dict) else None
        if spec is None or dm.get("region") != spec["region"] or dm.get("object") not in faces or dm.get("material_slot") != spec["material_slot"] or dm.get("uv_set") != spec["uv_set"]:
            out.append(f"domain entry {dm.get('id') if isinstance(dm, dict) else dm!r} is not a declared texture-embedded domain of the authority on a live object, slot and UV set")
            continue
        if {k: (v or {}).get("sha256") if isinstance(v, dict) else v for k, v in (dm.get("textures") or {}).items()} != {k: t["sha256"] for k, t in spec["textures"].items()}:
            out.append(f"domain {dm['id']!r} does not carry the authority's exact texture hashes")
        if not _sha(dm.get("geometry_digest_sha256")):
            out.append(f"domain {dm['id']!r} carries no geometry digest of its mesh and UV set")
        regions_seen.add(spec["region"])
    missing = set(REQUIRED_REGIONS) - regions_seen
    if missing:
        out.append(f"no partition covers required regions {sorted(missing)}")
    return out


def repair_plan_problems(repo_root, plan_item, info, cand_sha, repair_writers) -> tuple:
    """(plan sha | None, problems, plan doc | None) for the scoped repair plan of the constrained REPAIR_BASE_READY state."""
    root = Path(repo_root)
    p = Path(plan_item["path"])
    p = p if p.is_absolute() else root / p
    if not p.is_file():
        return None, [f"the repair plan {plan_item['path']} is missing"], None
    sha = _file_sha(p)
    out = []
    if sha != plan_item["sha256"]:
        out.append("the repair plan changed since the operation")
    try:
        doc = json.loads(p.read_text("utf-8"))
    except ValueError:
        return sha, out + ["the repair plan is not valid JSON"], None
    if not isinstance(doc, dict) or doc.get("schema") != REPAIR_PLAN_SCHEMA:
        return sha, out + [f"the repair plan is not {REPAIR_PLAN_SCHEMA}"], None
    if doc.get("candidate_sha256") != cand_sha or doc.get("authority_sha256") != info["authority_sha256"]:
        out.append("the repair plan is not bound to this candidate and this component authority")
    writers = doc.get("writers")
    if not isinstance(writers, list) or not writers or not all(_is_str(w) for w in writers):
        out.append("the repair plan names no exact corrective writers")
    else:
        bad = [w for w in writers if w not in repair_writers]
        if bad:
            out.append(f"writers {bad} are not registered corrective repair writers in the stage policy")
    rr, fr = doc.get("repair_regions"), doc.get("frozen_regions")
    if not (isinstance(rr, list) and isinstance(fr, list) and all(x in REQUIRED_REGIONS for x in rr + fr)):
        out.append("repair_regions and frozen_regions must be lists of required regions")
    elif set(rr) & set(fr) or set(rr) | set(fr) != set(REQUIRED_REGIONS) or not rr:
        out.append("the repair and frozen regions must partition the required regions (no overlap, none missing, at least one repair region)")
    aux = doc.get("auxiliary_sources", [])
    if not (isinstance(aux, list) and all(isinstance(a, dict) and _is_str(a.get("role")) and a.get("source_id") in info["sources"] for a in aux) and len({a.get("role") for a in aux if isinstance(a, dict)}) == len(aux)):
        out.append("auxiliary_sources must be role-bound entries {role, source_id} naming distinct roles and live authority sources")
    if info.get("motif_authority_sha256") is not None:
        ap = doc.get("appearance")
        if not isinstance(ap, dict) or ap.get("motif_authority_sha256") != info["motif_authority_sha256"]:
            out.append("the repair plan does not bind the current motif authority (the Astral Diamond source sha256) in its `appearance` block")
        elif ap.get("leaf_preservation") != "FORBIDDEN" or ap.get("frozen_digest_scope") != "GEOMETRY_AND_WEIGHTS":
            out.append("the repair plan must declare leaf_preservation FORBIDDEN and frozen_digest_scope GEOMETRY_AND_WEIGHTS: a legacy leaf candidate is a construction base only")
        else:
            kept = ap.get("preserved_appearance", [])
            if not isinstance(kept, list) or not all(isinstance(k, dict) for k in kept):
                out.append("appearance.preserved_appearance must be a list of objects")
            else:
                import re as _re
                for k in kept:
                    text = " ".join(str(v) for v in k.values())
                    if k.get("leaf_bearing") or k.get("source_id") in set(info.get("superseded_sources") or []) or _re.search(r"leaf|cannabis|marijuana", text, _re.I):
                        out.append(f"the repair plan requires preserving leaf-bearing appearance ({k.get('what') or text[:60]!r}): leaf pixels, materials and motifs may never be preserved as required appearance")
    inv = doc.get("defects")
    if not (isinstance(inv, list) and inv and all(isinstance(d, dict) and _is_str(d.get("id")) and _is_str(d.get("kind")) and d.get("status") == "OPEN" for d in inv)):
        out.append("the repair plan carries no known-defect inventory ({id, kind, region, status: OPEN} entries)")
    elif isinstance(rr, list) and any(d.get("region") not in rr for d in inv):
        out.append("a known defect lies outside the declared repair regions")
    return sha, out, doc


def coverage_problems(repo_root, ref, expected) -> tuple:
    """(manifest sha | None, problems).  The component coverage manifest carries its OWN authority fields (it never reuses a source hash): candidate, authority manifest, component-source digest and appearance-target hash, plus the
    viewer evidence whose captures re-hash and which covers textured, clay and wireframe."""
    from factory.qa import carrier_visual_coverage as CV
    if not isinstance(ref, dict) or not ref.get("path") or not _sha(ref.get("sha256")):
        return None, ["no coverage manifest {path, sha256} is bound"]
    p = Path(ref["path"])
    p = p if p.is_absolute() else Path(repo_root) / p
    if not p.is_file():
        return None, [f"the coverage manifest {ref['path']} is missing"]
    sha = _file_sha(p)
    out = []
    if sha != ref["sha256"]:
        out.append("the coverage manifest's current bytes are not the bound manifest")
    try:
        doc = json.loads(p.read_text("utf-8"))
    except ValueError:
        return sha, out + ["the coverage manifest is not valid JSON"]
    if not isinstance(doc, dict) or doc.get("schema") != COVERAGE_SCHEMA:
        return sha, out + [f"the coverage manifest is not {COVERAGE_SCHEMA}"]
    for k in ("candidate_sha256", "authority_sha256", "component_sources_digest", "appearance_target_sha256", "reference_contract_sha256", "motif_authority_sha256"):
        if doc.get(k) != expected.get(k):
            out.append(f"the coverage manifest's {k} is not the live {k}")
    cap = doc.get("captures")
    if not isinstance(cap, dict) or not _is_str(cap.get("path")) or not _sha(cap.get("sha256")):
        return sha, out + ["the coverage manifest binds no capture evidence {path, sha256}"]
    cp = Path(repo_root) / cap["path"]
    if not cp.is_file() or _file_sha(cp) != cap["sha256"]:
        return sha, out + ["the capture evidence is missing or changed"]
    try:
        ev = json.loads(cp.read_text("utf-8"))
    except ValueError:
        return sha, out + ["the capture evidence is not valid JSON"]
    if not isinstance(ev, dict) or ev.get("carrier_sha256") != expected.get("candidate_sha256"):
        out.append("the captures were taken of different candidate bytes")
    cov = CV.coverage(cp)
    if not cov["complete"]:
        out.append(f"matched visual coverage is incomplete ({len(cov['missing'])} missing views, {len(cov['capture_problems'])} capture problems)")
    return sha, out
