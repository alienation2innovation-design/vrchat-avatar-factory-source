"""Per-component content identity of a candidate, and the exact comparison of two candidates part by part.

WHY.  Evidence used to be bound to a whole-file hash and a writer's own report of what it changed, so a completed part could be rewritten by an unrelated job (the z2a hand reweight) and every successor
started its checklist from zero.  This module answers two questions from the DATA, never from a writer's report:
  compare(before, after, membership)   which parts changed, in which data type, in which rows -- exactly;
  digest(snapshot, membership)         a compact fingerprint of each part's current content (for display and for binding evidence).

A SNAPSHOT is the plain-array form of a blend (tools/phase/component_snapshot.py writes it, read-only): for every mesh object its vertices, polygons, UV layers, stored shading (smooth flags, sharp edges,
custom split normals), shape keys and weight rows, plus object records (transform, parenting, modifiers), material VALUES (not only image hashes) and the armature's bones.
A MEMBERSHIP pins every vertex of every object to exactly one component for one named topology (tools/phase/component_membership.py); it is declared, hash-bound, and never re-derived from the candidate under test.

EXACT, NOT ROUNDED.  Every comparison is on the stored bytes.  Nothing is quantized, so a small change to protected data cannot be rounded away.
IDENTITY IS NEVER TAKEN FROM POSITION.  Same topology -> identity by index.  Changed topology -> an explicit old->new map, or a correspondence on the FULL attribute tuple of each vertex that is then validated
against the polygons; coincident vertices with different attributes are different vertices; a correspondence that cannot be validated REFUSES (AmbiguousMapping) -- it is never guessed.

Pure numpy; no bpy."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SNAPSHOT_SCHEMA = "af-component-snapshot/1"
DIGEST_SCHEMA = "af-component-digest/2"
COMPARE_SCHEMA = "af-component-compare/1"
VERTEX_TYPES = ("positions", "topology", "uv", "material_index", "normals", "shape_keys", "weights")
OBJECT_TYPES = ("object", "materials", "rig")
DATA_TYPES = VERTEX_TYPES + OBJECT_TYPES


class AmbiguousMapping(Exception):
    """The correspondence between two topologies could not be validated; nothing is concluded from a guess."""


class MembershipError(Exception):
    """The membership does not describe this snapshot (other topology, not a partition, an object nobody owns)."""


# --------------------------------------------------------------------------- snapshot I/O
def save(snapshot, path):
    """<path>.json (records, names) + <path>.npz (arrays).  Returns the two paths."""
    path = Path(path)
    arrays, meta = {}, {"schema": SNAPSHOT_SCHEMA, "blend": snapshot.get("blend"), "objects": {}, "materials": snapshot.get("materials") or {}, "rig": snapshot.get("rig") or {}}
    for i, (name, o) in enumerate(sorted(snapshot["objects"].items())):
        m = {"object": o.get("object") or {}, "slots": list(o.get("slots") or []), "groups": list(o.get("groups") or []), "key_order": list(o.get("key_order") or []),
             "key_relative": dict(o.get("key_relative") or {}), "uv_layers": sorted((o.get("uv") or {}).keys()), "has_custom_normals": o.get("custom_normals") is not None, "prefix": "o%d" % i}
        p = m["prefix"]
        for k in ("verts", "loop_vert", "poly_start", "poly_total", "poly_mat", "poly_smooth", "edges", "edge_sharp", "weights"):
            arrays["%s_%s" % (p, k)] = np.asarray(o[k])
        if o.get("custom_normals") is not None:
            arrays["%s_custom_normals" % p] = np.asarray(o["custom_normals"])
        for j, layer in enumerate(m["uv_layers"]):
            arrays["%s_uv%d" % (p, j)] = np.asarray(o["uv"][layer])
        for j, kn in enumerate(m["key_order"]):
            arrays["%s_key%d" % (p, j)] = np.asarray(o["keys"][kn])
        meta["objects"][name] = m
    npz, js = path.with_suffix(".npz"), path.with_suffix(".json")
    np.savez_compressed(npz, **arrays)
    js.write_text(json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8")
    return js, npz


def load(path):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if meta.get("schema") != SNAPSHOT_SCHEMA:
        raise ValueError("%s is not an %s document" % (path, SNAPSHOT_SCHEMA))
    z = np.load(path.with_suffix(".npz"))
    snap = {"blend": meta.get("blend"), "objects": {}, "materials": meta.get("materials") or {}, "rig": meta.get("rig") or {}}
    for name, m in meta["objects"].items():
        p = m["prefix"]
        o = {k: z["%s_%s" % (p, k)] for k in ("verts", "loop_vert", "poly_start", "poly_total", "poly_mat", "poly_smooth", "edges", "edge_sharp", "weights")}
        o["custom_normals"] = z["%s_custom_normals" % p] if m.get("has_custom_normals") else None
        o["uv"] = {layer: z["%s_uv%d" % (p, j)] for j, layer in enumerate(m["uv_layers"])}
        o["keys"] = {kn: z["%s_key%d" % (p, j)] for j, kn in enumerate(m["key_order"])}
        o.update({"key_order": m["key_order"], "key_relative": m["key_relative"], "groups": m["groups"], "slots": m["slots"], "object": m["object"]})
        snap["objects"][name] = o
    return snap


def file_identity(path):
    """sha256 over the two files of a saved snapshot (json then npz): what an evidence record binds."""
    h = hashlib.sha256()
    for suf in (".json", ".npz"):
        h.update(Path(path).with_suffix(suf).read_bytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- small helpers
def _b(a):
    return np.ascontiguousarray(a).tobytes()


def _polys(o):
    """[(tuple of vertex ids in loop order)] per polygon."""
    lv, st, tot = np.asarray(o["loop_vert"]), np.asarray(o["poly_start"]), np.asarray(o["poly_total"])
    return [tuple(int(x) for x in lv[s:s + t]) for s, t in zip(st, tot)]


def _canon(poly):
    """Rotation-canonical polygon (winding kept): start at the smallest vertex id."""
    i = poly.index(min(poly))
    return poly[i:] + poly[:i]


def topology_sha256(o):
    h = hashlib.sha256()
    h.update(_b(np.asarray(o["verts"]).shape[0] * np.ones(1, np.int64)))
    for k in ("loop_vert", "poly_start", "poly_total", "edges"):
        h.update(_b(np.asarray(o[k], np.int64)))
    return h.hexdigest()


def _same_topology(a, b):
    return np.asarray(a["verts"]).shape[0] == np.asarray(b["verts"]).shape[0] and all(
        np.array_equal(np.asarray(a[k], np.int64), np.asarray(b[k], np.int64)) for k in ("loop_vert", "poly_start", "poly_total", "edges"))


def _exact_rows_differ(a, b):
    """Row mask where two float arrays differ in ANY bit (so -0.0 vs 0.0 and a one-ulp move both count)."""
    a = np.ascontiguousarray(a, np.float32).view(np.uint32).reshape(len(a), -1)
    b = np.ascontiguousarray(b, np.float32).view(np.uint32).reshape(len(b), -1)
    return (a != b).any(axis=1)


def _weight_table(o, names):
    """(n, len(names)) float32 weights aligned on `names` (a group the object lacks is a zero column)."""
    w = np.asarray(o["weights"], np.float32)
    out = np.zeros((w.shape[0], len(names)), np.float32)
    have = {g: i for i, g in enumerate(o["groups"])}
    for j, g in enumerate(names):
        if g in have:
            out[:, j] = w[:, have[g]]
    return out


def _delta(o, key):
    """Shape key rows as stored; a key the object lacks moves nothing, i.e. equals the mesh."""
    return np.asarray(o["keys"][key], np.float32) if key in o["keys"] else np.asarray(o["verts"], np.float32)


# --------------------------------------------------------------------------- membership
def resolve(snapshot, membership):
    """{component: {object: sorted vertex id array}}.  Every vertex of every object must belong to exactly one component, for the topology the membership was pinned on."""
    out, objs = {}, membership.get("objects") or {}
    for name, o in snapshot["objects"].items():
        ent = objs.get(name)
        if ent is None:
            raise MembershipError("object %r belongs to no component" % name)
        n = np.asarray(o["verts"]).shape[0]
        if "component" in ent:
            out.setdefault(ent["component"], {})[name] = np.arange(n, dtype=np.int64)
            continue
        if ent.get("topology_sha256") and ent["topology_sha256"] != topology_sha256(o):
            raise MembershipError("membership of %r was pinned on another topology" % name)
        seen = np.zeros(n, np.int32)
        for cid, ids in (ent.get("components") or {}).items():
            ids = np.asarray(sorted(ids), np.int64)
            if len(ids) and (ids[0] < 0 or ids[-1] >= n):
                raise MembershipError("membership of %r names a vertex outside the mesh" % name)
            seen[ids] += 1
            out.setdefault(cid, {})[name] = ids
        if (seen != 1).any():
            raise MembershipError("membership of %r is not a partition: %d vertices unowned, %d owned twice" % (name, int((seen == 0).sum()), int((seen > 1).sum())))
    for name in objs:
        if name not in snapshot["objects"]:
            raise MembershipError("membership names object %r, which the snapshot does not have" % name)
    return out


def component_of(snapshot, membership):
    """{object: array of component names per vertex}."""
    res, out = resolve(snapshot, membership), {}
    for cid, per in res.items():
        for name, ids in per.items():
            a = out.setdefault(name, np.empty(np.asarray(snapshot["objects"][name]["verts"]).shape[0], object))
            a[ids] = cid
    return out


# --------------------------------------------------------------------------- digest
def _bones_used(snapshot, o, ids):
    w = np.asarray(o["weights"], np.float32)
    used = {g for j, g in enumerate(o["groups"]) if len(ids) and (w[ids, j] != 0).any()}
    out = set()
    for arm in (snapshot.get("rig") or {}).values():
        bones = arm.get("bones") or {}
        for g in used:
            b = g
            while b in bones and b not in out:
                out.add(b)
                b = bones[b].get("parent")
    return out


def _rig_record(snapshot, names):
    rec = {}
    for an, arm in sorted((snapshot.get("rig") or {}).items()):
        rec[an] = {"object": arm.get("object"), "bones": {b: arm["bones"][b] for b in sorted(names) if b in (arm.get("bones") or {})}}
    return rec


def _touching(o, ids):
    """Indices of the polygons that use at least one of `ids`."""
    mask = np.zeros(np.asarray(o["verts"]).shape[0], bool)
    mask[ids] = True
    return [i for i, p in enumerate(_polys(o)) if any(mask[v] for v in p)]


def digest(snapshot, membership):
    """Per component, one sha256 per data type over the exact stored bytes (index-based: valid for the topology it was taken on)."""
    out = {"schema": DIGEST_SCHEMA, "blend": snapshot.get("blend"), "components": {}}
    for cid, per in sorted(resolve(snapshot, membership).items()):
        H = {t: hashlib.sha256() for t in DATA_TYPES}
        count, bones, mats = 0, set(), set()
        for name, ids in sorted(per.items()):
            o = snapshot["objects"][name]
            count += len(ids)
            for h in H.values():
                h.update(name.encode() + b"\0")
            H["positions"].update(_b(ids) + _b(np.asarray(o["verts"], np.float32)[ids]))
            H["weights"].update(json.dumps(o["groups"]).encode() + _b(np.asarray(o["weights"], np.float32)[ids]))
            for kn in o["key_order"]:
                rows, base = np.asarray(o["keys"][kn], np.float32)[ids], np.asarray(o["verts"], np.float32)[ids]
                if _exact_rows_differ(rows, base).any():          # a key that moves nothing here is not part of this component
                    H["shape_keys"].update(kn.encode() + str(o["key_relative"].get(kn)).encode() + _b(rows))
            polys, lv = _polys(o), np.asarray(o["loop_vert"])
            for pi in _touching(o, ids):
                s, t = int(o["poly_start"][pi]), int(o["poly_total"][pi])
                H["topology"].update(_b(np.asarray(polys[pi], np.int64)))
                slot = o["slots"][int(o["poly_mat"][pi])] if o["slots"] else ""
                mats.add(slot)
                H["material_index"].update(str(slot).encode() + b"\0")
                for layer in sorted(o["uv"]):
                    H["uv"].update(layer.encode() + _b(np.asarray(o["uv"][layer], np.float32)[s:s + t]))
                H["normals"].update(bytes([int(bool(o["poly_smooth"][pi]))]))
                if o.get("custom_normals") is not None:
                    H["normals"].update(_b(np.asarray(o["custom_normals"], np.float32)[s:s + t]))
            mask = np.zeros(np.asarray(o["verts"]).shape[0], bool)
            mask[ids] = True
            ed = np.asarray(o["edges"], np.int64).reshape(-1, 2)
            sel = mask[ed[:, 0]] | mask[ed[:, 1]] if len(ed) else np.zeros(0, bool)
            H["normals"].update(_b(ed[sel]) + _b(np.asarray(o["edge_sharp"], bool)[sel]))
            H["object"].update(json.dumps(o.get("object") or {}, sort_keys=True).encode())
            bones |= _bones_used(snapshot, o, ids)
        H["materials"].update(json.dumps({m: (snapshot.get("materials") or {}).get(m) for m in sorted(mats)}, sort_keys=True).encode())
        H["rig"].update(json.dumps(_rig_record(snapshot, bones), sort_keys=True).encode())
        out["components"][cid] = {"vertices": int(count), "materials": sorted(mats), "bones": sorted(bones), **{t: H[t].hexdigest() for t in DATA_TYPES}}
    return out


# --------------------------------------------------------------------------- correspondence
def _vertex_keys(o, names, keys):
    """One exact byte key per vertex over its FULL per-vertex attributes: position, weight row (aligned on `names`) and every shape-key row."""
    n = np.asarray(o["verts"]).shape[0]
    cols = [np.ascontiguousarray(o["verts"], np.float32).view(np.uint32).reshape(n, -1), _weight_table(o, names).view(np.uint32).reshape(n, -1)]
    cols += [np.ascontiguousarray(_delta(o, k), np.float32).view(np.uint32).reshape(n, -1) for k in keys]
    table = np.ascontiguousarray(np.concatenate(cols, axis=1))
    return [table[i].tobytes() for i in range(n)]


def correspond(before_o, after_o, vmap=None):
    """(old->new id array with -1 for a vertex that has no counterpart, method).  Same topology: identity.  Explicit map: checked for range and injectivity.  Otherwise vertices are paired on their full
    attribute tuple; exact duplicates are paired in index order and the pairing is only USED after compare() has validated the polygons with it -- compare() raises AmbiguousMapping when it cannot."""
    nb, na = np.asarray(before_o["verts"]).shape[0], np.asarray(after_o["verts"]).shape[0]
    if vmap is None and _same_topology(before_o, after_o):
        return np.arange(nb, dtype=np.int64), "index"
    if vmap is not None:
        m = np.full(nb, -1, np.int64)
        for k, v in (vmap.items() if isinstance(vmap, dict) else enumerate(vmap)):
            m[int(k)] = int(v)
        used = m[m >= 0]
        if len(used) and (used.max() >= na or len(np.unique(used)) != len(used)):
            raise AmbiguousMapping("the explicit vertex map is out of range or maps two vertices onto one")
        return m, "explicit"
    names = sorted(set(before_o["groups"]) | set(after_o["groups"]))
    keys = sorted(set(before_o["key_order"]) | set(after_o["key_order"]))
    kb, ka = _vertex_keys(before_o, names, keys), _vertex_keys(after_o, names, keys)
    pool = {}
    for j, k in enumerate(ka):
        pool.setdefault(k, []).append(j)
    m = np.full(nb, -1, np.int64)
    taken = {}
    for i, k in enumerate(kb):
        lst = pool.get(k)
        c = taken.get(k, 0)
        if lst and c < len(lst):
            m[i] = lst[c]
            taken[k] = c + 1
    return m, "attributes"


# --------------------------------------------------------------------------- compare
def _facet():
    return {"identical": True, "rows": {}, "detail": []}


def _mark(f, name, rows, detail):
    f["identical"] = False
    f["rows"].setdefault(name, set()).update(int(r) for r in rows)
    if detail and detail not in f["detail"] and len(f["detail"]) < 6:
        f["detail"].append(detail)


def compare(before, after, membership, vmaps=None):
    """Exact part-by-part comparison.  `membership` is pinned on `before`.  Returns
    {schema, mapping{object: method}, components{cid: {data_type: {identical, rows{object: [before vertex ids]}, row_count, detail[]}}}, new_vertices{object: [after ids]}, objects_added[], objects_removed[]}.
    Raises AmbiguousMapping when a changed topology has no validated correspondence for a vertex it must place."""
    res = resolve(before, membership)
    comp = component_of(before, membership)
    out = {cid: {t: _facet() for t in DATA_TYPES} for cid in res}
    mapping, new_vertices = {}, {}
    cur = [None]

    def _mk(f, rows, detail):
        _mark(f, cur[0], rows, detail)
    added = sorted(set(after["objects"]) - set(before["objects"]))
    removed = sorted(set(before["objects"]) - set(after["objects"]))
    for name in removed:
        cur[0] = name
        for cid, per in res.items():
            if name in per:
                for t in DATA_TYPES:
                    _mk(out[cid][t], per[name], "object %s no longer exists" % name)
    for name, bo in before["objects"].items():
        if name in removed:
            continue
        ao = after["objects"][name]
        cur[0] = name
        m, how = correspond(bo, ao, (vmaps or {}).get(name))
        mapping[name] = how
        n = np.asarray(bo["verts"]).shape[0]
        cvec = comp[name]
        ids_all = np.arange(n)
        lost = ids_all[m < 0]
        mapped = ids_all[m >= 0]
        tgt = m[mapped]
        hit = np.zeros(np.asarray(ao["verts"]).shape[0], bool)
        hit[tgt] = True
        new_vertices[name] = [int(x) for x in np.nonzero(~hit)[0]]
        for v in lost:                                             # a vertex with no counterpart: gone, or changed in an attribute (attribute pairing cannot tell which) -> every per-vertex type
            for t in ("positions", "weights", "shape_keys", "topology"):
                _mk(out[cvec[v]][t], [v], "%s: vertex has no exact counterpart in the successor" % name)
        # positions
        d = _exact_rows_differ(np.asarray(bo["verts"], np.float32)[mapped], np.asarray(ao["verts"], np.float32)[tgt])
        for v in mapped[d]:
            _mk(out[cvec[v]]["positions"], [v], "%s: rest position changed" % name)
        # weights (aligned on group NAMES)
        names = sorted(set(bo["groups"]) | set(ao["groups"]))
        d = _exact_rows_differ(_weight_table(bo, names)[mapped], _weight_table(ao, names)[tgt])
        for v in mapped[d]:
            _mk(out[cvec[v]]["weights"], [v], "%s: weight row changed" % name)
        # shape keys: a key that moves nothing on a part is not that part's data
        for kn in sorted(set(bo["key_order"]) | set(ao["key_order"])):
            db = np.asarray(_delta(bo, kn), np.float32)[mapped] - np.asarray(bo["verts"], np.float32)[mapped]
            da = np.asarray(_delta(ao, kn), np.float32)[tgt] - np.asarray(ao["verts"], np.float32)[tgt]
            d = _exact_rows_differ(np.asarray(_delta(bo, kn), np.float32)[mapped], np.asarray(_delta(ao, kn), np.float32)[tgt]) & ((db != 0).any(axis=1) | (da != 0).any(axis=1))
            rel_changed = kn in bo["keys"] and kn in ao["keys"] and bo["key_relative"].get(kn) != ao["key_relative"].get(kn)
            for v in mapped[d]:
                _mk(out[cvec[v]]["shape_keys"], [v], "%s: shape key %s changed" % (name, kn))
            if rel_changed:
                moving = mapped[(db != 0).any(axis=1)]
                for v in moving:
                    _mk(out[cvec[v]]["shape_keys"], [v], "%s: shape key %s is relative to another key" % (name, kn))
        # polygons: every polygon of `before`, carried through the map, must exist in `after` with the same material, UVs and stored shading
        bp, ap = _polys(bo), _polys(ao)
        index = {}
        for j, p in enumerate(ap):
            index.setdefault(_canon(p), []).append(j)
        used = set()
        ambiguous_hint = how == "attributes"
        for i, p in enumerate(bp):
            owners = {cvec[v] for v in p}
            mp = tuple(int(m[v]) for v in p)
            cands = [j for j in index.get(_canon(mp), []) if j not in used] if min(mp) >= 0 else []
            if not cands:
                for v in p:
                    _mk(out[cvec[v]]["topology"], [v], "%s: a polygon of this part has no counterpart" % name)
                continue
            j = cands[0]
            used.add(j)
            q = ap[j]
            rot = q.index(mp[0])
            sb, tb, sa = int(bo["poly_start"][i]), int(bo["poly_total"][i]), int(ao["poly_start"][j])
            la = [sa + (rot + k) % tb for k in range(tb)]          # after loop index for each before loop
            slot_b = bo["slots"][int(bo["poly_mat"][i])] if bo["slots"] else ""
            slot_a = ao["slots"][int(ao["poly_mat"][j])] if ao["slots"] else ""
            if slot_b != slot_a:
                for c in owners:
                    _mk(out[c]["material_index"], [v for v in p if cvec[v] == c], "%s: polygon material %s -> %s" % (name, slot_b, slot_a))
            for layer in sorted(set(bo["uv"]) | set(ao["uv"])):
                if layer not in bo["uv"] or layer not in ao["uv"]:
                    bad = list(range(tb))
                else:
                    ub, ua = np.asarray(bo["uv"][layer], np.float32)[sb:sb + tb], np.asarray(ao["uv"][layer], np.float32)[la]
                    bad = list(np.nonzero(_exact_rows_differ(ub, ua))[0])
                for k in bad:
                    _mk(out[cvec[p[k]]]["uv"], [p[k]], "%s: UV layer %s changed" % (name, layer))
            if bool(bo["poly_smooth"][i]) != bool(ao["poly_smooth"][j]):
                for v in p:
                    _mk(out[cvec[v]]["normals"], [v], "%s: polygon smooth flag changed" % name)
            cb, ca = bo.get("custom_normals"), ao.get("custom_normals")
            if (cb is None) != (ca is None):
                for v in p:
                    _mk(out[cvec[v]]["normals"], [v], "%s: custom normals %s" % (name, "added" if cb is None else "removed"))
            elif cb is not None:
                bad = np.nonzero(_exact_rows_differ(np.asarray(cb, np.float32)[sb:sb + tb], np.asarray(ca, np.float32)[la]))[0]
                for k in bad:
                    _mk(out[cvec[p[k]]]["normals"], [p[k]], "%s: custom normal changed" % name)
        back = {int(t): int(s) for s, t in zip(mapped, tgt)}
        for j, q in enumerate(ap):                                 # a polygon of `after` that uses a carried vertex and has no origin: new geometry attached to an existing part
            if j in used:
                continue
            for v in q:
                if v in back:
                    _mk(out[cvec[back[v]]]["topology"], [back[v]], "%s: a new polygon is attached to this part" % name)
        # sharp edges
        eb = {tuple(sorted((int(a), int(b)))): bool(s) for (a, b), s in zip(np.asarray(bo["edges"]).reshape(-1, 2), np.asarray(bo["edge_sharp"], bool))}
        ea = {tuple(sorted((int(a), int(b)))): bool(s) for (a, b), s in zip(np.asarray(ao["edges"]).reshape(-1, 2), np.asarray(ao["edge_sharp"], bool))}
        for (a, b), s in eb.items():
            if m[a] < 0 or m[b] < 0:
                continue
            if ea.get(tuple(sorted((int(m[a]), int(m[b]))))) != s:
                for v in (a, b):
                    _mk(out[cvec[v]]["normals"], [v], "%s: sharp-edge flag changed" % name)
        # object record, materials, rig
        if json.dumps(bo.get("object") or {}, sort_keys=True) != json.dumps(ao.get("object") or {}, sort_keys=True):
            for cid, per in res.items():
                if name in per:
                    _mk(out[cid]["object"], [], "%s: object transform, parenting or modifiers changed" % name)
        for cid, per in res.items():
            if name not in per:
                continue
            ids = per[name]
            slots = {bo["slots"][int(bo["poly_mat"][pi])] for pi in _touching(bo, ids)} if bo["slots"] else set()
            for s in sorted(slots):
                if json.dumps((before.get("materials") or {}).get(s), sort_keys=True) != json.dumps((after.get("materials") or {}).get(s), sort_keys=True):
                    _mk(out[cid]["materials"], [], "material %s: values changed" % s)
            carried = ids[m[ids] >= 0]
            bones = _bones_used(before, bo, ids) | _bones_used(after, ao, m[carried])
            if json.dumps(_rig_record(before, bones), sort_keys=True) != json.dumps(_rig_record(after, bones), sort_keys=True):
                _mk(out[cid]["rig"], [], "%s: a bone this part is weighted to (or its parent chain) changed" % name)
        if ambiguous_hint:
            # attribute pairing is only trusted where it was validated: any duplicate-attribute vertex whose polygons failed to carry makes the correspondence undecidable.
            names_k = sorted(set(bo["groups"]) | set(ao["groups"]))
            keys_k = sorted(set(bo["key_order"]) | set(ao["key_order"]))
            kb = _vertex_keys(bo, names_k, keys_k)
            dup = {}
            for i, k in enumerate(kb):
                dup.setdefault(k, []).append(i)
            twins = {i for lst in dup.values() if len(lst) > 1 for i in lst}
            bad = sorted(v for cid in out for v in out[cid]["topology"]["rows"].get(name, ()) if v in twins)
            if bad:
                raise AmbiguousMapping("%s: %d coincident vertices with identical attributes could not be told apart by their polygons (first: %s); supply an explicit vertex map" % (name, len(bad), bad[:6]))
    result = {"schema": COMPARE_SCHEMA, "mapping": mapping, "new_vertices": new_vertices, "objects_added": added, "objects_removed": removed, "component_objects": {cid: sorted(per) for cid, per in res.items()}, "components": {}}
    for cid, per in out.items():
        result["components"][cid] = {t: {"identical": f["identical"], "rows": {o: sorted(r) for o, r in sorted(f["rows"].items())}, "row_count": sum(len(r) for r in f["rows"].values()), "detail": f["detail"]} for t, f in per.items()}
    return result


def changed(result):
    """[(component, data_type)] that differ."""
    return [(cid, t) for cid, per in sorted(result["components"].items()) for t in DATA_TYPES if not per[t]["identical"]]
