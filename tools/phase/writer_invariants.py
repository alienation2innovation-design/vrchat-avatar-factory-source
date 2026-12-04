"""Writer invariants: what a mesh-writing tool must prove it left alone, as pure numpy over plain snapshots.

A SNAPSHOT is a plain dict (so pytest can build one from synthetic arrays; `extract_from_bpy` builds the same dict from Blender objects):

  verts      (N,3) float32 mesh vertex positions
  faces      (M,3) int      triangles (a quad/ngon writer passes its triangulation)
  basis      (N,3) float32  the Basis shape key coordinates, or None when the mesh has no keys
  key_names  [str]          shape key names in order, Basis first
  key_relative {name: str}  relative_key name of each key
  key_data   {name: (N,3)}  absolute coordinates of each key
  weights    (N,G) float    dense vertex-group weights; `groups` [str] names the G columns
  groups     [str]
  bones      [str] | None   valid bone names (None = not checked)
  uv         (K,2) float    uv rows;  uv_vert (K,) int  the vertex each row belongs to (loop->vertex)
  face_mat   (M,) int       material slot index per face;  slot_count int
  image      (H,W,C) array  (texture_only profile)
  objects    [{name, tris, hidden, skinned, material_slots, drivers:[str], drivers_baked: bool}]

Five PROFILES, selected by the writer:
  topology_preserving  vertex/face counts equal; mesh == Basis; key inventory unchanged; per-key MOVED-VERTEX SET unchanged; everything OUTSIDE a declared region bit-identical.
  texture_only         geometry/UV/weights/keys/materials bit-identical; only a declared texel mask may differ.
  reconstruction       vertex set changes: survivors (via an explicit old->new map) outside the region are bit-identical; the rebuilt region carries weights, a row in EVERY key, valid UV and material.
  key_addition         ONLY new shape keys appear: counts equal; mesh == Basis; every pre-existing key bit-identical over every vertex (names, order, relative keys preserved as a prefix);
                       the added keys are exactly the declared `new_keys`, relative to the Basis, and move no vertex outside the declared region; weights/UV/materials bit-identical.
Every profile also runs `delivery_budget` (total triangles INCLUDING hidden objects, skinned meshes, material slots, drivers).

`verify(...)` returns {ok, profile, checks[{name, ok, detail}], report_block}.  A writer puts `report_block` into its report as `invariants`; `blender_lock.run_registered`
refuses a registered writer (writer-gate.json `post_invariants_required`) whose report lacks it.  Nothing here reads Lord Z constants.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PROFILES = ("topology_preserving", "texture_only", "reconstruction", "key_addition", "region_rekey")
REPO = Path(__file__).resolve().parents[2]
RANKS = REPO / "contracts" / "vrchat" / "performance-ranks-2026-04-21.json"
DEFAULT_MAX_TRIANGLES = 70000          # PC Poor (contract)
DEFAULT_MAX_SKINNED = 2                # the PROJECT contract (VRChat Poor would allow 16)
DEFAULT_MAX_SLOTS = 32                 # PC Poor (contract)
WEIGHT_TOL = 1e-4
SCHEMA = "af-writer-invariants/1"


class InvariantRefused(RuntimeError):
    pass


def contract_limits(path=RANKS) -> dict:
    """PC Poor limits from the dated contract (triangles, material slots); skinned meshes stays the project's own limit."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))["pc"]
    return {"triangles": int(d["triangles"][-1]), "material_slots": int(d["material_slots"][-1]), "skinned_meshes_vrchat_poor": int(d["skinned_meshes"][-1])}


# --------------------------------------------------------------------------- helpers
def _chk(name, ok, detail=""):
    return {"name": name, "ok": bool(ok), "detail": str(detail)}


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _bits_equal(a, b):
    """Bit-for-bit equality of two float arrays (as float32), so -0.0 != 0.0 and NaN payloads compare by bits."""
    a, b = _f32(a), _f32(b)
    return a.shape == b.shape and bool(np.array_equal(a.view(np.uint32), b.view(np.uint32)))


def _idx(region, n):
    if region is None:
        return np.zeros(0, np.int64)
    r = np.fromiter((int(i) for i in region), dtype=np.int64)
    if len(r) and (r.min() < 0 or r.max() >= n):
        raise InvariantRefused("declared region index outside 0..%d" % (n - 1))
    return r


def _outside_mask(n, region):
    m = np.ones(n, bool)
    m[_idx(region, n)] = False
    return m


def moved_set(snap, key):
    """Vertices whose delta from the Basis is not exactly zero for `key` (float32)."""
    b = snap.get("basis")
    if b is None:
        return set()
    d = _f32(snap["key_data"][key]) - _f32(b)
    return set(np.flatnonzero((d != 0).any(axis=1)).tolist())


# --------------------------------------------------------------------------- individual checks
def check_counts(before, after):
    nv = (len(before["verts"]), len(after["verts"]))
    nf = (len(before["faces"]), len(after["faces"]))
    return _chk("counts_equal", nv[0] == nv[1] and nf[0] == nf[1], "verts %s faces %s" % (nv, nf))


def check_mesh_equals_basis(snap, label="after"):
    b = snap.get("basis")
    if b is None:
        return _chk("mesh_equals_basis", True, "no shape keys")
    if len(b) != len(snap["verts"]):
        return _chk("mesh_equals_basis", False, "%s: basis has %d rows, mesh %d" % (label, len(b), len(snap["verts"])))
    d = _f32(snap["verts"]).view(np.uint32) != _f32(b).view(np.uint32)
    bad = np.flatnonzero(d.any(axis=1))
    return _chk("mesh_equals_basis", len(bad) == 0, "%s: %d vertices differ from the Basis (first %s)" % (label, len(bad), bad[:5].tolist()))


def check_key_inventory(before, after, expected_blocks=None):
    """Names, order and relative key unchanged.  `expected_blocks` is OPTIONAL (no hard-coded count): pass it only when the writer knows it."""
    problems = []
    if list(before.get("key_names", [])) != list(after.get("key_names", [])):
        problems.append("key names/order changed: %s -> %s" % (list(before.get("key_names", []))[:6], list(after.get("key_names", []))[:6]))
    if dict(before.get("key_relative", {})) != dict(after.get("key_relative", {})):
        problems.append("relative_key changed")
    if expected_blocks is not None and len(after.get("key_names", [])) != int(expected_blocks):
        problems.append("expected %d key blocks, found %d" % (expected_blocks, len(after.get("key_names", []))))
    return _chk("key_inventory", not problems, "; ".join(problems) or "%d keys" % len(after.get("key_names", [])))


def check_moved_sets(before, after, region=None):
    """Each key's moved-vertex set is unchanged OUTSIDE the declared region: a repair may give its own
    region vertices key motion (the 2026-10-31 curtain rebind keys previously-static panels), but it may
    never silently change which OTHER vertices a key moves."""
    reg = set(int(i) for i in (region if region is not None else []))          # `region or []` raised on a numpy index array (first met by garment_profile_author, 2026-11-05)
    bad = []
    for k in before.get("key_names", [])[1:]:
        if k not in after.get("key_data", {}):
            bad.append("%s missing" % k)
            continue
        a, b = moved_set(before, k) - reg, moved_set(after, k) - reg
        if a != b:
            bad.append("%s: +%d new moved, -%d no longer moved" % (k, len(b - a), len(a - b)))
    return _chk("moved_vertex_set_unchanged", not bad, ("; ".join(bad[:8]) or "all keys") + ("" if not reg else " (outside the %d declared region vertices)" % len(reg)))


def check_outside_region(before, after, region, *, vmap=None):
    """Bit identity of vertices, keys, weights, UV and material indices outside `region`.  `vmap` (old->new array, -1 = removed) is for the reconstruction profile; identity otherwise."""
    n = len(before["verts"])
    out = _outside_mask(n, region)
    old = np.flatnonzero(out)
    new = old if vmap is None else np.asarray(vmap, np.int64)[old]
    bad = []
    if (new < 0).any():
        return _chk("outside_region_preserved", False, "%d surviving vertices have no new index" % int((new < 0).sum()))
    if not _bits_equal(_f32(before["verts"])[old], _f32(after["verts"])[new]):
        bad.append("vertices")
    if before.get("basis") is not None and not _bits_equal(_f32(before["basis"])[old], _f32(after["basis"])[new]):
        bad.append("basis")
    for k in before.get("key_names", []):
        if k not in after.get("key_data", {}) or not _bits_equal(_f32(before["key_data"][k])[old], _f32(after["key_data"][k])[new]):
            bad.append("key " + k)
    if before.get("weights") is not None:
        if list(before.get("groups", [])) != list(after.get("groups", [])) and vmap is None:
            bad.append("weight groups")
        elif not _bits_equal(before["weights"][old], after["weights"][new]):
            bad.append("weights")
    if before.get("uv") is not None:
        vm = np.full(n, -1, np.int64)
        vm[old] = new
        keep = out[np.asarray(before["uv_vert"], np.int64)]
        bu = _f32(before["uv"])[keep]
        bv = vm[np.asarray(before["uv_vert"], np.int64)][keep]
        au = _f32(after["uv"])
        av = np.asarray(after["uv_vert"], np.int64)
        order_b, order_a = np.argsort(bv, kind="stable"), np.argsort(av, kind="stable")
        sel_a = np.isin(av, new)
        a_sorted = au[sel_a][np.argsort(av[sel_a], kind="stable")]
        if len(bu) != int(sel_a.sum()) or not _bits_equal(bu[order_b], a_sorted):
            bad.append("uv")
    if before.get("face_mat") is not None:
        f_out = ~np.isin(np.asarray(before["faces"]).reshape(len(before["faces"]), -1), _idx(region, n)).any(axis=1)
        if vmap is None:
            if not np.array_equal(np.asarray(before["face_mat"])[f_out], np.asarray(after["face_mat"])[f_out]):
                bad.append("material indices")
        else:
            b_set = sorted(zip(map(tuple, np.sort(np.asarray(vmap)[np.asarray(before["faces"])[f_out]], axis=1).tolist()), np.asarray(before["face_mat"])[f_out].tolist()))
            a_all = list(zip(map(tuple, np.sort(np.asarray(after["faces"]), axis=1).tolist()), np.asarray(after["face_mat"]).tolist()))
            a_lookup = set(a_all)
            if not all(x in a_lookup for x in b_set):
                bad.append("material indices")
    return _chk("outside_region_preserved", not bad, ("changed outside the declared region: " + ", ".join(bad)) if bad else "%d vertices bit-identical" % len(old))


def check_weights(snap, rows=None):
    w = snap.get("weights")
    if w is None:
        return _chk("weights_valid", False, "no weights supplied")
    w = np.asarray(w, float)
    r = np.arange(len(w)) if rows is None else np.asarray(list(rows), np.int64)
    problems = []
    if len(r) and (w[r] < 0).any():
        problems.append("negative weight")
    s = w[r].sum(axis=1) if len(r) else np.zeros(0)
    bad = np.flatnonzero(np.abs(s - 1.0) > WEIGHT_TOL)
    if len(bad):
        problems.append("%d vertices not normalised (first %s)" % (len(bad), r[bad][:5].tolist()))
    if snap.get("bones") is not None:
        inv = [g for g in snap.get("groups", []) if g not in set(snap["bones"])]
        used = [g for g, c in zip(snap.get("groups", []), np.abs(w[r]).sum(axis=0) if len(r) else []) if c > 0]
        inv = [g for g in used if g not in set(snap["bones"])]
        if inv:
            problems.append("weights reference non-bones %s" % inv[:5])
    return _chk("weights_valid", not problems, "; ".join(problems) or "normalised, bones valid")


def check_weights_scoped(before, after):
    """For a writer that preserves topology: the weights it did NOT change are not its to judge (the shipped body may carry rows that were never normalised), but every row it DID change must be valid.
    Changed rows are compared as float64 values; a writer that rewrote nothing passes with `0 rows changed`."""
    wb, wa = before.get("weights"), after.get("weights")
    if wb is None or wa is None:
        return _chk("weights_valid", False, "no weights supplied")
    wb, wa = np.asarray(wb, float), np.asarray(wa, float)
    if wb.shape != wa.shape:
        return _chk("weights_valid", False, "weight matrix shape changed %s -> %s" % (wb.shape, wa.shape))
    rows = np.flatnonzero((wb != wa).any(axis=1))
    c = check_weights(after, rows=rows)
    # structural validity (no negative weight anywhere, no weight on a non-bone) is checked on every row; only normalisation is limited to the rows the writer changed
    allrows = np.arange(len(wa))
    structural = []
    if len(wa) and (wa < 0).any():
        structural.append("negative weight")
    if after.get("bones") is not None:
        used = [g for g, s_ in zip(after.get("groups", []), np.abs(wa[allrows]).sum(axis=0) if len(allrows) else []) if s_ > 0]
        inv = [g for g in used if g not in set(after["bones"])]
        if inv:
            structural.append("weights reference non-bones %s" % inv[:5])
    ok = c["ok"] and not structural
    return _chk("weights_valid", ok, "%d rows changed; %s" % (len(rows), "; ".join(structural) or c["detail"]))


# --------------------------------------------------------------------------- budget
def delivery_budget(objects, *, max_triangles=DEFAULT_MAX_TRIANGLES, max_skinned_meshes=DEFAULT_MAX_SKINNED, max_material_slots=DEFAULT_MAX_SLOTS,
                    drivers_exported_equivalent=None):
    """Totals over EVERY object including hidden / non-rendered ones (a hidden mesh still ships in the bundle).  A delivered object that carries Blender drivers is refused unless the writer declares a verified exported equivalent or the drivers were baked."""
    objs = list(objects or [])
    eq = dict(drivers_exported_equivalent or {})
    tris = sum(int(o.get("tris", 0)) for o in objs)
    skinned = sum(1 for o in objs if o.get("skinned"))
    slots = sum(int(o.get("material_slots", 0)) for o in objs)
    hidden = [o.get("name") for o in objs if o.get("hidden")]
    out = [
        _chk("budget_triangles", tris <= max_triangles, "%d total (hidden objects %s counted) vs limit %d" % (tris, hidden, max_triangles)),
        _chk("budget_skinned_meshes", skinned <= max_skinned_meshes, "%d skinned vs limit %d" % (skinned, max_skinned_meshes)),
        _chk("budget_material_slots", slots <= max_material_slots, "%d vs limit %d" % (slots, max_material_slots)),
    ]
    undeclared = [o.get("name") for o in objs if o.get("drivers") and not o.get("drivers_baked") and not eq.get(o.get("name"))]
    out.append(_chk("no_unexported_drivers", not undeclared, ("objects carry Blender drivers with no verified exported equivalent: %s" % undeclared) if undeclared else "none or declared/baked"))
    return out


# --------------------------------------------------------------------------- profiles
def _topology_checks(before, after, region, expected_blocks):
    return [check_counts(before, after), check_mesh_equals_basis(after), check_key_inventory(before, after, expected_blocks), check_moved_sets(before, after),
            check_outside_region(before, after, region), check_weights_scoped(before, after)]


def _region_rekey_checks(before, after, region, expected_blocks):
    """topology_preserving, except the declared region's vertices may gain or lose key motion (the repair's
    point: the 2026-10-31 curtain rebind keys previously-static panel vertices).  Outside the region the
    moved-set contract stays bit-strict."""
    return [check_counts(before, after), check_mesh_equals_basis(after), check_key_inventory(before, after, expected_blocks), check_moved_sets(before, after, region),
            check_outside_region(before, after, region), check_weights_scoped(before, after)]


def _texture_checks(before, after, texel_mask):
    bad = []
    if not _bits_equal(before["verts"], after["verts"]) or not np.array_equal(before["faces"], after["faces"]):
        bad.append("geometry")
    if before.get("basis") is not None and not _bits_equal(before["basis"], after["basis"]):
        bad.append("basis")
    if list(before.get("key_names", [])) != list(after.get("key_names", [])) or any(not _bits_equal(before["key_data"][k], after["key_data"][k]) for k in before.get("key_names", [])):
        bad.append("shape keys")
    if before.get("uv") is not None and not (_bits_equal(before["uv"], after["uv"]) and np.array_equal(before["uv_vert"], after["uv_vert"])):
        bad.append("uv")
    if before.get("weights") is not None and not _bits_equal(before["weights"], after["weights"]):
        bad.append("weights")
    if before.get("face_mat") is not None and not np.array_equal(before["face_mat"], after["face_mat"]):
        bad.append("materials")
    out = [_chk("texture_only_non_texture_identical", not bad, ("changed: " + ", ".join(bad)) if bad else "geometry, uv, weights, keys, materials bit-identical")]
    bi, ai = before.get("image"), after.get("image")
    if bi is None or ai is None or np.shape(bi) != np.shape(ai):
        out.append(_chk("texels_outside_mask_identical", False, "image missing or resized"))
    else:
        m = np.zeros(np.shape(bi)[:2], bool) if texel_mask is None else np.asarray(texel_mask, bool)
        if m.shape != np.shape(bi)[:2]:
            out.append(_chk("texels_outside_mask_identical", False, "mask shape %s != image %s" % (m.shape, np.shape(bi)[:2])))
        else:
            diff = np.asarray(bi) != np.asarray(ai)
            if diff.ndim == 3:
                diff = diff.any(axis=2)
            n_out = int((diff & ~m).sum())
            out.append(_chk("texels_outside_mask_identical", n_out == 0, "%d texels differ outside the declared mask (%d inside)" % (n_out, int((diff & m).sum()))))
    return out


def _reconstruction_checks(before, after, region, vmap, new_region, collapse_rules, uv_range, expected_blocks):
    n_old, n_new = len(before["verts"]), len(after["verts"])
    if vmap is None:
        return [_chk("old_to_new_map_supplied", False, "reconstruction requires an explicit old->new index map")]
    vmap = np.asarray(vmap, np.int64)
    reg_old = _idx(region, n_old)
    surv = np.setdiff1d(np.arange(n_old), reg_old)
    out = [_chk("old_to_new_map_total", len(vmap) == n_old and bool((vmap[surv] >= 0).all()) and bool((vmap[surv] < n_new).all()) and len(np.unique(vmap[surv])) == len(surv),
                "every surviving vertex maps to a distinct new index")]
    mapped = vmap[surv] if out[0]["ok"] else np.zeros(0, np.int64)
    nr = np.setdiff1d(np.arange(n_new), mapped) if new_region is None else _idx(new_region, n_new)
    out.append(check_mesh_equals_basis(after))
    if out[0]["ok"]:
        out.append(check_outside_region(before, after, region, vmap=vmap))
    out.append(check_weights(after, rows=nr))
    # a row in EVERY key
    miss = [k for k in before.get("key_names", []) if k not in after.get("key_data", {}) or len(after["key_data"][k]) != n_new]
    out.append(_chk("every_key_has_a_row_per_new_vertex", not miss, ("keys without full rows: %s" % miss[:8]) if miss else "%d keys x %d vertices" % (len(before.get("key_names", [])), n_new)))
    out.append(check_key_inventory(before, after, expected_blocks))
    cr = dict(collapse_rules or {})
    bad = []
    for k, rule in cr.items():
        if k not in after.get("key_data", {}):
            bad.append("%s missing" % k)
            continue
        want = np.asarray(rule(after) if callable(rule) else rule, float)
        got = np.asarray(after["key_data"][k], float)[nr]
        if want.shape != got.shape or np.abs(want - got).max(initial=0.0) > 1e-6:
            bad.append(k)
    out.append(_chk("collapse_keys_follow_declared_rule", not bad, ("collapse keys off their rule: %s" % bad) if bad else "%d collapse keys" % len(cr)))
    if after.get("uv") is not None:
        uv, uvv = np.asarray(after["uv"], float), np.asarray(after["uv_vert"], np.int64)
        have = np.isin(nr, uvv).all()
        sel = np.isin(uvv, nr)
        lo, hi = uv_range
        in_rng = bool(np.isfinite(uv[sel]).all() and (uv[sel] >= lo).all() and (uv[sel] <= hi).all())
        out.append(_chk("new_region_uv_valid", bool(have) and in_rng, "every new vertex has a UV row: %s; within [%s,%s]: %s" % (bool(have), lo, hi, in_rng)))
    else:
        out.append(_chk("new_region_uv_valid", False, "no UV supplied"))
    fm, sc = after.get("face_mat"), after.get("slot_count")
    out.append(_chk("material_slots_valid", fm is not None and sc is not None and len(fm) == len(after["faces"]) and (len(fm) == 0 or (int(np.min(fm)) >= 0 and int(np.max(fm)) < int(sc))),
                    "face material indices within 0..%s" % (None if sc is None else int(sc) - 1)))
    out.append(_chk("triangle_delta_reported", True, "%+d triangles (%d -> %d)" % (len(after["faces"]) - len(before["faces"]), len(before["faces"]), len(after["faces"]))))
    return out


def _key_addition_checks(before, after, region, new_keys, expected_blocks):
    """ONLY new shape keys appear.  `region` is the declared ownership (the piece's vertex set): a new key may move nothing outside it.  `new_keys` is the writer's declaration of exactly what it added."""
    n = len(before["verts"])
    out = [check_counts(before, after), check_mesh_equals_basis(after)]
    bn, an = list(before.get("key_names", [])), list(after.get("key_names", []))
    declared = list(new_keys or [])
    prefix_ok = an[: len(bn)] == bn
    added = an[len(bn):] if prefix_ok else [k for k in an if k not in bn]
    problems = []
    if not prefix_ok:
        problems.append("existing key names/order not preserved as a prefix: %s -> %s" % (bn[:6], an[:6]))
    if added != declared:
        problems.append("added keys %s != declared %s" % (added[:8], declared[:8]))
    if expected_blocks is not None and len(an) != int(expected_blocks):
        problems.append("expected %d key blocks, found %d" % (expected_blocks, len(an)))
    out.append(_chk("key_inventory_extended_only", not problems, "; ".join(problems) or "%d keys + %d new" % (len(bn), len(added))))
    bad = [k for k in bn if k not in after.get("key_data", {}) or not _bits_equal(before["key_data"][k], after["key_data"][k])
           or dict(before.get("key_relative", {})).get(k) != dict(after.get("key_relative", {})).get(k)]
    out.append(_chk("existing_keys_bit_identical", not bad, ("changed: %s" % bad[:8]) if bad else "%d pre-existing keys untouched" % len(bn)))
    basis_name = an[0] if an else None
    bad2 = []
    outside = _outside_mask(n, region)
    for k in declared:
        if k not in after.get("key_data", {}):
            bad2.append("%s missing" % k)
            continue
        if dict(after.get("key_relative", {})).get(k) != basis_name:
            bad2.append("%s not relative to the Basis" % k)
        d = (_f32(after["key_data"][k]) - _f32(after["basis"])) if after.get("basis") is not None else None
        if d is not None:
            stray = np.flatnonzero((d != 0).any(axis=1) & outside)
            if len(stray):
                bad2.append("%s moves %d vertices outside the declared region (first %s)" % (k, len(stray), stray[:5].tolist()))
    out.append(_chk("new_keys_scoped_to_region", not bad2, "; ".join(bad2[:8]) or "%d new keys confined to %d declared vertices" % (len(declared), int((~outside).sum()))))
    bad3 = []
    if before.get("weights") is not None and not _bits_equal(before["weights"], after["weights"]):
        bad3.append("weights")
    if list(before.get("groups", [])) != list(after.get("groups", [])):
        bad3.append("weight groups")
    if before.get("uv") is not None and not (_bits_equal(before["uv"], after["uv"]) and np.array_equal(before["uv_vert"], after["uv_vert"])):
        bad3.append("uv")
    if before.get("face_mat") is not None and not np.array_equal(before["face_mat"], after["face_mat"]):
        bad3.append("materials")
    if before.get("basis") is not None and not _bits_equal(before["basis"], after["basis"]):
        bad3.append("basis")
    out.append(_chk("non_key_data_identical", not bad3, ("changed: " + ", ".join(bad3)) if bad3 else "basis, weights, uv, materials bit-identical"))
    return out


def verify(profile, before, after, region=None, *, objects=None, expected_blocks=None, texel_mask=None, vmap=None, new_region=None, collapse_rules=None,
           uv_range=(0.0, 1.0), new_keys=None, max_triangles=DEFAULT_MAX_TRIANGLES, max_skinned_meshes=DEFAULT_MAX_SKINNED, max_material_slots=DEFAULT_MAX_SLOTS,
           drivers_exported_equivalent=None):
    """Run the profile's checks plus the delivery budget.  Returns {ok, profile, checks[], report_block}."""
    if profile not in PROFILES:
        raise InvariantRefused("unknown invariants profile %r (one of %s)" % (profile, ", ".join(PROFILES)))
    try:
        if profile == "topology_preserving":
            checks = _topology_checks(before, after, region, expected_blocks)
        elif profile == "texture_only":
            checks = _texture_checks(before, after, texel_mask)
        elif profile == "key_addition":
            checks = _key_addition_checks(before, after, region, new_keys, expected_blocks)
        elif profile == "region_rekey":
            checks = _region_rekey_checks(before, after, region, expected_blocks)
        else:
            checks = _reconstruction_checks(before, after, region, vmap, new_region, collapse_rules, uv_range, expected_blocks)
    except (KeyError, IndexError, ValueError) as e:
        checks = [_chk("snapshot_complete", False, "%s: %s" % (type(e).__name__, e))]
    objs = objects if objects is not None else after.get("objects")
    if objs is None:
        checks.append(_chk("budget_objects_supplied", False, "no object list: the delivery budget cannot be measured (UNMEASURED is not PASS)"))
    else:
        checks += delivery_budget(objs, max_triangles=max_triangles, max_skinned_meshes=max_skinned_meshes, max_material_slots=max_material_slots,
                                  drivers_exported_equivalent=drivers_exported_equivalent)
    ok = all(c["ok"] for c in checks)
    return {"ok": ok, "profile": profile, "checks": checks,
            "report_block": {"schema": SCHEMA, "ok": ok, "profile": profile, "checks": [{"name": c["name"], "ok": c["ok"], "detail": c["detail"]} for c in checks]}}


def require(result):
    """Raise InvariantRefused unless `result` (from verify) is ok."""
    if not result.get("ok"):
        failed = ["%s: %s" % (c["name"], c["detail"]) for c in result.get("checks", []) if not c["ok"]]
        raise InvariantRefused("writer invariants (%s) FAILED: %s" % (result.get("profile"), " | ".join(failed)))
    return result


def report_block(result):
    """What a writer stores as `report["invariants"]` before saving.  Call `require(result)` first so a failing writer never reaches the save."""
    return dict(result["report_block"])


# --------------------------------------------------------------------------- post-run enforcement (blender_lock.run_registered)
def _spec_report_path(cmd):
    parts = [str(c) for c in cmd]
    if "--" not in parts:
        return None
    for a in parts[parts.index("--") + 1:]:
        if a.lower().endswith(".json"):
            try:
                spec = json.loads(Path(a).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(spec, dict) and spec.get("report"):
                return Path(str(spec["report"]))
    return None


def post_run_problems(cmd, repo_root=None, classify=None):
    """Empty when the writer is not registered with `post_invariants_required`, or its report carries an ok `invariants` block of the registered profile.  A missing spec/report is a problem."""
    if classify is None:
        from tools.phase import writer_gate
        classify = writer_gate.classify
    parts = [str(c) for c in cmd]
    script = None
    for i, c in enumerate(parts[:-1]):
        if c in ("--python", "-P"):
            script = parts[i + 1]
    if not script:
        return []
    try:
        ent = classify(script, repo_root)
    except Exception:
        return []
    # Declaring a profile IS a requirement. The production registry originally
    # supplied profiles without the older boolean, silently skipping all three.
    if not ent or not (ent.get("post_invariants_required") or ent.get("post_invariants_profile")):
        return []
    want = ent.get("post_invariants_profile")
    rp = _spec_report_path(cmd)
    if rp is None or not rp.is_file():
        return ["%s requires writer invariants but its report could not be located (%s)" % (script, rp)]
    try:
        rep = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["%s: report %s is not readable JSON" % (script, rp)]
    blk = rep.get("invariants") if isinstance(rep, dict) else None
    if not isinstance(blk, dict):
        return ["%s: report has no `invariants` block (profile %s required)" % (script, want)]
    if blk.get("ok") is not True:
        return ["%s: invariants block is not ok" % script]
    if want and blk.get("profile") != want:
        return ["%s: invariants profile %r does not match the registered %r" % (script, blk.get("profile"), want)]
    return []


# --------------------------------------------------------------------------- Blender extractor (lazy bpy)
def extract_from_bpy(*obj_names):
    """Plain-dict snapshot of the FIRST named mesh object, with `objects` listing every named object (pass all delivered objects, hidden ones included, for the budget)."""
    import bpy  # noqa: PLC0415  (Blender only)
    objs = [bpy.data.objects[n] for n in obj_names]
    infos = []
    for o in objs:
        me = o.data if o.type == "MESH" else None
        ad_o = o.animation_data.drivers if o.animation_data else []
        ad_m = me.animation_data.drivers if me is not None and me.animation_data else []
        sk = me.shape_keys if me is not None else None
        ad_k = sk.animation_data.drivers if sk is not None and sk.animation_data else []
        drivers = [d.data_path for d in list(ad_o) + list(ad_m) + list(ad_k)]
        infos.append({"name": o.name, "tris": sum(len(p.vertices) - 2 for p in me.polygons) if me is not None else 0,
                      "hidden": bool(o.hide_viewport or o.hide_render or o.hide_get()), "skinned": any(m.type == "ARMATURE" for m in o.modifiers),
                      "material_slots": len(o.material_slots), "drivers": drivers, "drivers_baked": False})
    o = objs[0]
    me = o.data
    n = len(me.vertices)
    verts = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", verts)
    verts = verts.reshape(-1, 3)
    me.calc_loop_triangles()
    faces = np.array([t.vertices[:] for t in me.loop_triangles], np.int64).reshape(-1, 3)
    snap = {"verts": verts, "faces": faces, "basis": None, "key_names": [], "key_relative": {}, "key_data": {}, "objects": infos}
    sk = me.shape_keys
    if sk is not None:
        for kb in sk.key_blocks:
            a = np.empty(len(kb.data) * 3, np.float32)
            kb.data.foreach_get("co", a)
            snap["key_names"].append(kb.name)
            snap["key_relative"][kb.name] = kb.relative_key.name
            snap["key_data"][kb.name] = a.reshape(-1, 3)
        snap["basis"] = snap["key_data"][snap["key_names"][0]]
    groups = [g.name for g in o.vertex_groups]
    w = np.zeros((n, len(groups)), np.float64)
    for v in me.vertices:
        for g in v.groups:
            w[v.index, g.group] = g.weight
    snap.update({"weights": w, "groups": groups, "bones": [b.name for m in o.modifiers if m.type == "ARMATURE" and m.object for b in m.object.data.bones] or None})
    if me.uv_layers.active is not None:
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uv)
        lv = np.empty(len(me.loops), np.int64)
        me.loops.foreach_get("vertex_index", lv)
        snap["uv"], snap["uv_vert"] = uv.reshape(-1, 2), lv
    snap["face_mat"] = np.array([t.material_index for t in me.loop_triangles], np.int64)
    snap["slot_count"] = len(o.material_slots)
    return snap
