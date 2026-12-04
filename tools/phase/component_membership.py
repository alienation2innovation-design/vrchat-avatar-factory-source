"""Pin every vertex of a candidate to exactly one declared component, once, for one topology.

A pin is DECLARED DATA, not a measurement repeated on every candidate: it is derived once from a reference candidate by the product's selectors (avatar-projects/<product>/coverage.json `components.parts[].selector`),
stored hash-bound in the product's membership file, and after that a vertex's part is its id in that topology.  The candidate under test never decides which part its own vertices belong to -- a hand vertex
re-weighted to a neighbouring finger, or to the forearm, is still a hand vertex.

Selectors (pin time only):
  {"object": O}                              the whole object
  {"object": O, "bones": [names]}            vertices whose largest weight is on one of these groups
  {"object": O, "toggle_key": K}             vertices that shape key K moves most (an outfit item is what its own toggle hides); a vertex no toggle moves is given to the item its connected island mostly
                                             belongs to, and a whole island that no toggle moves REFUSES the pin (nothing is guessed)
Every vertex must end in exactly one part or the pin refuses.

carry(): the pin of a successor whose topology changed in ONE authorized part -- protected parts keep their vertices through the validated correspondence, the new vertices belong to that part.

Pure numpy; no bpy."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.phase import component_digest as CD

SCHEMA = "af-component-membership/1"


class PinRefused(Exception):
    pass


def _islands(o):
    n = np.asarray(o["verts"]).shape[0]
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in np.asarray(o["edges"]).reshape(-1, 2):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n)])


def derive(snapshot, parts):
    """{"schema", "objects": {name: {"topology_sha256", "components": {id: [vertex ids]}}}} from the declared parts.  Raises PinRefused naming what could not be placed."""
    out = {"schema": SCHEMA, "pinned_from": snapshot.get("blend"), "objects": {}}
    by_obj = {}
    for p in parts:
        by_obj.setdefault(p["selector"]["object"], []).append(p)
    for name, o in snapshot["objects"].items():
        decl = by_obj.get(name)
        if not decl:
            raise PinRefused("object %s is selected by no declared component" % name)
        n = np.asarray(o["verts"]).shape[0]
        owner = np.full(n, -1, np.int64)
        whole = [p for p in decl if set(p["selector"]) == {"object"}]
        if whole:
            if len(decl) != 1:
                raise PinRefused("object %s is claimed whole by %s and in part by others" % (name, whole[0]["id"]))
            out["objects"][name] = {"component": whole[0]["id"]}
            continue
        w = np.asarray(o["weights"], np.float32)
        dom = w.argmax(axis=1) if w.shape[1] else np.zeros(n, np.int64)
        has_w = (w > 0).any(axis=1) if w.shape[1] else np.zeros(n, bool)
        toggles = [p for p in decl if "toggle_key" in p["selector"]]
        if toggles:
            verts = np.asarray(o["verts"], np.float32)
            disp = np.zeros((n, len(toggles)), np.float32)
            for j, p in enumerate(toggles):
                k = p["selector"]["toggle_key"]
                if k not in o["keys"]:
                    raise PinRefused("%s: shape key %s of component %s does not exist" % (name, k, p["id"]))
                disp[:, j] = np.linalg.norm(np.asarray(o["keys"][k], np.float32) - verts, axis=1)
            moved = disp.max(axis=1) > 0
            best = disp.argmax(axis=1)
            idx = [decl.index(p) for p in toggles]
            owner[moved] = np.asarray(idx)[best[moved]]
        for i, p in enumerate(decl):
            bones = p["selector"].get("bones")
            if bones:
                want = [o["groups"].index(b) for b in bones if b in o["groups"]]
                sel = has_w & np.isin(dom, want) & (owner < 0)
                owner[sel] = i
        if (owner < 0).any():                                      # unplaced vertices: only by the island they are part of, and only when that island already has an owner
            isl = _islands(o)
            for root in np.unique(isl[owner < 0]):
                members = np.nonzero(isl == root)[0]
                owned = owner[members][owner[members] >= 0]
                if not len(owned):
                    raise PinRefused("%s: an island of %d vertices (first %s) is selected by no component" % (name, len(members), members[:5].tolist()))
                vals, counts = np.unique(owned, return_counts=True)
                owner[members[owner[members] < 0]] = vals[counts.argmax()]
        comps = {p["id"]: [int(x) for x in np.nonzero(owner == i)[0]] for i, p in enumerate(decl)}
        empty = [cid for cid, ids in comps.items() if not ids]
        if empty:
            raise PinRefused("%s: component(s) %s select no vertex" % (name, empty))
        out["objects"][name] = {"topology_sha256": CD.topology_sha256(o), "components": comps}
    for name in by_obj:
        if name not in snapshot["objects"]:
            raise PinRefused("declared object %s does not exist in the candidate" % name)
    CD.resolve(snapshot, out)
    return out


def carry(membership, before, after, comparison, vmaps=None):
    """The pin for `after`, given the validated comparison of before -> after.  Objects with the same topology keep their pin.  In an object whose topology changed, every carried vertex keeps its part and
    the new vertices go to the ONE part of that object whose topology changed; anything else refuses."""
    out = {"schema": SCHEMA, "pinned_from": after.get("blend"), "carried_from": membership.get("pinned_from"), "objects": {}}
    for name, ent in membership["objects"].items():
        if name not in after["objects"]:
            raise PinRefused("object %s no longer exists" % name)
        if "component" in ent:
            out["objects"][name] = dict(ent)
            continue
        if comparison["mapping"].get(name) == "index":
            out["objects"][name] = {"topology_sha256": CD.topology_sha256(after["objects"][name]), "components": {k: list(v) for k, v in ent["components"].items()}}
            continue
        m, _ = CD.correspond(before["objects"][name], after["objects"][name], (vmaps or {}).get(name))
        changed = [cid for cid in ent["components"] if not comparison["components"][cid]["topology"]["identical"]]
        new = comparison["new_vertices"].get(name) or []
        if new and len(changed) != 1:
            raise PinRefused("%s: %d new vertices but %d parts changed topology (%s); the new vertices cannot be attributed" % (name, len(new), len(changed), changed))
        comps = {}
        for cid, ids in ent["components"].items():
            t = m[np.asarray(ids, np.int64)]
            comps[cid] = sorted(int(x) for x in t[t >= 0])
        if new:
            comps[changed[0]] = sorted(set(comps[changed[0]]) | set(int(x) for x in new))
        out["objects"][name] = {"topology_sha256": CD.topology_sha256(after["objects"][name]), "components": comps}
    CD.resolve(after, out)
    return out


# --------------------------------------------------------------------------- the product's membership file (one pin per object topology)
def store_path(repo, product):
    return Path(repo) / "avatar-projects" / product / "components" / "membership.json"


def read_store(repo, product):
    p = store_path(repo, product)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"schema": "af-component-membership-store/1", "pins": []}


def add_pin(repo, product, membership):
    """Append a pin (never rewrites an existing one).  Returns True when it was new."""
    store = read_store(repo, product)
    key = json.dumps({n: e.get("topology_sha256") or e.get("component") for n, e in sorted(membership["objects"].items())}, sort_keys=True)
    for pin in store["pins"]:
        if json.dumps({n: e.get("topology_sha256") or e.get("component") for n, e in sorted(pin["objects"].items())}, sort_keys=True) == key:
            return False
    store["pins"].append(membership)
    p = store_path(repo, product)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(store, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    return True


def for_snapshot(repo, product, snapshot):
    """The stored pin whose object topologies are exactly this snapshot's, else None (never a near match)."""
    for pin in reversed(read_store(repo, product)["pins"]):
        try:
            CD.resolve(snapshot, pin)
            return pin
        except CD.MembershipError:
            continue
    return None
