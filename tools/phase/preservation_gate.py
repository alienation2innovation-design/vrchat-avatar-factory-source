"""Preservation of completed parts, enforced where every Blender writer runs (factory.avatar.blender_lock.run_registered).

BEFORE the writer starts (preflight; a refusal consumes nothing):
  a non-read-only writer whose input is a RETAINED assembled candidate (its topology matches a pin of the product's component membership) must carry `mutable_scope` in its spec:
  [{component, data_types, rows}] -- the part, the data type inside it and, for per-vertex data, the exact rows the job is authorized to change.  A registry entry with `operation: initial_rig`
  (a whole-body rig / rebind) additionally needs `rebind_authorization {by, record}` naming an existing record: it is an initial construction step, not a downstream repair.
AFTER it exits 0 (postflight; a refusal is a failed attempt):
  the output is snapshotted and compared with the input part by part (tools/phase/component_digest.compare) and every difference must lie inside the declared scope
  (factory.avatar.regional_authority.preservation_problems).  Nothing is read from the writer's own report of what it changed.

A writer that can alter APPEARANCE (factory.avatar.reference_package.alters_appearance: a texture output, a scope naming appearance data, or a visible_geometry class with no scope
restricting it to weights / rig) must also name its region and meet that region's reference-package requirements for its stage; this includes texture-only writers, which write no blend.

A product that declares no components (avatar-projects/<product>/coverage.json `components`) is not gated here: its writers behave as before.  There is no off switch for a product that does.
The record `<out_blend>.preservation.json` (af-component-preservation/1) is written for every checked run, pass or fail; a successor whose topology changed inside an authorized part gets its pin carried."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCHEMA = "af-component-preservation/1"
OUT_KEYS = ("out_blend", "out", "output_blend", "output")
TEXTURE_OUT_KEYS = ("out_atlas", "out_normal")
NOT_GATED = ("read_only", "retired_proxy", "paid_generation")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _repo(repo_root):
    return Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]


def product_of(cmd, spec):
    from tools.phase import writer_gate as WG
    if isinstance(spec, dict) and spec.get("product"):
        return str(spec["product"])
    return "lord-z" if WG._touches_lord_z(cmd, spec) else None


class DeclarationInvalid(ValueError):
    """coverage.json exists but its component declaration cannot be read or is malformed: that is damaged protection, never an unprotected product"""


def declaration(repo_root, product):
    """The product's `components` declaration; None when it declares none (no coverage.json, or a readable one with no `components`: the documented component-free product).
    Raises DeclarationInvalid when coverage.json is present but unreadable, not an object, or its `components` is malformed: a damaged file may not remove protection."""
    p = _repo(repo_root) / "avatar-projects" / str(product) / "coverage.json"
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DeclarationInvalid("avatar-projects/%s/coverage.json exists but cannot be read (%s): component protection cannot be established, so no writer runs" % (product, type(exc).__name__)) from exc
    if not isinstance(doc, dict):
        raise DeclarationInvalid("avatar-projects/%s/coverage.json is not a JSON object: component protection cannot be established, so no writer runs" % product)
    if "components" not in doc or doc["components"] is None:
        return None
    comp = doc["components"]
    if isinstance(comp, dict) and not comp:
        return None                                                    # an explicitly empty declaration: component-free
    parts = comp.get("parts") if isinstance(comp, dict) else None
    if not isinstance(comp, dict) or not isinstance(parts, list) or not parts or not all(isinstance(x, dict) and x.get("id") for x in parts):
        raise DeclarationInvalid("avatar-projects/%s/coverage.json declares `components` but it is malformed (expected {parts: [{id}, ...]}): component protection cannot be "
                                 "established, so no writer runs" % product)
    return comp


def snapshot_dir(repo_root):
    return _repo(repo_root) / "builds" / "_avatar" / "_component-snapshots"


def snapshot_of(blend, repo_root=None):
    """The snapshot of a blend, cached by its sha256.  Launches the read-only extractor through the Blender queue when it is not cached.  Tests replace this function."""
    from tools.phase import component_digest as CD
    blend = Path(blend)
    sha = _sha(blend)
    base = snapshot_dir(repo_root) / sha
    if not (base.with_suffix(".json").is_file() and base.with_suffix(".npz").is_file()):
        from factory.avatar import blender_lock as BL
        from factory.blender_locator import locate_blender
        root = _repo(repo_root)
        base.parent.mkdir(parents=True, exist_ok=True)
        exe = locate_blender(root / "config/factory.toml").exe
        cmd = [str(exe), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(root / "tools/phase/component_snapshot.py"), "--", str(blend), str(base)]
        r = BL.run_registered(cmd, "component-snapshot", repo_root=root, wait=True, capture_output=True, text=True, cwd=str(root))
        if r.returncode != 0 or not base.with_suffix(".npz").is_file():
            raise RuntimeError("component snapshot of %s failed: %s" % (blend, ((r.stdout or "") + (r.stderr or ""))[-400:]))
    snap = CD.load(base)
    if (snap.get("blend") or {}).get("sha256") != sha:
        raise RuntimeError("cached snapshot %s is not of this blend" % base)
    return snap, sha


def _entry(cmd, repo_root, classify=None):
    from tools.phase import writer_gate as WG
    script = WG._script_of(cmd)
    if not script or "tools/phase/" not in str(script).replace("\\", "/"):
        return None, None
    try:
        ent = (classify or WG.classify)(script, repo_root)
    except Exception:
        ent = None
    return script, ent


def _spec(cmd):
    parts = [str(c) for c in cmd]
    if "--" not in parts:
        return None, None
    for a in parts[parts.index("--") + 1:]:
        if a.lower().endswith(".json") and Path(a).is_file():
            try:
                d = json.loads(Path(a).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None, None
            return (d if isinstance(d, dict) else None), Path(a)
    return None, None


def _blend_inputs(spec):
    """Every existing .blend the spec names outside its output keys, primary (`blend`) first."""
    found = []

    def walk(key, v):
        if isinstance(v, str) and v.lower().endswith(".blend") and key not in OUT_KEYS and Path(v).is_file():
            found.append((0 if key == "blend" else 1, key, Path(v)))
        elif isinstance(v, dict):
            for k, x in v.items():
                walk(k, x)
        elif isinstance(v, list):
            for x in v:
                walk(key, x)
    for k, v in spec.items():
        walk(k, v)
    out, seen = [], set()
    for _, key, p in sorted(found, key=lambda t: (t[0], t[1])):
        if str(p.resolve()) not in seen:
            seen.add(str(p.resolve()))
            out.append(p)
    return out


def _blend_output(spec):
    return next((Path(spec[k]) for k in OUT_KEYS if isinstance(spec.get(k), str) and spec[k].lower().endswith(".blend")), None)


def _retained(cmd, repo_root, classify=None):
    """(script, entry, spec, product, [(blend path, snapshot, sha, pin)]) for a gated writer; None when nothing here applies."""
    from tools.phase import component_membership as CM
    script, ent = _entry(cmd, repo_root, classify)
    if not ent or ent.get("class") in NOT_GATED:
        return None
    spec, _ = _spec(cmd)
    if spec is None:
        return None
    product = product_of(cmd, spec)
    if not product or declaration(repo_root, product) is None:
        return None
    kept = []
    for p in _blend_inputs(spec):
        snap, sha = snapshot_of(p, repo_root)
        pin = CM.for_snapshot(_repo(repo_root), product, snap)
        if pin is not None:
            kept.append((p, snap, sha, pin))
    return script, ent, spec, product, kept


def preflight(cmd, repo_root=None, classify=None):
    """Problems that stop the writer before Blender starts."""
    from factory.avatar import regional_authority as RA
    from tools.phase import component_digest as CD
    try:
        got = _retained(cmd, repo_root, classify)
    except DeclarationInvalid as exc:
        return ["%s: %s" % (Path(str(_entry(cmd, repo_root, classify)[0])).name, exc)]               # before any snapshot or process
    if got is None:
        return []
    script, ent, spec, product, kept = got
    if not kept:
        return []
    name = Path(script).name
    blend, snap, sha, pin = kept[0]
    texture = any(isinstance(spec.get(k), str) and spec[k] for k in TEXTURE_OUT_KEYS)
    if _blend_output(spec) is None:
        if not texture:
            return []                                             # a job that writes no blend and no texture (an FBX export, a render) makes no successor of the candidate: there is nothing to scope
        return ["%s: %s" % (name, p) for p in _reference_problems(repo_root, ent, spec, product, sha, texture)]      # a texture-only writer: no blend to scope, but it alters appearance
    probs = []
    if ent.get("operation") == "initial_rig":
        auth = spec.get("rebind_authorization")
        rec = (auth or {}).get("record")
        if not isinstance(auth, dict) or not auth.get("by") or not rec or not (_repo(repo_root) / rec).is_file():
            probs.append("%s is an initial rig / rebind: it rewrites the weights of the whole body and removes every other object. Its input %s is a retained assembled candidate (%s), so it does not run as a "
                         "downstream repair; a rebind needs `rebind_authorization {by, record}` naming an existing record, and a declared mutable_scope" % (name, blend.name, sha[:12]))
    scope = spec.get("mutable_scope")
    if scope is None:
        probs.append("%s would write a successor of the retained candidate %s (%s) without a declared mutable_scope [{component, data_types, rows}]; completed parts are protected, so the job must say exactly "
                     "what it may change" % (name, blend.name, sha[:12]))
    else:
        probs += ["%s: %s" % (name, p) for p in RA.scope_problems(scope, set(CD.resolve(snap, pin)))]
    from factory.avatar import region_mechanics as RM                # region records of this exact candidate: declared region/scope/dependencies, and a mutable_scope that reaches no retained row outside it
    probs += ["%s: %s" % (name, p) for p in RM.mutable_scope_problems(_repo(repo_root), product, sha, scope, spec.get("region_change"))]
    probs += ["%s: %s" % (name, p) for p in _reference_problems(repo_root, ent, spec, product, sha, texture)]
    return probs


def _reference_problems(repo_root, ent, spec, product, sha, texture):
    """A job that can alter appearance needs its region's reference package (factory.avatar.reference_package.writer_gate_problems).  Whether it can is derived from the registered
    class, the declared mutable_scope and the outputs.  Its stage is scoped_repair only when the spec's product / lineage / defect_id name a recorded technical defect of this exact
    input, validated the way finish.run_repair validates it; a spec that names another candidate, or anything that fails to validate, is not bound (applied_authoring)."""
    from factory.avatar import reference_package as RP
    bound = False
    if spec.get("defect_id") and spec.get("candidate_sha256") in (None, sha):
        from factory.avatar import finish as FIN
        bound = FIN.defect_binding_problem(_repo(repo_root), product, spec.get("lineage"), spec.get("defect_id"), sha) is None
    return RP.writer_gate_problems(_repo(repo_root), product, sha, spec.get("region_change"), writer_class=ent.get("class"), mutable_scope=spec.get("mutable_scope"),
                                   texture_output=texture, defect_bound=bound)


def postflight(cmd, repo_root=None, classify=None):
    """Problems found by recomputing what changed between the retained input and the new output."""
    from factory.avatar import regional_authority as RA
    from tools.phase import component_digest as CD
    from tools.phase import component_membership as CM
    try:
        got = _retained(cmd, repo_root, classify)
    except DeclarationInvalid as exc:
        return ["%s: %s" % (Path(str(_entry(cmd, repo_root, classify)[0])).name, exc)]
    if got is None:
        return []
    script, ent, spec, product, kept = got
    if not kept:
        return []
    name = Path(script).name
    blend, before, sha, pin = kept[0]
    out = _blend_output(spec)
    if out is None:
        return []                                                 # a texture-only writer: no blend successor to compare
    if not out.is_file():
        return ["%s: declared output %s does not exist, so preservation cannot be shown" % (name, out)]
    after, out_sha = snapshot_of(out, repo_root)
    record = {"schema": SCHEMA, "writer": name, "product": product, "input": {"path": str(blend).replace("\\", "/"), "sha256": sha}, "output": {"path": str(out).replace("\\", "/"), "sha256": out_sha},
              "mutable_scope": spec.get("mutable_scope"), "snapshots": {"input": CD.file_identity(snapshot_dir(repo_root) / sha) if (snapshot_dir(repo_root) / sha).with_suffix(".npz").is_file() else None,
                                                                       "output": CD.file_identity(snapshot_dir(repo_root) / out_sha) if (snapshot_dir(repo_root) / out_sha).with_suffix(".npz").is_file() else None}}
    try:
        vmaps = None
        rp = spec.get("report")
        if rp and Path(rp).is_file():
            try:
                vmaps = (json.loads(Path(rp).read_text(encoding="utf-8")) or {}).get("vertex_maps")
            except (OSError, ValueError):
                vmaps = None
        cmp_ = CD.compare(before, after, pin, vmaps)
        probs = RA.preservation_problems(cmp_, spec.get("mutable_scope") or [])
        record.update({"mapping": cmp_["mapping"], "changed": [[c, t, cmp_["components"][c][t]["row_count"]] for c, t in CD.changed(cmp_)],
                       "new_vertices": {k: len(v) for k, v in cmp_["new_vertices"].items() if v}})
        if not probs and any(v != "index" for v in cmp_["mapping"].values()):
            CM.add_pin(_repo(repo_root), product, CM.carry(pin, before, after, cmp_, vmaps))
    except (CD.AmbiguousMapping, CM.PinRefused, CD.MembershipError) as exc:
        probs = ["%s: %s" % (type(exc).__name__, exc)]
    record.update({"ok": not probs, "problems": probs})
    try:
        Path(str(out) + ".preservation.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    except OSError:
        pass
    return ["%s: %s" % (name, p) for p in probs]


if __name__ == "__main__":                                        # python -m tools.phase.preservation_gate compare <before.blend> <after.blend> [scope.json]  (read-only; prints what changed)
    from factory.avatar import regional_authority as RA
    from tools.phase import component_digest as CD
    from tools.phase import component_membership as CM
    a, b = sys.argv[2], sys.argv[3]
    sa, _ = snapshot_of(a)
    sb, _ = snapshot_of(b)
    pin = CM.for_snapshot(_repo(None), "lord-z", sa)
    c = CD.compare(sa, sb, pin)
    scope = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8")) if len(sys.argv) > 4 else []
    print(json.dumps({"changed": [[x, t, c["components"][x][t]["row_count"]] for x, t in CD.changed(c)], "problems": RA.preservation_problems(c, scope)}, indent=1))
