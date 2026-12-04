"""STOP-order S1/S1b: the Chronicle + derivation gate at the Blender lock (the one choke point every Blender job passes), and the same precondition for host-side garment writers.

Why: the Chronicle precondition lived in `run_visible_writer` / the Supervisor.  tools/phase scripts were launched straight through `blender_lock.run_registered` (or never touched Blender at all: the garment
writers are numpy/pymeshlab scripts that write .npz pieces), so seq 47 ("a declared source is not a consumed source": a visible-region writer declares EXACT_SOURCE_EXTRACTION / SOURCE_SURFACE_TRANSFER /
SOURCE_SURFACE_RETOPOLOGY and its receipt proves consumption) and seq 55 (the final target governs appearance, the Meshy model is the construction material) governed nothing.

Three entry points, one registry (`contracts/pipeline/writer-gate.json`):

  grant(cmd, repo_root)   called by `blender_lock.run_registered` BEFORE the Blender process exists.  A tools/phase script that is not in the registry is refused.  `read_only` scripts pass.  `retired_proxy`
                          scripts are refused.  Every other script on a lord-z candidate gets a `run_started` Chronicle event appended and read back (decisions resolved from BOTH chronicles, seq 47 and seq 55 required in
                          the block); a `visible_geometry` script additionally needs `derivation` in its spec (kind + source sha256 + receipt file); the assemble script needs a verified derivation receipt for every piece.
  begin(script, ...)      the same precondition for a host-side writer (the y4_*/j5_* numpy writers), called at the top of its main().
  verify_piece(npz)       a piece's `<stem>.derivation.json` sidecar (af-derivation-receipt/1) must name a source, a kind, a within-tolerance correspondence and the piece's own sha256.

No receipt, no assemble.  No run_started event, no Blender.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REGISTRY = REPO / "contracts" / "pipeline" / "writer-gate.json"
KINDS = ("EXACT_SOURCE_EXTRACTION", "SOURCE_SURFACE_TRANSFER", "SOURCE_SURFACE_RETOPOLOGY")
#: Gary's 2026-10-12 ruling ("Creator-style construction of separate garments and accessories", PROJECT.json route.custom_construction_scopes `separate_garments_and_accessories`) lets a separate garment be CONSTRUCTED from a Gary-approved design pack when no 3D source exists.  It is a derivation kind
#: ONLY when the receipt names the product and component, the product declares that construction scope (set_by Gary, covers reconstruct_garment) and the receipt's pack_sha256 equals the recorded Gary approval of that component's pack: nothing about it is taken on trust from the receipt.
PACK_KIND = "AUTHORED_FROM_APPROVED_PACK"
PACK_SCOPE = "separate_garments_and_accessories"
CLASSES = ("read_only", "non_visible", "visible_geometry", "retired_proxy", "paid_generation")
REQUIRED_SEQ = (47, 55)                       # lord-z: the derivation rule and the final-target-governs lesson
_LORD_Z = re.compile(r"lord[-_]?z", re.I)
_SHA = re.compile(r"^[0-9a-f]{64}$")


class GateRefused(RuntimeError):
    pass


#: Gary's ruling (order S6, lord-z seq 395, scope "every Lord Z writer"): the Beeruz-era clothed model is NOT Lord Z.  No lord-z writer, binding, plan or receipt may read it as a source.
BANNED_SOURCES = {
    "sha256": ("7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5cf941ec03d1f",      # lord-beeruz-0.1.0-meshy-master.blend
               "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037"),     # its Meshy GLB (generation 01a051c4)
    "markers": ("lord-beeruz", "01a051c4", "meshy-full-body/model.glb", "7f6fdab0", "54cde75e"),
}


def banned_source_problems(obj, where="input"):
    """Reasons `obj` (a spec, a derivation declaration, a receipt, a binding record) names the Beeruz master as a source.  Empty = clean."""
    blob = json.dumps(obj, default=str).lower().replace("\\\\", "/").replace("\\", "/") if not isinstance(obj, str) else obj.lower().replace("\\", "/")
    hits = [m for m in BANNED_SOURCES["markers"] + BANNED_SOURCES["sha256"] if m.lower() in blob]
    return ["%s names the Beeruz master (%s): Gary's ruling, lord-z seq 395 -- it is not a Lord Z source; the B-pack sheets are the clothing authority" % (where, h) for h in dict.fromkeys(hits)]


def load_registry(repo_root=None):
    p = Path(repo_root or REPO) / "contracts" / "pipeline" / "writer-gate.json"
    return json.loads(p.read_text(encoding="utf-8"))


def rel(script, repo_root=None):
    p = Path(str(script).replace("\\", "/"))
    root = Path(repo_root or REPO).resolve()
    try:
        return p.resolve().relative_to(root).as_posix()
    except ValueError:
        s = p.as_posix()
        i = s.find("tools/phase/")
        return s[i:] if i >= 0 else s


def classify(script, repo_root=None):
    reg = load_registry(repo_root)["scripts"]
    ent = reg.get(rel(script, repo_root))
    return ent


def _script_of(cmd):
    parts = [str(c) for c in cmd]
    for i, c in enumerate(parts[:-1]):
        if c in ("--python", "-P"):
            return parts[i + 1]
    return None


def _spec_of(cmd):
    parts = [str(c) for c in cmd]
    if "--" in parts:
        tail = parts[parts.index("--") + 1:]
        for a in tail:
            if a.lower().endswith(".json") and Path(a).is_file():
                try:
                    return json.loads(Path(a).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return None
    return None


def _touches_lord_z(cmd, spec):
    if any(_LORD_Z.search(str(a)) for a in cmd):
        return True
    return bool(spec is not None and _LORD_Z.search(json.dumps(spec)[:200000]))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_pack_authority(d, *, where="derivation", repo_root=None):
    """Problems (empty = verified) with an AUTHORED_FROM_APPROVED_PACK declaration: the receipt must name product and component; the product's PROJECT.json must declare the `separate_garments_and_accessories` scope set by Gary covering reconstruct_garment; and the receipt's pack_sha256
    must equal the APPROVED pack hash recorded for that component in the product's design-pack-approvals.json."""
    root = Path(repo_root or REPO)
    r = d.get("receipt")
    try:
        rec = json.loads(Path(r).read_text("utf-8"))
    except Exception:
        return ["%s: receipt %r is not readable JSON" % (where, r)]
    probs = []
    product, comp = rec.get("product"), rec.get("component")
    if not product or not comp:
        return ["%s: the receipt must name `product` and `component`" % where]
    proj = root / "avatar-projects" / str(product)
    try:
        project = json.loads((proj / "PROJECT.json").read_text("utf-8"))
        scopes = (project.get("route") or {}).get("custom_construction_scopes") or []
    except Exception:
        return ["%s: %s has no readable PROJECT.json" % (where, product)]
    ok_scope = [x for x in scopes if x.get("id") == PACK_SCOPE and x.get("set_by") == "Gary" and "reconstruct_garment" in (x.get("covers") or [])]
    if not ok_scope:
        probs.append("%s: %s declares no `%s` construction scope set by Gary that covers reconstruct_garment" % (where, product, PACK_SCOPE))
    try:
        packs = json.loads((proj / "designs" / "design-pack-approvals.json").read_text("utf-8")).get("packs") or {}
    except Exception:
        return probs + ["%s: %s has no readable design-pack-approvals.json" % (where, product)]
    ap = packs.get(comp)
    if not ap or ap.get("status") != "APPROVED" or ap.get("approved_by") != "Gary":
        probs.append("%s: component %r has no APPROVED-by-Gary design pack in design-pack-approvals.json" % (where, comp))
    elif not _SHA.match(str(rec.get("pack_sha256", ""))) or rec.get("pack_sha256") != ap.get("pack_sha256"):
        probs.append("%s: the receipt's pack_sha256 does not equal the approved pack hash for %r" % (where, comp))
    return probs


def verify_derivation(d, *, where="derivation", repo_root=None):
    """A derivation declaration: kind, source_sha256 (64 hex), receipt (an existing file)."""
    probs = []
    if not isinstance(d, dict):
        return ["%s: missing (seq 47: a visible-region writer declares one of %s)" % (where, ", ".join(KINDS))]
    if d.get("kind") == PACK_KIND:
        probs += verify_pack_authority(d, where=where, repo_root=repo_root)
    elif d.get("kind") not in KINDS:
        probs.append("%s: kind %r is not one of %s (generic procedural replacement is not a derivation)" % (where, d.get("kind"), ", ".join(KINDS + (PACK_KIND,))))
    if not _SHA.match(str(d.get("source_sha256", ""))):
        probs.append("%s: no source_sha256" % where)
    r = d.get("receipt")
    if not r or not Path(r).is_file():
        probs.append("%s: receipt %r does not exist" % (where, r))
    return probs


def verify_piece(npz, repo_root=None):
    """Problems with a garment piece's derivation receipt (empty = verified).  Sidecar: <stem>.derivation.json."""
    npz = Path(npz)
    side = npz.with_suffix(".derivation.json")
    if not side.is_file():
        return ["%s: no derivation receipt (%s)" % (npz.name, side.name)]
    try:
        r = json.loads(side.read_text(encoding="utf-8"))
    except ValueError:
        return ["%s: receipt is not JSON" % npz.name]
    probs = list(banned_source_problems({k: r.get(k) for k in ("source_path", "source_sha256", "source_task", "kind", "note", "source")}, npz.name))
    if r.get("schema") != "af-derivation-receipt/1":
        probs.append("%s: receipt schema %r" % (npz.name, r.get("schema")))
    if r.get("kind") not in KINDS:
        probs.append("%s: receipt kind %r is not a seq-47 derivation kind" % (npz.name, r.get("kind")))
    if not _SHA.match(str(r.get("source_sha256", ""))):
        probs.append("%s: receipt names no source sha256" % npz.name)
    if r.get("npz_sha256") != sha256_file(npz):
        probs.append("%s: receipt npz_sha256 does not match the piece (the piece changed after it was derived)" % npz.name)
    c = r.get("correspondence") or {}
    try:
        if not (float(c["p95_mm"]) <= float(c["tolerance_mm"])):
            probs.append("%s: correspondence p95 %s mm exceeds tolerance %s mm" % (npz.name, c["p95_mm"], c["tolerance_mm"]))
        if c.get("max_tolerance_mm") is not None and not (float(c["max_mm"]) <= float(c["max_tolerance_mm"])):
            probs.append("%s: correspondence max %s mm exceeds the max tolerance %s mm" % (npz.name, c["max_mm"], c["max_tolerance_mm"]))
    except (KeyError, TypeError, ValueError):
        probs.append("%s: receipt has no correspondence p95/tolerance (a receipt must PROVE consumption)" % npz.name)
    if r.get("proxy"):
        probs.append("%s: piece is labelled a proxy; a proxy is never a garment source" % npz.name)
    return probs


def _run_started(region, stage, candidate, repo_root, chronicle=None, authority_resolver=None):
    from factory.chronicle.run_record import require_run_started
    rr = require_run_started(repo_root or REPO, avatar_id="lord-z", region=region, stage=stage, candidate=candidate, chronicle=chronicle, authority_resolver=authority_resolver)
    seqs = {int(d["seq"]) for d in rr["decisions"] if d["avatar"] == "lord-z"}
    missing = [s for s in REQUIRED_SEQ if s not in seqs]
    if missing:
        raise GateRefused("GATE REFUSED: the decisions block for region %r lacks lord-z seq %s (seq 47 derivation rule, seq 55 final target governs); a writer without them is operating outside the rulings" % (region, missing))
    return rr


def begin(script, *, region=None, candidate="host-side", repo_root=None, chronicle=None, authority_resolver=None, derivation=None, invocation_sha256=None):
    """Host-side precondition for a numpy/pymeshlab writer.  Returns the run record.  Refuses a retired proxy writer; a visible_geometry writer must declare its derivation kind and source sha256 up front (the receipt file is written with the piece and verified by verify_piece at assemble)."""
    ent = classify(script, repo_root)
    name = rel(script, repo_root)
    if ent is None:
        raise GateRefused("GATE REFUSED: %s is not in contracts/pipeline/writer-gate.json (every writer is classified, or it does not run)" % name)
    if ent["class"] == "retired_proxy" and os.environ.get("AF_PROXY_TOOL") != "1":
        raise GateRefused("GATE REFUSED: %s is a RETIRED garment-shell writer (%s). It may run only as a clearance/proxy tool with AF_PROXY_TOOL=1 and its output is never a garment source." % (name, ent.get("why", "")))
    if ent["class"] == "read_only":
        return None
    bp = banned_source_problems({"derivation": derivation, "candidate": str(candidate)}, name)
    if bp:
        raise GateRefused("GATE REFUSED (%s): %s" % (name, "; ".join(bp)))
    if ent["class"] == "visible_geometry":
        d = derivation or {}
        probs = []
        if d.get("kind") not in KINDS:
            probs.append("derivation kind %r is not one of %s" % (d.get("kind"), ", ".join(KINDS)))
        if not _SHA.match(str(d.get("source_sha256", ""))):
            probs.append("derivation names no source_sha256")
        if probs:
            raise GateRefused("GATE REFUSED (%s): %s" % (name, "; ".join(probs)))
    _repair_allowance(name, repo_root, invocation_sha256=invocation_sha256)
    return _run_started(region or ent.get("region", "garments-lower"), name, candidate, repo_root, chronicle, authority_resolver)


def _repair_allowance(name, repo_root, *, invocation_sha256=None):
    """A ledgered writer (contracts/pipeline/repair-ledger-binding.json) does not start when its R6 allowance is used up or a precondition of its cycle has no Chronicle record.  Checked BEFORE the run_started row is
    appended, so a refused launch consumes nothing.  There is no off switch."""
    from tools.phase import repair_launch_gate as RLG
    try:
        if invocation_sha256 is None:
            RLG.enforce(name, repo_root)
        else:
            RLG.enforce(name, repo_root, invocation_sha256=invocation_sha256)
    except RLG.LaunchRefused as exc:
        raise GateRefused(str(exc)) from exc


def grant(cmd, repo_root=None, chronicle=None, authority_resolver=None):
    """Called by blender_lock.run_registered before Blender exists.  Returns the run record, or None when no gate applies."""
    s = _script_of(cmd)
    if not s:
        return None
    norm = str(s).replace("\\", "/")
    if "tools/phase/" not in norm:
        return None                               # supervised authoring scripts go through run_visible_writer
    spec = _spec_of(cmd)
    name = rel(s, repo_root)
    ent = classify(s, repo_root)
    if ent is None:
        raise GateRefused("GATE REFUSED: %s is not in contracts/pipeline/writer-gate.json (class read_only | non_visible | visible_geometry | retired_proxy). An unclassified Blender script does not run." % name)
    cls = ent["class"]
    if cls == "retired_proxy":
        raise GateRefused("GATE REFUSED: %s is a retired garment-shell writer: %s" % (name, ent.get("why", "")))
    if cls == "read_only" or not _touches_lord_z(cmd, spec):
        return None
    if os.environ.get("AF_WRITER_GATE", "").lower() == "off":
        return None
    probs = []
    probs += banned_source_problems(spec, name) if spec else []
    if cls == "visible_geometry":
        probs += verify_derivation((spec or {}).get("derivation"), repo_root=repo_root)
    if ent.get("verifies_pieces") and spec:
        for pc in spec.get("pieces", []):
            probs += verify_piece(pc["npz"], repo_root)
    if probs:
        raise GateRefused("GATE REFUSED (%s): %s" % (name, "; ".join(probs[:8]) + (" ..." if len(probs) > 8 else "")))
    candidate = str((spec or {}).get("out") or (spec or {}).get("tag") or name)
    return _run_started(ent.get("region", "final-assembly"), name, candidate, repo_root, chronicle, authority_resolver)
