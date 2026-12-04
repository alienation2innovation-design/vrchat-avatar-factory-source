"""The canonical per-avatar project package: `avatar-projects/<id>/PROJECT.json`.

One entry point per avatar, generic over the canonical id. It names the
product and its historical aliases, the approved construction SOURCES (path,
sha256, authority, the objects inside them), the final visual targets, the
candidates (parent, refused, rollback), the open defects, and -- default-deny
-- the WRITERS the product may run: for each stage action, the region it owns,
its derivation from source, the sources it may consume and its status.

A launcher asks this module, never a session statement, an evidence JSON or
the current candidate, what a visible-region action may consume:

    project = load_project(repo_root, "lord-zyvrax")      # any alias
    work = work_request(project, "cuff-source-pilot", repo_root=repo_root)

`work_request` refuses an unregistered action, a writer that is not
SCHEDULABLE, a source whose bytes no longer hash to the record, a 2D source
used for geometry, and objects the source does not carry. What it returns is
exactly what a plan must bind and what the iteration gate compares
(factory/chronicle/iteration.py).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path, PureWindowsPath
from factory.qa import normal_surface as NS
from factory.qa import functional_face as FF
from factory.qa import functional_hand as FH

SCHEMA = "af-avatar-project/1"
PROJECTS_DIR = Path("avatar-projects")
PROJECT_FILE = "PROJECT.json"

#: products that MUST have a package: a missing one refuses, it never
#: silently falls back to the old unbound gate
REQUIRED_PRODUCTS = ("lord-z", "relay")

DERIVATIONS = ("EXACT_SOURCE_EXTRACTION", "SOURCE_SURFACE_TRANSFER",
               "SOURCE_SURFACE_RETOPOLOGY", "READ_ONLY", "TARGET_AUTHORING",
               "RECIPE_REPLAY", "DIAGNOSTIC_SCENE_ASSEMBLY", "NORMAL_SURFACE_DIAGNOSTIC", "FUNCTIONAL_FACE_PREPARATION", FH.DERIVATION)
#: RECIPE_REPLAY (Gary 2026-09-26, Replay R1): re-execute a RECORDED production
#: recipe on its own approved source. Its acceptance is RECIPE FIDELITY, not
#: extraction fidelity: every stage's job equals the bound recipe parameters
#: (only declared rebinding keys may differ), each family consumes its
#: predecessor's EXACT output by sha256, and the stage code is the bound
#: commit. A warped retopology can never meet a 0.5 mm correspondence gate,
#: and forcing one on it would manufacture a FAIL or invite loosening it.
#: Like TARGET_AUTHORING it certifies what was DONE, never how it looks.
REPLAY_DERIVATIONS = ("RECIPE_REPLAY",)
#: TARGET_AUTHORING (Gary 2026-09-25): the final target GOVERNS APPEARANCE and a
#: Meshy-derived component is construction MATERIAL. A target-authoring writer
#: assembles bound components and applies DECLARED, scoped authoring operations
#: toward the writer's `appearance_authority` (a hash-bound 2D target). It has no
#: automatic acceptance -- appearance is judged by Gary; distance, UV and topology
#: figures are technical support, never visual success.
AUTHORING_DERIVATIONS = ("TARGET_AUTHORING",)
GEOMETRY_DERIVATIONS = DERIVATIONS[:3]
STATUSES = ("SCHEDULABLE", "READ_ONLY", "HISTORICAL", "REFUSED")
_SHA = re.compile(r"^[0-9a-f]{64}$")
ASSEMBLY = "DIAGNOSTIC_SCENE_ASSEMBLY"
ASSEMBLY_SCHEMA = "af-diagnostic-scene-sources/1"
IDENTITY_MATRIX = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


class ProjectError(Exception):
    """The package cannot be resolved honestly; nothing may launch."""


# --- acceptance: tolerances bound WITH their meaning -------------------------
#
# A geometry writer's correspondence thresholds are part of the work a plan
# binds, set BEFORE anything is measured, and never taken from a receipt. The
# `meaning` text is bound with them: a p99 of 0.5 mm means nothing until it
# says what was measured, in which direction, and whether anything was left
# out. The postflight (factory/qa/sourcegate.py) recomputes against these.

#: The two measurement directions every acceptance binds.
DIRECTIONS = ("candidate_to_source", "source_to_candidate")
#: The thresholds each direction binds.
THRESHOLDS = ("p99_mm", "max_mm")


#: The recipe stage roles. A PRODUCTION stage writes what the next stage
#: consumes and must PASS; a QA stage measures and its outcome is REPORTED
#: (a replay that hid a QA failure would be the false green the recipe's own
#: g3_poses once was), never silently dropped.
RECIPE_ROLES = ("production", "qa")


def recipe_problems(acceptance) -> list:
    """Problems with a RECIPE_REPLAY acceptance, or []. It binds, per family,
    the stage code commit, the rebinding keys a replay job may change, and
    each stage's role, exact parameters and where those parameters came from."""
    if not isinstance(acceptance, dict) or not isinstance(acceptance.get("recipe"), dict):
        return ["binds no recipe"]
    if not str(acceptance.get("meaning") or "").strip():
        return ["binds a recipe without its meaning"]
    recipe = acceptance["recipe"]
    families = recipe.get("families")
    if not isinstance(families, list) or not families:
        return ["recipe binds no families"]
    problems, names = [], set()
    for k, fam in enumerate(families):
        if not isinstance(fam, dict):
            problems.append("recipe family %d is not an object" % k)
            continue
        name = fam.get("family")
        if not name or name in names:
            problems.append("recipe family %d has no unique name" % k)
        names.add(name)
        if not re.match(r"^[0-9a-f]{7,40}$", str(fam.get("code_commit") or "")):
            problems.append("recipe family %r binds no code commit" % name)
        if not isinstance(fam.get("rebinding_keys"), list):
            problems.append("recipe family %r binds no rebinding_keys" % name)
        if not str(fam.get("deliverable") or "").strip():
            problems.append("recipe family %r names no deliverable" % name)
        stages = fam.get("stages")
        if not isinstance(stages, list) or not stages:
            problems.append("recipe family %r binds no stages" % name)
            continue
        for s in stages:
            if not isinstance(s, dict) or not s.get("stage"):
                problems.append("recipe family %r has an unnamed stage" % name)
                continue
            if s.get("role") not in RECIPE_ROLES:
                problems.append("stage %r role %r" % (s["stage"], s.get("role")))
            if not isinstance(s.get("params"), dict):
                problems.append("stage %r binds no params" % s["stage"])
            if not str(s.get("params_source") or "").strip():
                problems.append("stage %r does not say where its params came from"
                                % s["stage"])
        if not any(isinstance(s, dict) and s.get("role") == "production" for s in stages):
            problems.append("recipe family %r has no production stage" % name)
    return problems


def _finite_positive(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def acceptance_problems(acceptance) -> list:
    """What is wrong with an acceptance block, or [] when it is valid.

    Shape: {"correspondence": {"meaning": <non-empty text>,
    "candidate_to_source": {"p99_mm", "max_mm"},
    "source_to_candidate": {"p99_mm", "max_mm"},
    "min_face_interior_samples": <int >= 1>}}; every threshold a finite
    number > 0 and p99 <= max."""
    if not isinstance(acceptance, dict):
        return ["declares no acceptance block (the correspondence thresholds "
                "and their meaning are part of the bound work)"]
    corr = acceptance.get("correspondence")
    if not isinstance(corr, dict):
        return ["acceptance has no correspondence block"]
    problems = []
    meaning = corr.get("meaning")
    if not isinstance(meaning, str) or not meaning.strip():
        problems.append("acceptance correspondence states no meaning: a threshold "
                        "without what it measures binds nothing")
    for direction in DIRECTIONS:
        block = corr.get(direction)
        if not isinstance(block, dict):
            problems.append("acceptance binds no %s thresholds" % direction)
            continue
        for key in THRESHOLDS:
            if not _finite_positive(block.get(key)):
                problems.append("acceptance %s.%s is %r, not a finite number > 0"
                                % (direction, key, block.get(key)))
        if all(_finite_positive(block.get(k)) for k in THRESHOLDS) \
                and block["p99_mm"] > block["max_mm"]:
            problems.append("acceptance %s.p99_mm %r exceeds its max_mm %r"
                            % (direction, block["p99_mm"], block["max_mm"]))
    floor = corr.get("min_face_interior_samples")
    if not (isinstance(floor, int) and not isinstance(floor, bool) and floor >= 1):
        problems.append("acceptance min_face_interior_samples is %r, not an int >= 1"
                        % (floor,))
    if "appearance" in acceptance:
        problems += appearance_problems(acceptance["appearance"])
    return problems


def appearance_problems(appearance) -> list:
    """The OPTIONAL bound UV-displacement acceptance: {"meaning": <text>,
    "uv_offset_texels": <finite > 0>, "max_area_fraction": <finite in (0, 1]>}.
    When bound, the postflight recomputes the displaced area fraction from
    the proof's raw per-sample texel offsets (factory/qa/sourcegate.py)."""
    if not isinstance(appearance, dict):
        return ["acceptance appearance is %r, not a block" % (appearance,)]
    problems = []
    meaning = appearance.get("meaning")
    if not isinstance(meaning, str) or not meaning.strip():
        problems.append("acceptance appearance states no meaning: a threshold "
                        "without what it measures binds nothing")
    if not _finite_positive(appearance.get("uv_offset_texels")):
        problems.append("acceptance appearance.uv_offset_texels is %r, not a finite "
                        "number > 0" % (appearance.get("uv_offset_texels"),))
    frac = appearance.get("max_area_fraction")
    if not (_finite_positive(frac) and frac <= 1):
        problems.append("acceptance appearance.max_area_fraction is %r, not a finite "
                        "number in (0, 1]" % (frac,))
    return problems


# --- canonical work: the ONE normaliser --------------------------------------

#: The fields a job carries, a plan binds and the launch gate compares.
WORK_FIELDS = ("region", "derivation", "construction_source", "acceptance", "appearance_authority")


def _canon_path(path, repo_root=None):
    if path is None:
        return None
    text = str(path).replace("\\", "/")
    absolute = Path(text).is_absolute() or PureWindowsPath(text).is_absolute()
    if absolute and repo_root is not None:
        try:
            return Path(text).resolve().relative_to(
                Path(repo_root).resolve()).as_posix()
        except (ValueError, OSError):
            pass
    return text


def _canon_sha(sha):
    return sha.lower() if isinstance(sha, str) else sha


def _canon_json(value):
    return json.loads(json.dumps(value, sort_keys=True))


def canonical_work(work, *, repo_root=None) -> dict:
    """{region, derivation, construction_source, acceptance} in ONE canonical
    form: paths posix and repo-relative, sha256 lowercase, objects sorted,
    appearance sources sorted by id and cut to exactly {id, path, sha256},
    acceptance as canonical JSON. Everything else in `work` (product, action,
    the rest of a job) is dropped. Tolerant of malformed input: a malformed
    field stays malformed and simply compares unequal."""
    work = work if isinstance(work, dict) else {}
    if any(k in work for k in ("construction_sources", "assembly_inputs", "assembly", "functional_hand")):
        raise ProjectError("multi-source work must use the tagged construction_source container")
    cs = work.get("construction_source")
    tagged = isinstance(cs, dict) and any(k in cs for k in
        ("schema", "inputs", "assembly", "prepared", "construction_sources", "source", "target", *FH.ROLES, "face_scene", *FH.PINS))
    if tagged and work.get("derivation") not in (ASSEMBLY, NS.DERIVATION, FF.DERIVATION, FH.DERIVATION):
        raise ProjectError("multi-source container is unsupported by this derivation")
    if work.get("derivation") == FH.DERIVATION:
        # Retain every unknown/malformed field, including missing pin keys.
        # Canonical comparison must never collapse a hand container into the
        # legacy id/path/sha256 shape or coerce a malformed path to valid text.
        cs = _canon_json(cs)
        if isinstance(cs, dict):
            for role in (*FH.ROLES, "face_scene", *FH.PINS):
                pin = cs.get(role)
                if isinstance(pin, dict):
                    if isinstance(pin.get("path"), str):
                        pin["path"] = _canon_path(pin["path"], repo_root)
                    if "sha256" in pin:
                        pin["sha256"] = _canon_sha(pin["sha256"])
    elif work.get("derivation") == ASSEMBLY:
        # Retain ALL fields: unknown or malformed additions must not disappear
        # before the existing plan/stamp authority compares the complete work.
        cs = _canon_json(cs)
        if isinstance(cs, dict) and isinstance(cs.get("inputs"), list):
            for inp in cs["inputs"]:
                if not isinstance(inp, dict):
                    continue
                inp["path"] = _canon_path(inp.get("path"), repo_root)
                inp["sha256"] = _canon_sha(inp.get("sha256"))
                prepared = inp.get("prepared")
                if isinstance(prepared, dict):
                    for role in ("scene", "report", "proof", "receipt"):
                        pin = prepared.get(role)
                        if isinstance(pin, dict):
                            pin["path"] = _canon_path(pin.get("path"), repo_root)
                            pin["sha256"] = _canon_sha(pin.get("sha256"))
    elif work.get("derivation") in (NS.DERIVATION, FF.DERIVATION):
        cs = _canon_json(cs)
        if isinstance(cs, dict):
            for role in (("source", "target", "parameters") if work.get("derivation") == FF.DERIVATION else ("source", "target")):
                if isinstance(cs.get(role), dict):
                    cs[role]["path"] = _canon_path(cs[role].get("path"), repo_root)
                    cs[role]["sha256"] = _canon_sha(cs[role].get("sha256"))
    elif isinstance(cs, dict):
        objects = cs.get("objects")
        apps = cs.get("appearance_sources")
        if isinstance(apps, list):
            apps = sorted(
                ({"id": a.get("id"), "path": _canon_path(a.get("path"), repo_root),
                  "sha256": _canon_sha(a.get("sha256"))} if isinstance(a, dict) else a
                 for a in apps),
                key=lambda a: json.dumps(a, sort_keys=True, default=str))
        cs = {"id": cs.get("id"), "path": _canon_path(cs.get("path"), repo_root),
              "sha256": _canon_sha(cs.get("sha256")),
              "objects": (sorted(str(o) for o in objects)
                          if isinstance(objects, list) else objects),
              "appearance_sources": apps}
    acceptance = work.get("acceptance")
    auth = work.get("appearance_authority")
    if isinstance(auth, dict):
        auth = {"id": auth.get("id"), "path": _canon_path(auth.get("path"), repo_root),
                "sha256": _canon_sha(auth.get("sha256"))}
    result = {"region": work.get("region"), "derivation": work.get("derivation"),
            "construction_source": cs,
            "acceptance": None if acceptance is None else _canon_json(acceptance),
            "appearance_authority": auth}
    # Legacy work keeps its exact digest. A registered obligation retains all
    # fields, so omission or a malformed replacement never compares equal.
    if "comparison_obligation" in work:
        result["comparison_obligation"] = _canon_json(work["comparison_obligation"])
    return result


def work_digest(work, *, repo_root=None) -> str:
    """sha256 of the canonical work's canonical JSON."""
    text = json.dumps(canonical_work(work, repo_root=repo_root), sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def first_difference(a: dict, b: dict):
    """The first field (dotted) where two CANONICAL works differ, in the
    order a refusal names it, or None when they are equal."""
    for field in ("region", "derivation"):
        if a.get(field) != b.get(field):
            return field
    ca, cb = a.get("construction_source"), b.get("construction_source")
    if a.get("derivation") in (ASSEMBLY, NS.DERIVATION, FF.DERIVATION, FH.DERIVATION) or b.get("derivation") in (ASSEMBLY, NS.DERIVATION, FF.DERIVATION, FH.DERIVATION):
        if json.dumps(ca, sort_keys=True) != json.dumps(cb, sort_keys=True):
            return "construction_source"
    elif isinstance(ca, dict) and isinstance(cb, dict):
        for key in ("id", "path", "sha256", "objects", "appearance_sources"):
            if ca.get(key) != cb.get(key):
                return "construction_source." + key
    elif ca != cb:
        return "construction_source"
    if FH.DERIVATION in (a.get("derivation"), b.get("derivation")):
        if json.dumps(a.get("acceptance"), sort_keys=True) != json.dumps(b.get("acceptance"), sort_keys=True):
            return "acceptance"
    elif a.get("acceptance") != b.get("acceptance"):
        return "acceptance"
    if a.get("appearance_authority") != b.get("appearance_authority"):
        return "appearance_authority"
    if (("comparison_obligation" in a) != ("comparison_obligation" in b)
            or json.dumps(a.get("comparison_obligation"), sort_keys=True) != json.dumps(b.get("comparison_obligation"), sort_keys=True)):
        return "comparison_obligation"
    return None


def field_value(work: dict, dotted: str):
    """The value at a dotted field of a canonical work."""
    value = work
    for part in dotted.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def _norm(token: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(token or "").strip().lower()).strip("-")


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def package_path(repo_root, product_id) -> Path:
    return Path(repo_root) / PROJECTS_DIR / product_id / PROJECT_FILE


def _all_packages(repo_root):
    root = Path(repo_root) / PROJECTS_DIR
    if not root.is_dir():
        return []
    return sorted(p for p in root.glob("*/" + PROJECT_FILE))


def validate(doc: dict, where: str = "PROJECT.json") -> None:
    """The minimal schema, checked by hand so the gate needs no deps."""
    problems = []
    if doc.get("schema") != SCHEMA:
        problems.append("schema is %r, not %r" % (doc.get("schema"), SCHEMA))
    pid = doc.get("product_id")
    if not pid or _norm(pid) != pid:
        problems.append("product_id %r is not a canonical slug" % pid)
    aliases = doc.get("aliases")
    if not isinstance(aliases, list):
        problems.append("aliases is not a list")
    ids = set()
    for s in doc.get("sources") or []:
        sid = s.get("id")
        if not sid or sid in ids:
            problems.append("source id %r missing or duplicated" % sid)
        ids.add(sid)
        if s.get("kind") not in ("3d", "2d"):
            problems.append("source %r kind %r is not 3d|2d" % (sid, s.get("kind")))
        if not _SHA.match(str(s.get("sha256") or "")):
            problems.append("source %r has no full sha256" % sid)
        if not s.get("path"):
            problems.append("source %r has no path" % sid)
        if not s.get("authority"):
            problems.append("source %r names no authority" % sid)
    for action, w in (doc.get("writers") or {}).items():
        if "functional_hand" in w and w.get("derivation") != FH.DERIVATION:
            problems.append("writer %r functional_hand inputs require %s" % (action, FH.DERIVATION))
        if w.get("status") not in STATUSES:
            problems.append("writer %r status %r" % (action, w.get("status")))
        if w.get("derivation") not in DERIVATIONS:
            problems.append("writer %r derivation %r" % (action, w.get("derivation")))
        if w.get("status") == "SCHEDULABLE":
            if w.get("derivation") == "READ_ONLY":
                problems.append("writer %r is SCHEDULABLE but READ_ONLY" % action)
            if not w.get("region"):
                problems.append("writer %r names no region" % action)
            for sid in w.get("source_ids") or []:
                if sid not in ids:
                    problems.append("writer %r names unknown source %r" % (action, sid))
            if not w.get("source_ids"):
                problems.append("writer %r is SCHEDULABLE with no source" % action)
            if w.get("derivation") in (*GEOMETRY_DERIVATIONS, ASSEMBLY):
                problems.extend("writer %r %s" % (action, p)
                                for p in acceptance_problems(w.get("acceptance")))
            if w.get("derivation") == NS.DERIVATION:
                try:
                    NS.acceptance(w.get("acceptance"))
                except ProjectError as exc:
                    problems.append(str(exc))
            if w.get("derivation") == FF.DERIVATION:
                try:
                    FF.acceptance(w.get("acceptance"))
                except ProjectError as exc:
                    problems.append(str(exc))
            if w.get("derivation") == FH.DERIVATION:
                try:
                    FH.acceptance(w.get("acceptance"))
                except ProjectError as exc:
                    problems.append(str(exc))
            if w.get("derivation") in REPLAY_DERIVATIONS:
                problems.extend("writer %r %s" % (action, p)
                                for p in recipe_problems(w.get("acceptance")))
        if w.get("status") in ("HISTORICAL", "REFUSED") and not w.get("why"):
            problems.append("writer %r is %s without a why" % (action, w.get("status")))
    if problems:
        raise ProjectError("%s is invalid: %s" % (where, "; ".join(problems)))


def load_project(repo_root, token) -> dict:
    """The package that claims `token` (canonical id or any alias), read,
    validated and annotated with `_path` and `_sha256`. Refuses an unknown
    token, a token two packages claim, and a package whose aliases disagree
    with the identity contract's product resolution."""
    want = _norm(token)
    if not want:
        raise ProjectError("no avatar token given")
    claims = []
    for path in _all_packages(repo_root):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ProjectError("%s is unreadable: %s" % (path, exc))
        names = {_norm(doc.get("product_id"))} | {_norm(a) for a in doc.get("aliases") or []}
        if want in names:
            claims.append((path, doc))
    if not claims:
        # an identity-contract alias of a product that has a package
        try:
            from factory.avatar import identity
            resolved = identity.resolve_product(repo_root, token)
            product = resolved.get("product_id") if resolved.get("matched_as") != "unclaimed" else None
        except Exception:                                    # noqa: BLE001
            product = None
        if product and package_path(repo_root, product).is_file():
            return load_project(repo_root, product)
        if product in REQUIRED_PRODUCTS or want in REQUIRED_PRODUCTS:
            raise ProjectError("product %r must have a project package at %s and has none"
                               % (product or want, package_path(repo_root, product or want)))
        raise ProjectError("no project package claims %r" % token)
    if len(claims) > 1:
        raise ProjectError("%r is claimed by %d packages (%s); an alias names ONE product"
                           % (token, len(claims), [str(p) for p, _ in claims]))
    path, doc = claims[0]
    validate(doc, str(path))
    if path.parent.name != doc["product_id"]:
        raise ProjectError("%s sits in %r but declares product %r"
                           % (path, path.parent.name, doc["product_id"]))
    _agree_with_identity(repo_root, doc)
    doc = dict(doc)
    doc["_path"] = str(path)
    doc["_sha256"] = _sha_file(path)
    return doc


def _agree_with_identity(repo_root, doc) -> None:
    """Every package alias the identity contract knows must resolve to the
    package's own product -- an alias may not name a separate product."""
    try:
        from factory.avatar import identity
    except Exception:                                        # noqa: BLE001
        return
    for alias in [doc["product_id"]] + list(doc.get("aliases") or []):
        try:
            got = identity.resolve_product(repo_root, alias)
        except Exception:                                    # noqa: BLE001
            continue
        if got.get("matched_as") == "unclaimed":
            continue
        if got.get("product_id") != doc["product_id"]:
            raise ProjectError("alias %r resolves to product %r in the identity contract, "
                               "not %r; a historical alias may not name a separate product"
                               % (alias, got.get("product_id"), doc["product_id"]))


def source(project: dict, source_id: str) -> dict:
    hits = [s for s in project.get("sources") or [] if s.get("id") == source_id]
    if len(hits) != 1:
        raise ProjectError("project %r has no source %r" % (project.get("product_id"), source_id))
    return hits[0]


def verify_source(repo_root, src: dict) -> dict:
    """Re-hash the source bytes; refuse a missing file or a stale record."""
    path = Path(src["path"])
    if not path.is_absolute():
        path = Path(repo_root) / path
    if not path.is_file():
        raise ProjectError("source %r is missing at %s" % (src["id"], path))
    from factory.qa import packet_guard as _PG
    try:
        _PG.assert_not_region_only(path, what="source %r" % src["id"])
    except _PG.RegionOnlyRefused as exc:
        raise ProjectError(str(exc))
    got = _sha_file(path)
    if got != src["sha256"]:
        raise ProjectError("source %r at %s hashes %s, the record says %s -- stale or wrong bytes"
                           % (src["id"], path, got[:12], src["sha256"][:12]))
    return {"id": src["id"], "path": str(src["path"]).replace("\\", "/"), "sha256": got}


def _need(ok, message):
    if not ok:
        raise ProjectError("diagnostic assembly: " + message)


def _identity(value):
    return (isinstance(value, list) and len(value) == 4
            and all(isinstance(row, list) and len(row) == 4 for row in value)
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) and v == IDENTITY_MATRIX[i][j]
                    for i, row in enumerate(value) for j, v in enumerate(row)))


def _bound_file(root, pin, label):
    _need(isinstance(pin, dict) and set(pin) == {"path", "sha256"}, label + " needs path and sha256 only")
    _need(isinstance(pin["path"], str) and bool(pin["path"])
          and bool(_SHA.fullmatch(str(pin["sha256"]))), label + " invalid binding")
    path = Path(pin["path"])
    path = (path if path.is_absolute() else Path(root) / path).resolve()
    _need(path.is_file(), label + " file missing")
    _need(_sha_file(path) == pin["sha256"], label + " hash mismatch")
    return path


def _read_json(path):
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ProjectError("diagnostic assembly: unreadable import evidence: " + str(exc)) from exc
    _need(isinstance(doc, dict), "import evidence must be an object")
    return doc


def assembly_shape(bound):
    """Strict, deliberately narrow two-source identity append. No fitting."""
    _need(isinstance(bound, dict) and set(bound) == {
        "schema", "product", "lineage_id", "operation", "inputs"}, "unexpected container fields")
    _need(bound["schema"] == ASSEMBLY_SCHEMA and bound["operation"] == "APPEND_IDENTITY",
          "unsupported assembly operation/schema")
    _need(all(isinstance(bound[k], str) and bound[k] for k in ("product", "lineage_id")),
          "product and lineage required")
    inputs = bound["inputs"]
    _need(isinstance(inputs, list) and len(inputs) == 2, "exactly two inputs required")
    for inp in inputs:
        _need(isinstance(inp, dict) and set(inp) == {"id", "path", "sha256", "objects",
              "input_object", "output_object", "transform", "prepared"}, "unexpected input fields")
        _need(bool(re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", str(inp["id"]))), "invalid source ID")
        _need(isinstance(inp["objects"], list) and len(inp["objects"]) == 1
              and isinstance(inp["objects"][0], str) and bool(inp["objects"][0]),
              "exactly one source object per input required")
        _need(all(isinstance(inp[k], str) and inp[k].strip() for k in ("input_object", "output_object")),
              "explicit input and output object names required")
        _need(_identity(inp["transform"]), "only explicit identity transforms are supported; no fit or reflection")
        prepared = inp["prepared"]
        _need(isinstance(prepared, dict) and set(prepared) == {"scene", "report", "proof", "receipt", "acceptance"},
              "complete imported scene/report/proof/receipt/acceptance required")
        _need(not acceptance_problems(prepared["acceptance"]), "invalid imported-source acceptance")
    for key in ("id", "path", "sha256", "output_object"):
        _need(inputs[0][key] != inputs[1][key], "colliding input " + key)
    return inputs


def verify_assembly_sources(bound, *, repo_root, product, lineage_id):
    """Rehash and recheck BOTH prior import chains. Returns measured import rows.

    This reads existing source-import evidence, not Blender geometry. It proves
    the chain and preservation measurements agree; the append writer still has
    to load/re-measure both scenes and the saved/reopened new scene.
    """
    inputs = assembly_shape(bound)
    _need(bound["product"] == product and bound["lineage_id"] == lineage_id,
          "source product/lineage mismatch")
    from factory.qa import sourcegate as SG
    rows, paths_seen = {}, set()
    for inp in inputs:
        raw = _bound_file(repo_root, {k: inp[k] for k in ("path", "sha256")}, inp["id"])
        prepared = inp["prepared"]
        paths = {k: _bound_file(repo_root, prepared[k], inp["id"] + " " + k)
                 for k in ("scene", "report", "proof", "receipt")}
        all_paths = [raw, *paths.values()]
        _need(len(set(all_paths)) == 5 and not set(all_paths) & paths_seen, "colliding source/import artifacts")
        paths_seen.update(all_paths)
        report, proof, receipt = (_read_json(paths[k]) for k in ("report", "proof", "receipt"))
        _need(report.get("schema") == "af-relay-source-import/1"
              and receipt.get("schema") == "af-relay-source-import-receipt/1", "unsupported imported proof chain")
        _need(report.get("product") == product and report.get("lineage_id") == lineage_id,
              "import report belongs to another source product/lineage")
        _need(report.get("source_sha256") == report.get("source_postflight_sha256") == inp["sha256"],
              "import report raw source mismatch")
        _need(_canon_path(report.get("source_path"), repo_root) == _canon_path(inp["path"], repo_root),
              "import report raw path mismatch")
        _need(report.get("saved_reload_verified") is True
              and all(d.get("status") == "DIAGNOSTIC_PREPARATION_ONLY" and d.get("acceptance_gate") is False
                      for d in (report, receipt)), "prior import not a verified diagnostic preparation")
        raw_binding = {k: inp[k] for k in ("id", "path", "sha256", "objects")}
        raw_binding["appearance_sources"] = []
        prior = {"region": "whole-character", "derivation": "EXACT_SOURCE_EXTRACTION",
                 "construction_source": raw_binding, "acceptance": prepared["acceptance"],
                 "operation_id": receipt.get("operation_id"), "action": receipt.get("action")}
        got = proof.get("construction_source")
        _need(canonical_work({**prior, "construction_source": got}, repo_root=repo_root)
              == canonical_work(prior, repo_root=repo_root), "import proof raw binding mismatch")
        _need(proof.get("candidate") == receipt.get("candidate"), "import proof/receipt output mismatch")
        for block, role in ((receipt.get("candidate"), "scene"),
                            ((receipt.get("source_consumption") or {}).get("proof"), "proof")):
            actual, problems = SG._artifact(block, paths["receipt"].parent, role, None)
            _need(not problems and actual == paths[role], "swapped import " + role + " binding")
        problems = SG.postflight(prior, receipt, paths["receipt"].parent)
        _need(not problems, "prior import proof refused: " + "; ".join(problems))
        per_object = proof.get("per_object")
        obj = inp["objects"][0]
        _need(isinstance(per_object, dict) and set(per_object) == {obj}, "prior import object set mismatch")
        row = per_object[obj]
        _need(row == report.get("measurement") and row.get("candidate_object") == inp["input_object"],
              "import report/proof/object mismatch")
        _need(all(v == 0 for values in row["samples"].values() for v in values), "prior import changed positions")
        preservation = row.get("preservation") or {}
        _need(all(preservation.get(k) is True for k in
                  ("position_exact", "triangle_indices_exact", "loop_uv_exact_after_conversion")),
              "prior import did not preserve source geometry/UV")
        error = preservation.get("normal_vector_max_error")
        _need(isinstance(error, (float, int)) and not isinstance(error, bool)
              and math.isfinite(error) and 0 <= error <= 2e-4, "prior import normal preservation failed")
        rows[inp["id"]] = row
    return rows


def _assembly_work(project, action, writer, repo_root, subject_sha256, objects):
    _need(writer.get("status") == "SCHEDULABLE", "writer is not schedulable")
    _need(objects is None and not any(k in writer for k in
          ("objects", "appearance_source_ids", "appearance_authority_id", "construction_sources", "assembly_inputs")),
          "mixed single/multi-source writer fields")
    assembly = writer.get("assembly")
    _need(isinstance(assembly, dict) and set(assembly) == {"operation", "inputs"}, "assembly operation/inputs required")
    specs = assembly["inputs"]
    _need(isinstance(specs, list) and len(specs) == 2, "exactly two input specifications required")
    inputs = []
    for spec in specs:
        _need(isinstance(spec, dict) and set(spec) == {"source_id", "objects", "input_object", "output_object",
              "transform", "prepared"}, "unexpected source specification fields")
        src = source(project, spec["source_id"])
        _need(src.get("kind") == "3d", "assembly requires raw 3D sources")
        _need(isinstance(spec["objects"], list) and all(o in (src.get("objects") or {}) for o in spec["objects"]),
              "unknown source objects")
        _need(src["sha256"] != subject_sha256 and src["sha256"] not in
              (project.get("candidates") or {}).get("all_known", []), "candidate is not a raw construction source")
        inputs.append({**verify_source(repo_root, src),
                       **copy.deepcopy({k: v for k, v in spec.items() if k != "source_id"})})
    _need(writer.get("source_ids") == [i["id"] for i in inputs], "source_ids and assembly inputs differ")
    _need(not acceptance_problems(writer.get("acceptance")), "assembly acceptance required")
    bound = {"schema": ASSEMBLY_SCHEMA, "product": project["product_id"],
             "lineage_id": project.get("lineage_id"), "operation": assembly["operation"], "inputs": inputs}
    verify_assembly_sources(bound, repo_root=repo_root, product=project["product_id"], lineage_id=project.get("lineage_id"))
    return {"product": project["product_id"], "action": action, "region": writer["region"],
            "derivation": ASSEMBLY, "construction_source": bound,
            "acceptance": copy.deepcopy(writer["acceptance"]), "appearance_authority": None}


def work_request(project: dict, action: str, *, repo_root, subject_sha256=None,
                 objects=None) -> dict:
    writer = (project.get("writers") or {}).get(action, {})
    if requires_source_comparison(project, writer) and "comparison_obligation" not in writer:
        raise ProjectError(
            "source-comparison obligation missing for Meshy-derived writer %r in product %r; "
            "register writer.comparison_obligation with current raw sources, parent, scope "
            "and required review rows before opening this writer" % (action, project.get("product_id")))
    comparison = None
    if "comparison_obligation" in writer:
        from factory.qa import source_comparison as SC
        try:
            comparison = SC.bind_project(
                repo_root, project, writer, writer["comparison_obligation"], subject_sha256)
        except SC.ComparisonError as exc:
            raise ProjectError(str(exc)) from exc
    initial_source_admitted = bool(comparison and comparison["parent_use"]["mode"] == "INITIAL_RAW_SOURCE")
    if initial_source_admitted and objects is not None and sorted(objects) != sorted(writer["objects"]):
        raise ProjectError("initial raw admission cannot override PROJECT construction objects")
    work = _work_request(project, action, repo_root=repo_root,
                         subject_sha256=subject_sha256, objects=objects,
                         initial_source_admitted=initial_source_admitted)
    if comparison is not None:
        work["comparison_obligation"] = comparison
    return work


def requires_source_comparison(project, writer):
    """Every schedulable visible Meshy writer, independent of product name.

    READ_ONLY is an explicit non-writer contract. A synthetic lane is excluded
    only when every referenced 3D input explicitly says fixture/synthetic/
    procedural and neither its provider nor authority claims Meshy provenance.
    Derived candidate inputs inherit the project's Meshy comparison obligation.
    """
    if writer.get("status") != "SCHEDULABLE" or writer.get("derivation") == "READ_ONLY":
        return False
    sources = [s for s in project.get("sources", []) if s.get("kind") == "3d"]
    def meshy(src):
        return "meshy" in (str(src.get("provider", "")) + " " + str(src.get("authority", ""))).casefold()
    if not any(meshy(s) for s in sources):
        return False
    selected = set(writer.get("source_ids", [])) | set(writer.get("appearance_source_ids", []))
    inputs = [s for s in sources if s.get("id") in selected]
    synthetic = bool(inputs) and {s.get("id") for s in inputs} == selected and all(
        str(s.get("provider", "")).casefold() in {"fixture", "synthetic", "procedural"}
        and not meshy(s) for s in inputs)
    return not synthetic


def tagged_avatar_authoring(job):
    """A declared visible-authoring job cannot use the no-package legacy route.

    Untagged legacy tools and READ_ONLY jobs retain their existing behavior.
    Synthetic avatar jobs carrying a visible source derivation still register
    their project; their explicit synthetic sources exclude comparison there.
    """
    if not isinstance(job, dict) or job.get("derivation") == "READ_ONLY":
        return False
    if "comparison_obligation" in job:
        return True
    if (job.get("avatar_id") or job.get("product")) and job.get("derivation") in DERIVATIONS:
        return True
    def meshy_source(value):
        if isinstance(value, dict):
            if "meshy" in str(value.get("provider", value.get("source_provider", ""))).casefold():
                return True
            return any(meshy_source(v) for v in value.values())
        return isinstance(value, list) and any(meshy_source(v) for v in value)
    return meshy_source(job)


def _work_request(project: dict, action: str, *, repo_root, subject_sha256=None,
                  objects=None, initial_source_admitted=False) -> dict:
    """What `action` may do on this product: {product, action, region,
    derivation, construction_source{id, path, sha256, objects,
    appearance_sources}, acceptance}.

    Default-deny: an action absent from `writers`, or HISTORICAL/REFUSED,
    refuses. READ_ONLY actions return derivation READ_ONLY and no source.
    A geometry derivation needs a valid `acceptance` (thresholds and their
    meaning, returned as bound), a 3D source whose bytes hash to the record,
    the objects it consumes present in that record, and a source that is
    not the candidate being written from."""
    writers = project.get("writers") or {}
    w = writers.get(action)
    if w is None:
        raise ProjectError("action %r is not a registered writer of %r (default-deny)"
                           % (action, project["product_id"]))
    status = w.get("status")
    if w.get("derivation") == FH.DERIVATION:
        return FH.work(project, action, w, repo_root, objects)
    if "functional_hand" in w:
        raise ProjectError("functional_hand inputs require FUNCTIONAL_HAND_INTEGRATION")
    if w.get("derivation") == FF.DERIVATION:
        return FF.work(project, action, w, repo_root, objects)
    if "functional_face" in w:
        raise ProjectError("functional_face inputs require FUNCTIONAL_FACE_PREPARATION")
    if w.get("derivation") == NS.DERIVATION:
        return NS.work(project, action, w, repo_root, objects)
    if "normal_surface" in w:
        raise ProjectError("normal_surface inputs require NORMAL_SURFACE_DIAGNOSTIC")
    if w.get("derivation") == ASSEMBLY:
        return _assembly_work(project, action, w, repo_root, subject_sha256, objects)
    if any(k in w for k in ("assembly", "construction_sources", "assembly_inputs")):
        raise ProjectError("multi-source fields require DIAGNOSTIC_SCENE_ASSEMBLY")
    if status in ("HISTORICAL", "REFUSED"):
        raise ProjectError("action %r is %s for %r: %s"
                           % (action, status, project["product_id"], w.get("why")))
    if status == "READ_ONLY":
        return {"product": project["product_id"], "action": action,
                "region": w.get("region"), "derivation": "READ_ONLY",
                "construction_source": None, "acceptance": None, "appearance_authority": None}
    derivation = w["derivation"]
    acceptance = None
    if derivation in GEOMETRY_DERIVATIONS:
        # validated here too: a caller may hand an unvalidated document
        bad = acceptance_problems(w.get("acceptance"))
        if bad:
            raise ProjectError("writer %r %s" % (action, "; ".join(bad)))
        acceptance = copy.deepcopy(w["acceptance"])
    sids = list(w.get("source_ids") or [])
    if len(sids) != 1:
        raise ProjectError("writer %r must consume exactly one construction source, names %s"
                           % (action, sids))
    src = source(project, sids[0])
    if derivation in GEOMETRY_DERIVATIONS and src.get("kind") != "3d":
        raise ProjectError("writer %r derives geometry (%s) from a %s source %r; a 2D image "
                           "is never a geometry source" % (action, derivation, src.get("kind"), src["id"]))
    if derivation in REPLAY_DERIVATIONS:
        bad = recipe_problems(w.get("acceptance"))
        if bad:
            raise ProjectError("writer %r %s" % (action, "; ".join(bad)))
        acceptance = copy.deepcopy(w["acceptance"])
    bound = verify_source(repo_root, src)
    # a replay re-executes a recipe ON its approved source: that source is
    # the subject by definition, and is the one thing it may not rewrite.
    # An initial raw import has the same identity only after PROJECT admission
    # verified exact original-source extraction; it grants no output review.
    if (subject_sha256 and bound["sha256"] == subject_sha256
            and derivation not in REPLAY_DERIVATIONS and not initial_source_admitted):
        raise ProjectError("writer %r would use its own subject %s as the construction "
                           "source; a candidate is never its own design source"
                           % (action, subject_sha256[:12]))
    component = (derivation in AUTHORING_DERIVATIONS and src.get("role") == "component"
                 and bool(str(src.get("candidate_receipt") or "").strip()))
    for cand in (project.get("candidates") or {}).get("all_known", []):
        if cand == bound["sha256"] and not component:
            raise ProjectError("source %r is a recorded candidate, not an approved source; only a "
                               "TARGET_AUTHORING writer may consume one, as a declared component "
                               "(role: component, candidate_receipt)" % src["id"])
    known = set((src.get("objects") or {}).keys())
    want = list(objects if objects is not None else (w.get("objects") or []))
    if not want:
        raise ProjectError("writer %r names no source objects it consumes" % action)
    missing = [o for o in want if o not in known]
    if missing:
        raise ProjectError("source %r carries no object(s) %s" % (src["id"], missing))
    # appearance may come from a second approved 3D source (the master's
    # own material and atlas): hash-bound the same way, never 2D
    appearance = []
    for aid in w.get("appearance_source_ids") or []:
        asrc = source(project, aid)
        if asrc.get("kind") != "3d":
            raise ProjectError("appearance source %r of writer %r is %s; the construction "
                               "appearance comes from an approved 3D source" % (aid, action, asrc.get("kind")))
        appearance.append(verify_source(repo_root, asrc))
    authority = None
    if derivation in AUTHORING_DERIVATIONS:
        aid = w.get("appearance_authority_id")
        if not aid:
            raise ProjectError("writer %r is %s and names no appearance_authority_id: target "
                               "authoring must say which target governs appearance" % (action, derivation))
        asrc = source(project, aid)
        if asrc.get("kind") != "2d":
            raise ProjectError("appearance authority %r of writer %r is %s; the governing target is "
                               "an approved 2D reference" % (aid, action, asrc.get("kind")))
        authority = verify_source(repo_root, asrc)
    return {"product": project["product_id"], "action": action, "region": w["region"],
            "derivation": derivation,
            "construction_source": {**bound, "objects": sorted(want),
                                    "appearance_sources": appearance},
            "acceptance": acceptance, "appearance_authority": authority}


def resolve_region(repo_root, token, action, *, subject_sha256=None) -> dict:
    """The full resolution a launcher needs for a visible-region action."""
    project = load_project(repo_root, token)
    work = work_request(project, action, repo_root=repo_root, subject_sha256=subject_sha256)
    return {**work, "project_path": project["_path"], "project_sha256": project["_sha256"],
            "final_target": (project.get("targets") or [None])[0],
            "parent_candidate": (project.get("candidates") or {}).get("parent")}
