"""Versioned PRODUCTION RECIPES -- durable knowledge of how a region was
actually built successfully, connected to the stages that execute it.

A recipe lives in `contracts/recipes/<id>.json` (schema
`af-production-recipe/1`). It is product-NEUTRAL: it names executable stages,
the parameters that worked with the evidence they worked, the facts every
new avatar must MEASURE on its own geometry, and the failures already paid
for. It is never an approval: every human verdict and runtime pass it cites
is bound to the exact candidate it was given on and is marked
non-transferable, so a future avatar inherits the METHOD and none of the
verdicts.

Resolution is automatic. `factory/chronicle/iteration.open_iteration`
resolves the recipes that apply to a plan (from the regions its actions work
on and the words of its scope and subject), records their ids, versions and
sha256 in the plan, and a writer inherits that binding; a recipe edited
after the plan opened makes the plan stale, exactly as a new lesson does.

    recipes = applicable(repo_root, regions=["hands-digits"], text="...")
    binding = recipe_set(repo_root, regions=[...], text="...")
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

SCHEMA = "af-production-recipe/1"
RECIPE_DIR = Path("contracts") / "recipes"
_SHA = re.compile(r"^[0-9a-f]{64}$")
_VERSION = re.compile(r"^\d+\.\d+\.\d+$")
#: How a step names what executes it. Each kind is resolved to a file that
#: must exist, so a recipe cannot point at a stage nobody can run.
EXECUTABLE_KINDS = ("blender_stage", "host_module", "unity_bridge", "cli")
#: What a cited verdict or pass may claim. Only CANDIDATE scope exists: a
#: historical approval never transfers to another mesh or avatar.
VERDICT_SCOPES = ("candidate",)


class RecipeError(Exception):
    """A recipe cannot be read or trusted; nothing may rely on it."""


def _canon(doc) -> str:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(doc: dict) -> str:
    return hashlib.sha256(_canon(doc).encode("utf-8")).hexdigest()


def _exists(repo_root: Path, rel: str) -> bool:
    return bool(rel) and (Path(repo_root) / rel).exists()


def _inside(rel) -> bool:
    """A repository-relative path that stays in the repository."""
    p = Path(str(rel or ""))
    return bool(rel) and not p.is_absolute() and not p.drive \
        and ".." not in p.parts


def committed_paths(repo_root, paths):
    """The subset of `paths` committed at HEAD, or None when `repo_root` is
    not the top of a git work tree (the question cannot be answered there).

    A git work tree with no HEAD answers the empty set: nothing is committed.
    """
    root = Path(repo_root).resolve()
    top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root:
        return None
    want = sorted({str(p).replace("\\", "/") for p in paths if _inside(p)})
    if not want:
        return set()
    done = subprocess.run(["git", "-C", str(root), "ls-tree", "--name-only",
                           "HEAD", "--", *want], capture_output=True, text=True)
    if done.returncode != 0:
        return set()
    return {line for line in done.stdout.splitlines() if line}


#: Text evidence is hashed with CRLF folded to LF, so a checkout that rewrote line endings (core.autocrlf, a working copy that predates
#: .gitattributes) and a clean LF checkout agree on the same recipe citation. Binary evidence is hashed byte-for-byte.
TEXT_EVIDENCE_SUFFIXES = (".json", ".jsonl", ".md", ".txt", ".toml", ".yaml", ".yml", ".csv", ".py")


def evidence_sha256(path) -> str:
    """The reproducible hash a recipe cites: bytes of the file, text evidence EOL-normalised (never binary)."""
    path = Path(path)
    data = path.read_bytes()
    if path.suffix.lower() in TEXT_EVIDENCE_SUFFIXES:
        data = data.replace(bytes([13, 10]), bytes([10]))
    return hashlib.sha256(data).hexdigest()


def evidence_problem(repo_root, ev):
    """None when `ev` is honest evidence, else what is wrong with it.

    A committed record (docs/, chronicle/, contracts/, code) is cited by its
    path and must exist. A LOCAL artefact under builds/ -- gitignored, so a
    fresh clone does not have it -- must be cited as {path, sha256}: the
    claim stays checkable, and wherever the file is present it is re-hashed
    and must still be those bytes."""
    if isinstance(ev, str):
        if ev.replace("\\", "/").startswith("builds/"):
            return f"{ev!r} is a local build artefact; cite it as {{path, sha256}}"
        return None if _exists(repo_root, ev) else f"{ev!r} does not exist"
    if isinstance(ev, dict) and ev.get("path") and _SHA.match(str(ev.get("sha256") or "")):
        full = Path(repo_root) / ev["path"]
        if full.is_file():
            got = evidence_sha256(full)
            # A recipe may cite the raw bytes (written on a CRLF host before the EOL-independent rule) or the LF-normalised bytes;
            # either is a real hash of this file. Anything else is a different file.
            if ev["sha256"] not in (got, hashlib.sha256(full.read_bytes()).hexdigest()):
                return f"{ev['path']} hashes {got[:12]}, the recipe cites {ev['sha256'][:12]}"
        elif not str(ev["path"]).startswith("builds/"):
            return f"{ev['path']!r} does not exist"
        return None
    return "evidence must be a committed path or {path, sha256}"


def problems(repo_root, doc: dict) -> list:
    """Everything wrong with one recipe document, or []."""
    repo_root = Path(repo_root)
    out = []
    if not isinstance(doc, dict):
        return ["the recipe is not an object"]
    if doc.get("schema") != SCHEMA:
        out.append(f"schema must be {SCHEMA!r}")
    if not re.match(r"^[a-z0-9][a-z0-9-]{1,62}$", str(doc.get("recipe_id") or "")):
        out.append("recipe_id is missing or malformed")
    if not _VERSION.match(str(doc.get("version") or "")):
        out.append("version must be MAJOR.MINOR.PATCH")
    applies = doc.get("applies_to") or {}
    if not (applies.get("regions") or applies.get("keywords")):
        out.append("applies_to names no regions and no keywords, so no plan "
                   "could ever resolve it")
    if not str(doc.get("transfer_rule") or "").strip():
        out.append("the recipe states no transfer_rule (what a new avatar "
                   "inherits and what it must measure)")
    steps = doc.get("steps")
    if not isinstance(steps, list) or not steps:
        return out + ["the recipe has no steps"]
    ids = set()
    # Lesson seq 59 (b07e0b35): the accepted P-8k rest form and the worn
    # wrist station were made by scripts that lived only in session
    # scratchpads; one had to be recovered from another session's temp
    # folder and the other was gone. Existing on THIS disk is not being
    # COMMITTED: a step's executable must be a repository-relative path
    # committed at HEAD. Outside a git work tree the question cannot be
    # answered and is not asked here (committed_paths -> None).
    committed = committed_paths(repo_root, [
        (s.get("executable") or {}).get("path") for s in steps
        if isinstance(s, dict) and isinstance(s.get("executable"), dict)])
    for k, step in enumerate(steps):
        where = f"step {k} ({step.get('id') if isinstance(step, dict) else '?'})"
        if not isinstance(step, dict) or not step.get("id"):
            out.append(f"{where} has no id")
            continue
        if step["id"] in ids:
            out.append(f"{where} id is duplicated")
        ids.add(step["id"])
        if not str(step.get("purpose") or "").strip():
            out.append(f"{where} states no purpose")
        ex = step.get("executable")
        if not isinstance(ex, dict) or ex.get("kind") not in EXECUTABLE_KINDS:
            out.append(f"{where} names no executable of kind {list(EXECUTABLE_KINDS)}")
        elif not _inside(ex.get("path")):
            out.append(f"{where} executable {ex.get('path')!r} is not a "
                       f"repository-relative path; a producer outside the "
                       f"repository (a session scratchpad) is not COMMITTED")
        elif not _exists(repo_root, ex.get("path")):
            out.append(f"{where} executable {ex.get('path')!r} does not exist")
        elif committed is not None and \
                str(ex["path"]).replace("\\", "/") not in committed:
            out.append(f"{where} executable {ex.get('path')!r} is not "
                       f"COMMITTED at HEAD; recover it as a stage and commit "
                       f"it before a recipe relies on it")
        measure = step.get("measure_per_candidate")
        if not isinstance(measure, list):
            out.append(f"{where} does not list what must be measured per "
                       f"candidate (an empty list must be explicit)")
        for p in step.get("parameters") or []:
            if not isinstance(p, dict) or not p.get("name") or "value" not in p:
                out.append(f"{where} has a parameter without a name and value")
                continue
            if p.get("transferable") not in (True, False):
                out.append(f"{where} parameter {p['name']!r} does not say whether "
                           f"it transfers to another candidate")
            if p.get("transferable") is False and p["name"] not in (measure or []):
                out.append(f"{where} parameter {p['name']!r} is candidate-specific "
                           f"but is not listed under measure_per_candidate")
            bad = evidence_problem(repo_root, p.get("evidence"))
            if bad:
                out.append(f"{where} parameter {p['name']!r}: {bad}")
    for k, v in enumerate(doc.get("verdicts") or []):
        where = f"verdict {k}"
        if v.get("scope") not in VERDICT_SCOPES:
            out.append(f"{where} scope {v.get('scope')!r}; a cited verdict is "
                       f"candidate-scoped and never transfers")
        if not _SHA.match(str(v.get("candidate_sha256") or "")):
            out.append(f"{where} names no full candidate_sha256")
        if v.get("transferable") is not False:
            out.append(f"{where} must be transferable: false")
        bad = evidence_problem(repo_root, v.get("evidence"))
        if bad:
            out.append(f"{where}: {bad}")
    for k, f in enumerate(doc.get("known_failures") or []):
        if not (f.get("what") and f.get("why")):
            out.append(f"known failure {k} needs what and why")
        bad = evidence_problem(repo_root, f.get("evidence"))
        if bad:
            out.append(f"known failure {k}: {bad}")
    return out


def load(repo_root, path) -> dict:
    """One validated recipe, annotated with `_path` and `_sha256`."""
    path = Path(path)
    full = path if path.is_absolute() else Path(repo_root) / path
    try:
        doc = json.loads(full.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RecipeError(f"{full}: {exc}")
    bad = problems(repo_root, doc)
    if bad:
        raise RecipeError(f"{full} is invalid: " + "; ".join(bad))
    root = Path(repo_root).resolve()
    doc["_path"] = (full.resolve().relative_to(root).as_posix()
                    if full.resolve().is_relative_to(root) else full.as_posix())
    doc["_sha256"] = hashlib.sha256(full.read_bytes()).hexdigest()
    return doc


def load_all(repo_root) -> list:
    """Every recipe under contracts/recipes, validated. One invalid recipe
    refuses them all: a registry that silently skips a broken recipe would
    let a plan proceed without the knowledge it was meant to carry."""
    root = Path(repo_root) / RECIPE_DIR
    docs = [load(repo_root, p) for p in sorted(root.glob("*.json"))] if root.is_dir() else []
    seen = {}
    for d in docs:
        if d["recipe_id"] in seen:
            raise RecipeError(f"recipe_id {d['recipe_id']!r} is defined twice "
                              f"({seen[d['recipe_id']]} and {d['_path']})")
        seen[d["recipe_id"]] = d["_path"]
    return docs


def _why(doc: dict, regions, text: str):
    applies = doc.get("applies_to") or {}
    hit = sorted(set(regions or []) & set(applies.get("regions") or []))
    if hit:
        return f"region {', '.join(hit)}"
    low = (text or "").lower()
    words = [w for w in applies.get("keywords") or []
             if re.search(r"\b" + re.escape(w.lower()), low)]
    if words:
        return f"keyword {', '.join(words)}"
    return None


def applicable(repo_root, *, regions=(), text="") -> list:
    """[{recipe_id, version, sha256, path, applies_because}] for a plan that
    works on `regions` and describes itself with `text`."""
    out = []
    for doc in load_all(repo_root):
        why = _why(doc, regions, text)
        if why:
            out.append({"recipe_id": doc["recipe_id"], "version": doc["version"],
                        "sha256": doc["_sha256"], "path": doc["_path"],
                        "applies_because": why})
    return out


def recipe_set(repo_root, *, regions=(), text="") -> dict:
    """The binding a plan records: what resolved, from what, and one digest
    over it, so a later edit of any bound recipe is detectable."""
    found = applicable(repo_root, regions=regions, text=text)
    body = {"resolved_from": {"regions": sorted(set(regions or [])), "text": text or ""},
            "recipes": found}
    return {**body, "digest": digest(body)}


def summary(repo_root, recipe_id: str) -> str:
    """The short text a plan's brief carries for one recipe."""
    doc = next((d for d in load_all(repo_root) if d["recipe_id"] == recipe_id), None)
    if doc is None:
        raise RecipeError(f"no recipe {recipe_id!r}")
    lines = [f"RECIPE {doc['recipe_id']} v{doc['version']} ({doc['_path']}, "
             f"sha256 {doc['_sha256'][:12]})",
             f"  transfer: {' '.join(str(doc['transfer_rule']).split())}"]
    for s in doc["steps"]:
        m = ", ".join(s.get("measure_per_candidate") or []) or "-"
        lines.append(f"  - {s['id']}: {s['executable']['kind']} "
                     f"{s['executable'].get('name') or s['executable']['path']} "
                     f"| measure: {m}")
    for f in doc.get("known_failures") or []:
        lines.append(f"  x {f['what']} -- {f['why']}")
    return "\n".join(lines)
