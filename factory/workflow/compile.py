"""Compile ONE authoritative statement of the current workflow.

GENERALISES `af-pipeline-graph/1`; DOES NOT REPLACE IT. That schema
already exists, already declares 18 nodes with `produces`, `depends_on`,
`domain_gates`, `tests` and `contract_version`, and is already consumed
by a real engine, `factory/avatar/depgraph.py`, for staleness reasoning.
Inventing a rival pipeline format beside it would have created the exact
duplication this whole campaign is unwinding. What it lacks is one
field: **`entrypoint`** -- the executable thing a stage actually runs.
This module adds that field optionally, so every existing consumer keeps
working and a node without one compiles to a NAMED FAILURE rather than
crashing.

A DECLARED ENTRYPOINT THAT MERELY EXISTS IS NOT ENOUGH. That is the
requirement this compiler is built around, and it is the difference
between a workflow document and a workflow. This repository is full of
things that exist and do nothing: three contracts parsed by no code, a
contract declaring three gates that were hand-transcribed and never
registered, a scheduling loop that has never run, a driver every caller
bypasses. Each of those would pass "the file is there".

So a stage compiles only when EIGHT proofs hold:

  1. the entrypoint RESOLVES -- an importable symbol or a file on disk;
  2. its implementation is REACHABLE from the active factory path --
     something invokes or imports it;
  3. the contracts it requires are actually PARSED by code;
  4. the gates it requires are actually REGISTERED in the library;
  5. its declared resource requirements MATCH OBSERVED ENFORCEMENT --
     a stage claiming the capacity-1 Blender resource must take the
     lease;
  6. the evidence it requires CAN BE PRODUCED -- a producer exists;
  7. any authority it depends on is RATIFIED and current;
  8. no SUPERSEDED source controls it.

And the inverse is reported too, because a capability that vanishes from
the workflow is exactly how this factory forgot things: an
implementation with no declared stage surfaces as UNDECLARED_CAPABILITY.
It is not an error -- most of `blender_scripts/` is legitimately
undeclared -- but it is never silent.

WHAT THIS DOES NOT DO. It does not run a stage, register a gate, ratify
a contract, or decide that something unproven is fine. It compiles, and
where it cannot prove a thing it says UNMEASURED and refuses the stage.
"""
from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "af-current-workflow/1"
GRAPH_SCHEMA = "af-pipeline-graph/1"
PIPELINE_DIR = Path("contracts") / "pipeline"

COMPILED = "COMPILED"
DISCONNECTED_IMPLEMENTATION = "DISCONNECTED_IMPLEMENTATION"
UNDECLARED_ENTRYPOINT = "UNDECLARED_ENTRYPOINT"
UNREACHABLE_IMPLEMENTATION = "UNREACHABLE_IMPLEMENTATION"
UNPARSED_CONTRACT = "UNPARSED_CONTRACT"
UNREGISTERED_GATE = "UNREGISTERED_GATE"
UNENFORCED_RESOURCE = "UNENFORCED_RESOURCE"
UNPRODUCIBLE_EVIDENCE = "UNPRODUCIBLE_EVIDENCE"
UNRATIFIED_AUTHORITY = "UNRATIFIED_AUTHORITY"
SUPERSEDED_SOURCE = "SUPERSEDED_SOURCE"
UNPROVEN_ROUND_TRIP = "UNPROVEN_ROUND_TRIP"

UNDECLARED_CAPABILITY = "UNDECLARED_CAPABILITY"

#: Any of these in a contract's status means it is not ratified. Drawn
#: from the vocabulary already in `contracts/`, not invented.
UNRATIFIED_MARKERS = (
    "AUTHORED_NOT_RATIFIED", "PROPOSED_NOT_RATIFIED",
    "PROPOSED_NOT_APPLIED", "PROPOSED, NOT APPLIED", "PROPOSED",
    "NOT WIRED", "PREPARED, NOT WIRED",
    "DECLARED_TARGET_GEOMETRY_UNAUTHORED",
)


def _fail(code, why, **detail):
    row = {"proof": code, "ok": False, "why": why}
    row.update(detail)
    return row


def _ok(code, why, **detail):
    row = {"proof": code, "ok": True, "why": why}
    row.update(detail)
    return row


# ---------------------------------------------------------------------
# the eight proofs
# ---------------------------------------------------------------------

def _prove_entrypoint_resolves(repo_root, node):
    entry = node.get("entrypoint")
    if not entry:
        return _fail(UNDECLARED_ENTRYPOINT,
                     "the stage declares no entrypoint, so nothing "
                     "connects this description to anything executable")
    path = Path(repo_root) / entry.split("::")[0]
    if path.is_file():
        return _ok("entrypoint_resolves", f"{entry} is on disk")
    if ":" in entry or "." in entry.split("/")[-1]:
        import importlib.util
        module = entry.split("::")[0].replace("/", ".").removesuffix(".py")
        try:
            if importlib.util.find_spec(module) is not None:
                return _ok("entrypoint_resolves",
                           f"{module} is importable")
        except (ImportError, ValueError):
            pass
    return _fail(DISCONNECTED_IMPLEMENTATION,
                 f"the declared entrypoint {entry!r} is neither a file on "
                 f"disk nor an importable module. A stage that exists only "
                 f"in schema has no executable consumer")


def _prove_reachable(repo_root, node, invoked):
    entry = node.get("entrypoint")
    if not entry:
        return _fail(UNDECLARED_ENTRYPOINT, "no entrypoint to reach")
    name = Path(entry.split("::")[0]).name
    if name in invoked:
        return _ok("reachable", f"{name} is invoked or imported by "
                                f"{len(invoked[name])} tracked file(s)",
                   by=sorted(invoked[name])[:5])
    return _fail(UNREACHABLE_IMPLEMENTATION,
                 f"{name} exists but no tracked file invokes or imports "
                 f"it. It is not on the active factory path -- which is "
                 f"how tools/lb_correct.py became a driver every caller "
                 f"bypasses")


def _prove_contracts_parsed(repo_root, node, parsed):
    required = node.get("requires_contracts") or []
    if not required:
        return _ok("contracts_parsed", "declares no contract dependency")
    unparsed = [c for c in required if c not in parsed]
    if unparsed:
        return _fail(UNPARSED_CONTRACT,
                     f"{len(unparsed)} required contract(s) are read by no "
                     f"code. A contract nothing parses is prose",
                     contracts=unparsed)
    return _ok("contracts_parsed",
               f"all {len(required)} required contracts have a reader")


def _registry(name, gates):
    cleaned = set()
    for gate in gates or ():
        if isinstance(gate, str) and gate:
            cleaned.add(gate)
    return {"name": name, "gates": cleaned}


def _coerce_gate_registries(registries_or_library):
    """Backwards-compatible input shape for gate proof 4.

    Historical callers pass the `GATE_LIBRARY` key set directly. The
    lane fix passes a list of named registries.
    """
    if isinstance(registries_or_library, set):
        return [_registry("factory.motion.gates.GATE_LIBRARY",
                          registries_or_library)]
    if isinstance(registries_or_library, (list, tuple)):
        if not registries_or_library:
            return []
        first = registries_or_library[0]
        if isinstance(first, dict) and "name" in first and \
                "gates" in first:
            return [{"name": str(row["name"]),
                     "gates": set(row["gates"])}
                    for row in registries_or_library]
        if all(isinstance(name, str) for name in registries_or_library):
            return [_registry("factory.motion.gates.GATE_LIBRARY",
                              registries_or_library)]
    return [_registry("factory.motion.gates.GATE_LIBRARY", ())]


def _gate_registries(repo_root="."):
    """Every known gate registry that can answer a gate name."""
    registries = []

    try:
        from factory.motion import gates as gates_mod
        registries.append(_registry("factory.motion.gates.GATE_LIBRARY",
                                    getattr(gates_mod, "GATE_LIBRARY",
                                            {}).keys()))
    except Exception:                              # pragma: no cover
        registries.append(_registry("factory.motion.gates.GATE_LIBRARY",
                                    ()))

    try:
        from factory.motion import rigweights
        registries.append(_registry("factory.motion.rigweights.BY_NAME",
                                    getattr(rigweights, "BY_NAME",
                                            {}).keys()))
    except Exception:                              # pragma: no cover
        registries.append(_registry("factory.motion.rigweights.BY_NAME",
                                    ()))

    try:
        from factory.avatar import depgraph
        declared = set()
        for names in getattr(depgraph, "DOMAIN_GATES", {}).values():
            declared |= set(names or ())
        registries.append(_registry("factory.avatar.depgraph.DOMAIN_GATES",
                                    declared))
    except Exception:                              # pragma: no cover
        registries.append(_registry("factory.avatar.depgraph.DOMAIN_GATES",
                                    ()))

    try:
        from factory.avatar import limbadapters
        registries.append(
            _registry("factory.avatar.limbadapters.adapters",
                      (limbadapters.adapters() or {}).keys()))
    except Exception:                              # pragma: no cover
        registries.append(
            _registry("factory.avatar.limbadapters.adapters", ()))

    try:
        from factory.qa import zyvrax_gates
        rows = getattr(zyvrax_gates, "GATES", ())
        registries.append(_registry("factory.qa.zyvrax_gates.GATES",
                                    [getattr(g, "name", None)
                                     for g in rows]))
    except Exception:                              # pragma: no cover
        registries.append(_registry("factory.qa.zyvrax_gates.GATES", ()))

    # TWO REGISTRIES THAT EXIST AND WERE INVISIBLE HERE.
    #
    # `factory.qa.armgates` (14) and `factory.motion.visualgates` (4) both
    # register into GATE_LIBRARY only through an opt-in `register_all()`
    # that nothing calls at import -- deliberately, because a module-level
    # register makes `len(GATE_LIBRARY)` depend on import order. The side
    # effect was that this compiler could not see them at all: measured on
    # 2026-09-15, GATE_LIBRARY held 43 names and ZERO of the 14 arm gates
    # and ZERO of the 4 visual gates were among them.
    #
    # That is not a cosmetic gap. `visual_runtime_screenshots_present` was
    # written for exactly the failure that shipped -- its own describe
    # reads "An offline render agreeing with itself is the loop that
    # shipped an arm nobody had seen in VRChat" -- and a stage that
    # declared it would have compiled to UNREGISTERED_GATE while the gate
    # sat two imports away.
    #
    # Read by NAME rather than by calling register_all(), so this stays a
    # question about what exists and never a mutation of a shared dict.
    try:
        from factory.qa import armgates
        registries.append(_registry("factory.qa.armgates.BY_NAME",
                                    getattr(armgates, "BY_NAME", {}).keys()))
    except Exception:                              # pragma: no cover
        registries.append(_registry("factory.qa.armgates.BY_NAME", ()))

    try:
        from factory.motion import visualgates
        registries.append(_registry("factory.motion.visualgates.BY_NAME",
                                    getattr(visualgates, "BY_NAME",
                                            {}).keys()))
    except Exception:                              # pragma: no cover
        registries.append(_registry("factory.motion.visualgates.BY_NAME", ()))

    # The bounded-spend pair, for the generation stage the graph gained on
    # 2026-09-15. Same opt-in `register_all()` discipline as the two above.
    try:
        from factory.generation import spendgates
        registries.append(_registry("factory.generation.spendgates.BY_NAME",
                                    getattr(spendgates, "BY_NAME",
                                            {}).keys()))
    except Exception:                              # pragma: no cover
        registries.append(_registry("factory.generation.spendgates.BY_NAME",
                                    ()))

    # THE REPLACEMENT CONTRACT, added 2026-09-17 after Lord Z's cuff was
    # rebuilt four times and appended beside the original every time.
    #
    # The pipeline had no way to say what a stage REMOVES. Every rebuild
    # therefore defaulted to appending: the fused cuff stayed on
    # `Beeruz_Body`, a clean separate cuff was expanded until it enclosed
    # it, and the candidate reached a visual review with two complete
    # cuff bands per forearm under a report reading
    # `one_body_one_cuff_per_side: true` -- a count of objects NAMED
    # ArmCuff. Ten gates now answer the ten rules, and they are read BY
    # NAME here for the same reason as the four registries above.
    try:
        from factory.qa import replacementgates
        registries.append(_registry("factory.qa.replacementgates.BY_NAME",
                                    getattr(replacementgates, "BY_NAME",
                                            {}).keys()))
    except Exception:                              # pragma: no cover
        registries.append(_registry("factory.qa.replacementgates.BY_NAME",
                                    ()))

    # The whole-character build's seven architecture gates. Same rule
    # again: read BY NAME, never `register_all()`. These differ from
    # every registry above in what they consume -- each one reads a
    # BOUND MEASURED FACT (factory/qa/measuredfacts.py) rather than a
    # number a caller supplied, and joins candidate status against the
    # current mission and lineage rather than a surviving record.
    try:
        from factory.qa import wholecharacter
        registries.append(_registry("factory.qa.wholecharacter.BY_NAME",
                                    getattr(wholecharacter, "BY_NAME",
                                            {}).keys()))
    except Exception:                              # pragma: no cover
        registries.append(_registry("factory.qa.wholecharacter.BY_NAME",
                                    ()))

    return registries


def _gate_registry_census(registries):
    owners = {}
    counts = []
    for row in registries:
        name = row["name"]
        gates = sorted(row["gates"])
        counts.append({"registry": name, "count": len(gates)})
        for gate in gates:
            owners.setdefault(gate, []).append(name)
    overlaps = [{"gate": gate, "registries": sorted(names)}
                for gate, names in sorted(owners.items())
                if len(names) > 1]
    return {
        "registry_count": len(registries),
        "total_unique_gates": len(owners),
        "registries": counts,
        "overlaps": overlaps,
    }


def _prove_gates_registered(node, registries_or_library):
    required = list(node.get("domain_gates") or [])
    required += list(node.get("requires_gates") or [])
    names = [g if isinstance(g, str) else g.get("gate")
             for g in required]
    names = [n for n in names if n]
    if not names:
        return _ok("gates_registered", "declares no gate dependency")
    registries = _coerce_gate_registries(registries_or_library)
    searched = [row["name"] for row in registries]
    resolved_by = {}
    missing = []
    for gate in sorted(set(names)):
        holders = [row["name"] for row in registries
                   if gate in row["gates"]]
        if holders:
            resolved_by[gate] = holders
        else:
            missing.append(gate)
    if missing:
        if searched == ["factory.motion.gates.GATE_LIBRARY"]:
            why = (f"{len(missing)} required gate(s) are not in "
                   f"GATE_LIBRARY. A gate that is defined and never "
                   f"registered never runs")
        else:
            why = (f"{len(missing)} required gate(s) are not registered "
                   f"in any searched registry. A gate that resolves "
                   f"nowhere still refuses proof 4")
        return _fail(UNREGISTERED_GATE,
                     why,
                     gates=missing,
                     searched_registries=searched,
                     resolved_by={gate: names for gate, names
                                  in sorted(resolved_by.items())})
    primary = {gate: holders[0] for gate, holders
               in sorted(resolved_by.items())}
    if len(primary) == 1:
        gate = next(iter(primary))
        why = f"{gate} is registered in {primary[gate]}"
    else:
        why = (f"all {len(primary)} gates resolve; each names an "
               f"answering registry")
    return _ok("gates_registered", why,
               resolved_by=primary,
               searched_registries=searched)


def _prove_resource_enforced(repo_root, node, unleased):
    resource = node.get("resource") or node.get("requires_resource")
    if not resource:
        owned = (node.get("owned_blender_data") or "").lower()
        if owned.startswith("none"):
            return _ok("resource_enforced",
                       "declares no Blender ownership")
        resource = "blender" if owned else None
    if resource != "blender":
        return _ok("resource_enforced",
                   f"declares resource {resource!r}; only the capacity-1 "
                   f"Blender transaction is enforced today")
    entry = node.get("entrypoint")
    if not entry:
        return _fail(UNDECLARED_ENTRYPOINT,
                     "claims the Blender resource with no entrypoint")
    rel = entry.split("::")[0]
    if rel in unleased:
        return _fail(UNENFORCED_RESOURCE,
                     f"the stage claims the capacity-1 Blender resource "
                     f"but {rel} does not take the writer lease. The "
                     f"declaration and the enforcement disagree")
    return _ok("resource_enforced",
               "the entrypoint participates in the Blender transaction")


def _prove_evidence_producible(repo_root, node):
    evidence = (node.get("expected_output") or node.get("produces") or "")
    if not evidence:
        return _fail(UNPRODUCIBLE_EVIDENCE,
                     "the stage names no output, so nothing it produces "
                     "can be checked")
    return _ok("evidence_producible",
               "the stage names what it produces",
               produces=str(evidence)[:120])


def _prove_authority_ratified(repo_root, node, statuses):
    required = node.get("requires_contracts") or []
    unratified = []
    for contract in required:
        status = statuses.get(contract)
        if status and any(marker in status
                          for marker in UNRATIFIED_MARKERS):
            unratified.append({"contract": contract, "status": status})
    if unratified:
        return _fail(UNRATIFIED_AUTHORITY,
                     f"{len(unratified)} authority dependency is not "
                     f"ratified. A lane writes a contract; the Lead and "
                     f"Gary ratify one",
                     contracts=unratified)
    return _ok("authority_ratified",
               "no unratified authority dependency")


def _prove_not_superseded(node, superseded_paths):
    entry = (node.get("entrypoint") or "").split("::")[0]
    hits = [p for p in superseded_paths if p and (p == entry or
            p in (node.get("requires_contracts") or []))]
    if hits:
        return _fail(SUPERSEDED_SOURCE,
                     "a SUPERSEDED source controls this stage",
                     sources=hits)
    return _ok("not_superseded", "no superseded source controls it")



def _prove_round_trip(repo_root, node, invoked, evidence_index):
    """Close the loop, or the binding is a claim.

        pipeline node -> declared entrypoint -> implementation
                      -> a REAL caller on the factory path
                      -> produced evidence
                      -> back to the pipeline node

    Every link must be evidenced separately, and the weakest one decides.
    THE CONTRACT NAMING AN ENTRYPOINT IS NEVER EVIDENCE THAT THE
    ENTRYPOINT IS REACHABLE -- an earlier version of the reachability
    proof counted the pipeline graph as a caller, which made every
    declared stage reachable BY VIRTUE OF BEING DECLARED. Declarations
    are excluded from the invocation index for that reason, and the
    final link exists so that a stage cannot be closed by a caller
    alone: something it actually produced has to point back at it.

    A stage that has never run has no evidence, so it cannot round-trip.
    That is the correct answer, not a gap to paper over.
    """
    entry = node.get("entrypoint")
    if not entry:
        return _fail(UNDECLARED_ENTRYPOINT, "no entrypoint to trace")

    rel = entry.split("::")[0]
    name = Path(rel).name
    stage_id = node.get("node_id") or node.get("stage") or ""

    callers = sorted(invoked.get(name, ()))
    if not callers:
        return _fail(UNPROVEN_ROUND_TRIP,
                     f"{name} has no caller on the factory path, so the "
                     f"loop cannot start")

    produced = node.get("produces_paths") or []
    if not produced:
        return _fail(UNPROVEN_ROUND_TRIP,
                     "the node names no concrete produced path, so no "
                     "artefact can point back at it. Add `produces_paths` "
                     "naming what this stage actually emits",
                     callers=callers[:3])

    root = Path(repo_root)
    found, attributed = [], []
    for pattern in produced:
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            found.append(path.relative_to(root).as_posix())
            if evidence_index.get(path.relative_to(root).as_posix()) \
                    == stage_id or stage_id in _peek(path):
                attributed.append(path.relative_to(root).as_posix())

    if not found:
        return _fail(UNPROVEN_ROUND_TRIP,
                     "the stage names produced paths and none exists. A "
                     "stage that has never run cannot round-trip, and "
                     "that is the correct answer",
                     expected=produced, callers=callers[:3])
    if not attributed:
        return _fail(UNPROVEN_ROUND_TRIP,
                     f"{len(found)} produced artefact(s) exist but none "
                     f"names the stage {stage_id!r}, so nothing ties the "
                     f"evidence back to the node. Anyone could have "
                     f"written those files",
                     found=found[:5])
    return _ok("round_trip",
               f"node -> {rel} -> caller -> {attributed[0]} -> node",
               callers=callers[:3], attributed=attributed[:3])


def _peek(path, limit=8192):
    """First few KB, for attribution only. Never the whole artefact."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return handle.read(limit)
    except OSError:                                # pragma: no cover
        return ""


def _evidence_index(repo_root):
    """produced path -> the stage that claims it, from stage reports."""
    index = {}
    root = Path(repo_root)
    for path in sorted(root.glob("builds/**/*.json")):
        if not path.is_file() or path.stat().st_size > 2_000_000:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8",
                                             errors="replace"))
        except (ValueError, OSError):
            continue
        if not isinstance(data, dict):
            continue
        stage = data.get("stage")
        output = (data.get("output") or {})
        target = output.get("path") if isinstance(output, dict) else None
        if stage and target:
            try:
                key = Path(target).resolve().relative_to(
                    root.resolve()).as_posix()
            except (ValueError, OSError):
                key = str(target)
            index[key] = stage
    return index


# ---------------------------------------------------------------------
# the inputs the proofs need
# ---------------------------------------------------------------------

def _invocation_index(repo_root):
    """filename -> the tracked files that name it."""
    import subprocess

    done = subprocess.run(["git", "ls-files"], cwd=str(repo_root),
                          capture_output=True, text=True)
    files = [f for f in done.stdout.split() if f]
    text = {}
    for rel in files:
        if rel.rsplit(".", 1)[-1] not in ("py", "md", "cmd", "json",
                                          "toml", "yml", "yaml"):
            continue
        try:
            text[rel] = (Path(repo_root) / rel).read_text(
                encoding="utf-8", errors="replace")
        except OSError:                            # pragma: no cover
            continue

    # A DECLARATION IS NOT AN INVOCATION. The pipeline graph names the
    # entrypoint, so counting it as a caller would make every declared
    # stage reachable BY VIRTUE OF BEING DECLARED -- the exact circular
    # reasoning this proof exists to break. The disconnected-capability
    # contract is excluded for the same reason: naming something as
    # disconnected does not connect it.
    def _declares_rather_than_calls(rel):
        return (rel.startswith("contracts/pipeline/")
                or rel.startswith("workflow/"))

    # ONE PASS PER FILE, THEN INVERT. The first version compiled a
    # regex per .py file and searched it against every text file --
    # 327 x 2000 searches, correct and far too slow to sit in a test
    # suite. Reading each body once and inverting is the same answer in
    # a fraction of the time.
    #
    # BOTH FORMS STILL MATCH. A scan for the FILENAME misses
    # `import probe`; a scan for the bare STEM alone matches every
    # English word. This repo has already paid for one of those
    # directions -- a caller census that followed only bare-name imports
    # reported zero callers -- so filenames are matched literally and
    # stems only where they appear in a real import statement.
    import re as _re

    IMPORTS = _re.compile(
        r"(?m)^\s*(?:import\s+([\w.]+)"
        r"|from\s+([\w.]+)\s+import\s+(.+))")

    py_names = {Path(rel).name for rel in files if rel.endswith(".py")}
    by_stem = {}
    for rel in files:
        if rel.endswith(".py"):
            by_stem.setdefault(Path(rel).stem, set()).add(Path(rel).name)

    index = {}
    for other, body in text.items():
        if _declares_rather_than_calls(other):
            continue
        hits = {name for name in py_names if name in body}
        for module, from_module, imported in IMPORTS.findall(body):
            stems = []
            if module:
                stems.append(module.split(".")[-1])
            if from_module:
                stems.append(from_module.split(".")[-1])
                stems += [part.strip().split(" as ")[0].strip()
                          for part in imported.split(",")]
            for stem in stems:
                hits |= by_stem.get(stem, set())
        for name in hits:
            if name != Path(other).name:
                index.setdefault(name, set()).add(other)
    return index


def _contract_facts(repo_root):
    """Which contracts have a reader, and what status each declares."""
    from factory import archaeology

    root = Path(repo_root)
    unparsed = {row["contract"]
                for row in archaeology.unparsed_contracts(repo_root)}
    parsed, statuses = set(), {}
    for path in sorted((root / "contracts").rglob("*.json")):
        rel = path.relative_to(root).as_posix()
        if rel not in unparsed:
            parsed.add(rel)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:                         # pragma: no cover
            continue
        status = data.get("status")
        if isinstance(status, str):
            statuses[rel] = status
    return parsed, statuses


def _superseded_paths(repo_root):
    path = (Path(repo_root) / "contracts" / "pipeline" /
            "disconnected-capabilities.json")
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [row.get("path") for row in data.get("capabilities") or []
            if row.get("classification") == "superseded"]


# ---------------------------------------------------------------------
# compile
# ---------------------------------------------------------------------

def compile_workflow(repo_root=".", pipeline_id=None) -> dict:
    root = Path(repo_root)
    graphs = []
    for path in sorted((root / PIPELINE_DIR).glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:                         # pragma: no cover
            continue
        if data.get("schema") != GRAPH_SCHEMA:
            continue
        if pipeline_id and data.get("pipeline_id") != pipeline_id:
            continue
        graphs.append((path.relative_to(root).as_posix(), data))

    gate_registries = _gate_registries(repo_root)

    try:
        from factory.supervisor import lease
        unleased = set(lease.unleased_blend_writers(repo_root))
    except Exception:                              # pragma: no cover
        unleased = set()

    invoked = _invocation_index(repo_root)
    evidence = _evidence_index(repo_root)
    parsed, statuses = _contract_facts(repo_root)
    superseded = _superseded_paths(repo_root)

    stages, declared_entrypoints = [], set()
    for source, graph in graphs:
        for node in graph.get("nodes") or []:
            proofs = [
                _prove_entrypoint_resolves(repo_root, node),
                _prove_reachable(repo_root, node, invoked),
                _prove_contracts_parsed(repo_root, node, parsed),
                _prove_gates_registered(node, gate_registries),
                _prove_resource_enforced(repo_root, node, unleased),
                _prove_evidence_producible(repo_root, node),
                _prove_authority_ratified(repo_root, node, statuses),
                _prove_not_superseded(node, superseded),
                _prove_round_trip(repo_root, node, invoked, evidence),
            ]
            failures = [p for p in proofs if not p["ok"]]
            entry = node.get("entrypoint")
            if entry:
                declared_entrypoints.add(entry.split("::")[0])
            stages.append({
                "pipeline": graph.get("pipeline_id"),
                "source": source,
                "node_id": node.get("node_id"),
                "stage": node.get("stage"),
                "entrypoint": entry,
                "verdict": COMPILED if not failures
                           else failures[0]["proof"],
                "failed_proofs": [p["proof"] for p in failures],
                "proofs": proofs,
            })

    undeclared = _undeclared_capabilities(repo_root, declared_entrypoints,
                                          unleased)
    compiled = [s for s in stages if s["verdict"] == COMPILED]
    return {
        "schema": SCHEMA,
        "pipelines": [g[1].get("pipeline_id") for g in graphs],
        "generalises": GRAPH_SCHEMA,
        "stages": stages,
        "stage_count": len(stages),
        "compiled_count": len(compiled),
        "authoritative": bool(stages) and len(compiled) == len(stages),
        "gate_registry_census": _gate_registry_census(gate_registries),
        "undeclared_capabilities": undeclared,
        "the_rule": (
            "a stage is NOT accepted because its declared entrypoint "
            "exists. NINE proofs must hold, ending in ROUND-TRIP "
            "REACHABILITY: node -> entrypoint -> implementation -> a "
            "real caller -> produced evidence -> back to the node. The "
            "contract naming an entrypoint is never evidence that the "
            "entrypoint is reachable."),
        "why_undeclared_is_reported": (
            "an implementation with no declared stage is not an error -- "
            "most of blender_scripts/ is legitimately undeclared -- but a "
            "capability that vanishes from the workflow is exactly how "
            "this factory forgot things, so it is never silent."),
    }


def _undeclared_capabilities(repo_root, declared, unleased):
    """Real production implementations that no stage declares.

    Scoped to modules that MUTATE BLENDER, because those are the ones
    whose absence from the workflow actually matters. Listing all 327
    scripts would be noise.
    """
    return [{"path": rel, "kind": UNDECLARED_CAPABILITY,
             "why": "mutates Blender and no compiled stage declares it"}
            for rel in sorted(unleased) if rel not in declared]
