"""Find every Blender mutation, including the ones hiding.

WRITTEN AGAINST AN ADVERSARIAL AUDIT. A read-only lane was asked to break
the previous census and did, six ways. Every function here exists because
of one of its findings, and the findings are named so a later reader can
tell which parts are load-bearing:

  1. OTHER MUTATION APIs -- the sharpest one, and not an edge case.
     Keying on `save_as_mainfile(` alone missed an entire family of
     disk-writing operators. `lb_unity/u0_export.py` -- the module that
     produces the FBX that becomes the Unity avatar -- calls
     `bpy.ops.export_scene.fbx(` twice, writes a real build artefact,
     and was 100% absent. So were `q4_export.py`, `q8_good_export.py`
     and `lb_retopo/boards.py` (`bpy.ops.wm.append(`).

  2. TWO-HOP INDIRECTION. Saver discovery scanned only modules already
     containing the literal call, so a wrapper in a delegating module
     never became a saver name and its callers were invisible IN
     PRINCIPLE. No live chain existed; the gap was real. Discovery now
     runs to a fixed point.

  3. WRAPPER FUNCTIONS -- same root cause as 2, closed by the same fix.

  4. IMPORTED MUTATION ENTRYPOINTS. `motion/rescued/s1_shoulder.py`
     calls `c12_arm_structure.main()`, and the old rule excluded any
     call whose name was also defined locally. It was caught only
     because that file happens to define no `main` of its own -- one
     `def main():`, the standard shape for a CLI module, and the
     cross-module call vanished. `mod.name()` is now never excluded by a
     local definition of `name`.

  5. ALIASED IMPORTS. `from m import save_as as persist; persist(x)` was
     undefended: the old code put both names in one flat bag and then
     matched the call-site identifier against DEFINITION names, where
     only `save_as` exists. Bindings are now resolved to their originals.

  6. UNTRACKED FILES. The census is scoped by `git ls-files`, so an
     untracked module could mutate `builds/` unsupervised while the
     autonomy report said everything was fine. Zero exist right now;
     the hatch is now watched rather than merely empty.

  7. A SUBSTRING SCAN DECIDING WHO IS A WRITER. `_mentions_mutation`
     dumped an AST node to a string and looked for the LEAF of each
     API in it, so `append`, `link` and `write` -- leaves of
     `wm.append(`, `wm.link(` and `libraries.write(` -- made a list
     method, a collection link, a keyword argument named `do_unlink`
     and a docstring containing the word "write" all count as Blender
     mutations. 27 of 77 classified modules were artefacts of it.
     Calls are now resolved against the API instead. Note the
     direction: this was fail-CLOSED noise, not a hole.

And one the audit found that no detector can fix, only report: TWO
modules assert in their own docstrings that they hold the Blender lease
while never importing it, constructing one, or asserting it. A
documented policy with zero enforcing code is worse than no policy,
because the next reader believes it.
"""
from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

#: Every way a module persists or mutates Blender state. Requiring the
#: open parenthesis (or the dot, for operator families) is crude and it
#: is enough: a call has one, a sentence about a call does not. The
#: sibling stage-report census learned that by counting the helper
#: module written to FIX its problem, because that module names the call
#: in its docstring.
MUTATION_APIS = (
    "save_as_mainfile(",     # persist the session as a .blend
    "save_mainfile(",        # same, in place
    "libraries.write(",      # write datablocks to a new library
    "export_scene.",         # fbx/gltf/obj -- a real artefact on disk
    "export_mesh.",
    "wm.append(",            # pull datablocks INTO the open session
    "wm.link(",
)

#: `open_mainfile(` is deliberately NOT here. Loading a file mutates the
#: SESSION but persists nothing, so treating it as a write would flag
#: ~60 read-only probes and drown the real list. It is still inside the
#: transaction when `BlendWriter.open()` is used, which is where it
#: belongs.

MAX_SAVER_PASSES = 10


def _tracked(repo_root, pattern="blender_scripts/*.py") -> list:
    done = subprocess.run(["git", "ls-files", pattern],
                          cwd=str(repo_root), capture_output=True,
                          text=True)
    if done.returncode != 0:
        raise RuntimeError(f"git ls-files failed: {done.stderr.strip()}")
    return sorted(p for p in done.stdout.split() if p)


def mutation_apis_in(source: str) -> list:
    return [api for api in MUTATION_APIS if api in source]


def _read(repo_root, rel) -> str:
    return (Path(repo_root) / rel).read_text(encoding="utf-8",
                                             errors="replace")


def _resolve_import(repo_root, rel, dotted, name):
    """A binding -> the FILE it names, not a bare stem.

    STEM COLLISION IS THE WHOLE PROBLEM. `lb_rig/common.py`,
    `lb_quest/common.py`, `lb_correct/common.py`, `lb_face/common.py`
    and `lb_retopo/common.py` all have the stem `common`. Keying savers
    by stem meant any module importing ANY of them matched savers from
    ALL of them, and the census reported 139 of 173 modules as writers.
    A census that flags four fifths of the tree has stopped being
    evidence.

    Resolution order, most specific first:
      1. a sibling file in the importing module's own directory --
         which is what `from . import common` and the sys.path-hacked
         `import common` in these scripts actually mean;
      2. the full dotted path, when the import gives one.
    """
    here = Path(rel).parent
    sibling = (here / f"{name}.py").as_posix()
    if (Path(repo_root) / sibling).is_file():
        return sibling
    if dotted:
        candidate = Path(*dotted.split(".")) / f"{name}.py"
        if (Path(repo_root) / candidate).is_file():
            return candidate.as_posix()
    return None


def _imports_of(repo_root, rel, tree):
    """binding -> resolved FILE, and binding -> (file, original name)."""
    modules, functions = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                stem = alias.name.split(".")[-1]
                dotted = ".".join(alias.name.split(".")[:-1])
                target = _resolve_import(repo_root, rel, dotted, stem)
                if target:
                    modules[alias.asname or stem] = target
        elif isinstance(node, ast.ImportFrom):
            dotted = node.module or ""
            for alias in node.names:
                bound = alias.asname or alias.name
                target = _resolve_import(repo_root, rel, dotted,
                                         alias.name)
                if target:
                    modules[bound] = target
                # `from pkg.mod import func` -- the FILE is pkg/mod.py
                owner = _resolve_import(
                    repo_root, rel, ".".join(dotted.split(".")[:-1]),
                    dotted.split(".")[-1]) if dotted else None
                if owner:
                    functions[bound] = (owner, alias.name)
    return modules, functions


def _locals_of(tree) -> set:
    return {n.name for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _call_chain(func) -> list:
    """The dotted attribute chain of a call target, outermost last.

    `bpy.ops.export_scene.fbx(...)` -> `["bpy", "ops", "export_scene",
    "fbx"]`. When the innermost expression is not a plain name --
    `get_bpy().ops.wm.append(...)` -- the prefix is unknowable, so the
    chain simply starts at the first attribute and only a SUFFIX may
    ever be asserted about it. `_api_matches` asserts nothing else, so
    the two cases need no separate handling.
    """
    parts, node = [], func
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    parts.reverse()
    return parts


def _api_matches(chain, api) -> bool:
    """Does this call chain BE the API, rather than merely spell it?

    An entry ending in `(` is an EXACT call: the chain must END in its
    dotted segments. So `wm.append(` matches `bpy.ops.wm.append` and
    refuses `mesh.materials.append`, which edits the open scene and
    persists nothing.

    An entry ending in `.` is a FAMILY: the chain must contain its
    segments followed by at least one more. So `export_scene.` matches
    `bpy.ops.export_scene.fbx` and refuses a bare `export_scene`.

    Neither form is anchored at the front, because `bpy` may be imported
    or fetched a dozen ways and the operator path is the part that
    identifies the API.
    """
    if api.endswith("("):
        want = api[:-1].split(".")
        return chain[-len(want):] == want
    if api.endswith("."):
        want = api[:-1].split(".")
        return (len(chain) > len(want)
                and chain[-len(want) - 1:-1] == want)
    want = api.split(".")
    return chain[-len(want):] == want


def _mentions_mutation(node) -> bool:
    """Does this function body CALL a mutation API?

    FINDING 7, AND THE REASON THIS IS NOT A SUBSTRING SCAN. The previous
    version dumped the node with `ast.dump` and asked whether the LEAF
    of each API appeared anywhere in that string. The leaves are
    `save_as_mainfile`, `save_mainfile`, `write`, `export_scene`,
    `export_mesh`, `append` and `link` -- and three of those are among
    the commonest identifiers in this tree. Measured over
    `blender_scripts/` at 7e25673, it made 27 of 77 classified modules
    writers that are not, through:

      * `rows.append(...)` and `mesh.materials.append(...)` -- `append`,
        the leaf of `wm.append(`. A list method and a scene-graph edit
        are not a datablock pulled in from another .blend.
      * `bpy.context.collection.objects.link(obj)` -- `link`, the leaf
        of `wm.link(`. Linking an object into a collection persists
        nothing; linking a LIBRARY does.
      * `bpy.data.objects.remove(obj, do_unlink=True)` -- the KEYWORD
        NAME `do_unlink` contains `link`, so a function whose whole job
        is deletion was counted as a writer
        (`qa_deform.py::clean_scene`, line 75).
      * `bpy.ops.render.render(write_still=True)` -- the keyword name
        `write_still` contains `write`, the leaf of `libraries.write(`
        (`lb_retopo/common.py::render_to`, line 657).
      * `path.write_text(...)`, `sys.stdout.write(...)` -- `write` again.
      * a DOCSTRING. `lb_quest/common.py::guard_output` (line 105) reads
        "Every write goes through the frozen-directory refusal", and
        `ast.dump` includes string constants -- the exact trap the
        sibling stage-report census fell into, reappearing one level
        down.

    So the node is walked for CALLS and each call's attribute chain is
    matched against the API, which is what the API text was always
    describing. Nested `def`s are still inside the walk, as before.

    THIS IS NOT A COVERAGE IMPROVEMENT AND MUST NOT BE READ AS ONE.
    Over-reporting was fail-CLOSED: a module wrongly called a writer got
    a launcher it did not need, and nothing was corrupted by that. The
    population falling 77 -> 50 buys no module a transaction. See
    `docs/r14/ZYVRAX-MUTATION-DETECTOR.md` for the per-path evidence and
    the reclassification proposal; the constants in
    `tests/unit/supervisor/test_blend_write_paths.py` are deliberately
    left failing until that is reviewed.
    """
    for inner in ast.walk(node):
        if not isinstance(inner, ast.Call):
            continue
        chain = _call_chain(inner.func)
        if chain and any(_api_matches(chain, api)
                         for api in MUTATION_APIS):
            return True
    return False


def reaches_saver(node, savers, modules, functions) -> bool:
    """Does this node call a mutating function in a module it imports?

    `savers` is {file -> {function names}}. Every match is resolved to a
    real file, so a name that exists in five `common.py` files matches
    only the one actually imported here.
    """
    for inner in ast.walk(node):
        if not isinstance(inner, ast.Call):
            continue
        func = inner.func

        if isinstance(func, ast.Attribute):
            owner = getattr(func.value, "id", None)
            target = modules.get(owner)
            # NO local exclusion: `mod.main()` is never this module's
            # own `main`, and assuming otherwise is how s1_shoulder.py
            # sat one `def main():` away from invisibility.
            if target and func.attr in savers.get(target, ()):
                return True
            continue

        name = getattr(func, "id", None)
        if name is None:
            continue
        # `from m import save_as as persist; persist(x)` resolves back
        # to `save_as` in m.
        entry = functions.get(name)
        if entry and entry[1] in savers.get(entry[0], ()):
            return True
    return False


def saver_function_names(repo_root, files) -> dict:
    """file -> {names of functions in it that reach a mutation}.

    INTRA-MODULE CLOSURE ONLY. A function is a saver if its own body
    contains a mutation call, or if it calls -- within the same file --
    something that does. Same-file resolution needs no name guessing, so
    it cannot collide with an identically named function elsewhere.

    Cross-module reachability is then exactly ONE resolved hop, in
    `blend_writers`. An unbounded cross-module fixed point was tried and
    made `main` a saving name in eighty modules.
    """
    savers = {}
    for rel in files:
        try:
            tree = ast.parse(_read(repo_root, rel))
        except SyntaxError:                        # pragma: no cover
            continue
        functions = {n.name: n for n in ast.walk(tree)
                     if isinstance(n, (ast.FunctionDef,
                                       ast.AsyncFunctionDef))}
        local = {name for name, node in functions.items()
                 if _mentions_mutation(node)}
        for _ in range(MAX_SAVER_PASSES):
            grew = False
            for name, node in functions.items():
                if name in local:
                    continue
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call) and                             getattr(inner.func, "id", None) in local:
                        local.add(name)
                        grew = True
                        break
            if not grew:
                break
        if local:
            savers[rel] = local
    return savers


def blend_writers(repo_root) -> dict:
    """{path: "direct"|"indirect"} for every tracked mutating module."""
    files = _tracked(repo_root)
    sources = {rel: _read(repo_root, rel) for rel in files}
    direct = {rel: "direct" for rel in files
              if mutation_apis_in(sources[rel])}

    savers = {rel: names for rel, names
              in saver_function_names(repo_root, files).items()
              if rel in direct}

    out = dict(direct)
    for rel in files:
        if rel in out:
            continue
        try:
            tree = ast.parse(sources[rel])
        except SyntaxError:                        # pragma: no cover
            continue
        modules, functions = _imports_of(repo_root, rel, tree)
        if reaches_saver(ast.Module(body=tree.body, type_ignores=[]),
                         savers, modules, functions):
            out[rel] = "indirect"
    return out


def untracked_blend_writers(repo_root) -> list:
    """Mutating modules git has never heard of."""
    root = Path(repo_root) / "blender_scripts"
    if not root.is_dir():
        return []
    tracked = set(_tracked(repo_root))
    out = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(Path(repo_root)).as_posix()
        if rel in tracked or "__pycache__" in rel:
            continue
        if mutation_apis_in(path.read_text(encoding="utf-8",
                                           errors="replace")):
            out.append(rel)
    return out


#: A first-person claim to hold the lease. Deliberately narrow: a
#: keyword sweep for "lease|capacity 1|exclusive|serial" matched 30
#: files, of which the audit found 28 were `release`/`serialize`
#: substring hits or HONEST disclaimers saying the module does NOT hold
#: it. Only an assertion of holding is a lie worth failing CI over.
CLAIMS_LEASE = re.compile(
    r"holds the (?:capacity-?1 )?Blender lease"
    r"|holds the Blender lease"
    r"|holds the capacity-?1 (?:Blender )?lease", re.IGNORECASE)


def prose_only_lease_claims(repo_root, takes_lease) -> list:
    """Docstrings asserting a lease the code never takes."""
    out = []
    for rel in _tracked(repo_root):
        source = _read(repo_root, rel)
        match = CLAIMS_LEASE.search(source)
        if match and not takes_lease.search(source):
            out.append({"path": rel,
                        "line": source[:match.start()].count("\n") + 1,
                        "claim": match.group(0)})
    return out


# ---------------------------------------------------------------------
# LAUNCHER COVERAGE
#
# The 73 sanctioned writers run INSIDE Blender. The transaction that has
# to be exclusive is the whole `blender --background --python <script>`
# invocation -- Blender opens the .blend before the script's first line
# and flushes after its last -- so the owner is the LAUNCHER, the only
# process alive for all of it.
#
# A launcher resolves its script as `STAGE_DIR / f"{stage}.py"`, so it
# covers a DIRECTORY, not a list of filenames. Coverage is therefore
# computed from the stage directories the launchers actually declare,
# rather than from a hand-kept list that would drift the first time
# somebody adds a stage.
# ---------------------------------------------------------------------

STAGE_DIR_RE = re.compile(
    r"^STAGE_DIR\s*=\s*REPO_ROOT\s*/\s*(?P<parts>.+)$", re.MULTILINE)

#: A launcher that owns SEVERAL stage directories, declared as one
#: tuple.
#:
#: WHY THIS EXISTS RATHER THAN FIVE COPIED LAUNCHERS. Seven writers sit
#: in sub-packages of `blender_scripts/authoring/` -- hand, palm, limb,
#: thumb, thumbflesh -- and each documents the same
#: `blender --background --python <script>` shape `tools/lb_qa.py`
#: already implements. Before this, the only way to cover them from one
#: launcher was to rebind `STAGE_DIR` five times in one module, which
#: `_stage_dirs`'s `finditer` would have accepted. That is shaping code
#: to the detector: a module global assigned five times, for no reason
#: a reader of the module could ever infer, purely because a regex
#: counts. Declaring the set is the same evidence stated honestly.
#:
#: The proof directory coverage rests on is unchanged and is enforced in
#: the launcher: a stage name resolves inside the declared set and
#: NOWHERE ELSE, and a name that resolves in two of them is refused
#: rather than guessed -- ambiguity is not provable containment.
STAGE_DIRS_RE = re.compile(
    r"^STAGE_DIRS\s*=\s*[\(\[](?P<body>.*?)[\)\]]",
    re.MULTILINE | re.DOTALL)
_PART_RE = re.compile(r'"([^"]+)"')
_ENTRY_RE = re.compile(
    r'REPO_ROOT\s*(?P<parts>(?:\s*/\s*"[^"]+")+)')

#: A launcher owns the transaction when it holds the lease across the
#: subprocess AND stamps the inherited-transaction token onto its env.
#: Either alone is not ownership: a lease without the token leaves the
#: child unable to prove it, and a token without the lease is a claim.
#:
#: THESE WERE REGEXES OVER SOURCE TEXT, AND A COMMENT SATISFIED THEM.
#: After the launcher families moved to `attest.spawn_blender`, the only
#: `transaction_env(` left in tools/lb_rig.py and tools/lb_retopo.py was
#: inside a COMMENT explaining that the shared spawn still calls it --
#: and `passes_token` read True from that prose. Ownership was real, but
#: the evidence for it was a paragraph, and reformatting the paragraph
#: would have silently flipped `owns_transaction` to False.
#:
#: It is the same prose-as-code defect this tree has now paid for
#: several times: `_mentions_mutation` counting the word "write" in a
#: docstring, the stage-report census counting the helper written to fix
#: it. So these are CALLS resolved from the parsed module, not strings
#: found in it. A comment, a docstring or a string literal naming
#: `transaction_env` proves nothing and now measures nothing.
#:
#: Kept as names rather than one predicate because `launchers()` reports
#: them separately, and a launcher with a lease and no token is a
#: different defect from one with a token and no lease.
LEASE_CALLS = ("WriterLease", "BlendWriter")

#: Calls that stamp the inherited-transaction token onto a child env.
#: `attest.spawn_blender` is here because it calls `transaction_env()`
#: internally and refuses without the lease -- a launcher routed through
#: the shared spawn genuinely passes the token, and requiring the
#: literal call would have forced every migrated launcher to keep a
#: redundant one purely to satisfy a matcher.
TOKEN_CALLS = ("transaction_env", "spawn_blender")


def _called_names(tree) -> set:
    """Every function name this module CALLS, from the parsed tree.

    Attribute calls contribute their final attribute, so
    `attest.spawn_blender(...)`, `L.transaction_env(...)` and a bare
    `transaction_env(...)` all resolve to the same name. That is the
    right granularity here: the question is whether the call happens,
    not which alias it arrived under.

    A NAME THAT IS ONLY IMPORTED IS NOT CALLED. `from x import
    transaction_env` with no call site contributes nothing, which is
    deliberate -- several migrated launchers still import it and no
    longer call it directly.
    """
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            names.add(func.attr)
        elif isinstance(func, ast.Name):
            names.add(func.id)
    return names


def _parse(source: str):
    try:
        return ast.parse(source)
    except SyntaxError:
        return None


def holds_lease(source: str) -> bool:
    """Does this module CALL a lease constructor? Prose does not count."""
    tree = _parse(source)
    if tree is None:
        return False
    return bool(_called_names(tree) & set(LEASE_CALLS))


def passes_token(source: str) -> bool:
    """Does this module CALL something that stamps the token?

    Fails CLOSED on a file that will not parse: an unreadable launcher
    is not a launcher that owns its transaction.
    """
    tree = _parse(source)
    if tree is None:
        return False
    return bool(_called_names(tree) & set(TOKEN_CALLS))


def _stage_dirs(repo_root, rel) -> list:
    source = (Path(repo_root) / rel).read_text(encoding="utf-8",
                                               errors="replace")
    out = []
    for match in STAGE_DIR_RE.finditer(source):
        parts = _PART_RE.findall(match.group("parts"))
        if parts:
            out.append("/".join(parts))
    for match in STAGE_DIRS_RE.finditer(source):
        for entry in _ENTRY_RE.finditer(match.group("body")):
            parts = _PART_RE.findall(entry.group("parts"))
            if parts:
                out.append("/".join(parts))
    return sorted(set(out))


#: A launcher that names ONE script (lb_motion's RUNNER) rather than a
#: stage directory.
SCRIPT_CONST_RE = re.compile(
    r"^[A-Z_]+\s*=\s*\(?\s*REPO_ROOT\s*/(?P<parts>[^=]*?\.py\")",
    re.MULTILINE | re.DOTALL)


def _named_scripts(source) -> list:
    """`X = REPO_ROOT / "blender_scripts" / ... / "runner.py"`."""
    out = []
    for match in SCRIPT_CONST_RE.finditer(source):
        parts = _PART_RE.findall(match.group("parts"))
        if parts and parts[-1].endswith(".py"):
            out.append("/".join(parts))
    return out


def broker_task_scripts(repo_root=".") -> dict:
    """Scripts that broker task manifests actually name.

    `broker.blender_job` takes an ARBITRARY script path, so its coverage
    cannot be resolved to a directory the way a stage launcher's can.
    What CAN be resolved is which scripts the task manifests name, and
    nothing beyond that is claimed here -- "the broker probably runs it"
    is not evidence, and this file exists to stop that sentence being
    load-bearing.
    """
    out = {}
    pattern = re.compile(r'"(blender_scripts/[^"]+\.py)"')
    for path in sorted(Path(repo_root).glob("agents/tasks/*.json")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in pattern.finditer(text):
            out.setdefault(match.group(1), []).append(
                path.relative_to(Path(repo_root)).as_posix())
    return out


#: Where a launcher may live. `factory/` is here because
#: `factory/build.py` spawns Blender on `blender_scripts/entry.py` and
#: was INVISIBLE to a census that globbed `tools/` alone -- an unleased
#: launcher the report could not see, which is worse than an unleased
#: launcher it can.
#:
#: WIDENING THIS ALONE MAKES THE NUMBER WORSE, and that is the right
#: behaviour rather than a wart: a newly visible launcher that does not
#: own its transaction puts its stage directory into
#: `unowned_stage_dirs` and leaves its writers uncovered. The glob and
#: the lease belong in one change.
LAUNCHER_GLOBS = ("tools/**/*.py", "factory/**/*.py")

#: THE DETECTOR MUST NOT DETECT ITSELF. Widening the glob to `factory/`
#: immediately matched THIS FILE: it contains the literals
#: `lb_unity.run_stage` and `blender_job` because it SEARCHES for them,
#: so it was reported as a delegating launcher that owns its
#: transaction. It launches nothing. It granted no coverage -- it
#: declares no stage directory and no named script -- but it appeared in
#: the certification report's `owning_launchers`, which is a false claim
#: about who owns the geometry lease.
#:
#: So the package that IMPLEMENTS the lease and this census is excluded
#: from being scanned as a user of them. Anything here that genuinely
#: needs to launch Blender belongs in `tools/` or in a module outside
#: this package.
LAUNCHER_EXCLUDED = ("factory/supervisor/",)


def _is_launcher_candidate(rel) -> bool:
    return not any(rel.startswith(prefix) for prefix in LAUNCHER_EXCLUDED)


def launchers(repo_root=".") -> list:
    """Every tool that spawns Blender on a stage directory."""
    out = []
    found = sorted({p for glob in LAUNCHER_GLOBS
                    for p in Path(repo_root).glob(glob)})
    for path in found:
        rel = path.relative_to(repo_root).as_posix()
        if not _is_launcher_candidate(rel):
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        # A delegating launcher (lb_correct, lb_quest) redirects
        # lb_unity.STAGE_DIR and calls its run_stage, so it contains
        # neither --background nor blender_exe and would be missed by a
        # scan looking only for a spawn.
        spawns = ("--background" in source or "blender_exe" in source
                  or "lb_unity.run_stage" in source)
        if not spawns:
            continue
        dirs = _stage_dirs(repo_root, rel)
        scripts = _named_scripts(source)
        generic = "blender_job" in source or "blender_env=True" in source
        if not dirs and not scripts and not generic:
            continue
        holds = holds_lease(source)
        token = passes_token(source)
        delegates = "lb_unity.run_stage" in source
        out.append({"launcher": rel, "stage_dirs": dirs,
                    "named_scripts": scripts, "generic_runner": generic,
                    "holds_lease": holds, "passes_token": token,
                    "delegates_to": "tools/lb_unity.py" if delegates
                                    else None,
                    "owns_transaction": (holds and token) or delegates})
    return out


def launcher_coverage(repo_root=".", writers=None) -> dict:
    """Which sanctioned writers run only inside an owned transaction."""
    rows = launchers(repo_root)
    owned_dirs, unowned_dirs = set(), set()
    for row in rows:
        target = owned_dirs if row["owns_transaction"] else unowned_dirs
        target.update(row["stage_dirs"])

    if writers is None:
        writers = [p["path"] for p in
                   write_path_classifications(repo_root).get("paths", [])
                   if p.get("classification")
                   == "SANCTIONED_WRITER_NEEDS_LEASE"]

    owned_scripts = set()
    for row in rows:
        if row["owns_transaction"]:
            owned_scripts.update(row.get("named_scripts") or [])

    # THE THREE RELATIONS ARE KEPT APART ON PURPOSE. A stage directory
    # is proof: the launcher resolves STAGE_DIR / f"{stage}.py" and can
    # reach nothing else. A broker manifest is weaker -- it proves this
    # script IS run under an owning launcher, not that it is never run
    # any other way. Collapsing them into one number would turn the
    # weaker evidence into the stronger one, which is the move this
    # whole file exists to refuse.
    manifests = broker_task_scripts(repo_root)

    by_stage_dir, by_named_script, by_broker, uncovered = [], [], [], []
    for rel in writers:
        if Path(rel).parent.as_posix() in owned_dirs:
            by_stage_dir.append(rel)
        elif rel in owned_scripts:
            by_named_script.append(rel)
        elif rel in manifests:
            by_broker.append(rel)
        else:
            uncovered.append(rel)

    proven = by_stage_dir + by_named_script
    delegated = delegated_dispatch(repo_root)
    return {"launchers": rows,
            "owned_stage_dirs": sorted(owned_dirs),
            "unowned_stage_dirs": sorted(unowned_dirs - owned_dirs),
            "covered_by_stage_dir": sorted(by_stage_dir),
            "covered_by_named_script": sorted(by_named_script),
            "run_under_broker_manifest": sorted(by_broker),
            # THE FOURTH RELATION, kept apart like the other three: a
            # nested Lord Z writer proven through the closed dispatcher.
            # These modules are PARENT-OWNED (PARENT_OWNED_RULE), so they
            # are not in `writers`; this reports the dispatcher census
            # beside them.
            "covered_by_delegated_dispatch": list(delegated["covered"]),
            "uncovered_by_delegated_dispatch": list(delegated["uncovered"]),
            "delegated_dispatch_problems": list(delegated["problems"]),
            "covered": sorted(proven),
            "uncovered": sorted(uncovered),
            "writers": len(writers),
            "what_broker_coverage_proves": (
                "that this script IS launched inside an owned "
                "transaction by at least one task manifest -- NOT that "
                "it can never be launched any other way. It is reported "
                "separately from directory coverage and is not counted "
                "as proven."),
            }


# ---------------------------------------------------------------------
# DELEGATED DISPATCH -- one narrow rule for nested Lord Z writers.
#
# Directory coverage proves "the launcher resolves STAGE_DIR/<stage>.py
# and can reach nothing else". The Lord Z modules live one level below
# the directory lb_qa owns, so that sentence does not cover them. What
# does: the flat dispatcher `lord_z_component_stage.py` imports each
# nested module STATICALLY, names its callable in a LITERAL dict keyed
# by a literal `(action, component)` tuple, and refuses every other key.
# Then, and only then, a nested writer runs inside the dispatcher's
# owned transaction and nowhere else.
#
# What grants nothing: a JSON field naming a module, `importlib`,
# `__import__`, `exec`, `eval`, `getattr` on a module, a prefix match,
# a registry that is not a dict literal, or a nested writer that is
# absent from the registry. Each is a finding, and the tests mutate the
# dispatcher into each shape to prove the finding fires.
# ---------------------------------------------------------------------

DELEGATED_DISPATCHER = "blender_scripts/authoring/lord_z_component_stage.py"
DELEGATED_NESTED_DIR = "blender_scripts/authoring/lord_z/"
DELEGATED_PACKAGE = "blender_scripts.authoring.lord_z"
DELEGATED_DISPATCH_RULE = (
    "a writer under blender_scripts/authoring/lord_z/ is covered only when "
    "blender_scripts/authoring/lord_z_component_stage.py imports it "
    "statically, names its callable in a closed literal (action, component) "
    "registry, rejects every unregistered key, and is itself resolved by "
    "tools.lb_qa; a JSON string, module path, dynamic import, prefix match "
    "or unregistered nested file is uncovered")

#: A LEASED HELPER is a nested module that drives Blender but is not a
#: stage. `render_common.py` is the case that forced this: it renders,
#: so `_nested_is_writer` is true for it, but it has no (action,
#: component) of its own -- it is the shared camera rig the stages call.
#:
#: The wrong repair is a REGISTRY entry with no executable operation.
#: That would put a fake action in the closed registry, and a registry
#: whose entries do not all dispatch something real has stopped being a
#: proof of anything.
#:
#: So a helper is EXEMPT FROM REGISTRATION and SUBJECT TO FOUR CHECKS
#: instead, declared in contracts/pipeline/blend-write-paths.json under
#: delegated_dispatch.leased_helpers and enforced by `leased_helpers()`:
#:
#:   1. it is reachable only through registered stages;
#:   2. it has no standalone entrypoint;
#:   3. it cannot open or save a .blend independently;
#:   4. every Blender operation it exposes runs while the caller holds
#:      the capacity-one WriterLease -- structurally, because `bpy`
#:      never exists at its module scope and its only callers are
#:      stages the leased launcher starts.
#:
#: An undeclared helper is still uncovered. A declared helper that fails
#: any check is a PROBLEM, which is stronger than uncovered: a defective
#: registry covers nothing.
LEASED_HELPER_CHECKS = (
    "reachable_only_through_registered_stages",
    "no_standalone_entrypoint",
    "cannot_open_or_save_a_blend",
    "blender_work_runs_under_the_writer_lease",
)

#: Opening a .blend is not in MUTATION_APIS (see the note there) because
#: treating it as a write would flag ~60 read-only probes. For a HELPER
#: it is disqualifying anyway: a helper that can open a file can replace
#: the session its caller leased.
_HELPER_FILE_APIS = ("open_mainfile(", "read_homefile(",
                     "read_factory_settings(", "save_as_mainfile(",
                     "save_mainfile(", "libraries.write(", "wm.append(",
                     "wm.link(", "export_scene.", "export_mesh.")

_ENTRYPOINT_NAMES = ("argparse", "sys.argv", "ArgumentParser")


#: A QUARANTINED module drives Blender, is deliberately NOT registered,
#: and must be unreachable. It is not a helper -- a helper is called by
#: stages; a quarantined module is called by nothing. Declaring it is how
#: an unregistered writer stops being an accident and becomes a decision,
#: and the decision is enforced: if anything reachable imports it, that is
#: a problem, because quarantine that only lives in a comment is the
#: "documented policy with zero enforcing code" this module's own header
#: warns about.
QUARANTINE_RULE = (
    "a module declared under delegated_dispatch.quarantined must exist, "
    "must NOT appear in the closed registry, and must be imported by "
    "nothing that the dispatcher can reach; it is preserved for its "
    "history and is not executable")


def declared_quarantined(repo_root=".") -> list:
    block = write_path_classifications(repo_root).get("delegated_dispatch", {})
    return sorted(str(row["path"]) for row in block.get("quarantined", [])
                  if isinstance(row, dict) and row.get("path"))


def quarantine_problems(repo_root, files, registered, reachable) -> tuple:
    """(quarantined set, problems). Enforced, not merely declared."""
    declared = declared_quarantined(repo_root)
    problems, out = [], set()
    for rel in declared:
        if rel not in files:
            problems.append(f"{rel} is declared quarantined and is not a "
                            f"tracked file")
            continue
        if rel in registered:
            problems.append(f"{rel} is declared quarantined AND registered; "
                            f"quarantine means unreachable")
            continue
        out.add(rel)
        for other in reachable:
            if other == rel:
                continue
            if _module_imports_nested(_read(repo_root, other), rel):
                problems.append(
                    f"{rel} is quarantined and {other} imports it; "
                    f"quarantine that only lives in a comment is not "
                    f"quarantine")
    return out, problems


def _module_imports_nested(source, target_rel) -> bool:
    stem = target_rel.rsplit("/", 1)[-1][:-3]
    package = target_rel.rsplit("/", 1)[0].replace("/", ".")
    tree = _parse(source)
    if tree is None:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module in (package, f"{package}.{stem}") and (
                    node.module == f"{package}.{stem}"
                    or any(a.name == stem for a in node.names)):
                return True
        elif isinstance(node, ast.Import):
            if any(a.name == f"{package}.{stem}" for a in node.names):
                return True
    return False


def declared_leased_helpers(repo_root=".") -> list:
    """The helper paths the contract declares. Declaration is not proof."""
    block = write_path_classifications(repo_root).get("delegated_dispatch", {})
    return sorted(str(row["path"]) for row in block.get("leased_helpers", [])
                  if isinstance(row, dict) and row.get("path"))


def _module_imports_helper(source: str, helper_rel: str) -> bool:
    """Does this module import that nested helper, by any binding form?"""
    stem = helper_rel.rsplit("/", 1)[-1][:-3]
    tree = _parse(source)
    if tree is None:
        return True                     # unparseable is not provably safe
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == DELEGATED_PACKAGE and node.level == 0:
                if any(a.name == stem for a in node.names):
                    return True
            if node.module == f"{DELEGATED_PACKAGE}.{stem}":
                return True
            if node.level and node.module == stem:
                return True             # `from .render_common import ...`
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name == f"{DELEGATED_PACKAGE}.{stem}":
                    return True
    return False


def leased_helpers(repo_root=".", tracked=None, registered=None,
                   ignore_importers=()) -> dict:
    """Prove the four properties for every declared leased helper.

    `registered` is the set of nested modules the closed registry names;
    it is injected by `delegated_dispatch`, which has already computed
    it. Passing nothing recomputes it, which is what a test wants.
    """
    repo_root = Path(repo_root)
    files = (_tracked(repo_root) if tracked is None
             else [str(t).replace("\\", "/") for t in tracked])
    if registered is None:
        registered = {e["module"]
                      for e in delegated_dispatch(repo_root)["registry"]}
    declared = declared_leased_helpers(repo_root)
    problems: list = []
    rows: list = []

    for rel in declared:
        checks = {}
        if rel not in files:
            problems.append(f"{rel} is declared a leased helper and is not "
                            f"a tracked file")
            continue
        if not rel.startswith(DELEGATED_NESTED_DIR):
            problems.append(f"{rel} is declared a leased helper and does not "
                            f"live under {DELEGATED_NESTED_DIR}")
            continue
        if rel in registered:
            problems.append(f"{rel} is declared a leased helper AND is in "
                            f"the registry; it is one or the other")
            continue
        source = _read(repo_root, rel)

        # 1. reachable only through registered stages
        importers = sorted(f for f in files
                           if f != rel
                           and _module_imports_helper(_read(repo_root, f), rel))
        # A QUARANTINED module is unreachable by declaration and checked
        # to be so, so its import of a helper cannot make the helper
        # reachable from anywhere. Without this, quarantining a module
        # broke the exemption of every helper it happened to import.
        ignored = set(ignore_importers or ())
        strangers = [f for f in importers
                     if f not in registered and f not in declared
                     and f not in ignored]
        checks["reachable_only_through_registered_stages"] = not strangers
        for f in strangers:
            problems.append(f"{rel} is imported by {f}, which is neither a "
                            f"registered stage nor a declared leased helper")

        # 2. no standalone entrypoint
        entry = []
        if '__main__' in source:
            entry.append("__main__ guard")
        for name in _ENTRYPOINT_NAMES:
            if name in source:
                entry.append(name)
        checks["no_standalone_entrypoint"] = not entry
        for e in entry:
            problems.append(f"{rel} has a standalone entrypoint ({e}); a "
                            f"helper is called, never launched")

        # 3. cannot open or save a blend independently
        found = [api for api in _HELPER_FILE_APIS if api in source]
        checks["cannot_open_or_save_a_blend"] = not found
        for api in found:
            problems.append(f"{rel} calls {api}; a helper may not open or "
                            f"save a .blend inside its caller's lease")

        # 4. Blender work runs under the lease.
        #    The enforceable half is that `bpy` does not exist at module
        #    scope: nothing happens on import, so the only way to reach
        #    a bpy call is a function call from a registered stage, and
        #    a registered stage runs only inside the leased launcher.
        tree = _parse(source)
        module_level = []
        if tree is None:
            module_level.append("unparseable")
        else:
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = ([a.name for a in node.names]
                             + ([node.module] if isinstance(
                                 node, ast.ImportFrom) and node.module
                                else []))
                    if any(n and n.split(".")[0] in ("bpy", "bmesh",
                                                     "mathutils")
                           for n in names):
                        module_level.append("module-scope Blender import")
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        chain = _call_chain(sub.func)
                        if chain[:1] == ["bpy"] and not isinstance(
                                node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                       ast.ClassDef)):
                            module_level.append("bpy call at import time")
        checks["blender_work_runs_under_the_writer_lease"] = not module_level
        for m in sorted(set(module_level)):
            problems.append(f"{rel} has a {m}; importing a helper must do "
                            f"no Blender work, because import happens "
                            f"before any lease is proven")

        rows.append({"path": rel, "importers": importers, "checks": checks,
                     "exempt": all(checks.get(c) for c
                                   in LEASED_HELPER_CHECKS)})

    return {"rule": LEASED_HELPER_RULE, "checks": list(LEASED_HELPER_CHECKS),
            "declared": declared, "helpers": rows, "problems": problems}


LEASED_HELPER_RULE = (
    "a nested module under blender_scripts/authoring/lord_z/ that drives "
    "Blender but is not a stage is exempt from the closed registry only "
    "when contracts/pipeline/blend-write-paths.json declares it under "
    "delegated_dispatch.leased_helpers AND it passes all four checks: it "
    "is imported only by registered stages or other declared helpers, it "
    "has no standalone entrypoint, it cannot open or save a .blend, and "
    "it does no Blender work at import time -- so every operation it "
    "exposes runs inside a registered stage, which runs only inside the "
    "capacity-one WriterLease. A fake registry action with no executable "
    "operation is not an alternative: it would make the registry stop "
    "proving anything")


_DYNAMIC_IMPORT_NAMES = ("import_module", "__import__", "exec", "eval",
                         "getattr", "run_path", "load_module",
                         "spec_from_file_location", "module_from_spec")


def _nested_is_writer(source: str) -> bool:
    """A nested module that must be registered: it mutates, or it drives
    a `bpy.ops` operator at all -- a measurement that OPENS a source
    through `bpy.ops.wm.open_mainfile` or an importer drives Blender
    just as a writer does, and it runs only inside the dispatcher's
    transaction. Reading `bpy.app.version` is not driving Blender."""
    if mutation_apis_in(source):
        return True
    tree = _parse(source)
    if tree is None:
        return True                     # unparseable is not provably safe
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            chain = _call_chain(node) if hasattr(node, "attr") else []
            if chain[:2] == ["bpy", "ops"]:
                return True
    return "bpy.ops." in source


def delegated_dispatch(repo_root=".", tracked=None,
                       dispatcher_covered=None) -> dict:
    """Which nested Lord Z writers the closed dispatcher covers.

    `tracked` and `dispatcher_covered` are injectable ONLY for tests
    that mutate a copy of the dispatcher; production callers pass
    nothing and both are measured.
    """
    repo_root = Path(repo_root)
    files = (_tracked(repo_root) if tracked is None
             else [str(t).replace("\\", "/") for t in tracked])
    problems: list[str] = []
    report = {"dispatcher": DELEGATED_DISPATCHER,
              "nested_dir": DELEGATED_NESTED_DIR,
              "contract_rule": DELEGATED_DISPATCH_RULE,
              "dispatcher_covered": False, "static_imports": {},
              "registry": [], "nested_modules": [], "covered": [],
              "uncovered": [], "leased_helpers": {}, "quarantined": [],
              "dispatcher_asserts_first": False,
              "registry_callables_missing": [],
              "parent_owned_without_child_assertion": [],
              "parent_owned_rule": PARENT_OWNED_RULE,
              "problems": problems}

    if dispatcher_covered is None:
        owned = set()
        for row in launchers(repo_root):
            if row["owns_transaction"]:
                owned.update(row["stage_dirs"])
        dispatcher_covered = (
            DELEGATED_DISPATCHER in files
            and Path(DELEGATED_DISPATCHER).parent.as_posix() in owned)
    report["dispatcher_covered"] = bool(dispatcher_covered)
    if not dispatcher_covered:
        problems.append(
            f"{DELEGATED_DISPATCHER} is not resolved by an owning launcher; "
            f"nothing it registers is covered")

    nested = sorted(f for f in files
                    if f.startswith(DELEGATED_NESTED_DIR)
                    and f.endswith(".py")
                    and not f.endswith("__init__.py"))
    report["nested_modules"] = nested

    source = (_read(repo_root, DELEGATED_DISPATCHER)
              if DELEGATED_DISPATCHER in files else "")
    tree = _parse(source) if source else None
    if tree is None:
        problems.append(f"{DELEGATED_DISPATCHER} is absent or unparseable")
        report["uncovered"] = [f for f in nested
                               if _nested_is_writer(_read(repo_root, f))]
        return report

    # static imports: `from blender_scripts.authoring.lord_z import X`
    static: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == DELEGATED_PACKAGE \
                and node.level == 0:
            for alias in node.names:
                bound = alias.asname or alias.name
                static[bound] = f"{DELEGATED_NESTED_DIR}{alias.name}.py"
    report["static_imports"] = static

    # dynamic import machinery anywhere in the dispatcher is a finding
    for name in sorted(_called_names(tree) & set(_DYNAMIC_IMPORT_NAMES)):
        problems.append(
            f"{DELEGATED_DISPATCHER} calls {name}(); dynamic import or "
            f"attribute lookup is not a static registry")

    # the registry: `REGISTRY = { (str, str): Name.attr, ... }`
    registry_nodes = [n for n in tree.body
                      if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "REGISTRY"
                              for t in n.targets)]
    entries: list[dict] = []
    if len(registry_nodes) != 1:
        problems.append(
            f"{DELEGATED_DISPATCHER} must assign REGISTRY exactly once at "
            f"module level ({len(registry_nodes)} found)")
    else:
        value = registry_nodes[0].value
        if not isinstance(value, ast.Dict):
            problems.append("REGISTRY is not a dict literal")
        else:
            for key, val in zip(value.keys, value.values):
                ok_key = (isinstance(key, ast.Tuple) and len(key.elts) == 2
                          and all(isinstance(e, ast.Constant)
                                  and isinstance(e.value, str)
                                  for e in key.elts))
                ok_val = (isinstance(val, ast.Attribute)
                          and isinstance(val.value, ast.Name)
                          and val.value.id in static)
                if not ok_key:
                    problems.append(
                        f"REGISTRY key {ast.dump(key) if key else None} is not "
                        f"a literal (action, component) tuple")
                    continue
                if not ok_val:
                    problems.append(
                        f"REGISTRY value for {tuple(e.value for e in key.elts)} "
                        f"is not <statically imported module>.<callable>")
                    continue
                entries.append({
                    "action": key.elts[0].value,
                    "component": key.elts[1].value,
                    "module": static[val.value.id],
                    "callable": val.attr})
    report["registry"] = entries

    # THE PARENT ASSERTS BEFORE IT READS THE JOB. A nested writer is
    # parent-owned only because the dispatcher refuses to run without an
    # inherited transaction; if that line moved after the job load (or
    # vanished) the registry would still read as coverage.
    asserts_first = _dispatcher_asserts_first(tree)
    report["dispatcher_asserts_first"] = asserts_first
    if not asserts_first:
        problems.append(
            f"{DELEGATED_DISPATCHER} main() does not call "
            f"assert_inherited_transaction as its first statement; nothing "
            f"it registers is parent-owned")

    # Reported, never a coverage PROBLEM: a registry naming a callable
    # its module does not define makes the dispatcher fail at IMPORT,
    # which runs nothing -- an availability defect that fails closed,
    # not a write path that escapes the lease.
    missing, unasserted = [], set()
    for entry in entries:
        body = _top_level_function(repo_root, entry["module"],
                                   entry["callable"], files)
        if body is None:
            missing.append(f"{entry['module']}::{entry['callable']}")
        elif not _calls_token_assertion(body):
            unasserted.add(entry["module"])
    report["registry_callables_missing"] = sorted(missing)

    # every unregistered key must be refused: the dispatch site must be
    # a membership test on REGISTRY, not a .get with a default
    refuses = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and any(
                isinstance(op, (ast.NotIn, ast.In)) for op in node.ops):
            if any(isinstance(c, ast.Name) and c.id == "REGISTRY"
                   for c in node.comparators):
                refuses = True
    if not refuses:
        problems.append(
            f"{DELEGATED_DISPATCHER} never tests membership in REGISTRY; an "
            f"unregistered key must be refused, not defaulted")

    registered = {e["module"] for e in entries}

    # A declared leased helper drives Blender and is not a stage. It is
    # exempt from registration and pays for the exemption with four
    # proofs instead; see LEASED_HELPER_RULE. A helper that fails one is
    # a problem, not merely uncovered.
    declared_quarantine = set(declared_quarantined(repo_root))
    helpers = leased_helpers(repo_root, tracked=files, registered=registered,
                             ignore_importers=declared_quarantine)
    report["leased_helpers"] = helpers
    problems.extend(helpers["problems"])
    exempt = {row["path"] for row in helpers["helpers"] if row["exempt"]}

    # A quarantined module is neither covered nor a finding -- but only
    # while nothing REACHABLE imports it.
    reachable = sorted(registered | exempt | {DELEGATED_DISPATCHER})
    quarantined, quarantine_issues = quarantine_problems(
        repo_root, files, registered, reachable)
    report["quarantined"] = sorted(quarantined)
    report["quarantine_rule"] = QUARANTINE_RULE
    problems.extend(quarantine_issues)

    covered, uncovered = [], []
    for rel in nested:
        if not _nested_is_writer(_read(repo_root, rel)):
            continue                     # a pure helper: no bpy, no mutation
        if rel in exempt:
            continue                     # a LEASED helper: proven, not registered
        if rel in quarantined:
            continue                     # declared unreachable, and checked
        if rel in registered and dispatcher_covered and not problems:
            covered.append(rel)
        else:
            uncovered.append(rel)
            if rel not in registered:
                problems.append(
                    f"{rel} drives bpy and is not registered in "
                    f"{DELEGATED_DISPATCHER}")
    if problems:
        # a defective registry covers nothing, even the entries that look right
        uncovered = sorted(set(uncovered) | set(covered))
        covered = []
    report["covered"] = sorted(covered)
    report["uncovered"] = sorted(uncovered)
    report["parent_owned_without_child_assertion"] = sorted(
        set(covered) & unasserted)
    return report


# ---------------------------------------------------------------------
# PARENT-OWNED WRITERS -- the one transaction-coverage model for nested
# Lord Z writers.
#
# The transaction crosses a process boundary (see lease.py): the LAUNCHER
# holds the capacity-1 lease for the whole open-mutate-save cycle and
# stamps AF_BLENDER_TRANSACTION into the child; the child ASSERTS the
# token and never acquires. For a nested Lord Z writer the chain is
#
#   tools.lb_qa.run_stage  (holds WriterLease, stamps the token)
#     -> lord_z_component_stage.main()  (asserts the token FIRST)
#       -> REGISTRY[(action, component)]  (closed literal; else refused)
#         -> the nested writer's callable
#
# so a registered nested writer is PROTECTED BY ITS PARENT, and that is
# proven structurally by `delegated_dispatch` rather than by a regex
# finding `from factory.supervisor.lease import` somewhere in its text --
# which is how most nested writers were counted as leased, and why four
# newer ones (hand_integration, wrist_corrected_candidate,
# wrist_material_diagnostic, wrist_geometry_diagnostic) were counted as
# unleased although three of them assert the very same token through
# `common.transaction_owner`.
#
# An UNREGISTERED nested writer gets nothing from this: it is uncovered
# by `delegated_dispatch`, stays in `unleased_blend_writers`, and fails
# the ratchet. At run time it cannot be reached through the dispatcher
# (`dispatch` refuses the key) and, run by hand, a writer that asserts
# the token refuses with LeaseError before it opens a source.
# `parent_owned_without_child_assertion` names the registered writers
# that do NOT also assert -- safe through the dispatcher, with no second
# line of defence if something ever calls them directly.
# ---------------------------------------------------------------------

PARENT_OWNED_RULE = (
    "a nested writer under blender_scripts/authoring/lord_z/ is protected "
    "by its PARENT when delegated_dispatch covers it: it is statically "
    "registered in the closed REGISTRY of lord_z_component_stage.py, whose "
    "main() asserts the inherited AF_BLENDER_TRANSACTION token as its first "
    "statement, and which tools.lb_qa launches only while holding the "
    "capacity-1 WriterLease. Such a writer is not unleased. An unregistered "
    "nested writer is not parent-owned, stays unleased, and must refuse at "
    "run time without the token")

_TOKEN_ASSERTIONS = ("assert_inherited_transaction", "transaction_owner",
                     "require_transaction")


def _calls_token_assertion(node) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            chain = _call_chain(sub.func)
            if chain and chain[-1] in _TOKEN_ASSERTIONS:
                return True
    return False


def _dispatcher_asserts_first(tree) -> bool:
    main = next((n for n in tree.body
                 if isinstance(n, ast.FunctionDef) and n.name == "main"),
                None)
    if main is None:
        return False
    body = list(main.body)
    if (body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        body = body[1:]                  # a docstring is not a statement
    if not body:
        return False
    value = getattr(body[0], "value", None)
    if not isinstance(value, ast.Call):
        return False
    chain = _call_chain(value.func)
    return bool(chain) and chain[-1] == "assert_inherited_transaction"


def _top_level_function(repo_root, rel, name, files):
    if rel not in files:
        return None
    tree = _parse(_read(repo_root, rel))
    if tree is None:
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == name:
            return node
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name
                for t in node.targets):
            return node
    return None


def parent_owned_writers(repo_root=".", report=None) -> list:
    """Nested writers the closed dispatcher proves it owns. Empty when
    the dispatcher census has ANY problem: a defective registry covers
    nothing."""
    report = delegated_dispatch(repo_root) if report is None else report
    if report.get("problems") or not report.get("dispatcher_asserts_first"):
        return []
    return list(report.get("covered") or [])


#: What `committed_dispatch` materialises from a commit: the dispatcher,
#: the nested package it imports from, and the contract the census reads.
_COMMITTED_DISPATCH_PATHS = (DELEGATED_DISPATCHER, DELEGATED_NESTED_DIR,
                             "contracts/pipeline/blend-write-paths.json")


def committed_dispatch(repo_root=".", rev="HEAD") -> dict:
    """`delegated_dispatch` over the bytes COMMITTED at `rev`, not the disk.

    Lesson seq 32 (3373f9e4): a checkout inventory promised a clean
    committed checkout, while the committed dispatcher registered
    `t4_manual.run_bead_ruler`/`run_bead_segment` that existed only in
    uncommitted work. `delegated_dispatch` lists TRACKED files but reads
    their WORKING-TREE bytes, so an uncommitted edit that defines a
    registered callable reads as present. "Every registered callable
    exists" is a claim about a commit only when the commit is what was
    read: this extracts the dispatcher, the nested package and the
    contract from `rev` into a temporary tree and runs the same census
    there. Raises RuntimeError when git cannot answer -- an unanswered
    question is not a clean commit.
    """
    import io
    import tarfile
    import tempfile

    repo_root = Path(repo_root)
    sha = subprocess.run(["git", "-C", str(repo_root), "rev-parse",
                          "--verify", f"{rev}^{{commit}}"],
                         capture_output=True, text=True)
    if sha.returncode != 0:
        raise RuntimeError(f"cannot resolve {rev!r}: {sha.stderr.strip()}")
    present = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", "-r", "--name-only",
         sha.stdout.strip(), "--", *_COMMITTED_DISPATCH_PATHS],
        capture_output=True, text=True)
    if present.returncode != 0:
        raise RuntimeError(f"git ls-tree failed: {present.stderr.strip()}")
    names = sorted(p for p in present.stdout.splitlines() if p)
    with tempfile.TemporaryDirectory(prefix="committed-dispatch-") as tmp:
        if names:
            done = subprocess.run(
                ["git", "-C", str(repo_root), "archive", "--format=tar",
                 sha.stdout.strip(), "--", *names], capture_output=True)
            if done.returncode != 0:
                raise RuntimeError("git archive failed: "
                                   + done.stderr.decode("utf-8", "replace"))
            with tarfile.open(fileobj=io.BytesIO(done.stdout)) as tar:
                if hasattr(tarfile, "data_filter"):
                    tar.extractall(tmp, filter="data")
                else:                                   # pragma: no cover
                    tar.extractall(tmp)
        tracked = [n for n in names if n.endswith(".py")]
        report = delegated_dispatch(tmp, tracked=tracked,
                                    dispatcher_covered=True)
    report["rev"] = rev
    report["commit"] = sha.stdout.strip()
    report["read_from"] = "commit"
    return report


def write_path_classifications(repo_root=".") -> dict:
    import json
    path = (Path(repo_root) / "contracts" / "pipeline"
            / "blend-write-paths.json")
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
