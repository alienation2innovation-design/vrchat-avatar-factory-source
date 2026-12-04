"""Native dependencies this host cannot load are kept out of a test run BEFORE anything imports them, and are reported as BLOCKED, never as passed.

Why (2026-11-12): on Gary's laptop Windows Code Integrity blocks PyMeshLab's and Numba's DLLs.  `tests/unit/avatar/test_c007_remesh.py` reaches PyMeshLab while pytest COLLECTS it
(`pytest.importorskip("pymeshlab")` after importing a module that uses it), so every broad run made Windows block the DLLs again.  A skip after the import is too late.

Which modules are blocked is a fact about the HOST, stated explicitly; it is never discovered by trying the import:
    environment   AF_BLOCKED_NATIVE=pymeshlab,numba          (wins when set; an empty value means "nothing is blocked")
    host file     <canonical builds>/_host/blocked-native.json   {"modules": {"<name>": "<why, with the evidence>"}}     (runtime state of this machine, never committed)
                  AF_BLOCKED_NATIVE_FILE=<path> names another declaration file (it must exist)
A declaration that cannot be located, read or parsed is HostDeclarationError: tests/conftest.py aborts the run in pytest_configure, before collection and before any test
module is imported.  Only a host that really declares nothing (no file at the default location, or an empty AF_BLOCKED_NATIVE) runs unguarded.

Two layers, both installed by tests/conftest.py:
    1. collection: a test file whose own source mentions a blocked module (an import anywhere in the file, `importorskip("...")`, `import_module("...")`) or whose MODULE-LEVEL
       import chain through this repository reaches one is not collected.  It is listed as BLOCKED with the chain that reaches the module.
    2. import guard: for the whole run, importing a blocked module raises BlockedNativeDependency (an ImportError) before any DLL is opened.  Code with an ImportError fallback
       behaves as on a machine without the package; a test that needs the module fails with that explicit reason and is listed as BLOCKED AT RUN TIME.
Nothing here marks a test passed, skips a failure or changes a production check.  An excluded or blocked test is unverified on this host."""
from __future__ import annotations

import ast
import importlib.abc
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV = "AF_BLOCKED_NATIVE"
HOST_FILE = ("_host", "blocked-native.json")
LOCAL_ROOTS = ("factory", "tools", "tests", "blender_scripts")


class BlockedNativeDependency(ImportError):
    """the module is declared unloadable on this host; the import was refused before any native code ran"""


FILE_ENV = "AF_BLOCKED_NATIVE_FILE"


class HostDeclarationError(RuntimeError):
    """what this host declares blocked cannot be established: the run must stop BEFORE anything is collected or imported.  It is never read as "nothing is blocked"."""


def host_file(repo=REPO, environ=None) -> Path:
    """where this host's declaration lives: AF_BLOCKED_NATIVE_FILE when set, else <canonical builds>/_host/blocked-native.json.  A builds root that cannot be resolved is an
    error (HostDeclarationError), not an absent declaration."""
    environ = os.environ if environ is None else environ
    if environ.get(FILE_ENV):
        return Path(environ[FILE_ENV])
    try:
        from factory.supervisor.lease import builds_root
        return builds_root(repo).joinpath(*HOST_FILE)
    except Exception as exc:  # noqa: BLE001 - any failure to locate the declaration is the same refusal
        raise HostDeclarationError("the host's blocked-native declaration cannot be located (%s: %s); refusing to run as if nothing were blocked"
                                   % (type(exc).__name__, str(exc)[:200])) from exc


def blocked_modules(repo=REPO, environ=None) -> dict:
    """{top-level module name: reason} declared blocked on this host.  {} only when the host really declares nothing: AF_BLOCKED_NATIVE set to an empty value, or no
    declaration file at the DEFAULT location.  A file named by AF_BLOCKED_NATIVE_FILE that is missing, and any file that is unreadable or malformed, raise HostDeclarationError."""
    environ = os.environ if environ is None else environ
    if ENV in environ:
        return {m.strip(): "declared in %s" % ENV for m in environ[ENV].split(",") if m.strip()}
    p = host_file(repo, environ)
    if not p.is_file():
        if environ.get(FILE_ENV):
            raise HostDeclarationError("%s names %s, which does not exist" % (FILE_ENV, p))
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HostDeclarationError("%s cannot be read (%s): refusing to run as if nothing were blocked" % (p, type(exc).__name__)) from exc
    mods = doc.get("modules") if isinstance(doc, dict) else None
    if not isinstance(mods, dict) or not all(isinstance(k, str) and k.strip() and isinstance(v, str) for k, v in mods.items()):
        raise HostDeclarationError("%s must be {\"modules\": {name: reason}} with text names and reasons" % p)
    return {_top(k.strip()): v for k, v in mods.items()}


def _top(name) -> str:
    return str(name or "").split(".")[0]


def _module_level(tree):
    """statements that run when the module is imported: everything except the bodies of functions and lambdas (class bodies do run)"""
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                stack.append(child)


def _imports(nodes, package):
    """(absolute module names imported, string arguments of importorskip / import_module calls) among `nodes`"""
    mods, dynamic = set(), set()
    for n in nodes:
        if isinstance(n, ast.Import):
            mods.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                parts = package.split(".") if package else []
                parts = parts[:len(parts) - (n.level - 1)] if n.level - 1 <= len(parts) else []
                base = ".".join(parts + ([n.module] if n.module else []))
            if base:
                mods.add(base)
                mods.update("%s.%s" % (base, a.name) for a in n.names if a.name != "*")       # `from pkg import submodule`
        elif isinstance(n, ast.Call):
            fn = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None)
            if fn in ("importorskip", "import_module", "__import__") and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                dynamic.add(n.args[0].value)
    return mods, dynamic


def _local_file(name, repo) -> Path | None:
    if _top(name) not in LOCAL_ROOTS:
        return None
    base = Path(repo).joinpath(*name.split("."))
    for cand in (base.with_suffix(".py"), base / "__init__.py"):
        if cand.is_file():
            return cand
    return None


def _parse(path):
    try:
        return ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, SyntaxError, ValueError):
        return None


def chain_to_blocked(path, blocked, repo=REPO, _cache=None) -> list | None:
    """why importing `path` would reach a blocked module: [file, ..., 'import <module>'] or None.  The file itself is read WHOLE (a test calls its own functions); the repository
    modules it imports are followed through their module-level imports only (what runs at import time)."""
    if not blocked:
        return None
    repo, path = Path(repo), Path(path)
    cache = {} if _cache is None else _cache
    tree = _parse(path)
    if tree is None:
        return None
    rel = path.resolve().relative_to(repo.resolve()).as_posix() if repo.resolve() in path.resolve().parents else path.name
    package = ".".join(Path(rel).with_suffix("").parts[:-1])
    mods, dynamic = _imports(ast.walk(tree), package)
    for m in sorted(mods | dynamic):
        if _top(m) in blocked:
            return [rel, "import " + _top(m)]
    for m in sorted(mods):
        sub = _module_chain(m, blocked, repo, cache, ())
        if sub:
            return [rel] + sub
    return None


def _module_chain(name, blocked, repo, cache, seen):
    if name in cache:
        return cache[name]
    if name in seen:
        return None
    cache[name] = None                                                 # provisional: cycles resolve to "no chain through here"
    found = None
    parts = name.split(".")
    for i in range(1, len(parts) + 1):                                 # importing a.b.c imports a, a.b and a.b.c
        mod = ".".join(parts[:i])
        f = _local_file(mod, repo)
        if f is None:
            continue
        tree = _parse(f)
        if tree is None:
            continue
        package = mod if f.name == "__init__.py" else ".".join(parts[:i - 1])
        mods, dynamic = _imports(_module_level(tree), package)
        hit = next((m for m in sorted(mods | dynamic) if _top(m) in blocked), None)
        if hit:
            found = [f.resolve().relative_to(Path(repo).resolve()).as_posix(), "import " + _top(hit)]
            break
        for m in sorted(mods):
            if m == mod:
                continue
            sub = _module_chain(m, blocked, repo, cache, seen + (name,))
            if sub:
                found = [f.resolve().relative_to(Path(repo).resolve()).as_posix()] + sub
                break
        if found:
            break
    cache[name] = found
    return found


class ImportGuard(importlib.abc.MetaPathFinder):
    """first on sys.meta_path: a blocked module is refused before its loader (and its DLLs) is ever looked up"""

    def __init__(self, blocked):
        self.blocked = dict(blocked)
        self.hits = []                                                  # (module, PYTEST_CURRENT_TEST or None)

    def find_spec(self, fullname, path=None, target=None):
        top = _top(fullname)
        if top in self.blocked:
            self.hits.append((top, os.environ.get("PYTEST_CURRENT_TEST")))
            raise BlockedNativeDependency("BLOCKED NATIVE DEPENDENCY: %s cannot be loaded on this host (%s); the import was refused before any native code ran. "
                                          "This is not a pass: whatever needed it is unverified here." % (top, self.blocked[top]))
        return None


def install_guard(blocked):
    guard = ImportGuard(blocked)
    already = sorted(m for m in blocked if m in sys.modules)
    if blocked:
        sys.meta_path.insert(0, guard)
    return guard, already


def remove_guard(guard):
    if guard in sys.meta_path:
        sys.meta_path.remove(guard)
