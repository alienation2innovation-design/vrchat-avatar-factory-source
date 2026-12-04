"""Identity of the IMPLEMENTATION a piece of work depends on (audit 2026-11-12, finding O4).

A retry window is "the attempts since the inputs last changed".  The inputs used to be data only (plans, adapter switches), so a repaired handler or adapter left an exhausted
defect exhausted, while the mission's own explanation said a revised implementation reopens it.  This module gives the missing input: a digest of the code that would run.

    callable_identity(fn) / target_identity("module:function")
        the function's own definition plus every top-level definition of ITS module that it reaches by name (functions, classes, constants, the import lines it uses),
        transitively.  Hashed from the parsed syntax tree, so comments and layout are not a change, and an edit to a function it never reaches is not a change either.
        Nothing is imported or executed to compute it (a writer module may import an application or a blocked native package): the source file is located and parsed.
    files_identity(repo, patterns)
        declared dependencies that live in other files (a script the adapter runs, a Unity editor script it installs): sha256 of each file's bytes.
    launched_scripts(module, function) / local_imports(repo, script)
        the script files a registered writer function hands to its launcher (the literal first argument of its run_writer(...) calls), and the repository modules such a
        script imports directly.  Read from source.  A writer whose script cannot be read this way is reported as such by the caller, never treated as having none.

What it does not see: code reached only through another module's attribute (module.function), unless that file is declared as a dependency; data files; the interpreter.
An implementation that cannot be located is reported as unresolved with a stable marker; it is never silently equal to a resolved one."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _module_file(module: str):
    m = sys.modules.get(module)
    f = getattr(m, "__file__", None) if m is not None else None
    if not f:
        try:
            spec = importlib.util.find_spec(module)
        except (ImportError, ValueError, AttributeError):
            spec = None
        f = spec.origin if spec is not None and spec.origin not in (None, "built-in", "frozen") else None
    return Path(f) if f and str(f).endswith(".py") and Path(f).is_file() else None


def _top_level(tree) -> dict:
    """name -> the top-level statement(s) that define it"""
    out = {}
    for n in tree.body:
        names = []
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [n.name]
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            names = [t.id for tg in targets for t in ast.walk(tg) if isinstance(t, ast.Name)]
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [(a.asname or a.name).split(".")[0] for a in n.names]
        for name in names:
            out.setdefault(name, []).append(n)
    return out


def _dump(n) -> str:
    if isinstance(n, (ast.Import, ast.ImportFrom)):
        return ast.dump(n)
    return ast.dump(n, include_attributes=False)


def source_identity(module: str, name: str) -> dict:
    """{"target", "sha256", "members"} for a top-level definition of a module, from its source; {"target", "sha256": "unresolved:..."} when it cannot be located"""
    target = "%s:%s" % (module, name)
    f = _module_file(module)
    if f is None:
        return {"target": target, "sha256": "unresolved:" + _h("no source file|" + target)[:24], "unresolved": "the module's source file was not found"}
    try:
        tree = ast.parse(f.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError) as exc:
        return {"target": target, "sha256": "unresolved:" + _h("unparsable|" + target)[:24], "unresolved": "the module's source cannot be parsed (%s)" % type(exc).__name__}
    top = _top_level(tree)
    if name not in top:
        return {"target": target, "sha256": "unresolved:" + _h("not defined|" + target)[:24], "unresolved": "%s is not defined at the top level of %s" % (name, module)}
    seen, todo = {}, [name]
    while todo:
        cur = todo.pop()
        if cur in seen:
            continue
        nodes = top[cur]
        seen[cur] = _h("\n".join(_dump(n) for n in nodes))
        for n in nodes:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                continue
            for sub in ast.walk(n):
                if isinstance(sub, ast.Name) and sub.id in top and sub.id not in seen:
                    todo.append(sub.id)
    return {"target": target, "sha256": _h(json.dumps(sorted(seen.items()))), "members": sorted(seen)}


def _code_digest(code) -> str:
    parts = [code.co_code.hex(), repr(code.co_names), repr(code.co_varnames)]
    for c in code.co_consts:
        parts.append(_code_digest(c) if hasattr(c, "co_code") else repr(c))
    return _h("|".join(parts))


def callable_identity(fn) -> dict:
    """identity of a callable: from its module's source when it is a top-level definition there; from its compiled code when it has no locatable definition (a lambda, a
    function built at run time); unresolved otherwise"""
    module, name = getattr(fn, "__module__", None), getattr(fn, "__name__", None)
    if module and name and name != "<lambda>" and getattr(fn, "__qualname__", name) == name:
        got = source_identity(module, name)
        if "unresolved" not in got:
            return got
    code = getattr(fn, "__code__", None)
    target = "%s:%s" % (module, getattr(fn, "__qualname__", name))
    if code is not None:
        return {"target": target, "sha256": "code:" + _code_digest(code), "basis": "compiled code (no top-level source definition)"}
    return {"target": target, "sha256": "unresolved:" + _h("no code|" + target)[:24], "unresolved": "not a Python function with source or code"}


def target_identity(target) -> dict:
    """identity of "module:function" without importing the module"""
    if not isinstance(target, str) or target.count(":") != 1 or not all(target.split(":")):
        return {"target": str(target), "sha256": "unresolved:" + _h("bad target|%s" % target)[:24], "unresolved": "not a module:function target"}
    module, name = target.split(":")
    return source_identity(module, name)


def module_literal(module: str, name: str):
    """the value of a top-level literal assignment (a declared table such as WRITER_SCRIPTS) read from source, or None"""
    f = _module_file(module)
    if f is None:
        return None
    try:
        tree = ast.parse(f.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return None
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            try:
                return ast.literal_eval(n.value)
            except (ValueError, SyntaxError):
                return None
    return None


def files_identity(repo, patterns) -> dict:
    """repo-relative path -> sha256 of its bytes for every declared dependency file; a pattern that matches nothing is recorded as missing (so the file appearing is a change)"""
    repo, out = Path(repo), {}
    for pat in sorted(set(patterns or ())):
        hits = sorted(p for p in repo.glob(pat) if p.is_file()) if any(ch in pat for ch in "*?[") else ([repo / pat] if (repo / pat).is_file() else [])
        if not hits:
            out[pat] = "missing"
        for p in hits:
            out[p.relative_to(repo).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def launched_scripts(module: str, function: str, launcher: str = "run_writer"):
    """the script paths a top-level function passes as the literal first argument of `launcher(...)`, sorted; [] when it makes no such call; None when the function's source
    cannot be located (so "none found" and "could not look" stay different answers)"""
    f = _module_file(module)
    if f is None:
        return None
    try:
        tree = ast.parse(f.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return None
    fn = next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function), None)
    if fn is None:
        return None
    out = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and ((isinstance(n.func, ast.Name) and n.func.id == launcher) or (isinstance(n.func, ast.Attribute) and n.func.attr == launcher)):
            if n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                out.add(n.args[0].value.replace("\\", "/"))
            else:
                out.add("<not a literal>")                              # a computed script path: the caller reports it, it is not silently dropped
    return sorted(out)


def local_imports(repo, script) -> list:
    """repository-relative paths of the modules a script imports directly (anywhere in it) that are files of this repository; one level, not transitive"""
    repo = Path(repo)
    try:
        tree = ast.parse((repo / script).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return []
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            names.add(n.module)
            names |= {"%s.%s" % (n.module, a.name) for a in n.names}
    out = set()
    for name in names:
        rel = name.replace(".", "/")
        for cand in (rel + ".py", rel + "/__init__.py"):
            if (repo / cand).is_file():
                out.add(cand)
                break
    return sorted(out)
