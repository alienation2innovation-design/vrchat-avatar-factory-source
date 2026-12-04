"""Which avatar project is ACTIVE for this session -- resolved, never assumed.

Gary's rule, 2026-09-28: "Resolve the active project explicitly. If several
projects are present, do not silently choose one or combine their authority.
Remove hard-coded startup defaults."

So there is no default product in this module and no product literal in it.
The order is:

  1. an EXPLICIT token -- the `explicit` argument (a CLI `--avatar`), else the
     `AF_ACTIVE_AVATAR` environment variable -- resolved through the identity
     contracts (`identity.resolve_product`), so any alias, display name or
     recorded release variant reaches its one product;
  2. else the working directory, when it sits inside
     `avatar-projects/<id>/` -- that directory names the project;
  3. else the SOLE project package under `avatar-projects/*/PROJECT.json`,
     recorded as "sole project";
  4. several packages and no explicit choice -> REFUSE, listing every
     candidate. Never pick one, never merge them;
  5. no package at all -> REFUSE.

An explicit token must name a product that has a project package or an
identity contract; an unknown token refuses rather than inventing a product.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from factory.avatar import identity as I
from factory.avatar.project import PROJECT_FILE, PROJECTS_DIR, package_path

ENV_VAR = "AF_ACTIVE_AVATAR"

HOW_EXPLICIT = "explicit"
HOW_ENV = "env " + ENV_VAR
HOW_CWD = "working directory"
HOW_SOLE = "sole project"


class ActiveProjectError(Exception):
    """No single active project can be named honestly."""

    def __init__(self, message, candidates=()):
        super().__init__(message)
        self.candidates = list(candidates)


def project_candidates(repo_root) -> list:
    """Every `avatar-projects/<id>/PROJECT.json`, as {product, path}."""
    root = Path(repo_root) / PROJECTS_DIR
    if not root.is_dir():
        return []
    out = []
    for path in sorted(root.glob("*/" + PROJECT_FILE)):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ActiveProjectError(f"{path} is unreadable: {exc}")
        product = doc.get("product_id")
        if product != path.parent.name:
            raise ActiveProjectError(
                f"{path} sits in {path.parent.name!r} but declares product "
                f"{product!r}; a package names ONE product and its folder")
        out.append({"product": product,
                    "path": path.relative_to(repo_root).as_posix()})
    return out


def _resolve_token(repo_root, token, how, candidates):
    names = [c["product"] for c in candidates]
    try:
        found = I.resolve_product(repo_root, token)
    except I.IdentityError as exc:
        raise ActiveProjectError(
            f"active project {token!r} ({how}) refused: {exc}",
            names) from exc
    product = found["product_id"]
    has_package = package_path(repo_root, product).is_file()
    if found.get("matched_as") == "unclaimed" and not has_package:
        raise ActiveProjectError(
            f"active project {token!r} ({how}) names no project package and "
            f"no identity contract claims it", names)
    return {"product": product, "how": how, "requested": token,
            "matched_as": found.get("matched_as"),
            "has_package": has_package,
            "candidates": names}


def _from_cwd(repo_root, cwd):
    if cwd is None:
        return None
    try:
        rel = Path(cwd).resolve().relative_to(
            (Path(repo_root) / PROJECTS_DIR).resolve())
    except (ValueError, OSError):
        return None
    return rel.parts[0] if rel.parts else None


def resolve_active(repo_root, explicit=None, env=None, cwd=None) -> dict:
    """{product, how, candidates, ...} or ActiveProjectError. Read-only."""
    repo_root = Path(repo_root)
    env = os.environ if env is None else env
    candidates = project_candidates(repo_root)
    if explicit is not None and str(explicit).strip():
        return _resolve_token(repo_root, str(explicit).strip(),
                              HOW_EXPLICIT, candidates)
    from_env = str(env.get(ENV_VAR) or "").strip()
    if from_env:
        return _resolve_token(repo_root, from_env, HOW_ENV, candidates)
    here = _from_cwd(repo_root, cwd)
    if here and package_path(repo_root, here).is_file():
        return _resolve_token(repo_root, here, HOW_CWD, candidates)
    if len(candidates) == 1:
        only = candidates[0]
        return {"product": only["product"], "how": HOW_SOLE,
                "requested": None, "matched_as": "package",
                "has_package": True, "package": only["path"],
                "candidates": [only["product"]]}
    if not candidates:
        raise ActiveProjectError(
            f"no avatar project package exists under {PROJECTS_DIR.as_posix()}/"
            f"*/{PROJECT_FILE}; name one with --avatar or {ENV_VAR}")
    names = [c["product"] for c in candidates]
    raise ActiveProjectError(
        f"{len(names)} avatar projects are present ({', '.join(names)}) and "
        f"none was chosen. Nothing is selected and nothing is combined: "
        f"choose one with --avatar <id> or {ENV_VAR}=<id>.", names)
