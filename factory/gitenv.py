"""A git-safe copy of the environment.

Git reads command-line configuration out of ``GIT_CONFIG_COUNT`` and the
indexed pairs ``GIT_CONFIG_KEY_n`` / ``GIT_CONFIG_VALUE_n``. Both halves
of every pair below the count must be present; a half-written pair is
not "ignored", it is a PARSE ERROR that stops git before it does
anything at all::

    error: missing config value GIT_CONFIG_VALUE_0
    fatal: unable to parse command-line config          (exit 128)

That is exactly what the sanctioned launcher hands us. It intends to
clear the credential helper for the session -- ``credential.helper`` set
to the empty string, which is git's documented way of saying "no helper"
-- but it does it in ``cmd.exe``, where ``set "VAR="`` DELETES a variable
rather than setting it empty. So ``GIT_CONFIG_COUNT=1`` and
``GIT_CONFIG_KEY_0=credential.helper`` are exported and
``GIT_CONFIG_VALUE_0`` simply is not there, and every git invocation in
the process tree -- and in every child it spawns -- fails with exit 128.

**This module SUPPLIES the missing half. It never deletes the
``GIT_CONFIG_*`` keys, and no caller should.**

Deleting them also makes git start, which is precisely why it is the
dangerous fix: it silently restores the credential helper the launcher
deliberately cleared. That trades a loud, immediate, obviously-broken
failure for a quiet capability regression -- a session that believes it
holds no publishing credential while git happily finds one in the system
helper. Repair the pair; do not remove the intent.

Why this matters beyond convenience: several call sites in this
repository treat a failed git call as ABSENCE rather than as an error
(``tools/af/evidenceseal.py`` returns ``""``, ``tools/af/qa.py`` and the
lane helpers return empty strings or empty file lists). A gate that
cannot list the files it is hashing does not know it is hashing fewer.
The same defect in the Gary OS repository silently corrupted a
release-gate fingerprint, milestone integration-debt detection, and
deploy provenance before anyone noticed git was not running at all.

Stdlib only, on purpose: this is imported by the lowest-level tooling in
the repo and must never be able to introduce an import cycle.
"""

from __future__ import annotations

import os

__all__ = ["git_env", "COUNT", "KEY", "VALUE"]

COUNT = "GIT_CONFIG_COUNT"
KEY = "GIT_CONFIG_KEY_{}"
VALUE = "GIT_CONFIG_VALUE_{}"


def git_env(base: dict | None = None) -> dict:
    """Return a copy of ``base`` (default ``os.environ``) that git can parse.

    The copy is always a plain ``dict`` and the source mapping is never
    mutated, so a caller may pass ``os.environ`` safely.

    Repairs applied, and only these:

    * a pair below the count that has a ``KEY`` but no ``VALUE`` gets an
      EMPTY ``VALUE``. Empty is git's own spelling of "configured to
      nothing", which is what the launcher meant to say;
    * a pair below the count that has no ``KEY`` cannot be repaired -- an
      empty key is itself a parse error -- so the count is lowered to
      exclude it. Git indexes these pairs POSITIONALLY, so the only sound
      lowering is to the index of the FIRST incomplete pair: a later
      complete pair is unreachable once anything before it is gone. That
      count equals the number of leading complete pairs.

    Everything else is a no-op: no ``GIT_CONFIG_COUNT`` at all, a count
    that is not a non-negative integer (git will reject it itself, and
    guessing what was meant would be worse than letting it say so), and
    a count whose pairs are all complete.

    Keys are never removed. See the module docstring for why deleting
    them is the wrong fix even though it appears to work.
    """
    env = dict(os.environ if base is None else base)

    raw = env.get(COUNT)
    if raw is None:
        return env
    try:
        count = int(str(raw).strip())
    except (TypeError, ValueError):
        return env          # git will refuse this itself, and should.
    if count <= 0:
        return env

    for index in range(count):
        key_name = KEY.format(index)
        value_name = VALUE.format(index)
        if key_name not in env:
            # Unrepairable. Truncate here; nothing after it is reachable.
            env[COUNT] = str(index)
            return env
        if value_name not in env:
            env[value_name] = ""

    return env
