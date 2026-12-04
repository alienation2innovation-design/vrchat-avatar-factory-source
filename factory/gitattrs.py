"""Which paths git stores VERBATIM, asked of git rather than re-parsed.

THE DRIFT THIS EXISTS TO MAKE IMPOSSIBLE. `.gitattributes` pins
`* text=auto eol=lf` and then exempts specific trees with `-text`, so
their bytes survive a checkout unchanged. Two places need to know that
list: the checkout itself, and the line-ending guard that asserts no
tracked text file carries CRLF. Until now the guard kept its own copy,
`EXEMPT_PREFIXES`, as a hand-maintained tuple of string prefixes.

Two lists meaning the same thing drift, and this one did: adding
`audit/runs/** -text` to `.gitattributes` -- so committed run logs keep
the exact producer bytes their `log_sha256` binds -- left the guard's
tuple untouched and turned nine evidence files into CRLF offenders. The
policy was right in one file and absent from the other.

So there is no second list. `git check-attr` resolves the real
`.gitattributes` rules, including precedence, negation, per-directory
files and pattern syntax this module would otherwise have to
reimplement. A pattern form nobody here has thought of still gets the
right answer, because git is the thing being asked.

`--stdin` batches: one process for the whole tree, not one per file.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from factory.gitenv import git_env

#: git's answer for a path the attributes make verbatim. `text` is
#: explicitly unset (`-text`), as opposed to `set`, `auto`, or
#: `unspecified` for a path no rule mentions.
UNSET = "unset"


def byte_preserved(repo_root, paths) -> set:
    """The subset of `paths` git stores and restores byte-for-byte.

    A path whose `text` attribute is UNSET is never eol-filtered, so its
    blob may legitimately contain CRLF and a checkout returns exactly
    the bytes that were committed. Everything else is subject to
    `eol=lf` and must not carry CRLF in the working tree.

    Returns an empty set if git cannot be run, which is the safe
    direction: nothing is treated as exempt, and the caller's guard
    stays maximally strict rather than silently excusing everything.
    """
    paths = list(paths)
    if not paths:
        return set()

    try:
        done = subprocess.run(
            ("git", "check-attr", "--stdin", "-z", "text"),
            cwd=str(Path(repo_root)), input="\0".join(paths).encode("utf-8"),
            capture_output=True, timeout=120, env=git_env())
    except (OSError, subprocess.SubprocessError):
        return set()
    if done.returncode != 0:
        return set()

    # -z output is a flat NUL-separated stream of (path, attr, value)
    # triples. Parsed positionally because a PATH MAY CONTAIN ANY
    # BYTE INCLUDING A COLON, which is why the -z form exists.
    fields = done.stdout.split(b"\0")
    out = set()
    for i in range(0, len(fields) - 2, 3):
        path, _attr, value = fields[i:i + 3]
        if value.decode("utf-8", "replace") == UNSET:
            out.add(path.decode("utf-8", "replace"))
    return out


def is_byte_preserved(repo_root, path) -> bool:
    """Single-path convenience. Prefer `byte_preserved` for many."""
    return str(path) in byte_preserved(repo_root, [str(path)])
