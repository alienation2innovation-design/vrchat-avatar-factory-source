"""Write tracked text with LF, on every platform, without remembering to.

THE TRAP, PAID FOR TWICE IN ONE SESSION. `Path.write_text()` and
`open(path, "w")` apply the platform's newline translation, so on
Windows every "\\n" becomes CRLF. `.gitattributes` pins `* text=auto
eol=lf`, and git's index stat cache will report a CRLF-rewritten file
CLEAN -- so the difference stays invisible until some hash disagrees.

It cost a committed run log whose `log_sha256` verified on the machine
that wrote it and nowhere else, and then, after that was fixed, a
generated `audit/ownership-groups.json` that landed with CRLF because
the writer said `open(..., "w")`. Two different files, one cause, and
the second arrived while the first was still fresh. Asking every future
script author to remember `newline="\\n"` is not a control -- 149
`write_text(` calls in `factory/` and `tools/` today, 40 of which pass
it.

WHY BYTES, NOT `newline="\\n"`. Both work. Encoding to bytes and calling
`write_bytes` cannot be undone by a caller who later adds an
`encoding=` and drops the newline argument, and it makes the intent
literal: these exact bytes, on disk. This is `tools/lb_freeze.py`'s
approach, which already had it right and said so in its docstring --
generalised here rather than reinvented, and lb_freeze now calls this.

THE EXPLICIT EXCEPTION. Files under a `-text` rule in `.gitattributes`
are byte-preserved PROVENANCE -- run logs whose digest binds the exact
bytes a producer emitted, the vendored MANIFEST, the canonical
production base. Those are written by their producers verbatim and must
NOT be normalised by anything here. `factory.gitattrs.byte_preserved`
is the authority on which paths those are; this module is for ordinary
tracked text, which is everything else.
"""
from __future__ import annotations

import json
from pathlib import Path


def write_text_lf(path, text: str) -> Path:
    """Write `text` with LF endings, whatever the platform does.

    Any CR the caller supplied is normalised too: a string assembled
    from something that already carried CRLF is exactly the case that
    slips through a `newline="\\n"` argument, because that argument only
    governs translation of "\\n" and passes an existing "\\r" straight
    to disk.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    path.write_bytes(normalised.encode("utf-8"))
    return path


def write_json_lf(path, document, *, indent=2, sort_keys=True) -> Path:
    """A tracked JSON artefact, deterministic and LF-terminated.

    `sort_keys` by default because these files are diffed and hashed:
    a document whose key order depends on insertion order produces a
    different digest for the same content.
    """
    return write_text_lf(
        path, json.dumps(document, indent=indent, sort_keys=sort_keys) + "\n")
