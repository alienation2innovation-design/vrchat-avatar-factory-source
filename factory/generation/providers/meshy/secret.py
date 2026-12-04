"""The API key: loaded once, wrapped immediately, revealed exactly once.

THE ONE CALL SITE
-----------------
``Secret.reveal()`` appears exactly once in this entire package, in
:func:`authorization_header` below, and an audit counts it
(``secret_discipline.json``). Everything else in the provider handles
the key as an opaque :class:`~factory.generation.remote_contract.Secret`
that refuses to render itself through ``str``, ``repr``, ``format``,
an f-string or ``json.dumps``.

WHY THE REDACTOR IS BUILT HERE AND NOT IN THE TRANSPORT
-------------------------------------------------------
The transport records vendor error bodies verbatim, and a vendor that
echoed our ``Authorization`` header into an error message would put the
key into a record we then commit. So text that leaves the transport is
run through a redactor. Building that redactor needs the plaintext —
which is precisely why it is built *here*, in the same function that
already legitimately holds it, closing over it. Putting the redactor in
``transport.py`` would have added a second ``reveal()`` call site for no
extra safety, and the count is the audit.

FAIL CLOSED, BEFORE ANYTHING HAPPENS
------------------------------------
A missing or malformed key refuses **before any network call and before
any file is written**. The refusal message never contains the key, not
even a prefix of it: :func:`api_key_refusals` describes the *shape*
problem and never quotes the value.
"""

from __future__ import annotations

import os
from typing import Callable, Mapping

from factory.generation.contracts import GenerationRefusal, RefusalCode
from factory.generation.remote_contract import Secret

#: The environment variable the key is read from. One module, one name.
API_KEY_ENV = "MESHY_API_KEY"

#: The vendor issues keys with this prefix (``msy_...``). Checked so a
#: pasted placeholder, a shell-quoting accident or the wrong secret
#: entirely is caught here rather than as a 401 from a paid endpoint.
API_KEY_PREFIX = "msy_"

#: Shortest plausible key. A prefix on its own is not a key.
API_KEY_MIN_LENGTH = 16

#: What a redactor substitutes for the key.
MASK = Secret.MASK

__all__ = [
    "API_KEY_ENV", "API_KEY_PREFIX", "API_KEY_MIN_LENGTH", "MASK",
    "MissingApiKey", "api_key_refusals", "api_key_present",
    "load_api_key", "authorization_header", "null_redactor",
]


class MissingApiKey(GenerationRefusal):
    """No usable key. A refusal, not a crash — and never a retry."""

    def __init__(self, reasons: list[str]) -> None:
        super().__init__(reasons, RefusalCode.PROVIDER_UNAVAILABLE)


def api_key_refusals(raw: object) -> list[str]:
    """Every reason this value cannot be used as a key, in one pass.

    Describes the defect without ever quoting the value. "It is 7
    characters long and does not start with the vendor's prefix" tells
    an operator what to fix; echoing the string tells everyone who
    later reads the log what the key is.
    """
    reasons: list[str] = []
    if raw is None:
        return [f"{API_KEY_ENV} is not set; refusing before any network "
                f"call and before writing any file"]
    if not isinstance(raw, str):
        return [f"{API_KEY_ENV} must be a string; got "
                f"{type(raw).__name__}"]
    if raw != raw.strip():
        reasons.append(
            f"{API_KEY_ENV} has leading or trailing whitespace; a key with "
            f"a stray newline authenticates as a different string than the "
            f"one that was pasted")
    value = raw.strip()
    if not value:
        return [f"{API_KEY_ENV} is set but empty; refusing before any "
                f"network call and before writing any file"]
    if any(ch.isspace() for ch in value):
        reasons.append(f"{API_KEY_ENV} contains whitespace inside the key")
    if not value.isascii() or not value.isprintable():
        reasons.append(f"{API_KEY_ENV} contains non-printable or non-ASCII "
                       f"characters")
    if not value.startswith(API_KEY_PREFIX):
        reasons.append(
            f"{API_KEY_ENV} does not start with the vendor's key prefix "
            f"{API_KEY_PREFIX!r}; the value is {len(value)} characters long "
            f"and is not quoted here on purpose")
    if len(value) < API_KEY_MIN_LENGTH:
        reasons.append(
            f"{API_KEY_ENV} is {len(value)} characters; a usable key is at "
            f"least {API_KEY_MIN_LENGTH}")
    return reasons


def api_key_present(env: Mapping[str, str] | None = None) -> bool:
    """Is a well-formed key available? Never raises.

    This is what a spend gate asks before it decides whether to
    authorise, so it must answer rather than explode.
    """
    source = os.environ if env is None else env
    return not api_key_refusals(source.get(API_KEY_ENV))


def load_api_key(env: Mapping[str, str] | None = None) -> Secret:
    """The key, wrapped. Raises :class:`MissingApiKey` with every reason.

    The raw string exists as a local for the length of this function
    and is then only reachable through ``Secret``.
    """
    source = os.environ if env is None else env
    raw = source.get(API_KEY_ENV)
    reasons = api_key_refusals(raw)
    if reasons:
        raise MissingApiKey(reasons)
    return Secret(str(raw).strip(), label=API_KEY_ENV)


def null_redactor(text: str) -> str:
    """A redactor for code paths that never held a key."""
    return text


def authorization_header(key: Secret) -> tuple[str, Callable[[str], str]]:
    """Build the ``Authorization`` header — and a redactor for it.

    **This is the one and only legal call site of ``Secret.reveal()``
    in this package.** The audit in ``secret_discipline.json`` counts
    occurrences and fails if there is more than one.

    Returns ``(header_value, redact)``. The header goes straight into
    the request and is never stored on an object, logged, or put into
    an exception. ``redact`` is applied to every piece of text that
    leaves the transport — vendor messages, exception strings — so that
    a server which echoes the header cannot make us record it.
    """
    if not isinstance(key, Secret):
        raise TypeError(
            f"the API key must be a remote_contract.Secret so it cannot be "
            f"rendered by accident; got {type(key).__name__}")
    if not key:
        raise MissingApiKey([f"{API_KEY_ENV} is empty at the point the "
                             f"Authorization header is built"])

    raw = key.reveal()                    # <-- THE ONE CALL SITE
    header = f"Bearer {raw}"
    needles = (header, raw)

    def redact(text: str) -> str:
        if not isinstance(text, str) or not text:
            return text
        for needle in needles:
            if needle in text:
                text = text.replace(needle, MASK)
        return text

    return header, redact
