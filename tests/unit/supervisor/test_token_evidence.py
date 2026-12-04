"""Prose may not prove transaction ownership.

`census.launchers()` reports `holds_lease` and `passes_token`, and
`owns_transaction` is their conjunction. Both were regexes over source
TEXT -- `WriterLease\\(` and `transaction_env\\(` -- so any occurrence
counted, including one inside a comment.

That became live after the launcher families adopted
`attest.spawn_blender`. The only `transaction_env(` left in
`tools/lb_rig.py` and `tools/lb_retopo.py` was in a COMMENT explaining
that the shared spawn still calls it, and `passes_token` read True from
that paragraph. The ownership was real; the evidence was prose, and
reformatting the paragraph would have silently flipped
`owns_transaction` to False.

It is the same defect as `_mentions_mutation` counting the word "write"
in a docstring, and as the stage-report census counting the helper
written to fix it. Third time. So these tests pin CALL evidence and
refuse text evidence, in both directions.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from factory.supervisor import census

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------
# NEGATIVE CONTROLS -- text that must prove nothing
# ---------------------------------------------------------------------

COMMENT_ONLY = '''
# the shared spawn still calls transaction_env() and takes WriterLease(
def go():
    return 1
'''

DOCSTRING_ONLY = '''
def go():
    """Explains that WriterLease( is taken and transaction_env( stamped."""
    return 1
'''

STRING_LITERAL_ONLY = '''
MESSAGE = "call transaction_env( after WriterLease( to own the transaction"
def go():
    return MESSAGE
'''

IMPORTED_BUT_NEVER_CALLED = '''
from factory.supervisor.lease import WriterLease, transaction_env
def go():
    return 1
'''


@pytest.mark.parametrize("label,source", [
    ("comment", COMMENT_ONLY),
    ("docstring", DOCSTRING_ONLY),
    ("string literal", STRING_LITERAL_ONLY),
    ("imported but never called", IMPORTED_BUT_NEVER_CALLED),
])
def test_text_alone_never_proves_ownership(label, source):
    assert census.holds_lease(source) is False, (
        f"a {label} satisfied holds_lease")
    assert census.passes_token(source) is False, (
        f"a {label} satisfied passes_token")


def test_the_exact_comment_that_caused_this_proves_nothing():
    """Copied from tools/lb_rig.py as it stood when this was found."""
    source = '''
def run_stage(stage):
    # ADOPTION OF THE SHARED PROTOCOL, not a second implementation.
    # ... the launcher is the only thing alive for the whole
    # open-mutate-save cycle, and the shared spawn's `transaction_env()`
    # still refuses if it is not held.
    return stage
'''
    assert census.passes_token(source) is False


def test_a_file_that_will_not_parse_fails_closed():
    """An unreadable launcher is not a launcher that owns anything."""
    assert census.holds_lease("def broken(:\n") is False
    assert census.passes_token("def broken(:\n") is False


# ---------------------------------------------------------------------
# POSITIVE CONTROLS -- real propagation, by every route that exists
# ---------------------------------------------------------------------

def test_a_direct_call_proves_it():
    source = '''
from factory.supervisor.lease import WriterLease, transaction_env
def go(repo):
    with WriterLease(repo):
        return transaction_env()
'''
    assert census.holds_lease(source) is True
    assert census.passes_token(source) is True


def test_an_aliased_module_call_proves_it():
    """`L.transaction_env(...)` is the same call under another name."""
    source = '''
from factory.supervisor import lease as L
def go(repo):
    with L.WriterLease(repo):
        return L.transaction_env()
'''
    assert census.holds_lease(source) is True
    assert census.passes_token(source) is True


def test_the_shared_spawn_wrapper_proves_it():
    """`attest.spawn_blender` calls `transaction_env()` internally and
    refuses without the lease, so routing through it genuinely passes
    the token. Requiring the literal call would have forced every
    migrated launcher to keep a redundant one to satisfy a matcher."""
    source = '''
from factory.supervisor import attest
from factory.supervisor.lease import WriterLease
def go(repo):
    with WriterLease(repo):
        return attest.spawn_blender(blender_exe="b", script="s", args=[])
'''
    assert census.holds_lease(source) is True
    assert census.passes_token(source) is True


def test_blendwriter_counts_as_holding_the_lease():
    source = '''
from factory.supervisor.blendwriter import BlendWriter
def go(repo):
    with BlendWriter(repo) as w:
        return w
'''
    assert census.holds_lease(source) is True


# ---------------------------------------------------------------------
# THE LIVE TREE -- ownership must survive the stricter evidence
# ---------------------------------------------------------------------

#: Every launcher that genuinely owns a Blender transaction today. Named,
#: because a count would go green on any ten rows.
OWNING_LAUNCHERS = (
    "factory/build.py", "tools/af/broker.py", "tools/lb_face.py",
    "tools/lb_motion.py", "tools/lb_qa.py", "tools/lb_retopo.py",
    "tools/lb_rig.py", "tools/lb_unity.py",
)


def test_every_owning_launcher_still_proves_it_by_call():
    rows = {r["launcher"]: r for r in census.launchers(REPO_ROOT)}
    for name in OWNING_LAUNCHERS:
        row = rows.get(name)
        assert row is not None, f"{name} is no longer a launcher"
        assert row["holds_lease"] is True, f"{name} lost holds_lease"
        assert row["passes_token"] is True, f"{name} lost passes_token"
        assert row["owns_transaction"] is True


def test_the_migrated_launchers_do_not_rely_on_a_comment():
    """The regression this file exists for.

    Strip every comment from a migrated launcher and it must still
    prove ownership -- because the proof is a call, not a paragraph.
    """
    import io
    import tokenize

    for name in ("tools/lb_rig.py", "tools/lb_retopo.py",
                 "tools/lb_motion.py"):
        source = (REPO_ROOT / name).read_text(encoding="utf-8")
        stripped = []
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type != tokenize.COMMENT:
                stripped.append(tok)
        without_comments = tokenize.untokenize(stripped)
        assert census.passes_token(without_comments) is True, (
            f"{name} only proves passes_token via a comment")
        assert census.holds_lease(without_comments) is True
