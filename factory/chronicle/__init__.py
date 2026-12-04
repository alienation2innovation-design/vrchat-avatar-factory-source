"""The factory's institutional memory: one tracked, append-only history.

The three roles, kept apart on purpose:

  * `event.py`     -- what an event IS, and what makes two of them the
                      same. Identity (`event_id`, UUIDv5), ordering
                      (`seq`) and time (`timestamp_utc`) are three
                      fields, never one.
  * `writer.py`    -- the ONE canonical writer. Locked, atomic,
                      idempotent, and refuses to run from a linked
                      worktree.
  * `proposal.py`  -- how a worker records a fact without touching
                      canonical history: it proposes, the Lead admits.

The rule the whole package exists to enforce: **worker claims are
REPORTED until evidence earns them admission.** Nothing becomes history
because somebody said so.
"""
from factory.chronicle.event import (EVENT_TYPES, SCHEMA, STATUSES,
                                     ChronicleError, build,
                                     derive_event_id, provenance_digest,
                                     verify_digest)
from factory.chronicle.writer import (Chronicle, assert_canonical_checkout,
                                      avatars, is_linked_worktree)

__all__ = ["Chronicle", "ChronicleError", "EVENT_TYPES", "SCHEMA",
           "STATUSES", "assert_canonical_checkout", "avatars", "build",
           "derive_event_id", "is_linked_worktree", "provenance_digest",
           "verify_digest"]
