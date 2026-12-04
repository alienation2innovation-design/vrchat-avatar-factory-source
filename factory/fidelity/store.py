"""Content-addressed, write-once, and safe when two writers collide.

WRITE-ONCE MEANS THE OPERATING SYSTEM DECIDES WHO CREATED THE FILE.

The first version of this module checked `path.exists()` and then wrote
through a temporary file and `os.replace`. That is check-then-act, and
`os.replace` OVERWRITES -- so two processes that both find an address
free both write, and the second silently destroys the first. Measured,
not hypothetical: four racing processes, two of them saw the address as
free, and on Windows the collision surfaced as
`PermissionError: [WinError 5]` from `os.replace` rather than as
anything a caller would recognise.

That matters here specifically. Wave lanes are launched in parallel by
design, receipts are written at finish, and `builds/` is immutable by
project rule -- a rule a last-writer-wins store quietly does not
implement.

The repair is one atomic `O_CREAT | O_EXCL` create, which exactly one
caller can win. Everybody else takes the losing branch and compares
content, which is where the idempotence and disagreement rules already
lived. THE COST IS NAMED RATHER THAN HIDDEN: a crash between create and
write leaves a truncated file, and `get()` then refuses loudly on the
digest rather than resolving it to something. Loud and stuck beats quiet
and wrong.

THE INDEX IS DERIVED. It exists so a human can list a store without
reading every file. Delete it and `rebuild_index()` reconstructs it;
disagree with it and the RECORDS win. A cache anybody trusts is a second
source of truth, and this repository has already paid for one of those.

Pure: stdlib only. No `bpy`, no `jsonschema`.
"""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path

from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused

INDEX_BASENAME = "index.json"
INDEX_SCHEMA = "af-context-store-index/1"

#: Where each kind of record lives, relative to a repository root. Named
#: here so the paths are one fact rather than string literals spread
#: across the routes that write them.
#:
#: RECEIPTS ARE DELIBERATELY NOT HERE. A receipt's namespace comes from
#: its task's MANIFEST -- see `collectability.receipts_namespace` -- so
#: that a `builds/_review/` lane does not have its evidence written into
#: a namespace it does not own. A constant here would have hard-coded
#: `builds/_agents/` and quietly done exactly that.
CONTEXTS_ROOT = "contracts/contexts"
ADMISSIONS_ROOT = "contracts/admissions"


def contexts_root(repo_root, avatar) -> Path:
    return Path(repo_root) / CONTEXTS_ROOT / avatar


def admissions_root(repo_root, avatar) -> Path:
    return Path(repo_root) / ADMISSIONS_ROOT / avatar


class ContextStore:
    """A write-once, content-addressed directory of sealed records."""

    def __init__(self, root):
        self.root = Path(root)

    # -- writing -------------------------------------------------------

    def put(self, record) -> Path:
        """Write a record at its OWN digest. Idempotent; never overwrites."""
        return self.put_at(sealed.verify_digest(record), record)

    def put_at(self, address, record) -> Path:
        """Write a record at a named address.

        Separated from `put` so a caller can deliberately aim two
        DIFFERENT records at ONE address -- which is the only way to
        exercise the race, since content addressing otherwise keeps
        colliding writers apart by construction.
        """
        sealed.verify_digest(record)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / ("%s.json" % address)
        body = sealed.canonical(record)

        if self._create_exclusively(path, body):
            self._touch_index(address, record)
            return path

        # We lost the create. Somebody else owns this address; the only
        # question left is whether they wrote the same thing.
        existing = path.read_text(encoding="utf-8")
        if existing != body:
            raise FidelityRefused(
                "%s already exists with different content. A record is "
                "written once; rewriting one in place turns evidence into a "
                "draft, and `builds/` is immutable by project rule besides."
                % path)
        self._touch_index(address, record)
        return path

    @staticmethod
    def _create_exclusively(path: Path, body: str) -> bool:
        """One atomic create. True if THIS caller made the file.

        `O_CREAT | O_EXCL` is the whole mechanism: the kernel decides,
        and it can only decide once. No check precedes it, so there is no
        window between checking and acting.
        """
        try:
            handle = os.open(str(path),
                             os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        except OSError as exc:                      # pragma: no cover
            if exc.errno == errno.EEXIST:
                return False
            raise
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as out:
                out.write(body)
                out.flush()
                os.fsync(out.fileno())
        except BaseException:
            # A half-written record must not linger looking complete.
            try:
                path.unlink()
            except OSError:                          # pragma: no cover
                pass
            raise
        return True

    # -- reading -------------------------------------------------------

    def get(self, digest) -> dict:
        """Resolve by address, verifying that the content still matches it."""
        path = self.root / ("%s.json" % digest)
        if not path.is_file():
            raise FidelityRefused(
                "no record at %s. An absent record is refused rather than "
                "returned as None, because None is the value every caller "
                "treats as 'nothing was wrong'." % path)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise FidelityRefused(
                "%s is not readable JSON (%s). A record that cannot be parsed "
                "is refused loudly rather than resolved to something: a crash "
                "between create and write leaves exactly this, and a store "
                "that quietly skipped it would lose the evidence silently."
                % (path, exc))
        actual = sealed.digest_of(record)
        if actual != digest:
            raise FidelityRefused(
                "the record stored at %s does not match its address: it "
                "digests to %s. A record edited in place still sits at the "
                "address of what it used to say." % (path, actual))
        sealed.verify_digest(record)
        return record

    def records(self) -> list:
        if not self.root.is_dir():
            return []
        return sorted(p for p in self.root.glob("*.json")
                      if p.name != INDEX_BASENAME)

    # -- the derived index ---------------------------------------------

    def rebuild_index(self) -> dict:
        """Reconstruct the index by scanning. The records are the truth."""
        entries = {}
        for path in self.records():
            record = json.loads(path.read_text(encoding="utf-8"))
            digest = record.get("digest")
            if not digest or sealed.digest_of(record) != digest:
                raise FidelityRefused(
                    "%s cannot be indexed: its content does not match its "
                    "own digest, so nothing in it can be trusted" % path)
            entries[path.stem] = {"schema": record.get("schema"),
                                  "utc": record.get("utc"),
                                  "digest": digest}
        index = {"schema": INDEX_SCHEMA,
                 "derived": True,
                 "what_this_is_not": (
                     "not authority. Delete it and rebuild_index() "
                     "reconstructs it from the records; if it disagrees with "
                     "them, the records win and this is stale."),
                 "records": entries}
        self.root.mkdir(parents=True, exist_ok=True)
        self._write_index(index)
        return index

    def index(self) -> dict:
        path = self.root / INDEX_BASENAME
        if not path.is_file():
            return self.rebuild_index()
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_index(self, index) -> None:
        """The index MAY be overwritten -- it is derived, not evidence."""
        path = self.root / INDEX_BASENAME
        tmp = path.with_suffix(".json.tmp.%d" % os.getpid())
        tmp.write_text(sealed.canonical(index), encoding="utf-8",
                       newline="\n")
        os.replace(tmp, path)

    def _touch_index(self, address, record) -> None:
        try:
            index = self.index()
        except (json.JSONDecodeError, FidelityRefused, OSError):
            index = {"schema": INDEX_SCHEMA, "derived": True, "records": {}}
        index.setdefault("records", {})[address] = {
            "schema": record.get("schema"), "utc": record.get("utc"),
            "digest": record.get("digest")}
        index.setdefault("derived", True)
        index.setdefault("schema", INDEX_SCHEMA)
        index.setdefault("what_this_is_not", (
            "not authority. Delete it and rebuild_index() reconstructs it "
            "from the records; if it disagrees with them, the records win."))
        try:
            self._write_index(index)
        except OSError:                              # pragma: no cover
            # Two writers racing on a DERIVED file is not a failure of
            # the record they just wrote. The index rebuilds on demand.
            pass
