"""The one sanctioned way to mutate a .blend -- for the WHOLE transaction.

THE INVARIANT IS NOT "the save is lease-protected". It is:

    THE ENTIRE BLENDER MUTATION TRANSACTION IS LEASE-PROTECTED.

The lease must be held BEFORE the first mutation and through all of it:
source load and bind, every geometry / rig / material / weight /
shape-key edit, the validation and region-freeze checks, the candidate
save, and the stage report -- then released.

WHY THAT DISTINCTION IS LOAD-BEARING, AND WHY THIS FILE WAS WRONG. An
earlier version of this module exported `sanctioned_save(out, stage=...)`
which acquired the lease, saved, filed the report and released. It looked
like a safe one-liner and it is the exact hole: a caller does

    open_mainfile(source)        # mutation, UNPROTECTED
    ...200 lines of edits...     # mutation, UNPROTECTED
    sanctioned_save(out)         # takes the lease far too late

and every edit happened while a second Blender process could have been
doing the same thing to the same file. A shared `save_as()` helper that
acquires at save time has precisely this defect, and three stage
families in this repo are built on exactly such a helper.

So `sanctioned_save` is gone. It is not deprecated with a warning,
because a warning is something a busy author skips; calling it now
raises and says what to do instead.

    from factory.supervisor.blendwriter import BlendWriter

    with BlendWriter(REPO_ROOT, stage="g2_weights") as writer:
        writer.open(source)          # bind INSIDE the transaction
        ...                          # every mutation, still inside
        writer.save(out, extra=report)

THE SCOPE IS CHECKABLE, NOT MERELY DOCUMENTED.
`factory.supervisor.lease.transaction_scope_violations` parses each
module and reports any bpy mutation that is not lexically inside a
`with BlendWriter(...)` block, so "took the lease too late" is a test
failure rather than a habit.

BPY IS IMPORTED LAZILY. This module is imported by host-side tests and
by the census, neither of which runs under Blender.
"""
from __future__ import annotations

import sys
from pathlib import Path

from factory.supervisor.lease import BLENDER, LeaseError, WriterLease

#: What a module must contain to count as using the sanctioned path.
SANCTIONED_NAMES = ("BlendWriter",)


class BlendWriter:
    """Hold the capacity-1 lease across an entire Blender transaction."""

    def __init__(self, repo_root, *, stage: str, resource=BLENDER,
                 holder=None):
        if not stage:
            raise LeaseError(
                "a blend transaction must name its stage; the stage is "
                "what the report is filed under and what a later reader "
                "uses to find out which process produced a candidate")
        self.repo_root = Path(repo_root)
        self.stage = stage
        self.lease = WriterLease(repo_root, resource,
                                 holder=holder or stage)
        self.opened = None
        self.saved = []

    def __enter__(self) -> "BlendWriter":
        self.lease.acquire()
        return self

    def __exit__(self, *exc):
        self.lease.release()
        return False

    # -- the transaction ----------------------------------------------
    def open(self, source, *, load_ui=False):
        """Bind the source blend INSIDE the transaction.

        Loading a file is itself a mutation of the Blender session, and
        it is the first thing a stage does. Doing it before the lease is
        taken means two processes can be part-way through loading
        different sources into what the scheduler believes is one
        capacity-1 resource.
        """
        self.lease.assert_held()
        import bpy                                # noqa: PLC0415
        bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=load_ui)
        self.opened = str(source)
        return self.opened

    def save(self, out, *, extra=None) -> dict:
        """Save, then hash -- lease held, or refuse.

        Returns the stage report's `output` record so a caller can put it
        straight into its own JSON without re-hashing, and without
        re-hashing WRONGLY, which is how a 12-character prefix ended up
        stored as an identity.
        """
        self.lease.assert_held()

        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)

        import bpy                                # noqa: PLC0415
        bpy.ops.wm.save_as_mainfile(filepath=str(out))

        repo = str(self.repo_root)
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from blender_scripts.authoring import stage_report

        record = stage_report.output_record(out)
        # DEPENDENCY INVENTORY (2026-11-18).  A saved file's hash does not say
        # what it looks like: the textures it reads are part of its identity.
        # Every save through this writer therefore records what the saved file
        # reads from outside itself, bound to the saved bytes, where the
        # approval-readiness read can find it.  A failure to inventory never
        # blocks the save; it leaves the inventory MISSING, and a missing
        # inventory blocks an approval request (unknown is not ready).
        record["dependency_inventory"] = file_inventory(out, saved_file_references(bpy))
        report_path = stage_report.write_stage_report(
            out, self.stage, extra=extra)
        self.saved.append({"path": str(out),
                           "sha256": record.get("sha256"),
                           "stage_report": str(report_path),
                           "dependency_inventory": record["dependency_inventory"].get("state")})
        return record


def saved_file_references(bpy) -> list:
    """What the open file reads from OUTSIDE itself, as [name, absolute path, packed].

    Right after `save_as_mainfile` the session IS the saved file, so this is
    its read-back: every image datablock (those reached only through a nested
    node group included) and every linked library.  Packed data is listed and
    marked; it lives inside the file and is not an external reference.
    """
    rows = []
    for im in getattr(bpy.data, "images", []):
        path = getattr(im, "filepath", "") or ""
        packed = bool(getattr(im, "packed_file", None))
        if not path or getattr(im, "source", "FILE") not in ("FILE", "SEQUENCE", "MOVIE", "TILED"):
            continue                              # generated / viewer images have no file
        rows.append([str(getattr(im, "name", "")), str(Path(bpy.path.abspath(path)).resolve()), packed])
    for lib in getattr(bpy.data, "libraries", []):
        path = getattr(lib, "filepath", "") or ""
        if path:
            rows.append([str(getattr(lib, "name", "")), str(Path(bpy.path.abspath(path)).resolve()), False])
    return rows


def file_inventory(out, references) -> dict:
    """Write the dependency inventory of the saved file `out` beside it.

    `<out folder>/dependencies/<out stem>/MANIFEST.json` and
    `SAVED-FILE-REFERENCES.json` (factory.avatar.candidate_dependencies): each
    external file is bound as an immutable SHARED dependency (path, sha256,
    size), because a stage that saves through this writer owns no
    version-specific texture folder; a file with no external reference gets
    the explicit self-contained form.  Returns a small record for the stage
    report, including the declaration a product files under
    `avatar-projects/<product>/candidate-dependencies/<sha256>.json`.
    Never raises: {"state": "FAILED", "why": ...} leaves the inventory missing.
    """
    import re
    from factory.avatar import candidate_dependencies as CD
    out = Path(out)
    try:
        version = re.sub(r"[^A-Za-z0-9._-]", "_", out.stem)[:64]
        if not version or not version[0].isalnum():
            version = ("v" + version)[:64]
        shared = sorted({r[1] for r in references if not r[2]})
        inv = CD.write_inventory(out, version, out.parent / "dependencies", references, shared=shared)
        return {"state": "WRITTEN", "self_contained": inv["self_contained"], "external_references": len(shared),
                "manifest": inv["manifest"], "saved_file_references": inv["saved_file_references"], "declaration": inv["declaration"]}
    except Exception as exc:  # noqa: BLE001 -- an inventory that cannot be made is MISSING, never assumed empty
        return {"state": "FAILED", "why": "%s: %s" % (type(exc).__name__, str(exc)[:300])}


def sanctioned_save(*args, **kwargs):
    """REMOVED. It protected the save and left the edits unguarded.

    Kept as a raising stub rather than deleted so that anyone who reads
    an old example, an old commit or an old lane report and copies the
    call gets told why instead of getting an ImportError they route
    around.
    """
    raise LeaseError(
        "sanctioned_save() is removed. It acquired the capacity-1 lease "
        "AT SAVE TIME, which leaves every edit before it unprotected -- "
        "and the edits are the part that takes minutes and can collide. "
        "The invariant is that the WHOLE transaction is lease-protected: "
        "use `with BlendWriter(repo_root, stage=...) as writer:` around "
        "the source load, the mutations and the save.")
