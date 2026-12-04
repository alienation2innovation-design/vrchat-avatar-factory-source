"""WRITE ONCE: build a file under a temporary name of its own, then put it at its destination WITHOUT ever replacing anything there (review of b7ac9fa9, R2).

    with staged(dest) as tmp:        # tmp: a new, exclusively created file beside dest, owned by this call
        ... write the complete content to tmp ...
    # leaving the block publishes tmp as dest, or raises DestinationExists and leaves dest exactly as it is

Why not "check, then os.replace": a destination that appears after the check is overwritten.  Here the publication itself is the test: the destination is created by
a hard link to the finished temporary file (os.link), which the file system refuses, atomically, when anything already has that name; where links are not available
the content is copied into a file opened for exclusive creation ('xb'), which is refused the same way.  The destination therefore either is the complete new file or
is whatever was there before, byte for byte.

The temporary file comes from tempfile.mkstemp (exclusive creation, unique name), so two writers never share one and a file another writer left beside the
destination is never opened, replaced or removed.  This module removes only the temporary file it created itself."""
from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


class DestinationExists(FileExistsError):
    """the destination already holds a file (also one that appeared after the caller looked); nothing was replaced"""


def reserve(dest) -> Path:
    """a new empty file beside `dest`, created exclusively under a unique name; the caller owns it"""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=dest.name + ".", suffix=".staging", dir=str(dest.parent))
    os.close(fd)
    return Path(name)


def publish(tmp, dest) -> None:
    """make the finished file `tmp` appear as `dest`, never replacing: raises DestinationExists when `dest` exists at that moment.  `tmp` is left for the caller to remove."""
    tmp, dest = Path(tmp), Path(dest)
    try:
        os.link(str(tmp), str(dest))                                     # atomic, and refused by the file system when the name is taken
        return
    except FileExistsError:
        raise DestinationExists("%s exists; it was left unchanged (a file is written once and never replaced)" % dest)
    except OSError:
        pass                                                             # no hard links here (another volume, a file system without them): exclusive copy below
    try:
        out = open(dest, "xb")                                           # exclusive creation: fails when anything has appeared at the destination
    except FileExistsError:
        raise DestinationExists("%s exists; it was left unchanged (a file is written once and never replaced)" % dest)
    try:
        with out:
            with open(tmp, "rb") as src:
                for block in iter(lambda: src.read(1 << 20), b""):
                    out.write(block)
    except Exception:
        try:
            os.unlink(dest)                                              # the incomplete file is this call's own: it created it exclusively a moment ago
        except OSError:
            pass
        raise


@contextmanager
def staged(dest):
    """reserve, let the caller write, publish; this call's temporary file is removed whatever happens, and nothing else is"""
    tmp = reserve(dest)
    try:
        yield tmp
        publish(tmp, dest)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
