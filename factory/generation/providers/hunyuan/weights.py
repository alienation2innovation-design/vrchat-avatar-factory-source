"""`MODELS.lock.json` -- the repository's only record of model weights.

Weights never enter git. They live outside the tree, and what the
repository carries instead is this lock: per-file SHA-256, source URL,
byte size, and the licence key.

The lock is deliberately provider-neutral in shape. It sits at the
repository root because it is the whole factory's record of every model
it has ever loaded, not this provider's private file; a future entry for
a different model adds a key and changes nothing else.

Digests are verified AT LOAD, not only at download. This is the point of
the module and it is not paranoia: a silently corrupted multi-gigabyte
safetensors file does not raise, it produces garbage geometry, and
garbage geometry is indistinguishable from a bad seed until someone has
wasted a day on it.

Every error path reports ALL violations at once, in the
`factory/validate.py` idiom.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

LOCK_VERSION = "afgen-models-lock-0.1.0"

#: Root-relative name of the lock. Absolute path via `default_lock_path`.
LOCK_FILENAME = "MODELS.lock.json"

_REQUIRED_MODEL_FIELDS = (
    "model_key", "source", "revision", "licence_key", "install_subdir",
    "files",
)
_REQUIRED_FILE_FIELDS = ("sha256", "bytes", "url")

_SHA256_LEN = 64


class LockError(RuntimeError):
    """The lock is malformed, or the weights on disk contradict it."""

    def __init__(self, violations):
        self.violations = list(violations)
        super().__init__("; ".join(self.violations))


def default_lock_path() -> Path:
    """`MODELS.lock.json` at the repository root.

    Resolved by walking up from this file rather than from the process
    cwd, so a test that runs from anywhere still finds the real lock.
    """
    here = Path(__file__).resolve()
    # factory/generation/providers/hunyuan/weights.py -> repo root
    return here.parents[4] / LOCK_FILENAME


def file_sha256(path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _structure_violations(lock) -> list[str]:
    bad = []
    if not isinstance(lock, dict):
        return [f"lock is {type(lock).__name__}, not an object"]
    version = lock.get("lock_version")
    if version != LOCK_VERSION:
        bad.append(
            f"lock_version is {version!r}, expected {LOCK_VERSION!r}")
    models = lock.get("models")
    if not isinstance(models, dict) or not models:
        bad.append("lock declares no models")
        return bad
    for key in sorted(models):
        entry = models[key]
        if not isinstance(entry, dict):
            bad.append(f"model {key!r} is not an object")
            continue
        for field in _REQUIRED_MODEL_FIELDS:
            if field not in entry:
                bad.append(f"model {key!r} is missing {field!r}")
        if entry.get("model_key") not in (None, key):
            bad.append(
                f"model {key!r} carries model_key "
                f"{entry.get('model_key')!r}; the key and the field must "
                f"agree or one of them is a lie")
        files = entry.get("files")
        if not isinstance(files, dict) or not files:
            bad.append(f"model {key!r} declares no files")
            continue
        for name in sorted(files):
            record = files[name]
            if not isinstance(record, dict):
                bad.append(f"model {key!r} file {name!r} is not an object")
                continue
            for field in _REQUIRED_FILE_FIELDS:
                if field not in record:
                    bad.append(
                        f"model {key!r} file {name!r} is missing {field!r}")
            sha = record.get("sha256")
            if not isinstance(sha, str) or len(sha) != _SHA256_LEN \
                    or any(c not in "0123456789abcdef" for c in sha):
                bad.append(
                    f"model {key!r} file {name!r} has sha256 {sha!r}, "
                    f"which is not a lowercase hex SHA-256")
            size = record.get("bytes")
            if not isinstance(size, int) or isinstance(size, bool) \
                    or size < 0:
                bad.append(
                    f"model {key!r} file {name!r} has bytes {size!r}, "
                    f"which is not a non-negative integer")
    return bad


def load_lock(path=None) -> dict:
    """Read and structurally validate the lock. All errors at once."""
    path = Path(path) if path is not None else default_lock_path()
    if not path.exists():
        raise LockError([f"{path} does not exist"])
    try:
        lock = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise LockError([f"{path} is not valid JSON: {exc}"]) from exc
    bad = _structure_violations(lock)
    if bad:
        raise LockError(bad)
    return lock


def dump_lock(lock: dict) -> str:
    """The canonical on-disk form. Sorted, 2-space, trailing newline, LF."""
    bad = _structure_violations(lock)
    if bad:
        raise LockError(bad)
    return json.dumps(lock, indent=2, sort_keys=True,
                      ensure_ascii=False) + "\n"


def write_lock(path, lock: dict) -> None:
    Path(path).write_text(dump_lock(lock), encoding="utf-8", newline="\n")


def model_entry(lock: dict, key: str) -> dict:
    models = lock.get("models", {})
    if key not in models:
        raise LockError(
            [f"model {key!r} is not in the lock; "
             f"known: {sorted(models) or 'none'}"])
    return models[key]


def install_root(lock: dict, key: str, models_root) -> Path:
    return Path(models_root) / model_entry(lock, key)["install_subdir"]


def verify_model(lock: dict, key: str, root, *,
                 files=None) -> list[str]:
    """Check the weights on disk against the lock. Returns ALL violations.

    `files` restricts the check to a subset -- the shape path never
    loads the texture weights, and hashing gigabytes we will not read is
    a slow way to prove nothing.

    A returned list is the finding; this function does not raise, so a
    caller can REFUSE with reasons rather than fail with a traceback.
    """
    entry = model_entry(lock, key)
    root = Path(root)
    declared = entry["files"]
    names = sorted(declared) if files is None else sorted(files)
    bad = []
    for name in names:
        record = declared.get(name)
        if record is None:
            bad.append(f"{key}: {name!r} was requested but is not in the lock")
            continue
        path = root / name
        if not path.exists():
            bad.append(f"{key}: {name!r} is missing at {path}")
            continue
        size = path.stat().st_size
        if size != record["bytes"]:
            bad.append(
                f"{key}: {name!r} is {size} bytes, lock says "
                f"{record['bytes']}")
            continue
        actual = file_sha256(path)
        if actual != record["sha256"]:
            bad.append(
                f"{key}: {name!r} hashes {actual}, lock says "
                f"{record['sha256']} -- the file on disk is not the file "
                f"that was locked")
    return bad


def weights_digests(lock: dict, key: str, *, files=None) -> dict:
    """The per-file digests a candidate carries so it can name its model.

    Impossible to backfill once the weights directory has moved on, so a
    candidate records it at generation time or never.
    """
    entry = model_entry(lock, key)
    declared = entry["files"]
    names = sorted(declared) if files is None else sorted(files)
    return {name: declared[name]["sha256"] for name in names
            if name in declared}
