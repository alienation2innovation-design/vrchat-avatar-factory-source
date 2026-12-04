# factory/preserve/formats.py
"""Array packages: `<name>.npz` beside a sealed `<name>.json` sidecar.

WHY TWO FILES AND ONE DIGEST. numpy's npz is the only host-and-Blender
container both sides read without a third-party dependency, and it
carries no metadata. The sidecar carries the meta and ONE digest over
(canonical meta without the digest) + (every array's dtype, shape and
raw bytes, in sorted name order). Editing either file breaks the same
digest, so a reader cannot be handed arrays from one run beside meta
from another.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from factory.fidelity import sealed
from factory.preserve.refusals import refuse

PACKAGE_SCHEMA = "af-preserve-array-package/1"


def _array_bytes_digest(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(name.encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(json.dumps(list(a.shape)).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def package_digest(arrays: dict[str, np.ndarray], meta: dict) -> str:
    body = {k: v for k, v in meta.items() if k != sealed.DIGEST_FIELD}
    body["arrays_sha256"] = _array_bytes_digest(arrays)
    return hashlib.sha256(sealed.canonical(body).encode("utf-8")).hexdigest()


def write_package(path: Path, arrays: dict[str, np.ndarray], meta: dict) -> str:
    path = Path(path)
    if not arrays:
        refuse("SNAPSHOT_MISMATCH", "a package with no arrays is not a package",
               path=path.as_posix())
    meta = dict(meta)
    meta["schema"] = PACKAGE_SCHEMA
    meta["arrays"] = {name: {"dtype": str(np.asarray(a).dtype),
                             "shape": list(np.asarray(a).shape)}
                      for name, a in sorted(arrays.items())}
    meta["arrays_sha256"] = _array_bytes_digest(arrays)
    meta.pop(sealed.DIGEST_FIELD, None)
    meta[sealed.DIGEST_FIELD] = hashlib.sha256(
        sealed.canonical(meta).encode("utf-8")).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".npz"), **{k: np.ascontiguousarray(v)
                                          for k, v in arrays.items()})
    path.with_suffix(".json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    return meta[sealed.DIGEST_FIELD]


def read_package(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    path = Path(path)
    npz = path.with_suffix(".npz")
    side = path.with_suffix(".json")
    if not npz.is_file() or not side.is_file():
        refuse("SNAPSHOT_MISMATCH", "package is incomplete",
               npz=npz.is_file(), sidecar=side.is_file(), path=path.as_posix())
    meta = json.loads(side.read_text(encoding="utf-8"))
    if meta.get("schema") != PACKAGE_SCHEMA:
        refuse("SNAPSHOT_MISMATCH", f"sidecar schema is {meta.get('schema')!r}",
               path=path.as_posix())
    with np.load(npz) as loaded:
        arrays = {name: loaded[name] for name in loaded.files}
    claimed = meta.get(sealed.DIGEST_FIELD)
    body = {k: v for k, v in meta.items() if k != sealed.DIGEST_FIELD}
    if body.get("arrays_sha256") != _array_bytes_digest(arrays):
        refuse("SNAPSHOT_MISMATCH", "array bytes do not match the sidecar",
               path=path.as_posix())
    recomputed = hashlib.sha256(sealed.canonical(body).encode("utf-8")).hexdigest()
    if recomputed != claimed:
        refuse("SNAPSHOT_MISMATCH", "sidecar meta does not match its digest",
               path=path.as_posix(), claimed=claimed, recomputed=recomputed)
    return arrays, meta
