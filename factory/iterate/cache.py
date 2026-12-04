"""Content-addressed cache. Keys are hashes of exact dependency hashes, NEVER time.

    c = Cache(repo_root)
    deps = {"source_sha256": ..., "frozen_sha256": ..., "code": module_hashes(mod), "tool": "numpy 2.2"}
    value, info = c.get("interface", "eye.left.opening", deps)    # info.hit / info.reason
    if not info.hit: value = build(); c.put("interface", "eye.left.opening", deps, value)

`slot` names WHAT is cached ("eye.left.opening"); the previous dependency set of
a slot is remembered only so a miss can say WHICH dependency changed. Storage is
a pickle (or npz for dict-of-arrays) under builds/_cache/iterate/<namespace>/;
writes are atomic; every read re-hashes the payload and treats a mismatch as a
miss (and deletes the entry). The cache is local and trusted-by-hash only: never
point it at a directory another party can write.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

CACHE_DIR = Path("builds") / "_cache" / "iterate"
_TIMEY = re.compile(r"(^|_)(mtime|ctime|atime|timestamp|time|utc|created|modified|now|date)(_|$)", re.I)


class CacheKeyError(ValueError):
    pass


@dataclass
class CacheInfo:
    hit: bool
    reason: str | None
    key: str


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def module_hashes(*modules) -> dict:
    """sha256 of each module's source file, keyed by module name (code dependency binding)."""
    return {m.__name__: sha256_file(m.__file__) for m in modules}


def _check(obj, path="deps"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise CacheKeyError(f"{path}: non-string key {k!r}")
            if _TIMEY.search(k):
                raise CacheKeyError(f"{path}.{k}: a time-valued dependency is not a content address")
            _check(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check(v, f"{path}[{i}]")
    elif not isinstance(obj, (str, int, bool, float, type(None))):
        raise CacheKeyError(f"{path}: unsupported dependency type {type(obj).__name__}")


def canonical(deps: dict) -> str:
    _check(deps)
    return json.dumps(deps, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def key_for(deps: dict) -> str:
    return hashlib.sha256(canonical(deps).encode("ascii")).hexdigest()


def flatten(obj, prefix="") -> dict:
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}."))
    else:
        out[prefix[:-1]] = obj
    return out


def diff_deps(old: dict, new: dict) -> list[str]:
    a, b = flatten(old), flatten(new)
    return sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Cache:
    def __init__(self, repo_root, root=None):
        self.root = Path(root) if root else Path(repo_root) / CACHE_DIR

    def _ns(self, namespace) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", namespace):
            raise CacheKeyError(f"bad namespace {namespace!r}")
        return self.root / namespace

    def _slotfile(self, namespace, slot) -> Path:
        return self._ns(namespace) / "_slots" / (hashlib.sha256(slot.encode()).hexdigest()[:24] + ".json")

    @staticmethod
    def _encode(value) -> tuple[bytes, str]:
        if isinstance(value, dict) and value and all(hasattr(v, "dtype") and hasattr(v, "shape") for v in value.values()):
            import numpy as np
            buf = io.BytesIO()
            np.savez(buf, **value)
            return buf.getvalue(), "npz"
        return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL), "pickle"

    @staticmethod
    def _decode(data: bytes, kind: str):
        if kind == "npz":
            import numpy as np
            z = np.load(io.BytesIO(data))
            return {k: z[k] for k in z.files}
        return pickle.loads(data)

    def _paths(self, namespace, key):
        d = self._ns(namespace)
        return d / f"{key}.meta.json", d / f"{key}.bin"

    def get(self, namespace: str, slot: str, deps: dict):
        """-> (value or None, CacheInfo). A miss always carries a reason."""
        key = key_for(deps)
        meta_p, bin_p = self._paths(namespace, key)
        if meta_p.is_file() and bin_p.is_file():
            try:
                meta = json.loads(meta_p.read_text("utf-8"))
                data = bin_p.read_bytes()
                if hashlib.sha256(data).hexdigest() != meta["payload_sha256"]:
                    raise ValueError("payload hash mismatch")
                return self._decode(data, meta["kind"]), CacheInfo(True, None, key)
            except Exception as exc:     # corruption is a miss, never a crash or a stale hit
                for p in (meta_p, bin_p):
                    try:
                        p.unlink()
                    except OSError:
                        pass
                return None, CacheInfo(False, f"corrupt entry discarded: {exc}", key)
        prev = self._slotfile(namespace, slot)
        if prev.is_file():
            try:
                old = json.loads(prev.read_text("utf-8"))["deps"]
                changed = diff_deps(old, deps)
                reason = "changed: " + ", ".join(changed) if changed else "entry missing (previous deps identical)"
            except Exception:
                reason = "slot record unreadable"
        else:
            reason = "no previous entry for this slot"
        return None, CacheInfo(False, reason, key)

    def put(self, namespace: str, slot: str, deps: dict, value) -> CacheInfo:
        key = key_for(deps)
        data, kind = self._encode(value)
        meta_p, bin_p = self._paths(namespace, key)
        _atomic_write(bin_p, data)
        _atomic_write(meta_p, json.dumps({"key": key, "kind": kind, "payload_sha256": hashlib.sha256(data).hexdigest(),
                                          "slot": slot, "deps": json.loads(canonical(deps))}, sort_keys=True).encode())
        _atomic_write(self._slotfile(namespace, slot),
                      json.dumps({"deps": json.loads(canonical(deps)), "key": key}, sort_keys=True).encode())
        return CacheInfo(False, None, key)

    def invalidate(self, namespace: str, slot: str | None = None, deps: dict | None = None) -> int:
        """Drop one entry (deps), one slot's last entry, or a whole namespace. Returns files removed."""
        n = 0
        if deps is not None:
            for p in self._paths(namespace, key_for(deps)):
                if p.is_file():
                    p.unlink()
                    n += 1
        elif slot is not None:
            sf = self._slotfile(namespace, slot)
            if sf.is_file():
                key = json.loads(sf.read_text("utf-8")).get("key")
                for p in self._paths(namespace, key):
                    if p.is_file():
                        p.unlink()
                        n += 1
                sf.unlink()
                n += 1
        else:
            import shutil
            d = self._ns(namespace)
            if d.is_dir():
                n = sum(1 for p in d.rglob("*") if p.is_file())
                shutil.rmtree(d)
        return n

    def get_or_build(self, namespace, slot, deps, builder, prof=None, name=None):
        value, info = self.get(namespace, slot, deps)
        if prof is not None:
            prof.cache(name or f"{namespace}:{slot}", hit=info.hit, reason=info.reason)
        if info.hit:
            return value, info
        value = builder()
        self.put(namespace, slot, deps, value)
        return value, info
