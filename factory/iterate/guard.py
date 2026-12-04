"""Fast-loop outputs can never be promoted, certified, built, published or human-tested.

`assert_certifiable(x)` is the single refusal point. It refuses:
  * any path under builds/_dev (after normalisation and symlink resolution);
  * any path whose directory, or any ancestor directory, contains FAST_LOOP.json;
  * any receipt / report (dict, or a .json file) that says fast_loop true,
    certifiable false, or status FAST_LOOP_NOT_CERTIFIABLE (nested too);
  * any REGION_ONLY / focused eye-author packet WHEREVER IT LIVES: the marker travels with the bytes
    (GLB asset.extras.region_packet, sidecar region-packet.json, result_kind FOCUSED_DIAGNOSTIC_*), so a copy
    outside builds/_dev is still refused (factory.qa.packet_guard).

`assert_inputs_certifiable(obj)` walks a manifest/job structure and applies the
same refusal to every string that names a path.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from factory.iterate import FAST_MARKER, FAST_STATUS
from factory.qa import packet_guard as PG


class FastLoopRefused(Exception):
    """A FAST_LOOP_NOT_CERTIFIABLE artefact was offered where a certifiable one is required."""


def _region_only(target, what: str) -> None:
    """A REGION_ONLY packet is refused as a FastLoopRefused too, so every existing caller's handler already covers it."""
    try:
        PG.assert_not_region_only(target, what=what)
    except PG.RegionOnlyRefused as exc:
        raise FastLoopRefused(str(exc)) from exc


def _norm_parts(p: str) -> list[str]:
    return [x for x in os.path.normpath(str(p).replace("\\", "/")).replace("\\", "/").lower().split("/") if x]


def _under_dev(p: str) -> bool:
    parts = _norm_parts(p)
    return any(parts[i] == "builds" and parts[i + 1] == "_dev" for i in range(len(parts) - 1))


def receipt_is_fast(obj) -> str | None:
    """Reason string when a receipt-like structure is marked fast-loop, else None."""
    if isinstance(obj, dict):
        if obj.get("fast_loop") is True:
            return "fast_loop is true"
        if obj.get("certifiable") is False:
            return "certifiable is false"
        if obj.get("status") == FAST_STATUS or obj.get("result") == FAST_STATUS:
            return f"status is {FAST_STATUS}"
        for v in obj.values():
            r = receipt_is_fast(v)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = receipt_is_fast(v)
            if r:
                return r
    return None


def _marker_above(path: Path) -> Path | None:
    d = path if path.is_dir() else path.parent
    for cur in (d, *d.parents):
        m = cur / FAST_MARKER
        if m.is_file():
            return m
    return None


def assert_certifiable(target, *, what: str = "artefact") -> None:
    """Raise FastLoopRefused unless `target` (path or receipt dict) is free of any fast-loop marking."""
    if isinstance(target, dict):
        _region_only(target, what)
        why = receipt_is_fast(target)
        if why:
            raise FastLoopRefused(f"{what}: receipt marks a fast-loop output ({why}); {FAST_STATUS}")
        return
    raw = str(target)
    _region_only(raw, what)
    cands = [raw]
    p = Path(raw)
    try:
        if p.exists():
            cands.append(str(p.resolve()))
    except OSError:
        pass
    for c in cands:
        if _under_dev(c):
            raise FastLoopRefused(f"{what}: {raw} is under builds/_dev; {FAST_STATUS}")
    if p.exists():
        m = _marker_above(p.resolve())
        if m:
            raise FastLoopRefused(f"{what}: {raw} lies under {m}; {FAST_STATUS}")
        if p.is_file() and p.suffix.lower() == ".json" and p.stat().st_size < 8_000_000:
            try:
                doc = json.loads(p.read_text("utf-8"))
            except Exception:
                doc = None
            why = receipt_is_fast(doc)
            if why:
                raise FastLoopRefused(f"{what}: {raw} is a fast-loop receipt ({why}); {FAST_STATUS}")


def assert_inputs_certifiable(obj, *, what: str = "input", _depth: int = 0) -> None:
    """Apply assert_certifiable to every path-looking string in a manifest/job structure."""
    if _depth > 12:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_inputs_certifiable(v, what=f"{what}.{k}", _depth=_depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_inputs_certifiable(v, what=f"{what}[{i}]", _depth=_depth + 1)
    elif isinstance(obj, str) and ("/" in obj or "\\" in obj) and len(obj) < 1024:
        assert_certifiable(obj, what=what)


def assert_manifest_certifiable(manifest: dict, *, what: str = "manifest") -> None:
    """The manifest's own location and every source asset it binds."""
    assert_inputs_certifiable(manifest.get("source_assets") or {}, what=f"{what}.source_assets")
    if isinstance(manifest.get("_path"), str):
        assert_certifiable(manifest["_path"], what=f"{what}._path")
