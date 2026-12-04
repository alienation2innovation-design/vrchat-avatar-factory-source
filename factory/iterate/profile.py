"""Per-stage profiling record (schema af-stage-profile/1).

    prof = StageProfile("relay", "eye-author", mode="FAST")
    with prof.phase("source_load"): ...
    with prof.phase("gates.global_deformation"): ...
    prof.cache("interface", hit=False, reason="changed: frozen_sha256")
    prof.write(out_dir)            # -> out_dir/profile.json

Phases are plain dotted names; the conventional ones are source_load, geometry,
gates.<name>, render, export, evidence. Repeated phases accumulate. Overhead is
two perf_counter calls and a dict update per phase.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = "af-stage-profile/1"
CONVENTIONAL = ("source_load", "geometry", "render", "export", "evidence")


class StageProfile:
    def __init__(self, product: str, stage: str, mode: str = "UNKNOWN"):
        self.product, self.stage, self.mode = product, stage, mode
        self._t0 = time.perf_counter()
        self._phases: dict[str, dict] = {}
        self._cache: list[dict] = []
        self.notes: dict = {}
        self.total_s: float | None = None

    @contextmanager
    def phase(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            d = time.perf_counter() - t
            p = self._phases.setdefault(name, {"seconds": 0.0, "calls": 0})
            p["seconds"] += d
            p["calls"] += 1

    def cache(self, name: str, *, hit: bool, reason: str | None = None) -> None:
        self._cache.append({"name": name, "hit": bool(hit), "reason": reason})

    def finish(self) -> float:
        self.total_s = time.perf_counter() - self._t0
        return self.total_s

    def to_dict(self) -> dict:
        total = self.total_s if self.total_s is not None else time.perf_counter() - self._t0
        phases = {k: {"seconds": round(v["seconds"], 6), "calls": v["calls"]} for k, v in sorted(self._phases.items())}
        gates = sum(v["seconds"] for k, v in self._phases.items() if k.startswith("gates."))
        top = sum(v["seconds"] for k, v in self._phases.items() if "." not in k or k.startswith("gates."))
        return {"schema": SCHEMA, "product": self.product, "stage": self.stage, "mode": self.mode,
                "total_seconds": round(total, 6), "gates_seconds": round(gates, 6),
                "unattributed_seconds": round(max(0.0, total - top), 6),
                "phases": phases, "cache": self._cache, "notes": self.notes}

    def write(self, out_dir) -> Path:
        self.finish()
        p = Path(out_dir) / "profile.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), "utf-8")
        return p
