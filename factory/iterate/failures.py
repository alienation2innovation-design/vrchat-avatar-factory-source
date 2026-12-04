"""Failure routing: records -> minimal fixture -> tight failure view -> required regression.

An adapter implements `extract_failures(report) -> list[FailureRecord]`
(`FailureExtractor` Protocol). When a FULL run fails, `route_failure` writes a
fixture, renders the failure view, and records in iterate-state.json that a
FOCUSED REGRESSION is required and not yet passed. `check_full_allowed` then
REFUSES any --full-certification run until `factory.iterate.regress` records the
regression as passed. Two consecutive failures with the same signature trip the
circuit breaker (see `record_full_failure`).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

STATE_SCHEMA = "af-iterate-state/1"


class FullRunRefused(Exception):
    """A --full-certification run was requested while a required regression or diagnosis is outstanding."""


@dataclass
class FailureRecord:
    category: str                       # e.g. "triangle_collapse", "triangle_inversion"
    ids: list = field(default_factory=list)       # failing triangle / sample ids
    side: str | None = None
    region: str | None = None           # mesh group / parent surface
    frame: str | None = None            # first failing frame / pose
    details: dict = field(default_factory=dict)


class FailureExtractor(Protocol):
    def extract_failures(self, report: dict) -> list[FailureRecord]: ...


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def signature(records: list[FailureRecord]) -> str:
    """Hash of category + sorted failing ids + sorted regions, over all records (order independent)."""
    rows = sorted([r.category, sorted(str(i) for i in r.ids), sorted({str(r.region), str(r.side)})] for r in records)
    return _sha_bytes(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ------------------------------------------------------------------ state file

def state_path(repo_root, product: str, stage: str) -> Path:
    return Path(repo_root) / "builds" / "_dev" / product / stage / "iterate-state.json"


def _blank() -> dict:
    return {"schema": STATE_SCHEMA,
            "regression": {"required": False, "passed": False, "fixture_dir": None, "fixture_sha256": None,
                           "test_path": None, "test_sha256": None, "signature": None, "recorded_utc": None, "evidence": None},
            "breaker": {"signature": None, "consecutive": 0, "tripped": False, "test_sha256_at_failure": None,
                        "test_sha256_at_trip": None, "diagnosis": None},
            "history": []}


def load_state(path) -> dict:
    p = Path(path)
    if not p.is_file():
        return _blank()
    try:
        st = json.loads(p.read_text("utf-8"))
        if st.get("schema") != STATE_SCHEMA:
            raise ValueError("schema")
        return st
    except Exception:
        # an unreadable state must not silently re-open the gate
        st = _blank()
        st["regression"].update(required=True, passed=False)
        st["breaker"]["tripped"] = True
        st["history"].append({"at": _now(), "event": "STATE_UNREADABLE_FAIL_CLOSED"})
        return st


def save_state(path, st: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(st, indent=2, sort_keys=True), "utf-8")
    os.replace(tmp, p)


def record_full_failure(path, records: list[FailureRecord], *, fixture_dir=None, test_path=None) -> dict:
    """A FULL run failed: require a focused regression; count same-signature repeats; maybe trip the breaker."""
    st = load_state(path)
    sig = signature(records)
    test_sha = sha256_file(test_path) if test_path and Path(test_path).is_file() else None
    b = st["breaker"]
    if b["signature"] == sig:
        b["consecutive"] += 1
    else:
        b.update(signature=sig, consecutive=1, tripped=False, diagnosis=None, test_sha256_at_trip=None)
    b["test_sha256_at_failure"] = test_sha
    if b["consecutive"] >= 2 and not b["tripped"]:
        b["tripped"] = True
        b["test_sha256_at_trip"] = test_sha
    st["regression"].update(required=True, passed=False, signature=sig, recorded_utc=_now(),
                            fixture_dir=str(fixture_dir) if fixture_dir else None,
                            fixture_sha256=sha256_file(Path(fixture_dir) / "fixture.json") if fixture_dir and (Path(fixture_dir) / "fixture.json").is_file() else None,
                            test_path=str(test_path) if test_path else None, test_sha256=None, evidence=None)
    st["history"].append({"at": _now(), "event": "FULL_FAILED", "signature": sig, "consecutive": b["consecutive"],
                          "tripped": b["tripped"], "categories": sorted({r.category for r in records})})
    save_state(path, st)
    return st


def record_diagnosis(path, diagnosis_file) -> dict:
    """A local diagnosis record (a file the operator wrote) is bound by hash."""
    d = Path(diagnosis_file)
    if not d.is_file() or d.stat().st_size < 40:
        raise FullRunRefused("a diagnosis record must be an existing, non-trivial file")
    st = load_state(path)
    st["breaker"]["diagnosis"] = {"path": str(d), "sha256": sha256_file(d), "recorded_utc": _now()}
    st["history"].append({"at": _now(), "event": "DIAGNOSIS_RECORDED", "sha256": st["breaker"]["diagnosis"]["sha256"]})
    save_state(path, st)
    return st


def record_regression(path, *, passed: bool, test_path, fixture_dir, evidence: dict | None = None) -> dict:
    """Record the outcome of the focused regression (called by factory.iterate.regress only)."""
    st = load_state(path)
    test_sha = sha256_file(test_path)
    fx = Path(fixture_dir) / "fixture.json"
    r, b = st["regression"], st["breaker"]
    r.update(passed=bool(passed), test_path=str(test_path), test_sha256=test_sha, fixture_dir=str(fixture_dir),
             fixture_sha256=sha256_file(fx) if fx.is_file() else None, recorded_utc=_now(), evidence=evidence)
    note = None
    if passed:
        changed = test_sha != b["test_sha256_at_failure"]
        if b["tripped"]:
            if not b["diagnosis"]:
                note = "regression passed but the circuit breaker stays tripped: no diagnosis record"
            elif not changed:
                note = "regression passed but the circuit breaker stays tripped: the regression test is unchanged since the failure"
            else:
                b.update(consecutive=0, tripped=False)
        elif changed:
            b["consecutive"] = 0           # a new/changed passing regression resets the counter
        if note:
            r["passed"] = False
            r["evidence"] = dict(evidence or {}, breaker_note=note)
        else:
            r["required"] = False
    st["history"].append({"at": _now(), "event": "REGRESSION_PASSED" if passed and not note else "REGRESSION_NOT_ACCEPTED",
                          "test_sha256": test_sha, "note": note})
    save_state(path, st)
    return st


def check_full_allowed(path) -> None:
    """Raise FullRunRefused unless a complete run may start now."""
    st = load_state(path)
    r, b = st["regression"], st["breaker"]
    if b["tripped"]:
        raise FullRunRefused(
            f"CIRCUIT BREAKER: {b['consecutive']} consecutive full failures with the SAME signature {str(b['signature'])[:16]}; "
            "parameter searching must stop. Record a diagnosis (python -m factory.iterate.regress diagnose ...), "
            "change the regression test, and pass it (python -m factory.iterate.regress run ...) before any further complete run.")
    if r["required"] and not r["passed"]:
        raise FullRunRefused(
            "a FOCUSED REGRESSION is required and has not passed (last failure signature "
            f"{str(r['signature'])[:16]}); run: python -m factory.iterate.regress run --state {path}")


def record_full_pass(path) -> dict:
    st = load_state(path)
    st["regression"].update(required=False, passed=False)
    st["breaker"].update(signature=None, consecutive=0, tripped=False, diagnosis=None)
    st["history"].append({"at": _now(), "event": "FULL_PASSED"})
    save_state(path, st)
    return st


# ------------------------------------------------------------------ fixture + view

def write_fixture(out_dir, records: list[FailureRecord], arrays: dict | None = None, meta: dict | None = None) -> Path:
    """fixture.json (records + meta) and fixture.npz (minimal geometry) under `out_dir`."""
    import numpy as np
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    doc = {"schema": "af-iterate-fixture/1", "signature": signature(records), "meta": meta or {},
           "records": [asdict(r) for r in records]}
    (out / "fixture.json").write_text(json.dumps(doc, indent=2, sort_keys=True, default=str), "utf-8")
    if arrays:
        np.savez_compressed(out / "fixture.npz", **arrays)
    return out / "fixture.json"


PYTEST_STUB = '''"""Focused regression generated by factory.iterate.failures.write_pytest_stub.

Runs the fixture check on the failure neighbourhood only (seconds, no candidate
build). Point it at a newer fast/full output with AF_FIXTURE_SUBJECT=<path>.
Copy this file next to your tests to keep it as a permanent regression.
"""
import os
import sys
from pathlib import Path

REPO = r"{repo}"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from factory.iterate import deform  # noqa: E402

FIXTURE = Path(r"{fixture}")


def test_focused_regression_{ident}():
    problems = deform.check_fixture(FIXTURE, subject=os.environ.get("AF_FIXTURE_SUBJECT") or None)
    assert not problems, "focused regression FAILS:\\n  " + "\\n  ".join(problems)
'''


def write_pytest_stub(fixture_dir, repo_root, *, ident: str = "fixture") -> Path:
    fixture_dir = Path(fixture_dir)
    p = fixture_dir / "test_fixture_regression.py"
    safe = "".join(c if c.isalnum() else "_" for c in ident)
    p.write_text(PYTEST_STUB.format(repo=str(Path(repo_root).resolve()), fixture=str(fixture_dir.resolve()), ident=safe), "utf-8")
    return p


def render_failure_view(path, neutral_xyz, failing_xyz, tris, failing_mask, *, title: str = "", size=(900, 520),
                        focus_margin: float = 1.6, labels=("neutral", "failing frame"), focus_mask=None) -> Path:
    """Clay + wireframe render of a triangle set in 3D: neutral vs failing frame side by side.

    Pure PIL orthographic painter's-algorithm renderer, generic for any triangle set.
    Failing triangles are red, the rest grey; both panels share one camera and scale.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    N = np.asarray(neutral_xyz, float)
    F = np.asarray(failing_xyz, float)
    T = np.asarray(tris, int)
    bad = np.asarray(failing_mask, bool)
    q0 = N[T]
    nrm = np.cross(q0[:, 1] - q0[:, 0], q0[:, 2] - q0[:, 0])
    w = nrm[bad if focus_mask is None else np.asarray(focus_mask, bool)].sum(0) if bad.any() else nrm.sum(0)
    w = w / (np.linalg.norm(w) or 1.0)
    up = np.array([0.0, 1.0, 0.0]) if abs(w[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ex = np.cross(up, w)
    ex /= np.linalg.norm(ex)
    ey = np.cross(w, ex)
    R = np.stack([ex, ey, w])
    fm = bad if focus_mask is None else np.asarray(focus_mask, bool)
    focus = np.concatenate([N[T[fm]].reshape(-1, 3), F[T[fm]].reshape(-1, 3)]) if fm.any() else N[T].reshape(-1, 3)
    c = focus.mean(0)
    pr = (focus - c) @ R.T
    half = max(np.ptp(pr[:, 0]), np.ptp(pr[:, 1]), 1e-6) / 2 * focus_margin
    W, H = size
    pw = W // 2
    img = Image.new("RGB", (W, H), (24, 26, 30))
    d = ImageDraw.Draw(img)
    scale = min(pw, H - 40) / (2 * half)
    light = np.array([0.3, 0.5, 0.8])
    light /= np.linalg.norm(light)
    for panel, (P, lab) in enumerate(((N, labels[0]), (F, labels[1]))):
        loc = (P[T] - c) @ R.T
        order = np.argsort(loc[:, :, 2].mean(1))          # far (small z along w toward viewer) first
        for ti in order:
            xy = [((loc[ti, k, 0] * scale) + panel * pw + pw / 2, H / 2 + 14 - loc[ti, k, 1] * scale) for k in range(3)]
            if not any(0 <= x < W and 0 <= y < H for x, y in xy):
                continue
            n = np.cross(P[T[ti, 1]] - P[T[ti, 0]], P[T[ti, 2]] - P[T[ti, 0]])
            ln = np.linalg.norm(n)
            shade = 0.45 + 0.4 * abs(float(n @ light) / ln) if ln > 0 else 0.3
            if bad[ti]:
                col = (int(255 * shade), int(50 * shade), int(50 * shade))
            else:
                g = int(190 * shade)
                col = (g, g, g + 8)
            d.polygon(xy, fill=col, outline=(20, 20, 24) if not bad[ti] else (255, 230, 80))
        d.text((panel * pw + 8, 6), f"{lab}   {title}", fill=(235, 235, 235))
    d.line([(pw, 0), (pw, H)], fill=(90, 90, 90))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    img.save(p)
    return p


def route_failure(*, repo_root, product: str, stage: str, out_dir, records: list[FailureRecord],
                  arrays: dict | None = None, meta: dict | None = None, stub: bool = True, view: dict | None = None) -> dict:
    """Write fixture (+stub, +optional view), record the required regression. Returns the artefact paths."""
    out = Path(out_dir)
    fx = write_fixture(out, records, arrays, meta)
    test = write_pytest_stub(out, repo_root, ident=f"{product}_{stage}") if stub else None
    view_path = None
    if view:
        view_path = render_failure_view(out / "failure-view.png", **view)
    st = record_full_failure(state_path(repo_root, product, stage), records, fixture_dir=out, test_path=test)
    return {"fixture": str(fx), "test": str(test) if test else None, "view": str(view_path) if view_path else None,
            "signature": signature(records), "state": st}
