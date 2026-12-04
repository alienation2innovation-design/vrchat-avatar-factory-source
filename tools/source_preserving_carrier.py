"""SOURCE-PRESERVING WHOLE-AVATAR CARRIER (shared capability, UNREGISTERED pending Codex review).  Host only: numpy + scipy + numba; no Blender, no Unity, no spending, no publishing.

    python -m tools.source_preserving_carrier derive --product P --source S.glb --sha256 H --work-dir D
    python -m tools.source_preserving_carrier build  --product P --source S.glb --sha256 H --work-dir D --out-dir O [--dry-run]
    python -m tools.source_preserving_carrier verify --product P --source S.glb --sha256 H --work-dir D --candidate C.glb --out R.json

Recipe: contracts/recipes/source-preserving-carrier.json.  The method is generic; EVERY PARAMETER IS MEASURED FROM THE AVATAR'S OWN APPROVED SOURCE BEFORE THE CANDIDATE BUILD (``derive``) and bound to that product's work directory.
No coordinate, region boundary or setting from Relay (or any other avatar) is read here.

  1. whole-avatar source baseline (UV-island partition, detector baseline on the source itself);
  2. protection measured from the source: UV seams / hard edges, mesh boundaries, visible colour borders, small islands, geometric creases (policy angle below), plus MEASURED DETAIL pins: a trial decimation is checked against
     the source and every face the whole-avatar detectors cannot explain pins the source vertices within a feature radius of that face, for at most MEASURE_ROUNDS rounds, all before the candidate is built;
  3. a manifold-preserving half-edge collapse (factory.carrier.qem) on each connected surface: nothing is merged across materials, UV islands, components, thin-sheet sides, garment boundaries, cuffs, hems, openings or accessories;
     every surviving vertex is an exact source vertex with its own UV, normal and material; exact source triangles are retained wherever a safe simplification cannot be shown;
  4. the MANDATORY WHOLE-AVATAR PREFLIGHT runs on the arrays before any GLB is written, and ``verify`` re-runs it on the written file.  Thresholds are the declared factory thresholds (factory.qa.face_preflight, face_appearance,
     factory.carrier.source_geometry.SHADE_DEG) and are never changed after seeing a result.

The triangle budget is DIAGNOSTIC and secondary to visible correctness: exceeding it is a warning; a carrier with as many triangles as the source is refused (nothing was simplified)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.qa import face_appearance as APP  # noqa: E402
from factory.qa import face_carrier_bake as CB  # noqa: E402
from factory.qa import face_carrier_defects as D  # noqa: E402
from factory.qa import face_graft_checks as G  # noqa: E402
from factory.qa import face_preflight as PF  # noqa: E402
from factory.carrier import glb_model as GM  # noqa: E402
from factory.carrier import qem as Q  # noqa: E402
from factory.carrier import source_geometry as WB  # noqa: E402   (product-neutral: colour_check, shading_check, island_census, crease_locks, colour_border_locks, source_mesh, islands)

RECIPE_VERSION = "1.2.0"
SUPPORT = {"materials": "SINGLE_MATERIAL_ONLY", "note": "a source with more than one material is REFUSED (SourceSurface.single_material); this tool makes no multi-material claim"}
#: the repo files whose bytes decide what this tool derives, builds and verifies (its direct, repo-local imports).  Their combined hash is the tool's code identity: parameters are consumed only by the code that derived them.
CODE_FILES = ["tools/source_preserving_carrier.py", "factory/carrier/glb_model.py", "factory/carrier/qem.py", "factory/carrier/source_geometry.py", "factory/qa/face_appearance.py",
              "factory/qa/face_carrier_bake.py", "factory/qa/face_carrier_defects.py", "factory/qa/face_graft_checks.py", "factory/qa/face_preflight.py", "tools/relay_fidelity_graft.py", "tools/af/memory_guard.py"]
# POLICY (declared in the recipe; scale-free rules applied to the avatar's own measurements)
EPS_FRACTION_OF_HEIGHT = 0.5 / 1900.0       # quadric bound as a fraction of the avatar's measured height
SMALL_ISLAND_FRACTION = 300.0 / 930176.0    # an island smaller than this fraction of the source faces is kept as exact source triangles (floor SMALL_ISLAND_FLOOR)
SMALL_ISLAND_FLOOR = 100
CREASE_DEG = 15.0
NRM_TOL_DEG = 5.0
UV_TOL_TEXELS = 1.5
MEASURE_ROUNDS = 3
DETAIL_RADIUS_EPS_MULT = 3.0                # measured detail pins reach this many quadric bounds around an unexplained face
BUDGET_FRACTION = 800_000 / 930_176         # diagnostic triangle budget as a fraction of the source faces
ISLAND_AREA_RATIO = (0.97, 1.03)
MATCH_M = 0.003
FALLBACK_GRID = 12                          # barycentric samples per edge of a persistent violating face when finding the source triangles under it
FALLBACK_MAX_FRACTION = 0.001               # declared bound: exact-source retention may hold at most this fraction of the source faces, otherwise the derive refuses
FALLBACK_MAX_GROWTH = 2                     # one-ring growth steps allowed to make a face's footprint connected
FALLBACK_FOOTPRINT_EPS_MULT = 2.0           # footprint match distance, in quadric bounds
CHECKPOINT_SCHEMA = "af-source-carrier-derive-checkpoint/3"
MAX_UNEXPLAINED_KEYS = 4096                 # every unexplained face of a round is retained up to this explicit bound; above it the fallback REFUSES (nothing is silently truncated)
ISLAND_MATCH = 1e-5                         # a candidate corner is a source vertex when position (m) and UV agree within this


@dataclass
class Spec:
    product: str
    source_path: Path
    source_sha256: str
    work_dir: Path
    region_fn: object = None                 # optional callable(centroids)->labels for a per-region report (product-bound; never a gate)
    face_island_path: Path = None
    baseline_path: Path = None
    allow_unenforced_semantic_boundary: bool = False   # no region classifier exists for a generic source: the exact-source fallback then REFUSES unless this is acknowledged (and the record says so)

    def __post_init__(self):
        self.source_path, self.work_dir = Path(self.source_path), Path(self.work_dir)
        self.face_island_path = Path(self.face_island_path) if self.face_island_path else self.work_dir / "source-semantics.face_island.npy"
        self.baseline_path = Path(self.baseline_path) if self.baseline_path else self.work_dir / "source-detector-baseline.npz"


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tool_code_sha256() -> str:
    """The tool's code identity, computed exactly as the trusted-operation registry pins a tool (factory.qa.operation_ledger.code_sha)."""
    from factory.qa import operation_ledger as OL
    return OL.code_sha(REPO, {"code_files": CODE_FILES})


def unexplained_keys(Fw, bad) -> dict:
    """Every unexplained face's key (all of them up to MAX_UNEXPLAINED_KEYS).  Above the bound the keys are NOT stored and ``overflow`` is true: the fallback then refuses; nothing is silently cut."""
    n = int(len(bad))
    if n > MAX_UNEXPLAINED_KEYS:
        return {"unexplained_face_keys": [], "unexplained_faces": n, "unexplained_overflow": True}
    return {"unexplained_face_keys": sorted(face_key(f) for f in Fw[bad]), "unexplained_faces": n, "unexplained_overflow": False}


def load_surface(spec: Spec):
    if sha_file(spec.source_path) != spec.source_sha256:
        raise SystemExit("REFUSED: the source does not match its bound sha256")
    S = CB.SourceSurface.from_glb(spec.source_path)
    S.single_material()                      # refuses a multi-material source explicitly (documented limitation)
    return S


def texture_size(spec: Spec) -> float:
    import io
    from PIL import Image
    return float(Image.open(io.BytesIO(GM.Model.load(spec.source_path).images[0])).size[0])


def measure_parameters(S, spec: Spec) -> dict:
    """The per-avatar parameters, MEASURED from this source (never inherited)."""
    lo, hi = S.P.min(axis=0), S.P.max(axis=0)
    height_mm = float((hi - lo).max() * 1000.0)
    faces = int(len(S.F_oriented))
    return {"product": spec.product, "source_sha256": spec.source_sha256, "recipe_version": RECIPE_VERSION, "faces": faces, "extent_mm": [round(float(v) * 1000.0, 2) for v in (hi - lo)],
            "bbox_lo_m": np.round(lo, 5).tolist(), "bbox_hi_m": np.round(hi, 5).tolist(), "eps_mm": round(height_mm * EPS_FRACTION_OF_HEIGHT, 3),
            "small_island_faces": max(SMALL_ISLAND_FLOOR, int(round(faces * SMALL_ISLAND_FRACTION))), "texture_px": texture_size(spec), "crease_deg": CREASE_DEG, "nrm_tol_deg": NRM_TOL_DEG, "uv_tol_texels": UV_TOL_TEXELS,
            "max_triangles": int(faces * BUDGET_FRACTION), "island_area_ratio": list(ISLAND_AREA_RATIO), "shade_deg": WB.SHADE_DEG, "shade_nb_mm": WB.SHADE_NB_MM, "bad_err": float(APP.BAD_ERR), "detail_pins": 0}


def derive_baseline(S, spec: Spec, log=print) -> dict:
    """Whole-avatar source baseline: UV-island partition and the detectors run on the source itself (flags there are detector noise, not defects)."""
    spec.work_dir.mkdir(parents=True, exist_ok=True)
    isl, _ = WB.islands(S)
    np.save(spec.face_island_path, isl.astype(np.int32))
    F = S.F_oriented
    arr = {"P": S.P[F].reshape(-1, 3), "F": np.arange(len(F) * 3).reshape(-1, 3), "UV": S.UV[F].reshape(-1, 2), "N": S.N[F].reshape(-1, 3), "cuv": S.UV[F], "cn": S.N[F]}
    col = WB.colour_check(S, arr)
    sh = WB.shading_check(S, arr)
    cen = S.P[F].mean(axis=1)
    np.savez_compressed(spec.baseline_path, colour_centres=cen[col["faces"]], shading_centres=cen[sh["faces"]])
    rec = {"schema": "af-source-detector-baseline/1", "product": spec.product, "source_sha256": spec.source_sha256, "faces": int(len(F)), "islands": int(isl.max()) + 1, "foreign_colour_faces": col["count"],
           "shading_normal_faces": sh["count"], "npz_sha256": sha_file(spec.baseline_path), "face_island_sha256": sha_file(spec.face_island_path)}
    log(json.dumps(rec))
    return rec


def base_locks(S, Pw, Fw, cuv, cn, kept, face_island, prm) -> dict:
    nv = len(Pw)
    cnt = np.bincount(face_island)
    small_face = cnt[face_island[kept]] < prm["small_island_faces"]
    small = np.zeros(nv, bool)
    small[Fw[small_face].reshape(-1)] = True
    return {"uv_seam_hard_edge": Q.corner_locks(Fw, cuv, cn, nv), "boundary": Q.boundary_locks(Fw, nv), "colour_border": WB.colour_border_locks(S, Fw, cuv, nv), "small_island": small,
            "crease": WB.crease_locks(Pw, Fw, nv, prm["crease_deg"])}


def decimate(S, spec: Spec, prm: dict, detail: np.ndarray | None, log=print) -> dict:
    t0 = time.time()
    Pw, Fw, cuv, cn, kept, _ = WB.source_mesh(S)
    nv = len(Pw)
    face_island = np.load(spec.face_island_path)
    locks = base_locks(S, Pw, Fw, cuv, cn, kept, face_island, prm)
    locks["measured_detail"] = detail if detail is not None else np.zeros(nv, bool)
    locked = np.zeros(nv, bool)
    for v in locks.values():
        locked |= v
    pins = {k: int(v.sum()) for k, v in locks.items()}
    pins["total"] = int(locked.sum())
    log(f"source {len(Fw)} faces / {nv} welded vertices; pins {pins}")
    out = Q.decimate(Pw, Fw, cuv, cn, locked, target_faces=1, eps_mm=prm["eps_mm"], uv_tol=prm["uv_tol_texels"] / prm["texture_px"], nrm_deg=prm["nrm_tol_deg"])
    log(f"QEM {out['faces_in']} -> {out['faces_out']} faces at {prm['eps_mm']} mm, collapses {out['collapses']}, rejected {out['rejected']}, {time.time() - t0:.0f}s")
    F = out["F"]
    P = Pw[F].reshape(-1, 3)
    arr = {"P": P, "F": np.arange(len(P)).reshape(-1, 3), "UV": out["cuv"].reshape(-1, 2), "N": out["cn"].reshape(-1, 3), "FM": np.zeros(len(F), np.int32), "cuv": out["cuv"], "cn": out["cn"]}
    return {"arr": arr, "Fw": F, "Pw": Pw, "pins": pins, "qem": {k: out[k] for k in ("faces_in", "faces_out", "collapses", "rejected")}}


def detectors(S, spec: Spec, arr) -> dict:
    col, sh = WB.colour_check(S, arr), WB.shading_check(S, arr)
    base = np.load(spec.baseline_path)
    cen = arr["P"][arr["F"]].mean(axis=1)

    def unexplained(flag, key):
        n = int(flag.sum())
        if not n:
            return np.zeros(len(flag), bool)
        out = np.zeros(len(flag), bool)
        if not len(base[key]):
            out[flag] = True
            return out
        d, _ = cKDTree(base[key]).query(cen[flag])
        out[np.nonzero(flag)[0][d > MATCH_M]] = True
        return out
    return {"col": col, "sh": sh, "col_un": unexplained(col["faces"], "colour_centres"), "sh_un": unexplained(sh["faces"], "shading_centres"), "cen": cen}


def expand_detail_pins(tree, centres, face_vertices, radius, nv) -> np.ndarray:
    """Source vertices to pin around the faces the detectors could not explain: the face's own vertices and every source vertex within ``radius`` (a feature radius measured from the quadric bound) of its centre."""
    pins = np.zeros(nv, bool)
    if len(centres):
        for ids in tree.query_ball_point(np.asarray(centres), r=radius):
            pins[ids] = True
        pins[np.asarray(face_vertices).reshape(-1)] = True
    return pins


class SoftStop(Exception):
    """The host memory guard asked this job to checkpoint and exit (tools.af.memory_guard.soft_stop_requested)."""


def _prm_sha(prm: dict) -> str:
    return hashlib.sha256(json.dumps(prm, sort_keys=True, default=float).encode()).hexdigest()


def _checkpoint_path(spec: Spec) -> Path:
    return spec.work_dir / "derive-checkpoint.json"


def _load_checkpoint(spec: Spec, prm: dict, nv: int):
    """The durable measure state, ONLY if it is complete and bound to this source, these parameters, this baseline and the pins file it names; otherwise None (the derive restarts cleanly)."""
    cp = _checkpoint_path(spec)
    if not cp.is_file():
        return None
    try:
        rec = json.loads(cp.read_text("utf-8"))
        pins = spec.work_dir / rec["pins_file"]
        ok = (rec.get("schema") == CHECKPOINT_SCHEMA and rec["source_sha256"] == spec.source_sha256 and rec["parameters_sha256"] == _prm_sha(prm)
              and rec["baseline_npz_sha256"] == sha_file(spec.baseline_path) and rec["face_island_sha256"] == sha_file(spec.face_island_path) and pins.is_file() and sha_file(pins) == rec["pins_sha256"])
        if not ok:
            return None
        ids = np.load(pins)
        if len(ids) and int(ids.max()) >= nv:
            return None
        return rec, ids
    except (OSError, ValueError, KeyError):
        return None


def _save_checkpoint(spec: Spec, prm: dict, next_round: int, detail: np.ndarray, history: list) -> None:
    pins = f"derive-checkpoint-pins-r{next_round}.npy"
    np.save(spec.work_dir / pins, np.nonzero(detail)[0].astype(np.int64))
    rec = {"schema": CHECKPOINT_SCHEMA, "source_sha256": spec.source_sha256, "parameters_sha256": _prm_sha(prm), "baseline_npz_sha256": sha_file(spec.baseline_path),
           "face_island_sha256": sha_file(spec.face_island_path), "next_round": next_round, "history": history, "pins_file": pins, "pins_sha256": sha_file(spec.work_dir / pins)}
    tmp = _checkpoint_path(spec).with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(_checkpoint_path(spec))


class FallbackRefused(Exception):
    """The exact-source fallback refused: ``code`` says why (NOT_PERSISTENT, NO_SOURCE_FOOTPRINT, BOUNDARY_<kind>, PATCH_NOT_CONNECTED, EXCESSIVE_AREA)."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def face_key(vertices) -> tuple:
    return tuple(sorted(int(x) for x in vertices))


def _rows_connected(Fw, rows) -> bool:
    """Do these source faces form ONE patch connected through shared vertices?"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    v = np.unique(Fw[rows].reshape(-1))
    loc = {int(x): i for i, x in enumerate(v)}
    a = np.array([loc[int(x)] for x in Fw[rows][:, 0]])
    b = np.array([loc[int(x)] for x in Fw[rows][:, 1]])
    c = np.array([loc[int(x)] for x in Fw[rows][:, 2]])
    r, cc = np.concatenate([a, b, c]), np.concatenate([b, c, a])
    return connected_components(coo_matrix((np.ones(len(r)), (r, cc)), shape=(len(v), len(v))), directed=False)[0] == 1


def fallback_patch(tri_pos, tri_nrm, footprint_fn, Fw, row_attrs: dict, max_fraction: float = FALLBACK_MAX_FRACTION, grid: int = FALLBACK_GRID, max_growth: int = FALLBACK_MAX_GROWTH) -> dict:
    """Smallest source-connected patch that keeps the source triangles under each persistent violating face.  ``tri_pos`` (k,3,3) are the violating candidate faces, ``footprint_fn(points, normals)`` returns the source row
    (index into ``Fw``) each point lies on, facing the face, -1 for a miss.  ``row_attrs`` is {name: per-row label} for every boundary that must never be crossed (UV island, component, material, semantic layer): a face whose
    footprint spans two labels REFUSES; growth to connect a footprint only adds rows with the SAME labels (expansion stops at the boundary) and a footprint that cannot be connected that way REFUSES; a patch over
    ``max_fraction`` of the source faces REFUSES.  Returns the source vertices to pin (every vertex of every patch triangle, so the triangles and the patch boundary stay exact source)."""
    n = grid
    w = np.array([[(n - i - j) / n, i / n, j / n] for i in range(n + 1) for j in range(n + 1 - i)])
    order = np.argsort(Fw.reshape(-1), kind="stable")
    flat = Fw.reshape(-1)[order]
    starts = np.searchsorted(flat, np.arange(int(Fw.max()) + 2))
    all_rows = []
    groups = 0
    growth = 0
    for k in range(len(tri_pos)):
        pts = w @ tri_pos[k]
        rows = footprint_fn(pts, np.repeat(tri_nrm[k][None], len(pts), axis=0))
        rows = np.unique(rows[rows >= 0])
        if not len(rows):
            raise FallbackRefused("NO_SOURCE_FOOTPRINT", f"no source triangle lies under violating face {k}")
        for name, lab in row_attrs.items():
            if len(np.unique(lab[rows])) > 1:
                raise FallbackRefused(f"BOUNDARY_{name.upper()}", f"the source triangles under violating face {k} span more than one {name}")
        steps = 0
        while not _rows_connected(Fw, rows):
            if steps >= max_growth:
                raise FallbackRefused("PATCH_NOT_CONNECTED", f"the footprint of violating face {k} is not connected within {max_growth} growth steps of the same island/component/material/layer")
            cand = np.unique(np.concatenate([order[starts[x]:starts[x + 1]] // 3 for x in np.unique(Fw[rows].reshape(-1))]))
            keep = np.ones(len(cand), bool)
            for name, lab in row_attrs.items():
                keep &= lab[cand] == lab[rows[0]]
            rows = np.unique(np.concatenate([rows, cand[keep]]))
            steps += 1
        growth = max(growth, steps)
        groups += 1
        all_rows.append(rows)
    rows = np.unique(np.concatenate(all_rows))
    if len(rows) > max_fraction * len(Fw):
        raise FallbackRefused("EXCESSIVE_AREA", f"the patch holds {len(rows)} of {len(Fw)} source faces ({len(rows) / len(Fw):.5f}), above the declared bound {max_fraction}")
    return {"rows": rows, "vertices": np.unique(Fw[rows].reshape(-1)), "violating_faces": groups, "growth_steps": growth,
            "summary": {"patch_faces": int(len(rows)), "patch_vertices": int(len(np.unique(Fw[rows].reshape(-1)))), "fraction_of_source_faces": round(len(rows) / len(Fw), 7), "max_fraction": max_fraction, "growth_steps": growth}}


def exact_source_fallback(final, history, detail, footprint_fn, Fw, row_attrs, trial_fn, max_fraction: float = FALLBACK_MAX_FRACTION, allow_unenforced_semantic_boundary: bool = False) -> dict:
    """Run AFTER the declared measurement rounds converged without reaching zero unexplained faces.  ``final`` = the last round's {'Fw' (n,3) face vertex ids, 'pos' (n,3,3), 'nrm' (n,3), 'bad' (n,) unexplained mask}.
    Persistent = unexplained in the last two rounds.  The patch is pinned and ``trial_fn(detail)`` RESTARTS FROM THE ORIGINAL SOURCE with those pins, returning {'Fw','bad','record'}.  Source retention only keeps source triangles:
    it can never clear a face the detectors still reject, and a still-rejected face that is now source-identical is reported as an INSTRUMENT defect (the derive stays incomplete)."""
    prev = history[-2] if len(history) > 1 else {}
    if history[-1].get("unexplained_overflow") or prev.get("unexplained_overflow"):
        raise FallbackRefused("TOO_MANY_UNEXPLAINED", f"more than {MAX_UNEXPLAINED_KEYS} faces were unexplained in a round; they are not enumerated and source retention is not indicated")
    if "semantic_layer" in row_attrs:
        semantic = "ENFORCED"
    elif allow_unenforced_semantic_boundary:
        semantic = "UNENFORCED_ACKNOWLEDGED"
    else:
        raise FallbackRefused("SEMANTIC_BOUNDARY_UNENFORCEABLE", "no region classifier exists for this source, so the semantic-layer boundary cannot be enforced; the fallback refuses unless the unenforced boundary is explicitly acknowledged")
    persistent = set(map(tuple, history[-1].get("unexplained_face_keys", []))) & set(map(tuple, prev.get("unexplained_face_keys", [])))
    if not persistent:
        raise FallbackRefused("NOT_PERSISTENT", "no unexplained face persisted across the last two measurement rounds, so source retention is not indicated")
    sel = np.array([i for i in np.nonzero(final["bad"])[0] if face_key(final["Fw"][i]) in persistent], int)
    if not len(sel):
        raise FallbackRefused("NOT_PERSISTENT", "the persistent faces are not unexplained in the final trial")
    patch = fallback_patch(final["pos"][sel], final["nrm"][sel], footprint_fn, Fw, row_attrs, max_fraction)
    pinned = detail.copy()
    pinned[patch["vertices"]] = True
    res = trial_fn(pinned)
    source_keys = {face_key(Fw[r]) for r in patch["rows"]}
    left = [face_key(res["Fw"][i]) for i in np.nonzero(res["bad"])[0]]
    instrument = [k for k in left if k in source_keys]
    entry = {**res["record"], "fallback": {**patch["summary"], "persistent_faces": len(persistent), "still_unexplained": len(left), "source_identical_still_unexplained": len(instrument),
                                            "instrument_defect_suspected": bool(instrument), "semantic_boundary": semantic}}
    return {"detail": pinned, "patch": patch, "entry": entry, "instrument_defect_suspected": bool(instrument)}


def _vertex_component(Fw, nv) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    r = np.concatenate([Fw[:, 0], Fw[:, 1], Fw[:, 2]])
    c = np.concatenate([Fw[:, 1], Fw[:, 2], Fw[:, 0]])
    return connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(nv, nv)), directed=False)[1]


def measure_detail_pins(S, spec: Spec, prm: dict, log=print) -> tuple[np.ndarray, list]:
    """Measure, BEFORE the candidate build, where this avatar's fine detail needs exact source triangles: trial decimate, run the whole-avatar detectors, pin the source vertices around every unexplained face (feature radius from the quadric
    bound), repeat up to MEASURE_ROUNDS.  The result is a vertex set derived only from this source.  After every completed round a hash-bound checkpoint is written; a valid one resumes, an invalid one is ignored.  Each round's arrays are
    released before the next, and a memory-guard soft stop is honoured BETWEEN rounds (after the checkpoint)."""
    import gc
    from tools.af import memory_guard as MG
    Pw = WB.source_mesh(S)[0]
    tree = cKDTree(Pw)
    detail = np.zeros(len(Pw), bool)
    history = []
    start = 0
    ck = _load_checkpoint(spec, prm, len(Pw))
    if ck:
        rec, ids = ck
        detail[ids] = True
        history, start = list(rec["history"]), int(rec["next_round"])
        log(json.dumps({"resumed_from_checkpoint": start}))
    for r in range(start, MEASURE_ROUNDS + 1):
        pl = decimate(S, spec, prm, detail, log)
        det = detectors(S, spec, pl["arr"])
        bad = np.nonzero(det["col_un"] | det["sh_un"])[0]
        history.append({"round": r, "triangles": int(len(pl["arr"]["F"])), "unexplained_colour": int(det["col_un"].sum()), "unexplained_shading": int(det["sh_un"].sum()), "detail_pins": int(detail.sum()),
                        **unexplained_keys(pl["Fw"], bad)})
        log(json.dumps(history[-1]))
        if not len(bad):
            break
        if r == MEASURE_ROUNDS:
            # the declared rounds converged without reaching zero: deterministic exact-source fallback (persistent faces only), restarting from the original source
            final = {"Fw": pl["Fw"], "pos": pl["Pw"][pl["Fw"]], "bad": det["col_un"] | det["sh_un"]}
            gn = np.cross(final["pos"][:, 1] - final["pos"][:, 0], final["pos"][:, 2] - final["pos"][:, 0])
            final["nrm"] = gn / np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-30)
            Pw_, Fw_, _, _, kept_, _ = WB.source_mesh(S)
            inv = np.full(len(S.F_oriented), -1, np.int64)
            inv[kept_] = np.arange(len(kept_))
            row_attrs = {"uv_island": np.load(spec.face_island_path)[kept_], "component": _vertex_component(Fw_, len(Pw_))[Fw_[:, 0]], "material": np.asarray(S.face_mat)[kept_]}
            if spec.region_fn is not None:
                row_attrs["semantic_layer"] = np.array(spec.region_fn(Pw_[Fw_].mean(axis=1)), object)
            eps_m = prm["eps_mm"] * 1e-3

            def footprint(points, normals):
                q = S.query(points, normals, max_distance=eps_m * FALLBACK_FOOTPRINT_EPS_MULT, facing_min=0.0)
                return np.where(q["miss"], -1, inv[np.maximum(q["tri"], 0)])

            def trial(d):
                p2 = decimate(S, spec, prm, d, log)
                d2 = detectors(S, spec, p2["arr"])
                b2 = d2["col_un"] | d2["sh_un"]
                rec2 = {"round": MEASURE_ROUNDS + 1, "triangles": int(len(p2["arr"]["F"])), "unexplained_colour": int(d2["col_un"].sum()), "unexplained_shading": int(d2["sh_un"].sum()),
                        "detail_pins": int(d.sum()), **unexplained_keys(p2["Fw"], np.nonzero(b2)[0])}
                return {"Fw": p2["Fw"], "bad": b2, "record": rec2}
            try:
                fb = exact_source_fallback(final, history, detail, footprint, Fw_, row_attrs, trial, allow_unenforced_semantic_boundary=spec.allow_unenforced_semantic_boundary)
                detail = fb["detail"]
                history.append(fb["entry"])
                log(json.dumps({k: v for k, v in fb["entry"].items() if k != "unexplained_face_keys"}))
            except FallbackRefused as exc:
                history[-1] = {**history[-1], "fallback_refused": exc.code, "fallback_message": str(exc)}
                log(json.dumps({"fallback_refused": exc.code, "message": str(exc)}))
            break
        detail |= expand_detail_pins(tree, det["cen"][bad], pl["Fw"][bad], prm["eps_mm"] * 1e-3 * DETAIL_RADIUS_EPS_MULT, len(Pw))
        del pl, det, bad
        gc.collect()
        _save_checkpoint(spec, prm, r + 1, detail, history)
        if MG.soft_stop_requested():
            raise SoftStop(f"memory soft stop after round {r}; resume from derive-checkpoint.json")
    return detail, history


def preflight(S, spec: Spec, prm: dict, arr, det=None) -> dict:
    """The mandatory whole-avatar preflight on the arrays (generic conditions with NO frozen zone + island census + foreign colour + shading, baseline-relative)."""
    tree = cKDTree(S.P)
    e, cnt, first, second, mid = D.edge_table(S.P, S.F_oriented)
    fn = D.face_normals(S.P, S.F_oriented)
    two = cnt == 2
    dot = np.clip((fn[first[two]] * fn[second[two]]).sum(1), -1.0, 1.0)
    src_folds = int((np.degrees(np.arccos(dot)) > D.FOLD_DEG).sum())
    wid = G.weld_ids(S.P)
    src_components = int(_components(wid[S.F_oriented]))
    res = PF.run(S, arr["P"], arr["F"], arr["cuv"], arr["cn"], arr["FM"], frozen_zone=lambda p: np.zeros(len(p), bool), source_vertex_tree=tree, source_components=src_components, source_fold_edges=src_folds,
                 seam_cross_layer=0, frozen_face_mask=np.zeros(len(arr["F"]), bool))
    k, viol = res["keys"], list(res["violated"])
    sem_isl = np.load(spec.face_island_path)
    src_area = np.bincount(sem_isl, weights=S.area, minlength=int(sem_isl.max()) + 1)
    ic = WB.island_census(arr["P"], arr["F"], arr["UV"])
    cpos = arr["P"][arr["F"]]
    c_face_area = 0.5 * np.linalg.norm(np.cross(cpos[:, 1] - cpos[:, 0], cpos[:, 2] - cpos[:, 0]), axis=1)
    bound = bind_islands(S.P, S.UV, S.F_oriented, sem_isl, cpos, arr["cuv"])
    ok_f = bound["face_island"] >= 0
    c_area = np.bincount(bound["face_island"][ok_f], weights=c_face_area[ok_f], minlength=len(src_area))
    k["source_islands"], k["candidate_islands"] = int(len(src_area)), int(ic["islands"])
    k["islands_missing_or_extra"] = abs(k["source_islands"] - k["candidate_islands"])
    k["island_unidentified_faces"] = bound["unidentified"]
    ia = island_area_problems(src_area, c_area, tuple(prm["island_area_ratio"]))
    k["island_area_ratio_min"], k["island_area_ratio_max"], k["island_missing"] = ia["ratio_min"], ia["ratio_max"], ia["missing_islands"]
    if k["islands_missing_or_extra"] or bound["unidentified"] or not ia["ok"]:
        viol.append("island_census")
    det = det or detectors(S, spec, arr)
    col, sh = det["col"], det["sh"]
    k["foreign_colour_faces"], k["foreign_colour_unexplained"] = col["count"], int(det["col_un"].sum())
    k["shading_normal_faces"], k["shading_normal_unexplained"] = sh["count"], int(det["sh_un"].sum())
    k["shading_normal_p99_deg"], k["shading_normal_p9999_deg"], k["shading_normal_max_deg"] = sh["p99_deg"], sh["p9999_deg"], sh["max_deg"]
    if k["foreign_colour_unexplained"]:
        viol.append("foreign_colour_faces")
    if k["shading_normal_unexplained"]:
        viol.append("shading_normal_faces")
    k["triangles"] = int(len(arr["F"]))
    warnings = []
    if k["triangles"] > prm["max_triangles"]:
        warnings.append("diagnostic_triangle_budget_exceeded")
    if k["triangles"] >= prm["faces"]:
        viol.append("nothing_simplified")
    regions = {}
    if spec.region_fn is not None:
        reg = np.array(spec.region_fn(det["cen"]), object)
        dev = PF.sampled_deviation_mm(S, arr["P"], arr["F"], np.arange(len(arr["F"])))
        for r_ in sorted(set(reg)):
            m = reg == r_
            regions[r_] = {"faces": int(m.sum()), "deviation_max_mm": round(float(dev[m].max()), 3), "foreign_colour_faces": int(col["faces"][m].sum()), "shading_normal_faces": int(sh["faces"][m].sum())}
    return {"ok": not viol, "violated": sorted(set(viol)), "warnings": warnings, "keys": k, "regions": regions, "report": {x: v for x, v in res["report"].items() if not x.endswith("midpoints")}}


def bind_islands(src_P, src_UV, src_F, src_face_island, cand_pos, cand_uv, match: float = ISLAND_MATCH) -> dict:
    """Bind every candidate face to the SOURCE UV island its corners come from, by exact vertex identity (position AND UV within ``match``) - never by sorted area.  ``cand_pos`` (f,3,3) and ``cand_uv`` (f,3,2) are the
    candidate's corners.  A face whose corners do not all resolve to source vertices of ONE island (a vertex that is not the source's, UVs swapped between islands, a face spanning two islands) is *unidentified*."""
    vert_island = np.full(len(src_P), -1, np.int64)
    for k in range(3):
        vert_island[src_F[:, k]] = src_face_island
    tree = cKDTree(np.hstack([src_P, src_UV]))
    f = len(cand_pos)
    q = np.hstack([cand_pos.reshape(-1, 3), cand_uv.reshape(-1, 2)])
    d, idx = tree.query(q, k=1, p=np.inf, distance_upper_bound=match)
    found = np.isfinite(d)
    corner = np.where(found, vert_island[np.minimum(idx, len(src_P) - 1)], -1).reshape(f, 3)
    same = (corner[:, 0] >= 0) & (corner[:, 0] == corner[:, 1]) & (corner[:, 1] == corner[:, 2])
    return {"face_island": np.where(same, corner[:, 0], -1), "unidentified": int((~same).sum())}


def island_area_problems(src_area, cand_area, ratio_bounds, min_area: float = 1e-5) -> dict:
    """Per SOURCE island (by identity): the candidate must hold area for every source island that has any, within the declared ratio bounds."""
    big = src_area > min_area
    lo, hi = ratio_bounds
    ratio = np.where(big, cand_area / np.maximum(src_area, 1e-30), 1.0)
    ok = bool(ratio[big].min() >= lo and ratio[big].max() <= hi) if big.any() else True
    return {"ok": ok, "ratio_min": float(ratio[big].min()) if big.any() else None, "ratio_max": float(ratio[big].max()) if big.any() else None, "missing_islands": int((big & (cand_area <= 0)).sum())}


def _components(Fw) -> int:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = int(Fw.max()) + 1
    r = np.concatenate([Fw[:, 0], Fw[:, 1], Fw[:, 2]])
    c = np.concatenate([Fw[:, 1], Fw[:, 2], Fw[:, 0]])
    return int(connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)[0])


def write_glb(spec: Spec, arr, out_glb, extras) -> str:
    model = GM.Model.load(spec.source_path)
    model.P, model.Nn, model.U = arr["P"].astype(np.float32), arr["N"].astype(np.float32), arr["UV"].astype(np.float32)
    model.F, model.FM = arr["F"].astype(np.uint32), arr["FM"].astype(np.int32)
    model.node_name = f"{spec.product}_SourcePreservingCarrier"
    return model.emit(str(out_glb), extras=extras)


def load_candidate_arrays(glb):
    m = GM.Model.load(glb)
    F = m.F.astype(np.int64)
    P = m.P.astype(np.float64)
    return m, {"P": P[F].reshape(-1, 3), "F": np.arange(len(F) * 3).reshape(-1, 3), "UV": m.U[F].reshape(-1, 2).astype(np.float64), "N": m.Nn[F].reshape(-1, 3).astype(np.float64), "FM": m.FM,
               "cuv": m.U[F].astype(np.float64), "cn": m.Nn[F].astype(np.float64)}


def run_derive(spec: Spec, log=print) -> dict:
    """Everything measured BEFORE a candidate build: parameters, baseline, measured detail pins.  Written to the product's own work directory."""
    S = load_surface(spec)
    prm = measure_parameters(S, spec)
    if not (spec.face_island_path.is_file() and spec.baseline_path.is_file()):
        derive_baseline(S, spec, log)
    detail, hist = measure_detail_pins(S, spec, prm, log)
    prm["detail_pins"] = int(detail.sum())
    np.save(spec.work_dir / "measured-detail-pins.npy", np.nonzero(detail)[0].astype(np.int64))
    rec = {"schema": "af-source-carrier-parameters/2", "recipe_version": RECIPE_VERSION, "tool_code_sha256": tool_code_sha256(), "parameters_sha256": _prm_sha(prm), "support": SUPPORT, "parameters": prm, "measure_history": hist, "baseline": {"npz_sha256": sha_file(spec.baseline_path), "face_island_sha256": sha_file(spec.face_island_path)},
           "detail_pins_sha256": sha_file(spec.work_dir / "measured-detail-pins.npy"), "unexplained_after_measurement": {"colour": hist[-1]["unexplained_colour"], "shading": hist[-1]["unexplained_shading"]},
           "note": "Measured from this product's own approved source; nothing here is inherited from another avatar."}
    complete = not (hist[-1]["unexplained_colour"] or hist[-1]["unexplained_shading"])
    rec["status"] = "COMPLETE" if complete else "INCOMPLETE_DIAGNOSTIC"
    fb = next((h["fallback"] for h in hist if "fallback" in h), None)
    if fb:
        rec["exact_source_fallback"] = fb
    # an incomplete derive is evidence only: it is written under a name that ``build`` and ``verify`` never read
    name = "carrier-parameters.json" if complete else "carrier-parameters.INCOMPLETE_DIAGNOSTIC.json"
    (spec.work_dir / name).write_text(json.dumps(rec, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    return rec


def load_parameters(spec: Spec) -> tuple[dict, np.ndarray, int]:
    rec = json.loads((spec.work_dir / "carrier-parameters.json").read_text("utf-8"))
    if rec.get("schema") != "af-source-carrier-parameters/2" or rec.get("status") != "COMPLETE":
        raise SystemExit("REFUSED: the parameters are not a COMPLETE af-source-carrier-parameters/2 record")
    if rec.get("recipe_version") != RECIPE_VERSION:
        raise SystemExit(f"REFUSED: the parameters were derived by recipe {rec.get('recipe_version')}, this tool is {RECIPE_VERSION}; derive again")
    if rec.get("tool_code_sha256") != tool_code_sha256():
        raise SystemExit("REFUSED: the parameters were derived by different tool code than the code now running; derive again")
    if rec.get("parameters_sha256") != _prm_sha(rec["parameters"]):
        raise SystemExit("REFUSED: the parameter digest does not match the recorded parameters")
    if rec["parameters"]["source_sha256"] != spec.source_sha256:
        raise SystemExit("REFUSED: the measured parameters belong to a different source")
    if sha_file(spec.baseline_path) != rec["baseline"]["npz_sha256"] or sha_file(spec.face_island_path) != rec["baseline"]["face_island_sha256"] or sha_file(spec.work_dir / "measured-detail-pins.npy") != rec["detail_pins_sha256"]:
        raise SystemExit("REFUSED: the baseline or the measured pins changed after they were measured")
    ids = np.load(spec.work_dir / "measured-detail-pins.npy")
    return rec["parameters"], ids, len(rec["measure_history"])


def parameter_binding(spec: Spec) -> dict:
    """What a build/verification record binds about the parameters it consumed (re-checked by ``load_parameters`` on every use)."""
    f = spec.work_dir / "carrier-parameters.json"
    rec = json.loads(f.read_text("utf-8"))
    return {"file_sha256": sha_file(f), "status": rec.get("status"), "recipe_version": rec.get("recipe_version"), "parameters_sha256": rec.get("parameters_sha256"), "tool_code_sha256": rec.get("tool_code_sha256")}


def run_build(spec: Spec, out_dir, *, iteration=1, dry_run=False, log=lambda *a: print(*a, flush=True)) -> int:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    S = load_surface(spec)
    prm, ids, _ = load_parameters(spec)
    detail = np.zeros(len(WB.source_mesh(S)[0]), bool)
    detail[ids] = True
    pl = decimate(S, spec, prm, detail, log)
    pf = preflight(S, spec, prm, pl["arr"])
    rec = {"schema": "af-source-carrier-build/1", "product": spec.product, "iteration": iteration, "recipe_version": RECIPE_VERSION, "tool_code_sha256": tool_code_sha256(), "support": SUPPORT, "parameter_binding": parameter_binding(spec), "parameters": prm, "pins": pl["pins"], "qem": pl["qem"], "preflight": pf,
           "elapsed_s": round(time.time() - t0, 1), "glb": None}
    name = f"carrier-build-{iteration}.json"
    if dry_run or not pf["ok"]:
        (out_dir / name).write_text(json.dumps(rec, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
        log(("DRY RUN" if dry_run else "PREFLIGHT FAILED") + ": no GLB written:", pf["violated"], json.dumps(pf["keys"], default=float))
        return 0 if (dry_run and pf["ok"]) else 1
    glb = out_dir / f"carrier-{iteration}.glb"
    sha = write_glb(spec, pl["arr"], glb, {"synthetic_control": True, "calibration": True, "control_id": f"SOURCE_CARRIER_{spec.product}_{iteration}", "label": "source-preserving-carrier", "source_sha256": spec.source_sha256})
    rec["glb"], rec["glb_sha256"] = str(glb), sha
    (out_dir / name).write_text(json.dumps(rec, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    log(json.dumps({"glb_sha256": sha, "triangles": pf["keys"]["triangles"]}))
    return 0


def verify(spec: Spec, candidate, out_path=None) -> dict:
    """Independent post-write verification: re-read the GLB and re-run the whole-avatar preflight on ITS arrays, with this product's measured parameters and baseline.  Also applies as a NEGATIVE CONTROL to a rejected carrier."""
    t0 = time.time()
    S = load_surface(spec)
    prm, _, _ = load_parameters(spec)
    m, arr = load_candidate_arrays(candidate)
    pf = preflight(S, spec, prm, arr)
    src_img = GM.Model.load(spec.source_path).images
    same_tex = bool(len(m.images) == len(src_img) and all(a == b for a, b in zip(m.images, src_img)))
    res = {"schema": "af-source-carrier-verification/1", "product": spec.product, "candidate_sha256": sha_file(candidate), "source_sha256": spec.source_sha256, "recipe_version": RECIPE_VERSION, "tool_code_sha256": tool_code_sha256(), "support": SUPPORT,
           "parameter_binding": parameter_binding(spec), "textures_are_the_sources": same_tex,
           "ok": bool(pf["ok"] and same_tex), "preflight_from_file": pf, "elapsed_s": round(time.time() - t0, 1)}
    if out_path:
        Path(out_path).write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    return res


def _spec(a) -> Spec:
    return Spec(product=a.product, source_path=a.source, source_sha256=a.sha256, work_dir=a.work_dir, face_island_path=a.face_island, baseline_path=a.baseline, allow_unenforced_semantic_boundary=getattr(a, "allow_unenforced_semantic_boundary", False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("derive", "build", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--product", required=True)
        p.add_argument("--source", required=True)
        p.add_argument("--sha256", required=True)
        p.add_argument("--work-dir", required=True)
        p.add_argument("--face-island")
        p.add_argument("--baseline")
        if name == "derive":
            p.add_argument("--allow-unenforced-semantic-boundary", action="store_true", help="acknowledge that no region classifier exists, so the exact-source fallback cannot enforce the semantic-layer boundary (recorded)")
        if name == "build":
            p.add_argument("--out-dir", required=True)
            p.add_argument("--iteration", type=int, default=1)
            p.add_argument("--dry-run", action="store_true")
        if name == "verify":
            p.add_argument("--candidate", required=True)
            p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    spec = _spec(a)
    if a.cmd == "derive":
        try:
            r = run_derive(spec, lambda *x: print(*x, flush=True))
        except SoftStop as exc:
            print(json.dumps({"status": "INCOMPLETE_DIAGNOSTIC", "reason": str(exc)}), flush=True)
            return 3
        print(json.dumps({"parameters": r["parameters"], "history": r["measure_history"]}, default=float))
        return 0 if not (r["unexplained_after_measurement"]["colour"] or r["unexplained_after_measurement"]["shading"]) else 1
    if a.cmd == "build":
        return run_build(spec, a.out_dir, iteration=a.iteration, dry_run=a.dry_run)
    res = verify(spec, a.candidate, a.out)
    print(json.dumps({"ok": res["ok"], "violated": res["preflight_from_file"]["violated"], "keys": res["preflight_from_file"]["keys"]}, default=float), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
