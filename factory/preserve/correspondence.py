# factory/preserve/correspondence.py
"""Append-only correspondence history; owner_domain never changes.

Spec 3.5: every reprojection APPENDS an entry; it may change the face id
and the barycentric location inside the authorised domain; it may never
change `owner_domain`. Spec 6.1: the provenance gate runs BEFORE any
distance is measured.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from factory.fidelity import sealed
from factory.preserve.refusals import refuse

HISTORY_DTYPE = np.dtype([("vertex", "i8"), ("op", "i8"), ("face", "i8"),
                          ("u", "f8"), ("v", "f8"), ("w", "f8"), ("domain", "i8"),
                          ("before_m", "f8"), ("after_m", "f8")])

PRESERVED = "VISIBLE_SOURCE_PRESERVED"
PROJECTED = "VISIBLE_SOURCE_PROJECTED"


class History:
    def __init__(self, rows: np.ndarray | None = None):
        self._rows = (np.zeros(0, dtype=HISTORY_DTYPE) if rows is None
                      else np.asarray(rows, dtype=HISTORY_DTYPE).copy())
        self._domain_of: dict[int, int] = {}
        for r in self._rows:
            self._domain_of.setdefault(int(r["vertex"]), int(r["domain"]))

    def append(self, op: int, vertex, face, bary, domain, before_m, after_m) -> None:
        vertex = np.atleast_1d(np.asarray(vertex, dtype=np.int64))
        face = np.atleast_1d(np.asarray(face, dtype=np.int64))
        bary = np.atleast_2d(np.asarray(bary, dtype=np.float64))
        domain = np.atleast_1d(np.asarray(domain, dtype=np.int64))
        before_m = np.atleast_1d(np.asarray(before_m, dtype=np.float64))
        after_m = np.atleast_1d(np.asarray(after_m, dtype=np.float64))
        n = len(vertex)
        if not (len(face) == len(domain) == len(before_m) == len(after_m) == n
                and bary.shape == (n, 3)):
            raise ValueError("history append arrays disagree in length")
        for vtx, dom in zip(vertex.tolist(), domain.tolist()):
            known = self._domain_of.get(vtx)
            if known is not None and known != dom:
                refuse("OWNERSHIP_CHANGED_IN_HISTORY",
                       f"vertex {vtx} was in domain {known}; op {op} names {dom}",
                       vertex=vtx, known_domain=known, attempted_domain=dom, op=int(op))
        new = np.zeros(n, dtype=HISTORY_DTYPE)
        new["vertex"] = vertex; new["op"] = int(op); new["face"] = face
        new["u"], new["v"], new["w"] = bary[:, 0], bary[:, 1], bary[:, 2]
        new["domain"] = domain; new["before_m"] = before_m; new["after_m"] = after_m
        self._rows = np.concatenate([self._rows, new])
        for vtx, dom in zip(vertex.tolist(), domain.tolist()):
            self._domain_of.setdefault(vtx, dom)

    def rows(self) -> np.ndarray:
        return self._rows.copy()

    def vertices(self) -> np.ndarray:
        return np.unique(self._rows["vertex"])

    def latest(self) -> np.ndarray:
        if not len(self._rows):
            return self._rows.copy()
        order = np.lexsort((self._rows["op"], self._rows["vertex"]))
        rows = self._rows[order]
        last = np.r_[rows["vertex"][1:] != rows["vertex"][:-1], True]
        return rows[last].copy()

    def digest(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self._rows).tobytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class Correspondence:
    source_sha256: str
    candidate_sha256: str
    preserved_index_map: np.ndarray
    history_digest: str
    projected_vertices: np.ndarray
    digest: str


def correspond_protected(source_sha256: str, candidate_sha256: str,
                         candidate_face_class, preserved_index_map,
                         projected_vertices, history: History) -> Correspondence:
    classes = np.asarray(candidate_face_class)
    index_map = np.asarray(preserved_index_map, dtype=np.int64)
    projected = np.asarray(projected_vertices, dtype=np.int64)
    if classes.shape != index_map.shape:
        refuse("CORRESPONDENCE_MISSING", "class and index-map lengths differ",
               classes=int(classes.size), index_map=int(index_map.size))
    missing_preserved = np.flatnonzero((classes == PRESERVED) & (index_map < 0))
    if missing_preserved.size:
        refuse("CORRESPONDENCE_MISSING",
               f"{missing_preserved.size} PRESERVED face(s) have no source index",
               preserved_faces_without_index=missing_preserved.tolist())
    has_history = np.isin(projected, history.vertices())
    if (classes == PROJECTED).any() and not has_history.all():
        refuse("CORRESPONDENCE_MISSING",
               f"{int((~has_history).sum())} projected vertex(es) have no history",
               vertices_without_history=projected[~has_history].tolist())
    if (classes == PROJECTED).any() and projected.size == 0:
        refuse("CORRESPONDENCE_MISSING", "projected faces exist but no vertex is "
               "listed as projected")
    digest = sealed.digest_of({
        "schema": "af-preserve-correspondence/1", "source_sha256": source_sha256,
        "candidate_sha256": candidate_sha256,
        "index_map_sha256": hashlib.sha256(index_map.tobytes()).hexdigest(),
        "history_digest": history.digest(),
        "projected_sha256": hashlib.sha256(projected.tobytes()).hexdigest()})
    return Correspondence(source_sha256, candidate_sha256, index_map,
                          history.digest(), projected, digest)
