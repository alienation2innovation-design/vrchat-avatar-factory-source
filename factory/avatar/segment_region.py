"""Region-generic limb / segment detectors and plane cuts (overnight order, Part B).

Everything here works from the registered source mesh alone (M8): a limb's centre line is marched with perpendicular cross-sections, its landmarks (elbow, wrist, knee, ankle) are read off the
cross-section area profile, every ring plane is perpendicular to the local axis (the ns3 definition), and a region is the connected piece of the source on the inner side of its planes.
"""
from __future__ import annotations

import numpy as np

from factory.avatar import neck_region as N


class SegmentError(RuntimeError):
    pass


def march_limb(vertices, faces, start, direction, *, step_m=0.01, max_steps=90, min_points=12, face_filter=None) -> list:
    """Centre line and cross-section profile of a limb.  From `start` along `direction` the surface is cut by planes perpendicular to the running axis every `step_m`; of the closed loops a plane makes, the one
    whose centroid is nearest the predicted centre is the limb (a hand, a cuff or another body part may add more); the axis is smoothed from the centroid movement.  Stations: {pos, dir, area, loops, centroid}."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    if face_filter is not None:
        f = f[face_filter(v[f].mean(axis=1))]
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    pos = np.asarray(start, float).copy()
    out = []
    for k in range(int(max_steps)):
        loops = N._slice_loops(v, f, pos, d, min_points=min_points)
        if not loops:
            break
        area, c = min(loops, key=lambda t: float(np.linalg.norm(t[1] - pos)))
        out.append({"k": k, "pos": pos.tolist(), "dir": d.tolist(), "area": float(area), "loops": len(loops), "centroid": c.tolist(), "arc_m": k * step_m})
        if len(out) >= 3:
            nd = c - np.asarray(out[-3]["centroid"], float)
            if np.linalg.norm(nd) > 1e-9:
                nd /= np.linalg.norm(nd)
                d = 0.7 * d + 0.3 * nd
                d /= np.linalg.norm(d)
        pos = c + step_m * d
    return out


def _smooth(x, w=2):
    x = np.asarray(x, float)
    k = np.ones(2 * w + 1) / (2 * w + 1)
    xp = np.r_[np.repeat(x[:1], w), x, np.repeat(x[-1:], w)]
    return np.convolve(xp, k, mode="valid")


def limb_landmarks(stations, *, kind="arm", skip_m=0.04, window=12, first_rise=0.03, second_rise=0.25) -> dict:
    """Joint stations from the cross-section area profile (smoothed over +-2 stations).  The profile of a limb is bulge - joint - bulge - joint - extremity: `arm` gives the elbow (the FIRST local
    minimum after the first bulge whose area rises at least `first_rise` within `window` stations after it) and the wrist (the first later minimum after which the area rises at least `second_rise`, the
    hand widening); `leg` gives the knee and the ankle the same way.  Raises when the profile has no such minima."""
    area = _smooth([s["area"] for s in stations])
    n = len(area)
    if n < 12:
        raise SegmentError(f"{kind}: only {n} cross-sections; the limb could not be marched")
    step = stations[1]["arc_m"] - stations[0]["arc_m"]
    start = max(2, int(skip_m / step))
    peak = int(np.argmax(area[: max(start + 6, int(0.3 * n))]))
    minima = [i for i in range(max(peak + 2, 3), n - 2) if area[i] <= area[i - 1] and area[i] <= area[i + 1]]
    def rise(i):
        return float(area[i: min(n, i + window)].max() / max(area[i], 1e-12) - 1.0)
    first = next((i for i in minima if rise(i) >= first_rise), None)
    if first is None:
        raise SegmentError(f"{kind}: no local minimum with a {100 * first_rise:.0f} % rise after the first bulge")
    second = next((i for i in minima if i > first + 4 and rise(i) >= second_rise), None)
    if second is None:
        raise SegmentError(f"{kind}: no second minimum with a {100 * second_rise:.0f} % rise (the extremity widening) after the first joint")
    return {"first_joint": int(first), "second_joint": int(second), "first_bulge": int(peak), "area_cm2": [round(float(a) * 1e4, 1) for a in area], "kind": kind, "window": window,
            "names": ("elbow", "wrist") if kind == "arm" else ("knee", "ankle"), "rise_first": rise(first), "rise_second": rise(second)}


def station_plane(stations, k):
    """(centre, axis) of the cross-section plane at station k: the centroid and the smoothed local axis (outward = the march direction)."""
    s = stations[k]
    d = np.asarray(s["dir"], float)
    return np.asarray(s["centroid"], float), d / np.linalg.norm(d)


def segment_cut(vertices, faces, planes, *, seeds, offsets=None, snap_epsilon_m=0.0, face_filter=None) -> dict:
    """The connected pieces of the surface on the INNER side of every plane (a plane = (centre, outward normal); the region is where (p - c) . n <= -offset), keeping the pieces that contain a seed point.
    `offsets` is a per-plane list (metres, positive = further inside).  Returns {vertices, faces, loops, ledger}."""
    from factory.avatar import c5_derive as D
    from factory.avatar import region_derive as R
    v0 = np.asarray(vertices, float)
    f0 = np.asarray(faces, np.int64)
    ids = np.arange(len(f0))
    if face_filter is not None:
        keep = face_filter(v0[f0].mean(axis=1))
        ids = ids[keep]
    v, f, i = N._compact(v0, f0[ids], ids)
    ledger = {"window_faces": int(len(f)), "cuts": []}
    for k, (c, n) in enumerate(planes):
        n = np.asarray(n, float) / np.linalg.norm(n)
        off = float(offsets[k]) if offsets is not None else 0.0
        v, f, i, _ring, rep = R.snap_then_split_plane_tri(v, f, i, centre=np.asarray(c, float) - off * n, normal=n, keep="neg", snap_epsilon_m=float(snap_epsilon_m))
        v, f, i = N._compact(v, f, i)
        ledger["cuts"].append({k_: x for k_, x in rep.items() if not isinstance(x, (list, dict))})
        if len(f) == 0:
            raise SegmentError(f"plane {k} removed the whole surface")
    count, lab = D.components(f)
    cen = v[f].mean(axis=1)
    keep_labels = set()
    for s in seeds:
        keep_labels.add(int(lab[int(np.argmin(np.linalg.norm(cen - np.asarray(s, float), axis=1)))]))
    mask = np.isin(lab, sorted(keep_labels))
    v, f, _ = N._compact(v, f[mask], np.arange(int(mask.sum())))
    ledger.update({"components_before_seed": int(count), "components_kept": len(keep_labels), "faces": int(len(f))})
    return {"vertices": v, "faces": f, "loops": N.boundary_loops(f), "ledger": ledger}


def make_classifier(spec_centres: dict):
    """Name boundary rings by the declared ring whose centre is nearest (one to one, greedy by distance).  Returns classify(reports) -> {name: report, 'unclassified': [...]}, the shape neck_metrics expects."""
    names = list(spec_centres)

    def classify(reports):
        pairs = sorted(((float(np.linalg.norm(np.asarray(r["centre"], float) - np.asarray(spec_centres[nm], float))), i, nm) for i, r in enumerate(reports) for nm in names))
        used_r, used_n, out = set(), set(), {"unclassified": []}
        for d, i, nm in pairs:
            if i in used_r or nm in used_n:
                continue
            out[nm] = reports[i]
            used_r.add(i)
            used_n.add(nm)
        out["unclassified"] = [reports[i] for i in range(len(reports)) if i not in used_r]
        return out
    return classify


def segment_cut_groups(vertices, faces, rings, seeds, *, offsets=None, snap_epsilon_m=0.0, face_filter=None) -> dict:
    """`segment_cut` per side: a two-limbed region's planes bound ONE limb each, so the half-spaces of different sides are never intersected.  `rings` carry `side` ('left' / 'right' / None); `seeds` is a dict
    side -> list of points (a one-piece region uses the key None).  `offsets` = {ring name: metres}.  The pieces are concatenated into one mesh."""
    groups = {}
    for r in rings:
        groups.setdefault(r.get("side"), []).append(r)
    vs, fs, ledgers, off_v = [], [], {}, 0
    for side, rs in groups.items():
        planes = [(np.asarray(r["centre"], float), np.asarray(r["normal"], float)) for r in rs]
        offs = [float((offsets or {}).get(r["name"], 0.0)) for r in rs]
        ff = face_filter.get(side) if isinstance(face_filter, dict) else face_filter
        out = segment_cut(vertices, faces, planes, seeds=seeds[side], offsets=offs, snap_epsilon_m=snap_epsilon_m, face_filter=ff)
        vs.append(out["vertices"])
        fs.append(out["faces"] + off_v)
        off_v += len(out["vertices"])
        ledgers[str(side)] = out["ledger"]
    V = np.vstack(vs)
    Fm = np.vstack(fs)
    return {"vertices": V, "faces": Fm, "loops": N.boundary_loops(Fm), "ledger": {"groups": ledgers, "components_kept": sum(l["components_kept"] for l in ledgers.values()), "faces": int(len(Fm))}}
