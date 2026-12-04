"""Receipt-reader re-derivation of the GEOMETRY view numbers of a fidelity receipt (GAP-5 geometry; sibling of face_appearance / face_local_defects reader_problems).

The reader used to recompute pass/fail from the STORED geometry numbers.  This module loads the exact bound capture files (source capture, candidate capture, transition mask --
each by recorded path + sha256), checks that each capture is bound to THIS candidate / source / camera / registration (their own embedded meta, not just the file hash),
recomputes every per-view number with the SAME pure functions the measurement uses (face_fidelity.view_metrics, _material_keys, _canon_sha for the camera set) and the two
continuity aggregates, and reports a problem for any difference beyond FLOAT_TOL.  Pure numpy / stdlib, host only.

Cost: one read_fcap per capture (3 per camera) + one view_metrics per camera, linear in pixels; synthetic fixtures take milliseconds.
"""
from __future__ import annotations

import os
from pathlib import Path

from factory.qa import face_fidelity as FF

FLOAT_TOL = 1e-9          # stored numbers are rounded to 9 digits from a deterministic computation on identical bytes; anything beyond rounding noise is a different measurement
STALE_SLACK_S = 2.0       # filesystem mtime granularity / copy slack for the "capture older than its bound input" check


def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _load(path, sha, what, out):
    f = Path(path)
    if not f.is_file():
        out.append(f"{what} is missing: geometry UNMEASURED")
        return None
    if FF._file_sha(f) != sha:
        out.append(f"{what} changed since the measurement")
        return None
    try:
        return FF.read_fcap(f)
    except (FF.FidelityRefused, ValueError, KeyError, OSError) as exc:
        out.append(f"{what} cannot be read: {exc}")
        return None


def recompute_camera(src_arrays, src_meta, cand_arrays, cand_meta, camera, mask, material_equivalence, continuity=None) -> dict:
    """The per-view numbers exactly as face_fidelity.measure computes them from the same bound arrays."""
    cam = FF.normalize_camera(camera)
    mm = FF._material_keys(cand_meta.get("material_names") or [], src_meta.get("material_names") or [], material_equivalence)
    return FF.view_metrics(src_arrays, cand_arrays, cam["length_scale"], material_map=mm, transition_mask=mask, continuity=continuity, px_world=FF.pixel_world(cam, src_arrays["depth"]))


def reader_problems(repo_root, doc, contract, mdoc, man_dir, src_sha) -> list:
    """Empty = every verdict-bearing geometry number in doc['evidence'] is what the bound captures measure NOW, and the captures are the ones for this candidate/source/camera set."""
    root, man_dir = Path(repo_root), Path(man_dir)
    ev = doc.get("evidence") or {}
    out = []
    cams = (mdoc or {}).get("cameras") or []
    if not cams:
        return ["geometry re-derivation: the manifest carries no camera set"]
    c2 = mdoc.get("continuity")
    ec = ev.get("continuity")
    if not isinstance(c2, dict) or c2.get("version") != FF.CONTINUITY_VERSION:
        return [f"the source captures carry no continuity definition {FF.CONTINUITY_VERSION!r}: a receipt measured under an older continuity definition is refused"]
    if not isinstance(ec, dict) or ec != {"version": FF.CONTINUITY_VERSION, "definition_sha256": c2.get("definition_sha256"), "frozen_sha256": (mdoc.get("frozen") or {}).get("continuity_sha256")}:
        return ["the receipt does not record the continuity definition the source captures froze (or records another version): refused"]
    cand_sha = (doc.get("candidate") or {}).get("sha256")
    reg_id = (ev.get("registration") or {}).get("registration_id")
    imgs = {i.get("camera"): i for i in mdoc.get("images", []) if i.get("mode") == FF.CAPTURE_MODE}
    msks = {m.get("camera"): m for m in mdoc.get("masks", []) if m.get("region") == "transition"}
    got = {}
    for c in ev.get("cameras") or []:
        if c.get("name") in got:
            out.append(f"camera {c.get('name')!r} appears twice in the geometry evidence")
        got[c.get("name")] = c
    cand_file = root / (doc.get("candidate") or {}).get("path", "")
    cand_mtime = os.path.getmtime(cand_file) if cand_file.is_file() else None
    man_file = root / (doc.get("capture_manifest") or {}).get("path", "")
    man_mtime = os.path.getmtime(man_file) if man_file.is_file() else None
    ex_p99, mis, pairs = [], [], 0
    for cam in cams:
        n = cam["name"]
        c = got.get(n)
        if c is None:
            out.append(f"camera {n!r}: no geometry evidence to re-derive")
            continue
        cam_sha = FF._canon_sha(cam)
        si, sm = imgs.get(n), msks.get(n)
        if si is None or sm is None:
            out.append(f"camera {n!r}: the manifest does not record its source capture / transition mask")
            continue
        if c["source_capture"]["sha256"] != si.get("sha256") or (root / c["source_capture"]["path"]).resolve() != (man_dir / si["file"]).resolve():
            out.append(f"camera {n!r}: the receipt's source capture is not the manifest's source capture for that camera (swapped or foreign)")
            continue
        s = _load(man_dir / si["file"], si.get("sha256"), f"source capture for camera {n!r}", out)
        m = _load(man_dir / sm["file"], sm.get("sha256"), f"transition mask for camera {n!r}", out)
        ccap = c["candidate_capture"]
        cf = root / ccap["path"]
        k = _load(cf, ccap["sha256"], f"candidate capture for camera {n!r}", out)
        if s is None or m is None or k is None:
            continue
        sa, smeta = s
        ka, kmeta = k
        bad = []
        if smeta.get("source_sha256") != src_sha or smeta.get("camera_sha256") != cam_sha:
            bad.append("the source capture is not bound to the approved source and this camera")
        if kmeta.get("role") != "candidate":
            bad.append(f"the candidate capture's role is {kmeta.get('role')!r}, not 'candidate' (candidate and source captures swapped)")
        if kmeta.get("camera") != n or kmeta.get("camera_sha256") != cam_sha:
            bad.append(f"the candidate capture was written for camera {kmeta.get('camera')!r}, not {n!r} (or a different camera definition)")
        if kmeta.get("candidate_sha256") != cand_sha:
            bad.append("the candidate capture was written for a different candidate than the receipt's (stale or foreign capture)")
        if reg_id is not None and kmeta.get("registration_id") != reg_id:
            bad.append("the candidate capture was written under a different registration than the receipt's")
        if cand_mtime is not None and os.path.getmtime(cf) + STALE_SLACK_S < cand_mtime:
            bad.append("the candidate capture is older than the candidate file it claims to measure (stale)")
        if man_mtime is not None and os.path.getmtime(cf) + STALE_SLACK_S < man_mtime:
            bad.append("the candidate capture is older than the source-capture manifest it was measured against (stale)")
        if bad:
            out += [f"camera {n!r}: {b}" for b in bad]
            continue
        try:
            mask = m[0]["mask"].astype(bool)
            rec = recompute_camera(sa, smeta, ka, kmeta, cam, mask, mdoc.get("material_equivalence"), FF.continuity_masks(mdoc, man_dir, n))
        except (FF.FidelityRefused, KeyError, ValueError) as exc:
            out.append(f"camera {n!r}: geometry UNMEASURED on re-derivation: {exc}")
            continue
        claimed = c.get("measurements") or {}
        if set(rec) != set(claimed) or any(not _isnum(claimed[x]) or abs(rec[x] - claimed[x]) > FLOAT_TOL for x in rec):
            diff = sorted(x for x in rec if x not in claimed or not _isnum(claimed.get(x)) or abs(rec[x] - claimed[x]) > FLOAT_TOL) + sorted(set(claimed) - set(rec))
            out.append(f"camera {n!r}: the geometry numbers {diff} are not what the bound captures measure (re-derived)")
        pairs += int(rec["boundary_pairs"])
        ex_p99.append(rec["boundary_normal_jump_excess_p99_deg"])
        mis.append(rec["boundary_material_mismatch"])
    if out:
        return out
    if pairs == 0:
        return ["no pixel pair crosses the transition boundary in any frozen view: continuity UNMEASURED (re-derived)"]
    for sec, key, val in (("normal_continuity", "p99_deg", FF._num(max(ex_p99))), ("material_continuity", "mismatch_fraction", FF._num(max(mis)))):
        v = (ev.get(sec) or {}).get(key)
        if not _isnum(v) or abs(v - val) > FLOAT_TOL:
            out.append(f"{sec} {key} {v} is not what the bound captures measure ({val}, re-derived)")
    return out
