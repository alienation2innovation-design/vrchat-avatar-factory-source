"""Refuse REGION_ONLY / focused eye-author packets everywhere an avatar could be certified, promoted, built, published or human-tested.

A focused eye run is a REGION_ONLY diagnostic packet. It has no untouched side, it is not the avatar, and an exit code of 0 from the run means ONLY that
the diagnostic operation completed. Before this module the single guard (`factory.iterate.guard`) keyed on path strings, ancestor marker files and
receipt dicts: a GLB copied out of `builds/_dev` was invisible to it.

The marker travels WITH THE BYTES:
  * GLB:      `asset.extras.region_packet = {packet_kind: "REGION_ONLY", authored_sides, result_kind, certifiable: false, ...}`
  * sidecar:  `region-packet.json` beside the artifact (schema/region-packet-1.schema.json)
  * results:  `packet_kind == "REGION_ONLY"` or `result_kind` starting `FOCUSED_DIAGNOSTIC`

Eligibility is a LIVE JOIN (record_not_live), never a hash denylist: the artifact's own marker, the candidate rulings keyed by ARTIFACT HASH across all
records (so identical rejected bytes stay rejected under any new path or record), and the preview ledger. Only an explicit supported re-review changes
a ruling; another record for the same bytes does not.

Pure host logic. Nothing here launches an application or writes a file.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

REGION_ONLY = "REGION_ONLY"
SIDECAR = "region-packet.json"
FOCUSED_PREFIX = "FOCUSED_DIAGNOSTIC"
#: rulings that make identical bytes ineligible until an explicit supported re-review follows them
INELIGIBLE_RULINGS = ("REJECTED", "SUPERSEDED", "NOT_IN_CHAIN")
RE_REVIEWED = "RE_REVIEWED"
_GLB_MAGIC = b"glTF"
_MAX_JSON_CHUNK = 64 * 1024 * 1024


class RegionOnlyRefused(Exception):
    """A REGION_ONLY / focused artifact was offered where a whole avatar, a baseline or a production input is required."""


class CandidateRefused(RegionOnlyRefused):
    """These exact bytes carry a standing ruling (REJECTED, SUPERSEDED, NOT_IN_CHAIN, ...) and are not an eligible input, whatever path or record they appear under.
    A subclass, so every handler that already catches a REGION_ONLY refusal catches this too."""


def _glb_json(path) -> dict | None:
    """The JSON chunk of a GLB, or None when the file is not a readable GLB. Reads only the header and the first chunk."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(20)
            if len(head) < 20 or head[:4] != _GLB_MAGIC:
                return None
            length, kind = struct.unpack("<I4s", head[12:20])
            if kind != b"JSON" or length > _MAX_JSON_CHUNK:
                return None
            return json.loads(fh.read(length).decode("utf-8"))
    except (OSError, ValueError, struct.error):
        return None


def read_marker(path) -> dict | None:
    """The REGION_ONLY marker carried by `path` (a GLB's asset.extras.region_packet, or a sidecar next to the file), else None."""
    p = Path(path)
    try:
        if p.is_dir():
            return _sidecar(p / SIDECAR)
        if p.name == SIDECAR:
            return _sidecar(p)
        found = None
        js = _glb_json(p) if p.is_file() else None
        if isinstance(js, dict):
            extras = ((js.get("asset") or {}).get("extras") or {})
            found = extras.get("region_packet") if isinstance(extras, dict) else None
        if isinstance(found, dict) and found.get("packet_kind") == REGION_ONLY:
            return found
        return _sidecar(p.parent / SIDECAR)
    except OSError:
        return None


def _sidecar(p: Path) -> dict | None:
    if not p.is_file() or p.stat().st_size > 2_000_000:
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get("packet_kind") == REGION_ONLY else None


def marker_in_result(obj) -> str | None:
    """Why a receipt/result mapping is a REGION_ONLY or focused result (searched recursively), else None."""
    if isinstance(obj, dict):
        if obj.get("packet_kind") == REGION_ONLY:
            return "packet_kind is REGION_ONLY"
        kind = obj.get("result_kind")
        if isinstance(kind, str) and kind.startswith(FOCUSED_PREFIX):
            return f"result_kind is {kind}"
        for v in obj.values():
            why = marker_in_result(v)
            if why:
                return why
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            why = marker_in_result(v)
            if why:
                return why
    return None


def result_is_readiness(result) -> bool:
    """Exit code 0 / status PASS is NOT readiness for a REGION_ONLY or focused result, whatever the exit code."""
    if not isinstance(result, dict):
        return False
    if marker_in_result(result):
        return False
    status = result.get("status")
    if status is not None and status != "PASS":
        return False
    code = result.get("returncode", 0)
    return code in (0, None)


def assert_not_region_only(target, *, what: str = "artefact") -> None:
    """Raise RegionOnlyRefused when `target` (a path, a receipt/result mapping, or a list of either) is a REGION_ONLY / focused artifact."""
    if isinstance(target, dict):
        why = marker_in_result(target)
        if why:
            raise RegionOnlyRefused(f"{what}: REGION_ONLY diagnostic packet ({why}); it is not an avatar and carries no certification, promotion, build, "
                                    "publishing or human-test authority")
        return
    if isinstance(target, (list, tuple)):
        for i, t in enumerate(target):
            assert_not_region_only(t, what=f"{what}[{i}]")
        return
    if not isinstance(target, (str, Path)):
        return
    p = Path(str(target))
    mark = read_marker(p)
    if mark:
        raise RegionOnlyRefused(f"{what}: {target} is a REGION_ONLY diagnostic packet (authored sides {mark.get('authored_sides')}, "
                                f"{mark.get('result_kind')}); it is not an avatar and carries no certification, promotion, build, publishing or human-test authority")
    if p.is_file() and p.suffix.lower() == ".json" and p.stat().st_size < 8_000_000:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        assert_not_region_only(doc, what=what)


def assert_job_inputs(job, *, what: str = "job", _depth: int = 0) -> None:
    """Every {path, sha256} pin in a job, and every JSON profile such a pin names (depth-limited), must not be a REGION_ONLY packet.
    The lb_qa gate used to see only keys ending `sha256`, so a pinned profile's nested `input_scene` was invisible."""
    if _depth > 4:
        return
    if isinstance(job, dict):
        path = job.get("path")
        if isinstance(path, str) and ("sha256" in job or "candidate_sha256" in job):
            assert_not_region_only(path, what=what)
            pp = Path(path)
            if pp.is_file() and pp.suffix.lower() == ".json" and pp.stat().st_size < 8_000_000:
                try:
                    assert_job_inputs(json.loads(pp.read_text(encoding="utf-8")), what=f"{what}->{pp.name}", _depth=_depth + 1)
                except (OSError, ValueError):
                    pass
        for k, v in job.items():
            assert_job_inputs(v, what=f"{what}.{k}", _depth=_depth + 1)
    elif isinstance(job, (list, tuple)):
        for i, v in enumerate(job):
            assert_job_inputs(v, what=f"{what}[{i}]", _depth=_depth + 1)


_PATH_SUFFIXES = (".glb", ".gltf", ".blend", ".fbx", ".json", ".vrca", ".prefab")


def _has_rulings(repo_root, product) -> bool:
    return bool(repo_root is not None and product) and (Path(repo_root) / "avatar-projects" / str(product) / "candidate-rulings.json").is_file()


def assert_mapping_inputs(obj, *, repo_root=None, what: str = "inputs", product=None, _depth: int = 0) -> None:
    """Refuse a manifest / evidence / job mapping that carries a REGION_ONLY result, or names a path (relative to `repo_root` when given) that is
    a REGION_ONLY packet. With `product`, every existing file it names is also joined against the product's standing rulings BY HASH (hashed only when the
    product has a rulings file), so identical rejected bytes stay refused under any path. The one call every manifest- or evidence-consuming entry point
    makes first, before any other work."""
    if _depth > 8:
        return
    if isinstance(obj, dict):
        assert_not_region_only(obj, what=what)
        for k, v in obj.items():
            assert_mapping_inputs(v, repo_root=repo_root, what=f"{what}.{k}", product=product, _depth=_depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_mapping_inputs(v, repo_root=repo_root, what=f"{what}[{i}]", product=product, _depth=_depth + 1)
    elif isinstance(obj, (str, Path)):
        text = str(obj)
        if 0 < len(text) < 1024 and text.lower().endswith(_PATH_SUFFIXES):
            p = Path(text)
            if not p.is_absolute() and repo_root is not None:
                p = Path(repo_root) / p
            try:
                is_file = p.is_file()
            except OSError:
                is_file = False
            if is_file:
                assert_not_region_only(p, what=what)
                if _has_rulings(repo_root, product):
                    why = sha_ruling_refusals(repo_root, product, _sha256(p))
                    if why:
                        raise CandidateRefused(f"{what}: {text} is not an eligible input: {'; '.join(why)}")


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _ruling_for(repo_root, product, sha) -> dict | None:
    """The LAST ruling entry for this exact hash (later entries supersede earlier ones), whatever record or path it was filed under."""
    p = Path(repo_root) / "avatar-projects" / str(product) / "candidate-rulings.json"
    if not p.is_file():
        return None
    try:
        rows = json.loads(p.read_text(encoding="utf-8")).get("rulings", [])
    except (OSError, ValueError):
        return None
    last = None
    for r in rows:
        if isinstance(r, dict) and str(r.get("sha256", "")).lower() == sha:
            last = r
    return last


def rejection_ruling(repo_root, product, sha256) -> dict | None:
    """The standing ruling that REFUSES these exact bytes (the LAST entry for the hash, unless it is a justified RE_REVIEWED), else None.
    Unlike `candidate_eligibility` this does not treat a REGION_ONLY marker as a refusal: a region packet is reviewed and accepted as a REGION, so only rulings matter."""
    ruled = _ruling_for(repo_root, product, str(sha256).lower())
    if not ruled:
        return None
    verdict = str(ruled.get("ruling") or "")
    if verdict == RE_REVIEWED and str(ruled.get("by") or "").strip() and str(ruled.get("reason") or "").strip():
        return None
    return ruled if verdict else None


def candidate_eligibility(repo_root, product, path) -> dict:
    """{'eligible': bool, 'reasons': [..]} for this candidate FILE, joined live: its own marker, then the rulings keyed by its hash.

    Identical rejected bytes are ineligible under any new path or record; only a later explicit RE_REVIEWED ruling (with who and why) changes that."""
    reasons = []
    p = Path(path)
    if not p.is_file():
        return {"eligible": False, "reasons": [f"{path} is not a file"]}
    mark = read_marker(p)
    if mark:
        reasons.append(f"REGION_ONLY packet (authored sides {mark.get('authored_sides')})")
    sha = _sha256(p)
    ruled = _ruling_for(repo_root, product, sha)
    if ruled:
        verdict = str(ruled.get("ruling") or "")
        if verdict == RE_REVIEWED:
            if not (str(ruled.get("by") or "").strip() and str(ruled.get("reason") or "").strip()):
                reasons.append("RE_REVIEWED without who and why does not change the ruling")
        elif verdict:
            reasons.append(f"{verdict} ({ruled.get('label') or sha[:12]}): {ruled.get('basis', '')}".rstrip(": "))
    return {"eligible": not reasons, "reasons": reasons, "sha256": sha}


def sha_ruling_refusals(repo_root, product, sha256) -> list:
    """Reasons a hash is refused as a PRODUCTION input by the live rulings join alone (REGION_ONLY record, or the LAST ruling for these exact bytes).
    An unknown hash is NOT refused here (a stage legitimately consumes sources no preview ever recorded); identical rejected bytes are refused under any record."""
    sha = str(sha256).lower()
    reasons = []
    if sha_is_region_only(repo_root, product, sha):
        reasons.append("REGION_ONLY diagnostic packet (recorded by a preview of exactly these bytes)")
    ruled = _ruling_for(repo_root, product, sha)
    if ruled:
        verdict = str(ruled.get("ruling") or "")
        if verdict == RE_REVIEWED:
            if not (str(ruled.get("by") or "").strip() and str(ruled.get("reason") or "").strip()):
                reasons.append("RE_REVIEWED without who and why does not change the ruling")
        elif verdict:
            reasons.append(f"{verdict}: {ruled.get('basis', '')}".rstrip(": "))
    return reasons


def sha_ineligibility(repo_root, product, sha256) -> list:
    """Reasons this exact HASH may not be designated or promoted: unknown to every record, plus everything `sha_ruling_refusals` joins live."""
    sha = str(sha256).lower()
    known = False
    try:
        from factory.avatar import livepreview as lp
        known = any(str((r.get("identity") or {}).get("candidate_sha256", "")).lower() == sha for r in lp.previews(repo_root, product))
    except Exception:
        known = False
    reasons = []
    if not known and _ruling_for(repo_root, product, sha) is None:
        reasons.append(f"{sha[:12]} is unknown: no preview record and no ruling names these bytes for {product!r}")
    return reasons + sha_ruling_refusals(repo_root, product, sha)


def scan_directory(root, *, limit: int = 4000) -> list:
    """Paths under `root` that are REGION_ONLY packets (sidecar region-packet.json files and marked GLBs); bounded, read-only."""
    found, n = [], 0
    base = Path(root)
    if not base.is_dir():
        return found
    for p in sorted(base.rglob("*")):
        n += 1
        if n > limit:
            break
        if p.is_file() and (p.name == SIDECAR or p.suffix.lower() == ".glb") and read_marker(p):
            found.append(str(p))
    return found


def sha_is_region_only(repo_root, product, sha256) -> bool:
    """True when a recorded preview of this exact hash is a REGION_ONLY packet (live join over the preview ledger, then the candidate file)."""
    sha = str(sha256).lower()
    try:
        from factory.avatar import livepreview as lp
        records = lp.previews(repo_root, product)
    except Exception:
        return False
    for r in records:
        ident = r.get("identity") or {}
        if str(ident.get("candidate_sha256", "")).lower() != sha:
            continue
        if ident.get("incomplete_assembly"):
            return True
        cand = ident.get("candidate_path")
        if cand and read_marker(cand):
            return True
    return False
