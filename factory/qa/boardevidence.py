"""What a machine may prove about a board: that it was GENERATED.

A reported `sha256`, `bytes` or `camera_digest` field proves only that a
caller supplied text. So this module reads the render manifest, resolves
every image path inside the repository, recomputes each file's size and
digest from the ACTUAL BYTES, reads the target's and the candidate's
camera blocks separately, computes BOTH camera digests itself, and
requires them to be equal. `camera_digest` present is not proof of
matched cameras; two independently computed digests that agree is.

It also refuses a board that is not a comparison: the same image supplied
as both subjects, or one image reused across rows.

IT MAY NOT PROVE, SET OR INFER THAT ANYONE LOOKED AT ONE. There is no
`record_shown`, no `shown_to_gary`, and no evidence string a caller can
write that this module will treat as a human having seen an image. An
agent asserting that Gary saw something is the same agent whose
compliance the assertion would prove. Inline display is a Lead
responsibility enforced by the operating instructions; durable
acknowledgement, if it is ever needed, comes from a Gary-authenticated
ceremony.

The camera field set is the one `tools/af/board_compare.py:38-43`
compares between two boards. This module applies it WITHIN one board, to
the pair of subjects, which is the case nothing was checking.

TWO LEVELS, AND THIS IS THE SECOND ONE. `factory/qa/allowlist.py` governs
what is visible in ONE tile: one logical subject, never two. This module
governs the PAIR -- two tiles rendered in separate scenes, proved to have
gone through the same camera, the same resolution, the same treatment and
the same framing, and proved to be two different images. The target and
the candidate are never in one scene, so their comparability cannot be
assumed from having been rendered together; it has to be measured
afterwards, here.

A row also declares its TILE. A whole-character row shows the complete
assembled character; a `hand` row shows one hand. The old code hard-coded
"whole-character" and would have refused every legitimate detail board.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

MANIFEST_SCHEMA = "af-whole-character-board-manifest/1"

#: Compared elementwise after rounding, so float noise does not read as a
#: moved camera and a moved camera does not hide in float noise.
CAMERA_VECTORS = ("location", "rotation_euler", "target", "direction")
CAMERA_SCALARS = ("framing", "shading", "ortho_scale", "resolution")
POSITION_TOLERANCE = 1e-6

REQUIRED_SUBJECTS = ("meshy-target", "candidate")

#: Fields that must be identical between the two tiles of a pair. The
#: camera block already carries `framing`, `shading` and `resolution`, so
#: `camera_digest` covers those; `treatment` and `tile` are row-level and
#: are compared here.
PAIRED_FIELDS = ("treatment", "tile")

#: Which tiles a row may declare. Kept beside `allowlist.TILE_RULES` and
#: asserted equal by the tests, rather than imported, so that this module
#: stays readable on its own.
TILES = ("whole-character", "head", "body", "hand", "ear",
         "cross-section")


def _resolve(repo_root, relative):
    root = Path(repo_root).resolve()
    try:
        target = (root / str(relative)).resolve()
    except (OSError, ValueError):
        return None
    try:
        target.relative_to(root)
    except ValueError:
        return None
    return target


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _quantise(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value) / POSITION_TOLERANCE)
    if isinstance(value, (list, tuple)):
        return [_quantise(item) for item in value]
    return value


def camera_digest(block) -> str:
    """This process's own digest of one camera block.

    Computed here, from the block, for each subject separately. A
    `camera_digest` a caller wrote is never read.
    """
    if not isinstance(block, dict):
        raise ValueError("a camera block must be an object")
    missing = [name for name in CAMERA_VECTORS + CAMERA_SCALARS
               if name not in block]
    if missing:
        raise ValueError(f"the camera block is missing {missing}")
    payload = {name: _quantise(block[name])
               for name in CAMERA_VECTORS + CAMERA_SCALARS}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _check_subject(repo_root, row, name, problems, seen):
    subject = (row.get("subjects") or {}).get(name)
    if not isinstance(subject, dict):
        problems.append(
            f"{row.get('camera_id')}/{row.get('treatment')}: the row "
            f"declares no subject {name!r}")
        return None, None
    target = _resolve(repo_root, subject.get("path") or "")
    label = f"{row.get('camera_id')}/{row.get('treatment')} {name}"
    if target is None:
        problems.append(
            f"{label}: {subject.get('path')!r} must be inside the repository")
        return None, None
    if not target.is_file():
        problems.append(f"{label}: {subject.get('path')!r} does not exist")
        return None, None
    size = target.stat().st_size
    if size == 0:
        problems.append(f"{label}: {subject.get('path')!r} is empty")
        return None, None
    actual = _sha256_file(target)
    declared = subject.get("sha256")
    if declared and declared != actual:
        problems.append(
            f"{label}: recomputed {actual[:12]} does not match the declared "
            f"{str(declared)[:12]}")
    declared_bytes = subject.get("bytes")
    if declared_bytes is not None and int(declared_bytes) != size:
        problems.append(
            f"{label}: recomputed {size} bytes, not the declared "
            f"{declared_bytes}")
    key = str(target)
    if key in seen:
        problems.append(
            f"{label}: duplicated subject path {subject.get('path')!r}; it "
            f"is already used by {seen[key]}")
    else:
        seen[key] = label
    try:
        digest = camera_digest(subject.get("camera"))
    except ValueError as exc:
        problems.append(f"{label}: {exc}")
        digest = None
    return target, digest


def pair_refusals(target_tile, candidate_tile, *, repo_root,
                  label="") -> list:
    """Two SEPARATELY RENDERED tiles, checked for comparability, or [].

    Neither tile ever contained the other subject -- `allowlist` is what
    proves that, at render time, in the scene. What this proves is the
    other half: that the two were rendered the SAME WAY, and that they
    are two different images rather than one image named twice.

    Each tile is a dict with `subject`, `path`, `camera`, and optionally
    `sha256`, `bytes`, `treatment` and `tile`.
    """
    problems: list = []
    tiles = {"meshy-target": target_tile, "candidate": candidate_tile}
    declared = [str((t or {}).get("subject") or "") for t in
                (target_tile, candidate_tile)]
    if declared != list(REQUIRED_SUBJECTS):
        problems.append(
            f"{label}: a pair is one {REQUIRED_SUBJECTS[0]!r} tile and one "
            f"{REQUIRED_SUBJECTS[1]!r} tile; this pair declares {declared}")
        return problems

    seen: dict = {}
    paths, digests = [], []
    for name in REQUIRED_SUBJECTS:
        row = {"camera_id": label or "pair", "treatment":
               tiles[name].get("treatment"), "subjects": {name: tiles[name]}}
        path, digest = _check_subject(repo_root, row, name, problems, seen)
        paths.append(path)
        digests.append(digest)

    if all(paths) and paths[0] == paths[1]:
        problems.append(
            f"{label}: the same image was supplied as both target and "
            f"candidate; that is not a comparison")
    declared_digests = [str((t or {}).get("sha256") or "") for t in
                        (target_tile, candidate_tile)]
    if all(declared_digests) and declared_digests[0] == declared_digests[1]:
        problems.append(
            f"{label}: the two tiles declare one digest "
            f"{declared_digests[0][:12]}; they are the same image")
    if all(digests) and digests[0] != digests[1]:
        problems.append(
            f"{label}: the target and the candidate did not go through the "
            f"same camera")
    for field in PAIRED_FIELDS:
        values = [(t or {}).get(field) for t in (target_tile, candidate_tile)]
        if values[0] != values[1]:
            problems.append(
                f"{label}: the two tiles differ in {field}: {values[0]!r} "
                f"and {values[1]!r}; a pair is rendered the same way")
    return problems


def verify(required, manifest, *, repo_root, operation_id,
           candidate_sha256) -> list:
    """Every reason this board set is not usable evidence, or []."""
    if not isinstance(manifest, dict) \
            or manifest.get("schema") != MANIFEST_SCHEMA:
        return [f"this is not a board manifest; expected schema "
                f"{MANIFEST_SCHEMA}"]
    problems = []
    if manifest.get("operation_id") != operation_id:
        problems.append(
            f"this board set is from another operation "
            f"{manifest.get('operation_id')!r}; the current operation is "
            f"{operation_id!r}")
    if manifest.get("candidate_sha256") != candidate_sha256:
        problems.append(
            f"this board set is for another candidate "
            f"{str(manifest.get('candidate_sha256'))[:12]}; the current "
            f"operation is building {str(candidate_sha256)[:12]}")

    rows = manifest.get("rows")
    if not isinstance(rows, list):
        return problems + ["the manifest carries no rows"]

    produced = {(r.get("camera_id"), r.get("treatment")): r for r in rows
                if isinstance(r, dict)}
    for want in required or ():
        key = (want.get("camera_id"), want.get("treatment"))
        if key not in produced:
            problems.append(
                f"no board was produced for {key[0]}/{key[1]}")

    seen = {}
    for row in rows:
        if not isinstance(row, dict):
            problems.append("a row is not an object")
            continue
        label = f"{row.get('camera_id')}/{row.get('treatment')}"
        tile = row.get("tile", row.get("scope"))
        if tile not in TILES:
            problems.append(
                f"{label}: tile is {tile!r}; a row names one of {list(TILES)}")
        subjects = row.get("subjects")
        if not isinstance(subjects, dict):
            problems.append(f"{label}: the row declares no subjects")
            continue
        paths = []
        for name in REQUIRED_SUBJECTS:
            path, _digest = _check_subject(repo_root, row, name, problems,
                                           seen)
            paths.append(path)
        if not all(paths):
            continue
        # The pair is checked as a pair, by the same code any other
        # caller gets, so a board and a one-off comparison cannot drift
        # apart in what they consider comparable.
        pair = []
        for name in REQUIRED_SUBJECTS:
            tile_row = dict(subjects[name])
            tile_row.setdefault("subject", name)
            tile_row.setdefault("treatment", row.get("treatment"))
            tile_row.setdefault("tile", tile)
            pair.append(tile_row)
        problems.extend(
            p for p in pair_refusals(pair[0], pair[1], repo_root=repo_root,
                                     label=label)
            # the byte checks already ran above through _check_subject;
            # re-reporting them would double every message
            if "recomputed" not in p and "does not exist" not in p
            and "is empty" not in p and "duplicated subject path" not in p
            and "must be inside the repository" not in p)
    return problems


def require(required, manifest, **kwargs) -> dict:
    problems = verify(required, manifest, **kwargs)
    if problems:
        raise ValueError("; ".join(problems))
    return manifest
