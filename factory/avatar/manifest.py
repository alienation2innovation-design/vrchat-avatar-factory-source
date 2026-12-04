"""The avatar build manifest: load it, and refuse it when it is wrong.

WHY THE REFUSAL IS STRICT

`additionalProperties: false` throughout, and a hard failure on an
unknown key. A manifest is the whole interface between "what this avatar
is" and "what the factory does", so a key the factory does not
understand is not a harmless extra -- it is an instruction that will be
silently dropped, and the operator will believe it was honoured.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

SCHEMA_VERSION = "0.1.0"
SCHEMA_FILE = f"avatar-build-manifest-{SCHEMA_VERSION}.schema.json"

_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")


class ManifestError(Exception):
    """A manifest that cannot be used, with every reason at once."""

    def __init__(self, path, problems) -> None:
        self.path = Path(path)
        self.problems = list(problems)
        super().__init__(
            f"{self.path}: " + "; ".join(self.problems))


def schema_path(repo_root: Path) -> Path:
    return Path(repo_root) / "schema" / SCHEMA_FILE


def manifest_path(repo_root: Path, avatar_id: str) -> Path:
    return Path(repo_root) / "manifests" / f"{avatar_id}.json"


def resolve_path(repo_root, value: str) -> Path:
    """A manifest path, resolved the way CLAUDE.md's "Runtime builds checkout
    ownership" rule says: the canonical main checkout owns the ONE runtime
    `builds/` tree, so a repo-relative `builds/...` value read from a linked
    worktree resolves beneath the canonical root, never beneath a
    worktree-local `builds/` (which splits live state). Absolute values and
    everything outside `builds/` resolve as before. Found 2026-11-03 when
    `finish-status lord-z` refused the product manifest from the worktree
    with every `builds/` source "does not exist" although all of them were
    present under the canonical root."""
    p = Path(value)
    if p.is_absolute():
        return p
    if p.parts and p.parts[0] == "builds":
        from factory.supervisor.lease import canonical_root
        return canonical_root(repo_root) / p
    return Path(repo_root) / p


def load(path, repo_root: Path) -> dict:
    """Read one manifest, validated against the schema on disk.

    Every problem is reported together. A manifest that reveals its
    faults one run at a time is a manifest that costs an operator four
    round trips to fix.
    """
    path = Path(path)
    problems: list[str] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ManifestError(path, [f"unreadable: {exc}"]) from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ManifestError(path, [f"not valid JSON: {exc}"]) from exc
    if not isinstance(data, dict):
        raise ManifestError(path, ["the manifest must be an object"])

    # A diagnostic-review artifact (viewer-only, unapproved) is not a manifest
    # for ANY af-avatar command: build, test, human-test, certify-release and
    # publish all load through here. See factory/limbs/armdiagnostic.py.
    from factory.limbs import armdiagnostic
    why = armdiagnostic.diagnostic_refusal(repo_root, data) or (
        "the manifest file lives in the diagnostic review tree" if armdiagnostic.is_diagnostic_path(str(path)) else None)
    if why:
        raise ManifestError(path, ["diagnostic review artifact, refused: " + why])

    schema = _schema(repo_root, problems)
    if schema is not None:
        problems.extend(_against_schema(data, schema))

    problems.extend(_semantic(data, path, repo_root))
    if problems:
        raise ManifestError(path, problems)
    return data


def _schema(repo_root: Path, problems: list) -> dict | None:
    target = schema_path(repo_root)
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except OSError:
        problems.append(f"schema missing: {target}")
    except json.JSONDecodeError as exc:
        problems.append(f"schema is not valid JSON: {exc}")
    return None


def _against_schema(data: dict, schema: dict) -> list:
    """Validate with jsonschema when it is installed, else structurally.

    The repo already depends on jsonschema for avatar specs. This does
    not *require* it, because a manifest that cannot be checked at all
    is worse than one checked for shape -- but it says which happened.
    """
    try:
        import jsonschema
    except ImportError:
        return _structural(data, schema)
    validator = jsonschema.Draft7Validator(schema)
    return [
        "/".join([str(p) for p in err.absolute_path]) + ": " + err.message
        if err.absolute_path else err.message
        for err in sorted(validator.iter_errors(data),
                          key=lambda e: list(e.absolute_path))
    ]


def _structural(data: dict, schema: dict) -> list:
    """Required keys and unknown keys, without jsonschema."""
    problems = []
    for key in schema.get("required", []):
        if key not in data:
            problems.append(f"missing required key: {key}")
    known = set(schema.get("properties", {}))
    for key in sorted(set(data) - known):
        problems.append(f"unknown key: {key}")
    problems.append(
        "NOTE: jsonschema is not installed, so only the top level was "
        "checked")
    return problems


def _semantic(data: dict, path: Path, repo_root: Path) -> list:
    """The rules a schema cannot state."""
    problems = []
    avatar = data.get("avatar") or {}
    avatar_id = avatar.get("id")

    if isinstance(avatar_id, str):
        if not _ID.match(avatar_id):
            problems.append(
                f"avatar.id {avatar_id!r} does not match the required "
                f"pattern")
        if avatar_id != path.stem:
            problems.append(
                f"avatar.id {avatar_id!r} does not match the filename "
                f"{path.stem!r} -- one avatar, one manifest, one name")

    version = data.get("manifest_version")
    if version is not None and version != SCHEMA_VERSION:
        problems.append(
            f"manifest_version {version!r} is not {SCHEMA_VERSION!r}")

    # Paths that must exist to mean anything. A manifest naming a source
    # asset that is not there is a build that fails 40 minutes in.
    for field, value in _declared_paths(data):
        if not resolve_path(repo_root, value).exists():
            problems.append(f"{field} does not exist: {value}")

    unity = data.get("unity") or {}
    project = unity.get("project")
    if isinstance(project, str):
        root = resolve_path(repo_root, project)
        if not (root / "Assets").is_dir():
            problems.append(
                f"unity.project is not a Unity project (no Assets/): "
                f"{project}")

    # A computed T-pose reference needs the bones it is computed from.
    # Refused here rather than in the Editor, forty minutes in.
    from factory.avatar import humanoid_reference
    problems.extend(humanoid_reference.manifest_problems(data))
    problems.extend(helper_constraint_problems(data))
    from factory.avatar import source_placement
    try:
        source_placement.validate(data, repo_root)
    except source_placement.PlacementError as exc:
        problems.append(str(exc))
    from factory.avatar import relay_blink
    try:
        relay_blink.validate(data, repo_root)
    except relay_blink.BlinkError as exc:
        problems.append(str(exc))
    return problems


def helper_constraint_problems(data: dict) -> list:
    """`rig.helper_constraints` rules the schema cannot state.

    * helper bones are unique: two constraints on one transform would fight,
      and the bridge would silently keep only the last;
    * an aim helper's bone, source and up_object are three DIFFERENT
      transforms: aiming at yourself, or taking your up vector from your aim
      target, is a degenerate frame the bridge would refuse forty minutes in;
    * a helper bone is never a humanoid-mapped bone: the retargeter owns
      those, and a constraint on one fights every animation.
    """
    problems = []
    rig = data.get("rig") or {}
    helpers = rig.get("helper_constraints") or []
    if not isinstance(helpers, list):
        return problems
    mapped = {}
    for row in rig.get("human_bones") or []:
        if isinstance(row, dict) and isinstance(row.get("bone"), str):
            mapped[row["bone"]] = row.get("human")
    seen = {}
    for i, h in enumerate(helpers):
        if not isinstance(h, dict):
            continue
        where = f"rig.helper_constraints[{i}]"
        bone = h.get("bone")
        if isinstance(bone, str):
            if bone in seen:
                problems.append(
                    f"{where}: helper bone {bone!r} is already declared at "
                    f"rig.helper_constraints[{seen[bone]}] -- one constraint "
                    f"per helper")
            else:
                seen[bone] = i
            if bone in mapped:
                problems.append(
                    f"{where}: helper bone {bone!r} is humanoid-mapped (as "
                    f"{mapped[bone]!r}); a constraint on a retargeted bone "
                    f"fights every animation")
        if h.get("kind") == "aim":
            source, up = h.get("source"), h.get("up_object")
            names = [("bone", bone), ("source", source), ("up_object", up)]
            if h.get("world_up") == "none":
                # a swing-only helper has no up object: two transforms
                names = names[:2]
            for a in range(len(names)):
                for b in range(a + 1, len(names)):
                    if (isinstance(names[a][1], str)
                            and names[a][1] == names[b][1]):
                        problems.append(
                            f"{where}: aim helper {names[a][0]} and "
                            f"{names[b][0]} are both {names[a][1]!r}; the aim "
                            f"frame needs three different transforms")
    return problems


def _declared_paths(data: dict):
    """Repo-relative inputs, as (field, value) pairs."""
    avatar = data.get("avatar") or {}
    for key in ("source_spec", "blend_source"):
        value = avatar.get(key)
        if isinstance(value, str):
            yield f"avatar.{key}", value
    sources = data.get("source_assets") or {}
    fbx = sources.get("fbx")
    if isinstance(fbx, str):
        yield "source_assets.fbx", fbx
    for index, texture in enumerate(sources.get("textures") or []):
        if isinstance(texture, str):
            yield f"source_assets.textures[{index}]", texture
    publish = data.get("publish") or {}
    thumbnail = publish.get("thumbnail")
    if isinstance(thumbnail, str):
        yield "publish.thumbnail", thumbnail


def _deep_merge(base: dict, override: dict) -> dict:
    """Override wins, except that dicts merge instead of replacing.

    A LIST replaces rather than concatenates. That is deliberate: the
    Android build sets `rig.disambiguate` to `[]` precisely because it
    needs to REMOVE the PC entries, and a merge that concatenated
    would make that impossible to express.
    """
    out = dict(base)
    for key, value in override.items():
        if (isinstance(value, dict)
                and isinstance(out.get(key), dict)):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def for_platform(data: dict, platform: str) -> dict:
    """Resolve `platform_builds.<platform>` onto the manifest.

    WHY OVERRIDES RATHER THAN A SECOND MANIFEST. The Android build
    differs from the PC build in a handful of places -- its source FBX,
    where it is assembled, the names of two meshes, and the shader its
    materials take. Everything else, including the entire humanoid bone
    map and every published field, must be the SAME, because the two
    bundles are one product sharing one blueprint id. A second manifest
    would let them drift apart silently; an override cannot.

    `pc` is the manifest as written, so the PC path is untouched.
    """
    if platform == "pc":
        return data
    builds = data.get("platform_builds") or {}
    override = builds.get(platform)
    if override is None:
        raise ManifestError(
            data.get("_path", "<manifest>"),
            [f"no platform_builds.{platform} is declared, so there is "
             f"nothing to build for {platform}"])
    merged = _deep_merge(data, override)
    merged["_platform"] = platform
    if "_path" in data:
        merged["_path"] = data["_path"]
    return merged
