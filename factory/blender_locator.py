"""Blender pin resolution and exact-version enforcement (AT-8).

The only Blender the factory will ever run is the one pinned in
config/factory.toml. There is deliberately no PATH lookup, no version
range, and no fallback: a missing executable or any version other than
the pinned one is a hard error naming expected vs found.
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "factory.toml"

_VERSION_RE = re.compile(r"^Blender\s+(\d+\.\d+\.\d+)", re.MULTILINE)
_HASH_RE = re.compile(r"^\s*build hash:\s*([0-9a-f]+)", re.MULTILINE)


class BlenderLocatorError(Exception):
    """The pinned Blender executable could not be verified."""


@dataclass(frozen=True)
class BlenderInfo:
    exe: Path
    version: str
    build_hash: str


def _run_version_probe(exe: Path) -> str:
    result = subprocess.run(
        [str(exe), "--version"],
        capture_output=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise BlenderLocatorError(
            f"pinned Blender at {exe} exited {result.returncode} on --version"
        )
    return result.stdout.decode("utf-8", errors="replace")


def load_blender_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> tuple[Path, str]:
    path = Path(config_path)
    try:
        config = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BlenderLocatorError(f"cannot read factory config at {path}: {exc}") from None
    except tomllib.TOMLDecodeError as exc:
        raise BlenderLocatorError(f"factory config at {path} is not valid TOML: {exc}") from None
    blender = config.get("blender")
    if not isinstance(blender, dict) or "exe" not in blender or "required_version" not in blender:
        raise BlenderLocatorError(
            f"factory config at {path} must define [blender] with 'exe' and 'required_version'"
        )
    return Path(blender["exe"]), str(blender["required_version"])


def locate_blender(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    *,
    version_probe: Callable[[Path], str] = _run_version_probe,
) -> BlenderInfo:
    """Resolve and verify the pinned Blender; hard-fail on any mismatch."""
    exe, required_version = load_blender_config(config_path)
    if not exe.is_file():
        raise BlenderLocatorError(
            f"pinned Blender executable not found at {exe} (required version {required_version}); "
            "install it at the pinned path — the factory never falls back to PATH"
        )
    output = version_probe(exe)
    version_match = _VERSION_RE.search(output)
    if version_match is None:
        raise BlenderLocatorError(
            f"could not parse a Blender version from --version output of {exe}; "
            f"output began: {output[:120]!r}"
        )
    found = version_match.group(1)
    if found != required_version:
        raise BlenderLocatorError(
            f"Blender version mismatch at {exe}: required exactly {required_version}, found {found}; "
            "the pin in config/factory.toml is authoritative"
        )
    hash_match = _HASH_RE.search(output)
    build_hash = hash_match.group(1) if hash_match else ""
    return BlenderInfo(exe=exe, version=found, build_hash=build_hash)
