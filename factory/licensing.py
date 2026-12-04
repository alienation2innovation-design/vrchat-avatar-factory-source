"""Licensing gate.

Any build input that references an external asset must name an asset ID
present in assets/REGISTRY.json with a complete commercial-license
record. The gate runs before Blender ever launches. M0 ships an empty
registry and a schema that cannot express file references, so every
reference is refused — this module is the enforcement point that later
milestones' licensed asset library plugs into.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY_PATH = REPO_ROOT / "assets" / "REGISTRY.json"

# Every license record must document where the asset came from, under what
# license, the purchase/permission record, and when.
REQUIRED_LICENSE_FIELDS = ("source", "license", "record", "date")


class LicensingError(Exception):
    """One or more asset references failed the licensing gate."""

    def __init__(self, errors: Iterable[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def load_registry(registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> dict:
    path = Path(registry_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LicensingError([f"asset registry not found at {path}"]) from None
    except json.JSONDecodeError as exc:
        raise LicensingError([f"asset registry at {path} is not valid JSON: {exc}"]) from None
    if not isinstance(data, dict) or not isinstance(data.get("assets"), dict):
        raise LicensingError([f"asset registry at {path} must be a JSON object with an 'assets' object"])
    return data


def check_asset_references(
    asset_ids: Iterable[str],
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
) -> None:
    """Refuse any asset reference lacking a complete license record.

    Returns None when every referenced asset is registered (the empty,
    fully-procedural case passes trivially). Raises LicensingError naming
    each offending asset and the registry path otherwise.
    """
    registry = load_registry(registry_path)
    assets = registry["assets"]
    path = Path(registry_path)
    errors = []
    for asset_id in asset_ids:
        entry = assets.get(asset_id)
        if entry is None:
            errors.append(
                f"asset '{asset_id}' has no license record in {path}; external assets are refused until registered"
            )
            continue
        if not isinstance(entry, dict):
            errors.append(f"asset '{asset_id}' record in {path} must be a JSON object")
            continue
        missing = [field for field in REQUIRED_LICENSE_FIELDS if not entry.get(field)]
        if missing:
            errors.append(
                f"asset '{asset_id}' license record in {path} is incomplete; missing: {', '.join(missing)}"
            )
    if errors:
        raise LicensingError(errors)
