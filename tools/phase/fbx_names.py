"""What a binary FBX file names, read from its bytes (no Blender, no Unity): used to refuse an export that lacks what the route binds by.

2026-11-19: the first export of the separate arm candidate (tag z4n) held the two meshes and NO skeleton.  Its armature object was saved hidden, a hidden object cannot
be selected, and the exporter exports the selection; nothing checked the file.  Unity's build then failed looking up a bone.  `missing_names` is that check."""
from __future__ import annotations

from pathlib import Path


def missing_names(fbx_path, names) -> list:
    """the names of `names` that do not occur in the file's bytes (object, bone and blend-shape names are stored as plain text in a binary FBX)"""
    data = Path(fbx_path).read_bytes()
    return [n for n in names if n.encode("utf-8") not in data]
