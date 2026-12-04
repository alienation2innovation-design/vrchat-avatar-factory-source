"""Read bone rest transforms and bind matrices straight out of a binary FBX.

WHY THIS IS NOT DONE BY IMPORTING THE FBX. The question this module
exists to answer is whether the FBX still carries the joint positions
Blender measured. Importing it back through Blender answers a different
question, because the importer applies its own axis conversion, unit
scaling and bone-length heuristics, and then the numbers you compare are
the importer's opinion rather than the file's contents. A byte reader
has no opinion.

It is also why this module reads `TransformLink` rather than deriving a
bind pose from the node hierarchy. `TransformLink` is the matrix the
exporter actually wrote for the cluster -- the inverse of it is what a
runtime uses to skin -- and a bind pose that disagrees with the rest
hierarchy is exactly the defect worth catching. Deriving one from the
other would make them agree by construction.

The FBX 7100/7400 binary layout, for the record, because the format is
undocumented and every reader rediscovers it:

    header      "Kaydara FBX Binary  " + 0x00 0x1a 0x00 + uint32 version
    record      EndOffset, NumProperties, PropertyListLen  (uint32 each,
                or uint64 each at version >= 7500)
                NameLen (uint8), Name
                properties, then nested records until EndOffset,
                closed by a null record of the same width as the header
                fields
    property    a one-byte type code then its payload; the lowercase
                array codes carry ArrayLength, Encoding, CompressedLength
                and are zlib-deflated when Encoding is 1

Names are stored REVERSED against their text form: the file holds
``LeftUpperArm\\x00\\x01Model`` where the ASCII dialect writes
``Model::LeftUpperArm``. Both spellings are accepted here, because a
reader that only knows one of them silently finds nothing and reports an
empty rig as a clean rig.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

#: Schema of the JSON this module emits.
SCHEMA = "af-fbx-bind/1"

_MAGIC = b"Kaydara FBX Binary  "

#: Property codes whose payload is a single scalar, and their struct
#: format. The remaining codes are handled individually.
_SCALAR = {
    b"Y": ("<h", 2),
    b"C": ("<?", 1),
    b"I": ("<i", 4),
    b"F": ("<f", 4),
    b"D": ("<d", 8),
    b"L": ("<q", 8),
}

#: Array property codes and the struct character of one element.
_ARRAY = {b"f": "f", b"d": "d", b"l": "q", b"i": "i", b"b": "?"}

_ELEMENT_SIZE = {"f": 4, "d": 8, "q": 8, "i": 4, "?": 1}


@dataclass
class Node:
    """One FBX record: a name, its property list, and its children."""

    name: str
    props: list = field(default_factory=list)
    children: list = field(default_factory=list)

    def find(self, name: str) -> Iterator["Node"]:
        """Yield every direct child with this name."""
        for child in self.children:
            if child.name == name:
                yield child

    def first(self, name: str) -> "Node | None":
        return next(self.find(name), None)


class FbxError(RuntimeError):
    """The file is not a binary FBX this reader can walk."""


def _read_property(buf: memoryview, pos: int) -> tuple[Any, int]:
    code = bytes(buf[pos:pos + 1])
    pos += 1
    if code in _SCALAR:
        fmt, size = _SCALAR[code]
        (value,) = struct.unpack_from(fmt, buf, pos)
        return value, pos + size
    if code in (b"S", b"R"):
        (length,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        raw = bytes(buf[pos:pos + length])
        return raw, pos + length
    if code in _ARRAY:
        element = _ARRAY[code]
        count, encoding, compressed = struct.unpack_from("<III", buf, pos)
        pos += 12
        payload = bytes(buf[pos:pos + compressed])
        pos += compressed
        if encoding == 1:
            payload = zlib.decompress(payload)
        expect = count * _ELEMENT_SIZE[element]
        if len(payload) < expect:
            raise FbxError(
                f"array property {code!r} promised {count} elements "
                f"({expect} bytes) and carries {len(payload)}")
        return list(struct.unpack_from(f"<{count}{element}", payload, 0)), pos
    raise FbxError(f"unknown FBX property code {code!r} at byte {pos - 1}")


def _read_node(buf: memoryview, pos: int, wide: bool) -> tuple[Node | None, int]:
    fmt = "<QQQ" if wide else "<III"
    width = 24 if wide else 12
    end, num_props, _prop_len = struct.unpack_from(fmt, buf, pos)
    pos += width
    (name_len,) = struct.unpack_from("<B", buf, pos)
    pos += 1
    if end == 0 and num_props == 0 and name_len == 0:
        return None, pos  # the null record that closes a child list
    name = bytes(buf[pos:pos + name_len]).decode("utf-8", "replace")
    pos += name_len

    node = Node(name=name)
    for _ in range(num_props):
        value, pos = _read_property(buf, pos)
        node.props.append(value)

    while pos < end:
        child, pos = _read_node(buf, pos, wide)
        if child is None:
            break
        node.children.append(child)
    return node, end


def parse(path: str | Path) -> tuple[Node, int]:
    """Return the root node of *path* and the file's FBX version."""
    data = Path(path).read_bytes()
    if not data.startswith(_MAGIC):
        raise FbxError(f"{path} does not begin with the binary FBX magic")
    (version,) = struct.unpack_from("<I", data, 23)
    wide = version >= 7500
    buf = memoryview(data)
    root = Node(name="")
    pos = 27
    while pos < len(data) - (24 if wide else 12):
        node, pos = _read_node(buf, pos, wide)
        if node is None:
            break
        root.children.append(node)
    return root, version


# --------------------------------------------------------------------- names


def _plain(raw: Any) -> str:
    """The bare object name, with either name/class spelling removed."""
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", "replace")
    else:
        text = str(raw)
    if "\x00\x01" in text:  # binary dialect: Name \0 \1 Class
        return text.split("\x00\x01", 1)[0]
    if "::" in text:  # ascii dialect: Class::Name
        return text.split("::", 1)[1]
    return text


# ---------------------------------------------------------------- properties


def _properties70(node: Node) -> dict:
    """The `Properties70` block of *node* as a plain mapping."""
    out: dict = {}
    block = node.first("Properties70")
    if block is None:
        return out
    for prop in block.find("P"):
        if not prop.props:
            continue
        key = _plain(prop.props[0])
        values = [v for v in prop.props[4:]]
        out[key] = values[0] if len(values) == 1 else values
    return out


# --------------------------------------------------------------------- model


def models(root: Node) -> dict:
    """Every `Model` object, keyed by id.

    The returned rows carry the node's own local transform channels. A
    channel that the exporter left at its default is ABSENT from
    `Properties70` and is reported here as absent rather than as zero,
    because "the exporter wrote 0" and "the exporter wrote nothing" are
    different facts and only one of them survives a round trip.
    """
    objects = root.first("Objects")
    if objects is None:
        raise FbxError("no Objects node: this is not an FBX scene")
    out = {}
    for node in objects.find("Model"):
        if len(node.props) < 3:
            continue
        ident = node.props[0]
        props = _properties70(node)
        out[ident] = {
            "name": _plain(node.props[1]),
            "kind": _plain(node.props[2]),
            "lcl_translation": props.get("Lcl Translation"),
            "lcl_rotation": props.get("Lcl Rotation"),
            "lcl_scaling": props.get("Lcl Scaling"),
            "pre_rotation": props.get("PreRotation"),
        }
    return out


def connections(root: Node) -> dict:
    """child id -> EVERY parent id, for object-to-object connections.

    A list rather than a single id, because an object is connected to
    more than one thing: a bone is a child of its parent bone AND, in
    this exporter's output, of the scene root. Keeping only the last row
    read makes every bone a child of the root and reports a flat
    skeleton as a fact -- which is what the first version of this reader
    did, and a flat skeleton is precisely the defect a bind-pose check
    exists to catch.
    """
    block = root.first("Connections")
    if block is None:
        return {}
    out: dict = {}
    for row in block.find("C"):
        if len(row.props) < 3:
            continue
        kind = row.props[0]
        kind = kind.decode() if isinstance(kind, bytes) else str(kind)
        if kind != "OO":
            continue  # OP rows connect to a property, not to a parent
        out.setdefault(row.props[1], []).append(row.props[2])
    return out


def clusters(root: Node) -> dict:
    """Bone name -> the cluster's `Transform`/`TransformLink` matrices.

    `TransformLink` is the bone's world matrix AT BIND TIME; the skinning
    matrix a runtime builds is its inverse composed with the bone's
    animated world matrix. A rig whose TransformLink disagrees with the
    rest hierarchy deforms from a pose nobody authored, which is the
    whole reason this is read separately from `models()`.

    ONE BONE HAS ONE CLUSTER PER MESH, and in this lineage that is six
    -- body, two eyes, two tooth strips, tongue -- of which exactly one
    is ever non-empty. Taking whichever came last reports an EMPTY
    cluster for a fully skinned bone, so the rows are aggregated: the
    vertex counts sum, and a TransformLink that disagrees between two
    meshes is surfaced as `transform_link_disagreement` rather than
    silently resolved, because two meshes bound from different poses is
    a real defect and not a reporting choice.
    """
    objects = root.first("Objects")
    if objects is None:
        return {}

    out: dict = {}
    for node in objects.find("Deformer"):
        if len(node.props) < 3 or _plain(node.props[2]) != "Cluster":
            continue
        bone = _plain(node.props[1])
        link = node.first("TransformLink")
        transform = node.first("Transform")
        indexes = node.first("Indexes")
        count = (len(indexes.props[0])
                 if indexes and indexes.props else 0)
        link_values = link.props[0] if link and link.props else None
        row = out.setdefault(bone, {
            "transform_link": None, "transform": None,
            "vertex_count": 0, "clusters": 0, "non_empty_clusters": 0,
            "transform_link_disagreement": False,
        })
        row["clusters"] += 1
        row["vertex_count"] += count
        if count == 0:
            continue
        row["non_empty_clusters"] += 1
        if row["transform_link"] is None:
            row["transform_link"] = link_values
            row["transform"] = (transform.props[0]
                                if transform and transform.props else None)
        elif link_values != row["transform_link"]:
            row["transform_link_disagreement"] = True
    return out


# ------------------------------------------------------------------ geometry


def _matrix_translation(flat) -> list | None:
    """The translation column of a flat 16-double column-major matrix."""
    if not flat or len(flat) != 16:
        return None
    return [flat[12], flat[13], flat[14]]


def report(path: str | Path, wanted: list[str] | None = None) -> dict:
    """Everything this reader knows about *path*, as plain JSON data."""
    root, version = parse(path)
    every = models(root)
    links = connections(root)
    name_of = {i: row["name"] for i, row in every.items()}
    cluster = clusters(root)

    bones = {}
    for ident, row in every.items():
        if row["kind"] != "LimbNode":
            continue
        if wanted and row["name"] not in wanted:
            continue
        # The parent is the connected object that is itself a Model;
        # the scene root is in the same list and is not a bone.
        parent = next((p for p in links.get(ident, []) if p in name_of), None)
        entry = dict(row)
        entry["parent"] = name_of.get(parent)
        found = cluster.get(row["name"])
        if found:
            entry["bind"] = {
                "transform_link_translation":
                    _matrix_translation(found["transform_link"]),
                "transform_translation":
                    _matrix_translation(found["transform"]),
                "skinned_vertices": found["vertex_count"],
                "clusters": found["clusters"],
                "non_empty_clusters": found["non_empty_clusters"],
                "transform_link_disagreement":
                    found["transform_link_disagreement"],
            }
        else:
            # An UNCLUSTERED bone is reported, not dropped. A humanoid
            # bone with no cluster still maps in Unity and still moves
            # its children, and a reader that hides it turns a rigging
            # defect into a shorter list.
            entry["bind"] = None
        bones[row["name"]] = entry

    return {
        "schema": SCHEMA,
        "subject": str(path),
        "fbx_version": version,
        "counts": {
            "models": len(every),
            "limb_nodes": sum(1 for r in every.values()
                              if r["kind"] == "LimbNode"),
            "clusters": len(cluster),
            "reported": len(bones),
        },
        "bones": bones,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("fbx", help="binary FBX file to read")
    ap.add_argument("--bones", default="",
                    help="comma-separated bone names; default is every "
                         "LimbNode in the file")
    ap.add_argument("--out", default="", help="write JSON here")
    args = ap.parse_args(argv)

    wanted = [n for n in args.bones.split(",") if n] or None
    data = report(args.fbx, wanted)
    text = json.dumps(data, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
        print(json.dumps({"wrote": args.out,
                          "counts": data["counts"]}, indent=1))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
