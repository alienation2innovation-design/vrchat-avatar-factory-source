"""Sibling ORDER in the built avatar, read off the prefab Unity saved.

`factory/qa/armgates.py` gate `arm_chain_is_first_child_in_built_avatar`
reads `arms_unity.humanoid_child_order`. Until this module existed
NOTHING WROTE THAT KEY -- not `unity/`, not `tools/af/`, not `factory/`
-- so the gate returned `None` and read UNMEASURED, which was honest and
was not PASS. The rule it enforces is
`contracts/vrchat/rules-2026-09-03.json` rules[241] and rules[242],
confidence OFFICIAL, quoting VRChat verbatim: *"LowerArm is not first
child of UpperArm or Hand is not first child of LowerArm: you may have
problems with Forearm rotations."*

WHY THE PREFAB AND NOT THE FBX, which is the entire point. On candidate
4.11 the FBX was CORRECT -- its Connections records list LowerArm and
Hand first -- and the BUILT avatar violated the rule on all four joints,
because Unity's importer re-sorts sibling transforms ALPHABETICALLY and
`LeftElbowContactU`, `LeftElbowSupport` and `LeftElbowContactL` sort
ahead of the chain. A producer that parsed the exporter would have
reported a clean pass on the avatar Gary wore.

`unity/bridge/Save.cs` writes the prefab with
`PrefabUtility.SaveAsPrefabAssetAndConnect` after
`unity/bridge/Assemble.cs` has instantiated the imported model and
UNPACKED it completely, so the saved YAML carries the whole hierarchy as
Unity imported it -- ordered `m_Children` and all -- and it is the thing
the bundle is built from. That makes the ordering readable host-side,
with no Unity process and no Blender.

WHAT THIS DOES NOT DO, stated rather than discovered later:

  * It does not read the AssetBundle (`.vrca`). A built bundle is a
    packed binary and nothing here parses one; the prefab is the
    sanctioned substitute BECAUSE it is the thing the bundle is built
    from, and a run that has no prefab reports nothing.
  * It does not read a BINARY-serialised prefab. A project whose asset
    serialisation is not "Force Text" writes an unreadable `.prefab`,
    and this refuses instead of guessing.
  * It does not resolve a prefab that is still an INSTANCE of another
    prefab (`PrefabInstance`, class 1001). The child lists of such a
    hierarchy live in the source asset plus a modification list, and
    reconstructing them here would be a second implementation of
    Unity's own merge.
  * It never invents an ordering. Every path above ends in
    `recorded: false` with a reason, the fact key is then ABSENT, and
    the gate reads UNMEASURED -- which is not PASS.

    python -m factory.qa.armchildorder --prefab <Avatar.prefab>
        [--assemble <assemble-report.json>] --out <arm-child-order.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

SCHEMA = "af-arm-child-order/1"

#: Unity class ids. 1 is GameObject (which carries the NAME), 4 is
#: Transform and 224 RectTransform (which carry the ORDER).
CLASS_GAMEOBJECT = 1
CLASS_TRANSFORM = (4, 224)
CLASS_PREFAB_INSTANCE = 1001

#: The four parents rules[241]/[242] bind, and what each must list
#: first. Nothing else in the rig is the rule's business.
ARM_PARENTS = ("LeftUpperArm", "LeftLowerArm",
               "RightUpperArm", "RightLowerArm")

_DOC = re.compile(r"^--- !u!(\d+) &(-?\d+)", re.M)
_FILEID = re.compile(r"\{fileID:\s*(-?\d+)")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _unquote(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def parse_hierarchy(text):
    """Every transform in a text prefab, with its ordered children.

    Returns `(nodes, problems)`. `nodes` maps a Transform's fileID to
    `{"name", "children": [fileID, ...], "father": fileID | None}` --
    `children` in the ORDER Unity serialised them, which is the order
    the importer produced and the order the rule is about.
    """
    problems = []
    if not text.lstrip().startswith("%YAML"):
        return {}, ["the file does not begin with %YAML: Unity wrote it "
                    "in BINARY serialisation, and nothing here parses "
                    "that. Set the project to Force Text or export the "
                    "hierarchy from the bridge"]

    marks = [(m.start(), int(m.group(1)), int(m.group(2)))
             for m in _DOC.finditer(text)]
    if not marks:
        return {}, ["the file carries no `--- !u!<class> &<fileID>` "
                    "documents: this is not a Unity text asset"]

    names, transforms = {}, {}
    for index, (start, class_id, anchor) in enumerate(marks):
        end = marks[index + 1][0] if index + 1 < len(marks) else len(text)
        body = text[start:end]
        if class_id == CLASS_PREFAB_INSTANCE:
            problems.append(
                "the asset carries a PrefabInstance (fileID %d): its "
                "child lists live in another asset plus a modification "
                "list, and merging those here would be a second "
                "implementation of Unity's own" % anchor)
            continue
        if class_id == CLASS_GAMEOBJECT:
            match = re.search(r"^\s{1,2}m_Name:(.*)$", body, re.M)
            if match:
                names[anchor] = _unquote(match.group(1))
            continue
        if class_id not in CLASS_TRANSFORM:
            continue

        # LINE BY LINE, because `m_Children:` is a BLOCK. Its entries
        # are `  - {fileID: N}` at the SAME indent as the key, so a
        # regex that stops at "the next line beginning with a non-space
        # at this indent" stops at the first entry and returns an empty
        # list -- which reads as "this bone has no children" and lets
        # every ordering violation through.
        owner = father = None
        children, in_children = [], False
        for line in body.splitlines():
            key = re.match(r"^\s{1,2}(m_GameObject|m_Father|m_Children):"
                           r"(.*)$", line)
            if key:
                name, rest = key.group(1), key.group(2)
                in_children = False
                if name == "m_GameObject":
                    found = _FILEID.search(rest)
                    owner = int(found.group(1)) if found else None
                elif name == "m_Father":
                    found = _FILEID.search(rest)
                    father = int(found.group(1)) if found else None
                else:
                    inline = list(_FILEID.finditer(rest))
                    if inline:
                        children = [int(m.group(1)) for m in inline]
                    else:
                        in_children = True     # a block follows, or `[]`
                continue
            if in_children:
                stripped = line.strip()
                if stripped.startswith("-"):
                    found = _FILEID.search(stripped)
                    if found:
                        children.append(int(found.group(1)))
                    continue
                in_children = False

        transforms[anchor] = {
            "gameobject": owner,
            "children": children,
            "father": father,
        }

    nodes = {}
    for anchor, row in transforms.items():
        nodes[anchor] = {
            "name": names.get(row["gameobject"]),
            "children": row["children"],
            "father": row["father"],
        }
    return nodes, problems


def _named(nodes, name):
    return [a for a, row in nodes.items() if row["name"] == name]


def child_order(text, parents=ARM_PARENTS):
    """Ordered child NAMES for each named parent, or nothing at all.

    A parent that is absent, duplicated, or whose child transform has no
    resolvable name is reported as a problem and leaves the whole result
    UNRECORDED: a partial ordering read as a full one is how three of
    four joints pass while the fourth is never looked at.
    """
    nodes, problems = parse_hierarchy(text)
    if not nodes:
        return {"schema": SCHEMA, "recorded": False,
                "why": "; ".join(problems) or "no transforms were found",
                "problems": problems}

    rows = {}
    for parent in parents:
        anchors = _named(nodes, parent)
        if not anchors:
            problems.append("no transform named %r is present in the "
                            "asset" % parent)
            continue
        if len(anchors) > 1:
            problems.append(
                "%d transforms are named %r: which one the humanoid "
                "Avatar maps is not decidable from names alone, and "
                "guessing would answer the rule about the wrong bone"
                % (len(anchors), parent))
            continue
        children = []
        for child in nodes[anchors[0]]["children"]:
            row = nodes.get(child)
            if row is None or row["name"] is None:
                problems.append(
                    "a child transform of %r (fileID %d) has no "
                    "resolvable name, so its position in the order "
                    "cannot be read" % (parent, child))
                children = None
                break
            children.append(row["name"])
        if children is None:
            continue
        rows[parent] = children

    if problems or len(rows) != len(parents):
        return {"schema": SCHEMA, "recorded": False,
                "why": "; ".join(problems),
                "problems": problems,
                "partial_child_order": rows}
    return {"schema": SCHEMA, "recorded": True,
            "transforms_parsed": len(nodes),
            "humanoid_child_order": rows,
            "mapping": ("transform name; the prefab Unity saved after "
                        "unpacking the imported model, which is the "
                        "hierarchy the bundle is built from"),
            "problems": []}


def measure(prefab_path, parents=ARM_PARENTS):
    """Read one prefab from disk and report its ordering, or why not."""
    path = Path(prefab_path)
    if not path.is_file():
        return {"schema": SCHEMA, "recorded": False,
                "why": "no prefab at %s: the built avatar was not read, "
                       "which is UNMEASURED and is not PASS" % path,
                "problems": ["the prefab is absent"]}
    out = child_order(path.read_text(encoding="utf-8", errors="replace"),
                      parents=parents)
    out["source"] = {"path": str(path), "sha256": _sha256(path)}
    return out


def prefab_from_manifest(manifest, repo_root=None):
    """Resolve `unity.prefab` against `unity.project` (ruling 6).

    Ruling 6 says to carry `unity.prefab` into the REAL gate run rather
    than hand-typing a path, so the thing evaluated is the hierarchy
    Unity will actually package. Returns `(path, why)`; `path` is None
    when the manifest does not declare one, and `why` then says so in
    the words the report will print.
    """
    unity = (manifest or {}).get("unity") or {}
    project, prefab = unity.get("project"), unity.get("prefab")
    if not prefab:
        return None, ("the manifest declares no unity.prefab, so there is "
                      "no built hierarchy to read. The FBX is not a "
                      "substitute: on candidate 4.11 the FBX was CORRECT "
                      "and the built avatar violated the rule on all four "
                      "joints")
    if not project:
        return None, ("the manifest declares unity.prefab but no "
                      "unity.project, so the prefab path cannot be "
                      "resolved to a file")
    base = Path(repo_root) if repo_root else Path(".")
    return base / project / prefab, None


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m factory.qa.armchildorder")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prefab",
                        help="the .prefab Unity saved (unity.prefab in "
                             "the manifest), NOT the FBX")
    source.add_argument("--manifest",
                        help="an avatar build manifest; unity.prefab is "
                             "resolved against unity.project, so the real "
                             "gate run reads the hierarchy Unity packages")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.manifest:
        manifest = json.loads(
            Path(args.manifest).read_text(encoding="utf-8"))
        prefab, why = prefab_from_manifest(manifest, args.repo_root)
        if prefab is None:
            result = {"schema": SCHEMA, "recorded": False, "why": why,
                      "problems": [why],
                      "manifest": {"path": str(args.manifest)}}
            target = Path(args.out)
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(result, indent=1, sort_keys=True)
                             + chr(10))
            print("UNMEASURED:", why)
            print("->", target)
            return 1
    else:
        prefab = args.prefab

    result = measure(prefab)
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(result, indent=1, sort_keys=True) + chr(10))

    if not result.get("recorded"):
        print("UNMEASURED:", result.get("why"))
        print("->", target)
        return 1
    for parent, children in sorted(result["humanoid_child_order"].items()):
        print("%-16s %s" % (parent, ", ".join(children)))
    print("->", target)
    return 0


if __name__ == "__main__":                                # pragma: no cover
    raise SystemExit(main())
