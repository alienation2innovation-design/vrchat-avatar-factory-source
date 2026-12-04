"""Humanoid mapping check on an imported FBX's `.meta` (host side, no Unity needed): the eye slots may hold only bones that are eyes.

The z2e import mapped LeftEye -> LeftEar1 and RightEye -> RightEar1 (Unity's automatic mapping on a skeleton with ear bones and no eye bones).  An ear bone in an eye slot makes every eye control (eye look, the VRChat eye settings, gaze tracking) move the ears.
Rules (avatar-agnostic; the product supplies nothing but the .meta):
  * LeftEye / RightEye / Jaw may be UNASSIGNED (anatomy absent: the slot stays empty until it exists);
  * a slot that is assigned must name a bone whose own name contains the slot's word (eye / jaw) and must not name an ear;
  * no bone is mapped to two slots.
    python -m tools.phase.humanoid_map_check <fbx .meta> [...]            exit 0 clean, 1 refused
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SLOT_WORD = {"LeftEye": "eye", "RightEye": "eye", "Jaw": "jaw"}


def mapping(meta_text):
    """[(humanName, boneName)] from the importer's humanDescription.human list."""
    out = []
    for m in re.finditer(r"-\s*boneName:\s*(\S+)\s*\n\s*humanName:\s*(\S+)", meta_text):
        out.append((m.group(2), m.group(1)))
    return out


def problems(meta_text):
    pairs = mapping(meta_text)
    out = []
    for human, bone in pairs:
        word = SLOT_WORD.get(human)
        if word is None:
            continue
        low = bone.lower()
        if "ear" in low and word == "eye":
            out.append("%s is mapped to the ear bone %s" % (human, bone))
        elif word not in low:
            out.append("%s is mapped to %s, which is not a %s bone" % (human, bone, word))
    seen = {}
    for human, bone in pairs:
        if bone in seen:
            out.append("bone %s fills two slots (%s and %s)" % (bone, seen[bone], human))
        seen[bone] = human
    return out


def main(argv=None):
    rc = 0
    for p in (argv if argv is not None else sys.argv[1:]):
        pr = problems(Path(p).read_text(encoding="utf-8"))
        print(p, "REFUSED: " + "; ".join(pr) if pr else "ok")
        rc |= bool(pr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
