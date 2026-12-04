"""Generate the Lord Z recovery manifest.

    python -m tools.af.recovery_manifest            # print the JSON
    python -m tools.af.recovery_manifest --write    # regenerate both files

The committed JSON is asserted byte-for-byte against `render()` by
`tests/unit/avatar/test_recovery_manifest.py`, so editing it by hand
names its own drift. Three details make that assertion hold and all
three are load-bearing:

    json.dumps(..., indent=2) + "\\n"     no sort_keys
    open(..., newline="\\n")              Path.write_text emits CRLF here
    build before emit                    a manifest that cannot be built
                                         is never written

This tool APPROVES NOTHING. It records what the repository's own files
say, classified by rule, with every row bound by SHA-256.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.avatar import recovery  # noqa: E402

JSON_PATH = Path("docs/r14/evidence/recovery/manifest.json")
MARKDOWN_PATH = Path("docs/r14/LORD-Z-RECOVERY-MANIFEST.md")

AVATAR_ID = "lord-z"

#: WHERE Lord Z's records live. This belongs to the tool, not to
#: factory/avatar/recovery.py: a module under factory/avatar that knows
#: one avatar's directory layout is a module that has to be edited for
#: the second avatar, and
#: test_nothing_avatar_specific_is_hardcoded_in_the_bridge refuses it.
#: The classifier is generic; only this block names Lord Z.
LORD_Z_SOURCES = recovery.Sources(
    chronicles=("lord-z", "lord-zyvrax"),
    pointer_files=(
        "builds/_work/lord-z-expedited/CURRENT-PC-MASTER.json",
        "builds/_work/lord-beeruz/CURRENT-PC-MASTER.json",
    ),
    verdict_roots=("builds/_work/lord-z-showcase",),
    frozen_roots=("builds/_work/lord-beeruz",),
    standalone_rejections=(
        "docs/r14/evidence/z28-arm-divergence/corrected-4.11/"
        "rejection-4.11.json",
    ),
    component_store="builds/_components/lord-z/lord-z-full-rebuild-v1",
    #: GATE-LB-VR1-VISUAL is bound to the SOURCE GLB's bytes. The
    #: master .blend is derived from it and inherits no verdict.
    approved_source_sha256=(
        "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037"),
    derived_artifact_sha256=(
        "7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5cf941ec03d1f"),
)


def manifest(repo_root=REPO_ROOT) -> dict:
    return recovery.build_manifest(repo_root, LORD_Z_SOURCES,
                                   avatar_id=AVATAR_ID)


def render(repo_root=REPO_ROOT) -> str:
    return json.dumps(manifest(repo_root), indent=2) + "\n"


def render_markdown(repo_root=REPO_ROOT) -> str:
    return recovery.render_markdown(manifest(repo_root))


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


def write(repo_root=REPO_ROOT) -> list:
    doc = manifest(repo_root)
    return [_write(repo_root / JSON_PATH, json.dumps(doc, indent=2) + "\n"),
            _write(repo_root / MARKDOWN_PATH, recovery.render_markdown(doc))]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="af-recovery-manifest",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true",
                        help="regenerate the committed manifest and report")
    args = parser.parse_args(argv)
    if args.write:
        for path in write():
            print(f"wrote {path.relative_to(REPO_ROOT).as_posix()}")
    else:
        sys.stdout.write(render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
