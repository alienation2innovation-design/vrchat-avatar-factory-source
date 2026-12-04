"""Reproduce Lord Z's source-bound torso parameter contract."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from factory import source_authority  # noqa: E402
from factory.avatar import c5_torso, derivation_contract as DC  # noqa: E402
from factory.avatar import torso_source_parameters as SP  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / SP.PARAMETER_PATH))
    args = ap.parse_args(argv)
    authority = source_authority.resolve("lord-z", repo_root=REPO)
    contract = DC.load(repo_root=REPO, authority=authority)
    vertices, faces, colours = c5_torso.load_master(authority["glb_path"])
    vertices, faces, colours, registration = DC.register_and_weld_master(
        vertices, faces, colours, repo_root=REPO, authority=authority,
        contract=contract)
    document = SP.derive(
        vertices, faces, colours, source_sha256=authority["glb_sha256"],
        registration=registration,
        skin_mask=DC.skin_mask(colours, contract))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
