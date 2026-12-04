"""The selected Lord Beeruz neural head, resolved BY HASH.

Gary selected N3-S1 as the champion on 2026-08-29 (GATE-N3-CHAMPION).
This module is the machine-readable half of that decision.

WHY A HASH AND NOT A PATH
    `builds/` is gitignored in its entirety, so no candidate mesh is in
    version control. A path is therefore not a durable identity: the
    same path can hold different bytes on two machines, or nothing at
    all. Every consumer here resolves the champion by SHA-256 and
    REFUSES a file whose bytes do not match, so a wrong or moved mesh
    is a loud failure rather than a quiet substitution.

WHY LOSING THE FILE IS SURVIVABLE
    The bytes are reproducible from tracked code. Wave N3 demonstrated
    this twice, across sessions and without either result being
    designed to prove it: `N3-M0` reproduced N2-C's mesh exactly, and
    `N3-S0` reproduced N1-B's mesh exactly from a RECONSTRUCTED recipe
    whose original run never recorded its conditioning hashes. So the
    recipe recorded below is not documentation, it is the backup.

WHAT THIS MODULE MAY NEVER DO
    It never writes, never moves and never rewrites a candidate. The
    champion mesh is read-only to the entire factory.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

CHAMPION_RECORD_VERSION = "afgen-champion-1.0.0"

#: The Lead-owned vault. Written once at N4 phase 0, read-only after.
#: The generating lane's own namespace is NOT a valid source: a lane
#: namespace belongs to the lane that created it.
VAULT = "builds/_review/afgen-n4-champion"

REPO_ROOT = Path(__file__).resolve().parents[2]


class ChampionError(RuntimeError):
    """A refusal: the bytes on disk are not the champion's."""


#: GATE-N3-CHAMPION, Gary Barrios, 2026-08-29. The production head
#: source unless N4 discovers a genuinely fatal defect.
CHAMPION = {
    "id": "N3-S1",
    "role": "CHAMPION",
    "gate": "GATE-N3-CHAMPION",
    "selected_by": "Gary Barrios",
    "selected_utc": "2026-08-29",
    "sha256": ("842a4052208e0475e4396ac46ce5351dbeaaec44d6fef9c9b87d0f"
               "71d42f9838"),
    "bytes": 25844824,
    "vault_glb": f"{VAULT}/N3-S1.glb",
    "vault_record": f"{VAULT}/N3-S1.json",
    "vertices": 717873,
    "faces": 1435794,
    "recipe_id": "S0-hires-single",
    "seed": 20260829,
    "generator_params": {
        "guidance_scale": 5.0,
        "mc_algo": "mc",
        "num_chunks": 20000,
        "octree_resolution": 512,
        "steps": 50,
    },
    "conditioning": "SHEET_CLOSEUP alone, native 425x460, alpha-cut, "
                    "no canvas -- the single-view recipe. The `left` "
                    "profile slot is ABSENT, which is what wave N3 "
                    "measured to be the difference between a hollow "
                    "shell and a solid.",
    "solidity": {
        "mean_wall_from_volume_mm": 38.436,
        "thin_area_fraction": 0.16043378964762625,
        "ear_band_thin_share": 0.07881522076755544,
    },
    "known_defects": {
        "detached_components": 9,
        "degenerate_faces": 20,
        "boundary_edges": 0,
        "is_watertight": False,
        "note": "boundary_edges is 0, so there are NO HOLES to repair. "
                "The cleanup job is culling provably-loose components "
                "and dropping exactly-degenerate faces, nothing more.",
    },
    "frame": "STATED, NOT MEASURED: front -Y, up +Z, recorded as "
             "STATED_BY_OPERATOR. Scale rests on the procedural head "
             "height assumption. Registration against the carrier is "
             "therefore a MEASURED step that must fail closed, never "
             "an assumption carried forward.",
}

BACKUP = {
    "id": "N3-R1",
    "role": "BACKUP",
    "sha256": ("d135722a27508684eee71ee424ce5cf98208d66051d7270c2acc61"
               "bacf545038"),
    "vault_glb": f"{VAULT}/N3-R1.glb",
    "vault_record": f"{VAULT}/N3-R1.json",
    "vertices": 377294,
    "faces": 754596,
    "recipe_id": "R2-hires-front-only",
    "seed": 20260830,
    "solidity": {
        "mean_wall_from_volume_mm": 46.2208,
        "thin_area_fraction": 0.0286,
        "ear_band_thin_share": 0.0331,
    },
    "why_not_champion": "measurably the most solid mesh this project "
                        "has produced, and it failed acceptance "
                        "criterion 4 on one detached component "
                        "touching the muzzle zone. Gary chose N3-S1 "
                        "on the pictures; this is the fallback if N4 "
                        "finds a fatal defect in that choice.",
}

PREVIOUS_BASELINE = {
    "id": "N2-C",
    "role": "PREVIOUS_NEURAL_BASELINE",
    "sha256": ("eff301a85f32877418dc81ef548672f7c8ff3d3e5c35129bfd495"
               "22ce512ba47"),
    "why_it_is_here": "the N2 champion, and the before-column every N4 "
                      "board compares against. It is a MEMBRANE "
                      "(2V/A 3.197 mm, thin 0.8985) carrying eleven "
                      "detached components across the face zones.",
}

ALL = {entry["id"]: entry for entry in (CHAMPION, BACKUP, PREVIOUS_BASELINE)}


def file_sha256(path) -> str:
    """SHA-256 of a file, read in chunks so a 25 MB mesh is cheap."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(entry_id: str = "N3-S1", *, repo_root=None) -> Path:
    """The vault path for `entry_id`, VERIFIED byte-for-byte.

    Raises rather than returning a path whose contents are wrong: a
    silently substituted oracle would produce a correctly-topologised
    head of the wrong character, which is the one failure mode of wave
    N4 that would not look like a failure.
    """
    entry = ALL.get(entry_id)
    if entry is None:
        raise ChampionError(
            f"{entry_id!r} is not a recorded champion entry; known: "
            f"{sorted(ALL)}")
    if "vault_glb" not in entry:
        raise ChampionError(
            f"{entry_id!r} is recorded for provenance only and has no "
            "vault copy")

    root = REPO_ROOT if repo_root is None else Path(repo_root)
    path = root / entry["vault_glb"]
    if not path.is_file():
        raise ChampionError(
            f"{entry_id}: {path} is absent. The vault is not in version "
            f"control; rebuild it from the generating lane, or "
            f"regenerate the mesh from the recipe recorded here "
            f"(recipe {entry.get('recipe_id')}, seed {entry.get('seed')}).")

    measured = file_sha256(path)
    if measured != entry["sha256"]:
        raise ChampionError(
            f"{entry_id}: {path} hashes {measured}, not the recorded "
            f"{entry['sha256']}. Refusing to hand out an unidentified "
            "mesh as the champion.")
    return path


def verify_vault(repo_root=None) -> dict:
    """Check every vaulted entry. Returns a per-id report; raises never."""
    report = {}
    for entry_id, entry in ALL.items():
        if "vault_glb" not in entry:
            report[entry_id] = {"vaulted": False,
                                "why": "provenance-only record"}
            continue
        try:
            path = resolve(entry_id, repo_root=repo_root)
        except ChampionError as exc:
            report[entry_id] = {"vaulted": True, "ok": False,
                                "problem": str(exc)}
        else:
            report[entry_id] = {"vaulted": True, "ok": True,
                                "path": str(path),
                                "sha256": entry["sha256"]}
    return report
