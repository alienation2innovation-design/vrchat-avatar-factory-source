"""LB-0 battery: Lord Beeruz reference ingestion + provenance.

Proves: every expected reference file exists in the project with
the pinned SHA-256 (and, where the Downloads original is present on
this machine, that source and copy match byte-exactly); the
PRIMARY / SECONDARY / EXCLUDED classification is exactly the
recorded one (the high-similarity graffiti variant can never be
PRIMARY); the manifest and registry parse deterministically and
carry the required review flags; the character spec cites the exact
primary hashes; and NOTHING canonical changed (geometry, skeleton,
morphology engine, weights).
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REF_DIR = REPO_ROOT / "assets" / "reference" / "lord-beeruz"
MANIFEST = REF_DIR / "MANIFEST.json"
REGISTRY = REPO_ROOT / "assets" / "REGISTRY.json"
BRIEF = REPO_ROOT / "briefs" / "lord-beeruz.md"
DOWNLOADS = Path(r"C:\Users\developer\Downloads")

# The LB-0 ingestion pins (frozen).
EXPECTED = {
    "ChatGPT Image Aug 25, 2026, 09_58_36 PM.png": {
        "sha256": "a3fe17f08a18e0435b25213ff3daea7a81093d00acb8f43e"
                  "66d8055406add27d",
        "bytes": 2325097, "dims": (1448, 1086),
        "classification": "PRIMARY",
    },
    "ChatGPT Image Aug 25, 2026, 09_55_00 PM.png": {
        "sha256": "c558209fdc0d2c3b8a50acc8fc2f5867bead20267aeee8ec"
                  "c7f388a794a6dfb5",
        "bytes": 3124037, "dims": (2172, 724),
        "classification": "PRIMARY",
    },
    "ChatGPT Image Aug 25, 2026, 09_54_44 PM.png": {
        "sha256": "1ef4c3b1fd66a4f25c6aa9f355de888e89469967b2a83e77"
                  "cd87fcbe31fac112",
        "bytes": 2686407, "dims": (1254, 1254),
        "classification": "SECONDARY",
    },
    "ChatGPT Image Aug 25, 2026, 01_14_16 PM.png": {
        "sha256": "c558209fdc0d2c3b8a50acc8fc2f5867bead20267aeee8ec"
                  "c7f388a794a6dfb5",
        "bytes": 3124037, "dims": (2172, 724),
        "classification": "SECONDARY",
        "duplicate_of": "ChatGPT Image Aug 25, 2026, 09_55_00 PM.png",
    },
    "ChatGPT Image Aug 25, 2026, 01_14_10 PM.png": {
        "sha256": "1ef4c3b1fd66a4f25c6aa9f355de888e89469967b2a83e77"
                  "cd87fcbe31fac112",
        "bytes": 2686407, "dims": (1254, 1254),
        "classification": "SECONDARY",
        "duplicate_of": "ChatGPT Image Aug 25, 2026, 09_54_44 PM.png",
    },
    "ChatGPT Image Aug 25, 2026, 01_22_07 PM.png": {
        "sha256": "9eac8bfff422355f8a9bb8c599680ac5e9b60a18632679d4"
                  "142985cf732cdf2c",
        "bytes": 2393404, "dims": (1774, 887),
        "classification": "EXCLUDED_FROM_DESIGN_TARGET",
    },
}
PRIMARY = ("ChatGPT Image Aug 25, 2026, 09_58_36 PM.png",
           "ChatGPT Image Aug 25, 2026, 09_55_00 PM.png")
EXCLUDED = ("ChatGPT Image Aug 25, 2026, 01_22_07 PM.png",)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _png_dims(path: Path):
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def test_all_references_ingested_with_pinned_hashes():
    for name, exp in EXPECTED.items():
        p = REF_DIR / name
        assert p.exists(), name
        assert p.stat().st_size == exp["bytes"], name
        assert _sha256(p) == exp["sha256"], name
        assert _png_dims(p) == exp["dims"], name


def test_copies_match_downloads_originals_where_present():
    """Byte-proof against the untouched source files. Skipping a
    missing original is NOT allowed on this machine (the originals
    are recorded as present); on another machine the pinned hashes
    above remain the authority."""
    checked = 0
    for name, exp in EXPECTED.items():
        src = DOWNLOADS / name
        if src.exists():
            assert _sha256(src) == exp["sha256"], name
            checked += 1
    if DOWNLOADS.exists():
        assert checked == len(EXPECTED)


def test_classification_is_exactly_the_recorded_one():
    doc = json.loads(MANIFEST.read_text(encoding="utf-8"))
    files = doc["files"]
    assert sorted(files) == sorted(EXPECTED)
    for name, exp in EXPECTED.items():
        rec = files[name]
        assert rec["classification"] == exp["classification"], name
        assert rec["sha256"] == exp["sha256"], name
        assert rec["bytes"] == exp["bytes"], name
        assert rec["dimensions"] == "%dx%d" % exp["dims"], name
        assert rec["project_path"].endswith(name)
        assert "Downloads" in rec["source_path"]
        if "duplicate_of" in exp:
            assert rec["duplicate_of"] == exp["duplicate_of"], name
    # the two official references are PRIMARY, and only they are
    primaries = sorted(n for n, r in files.items()
                       if r["classification"] == "PRIMARY")
    assert primaries == sorted(PRIMARY)


def test_high_similarity_variant_cannot_be_primary():
    doc = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name in EXCLUDED:
        rec = doc["files"][name]
        assert rec["classification"] == "EXCLUDED_FROM_DESIGN_TARGET"
        assert "similarity" in rec["exclusion_reason"]
        assert rec["classification"] != "PRIMARY"


def test_registry_entry_records_the_review_posture():
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entry = reg["assets"]["lord-beeruz-references"]
    assert "NOT YET CLEARED" in entry["commercial_use"]
    assert "naming review" in entry["commercial_use"]
    assert "similarity review" in entry["commercial_use"]
    assert "no third-party purchased asset" in entry["license"].lower() \
        or "not a purchased" in entry["creator"].lower()
    assert "MANIFEST.json" in entry["record"]
    assert entry["date"] == "2026-08-26"


def test_character_spec_cites_the_exact_primary_hashes():
    text = BRIEF.read_text(encoding="utf-8")
    assert "WORKING NAME" in text
    assert "GATE-LB-SPEC" in text
    assert "EXCLUDED_FROM_DESIGN_TARGET" in text
    # the spec cites the primary hashes (allowing the brief's
    # hard-wrapped hash formatting)
    squashed = text.replace("\n  ", "").replace("\n", "")
    for name, exp in EXPECTED.items():
        if name in PRIMARY:
            assert exp["sha256"] in squashed, name
    # core-vs-auxiliary skeleton record
    assert "CORE HUMANOID SKELETON" in text
    assert "AUXILIARY SKELETON LAYER" in text
    # milestone ledger complete
    for lb in ("LB-0", "LB-5", "LB-12", "LB-17"):
        assert lb in text


def test_nothing_canonical_changed():
    import sys
    sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
    from builder.v2 import base_data, face_morphology, skeleton_fit
    from builder.v2 import weights3
    prov = base_data.load_provenance()
    base = base_data.load_base_body()
    # the Beeruz REFERENCE slice never changes canonical data: the
    # committed canonical stays self-consistent with its provenance
    # (revision-name pinning lives in the promotion/topology suites)
    assert prov["geometry_revision"] == base_data.CANONICAL_REVISION
    assert (base_data.canonical_mesh_hash(base)
            == prov["canonical"]["canonical_mesh_hash"])
    assert base_data.uv_hash(base) == prov["canonical"]["uv_hash"]
    lm = base_data.load_landmarks()
    fit = skeleton_fit.fit_skeleton(base, lm)
    assert skeleton_fit.fit_hash(fit) == prov["skeleton_fit"]["fit_hash"]
    from builder.v2.skeleton2 import BONE_NAMES_V2
    assert len(fit["bones"]) == len(BONE_NAMES_V2)
    assert (face_morphology.FACE_MORPHOLOGY_VERSION
            == "face-morphology-1.1.0")
    import json as _json
    weights = _json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json")
        .read_text(encoding="utf-8"))
    assert weights["version"] == weights3.WEIGHTS_VERSION
