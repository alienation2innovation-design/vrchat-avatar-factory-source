"""G1 battery: DETECTIVE GUMBO GATOR reference ingestion + provenance.

Modelled on ``tests/unit/test_kairo_references.py``, which is the
canonical reference-ingest battery in this repo.

Proves: both reference files exist in the project at the pinned
SHA-256, size and pixel dimensions (and, where the Downloads
original is still on this machine, that source and copy match
byte-exactly through the name normalisation); the manifest
validates against ``schema/af-reference-manifest-1.schema.json``;
the PRIMARY / SECONDARY classification is exactly the recorded
one; the reference GENERATION id is recomputable from the
manifest's own hashes; a changed reference changes that id; the
registry and the licensing ledger carry the review posture; the
canon record cites the generation id, the digest and both hashes
and hands Gary an explicit ambiguity list; and neither the kairo
nor the lord-beeruz ingestion next door was disturbed.

Two assertions here have no counterpart in the kairo battery
because they pin properties this set has and that one does not:
the two files are NOT the same pixel size, and NO hex palette
exists anywhere in the material. Both are recorded so a later
"tidy-up" that invents a palette or assumes a shared canvas is a
test failure rather than a silent drift.

There is no geometry assertion here because G1 produced no
geometry. A test that pretended otherwise would be asserting a
property this slice does not have.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REF_DIR = REPO_ROOT / "assets" / "reference" / "gumbo-gator"
MANIFEST = REF_DIR / "MANIFEST.json"
SCHEMA = REPO_ROOT / "schema" / "af-reference-manifest-1.schema.json"
REGISTRY = REPO_ROOT / "assets" / "REGISTRY.json"
LEDGER = REPO_ROOT / "docs" / "product" / "LICENSING-LEDGER.md"
BRIEF = REPO_ROOT / "briefs" / "gumbo-gator.md"
KAIRO_MANIFEST = (REPO_ROOT / "assets" / "reference" / "kairo"
                  / "MANIFEST.json")
BEERUZ_MANIFEST = (REPO_ROOT / "assets" / "reference" / "lord-beeruz"
                   / "MANIFEST.json")
DOWNLOADS = Path(r"C:\Users\developer\Downloads")

#: The G1 ingestion pins (frozen). `original` is the name as it was
#: spelled in Downloads; the key is the normalised stored name.
EXPECTED = {
    "GumboGator1.png": {
        "original": "GUMBOGATOR.png",
        "sha256": "ed6e5481dce33ed625558b8ac85a0bd501586053d9f89feb"
                  "e8255ced43f163fb",
        "bytes": 2336340, "dims": (1122, 1402),
        "classification": "SECONDARY",
        "role_word": "HERO / ENVIRONMENT RENDER",
    },
    "GumboGator2.png": {
        "original": "ChatGPT Image Sep 3, 2026, 03_58_16 AM.png",
        "sha256": "4a78346245d312d4e6d5c3bd1064cd8c8d0f687f80bbb8f2"
                  "4aec941c8827edc9",
        "bytes": 2522211, "dims": (1024, 1536),
        "classification": "PRIMARY",
        "role_word": "CHARACTER / PRODUCT SHEET",
    },
}

GENERATION_ID = "gumbo-gator-ref-2238c3147373e811"
GENERATION_DIGEST = ("2238c3147373e8115d92c4aad7a38cf535789949d068"
                     "25d78fe9c694f9a613dc")

#: Quoted verbatim from the character sheet. If a later edit
#: paraphrases one of these the canon record stops matching the
#: image it claims to transcribe.
SHEET_QUOTES = (
    "The Gentleman Detective of the Bayou",
    "2.2m / 7'2\"",
    "Dramatic, Clever, Mischievous, Overconfident, Loyal to a fault",
    "MYSTERY REVEAL",
    "DRAMATIC EXIT",
    "BAYOU BUG",
    "QUEST: Good",
    "TRIANGLES: ~70K",
    "MATERIAL SLOTS: 13",
    "PHYSBONES: 20",
)

#: The eight labelled expression heads. This is a face-performance
#: contract, so the canon record must carry all eight.
EXPRESSIONS = ("SMUG", "CONFIDENT", "SHOCKED", "THINKING", "ANGRY",
               "EMBARRASSED", "TERRIFIED", "WINK")

#: The eight BUNDLE INCLUDES tiles.
BUNDLE = ("DETECTIVE CANE", "CASE FILE BOOK", "BAYOU LANTERN",
          "GUMBO BOWL", "CALLING CARDS", "BAYOU BUG", "TAIL SWISH",
          "DETECTIVE POSE")

#: Signage that belongs to the WORLD, not the avatar. The manifest
#: has to say so, because a later lane reading only the hero render
#: would otherwise have no way to know these are not props.
SET_DRESSING = ("THE MUDDY LANTERN", "TRUTH IS DEEPER THAN THE SWAMP",
                "INQUIRIES WELCOME")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _png_dims(path: Path):
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_both_references_ingested_with_pinned_hashes():
    for name, exp in EXPECTED.items():
        p = REF_DIR / name
        assert p.exists(), name
        assert p.stat().st_size == exp["bytes"], name
        assert _sha256(p) == exp["sha256"], name
        assert _png_dims(p) == exp["dims"], name


def test_the_two_files_are_distinct_images_of_different_sizes():
    """Two files, two images, two DIFFERENT canvases. The kairo set
    was seven files all at 1122x1402; assuming a shared canvas here
    would be wrong, so the difference is pinned rather than left to
    be rediscovered."""
    digests = {exp["sha256"] for exp in EXPECTED.values()}
    assert len(digests) == 2
    dims = {exp["dims"] for exp in EXPECTED.values()}
    assert dims == {(1122, 1402), (1024, 1536)}


def test_copies_match_downloads_originals_where_present():
    """Byte-proof against the untouched source files, across the
    name normalisation. Skipping a missing original is NOT allowed
    on this machine (the originals are recorded as present); on
    another machine the pinned hashes above remain the authority."""
    checked = 0
    for name, exp in EXPECTED.items():
        src = DOWNLOADS / exp["original"]
        if src.exists():
            assert _sha256(src) == exp["sha256"], name
            assert _sha256(REF_DIR / name) == _sha256(src), name
            checked += 1
    if DOWNLOADS.exists():
        assert checked == len(EXPECTED)


def test_manifest_validates_against_its_schema():
    import jsonschema
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    jsonschema.validate(_manifest(), schema)


def test_classification_and_role_are_exactly_the_recorded_ones():
    doc = _manifest()
    assert doc["schema"] == "af-reference-manifest/1"
    assert doc["avatar_id"] == "gumbo-gator"
    files = doc["files"]
    assert sorted(files) == sorted(EXPECTED)
    for name, exp in EXPECTED.items():
        rec = files[name]
        assert rec["classification"] == exp["classification"], name
        assert rec["sha256"] == exp["sha256"], name
        assert rec["bytes"] == exp["bytes"], name
        assert rec["dimensions"] == "%dx%d" % exp["dims"], name
        assert rec["original_name"] == exp["original"], name
        assert rec["project_path"].endswith(name), name
        assert "Downloads" in rec["source_path"], name
        assert exp["role_word"] in rec["role"], name
        # a role call without evidence is an opinion
        assert rec["visual_evidence"], name


def test_both_normalised_filenames_are_recorded_not_inferred():
    """Unlike the kairo ingestion, BOTH names changed here, so the
    manifest must state both mappings and every stored name must
    differ from its original."""
    doc = _manifest()
    note = doc["normalisation_note"]
    assert "GUMBOGATOR.png -> GumboGator1.png" in note
    assert "'ChatGPT Image Sep 3, 2026, 03_58_16 AM.png' -> GumboGator2.png" \
        in note
    renamed = sorted(n for n, r in doc["files"].items()
                     if r["original_name"] != n)
    assert renamed == ["GumboGator1.png", "GumboGator2.png"]


def test_exactly_one_file_is_primary_and_it_is_the_sheet():
    """The whole ingestion rests on one image. Recorded as a fact so
    a later reader does not assume the redundancy the kairo set
    had."""
    files = _manifest()["files"]
    primary = [n for n, r in files.items()
               if r["classification"] == "PRIMARY"]
    assert primary == ["GumboGator2.png"]


def test_the_environment_render_can_never_be_a_modeling_source():
    doc = _manifest()
    rec = doc["files"]["GumboGator1.png"]
    assert rec["classification"] == "SECONDARY"
    assert rec["classification"] != "PRIMARY"
    assert "mood_and_set_dressing_only" in doc["authority"]
    only = doc["authority"]["mood_and_set_dressing_only"]
    assert "GumboGator1.png" in only
    assert "NOT a source" in only
    # the world is not the avatar, and the manifest says which is which
    for sign in SET_DRESSING:
        assert sign in json.dumps(rec), sign
    assert "SET DRESSING" in rec["notes"]


def test_authority_map_names_a_winner_for_every_authoring_question():
    auth = _manifest()["authority"]
    for key in ("proportions_and_silhouette", "face_identity",
                "costume_construction", "colour",
                "narrative_and_identity", "product_targets_and_bundle",
                "mood_and_set_dressing_only"):
        assert key in auth, key
        assert "GumboGator" in auth[key], key


def test_no_hex_palette_is_invented_anywhere():
    """Neither reference states a hex value or names a swatch. The
    kairo record could pin five; this one must pin NONE, because a
    colour asserted as canon that no image states is a fabrication.
    The manifest and the canon record must both say so."""
    hex_pattern = re.compile(r"#[0-9A-Fa-f]{6}\b")
    manifest_text = MANIFEST.read_text(encoding="utf-8")
    brief_text = BRIEF.read_text(encoding="utf-8")
    assert hex_pattern.findall(manifest_text) == []
    assert hex_pattern.findall(brief_text) == []
    assert "NO NUMERIC PALETTE EXISTS" in _manifest()["authority"]["colour"]
    assert "THERE IS NO PALETTE" in brief_text


def test_generation_id_is_recomputable_from_the_manifest_itself():
    """The id exists so a downstream receipt can name which
    reference set it was built against. An id that cannot be
    recomputed from the record proves nothing, so recompute it here
    exactly as the manifest's own `recipe` field describes."""
    doc = _manifest()
    files = doc["files"]
    recipe = "".join("%s %s\n" % (n, files[n]["sha256"])
                     for n in sorted(files))
    digest = hashlib.sha256(recipe.encode("ascii")).hexdigest()
    gen = doc["generation"]
    assert digest == GENERATION_DIGEST
    assert gen["digest"] == digest
    assert gen["id"] == "gumbo-gator-ref-" + digest[:16] == GENERATION_ID
    assert gen["file_count"] == len(files) == 2


def test_changing_one_reference_would_change_the_generation_id():
    """The staleness property, proved rather than asserted."""
    files = _manifest()["files"]
    names = sorted(files)
    base = "".join("%s %s\n" % (n, files[n]["sha256"]) for n in names)
    mutated = base.replace(files["GumboGator2.png"]["sha256"], "0" * 64)
    assert mutated != base
    assert (hashlib.sha256(mutated.encode("ascii")).hexdigest()
            != GENERATION_DIGEST)


def test_registry_entry_records_the_review_posture():
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entry = reg["assets"]["gumbo-gator-references"]
    assert entry["license"] == "internal-reference"
    assert "NOT YET CLEARED" in entry["commercial_use"]
    assert "naming review" in entry["commercial_use"]
    assert "similarity review" in entry["commercial_use"]
    assert "trademark-screened" in entry["commercial_use"]
    assert "not a purchased" in entry["creator"].lower()
    assert "MANIFEST.json" in entry["record"]
    assert GENERATION_ID in entry["asset"]
    assert entry["date"] == "2026-09-03"
    # the QUEST claim is recorded as a claim, never as a finding
    assert "CLAIM" in entry["notes"]
    # the ingestion did not disturb the other avatars' entries
    assert "kairo-references" in reg["assets"]
    assert "lord-beeruz-references" in reg["assets"]


def test_licensing_ledger_carries_the_row_and_the_blocker():
    text = LEDGER.read_text(encoding="utf-8")
    assert "gumbo-gator-references" in text
    assert GENERATION_ID in text
    assert "trademark-screened" in text
    # the row is in the table AND the blocker list, not just one
    assert text.count("gumbo-gator-references") >= 3
    assert "## UNRESOLVED" in text
    unresolved = text.split("## UNRESOLVED", 1)[1]
    assert unresolved.count("gumbo-gator-references") >= 1
    # the Quest claim is an open feasibility item, on the record
    assert "QUEST: Good" in unresolved
    assert "armature_path_identical" in unresolved
    # the kairo and lord-beeruz rows are still there
    assert "kairo-references" in text
    assert "lord-beeruz-references" in text


def test_canon_record_cites_the_generation_and_the_evidence():
    text = BRIEF.read_text(encoding="utf-8")
    squashed = text.replace("\n", "")
    assert GENERATION_ID in text
    assert GENERATION_DIGEST in squashed
    for name, exp in EXPECTED.items():
        assert name in text, name
        assert exp["sha256"] in squashed, name
    for quote in SHEET_QUOTES:
        assert quote in text, quote
    for expression in EXPRESSIONS:
        assert expression in text, expression
    for item in BUNDLE:
        assert item in text, item
    # the ambiguity list is handed to Gary, not silently resolved
    assert "GARY DECIDES" in text
    assert text.count("GARY DECIDES") >= 8
    assert "Ambiguities within the character sheet itself" in text
    # the Quest claim is recorded as untested, never as achievable
    assert "Open feasibility question" in text
    assert "90-BONE" in text or "90-bone" in text
    assert "armature_path_identical" in text
    # NOT a design document: G1 asserts it built nothing
    assert "NO GEOMETRY, NO RIG, NO SPEC" in text


def test_kairo_ingestion_was_not_disturbed():
    doc = json.loads(KAIRO_MANIFEST.read_text(encoding="utf-8"))
    assert doc["avatar_id"] == "kairo"
    assert len(doc["files"]) == 7
    assert doc["generation"]["id"] == "kairo-ref-f282bfcbb5d452b9"
    secondary = sorted(n for n, r in doc["files"].items()
                       if r["classification"] == "SECONDARY")
    assert secondary == ["Kairo3.png"]


def test_lord_beeruz_ingestion_was_not_disturbed():
    doc = json.loads(BEERUZ_MANIFEST.read_text(encoding="utf-8"))
    assert len(doc["files"]) == 6
    excluded = [n for n, r in doc["files"].items()
                if r["classification"] == "EXCLUDED_FROM_DESIGN_TARGET"]
    assert len(excluded) == 1
