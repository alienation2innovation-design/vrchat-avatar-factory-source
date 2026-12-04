"""Six-link cross-platform provenance.

    SOURCE -> FBX -> UNITY IMPORT -> BUILD -> SERVER -> PHYSICAL QA

tracked INDEPENDENTLY per advertised platform, read from
`manifest.platforms` and never hardcoded.

WHY THIS MODULE EXISTS. Gary wore a Windows build that put him under
the floor, and the factory said the avatar was fine. It said so
because `Verify.cs` printed "cross-platform: PC and standalone
Android/Quest clients can both load it" from PRESENCE ALONE -- two
package records existed, so parity was declared. Presence is not
parity. Measured on the same tree that printed that sentence:

    master  .blend                    b8f1ac69   promoted 13:56:53Z
    PC FBX from master                42231129   written  14:02:03Z
    Unity PC import                   63622271   written  11:09:45Z   STALE
    Quest FBX from master             95938ea6   written  14:00:46Z
    Unity Quest import                f258704c   written  11:09:57Z   STALE
                                      (842,076 B against 780,140 B)

and the live Windows package is the FIRST upload, `operation:"create"`,
`upload_started 02:22:51Z`, four generations behind.

THREE EVIDENCE HOLES THIS CLOSES, all verified in source first:

  1. `Verify.cs` recorded `platform`, `unity_version`, `has_asset` and
     threw away `ID`, `AssetVersion`, `CreatedAt`, `UnitySortNumber`
     and `Variant`, which it already held.
  2. Nothing read `u0_export.json`'s `source_blend` / `source_sha256`.
     The master->FBX binding was already on disk and never checked.
  3. `assemble-report.json.import` recorded FILENAMES and no digests,
     so a build could not prove which bytes it used.

WHAT VRCHAT DOES NOT GIVE US, said here rather than implied. There is
no bundle hash in the API. Link 5 therefore binds a server package to
this factory's own append-only ledger row BY TIME, and the field is
called `server_binding: "timestamp_correlation"` so nobody reads it as
a content hash. That is the strongest binding available, and admitting
it is stronger than inventing one.

ABSENCE OF EVIDENCE IS FAILURE. Only `CURRENT` satisfies a link.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from factory.avatar import bridge as bridge_mod
from factory.avatar import ledger as ledger_mod

#: The chain, in order. Every one of them is tracked per platform.
#: THIS TUPLE IS THE BYTE-CUSTODY CHAIN AND IS DELIBERATELY UNCHANGED.
#: `depgraph.parity_graph()` declares exactly these six nodes and
#: `depgraph.agreement()` does `report["nodes"][name]` for every name in
#: here, so appending a seventh raises KeyError in a module this lane does
#: not own -- measured, not assumed. `certify.py`, `humantest.py` and
#: `test_depgraph.py` transcribe it too. See `SEMANTIC_LINKS`.
LINKS = ("source", "fbx", "unity_import", "build", "server",
         "physical_qa")

#: The semantic layer. Separate from `LINKS` ON PURPOSE.
#:
#: Links 1-6 answer "did the right bytes arrive". `unity_semantics`
#: answers "does Unity mean the same thing by them", which is a different
#: question and is the one nothing has ever asked. It is reported in
#: `chain()["links"]` beside the other six and gates the NEW
#: `full_chain_current`, while `chain_current` and `local_chain_current`
#: keep their existing byte-custody meaning -- so no existing gate silently
#: changes verdict on the day this landed.
#:
#: PROMOTING IT INTO `LINKS` IS A LEAD STEP, NOT A LANE STEP, and it needs
#: three coordinated edits outside this lane's owned paths: a
#: `unity_semantics` node in `depgraph.PARITY_PIPELINE_DOCUMENT`, the
#: release-scope loop in `humantest.py`, and `test_depgraph.py`'s
#: `graph["order"] == list(parity.LINKS)`. Doing it here alone would have
#: crashed the depgraph agreement report.
SEMANTIC_LINK = "unity_semantics"
SEMANTIC_LINKS = (SEMANTIC_LINK,)

#: Every link this module evaluates, byte custody plus meaning.
ALL_LINKS = LINKS + SEMANTIC_LINKS

#: The five things a link can be. Only the first satisfies anything.
CURRENT = "CURRENT"           # measured, and it is this generation
STALE = "STALE"               # measured, real, and an older generation
BROKEN = "BROKEN"             # measured, and it contradicts itself
UNPROVEN = "UNPROVEN"         # the record exists and lacks the binding
ABSENT = "ABSENT"             # the record does not exist at all

SATISFIED = (CURRENT,)

#: Advertised platform name -> the factory's build-platform key. The
#: manifest advertises `Windows`; the bridge builds `pc`; VRChat calls
#: it `standalonewindows`. Three names for one thing, mapped in ONE
#: place so a rename cannot half-land.
ADVERTISED_TO_BUILD = {"Windows": "pc", "Android": "android",
                       "iOS": "ios"}


def sha256_file(path) -> str | None:
    path = Path(path)
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 22), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _pointer(document, pointer: str):
    """RFC 6901, enough of it for a manifest's provenance pointers."""
    if document is None or not pointer:
        return None
    node = document
    for raw in pointer.lstrip("/").split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            try:
                node = node[int(token)]
            except (ValueError, IndexError):
                return None
        elif isinstance(node, dict):
            if token not in node:
                return None
            node = node[token]
        else:
            return None
    return node


def build_platform(advertised: str) -> str:
    key = ADVERTISED_TO_BUILD.get(advertised)
    if key is None:
        raise ValueError(
            f"{advertised!r} is not an advertised platform this "
            f"factory can build; known: "
            f"{sorted(ADVERTISED_TO_BUILD)}")
    return key


def advertised_platforms(manifest: dict) -> list:
    """READ from the manifest. A hardcoded pair of platform names is
    how a third platform ships uncertified."""
    return list(manifest.get("platforms") or [])


def _link(name, status, why, **facts):
    row = {"link": name, "status": status, "why": why}
    row.update(facts)
    return row


# --------------------------------------------------------------------
# 1. SOURCE
# --------------------------------------------------------------------

def check_source(repo_root, provenance: dict) -> dict:
    """The promoted master is the file the pointer says it is."""
    repo_root = Path(repo_root)
    pointer_path = provenance.get("master_pointer")
    if not pointer_path:
        return _link("source", ABSENT,
                     "the manifest declares no provenance."
                     "master_pointer, so nothing names the current "
                     "master")
    record = _read_json(repo_root / pointer_path)
    if record is None:
        return _link("source", ABSENT,
                     f"no master pointer at {pointer_path}",
                     master_pointer=pointer_path)
    declared = record.get("current")
    claimed_sha = record.get("current_sha256")
    if not declared or not claimed_sha:
        return _link("source", UNPROVEN,
                     f"{pointer_path} names no current master and "
                     f"sha256 pair",
                     master_pointer=pointer_path)
    measured = sha256_file(repo_root / declared)
    if measured is None:
        return _link("source", ABSENT,
                     f"the declared master is not on disk: {declared}",
                     master_pointer=pointer_path, declared=declared,
                     claimed_sha256=claimed_sha)
    if measured != claimed_sha:
        return _link("source", BROKEN,
                     f"the master on disk is not the master the "
                     f"pointer claims: {measured[:12]} against "
                     f"{claimed_sha[:12]}",
                     master_pointer=pointer_path, declared=declared,
                     claimed_sha256=claimed_sha,
                     measured_sha256=measured)
    return _link("source", CURRENT,
                 "the promoted master is the file on disk",
                 master_pointer=pointer_path, declared=declared,
                 source_sha256=measured,
                 promoted_utc=record.get("promoted_utc"),
                 generation=ledger_mod.generation_id(measured))


# --------------------------------------------------------------------
# 2. FBX
# --------------------------------------------------------------------

def check_fbx(repo_root, manifest: dict, provenance: dict,
              source: dict) -> dict:
    """The FBX is the one this master produced, and it is intact.

    TWO questions, not one:
      * does the export record's own sha match the FBX on disk?
      * does the export record say which master it came FROM, and is
        that the current master?

    The second is the one nothing read. The PC export record has
    carried `source_blend` and `source_sha256` all along. The Quest
    export record does NOT carry them, and that is reported as
    UNPROVEN rather than assumed: an FBX whose parent is unrecorded is
    an FBX nobody can bind to a generation.
    """
    repo_root = Path(repo_root)
    fbx_relative = (manifest.get("source_assets") or {}).get("fbx")
    if not fbx_relative:
        return _link("fbx", ABSENT,
                     "the manifest declares no source_assets.fbx")
    measured = sha256_file(repo_root / fbx_relative)
    if measured is None:
        return _link("fbx", ABSENT,
                     f"the declared FBX is not on disk: {fbx_relative}",
                     fbx=fbx_relative)

    facts = {"fbx": fbx_relative, "fbx_sha256": measured}
    record_path = provenance.get("export_record")
    if not record_path:
        return _link("fbx", UNPROVEN,
                     "no provenance.export_record is declared, so the "
                     "FBX cannot be bound to any master",
                     **facts)
    record = _read_json(repo_root / record_path)
    if record is None:
        return _link("fbx", ABSENT,
                     f"no export record at {record_path}",
                     export_record=record_path, **facts)
    facts["export_record"] = record_path

    recorded_sha = _pointer(
        record, provenance.get("export_fbx_sha_pointer")
        or "/export/sha256")
    facts["export_recorded_sha256"] = recorded_sha
    if recorded_sha and recorded_sha != measured:
        return _link("fbx", BROKEN,
                     f"the FBX on disk is not the FBX its own export "
                     f"record describes: {measured[:12]} against "
                     f"{recorded_sha[:12]}",
                     **facts)

    # A DECLARED absence, not an accidental one. The Quest manifest
    # sets this pointer to `null` explicitly, because a per-platform
    # override cannot un-inherit a key by leaving it out -- the deep
    # merge would hand Android the PC record's pointer and the
    # resulting "empty" would read as a corrupt record rather than a
    # missing feature of the export stage.
    declared = "export_source_sha_pointer" in provenance
    source_pointer = provenance.get("export_source_sha_pointer")
    if not source_pointer:
        return _link(
            "fbx", UNPROVEN,
            f"{record_path} records the FBX's own digest and NOT the "
            f"master it was exported from"
            + (" (declared absent by the manifest)" if declared
               else " (and the manifest declares no pointer to one)")
            + f", so this FBX cannot be bound to a generation. The "
              f"export stage must record source_blend and "
              f"source_sha256, as the PC export already does.",
            source_binding="absent",
            **facts)
    recorded_source = _pointer(record, source_pointer)
    facts["export_recorded_source_sha256"] = recorded_source
    if not recorded_source:
        return _link("fbx", UNPROVEN,
                     f"{record_path}{source_pointer} is empty, so the "
                     f"FBX names no master",
                     **facts)
    master_sha = source.get("source_sha256")
    if not master_sha:
        return _link("fbx", UNPROVEN,
                     "the source link did not resolve a master, so "
                     "the FBX cannot be compared to one",
                     **facts)
    if recorded_source != master_sha:
        return _link("fbx", STALE,
                     f"this FBX was exported from {recorded_source[:12]}, "
                     f"and the current master is {master_sha[:12]}",
                     **facts)
    return _link("fbx", CURRENT,
                 "the FBX is intact and was exported from the current "
                 "master",
                 generation=source.get("generation"), **facts)


# --------------------------------------------------------------------
# 3. UNITY IMPORT
# --------------------------------------------------------------------

def check_unity_import(repo_root, manifest: dict, fbx: dict) -> dict:
    """The bytes inside `Assets/` are the bytes outside it.

    This is the link that was never checked and the one that was
    actually wrong on both platforms.
    """
    repo_root = Path(repo_root)
    unity = manifest.get("unity") or {}
    sources = manifest.get("source_assets") or {}
    project = unity.get("project")
    import_root = unity.get("import_root")
    if not project or not import_root:
        return _link("unity_import", ABSENT,
                     "the manifest declares no unity.project and "
                     "import_root")
    fbx_as = sources.get("fbx_as") or Path(
        sources.get("fbx") or "x").name
    imported = repo_root / project / import_root / fbx_as
    measured = sha256_file(imported)
    asset_path = f"{import_root}/{fbx_as}"
    if measured is None:
        return _link("unity_import", ABSENT,
                     f"nothing is imported at {asset_path}",
                     asset_path=asset_path)

    facts = {"asset_path": asset_path,
             "imported_sha256": measured,
             "imported_bytes": imported.stat().st_size,
             "expected_sha256": fbx.get("fbx_sha256")}

    textures = _texture_rows(repo_root, manifest)
    facts["textures"] = textures
    texture_drift = [row for row in textures
                     if row["status"] != CURRENT]

    if not fbx.get("fbx_sha256"):
        return _link("unity_import", UNPROVEN,
                     "the FBX link resolved no digest to compare "
                     "against", **facts)
    if measured != fbx["fbx_sha256"]:
        return _link(
            "unity_import", STALE,
            f"the imported model is not the FBX the manifest names: "
            f"{measured[:12]} ({facts['imported_bytes']} B) against "
            f"{fbx['fbx_sha256'][:12]}. Unity is building from an "
            f"older import.",
            **facts)
    if texture_drift:
        return _link("unity_import", STALE,
                     f"the model is current and "
                     f"{len(texture_drift)} texture(s) are not",
                     **facts)
    return _link("unity_import", CURRENT,
                 "every imported asset matches its declared source",
                 generation=fbx.get("generation"), **facts)


def _texture_rows(repo_root, manifest: dict) -> list:
    repo_root = Path(repo_root)
    unity = manifest.get("unity") or {}
    sources = manifest.get("source_assets") or {}
    project = unity.get("project")
    import_root = unity.get("import_root")
    rows = []
    for relative in sources.get("textures") or []:
        name = Path(relative).name
        outside = sha256_file(repo_root / relative)
        inside = sha256_file(
            repo_root / project / import_root / name)
        if outside is None:
            status, why = ABSENT, "the declared texture is not on disk"
        elif inside is None:
            status, why = ABSENT, "the texture is not imported"
        elif inside != outside:
            status, why = STALE, "the imported texture is a different file"
        else:
            status, why = CURRENT, "imported matches source"
        rows.append({"texture": relative,
                     "asset_path": f"{import_root}/{name}",
                     "source_sha256": outside,
                     "imported_sha256": inside,
                     "status": status, "why": why})
    return rows


# --------------------------------------------------------------------
# 4. BUILD
# --------------------------------------------------------------------

def check_build(repo_root, avatar_id: str, platform: str,
                unity_import: dict, manifest=None) -> dict:
    """The build can prove which imported bytes it used.

    `assemble-report.json.import` used to record filenames only, so it
    could not. `Assemble.cs` now writes a digest beside every staged
    asset, and this is what reads them. A report from before that
    change is UNPROVEN, not assumed-good.
    """
    repo_root = Path(repo_root)
    suffix = ("" if platform == bridge_mod.DEFAULT_PLATFORM
              else f"-{platform}")
    evidence = repo_root / bridge_mod.EVIDENCE_DIR / avatar_id
    assemble = _read_json(evidence / f"assemble{suffix}-report.json")
    if assemble is None:
        return _link("build", ABSENT,
                     f"no assemble{suffix}-report.json; this platform "
                     f"has not been assembled")

    facts = {"assemble_report": f"assemble{suffix}-report.json",
             "assembled_utc": assemble.get("generated_utc"),
             "assemble_result": assemble.get("result")}

    imported = (assemble.get("import") or {})
    digests = imported.get("digests")
    if not digests:
        return _link(
            "build", UNPROVEN,
            "the assemble report records asset FILENAMES and no "
            "digests, so this build cannot prove which bytes it "
            "used. Re-assemble with the current bridge, which writes "
            "them.",
            **facts)
    facts["staged_digests"] = digests

    wanted = unity_import.get("imported_sha256")
    asset_path = unity_import.get("asset_path")
    got = digests.get(asset_path)
    facts["model_digest_at_build"] = got
    facts["model_digest_now"] = wanted
    if not got:
        return _link("build", UNPROVEN,
                     f"the assemble report records no digest for "
                     f"{asset_path}", **facts)
    if wanted and got != wanted:
        return _link(
            "build", STALE,
            f"the build imported {got[:12]} and the project now holds "
            f"{wanted[:12]}; the bundle predates the current import",
            **facts)

    bundle = _bundle_facts(repo_root, evidence, suffix, manifest=manifest,
                           avatar_id=avatar_id, platform=platform)
    facts.update(bundle)
    # A build/test report that CARRIES a binding block and contradicts the
    # current blend / FBX / assemble report is not this build. Legacy
    # (unbound) reports keep the verdict they always had here; the
    # pre-human-test gate is what refuses them for a local test.
    binding = bundle.get("binding") or {}
    if binding.get("status") == BINDING_MISMATCH:
        return _link("build", STALE,
                     "the newest passing build/test report is bound to a "
                     "different candidate: "
                     + "; ".join(binding.get("problems") or []), **facts)
    if binding.get("status") == BINDING_INCOMPLETE:
        return _link("build", UNPROVEN,
                     "the build/test report carries a binding block that "
                     "is incomplete: "
                     + "; ".join(binding.get("problems") or []), **facts)
    if assemble.get("result") != "PASS":
        return _link("build", BROKEN,
                     f"assembly did not pass: "
                     f"{assemble.get('result')}", **facts)

    # CAN THE THING THIS BUILD PRODUCED STAND ON THE FLOOR. The
    # placement gate has existed since the viewpoint fix and lived
    # only inside Unity, so a build could be `CURRENT` here while the
    # avatar it describes was under the floor -- which is exactly the
    # shape of the defect that cost a physical test. An UNMEASURED
    # floor is not a passed floor: a report from before the gate is
    # UNPROVEN, never assumed-good.
    placement = assemble.get("placement")
    facts["placement"] = placement
    if placement is None:
        return _link(
            "build", UNPROVEN,
            "the assemble report records no placement, so this build "
            "cannot show where the avatar is. Re-assemble with the "
            "current bridge, which measures it.",
            **facts)
    if not placement.get("checked"):
        return _link("build", UNPROVEN,
                     f"placement was not checked: "
                     f"{placement.get('why')}", **facts)
    if not placement.get("standing"):
        return _link(
            "build", BROKEN,
            "this build does not stand on the floor: "
            + ("; ".join(placement.get("problems") or [])
               or "placement failed"),
            **facts)

    if not bundle.get("bundle_sha256"):
        return _link("build", UNPROVEN,
                     "no built bundle is recorded for this platform",
                     **facts)
    return _link("build", CURRENT,
                 "the build records the digests it imported and they "
                 "are the ones in the project",
                 generation=unity_import.get("generation"), **facts)


#: The two report families a bundle can come from, per platform.
REPORT_KINDS = (("test", "build_and_test"), ("build", "build_only"))

#: (G1, G4) A build/test report RECORDS what it was built from. The block
#: is written by `bridge.run` after the verb returns; `evaluate_binding`
#: compares it with the candidate as it is NOW.
BINDING_SCHEMA = "af-local-build-binding/1"
BOUND_CURRENT = "BOUND_CURRENT"
LEGACY_UNBOUND = "LEGACY_UNBOUND"
BINDING_INCOMPLETE = "BINDING_INCOMPLETE"
BINDING_MISMATCH = "BINDING_MISMATCH"


def _norm(path) -> str:
    return str(path or "").replace("\\", "/")


def current_bindings(repo_root, manifest: dict, avatar_id: str,
                     platform: str) -> dict:
    """What the candidate IS right now, hashed from disk.

    `manifest` is the platform-resolved manifest. Everything a
    build/test report claims to descend from is measured here so the
    report can be compared with the present, never with itself.
    """
    repo_root = Path(repo_root)
    suffix = ("" if platform == bridge_mod.DEFAULT_PLATFORM
              else f"-{platform}")
    provenance = provenance_block(manifest)
    blend_rel = (manifest.get("avatar") or {}).get("blend_source")
    pointer_rel = provenance.get("master_pointer")
    pointer = _read_json(repo_root / pointer_rel) if pointer_rel else None
    fbx_rel = (manifest.get("source_assets") or {}).get("fbx")
    assemble_name = f"assemble{suffix}-report.json"
    assemble_path = (repo_root / bridge_mod.EVIDENCE_DIR / avatar_id
                     / assemble_name)
    assemble = _read_json(assemble_path)
    current = (pointer or {}).get("current")
    return {
        "blend_path": blend_rel,
        "blend_sha256": (sha256_file(repo_root / blend_rel)
                         if blend_rel else None),
        "pointer_path": pointer_rel,
        "pointer_present": pointer is not None,
        "pointer_current": current,
        "pointer_claimed_sha256": (pointer or {}).get("current_sha256"),
        "pointer_target_sha256": (sha256_file(repo_root / current)
                                  if current else None),
        "fbx_path": fbx_rel,
        "fbx_sha256": (sha256_file(repo_root / fbx_rel)
                       if fbx_rel else None),
        "assemble_name": assemble_name,
        "assemble_sha256": (sha256_file(assemble_path)
                            if assemble is not None else None),
        "assembled_utc": (assemble or {}).get("generated_utc"),
    }


def pointer_vs_blend_source(cur: dict) -> list:
    """G2: the test-master pointer and manifest.blend_source, compared
    DIRECTLY rather than agreeing only transitively. Meaningful only when
    the manifest declares both: the pointer alone is judged by link 1 and
    blend_source alone has nothing to disagree with. Returns reasons."""
    if not cur.get("blend_path") or not cur.get("pointer_path"):
        return []
    problems = []
    blend = cur.get("blend_sha256")
    claimed = cur.get("pointer_claimed_sha256")
    if not blend:
        problems.append(f"manifest blend_source {cur['blend_path']} is "
                        f"not on disk, so it cannot be compared with the "
                        f"master pointer")
    elif not cur.get("pointer_present"):
        problems.append(f"the master pointer {cur['pointer_path']} is "
                        f"absent, so manifest blend_source is not "
                        f"anchored to any master")
    elif claimed != blend:
        problems.append(
            f"master pointer {cur['pointer_path']} names "
            f"{cur.get('pointer_current')} ({str(claimed)[:12]}) and "
            f"manifest blend_source {cur['blend_path']} hashes to "
            f"{blend[:12]}: two records of the candidate that disagree")
    return problems


def bind_candidate(repo_root, manifest: dict, avatar_id: str,
                   platform: str, bundle=None) -> dict:
    """The binding block a build/test report records about itself:
    candidate blend (manifest AND pointer), imported FBX, the assemble
    report (sha and assembled_utc) and the bundle."""
    import datetime as _dt
    cur = current_bindings(repo_root, manifest, avatar_id, platform)
    bundle = dict(bundle or {})
    bpath = bundle.get("path")
    measured = None
    if bpath:
        for cand in (Path(_norm(bpath)), Path(repo_root) / _norm(bpath)):
            if cand.is_absolute() and cand.is_file():
                measured = sha256_file(cand)
                break
    return {
        "schema": BINDING_SCHEMA,
        "bound_utc": _dt.datetime.now(_dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "platform": platform,
        "candidate_blend": {"path": cur["blend_path"],
                            "sha256": cur["blend_sha256"]},
        "master_pointer": {"path": cur["pointer_path"],
                           "current": cur["pointer_current"],
                           "current_sha256": cur["pointer_claimed_sha256"],
                           "target_sha256": cur["pointer_target_sha256"]},
        "fbx": {"path": cur["fbx_path"], "sha256": cur["fbx_sha256"]},
        "assemble_report": {"name": cur["assemble_name"],
                            "sha256": cur["assemble_sha256"],
                            "assembled_utc": cur["assembled_utc"]},
        "bundle": {"path": bpath,
                   "sha256": measured or bundle.get("sha256"),
                   "reported_sha256": bundle.get("sha256"),
                   "measured": measured is not None},
    }


def evaluate_binding(report: dict, cur: dict) -> dict:
    """Compare a report's binding block with the candidate as it is NOW.

    LEGACY_UNBOUND: no block at all (written before bindings existed).
    BINDING_INCOMPLETE: a block that omits something the current tree
    declares. BINDING_MISMATCH: a recorded hash or time contradicts the
    present. BOUND_CURRENT: everything recorded and equal.
    """
    block = (report or {}).get("provenance_binding")
    if not isinstance(block, dict) or block.get("schema") != BINDING_SCHEMA:
        return {"status": LEGACY_UNBOUND, "problems": [
            "legacy_unbound: the report carries no provenance_binding "
            "block (written before candidate bindings existed), so "
            "nothing ties it to the current blend, FBX or assemble "
            "report"]}
    missing, wrong = [], []

    def need(label, recorded, now, required):
        if not required:
            return
        if not recorded:
            missing.append(f"{label} is not recorded in the report")
        elif now is None:
            wrong.append(f"{label} was recorded ({str(recorded)[:12]}) "
                         f"but cannot be measured now")
        elif recorded != now:
            wrong.append(f"{label} was {str(recorded)[:12]} at build "
                         f"time and is {str(now)[:12]} now")

    need("candidate blend sha256",
         (block.get("candidate_blend") or {}).get("sha256"),
         cur.get("blend_sha256"), bool(cur.get("blend_path")))
    pointer = block.get("master_pointer") or {}
    need("master pointer sha256", pointer.get("current_sha256"),
         cur.get("pointer_claimed_sha256"), bool(cur.get("pointer_path")))
    need("imported FBX sha256", (block.get("fbx") or {}).get("sha256"),
         cur.get("fbx_sha256"), bool(cur.get("fbx_path")))
    assembled = block.get("assemble_report") or {}
    need("assemble report sha256", assembled.get("sha256"),
         cur.get("assemble_sha256"), True)
    need("assembled_utc", assembled.get("assembled_utc"),
         cur.get("assembled_utc"), True)
    bundle = block.get("bundle") or {}
    reported = (report.get("bundle") or {}).get("sha256")
    if not bundle.get("sha256"):
        missing.append("bundle sha256 is not recorded in the binding")
    elif reported and bundle["sha256"] != reported:
        wrong.append(f"binding bundle sha {bundle['sha256'][:12]} differs "
                     f"from the report's own bundle sha {reported[:12]}")
    built = report.get("generated_utc")
    assembled_now = cur.get("assembled_utc")
    if not built:
        missing.append("the report records no generated_utc")
    elif assembled_now and built < assembled_now:
        wrong.append(f"the report is older than the assemble it claims: "
                     f"built {built}, assembled {assembled_now}")
    problems = wrong + missing
    status = (BINDING_MISMATCH if wrong else
              BINDING_INCOMPLETE if missing else BOUND_CURRENT)
    return {"status": status, "problems": problems}


def passing_reports(repo_root, evidence: Path, suffix: str, manifest=None,
                    avatar_id=None, platform=None) -> list:
    """EVERY passing build/test report for this platform (G4), found by
    file family (`build-report*.json`, `test-report*.json`) and
    classified against the candidate as it is now -- not just the two
    conventional names, and not just by avatar id and platform."""
    cur = (current_bindings(repo_root, manifest, avatar_id, platform)
           if manifest is not None else None)
    rows = []
    for family, kind in REPORT_KINDS:
        prefix = f"{family}{suffix}-report"
        try:
            names = sorted(p.name for p in Path(evidence).glob(
                prefix + "*.json"))
        except OSError:
            names = []
        for name in names:
            # `<prefix>.json` and archived copies `<prefix>.<tag>.json`;
            # `<prefix>-<sidecar>.json` files are probe sidecars.
            if not (name == prefix + ".json"
                    or name.startswith(prefix + ".")):
                continue
            report = _read_json(Path(evidence) / name)
            if not isinstance(report, dict) \
                    or report.get("result") != "PASS":
                continue
            rows.append({
                "name": name, "kind": kind, "report": report,
                "generated_utc": report.get("generated_utc") or "",
                "binding": (evaluate_binding(report, cur)
                            if cur is not None else None)})
    return rows


def select_report(rows: list, kind_order=None):
    """The row whose BINDING matches the current candidate, else None.
    Among several: the preferred kind first, then the newest."""
    order = list(kind_order or [k for _f, k in REPORT_KINDS])
    matched = [r for r in rows
               if (r.get("binding") or {}).get("status") == BOUND_CURRENT]
    matched.sort(key=lambda r: r["generated_utc"], reverse=True)
    matched.sort(key=lambda r: order.index(r["kind"]))
    return matched[0] if matched else None


def _bundle_facts(repo_root, evidence: Path, suffix: str, manifest=None,
                  avatar_id=None, platform=None) -> dict:
    """Whichever of build/test actually PASSED, and what it produced.

    On Android `test` deploys over ADB, so on a machine with no
    headset it exists and fails permanently; `build` produces the same
    bundle without a device. The rule is whichever report passed, not
    whichever file happens to exist -- and a report BOUND to the current
    candidate wins over a newer one that is not. Otherwise the newest
    passing one, by the report's own timestamp.
    """
    rows = passing_reports(repo_root, evidence, suffix, manifest,
                           avatar_id, platform)
    chosen = select_report(rows, ["build_only", "build_and_test"])
    if chosen is None and rows:
        chosen = sorted(rows,
                        key=lambda r: (r["generated_utc"], r["name"]),
                        reverse=True)[0]
    if chosen is None:
        return {}
    report, kind = chosen["report"], chosen["kind"]
    bundle = report.get("bundle") or {}
    return {"bundle_evidence": chosen["name"],
            # WHICH KIND OF CANDIDATE THIS IS. `build` produces the
            # bytes and loads them nowhere; `test` is the only thing
            # that puts an avatar in the client's Test Avatars list.
            "bundle_kind": kind,
            "loadable_in_client": kind == "build_and_test",
            "bundle_path": bundle.get("path"),
            "bundle_bytes": bundle.get("bytes"),
            "bundle_sha256": bundle.get("sha256"),
            "bundle_placement": report.get("placement"),
            "binding": chosen["binding"]}


# --------------------------------------------------------------------
# 5. SERVER
# --------------------------------------------------------------------

def check_server(repo_root, avatar_id: str, advertised: str,
                 platform: str, ledger, build: dict) -> dict:
    """What VRChat actually holds for THIS platform.

    Presence is not parity, and this is where that sentence was
    printed. The verify report's `unity_packages` rows are read for
    every field `VRCUnityPackage` exposes, and the package is bound to
    the factory's own upload row by time -- `timestamp_correlation`,
    named as such, because there is no bundle hash to bind by.
    """
    repo_root = Path(repo_root)
    suffix = ("" if platform == bridge_mod.DEFAULT_PLATFORM
              else f"-{platform}")
    evidence = repo_root / bridge_mod.EVIDENCE_DIR / avatar_id
    # Either platform's verify run fetched the SAME avatar record, so
    # whichever exists most recently is the server's answer for all
    # platforms. Prefer this platform's own run when it exists.
    report = (_read_json(evidence / f"verify{suffix}-report.json")
              or _read_json(evidence / "verify-report.json"))
    if report is None:
        return _link("server", ABSENT,
                     "VRChat has not been asked; no verify report "
                     "exists")
    record = report.get("vrchat_record") or {}
    wanted = bridge_mod.VRCHAT_PLATFORM_NAMES.get(platform)
    packages = [pkg for pkg in (record.get("unity_packages") or [])
                if pkg.get("platform") == wanted]
    facts = {"verify_report": report.get("schema"),
             "queried_utc": report.get("generated_utc"),
             "vrchat_platform": wanted,
             "packages": packages,
             "package_count": len(packages)}
    if not packages:
        return _link("server", ABSENT,
                     f"VRChat holds no {wanted} package, so this "
                     f"platform cannot be loaded", **facts)

    # The newest package for this platform is the live one.
    package = _newest(packages)
    facts["package"] = package
    binding = ledger.bind_server_package(advertised, package)
    facts["binding"] = binding
    facts["server_binding"] = binding["server_binding"]
    facts["server_generation"] = binding.get("matched_generation")

    if not _has_all_fields(package):
        return _link(
            "server", UNPROVEN,
            "the verify report records only presence for this "
            "package. `VRCUnityPackage` also exposes ID, "
            "AssetVersion, CreatedAt, UnitySortNumber and Variant, "
            "and without them a package cannot be told apart from an "
            "older one. Re-run verify with the current bridge.",
            **facts)
    if not package.get("has_asset"):
        return _link("server", BROKEN,
                     "the package record exists with no asset behind "
                     "it, which no client can load", **facts)
    if binding.get("matched_sequence") is None:
        return _link(
            "server", UNPROVEN,
            f"VRChat holds a {wanted} package created "
            f"{package.get('created_at')} that this factory's ledger "
            f"has no upload row for. Nothing binds it to a "
            f"generation.", **facts)
    return _link("server", CURRENT,
                 f"VRChat holds a {wanted} package bound by "
                 f"{binding['server_binding']} to the upload of "
                 f"generation {binding.get('matched_generation')}",
                 generation=binding.get("matched_generation"), **facts)


def _newest(packages):
    def key(pkg):
        return (pkg.get("asset_version") or 0,
                str(pkg.get("created_at") or ""))
    return sorted(packages, key=key)[-1]


def _has_all_fields(package: dict) -> bool:
    """The fields `Verify.cs` already held and used to discard."""
    return all(package.get(key) is not None
               for key in ("id", "asset_version", "created_at",
                           "unity_sort_number"))


# --------------------------------------------------------------------
# 6. PHYSICAL QA
# --------------------------------------------------------------------

def check_physical(advertised: str, generation, ledger) -> dict:
    """A person wore THE LIVE PACKAGE, at THIS generation, and nothing
    has since invalidated what they certified.

    THE LIVE ONE, explicitly. Link 6 certifies what VRChat serves, so
    a local Build & Test result -- a real result, recorded, and worth
    having -- can never satisfy it. `ledger.attestation` is asked for
    `LIVE_SERVER` in as many words rather than by default, because a
    default is the kind of thing a later edit quietly widens.
    """
    if not generation:
        return _link("physical_qa", ABSENT,
                     "no generation is established for this platform, "
                     "so there is nothing an attestation could be "
                     "current for")
    row = ledger.attestation(advertised, generation,
                             environment="LIVE_SERVER")
    if row is None:
        return _link("physical_qa", ABSENT,
                     f"no current physical attestation for "
                     f"{advertised} at generation {generation}",
                     generation=generation,
                     environment="LIVE_SERVER")
    return _link("physical_qa", CURRENT,
                 f"attested at generation {generation}",
                 generation=generation,
                 environment="LIVE_SERVER",
                 attested_utc=row.get("utc"),
                 attestation_ref=row.get("attestation_ref"),
                 attested_by=row.get("recorded_by"))


# --------------------------------------------------------------------
# 7. UNITY SEMANTICS -- meaning, not bytes
# --------------------------------------------------------------------

#: Where the two semantic manifests live when the avatar manifest does not
#: say. Reuses `bridge.EVIDENCE_DIR`; a second evidence root would be one
#: more place for a stale artifact to hide.
SEMANTIC_MANIFESTS = {
    "export": "blender-export-manifest.json",
    "import": "unity-import-manifest.json",
}


def semantic_manifest_paths(repo_root, avatar_id: str,
                            manifest: dict) -> dict:
    """Resolve where the export and import manifests should be.

    A `semantics` block on the avatar manifest overrides; otherwise the
    default location under the existing evidence dir is used, so a
    lease-holder who simply runs the producer gets a wired link without
    also needing a manifest edit.
    """
    repo_root = Path(repo_root)
    declared = (manifest or {}).get("semantics") or {}
    evidence = repo_root / bridge_mod.EVIDENCE_DIR / avatar_id
    out = {}
    for side, filename in SEMANTIC_MANIFESTS.items():
        override = declared.get(f"{side}_manifest")
        out[side] = (repo_root / override if override
                     else evidence / filename)
    return out


def check_unity_semantics(repo_root, avatar_id: str, manifest: dict,
                          generation=None) -> dict:
    """Did Unity INTERPRET the export the way Blender meant it?

    THE SEVENTH LINK, AND WHY IT DEFAULTS TO ABSENT. Links 1-6 prove the
    right BYTES arrived. None of them can see an extra digit, a dropped
    bone or a landmark measured off the wrong anatomy: a file can be
    byte-perfect and mean something different once Unity has mapped it.
    `factory/avatar/semantics.py` has been able to answer that since lane
    `z-parity`, and until now nothing called it -- `"unity_semantics" in
    chain()` was literally False.

    ABSENCE OF EVIDENCE IS FAILURE, and here that is not a slogan but the
    whole design. NO PRODUCER HAS EVER WRITTEN EITHER MANIFEST. So the
    honest answer today is ABSENT, on every avatar, and ABSENT is not in
    `SATISFIED`. A seventh link that returned CURRENT because it found no
    files would be strictly worse than the six it joined: it would put a
    green row next to a question nobody has asked. Every early return
    below is therefore ABSENT or BROKEN, and CURRENT is reachable only
    from a real comparison of two documents that exist.
    """
    from factory.avatar import semantics as semantics_mod

    paths = semantic_manifest_paths(repo_root, avatar_id, manifest)
    facts = {
        "export_manifest": str(paths["export"]),
        "import_manifest": str(paths["import"]),
    }

    try:
        contract = semantics_mod.load_contract(avatar_id, repo_root)
    except semantics_mod.SemanticsError as exc:
        return _link(SEMANTIC_LINK, ABSENT,
                     f"no usable avatar-parity contract for "
                     f"{avatar_id}: {exc}", **facts)

    export = _read_json(paths["export"])
    import_ = _read_json(paths["import"])
    facts["export_present"] = export is not None
    facts["import_present"] = import_ is not None

    # THE CONTRACT READERS RUN ON EVERY PATH, INCLUDING THE ABSENT
    # ONES. A reader that only runs when both manifests exist would
    # never have run in this repository's whole history -- no producer
    # has ever written either one -- which is precisely the "wired to a
    # key nobody produces, alive forever, never running" defect. They
    # run first, and their verdict is bound into every row below.
    readers = read_contract_clauses(contract, repo_root, export,
                                    import_, generation)
    facts["contract_version"] = readers["contract_version"]
    facts["contract_digest"] = readers["contract_digest"]
    facts["contract_readers"] = readers["summary"]
    facts["contract_readers_satisfied"] = readers["all_readers_satisfied"]
    facts["contract_reader_findings"] = readers["findings"][:20]
    facts["contract_reader_finding_count"] = readers["finding_count"]
    facts["contract_keys_enforced"] = readers["keys_enforced"]

    if export is None and import_ is None:
        return _link(
            SEMANTIC_LINK, ABSENT,
            "neither semantic manifest exists; no producer has written "
            "an af-blender-export-manifest/1 or an "
            "af-unity-import-manifest/1 for this avatar, so Unity's "
            "INTERPRETATION of the export has never been measured",
            **facts)
    if export is None:
        return _link(
            SEMANTIC_LINK, ABSENT,
            f"no Blender export manifest at {paths['export']}; there is "
            f"nothing to compare Unity's import against",
            **facts)
    if import_ is None:
        return _link(
            SEMANTIC_LINK, ABSENT,
            f"no Unity import manifest at {paths['import']}; the Blender "
            f"side was produced and the Unity side was not, so semantic "
            f"parity is unmeasured, not passing",
            **facts)

    # STALENESS. The contract declares the rule -- a measurement whose
    # generation differs from the one under certification is STALE and is
    # never PASS -- and until now nothing read it. A stale pair is
    # reported as STALE rather than compared, because comparing two
    # documents about an older build and calling the answer CURRENT is
    # exactly how a superseded artifact re-passes.
    exported_generation = export.get("generation")
    facts["export_generation"] = exported_generation
    facts["intended_generation"] = generation
    if generation and exported_generation and \
            exported_generation != generation:
        return _link(
            SEMANTIC_LINK, STALE,
            f"the export manifest describes generation "
            f"{exported_generation}, not {generation} under "
            f"certification; the contract's staleness_rule makes that "
            f"never PASS",
            **facts)

    try:
        row = semantics_mod.evaluate_unity_semantics(export, import_,
                                                     contract)
    except semantics_mod.SemanticsError as exc:
        return _link(SEMANTIC_LINK, BROKEN,
                     f"the semantic comparison could not run: {exc}",
                     **facts)
    row.update(facts)
    return row


#: Which contract key every reader enforces. GENERATED from
#: lane `z9-parity-contract-readers`'s classification, never
#: transcribed: `builds/_agents/z9-parity-contract-readers/
#: classification.json`, 98 keys classified SHOULD_BE_READ.
#: `test_parity_readers.py` asserts every one of them is
#: actually READ AT RUNTIME by driving these readers over a
#: recording proxy -- a table of key names proves nothing on
#: its own, which is the failure mode this lane exists to
#: end. R15 carries no keys ON PURPOSE: it is addressed at
#: keys the contract does NOT contain.
KEY_ENFORCEMENT = {
    'R1': (
        'anatomy_contract',
        'avatar_height.cite',
        'hand_contract',
        'hands.ring_status.evidence',
        'measurements.biacromial_mm.cite',
        'measurements.shoulder_joint_separation_mm.cite',
        'poses.cite',
        'provenance.evidence',
        'provenance.source_blend',
        'skeleton.humanoid_mapping_cite',
        'skeleton.unmapped_cite',
    ),
    'R2': (
        'measurements.biacromial_mm.aliases',
        'measurements.shoulder_joint_separation_mm.band_target_mm',
        'motion_archetype',
        'skeleton.humanoid_mapping_cite_correction.sibling',
    ),
    'R3': (
        'measurements.acromion_surface_width_mm.band_mm',
        'measurements.acromion_surface_width_mm.band_source',
        'measurements.acromion_surface_width_mm.landmark_used',
        'measurements.acromion_surface_width_mm.status',
        'measurements.acromion_surface_width_mm.value_mm',
        'measurements.acromion_surface_width_mm.verdict',
        'measurements.arm_span_mm.band_mm',
        'measurements.arm_span_mm.band_source',
        'measurements.arm_span_mm.landmark_used',
        'measurements.arm_span_mm.status',
        'measurements.arm_span_mm.value_mm',
        'measurements.arm_span_mm.verdict',
        'measurements.biacromial_mm.band_mm',
        'measurements.biacromial_mm.band_source',
        'measurements.biacromial_mm.landmark_used',
        'measurements.biacromial_mm.status',
        'measurements.biacromial_mm.value_mm',
        'measurements.biacromial_mm.verdict',
        'measurements.shoulder_joint_separation_mm.band_mm',
        'measurements.shoulder_joint_separation_mm.band_source',
        'measurements.shoulder_joint_separation_mm.landmark_used',
        'measurements.shoulder_joint_separation_mm.status',
        'measurements.shoulder_joint_separation_mm.value_mm',
        'measurements.shoulder_joint_separation_mm.verdict',
    ),
    'R4': (
        'coordinate_system.blender',
        'coordinate_system.blender.forward',
        'coordinate_system.blender.side_sign',
        'coordinate_system.blender.side_sign.axis',
        'coordinate_system.blender.side_sign.left_is_positive',
        'coordinate_system.blender.units',
        'coordinate_system.blender.up',
        'coordinate_system.unity',
        'coordinate_system.unity.forward',
        'coordinate_system.unity.import_axis_forward',
        'coordinate_system.unity.import_axis_up',
        'coordinate_system.unity.units',
        'coordinate_system.unity.up',
    ),
    'R5': (
        'skeleton.rest_pose',
        'skeleton.rest_pose_tolerance_deg',
    ),
    'R6': (
        'manifest_schemas',
        'manifest_schemas.blender_export',
        'manifest_schemas.unity_import',
    ),
    'R7': (
        'unity_humanoid.animation_type',
        'unity_humanoid.required_mappings_gap',
        'unity_humanoid.required_mappings_gap.consequence',
        'unity_humanoid.required_mappings_gap.finding',
    ),
    'R8': (
        'poses',
        'poses.compare',
        'poses.compare_limits',
        'poses.compare_limits.limits',
        'poses.compare_limits.limits[].comparison',
        'poses.compare_limits.limits[].kind',
        'poses.compare_limits.limits[].known_open',
        'poses.compare_limits.limits[].limit',
        'poses.compare_limits.limits[].limit_bone_mm',
        'poses.compare_limits.limits[].limit_deg',
        'poses.compare_limits.limits[].limit_mesh_mm',
        'poses.compare_limits.limits[].limit_mm',
        'poses.compare_limits.limits[].source',
        'poses.known_trap',
        'poses.required',
    ),
    'R9': (
        'hands.ring_status.measured_generation',
        'hands.ring_status.status',
        'measurements.acromion_surface_width_mm.measured_generation',
        'measurements.arm_span_mm.measured_generation',
        'measurements.biacromial_mm.measured_generation',
        'measurements.shoulder_joint_separation_mm.measured_generation',
        'provenance',
        'provenance.measured_generation',
        'provenance.promoted_master_at_time_of_writing',
        'provenance.source_blend_sha256',
        'provenance.staleness_rule',
    ),
    'R10': (
        'certification_chain_rule.rule_must_equal_pass',
        'certification_chain_rule.rule_no_later_repair',
        'certification_chain_rule.rule_order',
    ),
    'R11': (
        'tolerances.angle_deg',
        'tolerances.scale_relative',
    ),
    'R12': (
        'measurements._producer_requirements.rule_missing_is_fail',
        'measurements._producer_requirements.rule_unmeasured_is_never_pass',
    ),
    'R13': (
        'avatar_height',
        'avatar_height.datum',
        'avatar_height.excludes',
    ),
    'R14': (
        'version',
    ),
    'R15': (),
}


# --------------------------------------------------------------------
# CONTRACT READERS -- the clauses that were unenforced while looking
# enforced.  Lane `z14-parity-readers`, wiring the 98 keys that lane
# `z9-parity-contract-readers` classified SHOULD_BE_READ.
#
# WHY THIS SECTION EXISTS. `contracts/avatar-parity/lord-zyvrax.json`
# is the document that decides whether Unity received the avatar we
# exported. Measured by z9 against a recording proxy: of its 205 key
# paths, 40 were read by anything and 165 were not. Two of the unread
# ones record the verdict **FAIL** -- `shoulder_joint_separation_mm`
# is 410.9003 mm against a band of [339.5, 340.5] -- and no code in
# this repository could refuse on either, because
# `compare_numeric_measurements` compares the EXPORT value against the
# IMPORT value and never against the band. The rig passed semantic
# parity for as long as Blender and Unity agreed about being 70.9 mm
# wrong. That is the campaign's own disease, sitting in the contract
# that is supposed to catch it.
#
# ABSENCE OF EVIDENCE IS FAILURE, and here it is the whole design.
# `Gate.evaluate` returns UNMEASURED rather than FAIL for a missing
# key, so a reader wired to a key nobody produces looks alive forever
# while never running. Every reader below therefore reads the CONTRACT
# clause first and the producer second, and returns UNMEASURED --
# never PASS -- when the producer is absent. Only `READER_PASS`
# satisfies. `read_contract_clauses` on an EMPTY contract must produce
# zero satisfied readers, and `test_parity_readers.py` asserts exactly
# that, because a reader that passes on absence is worse than no
# reader at all.
#
# WHAT THIS SECTION DOES NOT DO. It does not relax, widen or delete a
# band, tolerance, limit or threshold; it adds no waiver; and it moves
# no verdict today. `unity_semantics` is ABSENT on every avatar in
# this repository because no producer has ever written either
# manifest, so the fail-closed downgrade below is unreachable until
# one does. That is asserted, not assumed --
# `test_no_verdict_moves_today`.
# --------------------------------------------------------------------

#: What a reader can conclude. Only the first satisfies anything.
READER_PASS = "PASS"                # measured, and the clause holds
READER_FAIL = "FAIL"                # measured, and the clause is violated
READER_UNMEASURED = "UNMEASURED"    # nobody produced the evidence
READER_UNPROVEN = "UNPROVEN"        # evidence exists and is not binding

READER_SATISFIED = (READER_PASS,)

#: A citation's fate. `UNRESOLVED_HERE` is the one that matters: a
#: path under `builds/` is gitignored and absent from every worker
#: worktree, so "I cannot see it" is NOT "it does not exist". Grading
#: those two the same way is how a lane invents a missing file.
CITE_RESOLVED = "RESOLVED"
CITE_SKIPPED = "SKIPPED"                  # null cite beside a null value
CITE_MISSING_FILE = "MISSING_FILE"
CITE_MISSING_POINTER = "MISSING_POINTER"
CITE_MISSING_ATTRIBUTE = "MISSING_ATTRIBUTE"
CITE_UNRESOLVED_HERE = "UNRESOLVED_HERE"

_CITE_FAILURES = (CITE_MISSING_FILE, CITE_MISSING_POINTER,
                  CITE_MISSING_ATTRIBUTE)

#: File suffixes a citation may name. Anything else after the final
#: dot is read as a MODULE ATTRIBUTE reference -- `poses.cite` names
#: `factory/motion/arm_sweep.POSES`, which is that shape.
_CITE_SUFFIXES = frozenset({
    ".json", ".py", ".md", ".blend", ".fbx", ".txt", ".toml", ".yaml",
    ".yml", ".csv", ".png", ".jpg", ".unitypackage", ".cs", ".prefab",
})

#: Contract pose id -> the pose actually implemented in
#: `factory.motion.poseproof.POSE_SPECS`. MEASURED by lane
#: `z9-parity-contract-readers`, not invented: nine of the ten required
#: poses already exist as committed specs under different ids, and
#: `SPLAY` exists nowhere in `POSE_SPECS`, `poseboards.POSE_VOCABULARY`
#: or `sweep.VRCHAT_GESTURES`.
#:
#: THIS TABLE BELONGS IN THE CONTRACT, not here. It is a mapping
#: between two vocabularies the contract owns one half of, and putting
#: it in code means a contract that renamed a pose would silently stop
#: resolving. It sits here because `contracts/avatar-parity/` is
#: permanently owned by lane `z-parity`. Moving it is a Lead step.
#: Until then a required pose that is NOT in this table reads FAIL, not
#: skipped -- an unmapped name is an unenforced pose.
CONTRACT_POSE_IDS = {
    "T-POSE": "tpose",
    "RELAXED": "arms_down",
    "ARMS-FORWARD": "forward_raise",
    "ELBOW-90": "elbow_90",
    "OPEN": "open_hand",
    "FIST": "fist",
    "POINT": "point",
    "PINCH": "pinch",
    "THUMB-OPPOSITION": "opposition",
    "SPLAY": None,
}

#: Every field a `compare_limits` row may carry a limit in. All five
#: are read on EVERY row, not only on the row that happens to use one,
#: so a row that moved its limit into a different field cannot slip
#: past by being read through a branch that never ran.
_LIMIT_FIELDS = ("limit", "limit_mm", "limit_deg", "limit_bone_mm",
                 "limit_mesh_mm")


def _dig(node, *keys):
    """Walk a contract by successive `.get`, recording every hop.

    Every step is a real `.get` on a real dict so a recording proxy
    sees the read. Returns None the moment the path stops resolving.
    """
    for key in keys:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def _missing(value) -> bool:
    """`semantics._is_missing`, reached without a circular import."""
    from factory.avatar import semantics as semantics_mod
    return semantics_mod._is_missing(value)


def _split_citation(cite: str):
    """One citation -> (path, pointer, attribute).

    Three shapes occur in this contract and all three are resolved:
    a bare path, a `path#/rfc6901/pointer`, and `pkg/mod.ATTR` -- the
    shape `poses.cite` uses for `factory/motion/arm_sweep.POSES`.
    """
    pointer = None
    attribute = None
    path = cite
    if "#" in path:
        path, _, pointer = path.partition("#")
    tail = path.rsplit("/", 1)[-1]
    if "." in tail:
        suffix = "." + tail.rsplit(".", 1)[-1]
        if suffix.lower() not in _CITE_SUFFIXES:
            path, _, attribute = path.rpartition(".")
    return path, pointer, attribute


def resolve_citation(cite, repo_root) -> dict:
    """Does one declared citation actually resolve?

    A citation to a file that does not exist is not a weak citation,
    it is none. `poses.cite` names two, and this is the identical
    defect `humanoid_mapping_cite` carried in contract 1.0.0 and had
    hand-repaired in 1.1.0 -- hand-repaired, so it came straight back
    in a second block. This function is the repair that generalises.
    """
    row = {"cite": cite}
    if cite is None or (isinstance(cite, str) and not cite.strip()):
        row["status"] = CITE_SKIPPED
        row["why"] = "no citation declared"
        return row
    if not isinstance(cite, str):
        row["status"] = CITE_MISSING_FILE
        row["why"] = f"a citation must be a string, got {type(cite).__name__}"
        return row

    path, pointer, attribute = _split_citation(cite)
    row.update({"path": path, "pointer": pointer,
                "attribute": attribute})
    target = Path(repo_root) / path
    if attribute and not target.exists():
        # `pkg/mod.ATTR` -- the module is the `.py` beside the name.
        target = Path(repo_root) / (path + ".py")
        row["path"] = path + ".py"

    if not target.exists():
        # UNDER `builds/` IS A DIFFERENT ANSWER. It is gitignored and
        # absent from every worker worktree, so this process cannot
        # distinguish "never written" from "not checked out here".
        first = path.replace("\\", "/").split("/", 1)[0]
        if first == "builds":
            row["status"] = CITE_UNRESOLVED_HERE
            row["why"] = (
                f"{path} is under builds/, which is gitignored and "
                f"absent from a worker worktree; UNRESOLVED HERE is "
                f"not the same claim as MISSING and this reader will "
                f"not make the stronger one")
            return row
        row["status"] = CITE_MISSING_FILE
        row["why"] = (f"{row['path']} does not exist"
                      + (f", so {attribute!r} is defined nowhere"
                         if attribute else ""))
        return row

    if attribute:
        pattern = re.compile(r"^%s\s*[:=]" % re.escape(attribute),
                             re.MULTILINE)
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            row["status"] = CITE_MISSING_ATTRIBUTE
            row["why"] = f"{row['path']} is unreadable: {exc}"
            return row
        if not pattern.search(text):
            row["status"] = CITE_MISSING_ATTRIBUTE
            row["why"] = (f"{row['path']} defines no module-level "
                          f"{attribute!r}")
            return row

    if pointer:
        document = _read_json(target)
        if document is None:
            row["status"] = CITE_MISSING_POINTER
            row["why"] = (f"{path} is not readable JSON, so its "
                          f"pointer {pointer} cannot resolve")
            return row
        resolved = _pointer(document, pointer)
        if resolved is None:
            row["status"] = CITE_MISSING_POINTER
            row["why"] = f"{pointer} does not resolve inside {path}"
            return row
        row["resolved_type"] = type(resolved).__name__

    row["status"] = CITE_RESOLVED
    row["why"] = "resolves"
    return row


def _reader(rid: str, status: str, why: str, findings=None,
            **facts) -> dict:
    row = {
        "reader": rid,
        "status": status,
        "why": why,
        "keys": list(KEY_ENFORCEMENT.get(rid, ())),
        "findings": list(findings or ()),
        "satisfied": status in READER_SATISFIED,
    }
    row.update(facts)
    return row


def _grade(findings, unmeasured, unproven=()) -> str:
    """FAIL beats UNMEASURED beats UNPROVEN beats PASS.

    A reader is never graded on how many of its checks passed. One
    violated clause is a violated contract.
    """
    if findings:
        return READER_FAIL
    if unmeasured:
        return READER_UNMEASURED
    if unproven:
        return READER_UNPROVEN
    return READER_PASS


# ---- R1 -------------------------------------------------------------

#: Every citation this contract declares, and where it lives.
_CITATION_SITES = (
    ("anatomy_contract", ("anatomy_contract",)),
    ("hand_contract", ("hand_contract",)),
    ("avatar_height.cite", ("avatar_height", "cite")),
    ("hands.ring_status.evidence", ("hands", "ring_status", "evidence")),
    ("measurements.shoulder_joint_separation_mm.cite",
     ("measurements", "shoulder_joint_separation_mm", "cite")),
    ("measurements.biacromial_mm.cite",
     ("measurements", "biacromial_mm", "cite")),
    ("poses.cite", ("poses", "cite")),
    ("provenance.evidence", ("provenance", "evidence")),
    ("provenance.source_blend", ("provenance", "source_blend")),
    ("skeleton.humanoid_mapping_cite",
     ("skeleton", "humanoid_mapping_cite")),
    ("skeleton.unmapped_cite", ("skeleton", "unmapped_cite")),
)


def check_citations(contract: dict, repo_root) -> dict:
    """R1 -- every declared citation resolves.

    FIRES TODAY. `poses.cite` names `factory/motion/poses.py`, which
    does not exist, and `factory/motion/arm_sweep.POSES`, which does
    not exist either -- the real table is `POSES` at
    `blender_scripts/authoring/motion/arm_sweep.py`. Both were
    unreadable by anything before this reader.
    """
    citations = {}
    findings = []
    unmeasured = []
    for label, path in _CITATION_SITES:
        declared = _dig(contract, *path)
        entries = declared if isinstance(declared, list) else [declared]
        rows = [resolve_citation(entry, repo_root) for entry in entries]
        citations[label] = rows
        for row in rows:
            if row["status"] in _CITE_FAILURES:
                findings.append(
                    f"{label}: {row['why']} -- a citation to a target "
                    f"that does not resolve is not a weak citation, it "
                    f"is none")
            elif row["status"] == CITE_UNRESOLVED_HERE:
                unmeasured.append(f"{label}: {row['why']}")
            elif row["status"] == CITE_SKIPPED:
                # ABSENCE OF A CITATION IS NOT A CLEAN BILL. Every one
                # of these eleven sites carries a citation in the live
                # contract, so a null here is a claim that has lost its
                # source, not a claim that never had one. Grading it
                # PASS is how this reader would come to certify a
                # contract that cites nothing at all.
                unmeasured.append(
                    f"{label}: the contract declares no citation, so "
                    f"the claim it supports is unsourced")

    status = _grade(findings, unmeasured)
    return _reader(
        "R1", status,
        f"{len(findings)} citation(s) do not resolve, "
        f"{len(unmeasured)} cannot be checked from this checkout",
        findings, citations=citations, unmeasured=unmeasured)


# ---- R2 -------------------------------------------------------------

def check_contract_consistency(contract: dict, repo_root) -> dict:
    """R2 -- claims this contract makes about OTHER documents hold.

    THE ARCHETYPE CLAUSE IS A COMPARISON, NOT A CONSTANT. When z9
    measured this, the parity contract said `vrchat-humanoid-hand-4`
    and the anatomy contract it cites said `vrchat-humanoid-paw-4`,
    and the two differ over whether `thumb_opposition` is a required
    gate: two contracts about one avatar disagreeing about whether a
    gate runs, with nothing able to notice. Gary has since ruled and
    the anatomy contract is repointed to `hand-4`, so the tree now
    says one thing -- verified at this base, not assumed.

    NO ARCHETYPE NAME IS WRITTEN INTO THIS READER. Hardcoding either
    side would re-open a ruling that is closed and would turn a
    settled decision into a permanent red. What is enforced is that
    the two documents agree, whatever Gary decides they say.
    """
    findings = []
    unmeasured = []
    facts = {}

    declared = contract.get("motion_archetype")
    anatomy_cite = contract.get("anatomy_contract")
    facts["motion_archetype"] = declared
    anatomy = _read_json(Path(repo_root) / anatomy_cite) \
        if isinstance(anatomy_cite, str) else None
    if anatomy is None:
        unmeasured.append(
            f"the anatomy contract {anatomy_cite!r} is unreadable, so "
            f"motion_archetype {declared!r} is compared against nothing")
    else:
        other = anatomy.get("motion_archetype")
        facts["anatomy_motion_archetype"] = other
        if declared != other:
            findings.append(
                f"motion_archetype: this contract declares {declared!r} "
                f"and {anatomy_cite} declares {other!r}; two contracts "
                f"about one avatar disagree, and the archetypes differ "
                f"in which gates are required")

    # An alias is the SAME measurement under a legacy name. It may not
    # carry a different number or a different generation from the
    # entry it aliases, or the legacy gate and the current gate are
    # silently measuring two things.
    measurements = contract.get("measurements") or {}
    for name, spec in measurements.items():
        if name.startswith("_") or not isinstance(spec, dict):
            continue
        for alias in spec.get("aliases") or []:
            target = measurements.get(alias)
            if not isinstance(target, dict):
                findings.append(
                    f"{name}: aliases {alias!r}, which this contract "
                    f"does not declare")
                continue
            for field in ("value_mm", "measured_generation"):
                mine, theirs = spec.get(field), target.get(field)
                if mine != theirs:
                    findings.append(
                        f"{name}: {field} is {mine!r} but its alias "
                        f"{alias!r} carries {theirs!r}; an alias is one "
                        f"measurement under two names and cannot "
                        f"disagree with itself")

        target_mm = spec.get("band_target_mm")
        band = spec.get("band_mm")
        if target_mm is not None and isinstance(band, (list, tuple)) \
                and len(band) == 2:
            try:
                low, high = float(band[0]), float(band[1])
                if not low <= float(target_mm) <= high:
                    findings.append(
                        f"{name}: band_target_mm {target_mm} lies "
                        f"outside its own band [{low}, {high}]")
            except (TypeError, ValueError):
                unmeasured.append(
                    f"{name}: band_target_mm or band_mm is not numeric")

    # `humanoid_mapping_cite_correction.sibling` states a checkable
    # claim in prose. Read the claim, resolve the pointer it names,
    # and verify it -- a claim nobody can parse is a claim nobody can
    # check, and that is itself the finding.
    sibling = _dig(contract, "skeleton",
                   "humanoid_mapping_cite_correction", "sibling")
    facts["sibling_claim"] = sibling
    mapping_cite = _dig(contract, "skeleton", "humanoid_mapping_cite")
    unmapped = ((contract.get("unity_humanoid") or {})
                .get("intentionally_unmapped") or [])
    if not isinstance(sibling, str) or not sibling.strip():
        unmeasured.append(
            "skeleton.humanoid_mapping_cite_correction.sibling declares "
            "no claim to check")
    else:
        match = re.search(r"#(/[\w/~\-]+)", sibling)
        if match is None or not isinstance(mapping_cite, str):
            findings.append(
                "skeleton.humanoid_mapping_cite_correction.sibling makes "
                "a claim with no resolvable pointer in it, so nothing "
                "can ever check it")
        else:
            document = mapping_cite.split("#", 1)[0]
            row = resolve_citation(document + "#" + match.group(1),
                                   repo_root)
            facts["sibling_pointer"] = row
            if row["status"] != CITE_RESOLVED:
                findings.append(
                    f"skeleton.humanoid_mapping_cite_correction.sibling: "
                    f"{row['why']}")
            else:
                resolved = _pointer(
                    _read_json(Path(repo_root) / document),
                    match.group(1))
                if sorted(resolved or []) != sorted(unmapped):
                    findings.append(
                        f"skeleton.humanoid_mapping_cite_correction."
                        f"sibling claims {match.group(1)} matches "
                        f"intentionally_unmapped exactly; measured "
                        f"{sorted(resolved or [])} against "
                        f"{sorted(unmapped)}")

    status = _grade(findings, unmeasured)
    return _reader("R2", status,
                   f"{len(findings)} cross-document claim(s) do not hold",
                   findings, unmeasured=unmeasured, **facts)


# ---- R3 -------------------------------------------------------------

def check_measurement_bands(measurements, contract: dict) -> dict:
    """R3 -- a measured value lies inside its declared band.

    THE LARGEST GAP IN THE CONTRACT AND THE WORST.
    `compare_numeric_measurements` compares the EXPORT value against
    the IMPORT value within `tolerances.position_mm`. It never
    compares either against `band_mm`. So
    `shoulder_joint_separation_mm` records 410.9003 mm against a band
    of [339.5, 340.5] and a recorded verdict of FAIL, the contract
    writes the failure down, and no code in this repository can refuse
    on it. Two written-down failures, zero enforcement.

    THE RECORDED VERDICT IS RECOMPUTED, NOT TRUSTED. A hand-edited
    PASS over a failing number is a false green with a paper trail, so
    a recorded verdict that disagrees with the recomputation is itself
    a finding.
    """
    findings = []
    unmeasured = []
    unproven = []
    rows = {}
    supplied = measurements if isinstance(measurements, dict) else {}

    declared = contract.get("measurements") or {}
    if not [n for n in declared if not n.startswith("_")]:
        # A CONTRACT THAT DECLARES NO MEASUREMENT CANNOT PASS THIS
        # READER. Zero specs means zero comparisons, and a reader that
        # returns PASS because it had nothing to check is the exact
        # false green this section exists to end.
        unmeasured.append(
            "the contract declares no measurement, so no band exists "
            "for any value to be refused on")

    for name, spec in declared.items():
        if name.startswith("_") or not isinstance(spec, dict):
            continue
        band = spec.get("band_mm")
        band_source = spec.get("band_source")
        recorded_verdict = spec.get("verdict")
        contract_value = spec.get("value_mm")
        contract_status = spec.get("status")
        contract_landmark = spec.get("landmark_used")

        entry = supplied.get(name)
        entry = entry if isinstance(entry, dict) else {}
        value = entry.get("value_mm")
        status_field = entry.get("status")
        landmark = entry.get("landmark_used")
        source = "producer"
        if _missing(value):
            # No producer value: fall back to the contract's own
            # recorded stamp. That is evidence of a kind -- it was
            # measured by a named lane against a cited file -- but it
            # is NOT this run's measurement, so a value that clears
            # the band this way reads UNPROVEN, never PASS.
            value = contract_value
            status_field = contract_status
            landmark = contract_landmark
            source = "contract_record"

        row = {"source": source, "value_mm": value,
               "status": status_field, "landmark_used": landmark,
               "band_mm": band, "band_source": band_source,
               "recorded_verdict": recorded_verdict}
        rows[name] = row

        if _missing(band) or not isinstance(band, (list, tuple)) \
                or len(band) != 2:
            row["verdict"] = READER_UNMEASURED
            row["why"] = (f"band_mm is {band!r} -- {band_source!r}")
            unmeasured.append(
                f"{name}: no usable band_mm, so no value can be "
                f"refused on it; UNSOURCED never satisfies")
            continue
        if _missing(status_field) or _missing(value) \
                or _missing(landmark):
            row["verdict"] = READER_UNMEASURED
            row["why"] = (
                f"status={status_field!r} value_mm={value!r} "
                f"landmark_used={landmark!r}; an absence never PASSES")
            unmeasured.append(
                f"{name}: status/value_mm/landmark_used is absent or "
                f"unmeasured, so the band cannot be applied")
            continue
        try:
            numeric = float(value)
            low, high = float(band[0]), float(band[1])
        except (TypeError, ValueError):
            row["verdict"] = READER_UNMEASURED
            unmeasured.append(
                f"{name}: value_mm {value!r} or band {band!r} is not "
                f"numeric")
            continue

        recomputed = READER_PASS if low <= numeric <= high \
            else READER_FAIL
        row["recomputed"] = recomputed
        row["outside_by_mm"] = (0.0 if recomputed == READER_PASS
                                else round(min(abs(numeric - low),
                                               abs(numeric - high)), 4))
        if recomputed == READER_FAIL:
            row["verdict"] = READER_FAIL
            findings.append(
                f"{name}: {numeric} mm is outside its declared band "
                f"[{low}, {high}] by {row['outside_by_mm']} mm "
                f"(band_source: {band_source!r})")
        elif source == "producer":
            row["verdict"] = READER_PASS
        else:
            row["verdict"] = READER_UNPROVEN
            unproven.append(
                f"{name}: {numeric} mm is inside its band, but the "
                f"value is the CONTRACT's own recorded stamp and not a "
                f"measurement made by this run")

        if isinstance(recorded_verdict, str) \
                and not _missing(recorded_verdict) \
                and recorded_verdict != recomputed:
            findings.append(
                f"{name}: the contract records verdict "
                f"{recorded_verdict!r} and the recomputation says "
                f"{recomputed!r}; a recorded verdict that disagrees "
                f"with the number beside it is a hand edit, not a "
                f"measurement")

    status = _grade(findings, unmeasured, unproven)
    return _reader("R3", status,
                   f"{len(findings)} measurement(s) violate their "
                   f"declared band or their own recorded verdict",
                   findings, measurements=rows, unmeasured=unmeasured,
                   unproven=unproven)


# ---- R4 -------------------------------------------------------------

def check_coordinate_system(export, import_, contract: dict) -> dict:
    """R4 -- each engine declares the axis convention it used.

    The contract declares Blender Z-up / -Y-forward and Unity Y-up /
    Z-forward and the FBX axis settings that convert between them, and
    NOTHING READS ANY OF IT -- the presence of the block is checked,
    its contents are compared by nothing. `side_sign` is the sharp
    one: it decides which side of the body is Left, so a sign flip
    there is the left/right swap defect at its source.

    No producer emits a `coordinate_system` block today, so this reads
    UNMEASURED. It is UNMEASURED LOUDLY: the clause is named, the
    producer is named, and UNMEASURED does not satisfy.
    """
    findings = []
    unmeasured = []

    # THE CONTRACT CLAUSE IS READ FIRST, unconditionally, before any
    # producer is consulted. A reader that returns early on an absent
    # producer never reads its own clause and is indistinguishable
    # from a reader that does not exist.
    blender = _dig(contract, "coordinate_system", "blender") or {}
    unity = _dig(contract, "coordinate_system", "unity") or {}
    side_sign = blender.get("side_sign") if isinstance(blender, dict) else None
    side_sign = side_sign if isinstance(side_sign, dict) else {}
    declared = {
        "blender": {
            "up": blender.get("up"),
            "forward": blender.get("forward"),
            "units": blender.get("units"),
            "side_sign_axis": side_sign.get("axis"),
            "side_sign_left_is_positive": side_sign.get(
                "left_is_positive"),
        },
        "unity": {
            "up": unity.get("up"),
            "forward": unity.get("forward"),
            "units": unity.get("units"),
            "import_axis_forward": unity.get("import_axis_forward"),
            "import_axis_up": unity.get("import_axis_up"),
        },
    }

    for engine, fields in declared.items():
        for field, value in fields.items():
            if _missing(value) and value is not True and value is not False:
                findings.append(
                    f"coordinate_system.{engine}.{field} is not "
                    f"declared, so the axis convention on that side is "
                    f"unconstrained")

    for side, manifest, engine in (("export", export, "blender"),
                                   ("import", import_, "unity")):
        block = (manifest or {}).get("coordinate_system")
        if not isinstance(block, dict) or not block:
            unmeasured.append(
                f"the {side} producer declares no coordinate_system "
                f"block, so its axis convention is compared against "
                f"nothing; absence of evidence is FAILURE, and this "
                f"reader will not pass on it")
            continue
        for field in ("up", "forward", "units"):
            actual = block.get(field)
            expected = declared[engine][field]
            if _missing(actual):
                unmeasured.append(
                    f"{side} producer declares no coordinate_system."
                    f"{field}")
            elif expected is not None and actual != expected:
                findings.append(
                    f"{side} coordinate_system.{field} is {actual!r}, "
                    f"contract declares {expected!r}")
        if engine == "blender":
            sign = block.get("side_sign")
            sign = sign if isinstance(sign, dict) else {}
            for field, key in (("axis", "side_sign_axis"),
                               ("left_is_positive",
                                "side_sign_left_is_positive")):
                actual = sign.get(field)
                expected = declared["blender"][key]
                if actual is None:
                    unmeasured.append(
                        f"{side} producer declares no side_sign.{field}; "
                        f"which side of the body is Left is therefore "
                        f"unconstrained")
                elif actual != expected:
                    findings.append(
                        f"{side} side_sign.{field} is {actual!r}, "
                        f"contract declares {expected!r} -- a side_sign "
                        f"flip IS the left/right swap defect")
            settings = (manifest or {}).get("fbx_export_settings")
            settings = settings if isinstance(settings, dict) else {}
            for field, key in (("axis_forward", "import_axis_forward"),
                               ("axis_up", "import_axis_up")):
                actual = settings.get(field)
                expected = declared["unity"][key]
                if _missing(actual):
                    unmeasured.append(
                        f"the export declares no fbx_export_settings."
                        f"{field}, so the axis conversion Unity will "
                        f"apply is compared against nothing")
                elif expected is not None and actual != expected:
                    findings.append(
                        f"fbx_export_settings.{field} is {actual!r}, "
                        f"contract requires Unity's {expected!r}")

    status = _grade(findings, unmeasured)
    return _reader("R4", status,
                   f"{len(findings)} axis-convention violation(s), "
                   f"{len(unmeasured)} unmeasured",
                   findings, declared=declared, unmeasured=unmeasured)


# ---- R5 -------------------------------------------------------------

def check_rest_pose(export, import_, contract: dict) -> dict:
    """R5 -- both producers measured in the rest pose the contract names.

    THE MOST EXPENSIVE GAP IN THE LIST. Every landmark in this
    contract is rest-pose dependent, and this repository has already
    paid for it once: `docs/r14` records 50.370 mm of bideltoid
    difference between a HANG-POSE record and a REST-pose probe. A
    producer that measured an A-pose rest violates nothing today.
    """
    findings = []
    unmeasured = []
    expected = _dig(contract, "skeleton", "rest_pose")
    tolerance = _dig(contract, "skeleton", "rest_pose_tolerance_deg")

    if _missing(expected):
        findings.append(
            "skeleton.rest_pose is not declared, so no producer can be "
            "held to a rest pose at all")
    if tolerance is None:
        findings.append(
            "skeleton.rest_pose_tolerance_deg is not declared, so a "
            "per-joint rest deviation has no limit")

    for side, manifest in (("export", export), ("import", import_)):
        block = (manifest or {}).get("skeleton")
        block = block if isinstance(block, dict) else {}
        actual = block.get("rest_pose")
        if _missing(actual):
            unmeasured.append(
                f"the {side} producer declares no skeleton.rest_pose, "
                f"so every landmark it reports is attributed to no "
                f"pose; 50.370 mm of bideltoid is what that costs")
        elif not _missing(expected) and actual != expected:
            findings.append(
                f"{side} rest_pose is {actual!r}, contract requires "
                f"{expected!r}")
        deviation = block.get("rest_pose_max_deviation_deg")
        if deviation is None:
            unmeasured.append(
                f"the {side} producer reports no "
                f"rest_pose_max_deviation_deg, so "
                f"rest_pose_tolerance_deg {tolerance!r} bounds nothing")
        elif tolerance is not None:
            try:
                if float(deviation) > float(tolerance):
                    findings.append(
                        f"{side} rest pose deviates {deviation} deg, "
                        f"limit {tolerance} deg")
            except (TypeError, ValueError):
                unmeasured.append(
                    f"{side} rest_pose_max_deviation_deg "
                    f"{deviation!r} is not numeric")

    status = _grade(findings, unmeasured)
    return _reader("R5", status,
                   f"{len(findings)} rest-pose violation(s), "
                   f"{len(unmeasured)} unmeasured",
                   findings, rest_pose=expected, tolerance_deg=tolerance,
                   unmeasured=unmeasured)


# ---- R6 -------------------------------------------------------------

def check_manifest_schemas(export, import_, contract: dict) -> dict:
    """R6 -- the manifests match the schemas THE CONTRACT declares.

    Today `compare_semantics` validates against the module constants
    `semantics.EXPORT_SCHEMA` / `IMPORT_SCHEMA`, so a contract that
    named a third schema would be checked by the module's own idea of
    the answer and would never object. Same benign-but-decorative
    shape as `animation_type`: identical value, no connection.
    """
    from factory.avatar import semantics as semantics_mod

    findings = []
    unmeasured = []
    schemas = contract.get("manifest_schemas")
    schemas = schemas if isinstance(schemas, dict) else {}
    declared = {
        "export": schemas.get("blender_export"),
        "import": schemas.get("unity_import"),
    }
    module = {"export": semantics_mod.EXPORT_SCHEMA,
              "import": semantics_mod.IMPORT_SCHEMA}

    for side in ("export", "import"):
        if _missing(declared[side]):
            findings.append(
                f"manifest_schemas declares no {side} schema, so the "
                f"{side} manifest is validated only by this module's "
                f"own constant")
        elif declared[side] != module[side]:
            findings.append(
                f"manifest_schemas declares {declared[side]!r} for the "
                f"{side} manifest and semantics validates against "
                f"{module[side]!r}; the contract's declaration is "
                f"decorative")

    for side, manifest in (("export", export), ("import", import_)):
        if manifest is None:
            unmeasured.append(
                f"no {side} manifest exists, so its schema is compared "
                f"against nothing")
            continue
        actual = manifest.get("schema")
        if _missing(actual):
            findings.append(f"the {side} manifest declares no schema")
        elif not _missing(declared[side]) and actual != declared[side]:
            findings.append(
                f"{side} manifest schema is {actual!r}, contract "
                f"declares {declared[side]!r}")

    status = _grade(findings, unmeasured)
    return _reader("R6", status,
                   f"{len(findings)} schema violation(s), "
                   f"{len(unmeasured)} unmeasured",
                   findings, declared=declared, module=module,
                   unmeasured=unmeasured)


# ---- R7 -------------------------------------------------------------

def check_humanoid_slot_coverage(import_manifest, contract: dict,
                                 repo_root) -> dict:
    """R7 -- no humanoid slot is unconstrained in BOTH directions.

    `compare_humanoid` checks that required slots are present and that
    intentionally-unmapped slots are absent. A slot in NEITHER list is
    unconstrained both ways: `required_mappings` names 47 and
    `intentionally_unmapped` names 6, the shipped rig maps 49, and
    `Jaw` and `UpperChest` are in neither list -- so a rebuild that
    silently dropped either would violate nothing.

    `animation_type` is the smaller half. `compare_humanoid` compares
    against the hardcoded literal `"Humanoid"`, not against the
    contract's key, so the contract's own declaration is inert. Same
    value today, so this is not a false green -- it is a clause with
    no wire.
    """
    findings = []
    unmeasured = []
    unity_humanoid = contract.get("unity_humanoid") or {}
    declared_type = unity_humanoid.get("animation_type")
    gap = unity_humanoid.get("required_mappings_gap") or {}
    recorded_finding = gap.get("finding") if isinstance(gap, dict) else None
    consequence = gap.get("consequence") if isinstance(gap, dict) else None
    required = list(unity_humanoid.get("required_mappings") or [])
    unmapped = list(unity_humanoid.get("intentionally_unmapped") or [])

    if _missing(declared_type):
        findings.append(
            "unity_humanoid.animation_type is not declared, so "
            "compare_humanoid's literal 'Humanoid' is answerable to "
            "nothing")

    mapped = None
    source = None
    humanoid = (import_manifest or {}).get("humanoid")
    if isinstance(humanoid, dict) and humanoid.get("mapped_bones"):
        mapped = set(humanoid["mapped_bones"])
        source = "import manifest"
        actual_type = humanoid.get("animation_type")
        if _missing(actual_type):
            findings.append(
                "the import manifest declares no animation_type")
        elif not _missing(declared_type) and actual_type != declared_type:
            findings.append(
                f"import animation_type is {actual_type!r}, contract "
                f"declares {declared_type!r}")
    else:
        unmeasured.append(
            "no Unity import manifest declares mapped_bones, so "
            "animation_type is compared against nothing")
        # The gap itself is still checkable TODAY, through the
        # citation the contract already declares.
        cite = _dig(contract, "skeleton", "humanoid_mapping_cite")
        row = resolve_citation(cite, repo_root) if cite else None
        if row and row["status"] == CITE_RESOLVED:
            document = _read_json(Path(repo_root) / row["path"])
            entries = _pointer(document, row["pointer"]) or []
            names = {e.get("human") for e in entries
                     if isinstance(e, dict) and e.get("human")}
            if names:
                mapped = names
                source = f"{cite} (the contract's own citation)"

    if mapped is None:
        unmeasured.append(
            "no document names the humanoid slots this rig maps, so "
            "required_mappings_gap cannot be recomputed")
    else:
        unconstrained = sorted(mapped - set(required) - set(unmapped))
        if unconstrained:
            findings.append(
                f"humanoid slot(s) {unconstrained} are mapped in "
                f"{source} and appear in neither required_mappings nor "
                f"intentionally_unmapped -- unconstrained in both "
                f"directions. {consequence!r}")
        if recorded_finding and not unconstrained:
            findings.append(
                "unity_humanoid.required_mappings_gap still records a "
                "finding while no slot is unconstrained; the record is "
                "stale and would keep a closed gap open")
        elif unconstrained and _missing(recorded_finding):
            findings.append(
                "unity_humanoid.required_mappings_gap records no "
                "finding while slots are unconstrained")

    status = _grade(findings, unmeasured)
    return _reader("R7", status,
                   f"{len(findings)} humanoid-coverage violation(s)",
                   findings, animation_type=declared_type,
                   required_count=len(required),
                   unmapped_count=len(unmapped),
                   mapped_source=source, unmeasured=unmeasured)


# ---- R8 -------------------------------------------------------------

def compare_poses(export, import_, contract: dict) -> dict:
    """R8 -- the pose block is enforced, and it is not vapour.

    Nine of the ten required poses already exist as committed specs in
    `factory.motion.poseproof.POSE_SPECS` under different ids;
    `SPLAY` exists nowhere in the repository. A named comparison with
    no limit cannot fail, which is the exact defect visible in the
    headset capture where the left hand read splayed and the right
    curled -- so `left_right_symmetry` is checked against its own row,
    and that row carries a 6.16 mm mesh mirror asymmetry against a
    0.05 mm limit, 123x over, recorded open and unverified.
    """
    findings = []
    unmeasured = []
    unproven = []

    poses = contract.get("poses") or {}
    required = list(poses.get("required") or [])
    comparisons = list(poses.get("compare") or [])
    known_trap = poses.get("known_trap")
    limits_block = poses.get("compare_limits") or {}
    rows = list(limits_block.get("limits") or []) \
        if isinstance(limits_block, dict) else []

    if not required:
        findings.append("poses.required names no pose at all")
    if not comparisons:
        findings.append("poses.compare names no comparison at all")

    # Every required pose must resolve to something implemented.
    try:
        from factory.motion import poseproof as poseproof_mod
        implemented = set(poseproof_mod.POSE_SPECS)
    except Exception:                                   # pragma: no cover
        implemented = None
    pose_rows = {}
    for name in required:
        target = CONTRACT_POSE_IDS.get(name, "__UNMAPPED__")
        if target == "__UNMAPPED__":
            pose_rows[name] = {"spec": None, "status": READER_FAIL}
            findings.append(
                f"required pose {name!r} maps to no implemented pose "
                f"spec; an unmapped pose name is an unenforced pose")
        elif target is None:
            pose_rows[name] = {"spec": None, "status": READER_FAIL}
            findings.append(
                f"required pose {name!r} exists nowhere in the "
                f"repository -- not in POSE_SPECS, not in "
                f"poseboards.POSE_VOCABULARY, not in "
                f"sweep.VRCHAT_GESTURES; the contract requires a pose "
                f"that cannot be produced")
        elif implemented is None:
            pose_rows[name] = {"spec": target,
                               "status": READER_UNMEASURED}
            unmeasured.append(
                f"factory.motion.poseproof did not import, so "
                f"{name!r} -> {target!r} is unverified")
        elif target not in implemented:
            pose_rows[name] = {"spec": target, "status": READER_FAIL}
            findings.append(
                f"required pose {name!r} maps to spec {target!r}, "
                f"which POSE_SPECS does not define")
        else:
            pose_rows[name] = {"spec": target, "status": READER_PASS}

    # Every named comparison must have a row, and every row must carry
    # a usable limit.
    by_name = {}
    limit_rows = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("comparison")
        kind = row.get("kind")
        source = row.get("source")
        known_open = row.get("known_open")
        # ALL FIVE limit fields are read on EVERY row, never through a
        # branch that a differently-shaped row would skip.
        values = {field: row.get(field) for field in _LIMIT_FIELDS}
        by_name[name] = row
        limit = None
        for field in _LIMIT_FIELDS:
            value = values[field]
            if value is None:
                continue
            if isinstance(value, str):
                continue
            limit = (field, value)
            break
        entry = {"kind": kind, "source": source,
                 "known_open": known_open, "limit": limit,
                 "values": values}
        limit_rows[name] = entry

        if _missing(kind):
            findings.append(
                f"poses.compare_limits row {name!r} declares no kind, "
                f"so its limit cannot be applied in any direction")
        if limit is None:
            entry["status"] = READER_UNMEASURED
            unmeasured.append(
                f"{name}: no sourced limit ({values!r}) -- "
                f"{source!r}; UNSOURCED never PASSES and a named "
                f"comparison with no limit cannot fail")
        elif _missing(source):
            entry["status"] = READER_UNMEASURED
            unmeasured.append(
                f"{name}: limit {limit[1]!r} cites no source, so it is "
                f"an invented number")
        elif not _missing(known_open):
            entry["status"] = READER_UNPROVEN
            unproven.append(
                f"{name}: an open violation is recorded against this "
                f"comparison and is UNVERIFIED -- {known_open!r}. A "
                f"recorded open violation is not a waiver.")
        else:
            entry["status"] = READER_PASS

    for name in comparisons:
        if name not in by_name:
            findings.append(
                f"poses.compare names {name!r} and compare_limits "
                f"gives it no row, so that comparison is UNENFORCED "
                f"rather than passing")
    for name in by_name:
        if name not in comparisons:
            findings.append(
                f"poses.compare_limits carries a row for {name!r}, "
                f"which poses.compare does not name")

    # THE TRAP IS PART OF THE CONTRACT, not a footnote. Until a pose
    # is proven to move what its name claims, no comparison made in it
    # is binding.
    if not _missing(known_trap):
        unproven.append(
            f"poses.known_trap is recorded and unretracted -- "
            f"{known_trap!r} -- so no pose comparison is binding until "
            f"each pose is proven to move what its name claims")

    for side, manifest in (("export", export), ("import", import_)):
        samples = (manifest or {}).get("poses")
        if not isinstance(samples, dict) or not samples:
            unmeasured.append(
                f"the {side} producer supplies no pose samples, so "
                f"every comparison in poses.compare is unmeasured")
            continue
        for name in required:
            if name not in samples:
                findings.append(
                    f"required pose {name!r} is absent from the {side} "
                    f"producer's samples")

    status = _grade(findings, unmeasured, unproven)
    return _reader("R8", status,
                   f"{len(findings)} pose violation(s), "
                   f"{len(unmeasured)} unmeasured, "
                   f"{len(unproven)} unproven",
                   findings, poses=pose_rows, limits=limit_rows,
                   unmeasured=unmeasured, unproven=unproven)


# ---- R9 -------------------------------------------------------------

def check_provenance_staleness(contract: dict, repo_root,
                               generation=None, export=None) -> dict:
    """R9 -- the CONTRACT's own generation stamp is compared to something.

    THE CORRECTION. `check_unity_semantics` does enforce a staleness
    rule -- against the `generation` argument its caller passed. It
    never reads `contract["provenance"]`, while its docstring cites
    "the contract's staleness_rule". So a staleness rule is enforced
    and the contract's own stamp, the thing that says which generation
    every recorded value in the document came from, is compared to
    nothing. Every measurement R3 reads is immune to going stale.
    """
    findings = []
    unmeasured = []
    provenance = contract.get("provenance") or {}
    stamp = provenance.get("measured_generation")
    rule = provenance.get("staleness_rule")
    blend_sha = provenance.get("source_blend_sha256")
    promoted = provenance.get("promoted_master_at_time_of_writing")
    facts = {"measured_generation": stamp,
             "promoted_master_at_time_of_writing": promoted}

    if _missing(stamp):
        findings.append(
            "provenance.measured_generation is absent, so no recorded "
            "value in this contract can be attributed to a generation")
    if _missing(rule):
        findings.append(
            "provenance.staleness_rule is absent, so this contract has "
            "not adopted the rule that a differing generation is never "
            "PASS")

    # Every measurement carries its own generation. It must agree with
    # the document's stamp, or two values in one contract describe two
    # different rigs.
    for name, spec in (contract.get("measurements") or {}).items():
        if name.startswith("_") or not isinstance(spec, dict):
            continue
        own = spec.get("measured_generation")
        if _missing(own):
            if not _missing(spec.get("status")) \
                    and not _missing(spec.get("value_mm")):
                findings.append(
                    f"{name}: carries a value with no "
                    f"measured_generation, so it can never be found "
                    f"stale")
        elif not _missing(stamp) and own != stamp:
            findings.append(
                f"{name}: measured_generation {own!r} differs from "
                f"provenance.measured_generation {stamp!r} -- "
                f"{rule!r}")

    ring_generation = _dig(contract, "hands", "ring_status",
                           "measured_generation")
    ring_status = _dig(contract, "hands", "ring_status", "status")
    facts["ring_status"] = ring_status
    facts["ring_measured_generation"] = ring_generation
    if _missing(ring_generation):
        findings.append(
            "hands.ring_status carries no measured_generation, so the "
            "evidence that the four-digit contract is met cannot be "
            "found stale and can be quoted as current forever")
    elif not _missing(stamp) and ring_generation != stamp:
        findings.append(
            f"hands.ring_status was measured on {ring_generation!r}, "
            f"not on the contract's stamp {stamp!r}; its status "
            f"{ring_status!r} is STALE and may not be quoted as current")
    if generation and not _missing(ring_generation) \
            and ring_generation != generation:
        findings.append(
            f"hands.ring_status was measured on {ring_generation!r} "
            f"and the generation under certification is {generation!r}; "
            f"its status {ring_status!r} is STALE")

    if generation is None:
        unmeasured.append(
            "no generation is under certification here, so the "
            "contract's stamp is compared against nothing external")
    elif not _missing(stamp) and generation != stamp:
        findings.append(
            f"the generation under certification is {generation!r} and "
            f"this contract's recorded values were measured on "
            f"{stamp!r}; every band verdict in it is STALE -- {rule!r}")

    exported = (export or {}).get("generation")
    if exported and not _missing(stamp) and exported != stamp:
        findings.append(
            f"the export manifest describes generation {exported!r} "
            f"and this contract was measured on {stamp!r}")

    # THE BLEND DIGEST. Directly checkable whenever the blend is
    # present, and checked by nothing. `builds/` is gitignored and
    # absent from a worker worktree, so UNRESOLVED HERE is reported as
    # UNMEASURED and never as a missing file.
    blend = provenance.get("source_blend")
    if _missing(blend_sha):
        findings.append(
            "provenance.source_blend_sha256 is absent, so the document "
            "is bound to no bytes")
    elif isinstance(blend, str):
        target = Path(repo_root) / blend
        if target.exists():
            actual = sha256_file(target)
            facts["source_blend_sha256_actual"] = actual
            if actual != blend_sha:
                findings.append(
                    f"provenance.source_blend_sha256 is {blend_sha!r} "
                    f"and {blend} hashes to {actual!r}; the contract "
                    f"describes bytes that are not there")
        else:
            unmeasured.append(
                f"{blend} is not present in this checkout, so "
                f"source_blend_sha256 is unverified -- UNRESOLVED HERE "
                f"is not the same claim as MISSING")
    if _missing(promoted):
        findings.append(
            "provenance.promoted_master_at_time_of_writing is absent, "
            "so this contract records no master it was written against")
    elif generation is None:
        unmeasured.append(
            f"promoted_master_at_time_of_writing is {promoted!r} and "
            f"there is no generation under certification to compare it "
            f"against")

    status = _grade(findings, unmeasured)
    return _reader("R9", status,
                   f"{len(findings)} staleness violation(s), "
                   f"{len(unmeasured)} unmeasured",
                   findings, unmeasured=unmeasured, **facts)


# ---- R11 ------------------------------------------------------------

def check_unconsumed_tolerances(export, import_, contract: dict,
                                pose_reader=None) -> dict:
    """R11 -- the two tolerances that bound nothing.

    `angle_deg` is declared as the source of the `wrist_orientation`
    limit, so the two must agree -- otherwise the contract cites
    itself and disagrees with itself. `scale_relative` has NO consumer
    of any kind: no quantity in this contract is a scale. That is
    exactly where an FBX 100x / 0.01x unit error lands, and it is
    invisible to all four measurement checks, because they compare
    export against import and a scale error applied at import moves
    only one side.
    """
    findings = []
    unmeasured = []
    tolerances = contract.get("tolerances") or {}
    angle_deg = tolerances.get("angle_deg")
    scale_relative = tolerances.get("scale_relative")

    if angle_deg is None:
        findings.append(
            "tolerances.angle_deg is not declared, so no orientation "
            "delta has a limit")
    else:
        row = (pose_reader or {}).get("limits", {}).get(
            "wrist_orientation") or {}
        cited = (row.get("values") or {}).get("limit_deg")
        if cited is None:
            unmeasured.append(
                "no wrist_orientation limit row was read, so "
                "tolerances.angle_deg bounds nothing")
        elif cited != angle_deg:
            findings.append(
                f"poses.compare_limits wrist_orientation declares "
                f"limit_deg {cited!r} and cites this contract's "
                f"tolerances.angle_deg, which is {angle_deg!r}; the "
                f"contract disagrees with itself")

    if scale_relative is None:
        findings.append(
            "tolerances.scale_relative is not declared, so a uniform "
            "scale error has no limit")
    else:
        scales = {}
        for side, manifest in (("export", export), ("import", import_)):
            value = (manifest or {}).get("uniform_scale")
            if value is None:
                value = _dig(manifest or {}, "skeleton", "uniform_scale")
            scales[side] = value
        if scales["export"] is None or scales["import"] is None:
            unmeasured.append(
                f"neither producer reports a uniform_scale, so "
                f"tolerances.scale_relative {scale_relative!r} bounds "
                f"nothing -- and an FBX 100x or 0.01x unit error lands "
                f"exactly here, invisible to every measurement check "
                f"because those compare export against import and an "
                f"import-side scale moves only one side")
        else:
            try:
                a, b = float(scales["export"]), float(scales["import"])
                if a and abs(a - b) / abs(a) > float(scale_relative):
                    findings.append(
                        f"uniform scale export {a} vs import {b} "
                        f"exceeds scale_relative {scale_relative}")
            except (TypeError, ValueError, ZeroDivisionError):
                unmeasured.append(
                    f"uniform_scale {scales!r} is not comparable")

    status = _grade(findings, unmeasured)
    return _reader("R11", status,
                   f"{len(findings)} tolerance violation(s), "
                   f"{len(unmeasured)} unmeasured",
                   findings, angle_deg=angle_deg,
                   scale_relative=scale_relative, unmeasured=unmeasured)


# ---- R12 ------------------------------------------------------------

def check_stated_rules_are_implemented(contract: dict) -> dict:
    """R12 -- the rule text beside an implemented rule becomes load-bearing.

    `rule_missing_is_fail` and `rule_unmeasured_is_never_pass` are
    both genuinely enforced -- by `check_required_presence` and by
    `_is_missing` / `MISSING_TOKENS`. The risk was never a false green
    today; it is that softening either sentence would change nothing
    and nobody would learn that from the code. So this reader asserts
    BOTH halves: that the contract still states the rule, and that the
    implementation still behaves the way the sentence says. Either
    side going quiet is a finding.
    """
    from factory.avatar import semantics as semantics_mod

    findings = []
    reqs = _dig(contract, "measurements", "_producer_requirements") or {}
    missing_is_fail = reqs.get("rule_missing_is_fail")
    unmeasured_never_pass = reqs.get("rule_unmeasured_is_never_pass")

    if _missing(missing_is_fail):
        findings.append(
            "measurements._producer_requirements.rule_missing_is_fail "
            "is absent; the contract no longer states the rule the "
            "code implements")
    else:
        probe = semantics_mod.check_required_presence(
            {}, contract, "measurements", "export")
        if not probe:
            findings.append(
                f"the contract states {missing_is_fail!r} and "
                f"check_required_presence produced no finding for a "
                f"producer that supplied nothing; the sentence has "
                f"stopped being true")

    if _missing(unmeasured_never_pass):
        findings.append(
            "measurements._producer_requirements."
            "rule_unmeasured_is_never_pass is absent; the contract no "
            "longer states the rule the code implements")
    elif not semantics_mod._is_missing("UNMEASURED"):
        findings.append(
            f"the contract states {unmeasured_never_pass!r} and "
            f"semantics no longer treats 'UNMEASURED' as an absence")

    status = _grade(findings, ())
    return _reader("R12", status,
                   f"{len(findings)} stated rule(s) the code no longer "
                   f"implements", findings,
                   rule_missing_is_fail=missing_is_fail,
                   rule_unmeasured_is_never_pass=unmeasured_never_pass)


# ---- R13 ------------------------------------------------------------

#: Measurement names that are a stature. A height rule that governs no
#: measurement governs nothing, and this is how the reader tells.
_HEIGHT_MEASUREMENTS = ("stature_mm", "avatar_height_mm", "height_mm",
                        "crown_height_mm")


def check_height_datum(measurements, contract: dict) -> dict:
    """R13 -- a height declares its datum and its exclusions.

    THE BLOCK GOVERNS A QUANTITY THE CONTRACT DOES NOT MEASURE.
    `avatar_height` states the rule -- crown, excluding Ear -- and
    `measurements` contains no height entry for it to apply to. The
    ears are 158.9 mm of shell above the crown, so the rule is worth
    something; it is simply wired to nothing, and this reader says so
    rather than passing.
    """
    findings = []
    unmeasured = []
    block = contract.get("avatar_height") or {}
    datum = block.get("datum")
    excludes = list(block.get("excludes") or [])

    if _missing(datum):
        findings.append(
            "avatar_height.datum is not declared, so a mesh "
            "bounding-box top cannot be refused as a stature")
    if not excludes:
        findings.append(
            "avatar_height.excludes is empty, so nothing keeps 158.9 mm "
            "of ear shell out of a stature-normalised ratio")

    declared = contract.get("measurements") or {}
    governed = [name for name in _HEIGHT_MEASUREMENTS if name in declared]
    if not governed:
        unmeasured.append(
            f"avatar_height declares datum {datum!r} excluding "
            f"{excludes!r} and the contract's measurements block "
            f"contains no height entry for it to govern; the rule is "
            f"stated and wired to nothing")

    supplied = measurements if isinstance(measurements, dict) else {}
    for name in governed:
        entry = supplied.get(name)
        entry = entry if isinstance(entry, dict) else {}
        actual_datum = entry.get("datum")
        actual_excludes = entry.get("excludes")
        if _missing(actual_datum):
            unmeasured.append(
                f"{name}: the producer declares no datum, so it cannot "
                f"be distinguished from a bounding-box top")
        elif actual_datum != datum:
            findings.append(
                f"{name}: datum is {actual_datum!r}, contract requires "
                f"{datum!r}")
        if actual_excludes is not None \
                and sorted(actual_excludes) != sorted(excludes):
            findings.append(
                f"{name}: excludes {sorted(actual_excludes)}, contract "
                f"requires {sorted(excludes)}")

    status = _grade(findings, unmeasured)
    return _reader("R13", status,
                   f"{len(findings)} height violation(s), "
                   f"{len(unmeasured)} unmeasured",
                   findings, datum=datum, excludes=excludes,
                   governs=governed, unmeasured=unmeasured)


# ---- R14 ------------------------------------------------------------

def check_contract_identity(contract: dict) -> dict:
    """R14 -- a result carries the contract revision it came from.

    `semantics.contract_digest` was DEFINED AND HAD ZERO CALLERS
    across `factory/`, `tests/` and `blender_scripts/`. Neither the
    digest nor `version` reached any report, so a semantic result
    produced under contract 1.0.0 -- when the 48-bone identity taken
    from a different character was still live -- was indistinguishable
    from one produced now. This reader is that function's first
    caller, and `read_contract_clauses` binds both values into every
    row `check_unity_semantics` returns.
    """
    from factory.avatar import semantics as semantics_mod

    findings = []
    version = contract.get("version")
    if _missing(version):
        findings.append(
            "the contract declares no version, so no result can be "
            "attributed to a contract revision")
    try:
        digest = semantics_mod.contract_digest(contract)
    except Exception as exc:                            # pragma: no cover
        digest = None
        findings.append(f"contract_digest could not be computed: {exc}")

    status = _grade(findings, ())
    return _reader("R14", status,
                   "the contract revision is bound into every result"
                   if status == READER_PASS else
                   "a result cannot be attributed to a contract revision",
                   findings, version=version, digest=digest)


# ---- R15 ------------------------------------------------------------

#: The three families whose presence rule the contract has not adopted.
#: `None` is the top level.
_PRESENCE_FAMILIES = (None, "hands", "skeleton", "measurements")


def check_presence_rule_adoption(contract: dict) -> dict:
    """R15 -- the reader that already exists, and is addressed at nothing.

    `check_required_presence` and `check_producer_blocks` are written,
    committed and correct. The contract has adopted them for
    `measurements` only. So `check_producer_blocks` returns `[]` for
    every manifest -- whole-block absence is unenforced -- and the
    `hands` and `skeleton` families keep exactly the behaviour
    `semantics.py`'s own docstring calls the defect: *a producer that
    supplied nothing violated nothing*.

    This reader has ZERO contract keys by construction: it is
    addressed at keys the contract does NOT contain. It reads
    UNMEASURED, never PASS, because adopting the blocks makes today's
    producers refuse and adding a refusal condition to a shared gate
    is a Lead step, not a lane's.
    """
    from factory.avatar import semantics as semantics_mod

    adopted = []
    unadopted = []
    for family in _PRESENCE_FAMILIES:
        label = family or "<top level>"
        reqs = semantics_mod.producer_requirements(contract, family)
        (adopted if reqs else unadopted).append(label)

    unmeasured = []
    if unadopted:
        unmeasured.append(
            f"{unadopted} carry no {semantics_mod.REQUIREMENTS_KEY} "
            f"block, so check_required_presence and "
            f"check_producer_blocks are dead code for them and a "
            f"producer that supplies nothing violates nothing")
    status = _grade((), unmeasured)
    return _reader("R15", status,
                   f"{len(adopted)} of {len(_PRESENCE_FAMILIES)} "
                   f"families have adopted the presence rule",
                   (), adopted=adopted, unadopted=unadopted,
                   unmeasured=unmeasured)


# ---- the whole set --------------------------------------------------

def read_contract_clauses(contract: dict, repo_root, export=None,
                          import_=None, generation=None) -> dict:
    """Run every contract reader. THIS IS THE FUNCTION WITH A CALLER.

    A reader with no caller is the defect it was written to fix, so
    this is invoked from `check_unity_semantics` on EVERY path,
    including the ABSENT ones, and its summary is bound into the row
    that `chain()` returns.

    Only PASS satisfies. UNMEASURED, UNPROVEN and FAIL all refuse, and
    an empty contract must produce zero satisfied readers -- if one
    ever passes on absence, this whole section is decorative.
    """
    readers = {}
    readers["R1"] = check_citations(contract, repo_root)
    readers["R2"] = check_contract_consistency(contract, repo_root)
    readers["R3"] = check_measurement_bands(
        (export or {}).get("measurements"), contract)
    readers["R4"] = check_coordinate_system(export, import_, contract)
    readers["R5"] = check_rest_pose(export, import_, contract)
    readers["R6"] = check_manifest_schemas(export, import_, contract)
    readers["R7"] = check_humanoid_slot_coverage(import_, contract,
                                                 repo_root)
    readers["R8"] = compare_poses(export, import_, contract)
    readers["R9"] = check_provenance_staleness(contract, repo_root,
                                               generation, export)
    readers["R10"] = _chain_rule_reader(contract)
    readers["R11"] = check_unconsumed_tolerances(export, import_,
                                                 contract,
                                                 readers["R8"])
    readers["R12"] = check_stated_rules_are_implemented(contract)
    readers["R13"] = check_height_datum(
        (export or {}).get("measurements"), contract)
    readers["R14"] = check_contract_identity(contract)
    readers["R15"] = check_presence_rule_adoption(contract)

    findings = []
    for rid in sorted(readers, key=lambda r: int(r[1:])):
        for finding in readers[rid]["findings"]:
            findings.append(f"{rid}: {finding}")

    satisfied = [rid for rid, row in readers.items() if row["satisfied"]]
    not_satisfied = [rid for rid, row in readers.items()
                     if not row["satisfied"]]
    return {
        "schema": "af-parity-contract-readers/1",
        "contract_version": readers["R14"].get("version"),
        "contract_digest": readers["R14"].get("digest"),
        "readers": readers,
        "summary": {rid: readers[rid]["status"] for rid in readers},
        "satisfied": sorted(satisfied, key=lambda r: int(r[1:])),
        "not_satisfied": sorted(not_satisfied, key=lambda r: int(r[1:])),
        "findings": findings,
        "finding_count": len(findings),
        "keys_enforced": sum(len(k) for k in KEY_ENFORCEMENT.values()),
        "all_readers_satisfied": not not_satisfied,
    }


# --------------------------------------------------------------------
# B4 -- `certification_chain` gets a reader
# --------------------------------------------------------------------

def certification_chain_status(contract: dict) -> dict:
    """Read the contract's declared certification chain and report it.

    WHY THIS EXISTS. `certification_chain` names seven stages and
    `certification_chain_rule` gives each one a `status` and a
    `must_equal`, and between them they had ZERO readers across
    `factory/`, `unity/`, `tests/` and `blender_scripts/` -- measured, 0
    hits. Seven stage names and a rule saying every one must read PASS,
    and no code that could ever notice one did not.

    This REPORTS; it does not refuse. Turning `chain_satisfied` into a
    refusal is a gate change and belongs to the Lead, not to a lane --
    and the honest current answer is that all seven read UNMEASURED, so a
    refusal wired here would block every avatar the moment it landed.
    What it removes is the ability to claim the chain is satisfied
    without anything having looked.

    R10 -- THE TWO RULES THE CONTRACT STATES AND NOTHING IMPLEMENTED.
    The function evaluated each link independently and computed
    `chain_satisfied = all(satisfied)`. `rule_order` and
    `rule_no_later_repair` were prose beside it, read by nothing, so a
    chain reporting VRCHAT_SDK_VALIDATION PASS above an UNMEASURED
    BLENDER_GEOMETRY_PASS reported one satisfied link and no objection.
    Both are now computed, and `rule_must_equal_pass` is read rather
    than assumed -- a contract that has not adopted the rule is now
    distinguishable from one that has. All seven read UNMEASURED today,
    so neither rule can fire yet and no verdict moves.
    """
    names = list(contract.get("certification_chain") or [])
    rule = contract.get("certification_chain_rule") or {}
    declared = {row.get("link"): row
                for row in (rule.get("links") or [])
                if isinstance(row, dict)}

    must_equal_rule = rule.get("rule_must_equal_pass")
    order_rule = rule.get("rule_order")
    no_later_repair_rule = rule.get("rule_no_later_repair")

    rows = []
    for name in names:
        row = declared.get(name)
        if row is None:
            rows.append({
                "link": name,
                "status": "UNDECLARED",
                "must_equal": None,
                "satisfied": False,
                "decided": True,
                "why": (f"{name!r} is listed in certification_chain but "
                        f"certification_chain_rule gives it no status, "
                        f"so nothing can ever decide it"),
            })
            continue
        status = row.get("status")
        must = row.get("must_equal")
        rows.append({
            "link": name,
            "status": status,
            "must_equal": must,
            "satisfied": bool(must) and status == must,
            # A link is DECIDED once it carries a real status. An
            # UNMEASURED link has not been evaluated, so it cannot have
            # been evaluated out of order.
            "decided": not _missing(status),
        })

    # rule_order: a link may not be EVALUATED before every link ahead
    # of it reads PASS. rule_no_later_repair: a downstream PASS never
    # back-fills an upstream non-PASS. They are different rules --
    # one is about when a stage may run, the other about what its
    # result may be taken to mean -- and both were unimplemented.
    order_violations = []
    later_repair_violations = []
    for index, row in enumerate(rows):
        ahead = [r for r in rows[:index] if not r["satisfied"]]
        if not ahead:
            continue
        blockers = [r["link"] for r in ahead]
        if row["decided"] and row["status"] != "UNDECLARED":
            order_violations.append(
                f"{row['link']} is decided {row['status']!r} while "
                f"{blockers} ahead of it do not read PASS")
        if row["satisfied"]:
            later_repair_violations.append(
                f"{row['link']} reads PASS above {blockers}, which do "
                f"not; a downstream PASS never back-fills an upstream "
                f"non-PASS")

    rule_findings = []
    if _missing(must_equal_rule):
        rule_findings.append(
            "certification_chain_rule.rule_must_equal_pass is absent, "
            "so this chain has not adopted the rule that every link "
            "must read exactly PASS")
    else:
        undeclared_must = [r["link"] for r in rows
                           if not r.get("must_equal")]
        if undeclared_must:
            rule_findings.append(
                f"the chain states {must_equal_rule!r} and "
                f"{undeclared_must} declare no must_equal, so nothing "
                f"can decide them")
    if _missing(order_rule):
        rule_findings.append(
            "certification_chain_rule.rule_order is absent, so the "
            "chain declares no order and a later stage may be "
            "evaluated first")
    if _missing(no_later_repair_rule):
        rule_findings.append(
            "certification_chain_rule.rule_no_later_repair is absent, "
            "so a downstream PASS may back-fill an upstream non-PASS")

    orphaned = sorted(set(declared) - set(names))
    return {
        "schema": "af-certification-chain-status/1",
        "links": rows,
        "declared_count": len(names),
        "satisfied_count": sum(1 for r in rows if r["satisfied"]),
        "not_satisfied": [r["link"] for r in rows if not r["satisfied"]],
        "chain_satisfied": (bool(rows)
                            and all(r["satisfied"] for r in rows)
                            and not order_violations
                            and not later_repair_violations
                            and not rule_findings),
        "ruled_but_not_in_chain": orphaned,
        "rule_must_equal_pass": must_equal_rule,
        "rule_order": order_rule,
        "rule_no_later_repair": no_later_repair_rule,
        "order_violations": order_violations,
        "later_repair_violations": later_repair_violations,
        "rule_findings": rule_findings,
        "enforcement": (
            "REPORTED, NOT REFUSED. A lane may not add a refusal "
            "condition to a shared gate; promoting chain_satisfied into "
            "a refusal is a Lead decision."),
    }


def _chain_rule_reader(contract: dict) -> dict:
    """R10 -- the certification chain's three rules, as a reader row.

    Delegates to `certification_chain_status` so there is ONE
    implementation of the chain rules, and grades it in the reader
    vocabulary so it is subject to the same controls as the other
    fourteen -- including the one that matters: an empty contract must
    not satisfy it.
    """
    status = certification_chain_status(contract)
    findings = list(status["rule_findings"])
    findings.extend(status["order_violations"])
    findings.extend(status["later_repair_violations"])

    unmeasured = []
    if not status["links"]:
        unmeasured.append(
            "the contract declares no certification_chain, so no rule "
            "in certification_chain_rule governs anything")
    elif not status["chain_satisfied"] and not findings:
        unmeasured.append(
            f"{status['not_satisfied']} do not read PASS; the chain is "
            f"unmeasured, and UNMEASURED never satisfies")

    grade = _grade(findings, unmeasured)
    return _reader("R10", grade,
                   f"{len(findings)} chain-rule violation(s); "
                   f"{status['satisfied_count']} of "
                   f"{status['declared_count']} links read PASS",
                   findings, chain=status, unmeasured=unmeasured)


# --------------------------------------------------------------------
# The chain
# --------------------------------------------------------------------

def provenance_block(manifest: dict) -> dict:
    return dict(manifest.get("provenance") or {})


def chain(repo_root, manifest: dict, advertised: str, ledger=None,
          intended_generation=None) -> dict:
    """All six links for one advertised platform.

    Every link is evaluated even when an earlier one has already
    failed. A report that stops at the first problem hides the other
    three, and on this tree there were three.
    """
    from factory.avatar import manifest as manifest_mod

    platform = build_platform(advertised)
    resolved = manifest_mod.for_platform(manifest, platform)
    provenance = provenance_block(resolved)
    avatar_id = manifest["avatar"]["id"]
    ledger = ledger or ledger_mod.Ledger(avatar_id)

    source = check_source(repo_root, provenance)
    fbx = check_fbx(repo_root, resolved, provenance, source)
    unity_import = check_unity_import(repo_root, resolved, fbx)
    build = check_build(repo_root, avatar_id, platform, unity_import,
                        manifest=resolved)
    server = check_server(repo_root, avatar_id, advertised, platform,
                          ledger, build)
    generation = (server.get("generation")
                  or ledger.platform_generation(advertised))
    physical = check_physical(advertised, generation, ledger)

    semantics = check_unity_semantics(repo_root, avatar_id, resolved,
                                      generation)

    # `links` STAYS EXACTLY THE SIX. `test_parity_links.py` asserts
    # `set(chain["links"]) == set(parity.LINKS)`, and that guard is right:
    # it is what stops a link being quietly dropped from evaluation. The
    # semantic row therefore gets its own key rather than being smuggled
    # into a dict whose contents are already pinned. Measured -- putting
    # it in `links` turned that test red, and the test is not this lane's
    # to edit.
    links = {"source": source, "fbx": fbx,
             "unity_import": unity_import, "build": build,
             "server": server, "physical_qa": physical}
    semantic_links = {SEMANTIC_LINK: semantics}
    broken = [name for name in LINKS
              if links[name]["status"] not in SATISFIED]
    full_broken = broken + [name for name in SEMANTIC_LINKS
                            if semantic_links[name]["status"]
                            not in SATISFIED]
    return {
        "schema": "af-platform-provenance/1",
        "avatar_id": avatar_id,
        "advertised_platform": advertised,
        "build_platform": platform,
        "intended_generation": intended_generation,
        "generation": generation,
        "links": links,
        "order": list(LINKS),
        "links_current": [name for name in LINKS
                          if links[name]["status"] in SATISFIED],
        "links_not_current": broken,
        "chain_current": not broken,
        # THE SEMANTIC LAYER, REPORTED SEPARATELY. `chain_current` above
        # keeps meaning exactly what it meant before this link existed --
        # the six byte-custody links -- because silently redefining a key
        # that `release.py` and the depgraph agreement already read would
        # change other people's verdicts on the day it landed. The new
        # keys below are additive and say what they measure.
        "semantic_links": semantic_links,
        "semantic_order": list(SEMANTIC_LINKS),
        # THE CONTRACT CLAUSES, REPORTED BESIDE THE LINKS. 98 keys of
        # the avatar-parity contract are read on every chain() call and
        # only PASS satisfies, so this is False whenever a clause is
        # violated OR unmeasured. It gates nothing yet: promoting it is
        # a Lead step, and the honest current answer is that six
        # clauses are violated on lord-zyvrax today, so a refusal wired
        # here would refuse every avatar the moment it landed -- which
        # is the same reason `certification_chain_status` reports
        # rather than refuses.
        "contract_clauses_current": bool(
            semantics.get("contract_readers_satisfied")),
        "contract_clause_findings": semantics.get(
            "contract_reader_findings") or [],
        "semantic_chain_current": all(
            semantic_links[name]["status"] in SATISFIED
            for name in SEMANTIC_LINKS),
        "full_order": list(ALL_LINKS),
        "full_links_not_current": full_broken,
        "full_chain_current": not full_broken,
        # LOCAL means links 1-4: the half a staged recovery can fix
        # without transmitting anything. It is what `publish` is
        # allowed to refuse on, and refusing on links 5-6 there would
        # deadlock the recovery it exists to permit.
        "local_chain_current": all(
            links[name]["status"] in SATISFIED
            for name in ("source", "fbx", "unity_import", "build")),
        "server_binding": server.get("server_binding"),
    }


def all_platforms(repo_root, manifest: dict, ledger=None,
                  intended_generation=None) -> dict:
    """Every advertised platform, independently."""
    avatar_id = manifest["avatar"]["id"]
    ledger = ledger or ledger_mod.Ledger(avatar_id)
    intended = intended_generation or ledger.intended_generation()
    return {advertised: chain(repo_root, manifest, advertised,
                              ledger, intended)
            for advertised in advertised_platforms(manifest)}
