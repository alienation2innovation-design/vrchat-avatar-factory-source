"""SEMANTIC invariants for the Blender write detector.

WHY THIS FILE REPLACES THREE NUMBERS. Coverage used to be ratcheted with
`SANCTIONED_WRITER_FLOOR = 73`, `COVERED_FLOOR = 68` and, in
`test_workflow_compile.py`, `assert len(undeclared) > 50`. Each was a
POPULATION COUNT, and a population count answers the wrong question
twice over:

  * it fails honestly when the detector gets MORE accurate. The
    substring matcher counted a list `.append()`, a scene-graph
    `objects.link()`, the keyword NAME in `do_unlink=True`, a
    `.write_text()`, the word "linked" in a comment and the string
    "refusing to write a review pack into canonical data" as Blender
    mutations. Removing those 27 is a correction, and every one of the
    three numbers reads it as a regression.

  * and it PASSES dishonestly in the case that actually matters. A
    detector that collapsed to near-nothing, alongside a contract that
    drifted the same way, satisfies `live == contract` and an
    `uncovered == 0` while proving nothing at all. `> 50` would have
    caught that only by luck, and it died by one when the true count
    landed on exactly 50.

So the ratchet is now what the detector must be able to SEE. Named
sentinels and mutation-API coverage cannot be satisfied by a collapsed
population, and they do not move when a false positive is deleted.

NO POPULATION COUNT APPEARS IN THIS FILE. An earlier draft carried two
-- `len(seen_in_tree) >= 4` and a `len(writers) >= 20` "anti-collapse"
floor -- written into the very file that exists to delete such numbers.
The first was simply wrong (only three of the seven APIs appear in this
tree at all). The second was wrong in principle: a floor far below the
live number never fires when it matters, and a floor near it fires on
every honest reclassification. Neither is a safety property.

Anti-collapse is carried instead by things a shrunken detector cannot
fake: the named sentinels in C-G, the quarantine check in H, the
mutation fixtures in I, and the set difference in J -- every mutation
API PRESENT in reachable production source must have a detected writer.
"""
from __future__ import annotations

import ast
import json
import pathlib

import pytest

from factory.supervisor import census, lease

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
CONTRACT = REPO_ROOT / "contracts" / "pipeline" / "blend-write-paths.json"

pytestmark = pytest.mark.skipif(
    not CONTRACT.is_file(),
    reason=f"{CONTRACT.name} not written yet")


# ---------------------------------------------------------------------
# SENTINELS -- real modules in this tree, each covering one way a writer
# can be reached. Named, never counted.
# ---------------------------------------------------------------------

#: C -- writes with a bare `bpy.ops.wm.save_as_mainfile(` in its own body.
DIRECT_SENTINELS = (
    "blender_scripts/entry.py",
    "blender_scripts/authoring/beeruz_prerig_audit.py",
)

#: G -- the FBX that becomes the Unity avatar. Load-bearing history: the
#: first detector keyed on `save_as_mainfile(` alone and was 100% blind
#: to this module, which is the miss that forced the seven-API list.
EXPORT_SENTINEL = "blender_scripts/authoring/lb_unity/u0_export.py"

#: D -- reaches a saver through a shared helper. Five different
#: `common.py` files share a stem, so this also pins the "savers keyed by
#: FILE, not stem" fix.
SHARED_HELPER_SENTINELS = (
    "blender_scripts/authoring/lb_retopo/s0_proxy.py",
    "blender_scripts/authoring/lb_face/f1_shapes.py",
)

#: E and F -- `import ... as c12` then `c12.main()`. One module covers
#: both the ALIASED import (binding name is not the file stem) and the
#: IMPORTED ENTRYPOINT (reached through `mod.main()`, which an earlier
#: detector excluded whenever the caller defined its own `main`).
ALIASED_ENTRYPOINT_SENTINEL = (
    "blender_scripts/authoring/motion/rescued/s1_shoulder.py")

#: H -- quarantined. `motion/rescued/`'s README reads "A NEGATIVE
#: CONTROL -- NEVER CALL IT". It must stay DETECTED and CLASSIFIED, and
#: must not be required to have a production transaction owner.
QUARANTINED_SENTINEL = ALIASED_ENTRYPOINT_SENTINEL

#: I -- constructs that are NOT Blender mutations. Every one was a live
#: false positive.
INNOCENT_FIXTURES = (
    ("list.append", "rows.append(value)"),
    ("objects.link", "bpy.context.collection.objects.link(cam)"),
    ("materials.append", "mesh.materials.append(material)"),
    ("do_unlink keyword", "bpy.data.objects.remove(obj, do_unlink=True)"),
    ("write_still keyword", "bpy.ops.render.render(write_still=True)"),
    ("write_text", "path.write_text(payload)"),
    ("stdout.write", "sys.stdout.write(line)"),
    ("docstring saying write",
     '"""Every write goes through the frozen-directory refusal."""'),
    ("comment saying linked", "# a linked datablock is not appended"),
    ("refusal string",
     'raise SystemExit("refusing to write a review pack into canonical data")'),
)

#: and the ones that ARE, so I cannot be satisfied by a detector that
#: says no to everything.
REAL_FIXTURES = (
    ("save_as_mainfile", "bpy.ops.wm.save_as_mainfile(filepath=p)"),
    ("save_mainfile", "bpy.ops.wm.save_mainfile()"),
    ("export_scene.fbx", "bpy.ops.export_scene.fbx(filepath=p)"),
    ("export_mesh.stl", "bpy.ops.export_mesh.stl(filepath=p)"),
    ("wm.append", "bpy.ops.wm.append(filepath=p, directory=d)"),
    ("wm.link", "bpy.ops.wm.link(filepath=p, directory=d)"),
    ("libraries.write", "bpy.data.libraries.write(str(p), blocks)"),
)


@pytest.fixture(scope="module")
def writers():
    return census.blend_writers(REPO_ROOT)


@pytest.fixture(scope="module")
def entries():
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    return {row["path"]: row for row in contract["paths"]}


def _mentions(body: str) -> bool:
    """Run the real matcher over one statement, inside a function."""
    lines = "".join(f"    {line}\n" for line in body.splitlines())
    tree = ast.parse("def _f():\n" + lines + "    return 1\n")
    return census._mentions_mutation(tree.body[0])


# ---------------------------------------------------------------------
# A - the two populations agree for every reachable path
# ---------------------------------------------------------------------

def test_A_detector_population_equals_contract_accounted(entries):
    """The ONLY binding between the live census and the contract.

    `uncovered == 0` is meaningful only if the population is honest, and
    the population is honest only if the thing that measures it and the
    thing that records it name the same modules.
    """
    live = set(lease.unleased_blend_writers(REPO_ROOT))
    assert live == set(entries), {
        "detected_but_not_in_contract": sorted(live - set(entries)),
        "in_contract_but_not_detected": sorted(set(entries) - live),
        "what_to_do": (
            "a module the detector finds and the contract does not know "
            "is unaccounted work; a module the contract keeps and the "
            "detector no longer finds is an excuse outliving its "
            "reason. Neither is fixed by editing a number."),
    }


# ---------------------------------------------------------------------
# B - nothing writes a .blend unaccounted for
# ---------------------------------------------------------------------

def test_B_unaccounted_is_zero(entries):
    unaccounted = [rel for rel in lease.unleased_blend_writers(REPO_ROOT)
                   if rel not in entries]
    assert unaccounted == [], {"unaccounted": unaccounted}

    report = lease.autonomy_report(REPO_ROOT)
    assert report.get("unaccounted", []) == [], report.get("unaccounted")


# ---------------------------------------------------------------------
# C-G - what the detector must still be able to SEE
# ---------------------------------------------------------------------

@pytest.mark.parametrize("rel", DIRECT_SENTINELS)
def test_C_direct_writer_sentinel_is_detected(rel, writers):
    assert writers.get(rel) == "direct", (
        f"{rel} calls save_as_mainfile in its own body and the detector "
        f"reports {writers.get(rel)!r}")


@pytest.mark.parametrize("rel", SHARED_HELPER_SENTINELS)
def test_D_shared_helper_writer_sentinel_is_detected(rel, writers):
    assert writers.get(rel) == "indirect", (
        f"{rel} reaches a saver through a shared helper and the detector "
        f"reports {writers.get(rel)!r}. Five common.py files share a "
        f"stem; savers must stay keyed by FILE.")


def test_E_imported_entrypoint_sentinel_is_detected(writers):
    """Reached through `c12.main()`, while defining its own `main`."""
    rel = ALIASED_ENTRYPOINT_SENTINEL
    source = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")
    assert "c12.main()" in source, "the sentinel stopped being one"
    assert writers.get(rel) == "indirect", writers.get(rel)


def test_F_aliased_import_sentinel_is_detected(writers):
    """The binding name is not the file stem, so a stem-keyed resolver
    loses it."""
    rel = ALIASED_ENTRYPOINT_SENTINEL
    tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8",
                                                 errors="replace"))
    mods, _funcs = census._imports_of(REPO_ROOT, rel, tree)
    assert "c12" in mods, sorted(mods)
    assert pathlib.Path(mods["c12"]).stem != "c12", (
        "the alias no longer differs from the stem")
    assert writers.get(rel) == "indirect"


def test_G_export_scene_fbx_sentinel_is_detected(writers):
    """The miss that forced seven APIs instead of one."""
    assert writers.get(EXPORT_SENTINEL) == "direct"
    source = (REPO_ROOT / EXPORT_SENTINEL).read_text(encoding="utf-8",
                                                     errors="replace")
    assert "export_scene." in source


# ---------------------------------------------------------------------
# H - quarantined stays classified, and is not owed a transaction
# ---------------------------------------------------------------------

def test_H_quarantined_is_classified_but_not_owed_a_transaction(
        writers, entries):
    rel = QUARANTINED_SENTINEL
    assert writers.get(rel), "the quarantined control fell out of the census"
    assert entries[rel]["classification"] == "LEGACY_OR_DEAD"

    coverage = census.launcher_coverage(REPO_ROOT)
    sanctioned = {p for p, row in entries.items()
                  if row["classification"] == "SANCTIONED_WRITER_NEEDS_LEASE"}
    assert rel not in sanctioned
    for bucket in ("covered", "uncovered"):
        assert rel not in coverage[bucket], (
            f"a LEGACY_OR_DEAD control is being held to a production "
            f"ownership requirement via {bucket}")


# ---------------------------------------------------------------------
# I - the false positives stay refused, and the real ones stay found
# ---------------------------------------------------------------------

@pytest.mark.parametrize("label,body", INNOCENT_FIXTURES,
                         ids=[f[0] for f in INNOCENT_FIXTURES])
def test_I_innocent_construct_is_not_a_mutation(label, body):
    assert _mentions(body) is False, (
        f"{label} is counted as a Blender mutation again -- the matcher "
        f"has gone back to searching text")


@pytest.mark.parametrize("label,body", REAL_FIXTURES,
                         ids=[f[0] for f in REAL_FIXTURES])
def test_I_real_mutation_is_still_a_mutation(label, body):
    assert _mentions(body) is True, (
        f"{label} is no longer detected -- the matcher has been narrowed "
        f"into blindness")


# ---------------------------------------------------------------------
# J - a collapsed detector cannot pass by agreeing with a drifted contract
# ---------------------------------------------------------------------

def test_J_every_mutation_api_is_exercised_by_some_detected_writer(writers):
    """THE ANTI-COLLAPSE INVARIANT.

    A and B both compare the detector against the contract, so a
    detector that found almost nothing would satisfy both as long as the
    contract were trimmed to match. This one cannot be satisfied that
    way: it asks the LIVE TREE which APIs are genuinely called and
    requires the detector to have found a writer for each. It needs no
    population count and does not move when a false positive is deleted.
    """
    tracked = census._tracked(REPO_ROOT)
    seen_in_tree, found_by_detector = {}, {}
    for rel in tracked:
        source = (REPO_ROOT / rel).read_text(encoding="utf-8",
                                             errors="replace")
        for api in census.MUTATION_APIS:
            if api in source:
                seen_in_tree.setdefault(api, []).append(rel)
                if writers.get(rel):
                    found_by_detector.setdefault(api, []).append(rel)

    missed = {api: rels for api, rels in seen_in_tree.items()
              if not found_by_detector.get(api)}
    assert missed == {}, {
        "apis_called_in_the_tree_with_no_detected_writer": missed,
        "what_to_do": (
            "the detector has stopped recognising an entire mutation "
            "API. This is the collapse case, and it is invisible to any "
            "test that only compares the census with the contract."),
    }

    # NO FLOOR ON `len(seen_in_tree)`. The first version of this test
    # ended `assert len(seen_in_tree) >= 4` -- an invented number, in
    # the file written to delete invented numbers. It is wrong twice:
    # only three of the seven APIs appear in this tree at all
    # (save_as_mainfile(, export_scene., wm.append(), so it failed
    # immediately; and had it been set to 3 it would fail the day
    # somebody legitimately stops using one. How MANY APIs the tree
    # happens to use is not a safety property. The invariant is the
    # set difference above -- every API PRESENT must be COVERED -- and
    # the anti-collapse duty belongs to the named sentinels in C-G,
    # which no shrunken population can satisfy.
