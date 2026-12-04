"""Are the anonymous call sites wired to the identity assertion yet?

`test_identity.py` locks the INSTRUMENT — `factory/avatar/identity.py`,
67 tests, all of them about whether the assertion is right. This file
is about whether anything USES it, which is a different question and
the one Z1-B explicitly left open:

    "The five call sites are ready to adopt."

WHY THIS SUITE LOOKS LIKE A LEDGER RATHER THAN A UNIT TEST.
`z-identity-wiring` owns none of the five site files. Every one of them
lives outside this lane's `owned_paths`, so the wiring ships as
complete proposed replacement files plus a `git apply`-able patch, and
the Lead applies them. A test cannot exercise code that has not been
applied, and it must not import from `builds/`, which is gitignored and
absent from a fresh checkout.

So this suite does the two things it honestly can, and both of them
outlive the proposal:

  1. It pins the MEASURED FACTS that make each proposal correct. Those
     are permanent and survive the fix — if the ground shifts under a
     proposal, the fact goes red and says which one.
  2. It RE-DERIVES the adoption state from the live tree rather than
     remembering it. `contracts/identity/lord-zyvrax.json` uses the same
     idiom for its `disagreements_for_the_lead` block, and for the same
     reason: a finding nobody re-checks becomes folklore, and so does a
     fix. If the Lead applies the patch without updating `ADOPTION`
     below, `test_the_adoption_ledger_still_describes_the_live_tree`
     goes red and tells them exactly which entry to flip.

NO bpy AND NO BLENDER. Most site checks read SOURCE TEXT. The c16
digit selector is also exercised directly: it imports no bpy and must
refuse unresolved identity rather than borrowing another product's anatomy.
"""
import ast
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pytest

from factory.avatar import identity as I

REPO = Path(__file__).resolve().parents[3]
EVIDENCE = REPO / "docs" / "r14" / "evidence"
REPORT = REPO / "docs" / "r14" / "ZYVRAX-IDENTITY-WIRING.md"

#: The five sites, their verdict, and the token that proves adoption.
#:
#: `status` is what THIS lane delivered:
#:   PROPOSED  — a complete replacement file exists and applies clean.
#:   APPLIED   — the Lead has landed it; the marker is now in the tree.
#: `selection_declined` records a site where the brief's implied change
#: — narrow what gets iterated — is the WRONG change, and the proposal
#: does something else instead. Declining with a reason is a result.
ADOPTION = {
    "blender_scripts/authoring/lb_correct/common.py": {
        "symbol": "armature_of",
        "was": "the FIRST armature in the file",
        "status": "APPLIED",
        "marker": "identity_subject",
        "selection_declined": False,
    },
    "blender_scripts/authoring/motion/shoulder_width_probe.py": {
        "symbol": "_shell",
        "was": "the BIGGEST mesh by vertex count",
        "status": "APPLIED",
        "marker": "identity_subject",
        "selection_declined": False,
    },
    "blender_scripts/authoring/motion/region_freeze.py": {
        "symbol": "_read",
        "was": "EVERY mesh object",
        "status": "APPLIED",
        "marker": "identity_subject",
        # Narrowing the loop would BREAK this check rather than sharpen
        # it: the eyes, teeth and tongue are separate objects and are
        # exactly what it exists to catch. The proposal binds the
        # subject as provenance and leaves the loop alone.
        "selection_declined": True,
    },
    "blender_scripts/authoring/lb_correct/c16_arm_silhouette.py": {
        "symbol": "_digit_suffixes",
        "was": "the union of EVERY character's anatomy contract",
        "status": "APPLIED",
        "marker": "identity_subject",
        "selection_declined": False,
    },
    "factory/motion/gates.py": {
        "symbol": "evaluate",
        "was": "a bare dict with no avatar_id",
        "status": "APPLIED",
        "marker": "def evaluate(facts: dict, gates=None, avatar_id=None)",
        "selection_declined": False,
    },
}

#: Aliases that must all resolve to one character. `lord-beeruz` is
#: still the live name of every path under `builds/_work`, `assets/`
#: and the campaign ledger, so an adopter holding it must not have to
#: know about the rename to ask the question.
LIVE_ALIASES = ("lord-zyvrax", "lord-beeruz", "Beeruz", "Lord Zyvrax",
                "LORD_ZYVRAX")


@pytest.fixture(scope="module")
def contract():
    return I.load_contract("lord-zyvrax", REPO)


def _capture(lane):
    path = EVIDENCE / lane / "p0_inventory.json"
    return I.from_inventory(json.loads(path.read_text(encoding="utf-8")))


def _source(rel):
    return (REPO / rel).read_text(encoding="utf-8")


# --- the ledger, re-derived rather than remembered --------------------

@pytest.mark.parametrize("rel", sorted(ADOPTION))
def test_the_adoption_ledger_still_describes_the_live_tree(rel):
    """The recorded status must match what the tree actually says.

    Goes red in BOTH directions, which is the point. Red because a
    proposal was applied and nobody updated the ledger; red because an
    applied wiring was reverted and the ledger still claims it. Either
    way the message names the entry to change.
    """
    row = ADOPTION[rel]
    wired = row["marker"] in _source(rel)
    if row["status"] == "PROPOSED":
        assert not wired, (
            f"{rel} now contains {row['marker']!r}, so {row['symbol']} has "
            f"been wired to the identity assertion -- but this lane's "
            f"ADOPTION ledger still says PROPOSED. Flip it to APPLIED in "
            f"tests/unit/avatar/test_identity_adoption.py and update "
            f"docs/r14/ZYVRAX-IDENTITY-WIRING.md to match.")
    else:
        assert wired, (
            f"ADOPTION says {rel} is {row['status']}, but {row['marker']!r} "
            f"is not in the file. Either the wiring was reverted or the "
            f"ledger is wrong; both are worth a human.")


def test_every_site_the_contract_names_is_in_this_ledger(contract):
    """The identity contract lists its own adopters. If it grows a
    sixth, this lane's ledger has a hole in it."""
    named = set((contract.get("adopters") or {}).get("sites") or [])
    covered = {f"{rel}::{row['symbol']}" for rel, row in ADOPTION.items()}
    assert {s.split("::")[0] for s in named} == set(ADOPTION), (
        f"contract adopters and this ledger disagree.\n"
        f"  contract only: {sorted({s.split('::')[0] for s in named} - set(ADOPTION))}\n"
        f"  ledger only:   {sorted(set(ADOPTION) - {s.split('::')[0] for s in named})}")
    assert covered == set(named), (
        f"same files, different symbols: {sorted(covered ^ set(named))}")


def test_the_report_records_a_verdict_for_every_site():
    """The committed report is the only deliverable that survives:
    `builds/` is gitignored, so a proposal that lives only there is one
    `git clean` from gone."""
    assert REPORT.is_file(), f"{REPORT} is missing"
    text = REPORT.read_text(encoding="utf-8")
    for rel, row in ADOPTION.items():
        assert rel in text, f"{REPORT.name} never mentions {rel}"
        assert row["symbol"] in text, (
            f"{REPORT.name} never mentions {row['symbol']}")


# --- the facts that make the proposals correct ------------------------

def test_the_instrument_needs_no_blender_and_no_third_party(contract):
    """The precondition for all four Blender-side adoptions.

    `factory/avatar/identity.py` says "NO bpy" in its docstring. If that
    ever stopped being true, four stages would gain an import they
    cannot satisfy inside a `--factory-startup` Blender, and would gain
    it silently.
    """
    assert "bpy" not in sys.modules
    tree = ast.parse((REPO / "factory" / "avatar" / "identity.py")
                     .read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    # `hashlib` and `dataclasses` joined on 2026-09-11 for the version-2
    # identity binding (a contract is bound by the sha256 of its bytes).
    # Both are standard library and ship inside Blender's bundled
    # Python; the precondition is "no bpy, no third party", not "no
    # stdlib beyond these four".
    allowed = {"__future__", "json", "re", "pathlib", "factory",
               "hashlib", "dataclasses"}
    assert imported <= allowed, (
        f"identity.py grew an import the Blender side cannot satisfy: "
        f"{sorted(imported - allowed)}")


@pytest.mark.parametrize("lane", ["z-blender-1", "z-shoulder-1"])
def test_adoption_would_not_refuse_the_real_rig(lane, contract):
    """The measurement that makes the wiring SAFE to apply.

    Wiring an assertion into a pipeline is only an improvement if the
    assertion passes the thing the pipeline actually builds. Both
    committed captures are real blends, five stage-versions apart and
    differing by up to 113.024 mm in rest position, and both must come
    back clean under every live alias -- otherwise adoption turns a
    working pipeline red and this lane caused it.
    """
    objects = _capture(lane)
    for alias in LIVE_ALIASES:
        result = I.assert_avatar(objects, alias, contract=contract)
        assert result["ok"], (
            f"{lane} refused under alias {alias!r}: "
            f"{[f['code'] for f in result['findings']]}")

    result = I.assert_avatar(objects, "lord-zyvrax", contract=contract)
    assert result["bone_count"] == 59
    # Chosen by NAME, not by position and not by size -- which is the
    # entire difference between this and the five sites.
    assert result["inspected"]["armature_chosen_by"] == (
        "matched a contract armature name")
    assert result["inspected"]["body_mesh_chosen_by"] == (
        "matched a contract body-mesh name")


def test_the_two_identity_digests_reproduce_the_contract_pins(contract):
    """Both captures, both IDENTITY-grade digests, against the values
    the contract records as MEASURED. A pinned digest nothing recomputes
    is a number, not a check."""
    pinned = contract["hashes"]
    for lane in ("z-blender-1", "z-shoulder-1"):
        digests = I.assert_avatar(
            _capture(lane), "lord-zyvrax", contract=contract)["digests"]
        assert digests["skeleton_topology_digest"] == (
            pinned["skeleton_topology_digest"]["value"]), lane
        assert digests["core_bone_set_digest"] == (
            pinned["core_bone_set_digest"]["value"]), lane


def test_the_wrong_rig_is_refused_naming_ring_not_a_count(contract):
    """The negative control, and the reason this campaign exists.

    `production_base/weights.json` declares `vrchat-humanoid-v2` and
    carries six Ring vertex groups that skeleton defines no bones for.
    Its `KeyError: 'Ring1.R'` was read as proof that Zyvrax had a fifth
    finger. The refusal has to NAME RING -- a refusal that named a bone
    COUNT would be the same mistake in the opposite direction, and the
    contract forbids counting for exactly that reason.
    """
    weights = json.loads(
        (REPO / "blender_scripts" / "builder" / "v2" / "data" /
         "production_base" / "weights.json").read_text(encoding="utf-8"))
    groups = sorted({k for row in weights["weights"]
                     for k in (row if isinstance(row, dict) else [])})
    assert weights.get("skeleton") == "vrchat-humanoid-v2"
    assert [g for g in groups if "ing" in g.lower()] == [
        "Ring1.L", "Ring1.R", "Ring2.L", "Ring2.R", "Ring3.L", "Ring3.R"]

    result = I.assert_avatar([
        {"name": "ProductionBase_Armature", "type": "ARMATURE",
         "bones": {g: {"parent": None} for g in groups}},
        {"name": "ProductionBase_Body", "type": "MESH", "vertices": 100,
         "vertex_groups": groups},
    ], "lord-zyvrax", contract=contract)

    assert not result["ok"]
    codes = Counter(f["code"] for f in result["findings"])
    assert codes[I.FORBIDDEN_BONE] == 6
    assert codes[I.FORBIDDEN_VERTEX_GROUP] == 6
    assert any(f.get("bone") == "Ring1.R" for f in result["findings"])
    # It shares SIX names with Zyvrax's 59. Anything that loaded this
    # and reported on Zyvrax was reporting on a different rig.
    zyvrax = {o["name"] for o in _capture("z-blender-1")
              if o["type"] == "ARMATURE"}
    bones = next(o["bones"] for o in _capture("z-blender-1")
                 if o["type"] == "ARMATURE")
    assert sorted(set(groups) & set(bones)) == [
        "Chest", "Head", "Hips", "Neck", "Spine", "UpperChest"], zyvrax


def test_a_five_digit_hand_is_refused_without_counting_bones(contract):
    """Ring added to an otherwise perfect Zyvrax.

    The rig is complete, every core bone is present, every ancestry
    holds — and it must still refuse, on the Ring name alone. This is
    what `c16`'s cross-character digit union would eventually let
    through, and what `armature_of` cannot see at all.
    """
    objects = [dict(o) for o in _capture("z-blender-1")]
    armature = next(o for o in objects if o["type"] == "ARMATURE")
    armature["bones"] = dict(armature["bones"])
    for joint in ("Proximal", "Intermediate", "Distal"):
        armature["bones"][f"LeftRing{joint}"] = {"parent": "LeftHand"}

    result = I.assert_avatar(objects, "lord-zyvrax", contract=contract)
    assert not result["ok"]
    codes = [f["code"] for f in result["findings"]]
    assert codes.count(I.FORBIDDEN_BONE) == 3
    # NOT a count finding. The rebuild may legitimately add twist bones.
    assert I.MISSING_CORE_BONE not in codes
    assert result["bone_count"] == 62


def test_a_twist_bone_is_accepted_so_the_rebuild_is_not_refused(contract):
    """The other half of the same rule, and the one that is easy to
    lose. AF-R14 exists to rebuild the limbs; a check that refused a
    LeftUpperArmTwist would refuse the campaign it was written for."""
    objects = [dict(o) for o in _capture("z-blender-1")]
    armature = next(o for o in objects if o["type"] == "ARMATURE")
    armature["bones"] = dict(armature["bones"])
    armature["bones"]["LeftUpperArmTwist1"] = {"parent": "LeftUpperArm"}
    armature["bones"]["RightShoulderCorrective"] = {"parent": "RightShoulder"}

    result = I.assert_avatar(objects, "lord-zyvrax", contract=contract)
    assert result["ok"], [f["code"] for f in result["findings"]]
    assert result["observations"] == []
    # The topology digest MOVES (a bone was added); the core-bone-set
    # digest does NOT. That is the difference the contract records
    # between the two, and it is why identity is keyed to the second.
    pinned = contract["hashes"]
    assert result["digests"]["skeleton_topology_digest"] != (
        pinned["skeleton_topology_digest"]["value"])
    assert result["digests"]["core_bone_set_digest"] == (
        pinned["core_bone_set_digest"]["value"])


# --- site-specific facts ----------------------------------------------

@pytest.fixture
def c16_subject_repo(tmp_path):
    """Real named identity plus unrelated five-digit anatomy, no Blender."""
    identities = tmp_path / "contracts/identity"
    identities.mkdir(parents=True)
    historical = REPO / "contracts/identity/lord-zyvrax.json"
    (identities / historical.name).write_bytes(historical.read_bytes())
    anatomy = tmp_path / "contracts/anatomy"
    anatomy.mkdir()
    foreign = REPO / "contracts/anatomy/lord-z.json"
    (anatomy / foreign.name).write_bytes(foreign.read_bytes())
    return tmp_path


def test_c16_named_subject_ignores_other_products_anatomy(c16_subject_repo):
    """A fifth digit elsewhere must not change this four-digit exclusion."""
    from blender_scripts.authoring.lb_correct import c16_arm_silhouette as c16

    suffixes = c16._digit_suffixes(c16_subject_repo, "lord-zyvrax")
    assert suffixes == (
        "ThumbProximal", "ThumbIntermediate", "ThumbDistal", "Thumb",
        "IndexProximal", "IndexIntermediate", "IndexDistal", "Index",
        "MiddleProximal", "MiddleIntermediate", "MiddleDistal", "Middle",
        "LittleProximal", "LittleIntermediate", "LittleDistal", "Little",
    )


@pytest.mark.parametrize("identity_problem", ["missing", "malformed", "ambiguous", "empty_digits"])
def test_c16_unresolved_identity_refuses_instead_of_using_foreign_anatomy(
        c16_subject_repo, identity_problem):
    from blender_scripts.authoring.lb_correct import c16_arm_silhouette as c16

    path = c16_subject_repo / "contracts/identity/lord-zyvrax.json"
    requested = "lord-zyvrax"
    if identity_problem == "missing":
        requested = "missing-subject"
    elif identity_problem == "malformed":
        path.write_text("{ malformed JSON", encoding="utf-8")
    else:
        subject = json.loads(path.read_text(encoding="utf-8"))
        if identity_problem == "empty_digits":
            # V1 validates its count but not the enumerated list. A selector
            # must still refuse an empty exclusion, not quietly taper digits.
            subject["digits"]["names"] = []
            path.write_text(json.dumps(subject), encoding="utf-8")
        else:
            requested = "shared-name"
            subject["aliases"]["slugs"].append(requested)
            path.write_text(json.dumps(subject), encoding="utf-8")
            subject["avatar_id"] = "other-subject"
            subject["aliases"]["canonical_slug"] = "other-subject"
            subject["aliases"]["slugs"] = ["other-subject", requested]
            (path.parent / "other-subject.json").write_text(
                json.dumps(subject), encoding="utf-8")
    with pytest.raises(I.IdentityError):
        c16._digit_suffixes(c16_subject_repo, requested)


def test_gates_evaluate_still_has_no_callers_to_migrate():
    """The brief called `gates.evaluate` "the largest of the five
    because it needs an `avatar_id` threaded through its signature".

    Measured: it has ZERO callers. Every `evaluate` in the repo resolves
    to `factory.qa.zyvrax_gates.evaluate`, which SHADOWS the re-export
    with its own narrower function over `ZYVRAX_GATE_ORDER`. So the
    migration this site was sized by does not exist.

    This is the frozen migration list. If it grows, the proposal's
    "additive, zero callers" justification needs re-reading before it
    is applied.
    """
    # RESOLVE THE BOUND MODULE, never the alias spelling. A first draft
    # of this census excluded the shadow by testing whether the local
    # name contained "zyvrax", and `from factory.qa import zyvrax_gates
    # as zg` walked straight through it -- reporting two callers for a
    # function that has none. What decides is which module the name is
    # bound TO.
    REAL = "factory.motion.gates"
    SHADOW = "factory.qa.zyvrax_gates"
    callers = []
    for base in ("factory", "blender_scripts", "tests", "tools"):
        for root, _, files in os.walk(REPO / base):
            for name in files:
                if not name.endswith(".py"):
                    continue
                path = Path(root) / name
                try:
                    tree = ast.parse(path.read_text(encoding="utf-8"))
                except (OSError, SyntaxError, UnicodeDecodeError):
                    continue
                bound, direct = {}, set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        for a in node.names:
                            target = f"{node.module}.{a.name}"
                            local = a.asname or a.name
                            if a.name == "evaluate" and node.module in (
                                    REAL, "factory.motion"):
                                direct.add(local)
                            elif target in (REAL, SHADOW):
                                bound[local] = target
                    elif isinstance(node, ast.Import):
                        for a in node.names:
                            if a.name in (REAL, SHADOW):
                                bound[a.asname or a.name.split(".")[-1]] = (
                                    a.name)
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Call):
                        continue
                    fn = node.func
                    if isinstance(fn, ast.Name) and fn.id in direct:
                        callers.append(f"{path.name}:{node.lineno}")
                    elif (isinstance(fn, ast.Attribute)
                            and fn.attr == "evaluate"
                            and isinstance(fn.value, ast.Name)
                            and bound.get(fn.value.id) == REAL):
                        callers.append(f"{path.name}:{node.lineno}")

    assert callers == [], (
        f"factory.motion.gates.evaluate has gained callers: {callers}. "
        f"z-identity-wiring's proposal is additive and safe for zero "
        f"callers; re-read it against these before applying.")

    zg = (REPO / "factory" / "qa" / "zyvrax_gates.py").read_text(
        encoding="utf-8")
    assert "def evaluate(" in zg, (
        "zyvrax_gates no longer shadows evaluate, so the 18 call sites "
        "that reach it now reach factory.motion.gates.evaluate instead")


def test_region_freeze_still_needs_every_mesh_not_just_the_body():
    """Why this lane DECLINED to narrow `_read`'s loop.

    The eyes, teeth and tongue are separate objects in the real capture.
    `region_freeze` exists because a per-object hash passes trivially
    for the head; restricting it to the body mesh would delete the part
    of the check that works.
    """
    objects = _capture("z-blender-1")
    meshes = sorted(o["name"] for o in objects if o["type"] == "MESH")
    assert len(meshes) > 1, meshes
    body = I.assert_avatar(objects, "lord-zyvrax",
                           repo_root=REPO)["inspected"]["body_mesh"]
    companions = [m for m in meshes if m != body]
    assert companions, (
        "if the body were the only mesh, narrowing the loop would be "
        "free and this lane's reason for declining would be wrong")
    assert ADOPTION[
        "blender_scripts/authoring/motion/region_freeze.py"][
            "selection_declined"] is True
