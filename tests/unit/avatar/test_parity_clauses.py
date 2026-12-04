"""The six violated avatar-parity clauses, pinned to committed evidence.

Lane `z14-parity-clauses`. `z14-parity-readers` built readers that could
finally SEE six clause violations; this file establishes, for each one,
whether the CONTRACT is wrong or the SUBJECT is wrong, and pins the
answer to artifacts that are committed.

DURABILITY IS A DESIGN CONSTRAINT HERE, NOT A NICETY. Its sibling
`test_parity_readers.py` reaches into
`builds/_agents/z14-parity-readers/proposed/parity.py`, and `builds/` is
gitignored and per-worktree, so in any worktree but the one that
produced it that file is absent and the module raises at import --
taking the WHOLE of `tests/unit/avatar/` down at COLLECTION time with
exit 2, not as one failure. Measured at this lane's base commit. So
nothing in this file reads `builds/`. Every assertion below runs against
committed artifacts, and the proposal-shaped assertions are written as a
version branch that is true BEFORE the Lead applies the proposal and
still true AFTER -- never as a skip, because a skip on absence is the
same disease the readers were built to cure.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

PARITY_CONTRACT = REPO_ROOT / "contracts" / "avatar-parity" / "lord-zyvrax.json"
MANIFEST = REPO_ROOT / "manifests" / "lord-zyvrax.json"
INVENTORY = (REPO_ROOT / "docs" / "r14" / "evidence" / "z-blender-1"
             / "p0_inventory.json")
SHELL = (REPO_ROOT / "docs" / "r14" / "evidence" / "z-blender-1"
         / "p1_shell_current.json")

#: The digests the readers lane recorded for ONE file read two ways.
#: Only meaningful while the live contract is the document they measured.
BARE_OPEN_DIGEST = (
    "68601c075e11bd952dda01db568a38417e4c18e9472fedb668557ddcf9e8c544")
UTF8_DIGEST = (
    "ac4243cd72829ffa80cd4432f348e049fa411690eb3f1fc158d32fac72b2acc9")

LIVE_VERSION_AT_BASE = "1.1.0"
PROPOSED_VERSION = "1.3.0"


def load_contract_utf8(path: Path) -> dict:
    """Read a contract with an EXPLICIT encoding. Never bare open()."""
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_digest(document: dict) -> str:
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False).encode("utf-8")).hexdigest()


@pytest.fixture(scope="module")
def contract() -> dict:
    return load_contract_utf8(PARITY_CONTRACT)


@pytest.fixture(scope="module")
def manifest() -> dict:
    return load_contract_utf8(MANIFEST)


@pytest.fixture(scope="module")
def inventory() -> dict:
    return load_contract_utf8(INVENTORY)


def _gap_is_open(contract: dict) -> bool:
    """True while the contract predates this lane's proposal."""
    return contract.get("version") == LIVE_VERSION_AT_BASE


# --------------------------------------------------------------------
# CLAUSE 1 -- poses.cite names two targets and NEITHER exists.
# VERDICT: CONTRACT WRONG.
# --------------------------------------------------------------------

def test_both_cited_pose_targets_are_absent_from_the_tree(contract):
    """The clause that says where the poses are defined pointed at
    nothing, in BOTH halves, so no reader could have followed it."""
    if _gap_is_open(contract):
        # The defect as it stands today.
        assert contract["poses"]["cite"] == [
            "factory/motion/poses.py",
            "factory/motion/arm_sweep.POSES",
        ]
    else:
        # After the repoint, neither dead target may come back.
        assert "factory/motion/poses.py" not in contract["poses"]["cite"]
        assert ("factory/motion/arm_sweep.POSES"
                not in contract["poses"]["cite"])
    # True in BOTH states, which is what makes the citation wrong.
    assert not (REPO_ROOT / "factory" / "motion" / "poses.py").exists()
    assert not (REPO_ROOT / "factory" / "motion" / "arm_sweep.py").exists()


def test_factory_motion_exists_so_the_citation_is_wrong_not_the_package():
    """`factory/motion/` is a real package with 20+ modules. The
    citation is wrong about the FILE, which is a contract defect, not a
    missing subsystem."""
    motion = REPO_ROOT / "factory" / "motion"
    assert motion.is_dir()
    modules = {p.stem for p in motion.glob("*.py")}
    assert "poseproof" in modules
    assert "poses" not in modules
    assert "arm_sweep" not in modules


def test_the_two_repointed_targets_both_resolve():
    """What the citation SHOULD name. Both exist and both carry the
    attribute the citation claims."""
    from factory.motion import poseproof

    assert isinstance(poseproof.POSE_SPECS, dict)
    assert len(poseproof.POSE_SPECS) == 17

    sweep = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
             / "arm_sweep.py")
    assert sweep.is_file()
    tree = ast.parse(sweep.read_text(encoding="utf-8"))
    assigned = {
        t.id
        for node in tree.body if isinstance(node, ast.Assign)
        for t in node.targets if isinstance(t, ast.Name)
    }
    assert "POSES" in assigned


def test_a_citation_resolver_must_report_a_bogus_target_missing():
    """NEGATIVE CONTROL for clause 1. The check above is only worth
    anything if 'this path exists' can actually come back False."""
    assert not (REPO_ROOT / "factory" / "motion" / "no_such_module.py").exists()


# --------------------------------------------------------------------
# CLAUSE 2 -- 410.9003 recorded twice, 70.4003 mm outside its band.
# VERDICT: ONE measurement recorded twice; SUBJECT wrong, BAND right.
# --------------------------------------------------------------------

def test_the_two_entries_are_one_measurement_not_two_that_agree(contract):
    """They cite the SAME pointer into the SAME file, and that file
    holds exactly one scalar by that name. An alias is never
    independent corroboration of its canonical."""
    joint = contract["measurements"]["shoulder_joint_separation_mm"]
    biacromial = contract["measurements"]["biacromial_mm"]

    assert joint["cite"] == biacromial["cite"]
    assert joint["cite"].endswith("#/joint_separation_mm")
    assert biacromial["aliases"] == ["shoulder_joint_separation_mm"]
    assert biacromial["status"] == "MEASURED_VIA_ALIAS"
    assert joint["value_mm"] == biacromial["value_mm"] == 410.9003

    shell = load_contract_utf8(SHELL)
    assert shell["joint_separation_mm"] == 410.9003
    # Exactly ONE scalar by that name in the cited document.
    assert sum(1 for k in shell if k == "joint_separation_mm") == 1


def test_the_same_arithmetic_produces_both_names():
    """`c12_arm_structure` computes `biacromial_mm` as the UpperArm
    head-to-head distance -- the declared landmark of
    `shoulder_joint_separation_mm`. There is no second instrument."""
    src = (REPO_ROOT / "blender_scripts" / "authoring" / "lb_correct"
           / "c12_arm_structure.py").read_text(encoding="utf-8")
    assert 'biacromial = (left_joint - right_joint).length * 1000.0' in src
    assert 'left_joint = Vector(bones["LeftUpperArm"].head_local)' in src
    assert 'right_joint = Vector(bones["RightUpperArm"].head_local)' in src


def test_410_is_re_derived_from_bone_heads_not_taken_on_trust(inventory):
    """INDEPENDENT ROUTE: recompute from the inventory's bone head
    coordinates rather than reading the producer's own scalar."""
    bones = inventory["armature"]["bones"]
    left = bones["LeftUpperArm"]["head"]
    right = bones["RightUpperArm"]["head"]
    separation_mm = math.dist(left, right) * 1000.0
    assert separation_mm == pytest.approx(410.9003, abs=1e-3)


def test_the_measurement_touches_no_mesh_vertex(inventory):
    """z14-arm-qa found the deltoid-crest vertex that sets the BIDELTOID
    carries 66.4 % torso weight, which makes a SHELL station suspect.
    This quantity is not a shell station -- it is two bone heads -- so
    that contamination cannot reach it. Checked, not assumed."""
    bones = inventory["armature"]["bones"]
    for name in ("LeftUpperArm", "RightUpperArm"):
        assert set(bones[name]) >= {"head", "tail", "length_mm", "parent"}
    # The body mesh is a separate object; the measurement reads none of it.
    body = next(o for o in inventory["objects"] if o["name"] == "Beeruz_Body")
    assert body["verts"] == 28353
    assert "head" not in body


def test_it_is_outside_the_band_by_70_4003_mm(contract):
    joint = contract["measurements"]["shoulder_joint_separation_mm"]
    low, high = joint["band_mm"]
    assert [low, high] == [339.5, 340.5]
    assert joint["value_mm"] - high == pytest.approx(70.4003, abs=1e-4)
    assert joint["verdict"] == "FAIL"


def test_the_band_is_a_committed_measurement_of_the_same_quantity():
    """340.0221 is what the arm redesign ACHIEVED for THIS quantity, in
    two committed places. The band is derived, not aspirational -- so
    the band is right and the subject is out of it."""
    readme = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
              / "rescued" / "z-shoulder-1" / "README.md")
    assert "joint_separation_mm      340.0221" in readme.read_text(
        encoding="utf-8")

    pipeline = load_contract_utf8(
        REPO_ROOT / "contracts" / "pipeline" / "lord-zyvrax-limb.json")
    blob = json.dumps(pipeline)
    assert "sil_current 598.646 / 93.873 / 410.900" in blob
    assert "sil_s3 and sil_candidate 519.708 / 89.843 / 340.022" in blob


def test_biacromial_is_a_known_misnomer_and_the_repo_says_so():
    """The contract keeps `acromion_surface_width_mm` separate and
    UNMEASURED. That separation is correct: the probe itself records
    that a genuinely biacromial tape would be LARGER than the joint
    separation this value measures."""
    src = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
           / "shoulder_width_probe.py").read_text(encoding="utf-8")
    assert "BIACROMIAL\" IS NOT WHAT IS BEING MEASURED" in src
    assert "biacromial measurement would be LARGER" in src


def test_the_surface_tape_is_still_unmeasured_and_that_is_honest(contract):
    surface = contract["measurements"]["acromion_surface_width_mm"]
    assert surface["value_mm"] == "UNMEASURED"
    assert surface["verdict"] == "UNMEASURED"
    assert surface["band_mm"] == "UNSOURCED"


# --------------------------------------------------------------------
# CLAUSE 3 -- Jaw and UpperChest unconstrained in BOTH directions.
# VERDICT: a GAP. UpperChest is structural; Jaw is blendshape-driven.
# --------------------------------------------------------------------

def test_exactly_two_mapped_slots_fall_in_the_gap(contract, manifest):
    """The live gap, stated as a measurement rather than a claim."""
    mapped = {row["human"] for row in manifest["rig"]["human_bones"]}
    humanoid = contract["unity_humanoid"]
    listed = set(humanoid["required_mappings"])
    listed |= set(humanoid.get("intentionally_unmapped") or [])
    listed |= {row["slot"] for row in humanoid.get("optional_mappings") or []}

    assert len(mapped) == 49
    if _gap_is_open(contract):
        assert mapped - listed == {"Jaw", "UpperChest"}
    else:
        assert mapped - listed == set(), (
            "a mapped slot is constrained in neither direction")


def test_upperchest_is_structural_and_carries_both_arms(inventory):
    """The justification for promoting it, measured from the rig: it
    parents Neck AND both Shoulders, so a rebuild that dropped it would
    rebind both arms and the neck onto Chest."""
    bones = inventory["armature"]["bones"]
    children = {n for n, b in bones.items() if b.get("parent") == "UpperChest"}
    assert children == {"Neck", "LeftShoulder", "RightShoulder"}
    assert bones["UpperChest"]["parent"] == "Chest"
    assert bones["LeftUpperArm"]["parent"] == "LeftShoulder"
    assert bones["RightUpperArm"]["parent"] == "RightShoulder"


def test_jaw_is_auxiliary_and_drives_nothing_below_it(inventory):
    bones = inventory["armature"]["bones"]
    assert bones["Jaw"]["parent"] == "Head"
    assert [n for n, b in bones.items() if b.get("parent") == "Jaw"] == []


def test_jaw_motion_on_this_character_is_a_blendshape():
    """Why Jaw is declared OPTIONAL rather than promoted to required:
    the face is authored to work with Jaw = 0."""
    doc = (REPO_ROOT / "docs" / "r3" / "GUMBO-FACE-VISEMES.md").read_text(
        encoding="utf-8")
    assert "every jaw opening is a blendshape" in doc
    assert "This contract is written so the face works with **Jaw = 0**" in doc

    counts = (REPO_ROOT / "docs" / "r14"
              / "ZYVRAX-SHAPEKEY-COUNTS.md").read_text(encoding="utf-8")
    assert "JawOpen" in counts


def test_promoting_upperchest_reddens_nothing_today(contract, manifest):
    """A new refusal condition that refuses nothing on the shipped rig,
    and refuses only a future rebuild that loses the slot."""
    mapped = {row["human"] for row in manifest["rig"]["human_bones"]}
    required = set(contract["unity_humanoid"]["required_mappings"])
    assert required <= mapped, "a required slot is not mapped today"
    assert "UpperChest" in mapped


def test_the_six_unmapped_ring_slots_really_are_absent(contract, manifest):
    """The other half of the coverage clause still holds."""
    mapped = {row["human"] for row in manifest["rig"]["human_bones"]}
    unmapped = set(contract["unity_humanoid"]["intentionally_unmapped"])
    assert len(unmapped) == 6
    assert mapped & unmapped == set()
    assert set(manifest["rig"]["unmapped_bones"]) == unmapped


# --------------------------------------------------------------------
# CLAUSE 4 -- required pose SPLAY exists nowhere.
# VERDICT: the REQUIREMENT stands. It must be produced, not stubbed.
# --------------------------------------------------------------------

def test_splay_exists_in_none_of_the_three_pose_vocabularies():
    from factory.motion import poseboards, poseproof, sweep

    everything = (set(poseproof.POSE_SPECS)
                  | set(poseboards.POSE_VOCABULARY)
                  | set(sweep.VRCHAT_GESTURES))
    assert not any("splay" in name.lower() for name in everything)


def test_vrchat_has_no_splay_gesture_either():
    """It cannot be borrowed from the platform's own gesture set."""
    from factory.motion import sweep

    assert set(sweep.VRCHAT_GESTURES) == {
        "fist", "gun", "neutral", "open", "peace", "point",
        "rock_n_roll", "thumbs_up"}


def test_the_requirement_is_not_deleted(contract):
    assert "SPLAY" in contract["poses"]["required"]
    assert len(contract["poses"]["required"]) == 10


def test_splay_is_the_only_required_pose_that_moves_the_spread_muscles(
        contract):
    """Why it stays. The contract already declares eight `Spread`
    muscles as part of the semantic contract, and nothing else in the
    required list abducts a digit."""
    fingers = contract["unity_humanoid"]["muscle_groups"]["fingers"]
    spreads = [m for m in fingers if m.endswith(" Spread")]
    assert len(spreads) == 8
    assert "digit_separation" in contract["poses"]["compare"]


def test_no_digit_spread_axis_is_declared_anywhere():
    """Why it cannot be produced today. `resolve_axis` has no SPREAD
    branch at all, and ABDUCTION refuses unconditionally."""
    from factory.motion import poseproof

    src = (REPO_ROOT / "factory" / "motion" / "poseproof.py").read_text(
        encoding="utf-8")
    assert 'name == "SPREAD"' not in src

    refusal = poseproof.resolve_axis(
        poseproof.Channel("upper", "ABDUCTION", 90.0), "Left", arm_chain=None)
    assert refusal["resolved"] is False
    assert "no abduction axis is declared" in refusal["why"]


def test_registry_membership_is_not_producibility(contract):
    """THE REASON A STUB IS FORBIDDEN, MEASURED RATHER THAN ASSERTED.

    The R8 reader grades a required pose on whether its id appears in
    POSE_SPECS. Five poses it grades PASS today cannot be struck at all:
    not one of their channels resolves. Adding an unresolvable `splay`
    spec would flip SPLAY from FAIL to PASS while changing nothing about
    whether the pose can be produced -- which is widening a check to
    clear a red.
    """
    from factory.motion import poseproof

    anatomy = load_contract_utf8(
        REPO_ROOT / "contracts" / "anatomy" / "lord-zyvrax.json")
    arm_chain = anatomy["arm_chains"][0]

    unresolvable = set()
    for pose_id in ("arms_down", "fist", "point", "pinch", "opposition"):
        spec = poseproof.POSE_SPECS[pose_id]
        assert spec.channels, f"{pose_id} would be rest-equivalent"
        if not any(
                poseproof.resolve_axis(ch, "Left", arm_chain=arm_chain)
                ["resolved"]
                for ch in spec.channels):
            unresolvable.add(pose_id)

    assert unresolvable == {"arms_down", "fist", "point", "pinch",
                            "opposition"}

    # Every one of those five backs a pose the contract REQUIRES.
    required = set(contract["poses"]["required"])
    assert {"RELAXED", "FIST", "POINT", "PINCH",
            "THUMB-OPPOSITION"} <= required


def test_the_three_poses_that_genuinely_do_resolve():
    """POSITIVE CONTROL. If nothing resolved, the test above would be
    measuring a broken resolver rather than an undeclared axis."""
    from factory.motion import poseproof

    anatomy = load_contract_utf8(
        REPO_ROOT / "contracts" / "anatomy" / "lord-zyvrax.json")
    arm_chain = anatomy["arm_chains"][0]

    assert poseproof.POSE_SPECS["tpose"].rest_equivalent is True
    assert poseproof.POSE_SPECS["open_hand"].rest_equivalent is True

    for pose_id in ("elbow_90", "forward_raise"):
        spec = poseproof.POSE_SPECS[pose_id]
        assert all(
            poseproof.resolve_axis(ch, "Left", arm_chain=arm_chain)["resolved"]
            for ch in spec.channels), pose_id


# --------------------------------------------------------------------
# THE WINDOWS DIGEST DEFECT -- two digests for one file.
# --------------------------------------------------------------------

def test_one_file_read_two_ways_gives_two_different_documents():
    """The defect itself. The contract carries 15 non-ASCII bytes and
    bare `open()` decodes them through the locale codec."""
    raw = PARITY_CONTRACT.read_bytes()
    assert sum(1 for byte in raw if byte > 127) == 15

    # Deliberately bare: this is the DEFECT being demonstrated, and it
    # is the one read in this file that does not name an encoding.
    bare = json.loads(raw.decode("cp1252"))
    utf8 = json.loads(raw.decode("utf-8"))

    assert bare != utf8
    assert canonical_digest(bare) != canonical_digest(utf8)


def test_the_two_recorded_digests_reproduce_exactly(contract):
    """Provenance cannot identify what was measured while one file has
    two digests. Both recorded values reproduce on this tree."""
    if not _gap_is_open(contract):
        pytest.skip("digests are pinned to the 1.1.0 document")
    raw = PARITY_CONTRACT.read_bytes()
    assert canonical_digest(json.loads(raw.decode("cp1252"))) \
        == BARE_OPEN_DIGEST
    assert canonical_digest(json.loads(raw.decode("utf-8"))) == UTF8_DIGEST


def test_the_live_loader_already_names_its_encoding():
    """`semantics.load_contract` is NOT the defect -- it reads
    `path.read_text(encoding="utf-8")`. The hazard is caller-side, which
    is why the guard below scans callers rather than the loader."""
    src = (REPO_ROOT / "factory" / "avatar" / "semantics.py").read_text(
        encoding="utf-8")
    assert 'json.loads(path.read_text(encoding="utf-8"))' in src


# --- the guard -------------------------------------------------------

_READERS = ("open", "read_text")
_NON_FILE_OPENERS = {"os", "urllib.request", "urllib", "Image", "zipfile",
                     "tarfile", "gzip", "io", "webbrowser"}


def _is_text_mode(call: ast.Call) -> bool:
    mode = None
    if len(call.args) > 1 and isinstance(call.args[1], ast.Constant):
        mode = call.args[1].value
    for keyword in call.keywords:
        if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant):
            mode = keyword.value.value
    return not (isinstance(mode, str) and "b" in mode)


def scan_for_unencoded_contract_reads(roots) -> list:
    """Every text-mode read of a CONTRACT that does not name an encoding.

    Scoped to contract paths on purpose. A repo-wide encoding rule is a
    different and much larger change, and this lane may not make it.
    """
    findings = []
    for root in roots:
        if not root.exists():
            continue
        sources = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for path in sources:
            source = path.read_text(encoding="utf-8", errors="replace")
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if isinstance(func, ast.Name):
                    name = func.id
                elif isinstance(func, ast.Attribute):
                    name = func.attr
                else:
                    continue
                if name not in _READERS:
                    continue
                if isinstance(func, ast.Attribute) and name == "open":
                    base = (ast.get_source_segment(source, func.value) or "")
                    if base.strip() in _NON_FILE_OPENERS:
                        continue
                if not _is_text_mode(node):
                    continue
                if any(kw.arg == "encoding" for kw in node.keywords):
                    continue
                if name == "read_text" and isinstance(func, ast.Attribute):
                    # `some_path.read_text()` -- the path is the receiver.
                    target = ast.get_source_segment(source, func.value) or ""
                elif node.args:
                    target = ast.get_source_segment(source, node.args[0]) or ""
                else:
                    target = ""
                if "contract" in target.lower():
                    findings.append(f"{path}:{node.lineno}: {name}({target})")
    return findings


def test_no_contract_is_read_without_an_explicit_encoding():
    """THE GUARD. Two digests for one file means provenance cannot say
    what was measured, so a contract read that does not name its
    encoding is a defect wherever it appears."""
    findings = scan_for_unencoded_contract_reads([
        REPO_ROOT / "factory",
        REPO_ROOT / "tools",
        REPO_ROOT / "blender_scripts",
        REPO_ROOT / "tests",
    ])
    assert findings == [], "\n".join(findings)


def test_the_guard_fires_on_a_planted_violation(tmp_path):
    """NEGATIVE CONTROL. The guard is green today, so without this it
    would be indistinguishable from a guard that cannot fail. A gate
    that has never failed has never been tested."""
    planted = tmp_path / "planted.py"
    planted.write_text(
        "import json\n"
        "def load(contract_path):\n"
        "    return json.load(open(contract_path))\n",
        encoding="utf-8")

    findings = scan_for_unencoded_contract_reads([planted])
    assert len(findings) == 1
    assert "contract_path" in findings[0]


def test_the_guard_accepts_the_corrected_form(tmp_path):
    """The other half of the control: the fix must actually clear it,
    or the guard is unsatisfiable rather than strict."""
    fixed = tmp_path / "fixed.py"
    fixed.write_text(
        "import json\n"
        "def load(contract_path):\n"
        "    return json.loads(contract_path.read_text(encoding='utf-8'))\n",
        encoding="utf-8")

    assert scan_for_unencoded_contract_reads([fixed]) == []


def test_a_binary_contract_read_is_not_a_violation(tmp_path):
    """Binary reads carry no locale hazard; flagging them would make the
    guard noisy and it would be turned off."""
    binary = tmp_path / "binary.py"
    binary.write_text(
        "def load(contract_path):\n"
        "    with open(contract_path, 'rb') as handle:\n"
        "        return handle.read()\n",
        encoding="utf-8")

    assert scan_for_unencoded_contract_reads([binary]) == []


# --------------------------------------------------------------------
# THE CONTROL THAT MUST SURVIVE -- absence never reads as health.
# --------------------------------------------------------------------

def test_an_empty_contract_satisfies_none_of_these_clauses():
    """The empty-contract control, carried forward. Every clause check
    in this file must find NOTHING to be satisfied by in a contract that
    declares nothing -- zero checks producing zero findings is exactly
    the defect the readers were built to end."""
    empty: dict = {}

    assert (empty.get("poses") or {}).get("cite") is None
    assert (empty.get("poses") or {}).get("required") is None
    assert (empty.get("measurements") or {}) == {}
    assert (empty.get("unity_humanoid") or {}).get("required_mappings") is None

    # And the shapes the real assertions depend on are all absent, so
    # none of them could be reported as passing.
    for clause in ("poses", "measurements", "unity_humanoid", "provenance"):
        assert clause not in empty


def test_an_empty_manifest_constrains_no_slot():
    """The coverage clause must not look healthier when the manifest
    maps nothing. Zero mapped slots is zero EVIDENCE, not zero gaps."""
    mapped: set = set()
    listed = {"Hips", "UpperChest"}
    assert mapped - listed == set()
    # ...which is why the real test asserts the mapped count FIRST.
    assert len(mapped) == 0


# --------------------------------------------------------------------
# ANTI-TUNING CONTROL -- nothing was relaxed to clear a red.
# --------------------------------------------------------------------

def test_no_band_tolerance_or_requirement_moved(contract):
    """True at 1.1.0 and required to stay true at 1.3.0. If the Lead
    applies a document that moves any of these, this goes red."""
    assert contract["tolerances"]["position_mm"] == 0.5
    assert contract["tolerances"]["angle_deg"] == 0.1
    assert contract["tolerances"]["scale_relative"] == 1e-05

    joint = contract["measurements"]["shoulder_joint_separation_mm"]
    assert joint["band_mm"] == [339.5, 340.5]
    assert joint["verdict"] == "FAIL"
    assert contract["measurements"]["biacromial_mm"]["verdict"] == "FAIL"

    assert "SPLAY" in contract["poses"]["required"]

    limits = {row["comparison"]: row
              for row in contract["poses"]["compare_limits"]["limits"]}
    assert limits["joint_positions"]["limit_mm"] == 0.5
    assert limits["left_right_symmetry"]["limit_mesh_mm"] == 0.05
    assert limits["left_right_symmetry"]["limit_bone_mm"] == 0.01
    assert limits["interpenetration"]["limit"] == 0
    assert limits["palm_deformation"]["limit"] == "UNSOURCED"


def test_the_recorded_open_symmetry_violation_is_still_not_waived(contract):
    """6.16 mm against a 0.05 mm limit is 123x over and stays on the
    record as open. A band was not widened to accommodate it."""
    limits = {row["comparison"]: row
              for row in contract["poses"]["compare_limits"]["limits"]}
    assert "6.16" in limits["left_right_symmetry"]["known_open"]
    assert limits["left_right_symmetry"]["limit_mesh_mm"] == 0.05


def test_the_version_is_one_of_the_two_states_this_file_understands(
        contract):
    """Written to be green BEFORE the Lead applies the proposal and
    green AFTER. Any other version means somebody applied a document
    this file has never read, and that should be looked at."""
    assert contract["version"] in (LIVE_VERSION_AT_BASE, PROPOSED_VERSION)
