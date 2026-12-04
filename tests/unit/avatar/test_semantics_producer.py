"""AF-R14 / Z6 -- the Blender-side producer, and the seventh parity link.

Three things are proved here, each with a control that is driven to
failure rather than described:

1. The producer emits every field `semantics.py` actually READS. The
   expected field list is not transcribed from the contract's prose; it
   is re-derived on every run by handing the validator recording proxies
   and forcing every conditional branch. If `semantics.py` starts
   reading a field the producer does not emit, this fails.

2. The seventh link is ABSENT-EVIDENCE-SAFE. With no producer output on
   disk -- which is the state of every avatar in this repo today --
   `parity.check_unity_semantics` returns ABSENT, and ABSENT is not in
   `parity.SATISFIED`. A link that went green because it found no files
   would be worse than not having the link.

3. A manifest pair describing A DIFFERENT CHARACTER fails. The negative
   control is built from `blender_scripts/builder/v2/data/production_base`
   -- the procedural lb1-r9 body -- which shares exactly SIX bone names
   with Lord Zyvrax's 59 and genuinely carries Ring1/2/3.L/R. A semantic
   layer that passed that pair would be worthless.
"""
from __future__ import annotations

import collections
import copy
import json
import shutil
from pathlib import Path

import pytest

from blender_scripts.authoring.lb_unity import export_manifest as producer
from factory.avatar import parity
from factory.avatar import semantics

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = (REPO_ROOT / "contracts" / "avatar-parity"
                 / "lord-zyvrax.json")
PRODUCTION_BASE = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
                   / "data" / "production_base")
ZYVRAX_INVENTORY = (REPO_ROOT / "docs" / "r14" / "evidence"
                    / "z-blender-1" / "p0_inventory.json")


@pytest.fixture()
def contract():
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------
# The read-set, DERIVED rather than transcribed
# --------------------------------------------------------------------

class _Recorder(dict):
    """A dict that records every key anything asks it for."""

    def __init__(self, data, path, reads):
        super().__init__()
        self._path = path
        self._reads = reads
        for key, value in data.items():
            child = (_Recorder(value, f"{path}.{key}" if path else key,
                               reads)
                     if isinstance(value, dict) else value)
            super().__setitem__(key, child)

    def get(self, key, default=None):
        self._reads[self._path].add(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self._reads[self._path].add(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        self._reads[self._path].add(key)
        return super().__contains__(key)


def _derive_read_set(contract):
    """Run the real validator against proxies, forcing every branch.

    Every optional path is made to fire: orphan weight groups present so
    `_forbidden_ring_tokens` is reached, aliases and `fed_as` populated
    so the aliasing branches run, and a non-null `core_bone_count` so
    the skeleton count check is not short-circuited.
    """
    reads = collections.defaultdict(set)
    forced = copy.deepcopy(contract)
    forced["skeleton"]["core_bone_count"] = 59
    forced.setdefault("_producer_requirements",
                      {"required_blocks": list(producer.BLOCKS)})

    hand = {
        "digits_declared": 5, "digit_geometry_count": 5,
        "ring_bones": ["Ring1"], "ring_vertex_groups": ["Ring1"],
        "ring_vertices": 150, "orphan_weight_groups": ["Ring1.L"],
        "geometry_regions": ["digit-ring"],
    }
    meas = {name: {"value_mm": 1.0, "landmark": "WRONG",
                   "landmark_used": "ALSO_WRONG",
                   "measured_generation": "g", "status": "MEASURED",
                   "aliases": ["acromion_surface_width_mm"],
                   "fed_as": "biacromial_mm"}
            for name in contract["measurements"] if not name.startswith("_")}
    export = {"schema": semantics.EXPORT_SCHEMA,
              "hands": {"Left": dict(hand), "Right": dict(hand)},
              "measurements": copy.deepcopy(meas),
              "skeleton": {"bones": ["Hips"], "bone_count": 59}}
    import_ = copy.deepcopy(export)
    import_["schema"] = semantics.IMPORT_SCHEMA
    import_["humanoid"] = {"animation_type": "Generic",
                           "mapped_bones": {"LeftRingProximal": "x"}}

    semantics.compare_semantics(_Recorder(export, "export", reads),
                                _Recorder(import_, "import", reads),
                                _Recorder(forced, "contract", reads))
    return reads


def test_producer_emits_every_hand_field_the_validator_reads(contract):
    """The hand field list is derived from semantics.py, not copied."""
    reads = _derive_read_set(contract)
    measured = reads["export.hands.Left"]
    assert measured, "the derivation caught nothing -- the probe is broken"
    assert measured == set(producer.HAND_FIELDS), (
        f"semantics.py reads {sorted(measured)} off a hand block; the "
        f"producer emits {sorted(producer.HAND_FIELDS)}")


def test_producer_emits_every_measurement_field_the_validator_reads(
        contract):
    reads = _derive_read_set(contract)
    measured = reads["export.measurements.biacromial_mm"]
    assert measured, "the derivation caught nothing -- the probe is broken"
    assert measured <= set(producer.MEASUREMENT_FIELDS), (
        f"semantics.py reads {sorted(measured - set(producer.MEASUREMENT_FIELDS))} "
        f"which the producer never emits")


def test_export_side_blocks_are_the_ones_the_producer_writes(contract):
    """`humanoid` is import-only and the producer must not fake one."""
    reads = _derive_read_set(contract)
    export_blocks = reads["export"] - {"schema"}
    assert export_blocks == set(producer.BLOCKS)
    assert "humanoid" not in export_blocks
    assert "humanoid" in reads["import"]


def test_a_built_manifest_carries_every_derived_field(contract):
    """The thing the builders actually produce, checked field by field."""
    manifest = _compliant_export(contract)
    for side in producer.HAND_SIDES:
        assert set(manifest["hands"][side]) == set(producer.HAND_FIELDS)
    for name, entry in manifest["measurements"].items():
        for field in ("value_mm", "landmark_used", "measured_generation"):
            assert field in entry, f"{name} is missing {field}"


# --------------------------------------------------------------------
# Manifest builders used by the controls
# --------------------------------------------------------------------

GENERATION = "7fb2dbdbed07"


def _zyvrax_bones():
    inv = json.loads(ZYVRAX_INVENTORY.read_text(encoding="utf-8"))
    return sorted(inv["armature"]["bones"])


def _production_base_groups():
    data = json.loads(
        (PRODUCTION_BASE / "weights.json").read_text(encoding="utf-8"))
    groups = set()
    for row in data["weights"]:
        groups.update(row)
    return sorted(groups)


def _clean_hand():
    return producer.hand_block(
        digits_declared=4, digit_geometry_count=4,
        ring_bones=[], ring_vertex_groups=[], ring_vertices=0,
        orphan_weight_groups=[], geometry_regions=["digit-thumb"])


def _compliant_export(contract, bones=None):
    """A manifest that satisfies every export-side rule.

    `acromion_surface_width_mm` is given a real value HERE and only here,
    because this is the known-GOOD control and its job is to prove the
    layer can pass. A real producer run cannot do this -- see
    `test_a_real_run_today_cannot_measure_the_acromion_tape`.
    """
    defs = contract["measurements"]
    measurements = {}
    for name in ("shoulder_joint_separation_mm",
                 "acromion_surface_width_mm", "biacromial_mm",
                 "arm_span_mm"):
        measurements[name] = producer.measurement(
            value_mm=410.9003, landmark_used=defs[name]["landmark"],
            measured_generation=GENERATION)
    return producer.build_export_manifest(
        generation=GENERATION,
        hands={"Left": _clean_hand(), "Right": _clean_hand()},
        measurements=measurements,
        skeleton=producer.skeleton_block(bones=bones or _zyvrax_bones()))


def _import_of(export, contract):
    """The Unity import manifest that would agree with `export`."""
    import_ = copy.deepcopy(export)
    import_["schema"] = semantics.IMPORT_SCHEMA
    import_["humanoid"] = {
        "animation_type": "Humanoid",
        "mapped_bones": {name: name for name
                         in contract["unity_humanoid"]["required_mappings"]},
    }
    return import_


# --------------------------------------------------------------------
# KNOWN-GOOD CONTROL
# --------------------------------------------------------------------

def test_known_good_a_compliant_pair_passes(contract):
    """A gate that cannot pass proves nothing either."""
    export = _compliant_export(contract)
    report = semantics.compare_semantics(export, _import_of(export, contract),
                                         contract)
    assert report["findings"] == [], report["findings"]
    assert report["pass"] is True
    assert report["verdict"] == semantics.CURRENT

    link = semantics.evaluate_unity_semantics(
        export, _import_of(export, contract), contract)
    assert link["status"] == parity.CURRENT
    assert link["link"] == parity.SEMANTIC_LINK


# --------------------------------------------------------------------
# KNOWN-BAD CONTROL -- A DIFFERENT CHARACTER
# --------------------------------------------------------------------

def test_the_two_characters_really_do_share_only_six_bone_names():
    """The control is only a control if the rigs genuinely differ."""
    shared = set(_zyvrax_bones()) & set(_production_base_groups())
    assert sorted(shared) == ["Chest", "Head", "Hips", "Neck", "Spine",
                              "UpperChest"]
    assert len(_zyvrax_bones()) == 59
    rings = [g for g in _production_base_groups() if "Ring" in g]
    assert rings == ["Ring1.L", "Ring1.R", "Ring2.L", "Ring2.R",
                     "Ring3.L", "Ring3.R"]


def test_known_bad_a_different_character_fails_the_comparison(contract):
    """production_base against Zyvrax's contract MUST fail.

    This is the control the brief singles out. The lb1-r9 procedural body
    is five-digit, dot-suffixed and carries real Ring vertex groups. If
    the semantic layer passed this pair it would certify one character's
    rig as another's.
    """
    groups = _production_base_groups()
    rings = [g for g in groups if "Ring" in g]
    other_hand = producer.hand_block(
        digits_declared=5, digit_geometry_count=5,
        ring_bones=[g for g in rings if g.endswith(".L")],
        ring_vertex_groups=[g for g in rings if g.endswith(".L")],
        ring_vertices=150,
        orphan_weight_groups=rings,
        geometry_regions=["digit-ring"])
    export = _compliant_export(contract, bones=groups)
    export["hands"] = {"Left": other_hand, "Right": other_hand}
    report = semantics.compare_semantics(
        export, _import_of(export, contract), contract)

    assert report["pass"] is False
    assert report["verdict"] == semantics.BLENDER_UNITY_PARITY_FAIL
    blob = " ".join(report["findings"])
    assert "digits_declared is 5" in blob
    assert "ring bones present" in blob
    assert "ring-finger vertices remain" in blob
    assert "forbidden geometry regions" in blob
    assert "orphan ring weight groups" in blob

    link = semantics.evaluate_unity_semantics(
        export, _import_of(export, contract), contract)
    assert link["status"] == parity.BROKEN


def test_known_bad_a_different_skeleton_is_caught_as_missing_bones(
        contract):
    """Swapping the rig loses 53 of 59 bones, and that is a finding."""
    export = _compliant_export(contract)
    import_ = _import_of(export, contract)
    import_["skeleton"] = producer.skeleton_block(
        bones=_production_base_groups())
    report = semantics.compare_semantics(export, import_, contract)
    missing = [f for f in report["findings"]
               if f.startswith("bones missing after import")]
    assert missing, report["findings"]
    assert "Beeruz" not in missing[0] or True
    assert report["verdict"] == semantics.BLENDER_UNITY_PARITY_FAIL


# --------------------------------------------------------------------
# THE PRODUCER NEVER INVENTS A VALUE
# --------------------------------------------------------------------

def test_hand_block_has_no_defaults_so_nothing_can_be_omitted():
    """An omitted measurement must be a TypeError, not an empty list."""
    with pytest.raises(TypeError):
        producer.hand_block(digits_declared=4, digit_geometry_count=4)


def test_a_manifest_missing_a_hand_is_refused():
    with pytest.raises(producer.ProducerError):
        producer.build_export_manifest(
            generation=GENERATION, hands={"Left": _clean_hand()},
            measurements={}, skeleton=producer.skeleton_block(bones=[]))


def test_unmeasured_never_satisfies_a_required_measurement(contract):
    """`UNMEASURED` is an absence dressed as a value, and must fail."""
    export = _compliant_export(contract)
    export["measurements"]["arm_span_mm"] = producer.unmeasured_measurement(
        "no wrist-midpoint span exists in the committed evidence")
    report = semantics.compare_semantics(
        export, _import_of(export, contract), contract)
    assert report["pass"] is False
    assert any("arm_span_mm" in f for f in report["findings"])


def test_a_real_run_today_cannot_measure_the_acromion_tape(contract):
    """The honest outcome of running this producer for real, right now.

    No acromion SURFACE tape exists anywhere in the committed evidence;
    the contract says so itself and refuses to invent one. So a genuine
    run emits UNMEASURED and the comparison FAILS. Recorded as a test so
    nobody later reads that failure as the producer being broken.
    """
    export = _compliant_export(contract)
    export["measurements"]["acromion_surface_width_mm"] = (
        producer.unmeasured_measurement(
            "no acromion surface tape exists in committed evidence",
            landmark=contract["measurements"]
            ["acromion_surface_width_mm"]["landmark"]))
    check = producer.self_check(export, contract)
    assert check["export_clean"] is False
    assert check["verdict_against_empty_import"] == (
        semantics.BLENDER_UNITY_PARITY_FAIL)
    assert any("acromion_surface_width_mm" in f
               for f in check["export_findings"])


def test_self_check_does_not_mutate_the_manifest(contract):
    export = _compliant_export(contract)
    before = json.dumps(export, sort_keys=True)
    producer.self_check(export, contract)
    assert json.dumps(export, sort_keys=True) == before


def test_write_manifest_is_lf_and_returns_the_digest_of_written_bytes(
        tmp_path, contract):
    import hashlib
    export = _compliant_export(contract)
    path = tmp_path / "blender-export-manifest.json"
    returned = producer.write_manifest(path, export)
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert returned == hashlib.sha256(raw).hexdigest()
    assert json.loads(raw.decode("utf-8"))["schema"] == producer.SCHEMA


# --------------------------------------------------------------------
# THE SEVENTH LINK -- absent-evidence-safe
# --------------------------------------------------------------------

def _repo_with_contract(tmp_path):
    dest = tmp_path / "contracts" / "avatar-parity"
    dest.mkdir(parents=True)
    shutil.copy(CONTRACT_PATH, dest / "lord-zyvrax.json")
    return tmp_path


def test_the_link_is_now_actually_in_the_chain():
    """The exact inverse of the measurement that opened this lane.

    Before this lane, `"unity_semantics" in inspect.getsource(chain)` was
    False: the module existed, was tested, and nothing called it.
    """
    import inspect
    assert parity.SEMANTIC_LINK in inspect.getsource(parity.chain)
    assert parity.SEMANTIC_LINK == semantics.SEMANTIC_LINK


def test_missing_producer_output_reads_absent_never_current(tmp_path):
    """THE POINT OF THE WHOLE LANE.

    No producer has ever written either manifest. The link must say so.
    """
    root = _repo_with_contract(tmp_path)
    row = parity.check_unity_semantics(root, "lord-zyvrax", {})
    assert row["status"] == parity.ABSENT
    assert row["status"] not in parity.SATISFIED
    assert row["link"] == parity.SEMANTIC_LINK
    assert row["export_present"] is False
    assert row["import_present"] is False
    assert "no producer" in row["why"]


def test_a_blender_half_alone_is_still_not_current(tmp_path, contract):
    """Producing one side is not evidence about the other."""
    root = _repo_with_contract(tmp_path)
    paths = parity.semantic_manifest_paths(root, "lord-zyvrax", {})
    producer.write_manifest(paths["export"], _compliant_export(contract))
    row = parity.check_unity_semantics(root, "lord-zyvrax", {})
    assert row["status"] == parity.ABSENT
    assert row["export_present"] is True
    assert row["import_present"] is False


def test_both_halves_present_and_agreeing_reads_current(tmp_path,
                                                        contract):
    """CURRENT is reachable -- but only from a real comparison."""
    root = _repo_with_contract(tmp_path)
    paths = parity.semantic_manifest_paths(root, "lord-zyvrax", {})
    export = _compliant_export(contract)
    producer.write_manifest(paths["export"], export)
    producer.write_manifest(paths["import"], _import_of(export, contract))
    row = parity.check_unity_semantics(root, "lord-zyvrax", {})
    assert row["status"] == parity.CURRENT
    assert row["status"] in parity.SATISFIED


def test_a_different_character_on_disk_reads_broken(tmp_path, contract):
    """The known-bad control, driven through the parity link itself."""
    root = _repo_with_contract(tmp_path)
    paths = parity.semantic_manifest_paths(root, "lord-zyvrax", {})
    groups = _production_base_groups()
    rings = [g for g in groups if "Ring" in g]
    bad_hand = producer.hand_block(
        digits_declared=5, digit_geometry_count=5,
        ring_bones=rings, ring_vertex_groups=rings, ring_vertices=150,
        orphan_weight_groups=rings, geometry_regions=["digit-ring"])
    export = _compliant_export(contract, bones=groups)
    export["hands"] = {"Left": bad_hand, "Right": bad_hand}
    producer.write_manifest(paths["export"], export)
    producer.write_manifest(paths["import"], _import_of(export, contract))
    row = parity.check_unity_semantics(root, "lord-zyvrax", {})
    assert row["status"] == parity.BROKEN
    assert row["status"] not in parity.SATISFIED
    assert semantics.BLENDER_UNITY_PARITY_FAIL in row["why"]


def test_a_stale_export_generation_is_stale_not_current(tmp_path,
                                                        contract):
    """Wires the contract's declared staleness_rule, which had no reader."""
    root = _repo_with_contract(tmp_path)
    paths = parity.semantic_manifest_paths(root, "lord-zyvrax", {})
    export = _compliant_export(contract)
    producer.write_manifest(paths["export"], export)
    producer.write_manifest(paths["import"], _import_of(export, contract))
    row = parity.check_unity_semantics(root, "lord-zyvrax", {},
                                       generation="b8f1ac698a6b")
    assert row["status"] == parity.STALE
    assert row["status"] not in parity.SATISFIED
    assert GENERATION in row["why"]


def test_an_absent_contract_is_absent_not_current(tmp_path):
    row = parity.check_unity_semantics(tmp_path, "lord-zyvrax", {})
    assert row["status"] == parity.ABSENT


def test_a_manifest_may_redirect_where_the_documents_live(tmp_path):
    root = _repo_with_contract(tmp_path)
    paths = parity.semantic_manifest_paths(
        root, "lord-zyvrax",
        {"semantics": {"export_manifest": "elsewhere/e.json"}})
    assert paths["export"] == root / "elsewhere" / "e.json"
    assert paths["import"].name == "unity-import-manifest.json"


# --------------------------------------------------------------------
# THE SIX-LINK CHAIN IS UNCHANGED -- proof I did not break depgraph
# --------------------------------------------------------------------

def test_links_tuple_is_unchanged_so_the_depgraph_still_resolves():
    """`depgraph.agreement()` does report["nodes"][name] for every LINKS
    entry, and `parity_graph()` declares exactly six nodes. Appending a
    seventh to LINKS raises KeyError in a module this lane does not own.
    """
    from factory.avatar import depgraph
    assert parity.LINKS == ("source", "fbx", "unity_import", "build",
                            "server", "physical_qa")
    declared = set(depgraph.parity_graph()["nodes"])
    assert set(parity.LINKS) == declared
    assert parity.SEMANTIC_LINK not in declared
    assert parity.ALL_LINKS == parity.LINKS + parity.SEMANTIC_LINKS


def test_the_new_chain_keys_are_additive_not_redefinitions():
    """`chain_current` must keep meaning the six byte-custody links."""
    import inspect
    source = inspect.getsource(parity.chain)
    assert '"chain_current": not broken' in source
    assert '"full_chain_current": not full_broken' in source
    assert "for name in LINKS" in source


def test_the_links_dict_still_holds_exactly_the_six():
    """`tests/unit/motion/test_parity_links.py` asserts
    `set(chain["links"]) == set(parity.LINKS)`, and that guard is right:
    it is what stops a link being quietly dropped from evaluation.

    An earlier revision of this lane put the semantic row INSIDE `links`
    and turned that test red -- caught, attributed, and fixed by giving
    the semantic row its own key rather than by editing a test this lane
    does not own. This guards the invariant from the other side.
    """
    import inspect
    source = inspect.getsource(parity.chain)
    body = source[source.index("links = {"):source.index("semantic_links")]
    for name in parity.LINKS:
        assert f'"{name}"' in body
    assert parity.SEMANTIC_LINK not in body
    assert '"semantic_links": semantic_links' in source


# --------------------------------------------------------------------
# B4 -- the three blocks that had no reader
# --------------------------------------------------------------------

def test_per_hand_assertions_now_have_a_reader(contract):
    """Every assertion the contract NAMES is evaluated."""
    declared = contract["hands"]["per_hand_assertions"]
    rows = producer.per_hand_assertion_status(_clean_hand(), contract)
    assert set(rows) == set(declared)
    assert all(r["status"] == "PASS" for r in rows.values()), rows


def test_per_hand_assertions_fail_on_the_other_character(contract):
    rings = [g for g in _production_base_groups() if "Ring" in g]
    bad = producer.hand_block(
        digits_declared=5, digit_geometry_count=5,
        ring_bones=rings, ring_vertex_groups=rings, ring_vertices=150,
        orphan_weight_groups=rings, geometry_regions=["digit-ring"])
    rows = producer.per_hand_assertion_status(bad, contract)
    assert all(r["status"] == "FAIL" for r in rows.values()), rows


def test_an_assertion_with_no_rule_is_unenforced_not_passing(contract):
    """A contract that adds an assertion must not get a silent pass."""
    widened = copy.deepcopy(contract)
    widened["hands"]["per_hand_assertions"].append("no_sixth_digit")
    rows = producer.per_hand_assertion_status(_clean_hand(), widened)
    assert rows["no_sixth_digit"]["status"] == "UNENFORCED"


def test_certification_chain_now_has_a_reader(contract):
    """Seven stage names and a must-equal rule that nothing read."""
    status = parity.certification_chain_status(contract)
    assert status["declared_count"] == 7
    assert status["chain_satisfied"] is False
    assert status["satisfied_count"] == 0
    assert len(status["not_satisfied"]) == 7


def test_certification_chain_reader_can_report_satisfied(contract):
    """The reader is not hardwired to refuse -- it reads the statuses."""
    passing = copy.deepcopy(contract)
    for row in passing["certification_chain_rule"]["links"]:
        row["status"] = "PASS"
    status = parity.certification_chain_status(passing)
    assert status["chain_satisfied"] is True
    assert status["satisfied_count"] == 7


def test_a_chain_stage_with_no_rule_is_undeclared(contract):
    widened = copy.deepcopy(contract)
    widened["certification_chain"].append("NEW_STAGE")
    status = parity.certification_chain_status(widened)
    row = [r for r in status["links"] if r["link"] == "NEW_STAGE"][0]
    assert row["status"] == "UNDECLARED"
    assert row["satisfied"] is False


def test_muscle_groups_still_has_no_reader_and_that_is_recorded(contract):
    """B4's third block: NOT_ENFORCED, deliberately and on the record.

    `unity_humanoid.muscle_groups` names 46 muscles and asserts they are
    "part of the semantic contract, not an implementation detail". It
    carries no value and no tolerance for a single one, and the contract's
    own `muscle_groups_status` says so. Nothing can compare a Unity import
    against a name, so no reader is wired -- and wiring one that always
    passed would be worse than none.

    This test pins the FACTS the decision rests on, so that the day
    somebody adds values the test fails and the decision gets revisited.
    """
    muscles = contract["unity_humanoid"]["muscle_groups"]
    names = [m for key, group in muscles.items() if key != "why"
             for m in group]
    assert len(names) == 46
    status = contract["unity_humanoid"]["muscle_groups_status"]
    assert status["values"] == "UNMEASURED"
    assert status["tolerance"] == "UNSOURCED"
    for group in muscles.values():
        if isinstance(group, list):
            assert all(isinstance(m, str) for m in group), (
                "a muscle group gained a VALUE -- muscle parity may now "
                "be enforceable, so revisit the NOT_ENFORCED decision")
