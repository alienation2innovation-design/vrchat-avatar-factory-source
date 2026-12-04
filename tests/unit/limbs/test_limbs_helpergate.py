"""factory.limbs.helpergate: a recipe that requires runtime helpers refuses
every way they can fail to run. Each negative is a real failure shape."""
from __future__ import annotations

from factory.limbs import helpergate as G

REQ = {"required": True, "kind": "aim", "segments": ["LowerArm", "UpperArm"],
       "name_pattern": "Z{side}{bone}Twist"}
NAMES = G.required_helpers(REQ)


def block(**over):
    rows = [{"bone": n, "kind": "aim", "ok": True, "is_active": True, "locked": True} for n in NAMES]
    b = {"declared": len(rows), "added": len(rows), "helpers": rows}
    b.update(over)
    return b


def runtime(**over):
    out = []
    for n in NAMES:
        r = {"bone": n, "driver_moved_deg": 80.0, "helper_moved_deg": 40.0, "influence_mm": 6.0,
             "reset_deg": 0.01, "reset_mm": 0.01, "design_error_deg": 0.02, "design_error_at": "arm.overhead"}
        r.update(over.get(n, {}))
        out.append(r)
    return out


def test_all_four_running_is_proven():
    assert G.required_helpers(REQ) == ["ZLeftLowerArmTwist", "ZLeftUpperArmTwist",
                                       "ZRightLowerArmTwist", "ZRightUpperArmTwist"]
    assert G.refusals(REQ, block(), runtime()) == []


def test_empty_declaration_refuses():
    """verify-365a8304-20260929T011701Z: declared=0, added=0."""
    r = G.refusals(REQ, {"declared": 0, "added": 0}, [])
    assert len(r) == 1 and "declared none" in r[0]


def test_disconnected_driver_refuses():
    r = G.refusals(REQ, block(), runtime(ZLeftLowerArmTwist={"helper_moved_deg": 0.0}))
    assert any("DISCONNECTED DRIVER" in x and "ZLeftLowerArmTwist" in x for x in r)


def test_a_helper_that_moves_no_vertex_refuses():
    r = G.refusals(REQ, block(), runtime(ZRightUpperArmTwist={"influence_mm": 0.0}))
    assert any("moved no weighted vertex" in x for x in r)


def test_no_reset_refuses():
    r = G.refusals(REQ, block(), runtime(ZLeftUpperArmTwist={"reset_deg": 3.0}))
    assert any("did not return to rest" in x for x in r)


def test_inactive_wrong_kind_missing_and_unmeasured_refuse():
    b = block()
    b["helpers"][0]["is_active"] = False
    b["helpers"][1]["kind"] = "rotation"
    b["helpers"] = b["helpers"][:3]
    rt = runtime()
    rt[2]["influence_mm"] = None
    r = G.refusals(REQ, b, rt)
    assert any("not active" in x for x in r)
    assert any("kind 'rotation'" in x for x in r)
    assert any("required but not declared" in x and NAMES[3] in x for x in r)
    assert any("UNMEASURED" in x for x in r)


def test_a_recipe_without_the_requirement_asks_nothing():
    assert G.refusals({}, {"declared": 0}, None) == []


def test_the_first_real_unity_run_of_7988c601_is_refused():
    """verify-7988c601 (2026-09-29): four aim helpers declared, added, active
    and locked; VRC constraints never ticked in the editor probe, so the
    forearm helpers moved 0.0003 mm of skin over 69 driven poses and the
    upper-arm helpers read no driver at all. Its real numbers, refused."""
    rt = [{"bone": "ZLeftLowerArmTwist", "driver_moved_deg": 123.0, "helper_moved_deg": 0.0,
           "influence_mm": 0.0003, "reset_deg": 0.0, "reset_mm": 0.0},
          {"bone": "ZLeftUpperArmTwist", "driver_moved_deg": 0.0, "helper_moved_deg": None,
           "influence_mm": 0.0, "reset_deg": 0.0, "reset_mm": 0.0},
          {"bone": "ZRightLowerArmTwist", "driver_moved_deg": 123.0, "helper_moved_deg": 0.0,
           "influence_mm": 0.0002, "reset_deg": 0.0, "reset_mm": 0.0},
          {"bone": "ZRightUpperArmTwist", "driver_moved_deg": 0.0, "helper_moved_deg": None,
           "influence_mm": 0.0, "reset_deg": 0.0, "reset_mm": 0.0}]
    r = G.refusals(REQ, block(), rt)
    assert any("DISCONNECTED DRIVER" in x and "ZLeftLowerArmTwist" in x for x in r)
    assert any("moved no weighted vertex" in x and "ZRightLowerArmTwist" in x for x in r)
    assert any("UNMEASURED" in x and "ZLeftUpperArmTwist" in x for x in r)
    assert all(any(n in x for x in r) for n in NAMES)            # every helper refused


def test_a_running_helper_that_departs_from_its_design_is_refused():
    """920586cc: the swing-only helper sat still -- 107 deg from its design at arm.lateral."""
    r = G.refusals(REQ, block(), runtime(ZLeftUpperArmTwist={"design_error_deg": 106.9,
                                                             "design_error_at": "arm.lateral"}))
    assert any("departs 106.90 deg" in x and "ZLeftUpperArmTwist" in x for x in r)


def test_design_conformance_missing_is_unmeasured_not_green():
    r = G.refusals(REQ, block(), runtime(ZRightLowerArmTwist={"design_error_deg": None}))
    assert any("design conformance UNMEASURED" in x for x in r)
