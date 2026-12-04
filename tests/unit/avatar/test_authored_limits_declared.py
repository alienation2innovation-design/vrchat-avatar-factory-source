"""Authored Humanoid muscle limits are intentional, declared and justified.

`rig.human_limits` (Assemble.cs `AuthoredLimit`) is the only way a bone leaves Unity's default range. The old sentinels
(`test_every_bone_still_ships_the_default_limit`, `test_no_bone_ships_an_authored_muscle_limit`) forbade the bridge from
authoring anything; that is no longer the rule. The rule now is: an authored limit is (1) declared in a manifest, (2) inside the
schema floor, (3) justified in `why`, (4) reported by the assemble record exactly as declared, and (5) confined to manifests that
are allowed to carry one. The approved lineages ship none.
"""
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
MANIFESTS = sorted((REPO / "manifests").glob("*.json"))

#: manifests that may carry authored limits. Everything else must ship the Unity default.
ALLOWED_AUTHORED = {"lord-z-arm-v4-fist"}
#: lineages whose bytes are immutable and must never author a limit
MUST_STAY_DEFAULT = {"lord-z-arm-v4", "lord-z-arm-v4-audit", "lord-z-arm-v4-b", "lord-z-arm-v4-c", "lord-z-arm-v4-d"}
SCHEMA_FLOOR = -180.0
FINGER_BONES = ("Thumb", "Index", "Middle", "Ring", "Little")


def _limits(path):
    m = json.loads(path.read_text(encoding="utf-8"))
    return m["avatar"]["id"], (m.get("rig") or {}).get("human_limits") or []


def test_only_declared_manifests_author_limits():
    offenders = []
    for p in MANIFESTS:
        aid, lim = _limits(p)
        if lim and aid not in ALLOWED_AUTHORED:
            offenders.append(aid)
        if aid in MUST_STAY_DEFAULT:
            assert not lim, f"{aid} is an approved/immutable lineage and must ship default limits"
    assert not offenders, f"manifests authoring limits without being declared here: {offenders}"


@pytest.mark.parametrize("path", [p for p in MANIFESTS if _limits(p)[1]], ids=lambda p: p.stem)
def test_every_authored_limit_is_justified_and_in_bounds(path):
    aid, lim = _limits(path)
    seen = set()
    for e in lim:
        key = (e["human"], e["dof"])
        assert key not in seen, f"{aid}: duplicate limit for {key}"
        seen.add(key)
        assert (e.get("why") or "").strip(), f"{aid}: {key} has no `why`"
        assert e["dof"] in (0, 1, 2)
        if "shift" in e:
            continue
        assert SCHEMA_FLOOR <= e["min"] < 0.0, f"{aid}: {key} min {e['min']} outside [{SCHEMA_FLOOR}, 0)"
        assert e.get("max", 0.0) >= 0.0


@pytest.mark.parametrize("path", [p for p in MANIFESTS if _limits(p)[1]], ids=lambda p: p.stem)
def test_the_assemble_record_reports_exactly_what_the_manifest_declares(path):
    aid, lim = _limits(path)
    rep = REPO / "builds" / "_avatar" / aid / "assemble-report.json"
    if not rep.exists():
        pytest.skip("no assemble record for %s in this checkout (builds/ is not committed)" % aid)
    r = json.loads(rep.read_text(encoding="utf-8"))
    got = {e["human"]: e for e in r["humanoid"]["authored_limits"]}
    assert set(got) == {e["human"] for e in lim}, "the record must name every authored bone and no other"
    for e in lim:
        want = f"{e['dof']}:"
        assert any(a.startswith(want) and f"[{e['min']:g}," in a for a in got[e["human"]]["authored"]), (e["human"], got[e["human"]]["authored"])
        assert got[e["human"]]["why"].strip()
    assert r["humanoid"]["avatar_is_valid"] and r["humanoid"]["avatar_is_human"]


def test_a_fist_limit_never_touches_the_extension_side():
    """The repair widens FLEXION only (`min`); `max` is left to Unity's default so every muscle >= 0 (Open, the bind) is unchanged."""
    p = REPO / "manifests" / "lord-z-arm-v4-fist.json"
    if not p.exists():
        pytest.skip("experiment manifest absent")
    _, lim = _limits(p)
    assert lim
    for e in lim:
        assert e.get("max", 0.0) == 0.0, "an explicit max would move the extension side"
        assert e["dof"] == 2 and e["human"].endswith(("Proximal", "Intermediate")), \
            "only Stretched on Proximal/Intermediate (a Distal without a child cannot be authored: no axis length)"
