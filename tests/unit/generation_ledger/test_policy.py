"""Named, versioned, digested policies — and no policy values.

This lane authors none. What it must prove is that it can digest a
policy it cannot interpret, that the digest is the same number in
another process, and that an overridden run can never be mistaken for a
stock one.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from factory.generation.policy import (
    POLICY_SCHEMA_VERSION,
    GenerationPolicy,
    PolicyError,
    PolicyRegistry,
    UnknownPolicy,
    freeze,
    override_summary,
    plain,
    resolve,
)
from factory.generation.remote_contract import RedactedUrl, Secret

#: An OPAQUE, provider-namespaced mapping. Nothing in this lane reads a
#: key inside it, and this fixture is deliberately meaningless.
PARAMS = {
    "opaque_a": 42,
    "opaque_b": "left",
    "nested": {"opaque_c": [1, 2, 3], "opaque_d": True},
}


def make_policy(**overrides) -> GenerationPolicy:
    kwargs = dict(policy_id="full-figure", version="1.0.0",
                  provider="fixture", parameters=PARAMS,
                  description="opaque test policy")
    kwargs.update(overrides)
    return GenerationPolicy(**kwargs)


# ---------------------------------------------------------------------
# Digesting something you cannot interpret
# ---------------------------------------------------------------------


def test_a_policy_digests_without_any_field_being_understood():
    policy = make_policy()
    assert len(policy.digest()) == 64
    assert policy.digest_body()["parameters"] == PARAMS
    assert policy.digest_body()["policy_schema_version"] == \
        POLICY_SCHEMA_VERSION


def test_the_digest_recipe_is_public():
    """A digest whose recipe is private is a digest nobody can check."""
    policy = make_policy()
    from factory.rc1.contracts import digest

    assert policy.digest() == digest(policy.digest_body())
    assert json.loads(policy.canonical_json()) == \
        json.loads(json.dumps(policy.digest_body()))


def test_the_digest_ignores_dict_insertion_order():
    reordered = {"nested": {"opaque_d": True, "opaque_c": [1, 2, 3]},
                 "opaque_b": "left", "opaque_a": 42}
    assert make_policy(parameters=reordered).digest() == \
        make_policy().digest()


def test_a_changed_value_changes_the_digest():
    other = dict(PARAMS, opaque_a=43)
    assert make_policy(parameters=other).digest() != make_policy().digest()


def test_the_digest_is_stable_across_processes():
    """Hash randomisation is the real risk here, so the subprocesses run
    under two different PYTHONHASHSEEDs."""
    import os

    script = (
        "import json,sys;"
        "sys.path.insert(0, sys.argv[1]);"
        "from factory.generation.policy import GenerationPolicy;"
        "p=GenerationPolicy(policy_id='full-figure', version='1.0.0',"
        " provider='fixture', parameters=json.loads(sys.argv[2]));"
        "print(p.digest())"
    )
    repo_root = str(__import__("pathlib").Path(__file__).resolve().parents[3])
    digests = []
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.run(
            [sys.executable, "-c", script, repo_root, json.dumps(PARAMS)],
            capture_output=True, text=True, env=env, cwd=repo_root,
            check=True)
        digests.append(out.stdout.strip())
    assert len(set(digests)) == 1
    assert digests[0] == make_policy().digest()


# ---------------------------------------------------------------------
# Overrides
# ---------------------------------------------------------------------


def test_an_override_changes_the_digest():
    stock = make_policy()
    overridden = stock.with_overrides({"opaque_a": 99}, source="campaign")
    assert overridden.digest() != stock.digest()
    assert overridden.parameters["opaque_a"] == 99
    assert stock.parameters["opaque_a"] == 42          # never mutated


def test_a_no_op_override_still_changes_the_digest():
    """"We never touched it" and "we checked and pinned it" are
    different sentences about how a candidate came to exist."""
    stock = make_policy()
    pinned = stock.with_overrides({"opaque_a": 42}, source="gary")
    assert plain(pinned.parameters) == plain(stock.parameters)
    assert pinned.digest() != stock.digest()
    assert [o.kind for o in pinned.overrides] == ["unchanged"]


def test_an_overridden_policy_cannot_be_mistaken_for_a_stock_one():
    """The trap a digest over effective parameters alone would fall into:
    a stock policy whose values happen to match."""
    stock = make_policy()
    overridden = stock.with_overrides({"opaque_a": 99}, source="campaign")
    look_alike = make_policy(parameters=dict(PARAMS, opaque_a=99))
    assert plain(overridden.parameters) == plain(look_alike.parameters)
    assert overridden.digest() != look_alike.digest()
    assert overridden.is_stock is False
    assert look_alike.is_stock is True


def test_overrides_are_recorded_with_their_source_and_their_kind():
    policy = make_policy().with_overrides(
        {"opaque_a": 99, "opaque_new": "x", "nested": {"opaque_d": True}},
        source="campaign-file")
    kinds = {".".join(o.path): o.kind for o in policy.overrides}
    assert kinds == {"opaque_a": "changed", "opaque_new": "added",
                     "nested.opaque_d": "unchanged"}
    assert all(o.source == "campaign-file" for o in policy.overrides)
    lines = override_summary(policy)
    assert any("42 -> 99" in line for line in lines)
    assert any("added" in line for line in lines)
    assert any("pinned at" in line for line in lines)


def test_a_list_is_replaced_wholesale_never_merged_element_wise():
    """A list in a generation payload is ordered and positional. Merging
    one element-wise would invent a request nobody wrote."""
    policy = make_policy().with_overrides(
        {"nested": {"opaque_c": [9]}}, source="t")
    assert plain(policy.parameters["nested"]["opaque_c"]) == [9]


def test_the_original_stock_digest_survives_chained_overrides():
    stock = make_policy()
    once = stock.with_overrides({"opaque_a": 1}, source="a")
    twice = once.with_overrides({"opaque_b": "right"}, source="b")
    assert twice.base_policy_digest == stock.digest()
    assert len(twice.overrides) == 2


def test_an_override_must_name_its_source():
    with pytest.raises(PolicyError, match="name its source"):
        make_policy().with_overrides({"opaque_a": 1}, source="")


def test_an_empty_override_is_a_no_op_and_keeps_the_policy_stock():
    stock = make_policy()
    assert stock.with_overrides({}, source="t") is stock


# ---------------------------------------------------------------------
# What may not enter a policy
# ---------------------------------------------------------------------


def test_a_secret_may_never_enter_a_policy():
    with pytest.raises(PolicyError, match="may never enter a policy"):
        make_policy(parameters={"api_key": Secret("sk-live-abc")})


def test_a_signed_url_may_never_enter_a_policy():
    with pytest.raises(PolicyError, match="may never enter a policy"):
        make_policy(parameters={"asset": RedactedUrl("https://x/y?sig=1")})


def test_a_non_json_native_value_is_refused_with_its_path():
    with pytest.raises(PolicyError, match=r"nested\.blob"):
        make_policy(parameters={"nested": {"blob": b"\x00"}})


def test_a_frozen_policy_cannot_be_edited_through_the_dict_it_came_from():
    source = {"opaque_a": 1}
    policy = make_policy(parameters=source)
    before = policy.digest()
    source["opaque_a"] = 2
    assert policy.digest() == before
    with pytest.raises(TypeError):
        policy.parameters["opaque_a"] = 3


def test_freeze_and_plain_round_trip():
    assert plain(freeze(PARAMS)) == PARAMS


# ---------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------


def test_a_provider_registers_and_neutral_code_looks_up():
    registry = PolicyRegistry()
    registry.register(make_policy())
    found = registry.get("full-figure")
    assert found.digest() == make_policy().digest()
    assert registry.known() == (("full-figure", "1.0.0"),)
    assert registry.digests() == {
        "full-figure@1.0.0": make_policy().digest()}


def test_registering_an_overridden_policy_is_refused():
    """An override must always be visible as a deviation from something
    named."""
    registry = PolicyRegistry()
    with pytest.raises(PolicyError, match="only a stock policy"):
        registry.register(make_policy().with_overrides({"opaque_a": 1},
                                                       source="t"))


def test_a_version_that_changed_its_values_is_a_new_version():
    registry = PolicyRegistry()
    registry.register(make_policy())
    registry.register(make_policy())                    # identical: fine
    with pytest.raises(PolicyError, match="already registered"):
        registry.register(make_policy(parameters={"opaque_a": 0}))


def test_lookup_never_picks_a_version_for_the_caller():
    """Picking "the latest" is how a run silently changes what it asked
    for."""
    registry = PolicyRegistry()
    registry.register(make_policy(version="1.0.0"))
    registry.register(make_policy(version="1.1.0"))
    with pytest.raises(UnknownPolicy, match="several registered versions"):
        registry.get("full-figure")
    assert registry.get("full-figure", "1.1.0").version == "1.1.0"


def test_an_unknown_policy_says_what_it_does_know():
    registry = PolicyRegistry()
    registry.register(make_policy())
    with pytest.raises(UnknownPolicy, match="full-figure@1.0.0"):
        registry.get("head-only")


def test_resolve_applies_overrides_to_a_registered_policy():
    registry = PolicyRegistry()
    registry.register(make_policy())
    policy = resolve("full-figure", "1.0.0", overrides={"opaque_a": 7},
                     source="campaign", registry=registry)
    assert policy.parameters["opaque_a"] == 7
    assert registry.get("full-figure", "1.0.0").parameters["opaque_a"] == 42


def test_the_provenance_block_matches_the_provenance_schema(repo_root):
    import jsonschema

    schema = json.loads(
        (repo_root / "schema"
         / "generation-provenance-0.1.0.schema.json").read_text(
            encoding="utf-8"))
    block = make_policy().provenance_policy(
        request_fingerprint="a" * 64, payload_digest="b" * 64,
        seed=7, subject="beeruz", mode="multi-view")
    jsonschema.Draft202012Validator(
        schema["properties"]["policy"]).validate(block)


def test_a_policy_id_must_match_the_slot_rule():
    with pytest.raises(PolicyError, match="policy.policy_id"):
        make_policy(policy_id="Full Figure")
