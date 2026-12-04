"""The sweep's whole claim is attribution. This is where it is checked.

A sweep row means something only because exactly one thing moved
between it and the row it is compared against. That is a property of a
table of constants, so it is tested here with no GPU, no checkpoint and
no candidate on disk — and it is tested BEFORE any GPU time is spent,
because a confounded row costs two minutes of card to discover at run
time and nothing at all to discover here.
"""

from __future__ import annotations

import pytest

from factory.generation import meshsweep as MS


def test_every_row_moves_exactly_one_variable():
    report = MS.check_one_variable_per_row()
    for row in MS.ROWS:
        assert row["id"] in report


def test_the_control_is_the_baseline_in_every_respect():
    control = MS.rows_by_id()["N3-M0"]
    assert control["params"] == {}
    assert MS.resolved_params(control) == MS.BASELINE_PARAMS
    assert control["seed"] == MS.BASELINE_SEED
    assert control["conditioning"] == MS.MV_RECIPE_ID
    assert control["compare_to"] is None


def test_a_confounded_row_is_refused_with_every_reason_at_once():
    """Two variables moving at once must be caught, not averaged over."""
    bad = []
    for row in MS.ROWS:
        row = dict(row)
        if row["id"] == "N3-M1":
            row["seed"] = row["seed"] + 1        # octree AND seed
        if row["id"] == "N3-M2":
            row["conditioning"] = MS.SV_RECIPE_ID  # octree AND views
        bad.append(row)
    with pytest.raises(MS.MeshSweepError) as caught:
        MS.check_one_variable_per_row(tuple(bad))
    message = str(caught.value)
    assert "N3-M1" in message and "N3-M2" in message


def test_the_replicate_rows_are_unbound_until_evidence_binds_them():
    """Rows 8-9 replicate "the most solid row so far", which is not
    knowable before rows 1-7 are measured. An unbound row must refuse to
    produce parameters rather than quietly inherit the baseline."""
    for row_id in MS.REPLICATE_ROW_IDS:
        row = MS.rows_by_id()[row_id]
        assert row["conditioning"] is None
        assert row["params"] is None
        with pytest.raises(MS.MeshSweepError):
            MS.resolved_params(row)


def test_binding_a_replicate_copies_the_row_and_records_why():
    bound = MS.bind_replicate_rows(
        MS.ROWS, replicates="N3-S0", why="it measured the most solid")
    table = MS.rows_by_id(bound)
    source = table["N3-S0"]
    for row_id in MS.REPLICATE_ROW_IDS:
        row = table[row_id]
        assert row["conditioning"] == source["conditioning"]
        assert MS.resolved_params(row) == MS.resolved_params(source)
        assert row["replicates"] == "N3-S0"
        assert row["replicates_why"]
        assert row["seed"] != source["seed"], "a replicate moves the seed"
    MS.check_one_variable_per_row(bound)


def test_binding_to_an_unbound_row_is_refused():
    with pytest.raises(MS.MeshSweepError):
        MS.bind_replicate_rows(MS.ROWS, replicates="N3-R1", why="no")
    with pytest.raises(MS.MeshSweepError):
        MS.bind_replicate_rows(MS.ROWS, replicates="nope", why="no")


def test_the_two_seed_replicates_use_different_neighbouring_seeds():
    seeds = [MS.rows_by_id()[r]["seed"] for r in MS.REPLICATE_ROW_IDS]
    assert len(set(seeds)) == len(seeds)
    assert MS.BASELINE_SEED not in seeds


def test_the_ordering_constraint_puts_the_two_controls_first():
    """Visible progress is an ordering constraint, not a hope: the
    control proves the baseline and the single-view row is the one most
    likely to answer the wave's question, so both precede the rest."""
    flattened = [row for stage in MS.GENERATION_ORDER for row in stage]
    assert flattened[0] == "N3-M0"
    assert flattened[1] == "N3-S0"
    assert sorted(flattened) == sorted(row["id"] for row in MS.ROWS)
    assert MS.GENERATION_ORDER[-1] == MS.REPLICATE_ROW_IDS


def test_the_baseline_is_the_champions_generator_setting_set():
    assert MS.BASELINE_PARAMS == {
        "steps": 50,
        "guidance_scale": 5.0,
        "octree_resolution": 380,
        "num_chunks": 20000,
        "mc_algo": "mc",
    }
    assert MS.BASELINE_SEED == 20260829


def test_every_row_names_what_it_isolates():
    for row in MS.ROWS:
        assert row["moves"], row["id"]
        assert row["isolates"], row["id"]
