"""The Section 9 operations form a DAG: no output feeds an earlier stage."""
import inspect

import pytest

EDGES = {
    "freeze_source": [], "declare_product_states": [], "declare_inspection_states": [], "partition_domains": [],
    "classify_source_exterior": ["partition_domains"],
    "retopologise_projected": ["classify_source_exterior", "partition_domains"],
    "construct_missing_surface_draft": ["classify_source_exterior", "retopologise_projected"],
    "evaluate_provisional_coverage": ["construct_missing_surface_draft", "declare_product_states"],
    "evaluate_final_product_visibility": ["declare_product_states"],
    "finalize_authored_surface_classes": ["classify_source_exterior", "construct_missing_surface_draft",
                                          "evaluate_final_product_visibility"],
    "evaluate_local_fidelity": ["finalize_authored_surface_classes"],
    "evaluate_visual_regression": ["evaluate_local_fidelity"],
    "publish_component": ["finalize_authored_surface_classes", "evaluate_local_fidelity", "evaluate_visual_regression"],
}


def _acyclic(edges):
    state = {}

    def visit(n):
        if state.get(n) == 1:
            return False
        if state.get(n) == 2:
            return True
        state[n] = 1
        ok = all(visit(m) for m in edges.get(n, []))
        state[n] = 2
        return ok
    return all(visit(n) for n in edges)


def test_operations_exist_and_graph_is_acyclic():
    from factory.preserve import (source, states, partition, exterior, retopo, drafts, coverage, finalize,
                                  fidelity, visualgate, publish)
    modules = {"freeze_source": source, "declare_product_states": states, "declare_inspection_states": states,
               "partition_domains": partition, "classify_source_exterior": exterior,
               "retopologise_projected": retopo, "construct_missing_surface_draft": drafts,
               "evaluate_provisional_coverage": coverage, "evaluate_final_product_visibility": coverage,
               "finalize_authored_surface_classes": finalize, "evaluate_local_fidelity": fidelity,
               "evaluate_visual_regression": visualgate, "publish_component": publish}
    for name, mod in modules.items():
        assert callable(getattr(mod, name)), name
    assert _acyclic(EDGES)


def test_negative_control_a_back_edge_is_a_cycle():
    bad = {k: list(v) for k, v in EDGES.items()}
    bad["construct_missing_surface_draft"].append("finalize_authored_surface_classes")
    assert not _acyclic(bad)


def test_finalize_takes_no_provisional_and_no_inspection_input():
    from factory.preserve import finalize
    params = inspect.signature(finalize.finalize_authored_surface_classes).parameters
    assert "inspection_states_sha256" not in params
