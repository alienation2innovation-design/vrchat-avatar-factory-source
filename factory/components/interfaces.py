"""Interfaces between components: bidirectional, owned, foundation-bound.

A seam one plan declares and its neighbour does not is how a failed
join gets hidden: each side believes the other owns the loop. So every
interface must be (a) defined by the foundation, (b) claimed by BOTH
components it lies between, (c) owned by exactly one of them, and (d)
protected by the other. `interface_mismatches` reports every violation
at once; `topological_order` and `interface_pairs` are the two
derivations the CLI sequences work with.
"""
from __future__ import annotations

from typing import Mapping


def interface_pairs(foundation) -> tuple[tuple[str, tuple[str, str]], ...]:
    """(interface_id, (component_a, component_b)) from the foundation."""
    return tuple((iid, (row["between"][0], row["between"][1]))
                 for iid, row in foundation.interfaces.items())


def topological_order(foundation) -> tuple[str, ...]:
    """Kahn's algorithm over the foundation's dependency map, breaking
    ties by the catalog's approved order so the result is stable."""
    from factory.components.catalog import COMPONENT_IDS
    deps = {cid: tuple(foundation.dependencies.get(cid, ()))
            for cid in foundation.components}
    order: list[str] = []
    placed: set[str] = set()
    rank = {cid: i for i, cid in enumerate(COMPONENT_IDS)}
    remaining = sorted(deps, key=lambda c: rank.get(c, 10_000))
    while remaining:
        progressed = False
        for cid in list(remaining):
            if set(deps[cid]) <= placed:
                order.append(cid)
                placed.add(cid)
                remaining.remove(cid)
                progressed = True
                break
        if not progressed:
            raise ValueError(
                f"the dependency map has a cycle among {sorted(remaining)}")
    return tuple(order)


def interface_mismatches(plans: Mapping) -> tuple[str, ...]:
    """Every one-sided, unknown, unowned or unprotected interface."""
    problems: list[str] = []
    foundation = None
    for plan in plans.values():
        foundation = plan.foundation or foundation
    if foundation is None:
        return tuple()
    defined = foundation.interfaces
    claimed: dict[str, set[str]] = {}
    for cid, plan in plans.items():
        for iid in plan.interface_ids:
            if iid not in defined:
                problems.append(
                    f"{cid} claims interface {iid!r}, which the foundation "
                    f"does not define")
                continue
            if cid not in defined[iid]["between"]:
                problems.append(
                    f"{cid} claims interface {iid!r}, which lies between "
                    f"{defined[iid]['between']}")
            claimed.setdefault(iid, set()).add(cid)
    for iid, row in defined.items():
        a, b = row["between"]
        sides = claimed.get(iid, set())
        for cid in (a, b):
            if cid not in sides:
                problems.append(
                    f"interface {iid!r} lies between {a} and {b} but "
                    f"{cid} does not claim it (one-sided)")
        owner = row.get("owner")
        if owner not in (a, b):
            problems.append(
                f"interface {iid!r} owner {owner!r} is not one of its sides")
        other = b if owner == a else a
        plan = plans.get(other)
        if plan is not None and owner not in plan.protected_neighbors:
            problems.append(
                f"interface {iid!r}: {other} does not protect its owner "
                f"{owner}")
    return tuple(problems)
