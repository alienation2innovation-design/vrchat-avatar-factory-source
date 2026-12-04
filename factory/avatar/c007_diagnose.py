"""Diagnostic gate evaluation for the c007 host plan (rev 5 section 1, D3).

The host plan stops at the first red -- correctly: a later green must never be read as readiness. But a stop
hides the values of every gate behind it, and after M2 the value of X2 was unknown because G2 was red first.

`run_gates` evaluates EVERY block, in the frozen order, whatever an earlier block returned, and reports the value
of each. It does not change any verdict:

    * `verdict` is "STOPPED_AT_<first red>" or "ALL_GREEN";
    * `launch_permitted` is True only when every block ran and none failed;
    * a block that raises is recorded as ERROR with the exception text -- never as PASS, never skipped silently;
    * a block that needs an earlier block's output but cannot get it is declared `DIAGNOSTIC_SUBSTITUTE` with
      the substitution named, and its status can never be PASS.
"""
from __future__ import annotations

from typing import Callable, Iterable

PASS, FAIL, ERROR, SUBSTITUTE = "PASS", "FAIL", "ERROR", "DIAGNOSTIC_SUBSTITUTE"


def run_gates(order: Iterable[str], blocks: dict[str, Callable[[dict], dict]]) -> dict:
    """`blocks[name](table_so_far) -> {"measurements": ..., "problems": [...], "substitute": optional str}`."""
    names = list(order)
    missing = [n for n in names if n not in blocks]
    if missing:
        raise ValueError(f"no evaluator for gate(s): {missing}")
    table: dict = {"order": names}
    for name in names:
        try:
            row = dict(blocks[name](table))
        except Exception as exc:                       # a crash is a result, not a skip
            table[name] = {"status": ERROR, "measurements": None, "problems": [f"{type(exc).__name__}: {exc}"]}
            continue
        problems = list(row.get("problems") or [])
        status = FAIL if problems else PASS
        if row.get("substitute"):
            status = FAIL if problems else SUBSTITUTE      # a substituted input can fail, never pass
        table[name] = {"status": status, "measurements": row.get("measurements"), "problems": problems,
                       **({"substitute": row["substitute"]} if row.get("substitute") else {})}
    first_red = next((n for n in names if table[n]["status"] in (FAIL, ERROR)), None)
    table["first_red"] = first_red
    table["verdict"] = f"STOPPED_AT_{first_red}" if first_red else (
        "ALL_GREEN" if all(table[n]["status"] == PASS for n in names) else "NOT_ALL_GREEN_SUBSTITUTED")
    table["launch_permitted"] = table["verdict"] == "ALL_GREEN"
    table["diagnostic"] = True
    return table
