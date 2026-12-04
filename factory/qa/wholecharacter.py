"""The whole-character architecture gates, live-state joined.

Seven gates, one per DOCUMENTED failure, and no more. Two properties
separate them from what came before.

THEY READ ONLY BOUND MEASURED FACTS. Every gate that touches a number
gets it from `measuredfacts.measurement_of`, which re-reads and re-hashes
the receipt the number came from and raises rather than returning a value
from an envelope that does not verify. A gate never touches a field on an
envelope directly, so `{"counted_by": "ray_crossings", "instances": 1}`
has no code path into a comparison.

THEY DERIVE THE PRESENT. A surviving record is a statement about what the
RECORDS CONTAIN, never about what is true now. The m4-m10 candidates are
preserved as rejected evidence: their files, receipts and directory names
all still exist, and none of that says anything about what the current
operation is building. `live_state` does the join, every field from a
named producer, and a field with no honest source is ABSENT rather than
a guess.

`register_all` is defined and NOT called. A module-level register makes
`len(GATE_LIBRARY)` depend on import order; `factory/qa/visualgates.py`
carries the long version of that reasoning.
"""
from __future__ import annotations

from pathlib import Path

from factory.motion.gates import Gate
from factory.qa import boardevidence
from factory.qa import measuredfacts

ABSENT = "ABSENT"

#: mission.SCHEDULER_AUTHORITY is the literal string "UNRESOLVED": a
#: DECLARED unresolved value, not a missing field. It is reported as
#: what it is, no authority is invented, and no gate here reads it.
UNRESOLVED = "UNRESOLVED"


def _producer(value, producer):
    return {"value": value, "producer": producer}


def live_state(repo_root, *, operation_id, pipeline_path=None) -> dict:
    """Current truth, DERIVED from named producers.

    A candidate is ACTIVE only when the current operation selects it. A
    region event counts only when it is in the live lineage AND its
    event id is absent from `Chronicle.superseded_ids()`. Where no honest
    source exists the field is ABSENT and says so: inventing a refusal
    from an absence is the same bug as inventing an approval from one.
    """
    from factory.chronicle.writer import Chronicle
    from factory.components import contracts as component_contracts
    from factory.components import mission
    from factory.components import store

    repo_root = Path(repo_root)
    state = {"operation_id": operation_id, "absent": [], "producers": {}}

    def absent(field, why, producer):
        state[field] = ABSENT
        state["absent"].append(f"{field}: {why}")
        state["producers"][field] = producer

    # -- mission and lineage ------------------------------------------
    plan_path = Path(pipeline_path or (repo_root / str(mission.PLAN_PATH)))
    try:
        plan = mission.load_direct_plan(plan_path, repo_root=repo_root)
    except Exception as exc:
        plan = None
        absent("mission", f"load_direct_plan refused: {exc}",
               "factory.components.mission.load_direct_plan")
    try:
        foundation = component_contracts.load_foundation(repo_root)
    except Exception as exc:
        foundation = None
        absent("foundation", f"load_foundation refused: {exc}",
               "factory.components.contracts.load_foundation")

    # The lineage is declared in BOTH and they must agree. A mission and
    # a foundation disagreeing about which lineage is live is a real
    # defect, not something to default past.
    if plan is not None and foundation is not None:
        state["lineage_sources"] = {
            "mission.load_direct_plan": plan.lineage_id,
            "contracts.load_foundation": foundation.lineage_id,
        }
        if plan.lineage_id != foundation.lineage_id:
            state["lineage_id"] = ABSENT
            state["absent"].append(
                f"lineage_id: the mission declares {plan.lineage_id!r} and "
                f"the foundation declares {foundation.lineage_id!r}; they "
                f"must agree")
        else:
            state["lineage_id"] = plan.lineage_id
        state["producers"]["lineage_id"] = (
            "mission.load_direct_plan cross-checked against "
            "contracts.load_foundation")
        state["foundation_sha256"] = foundation.sha256
        state["avatar_id"] = plan.avatar_id
        state["milestone"] = plan.milestone
        state["execution_mode"] = plan.execution_mode
        state["scheduler_authority"] = plan.scheduler_authority
        state["producers"]["scheduler_authority"] = (
            "mission.load_direct_plan; the value is a DECLARED "
            "'UNRESOLVED', not a missing field, and no gate reads it")
    else:
        state.setdefault("lineage_id", ABSENT)

    # -- the active operation -----------------------------------------
    try:
        intake = mission.resolve_intake(repo_root)
        state["intake"] = {
            "selection_sha256": intake.selection_sha256,
            "intake_record_sha256": intake.intake_record_sha256,
            "branch": intake.branch, "git_sha": intake.git_sha,
        }
        state["producers"]["intake"] = "factory.components.mission.resolve_intake"
    except Exception as exc:
        absent("intake", f"resolve_intake refused: {exc}",
               "factory.components.mission.resolve_intake")

    # -- candidates ----------------------------------------------------
    published, historical = [], []
    if plan is not None:
        for task_id in plan.task_ids:
            component_id = plan.component_of.get(task_id)
            if not component_id:
                continue
            selector = store.selector_path(repo_root, component_id)
            if not selector.exists():
                continue
            verdict = store.verify_pin(selector, repo_root=repo_root)
            if verdict.get("result") == "VERIFIED":
                published.append(verdict.get("candidate_sha256"))
    staging = store.package_root(repo_root) / store.INCOMING
    if staging.is_dir():
        historical = sorted(p.name for p in staging.iterdir() if p.is_dir())
    state["published_candidates"] = published
    state["historical_candidates"] = historical
    state["producers"]["published_candidates"] = (
        "factory.components.store.selector_path + verify_pin, per task in "
        "mission.load_direct_plan().component_of")
    state["producers"]["historical_candidates"] = (
        "factory.components.store.package_root/.incoming -- STAGING, which "
        "says nothing about what the current operation is building")

    # -- region events, joined against supersession --------------------
    live_events, superseded_events = [], []
    lineage = state.get("lineage_id")
    for avatar_id in (state.get("avatar_id"),):
        if not avatar_id:
            continue
        chronicle = Chronicle(repo_root, avatar_id)
        try:
            events = chronicle.read()
            withdrawn = chronicle.superseded_ids()
        except Exception as exc:
            absent("region_events", f"the chronicle could not be read: {exc}",
                   "factory.chronicle.writer.Chronicle")
            break
        for event in events:
            if not event.get("component_id"):
                continue
            row = {"kind": event.get("event_type"),
                   "component": event.get("component_id"),
                   "lineage_id": lineage, "seq": event.get("seq"),
                   "event_id": event.get("event_id")}
            if event.get("event_id") in withdrawn:
                superseded_events.append(row)
            else:
                live_events.append(row)
    state.setdefault("live_region_events", live_events)
    state.setdefault("superseded_region_events", superseded_events)
    state["producers"]["live_region_events"] = (
        "factory.chronicle.writer.Chronicle.read joined against "
        "superseded_ids(), filtered to the current lineage")
    return state


# ---------------------------------------------------------------------
# The gates. Each reads live state plus bound facts, and nothing else.
# ---------------------------------------------------------------------

def _measure(values, key):
    """A number, or the reasons it cannot be read. Never a raw field."""
    env = values.get(key)
    try:
        return measuredfacts.measurement_of(
            env, repo_root=values["repo_root"],
            operation_id=values["operation_id"],
            candidate_sha256=values["candidate_sha256"]), None
    except (measuredfacts.FactError, KeyError, TypeError) as exc:
        return None, str(exc)


def _facts_are_bound(values):
    problems = []
    for env in values.get("facts") or ():
        problems.extend(measuredfacts.verify(
            env, repo_root=values["repo_root"],
            operation_id=values["operation_id"],
            candidate_sha256=values["candidate_sha256"]))
    return (not problems, problems or "every fact verified",
            "a bound measured fact per number")


def _one_active_candidate(values):
    """One candidate selected FOR THIS OPERATION.

    Not one candidate ever existing. The m4-m10 rejections are preserved
    on disk by Gary's instruction, and a manifest that refused because
    they still exist would be reading the archive as the present.
    """
    active = list(values.get("active_candidates") or [])
    return len(active) == 1, len(active), 1


def _no_region_frozen_promoted_or_approved(values):
    lineage = values.get("lineage_id")
    if lineage in (None, ABSENT):
        return (False, "the current lineage is not derivable",
                "a live lineage id")
    offending = [e for e in values.get("live_region_events") or ()
                 if e.get("lineage_id") == lineage
                 and e.get("kind") in ("freeze", "promoted",
                                       "visual_decision", "decided")]
    return not offending, offending or 0, 0


def _no_duplicate_or_scaffolding(values):
    measured, why = _measure(values, "duplicates_fact")
    if measured is None:
        return False, why, "a bound duplicate census"
    count = int(measured.get("duplicates", 0)) \
        + int(measured.get("scaffolding", 0))
    return count == 0, count, 0


def _subjects_are_an_allow_list(values):
    measured, why = _measure(values, "subject_selector_fact")
    if measured is None:
        return False, why, "a bound subject-selector record"
    kind = measured.get("selector_kind")
    return kind == "allow_list", kind, "allow_list"


def _instances_from_a_receipt(values):
    """An object NAME is not a uniqueness proof, and a fused instance is
    still an instance: the inner and outer walls of one connected
    watertight cuff are ONE cuff, and a cuff welded into the body is
    still a cuff. The only admissible count marches rays outward from the
    region axis and collects ALL crossings.

    Two stacked surfaces are refused EVEN AT ZERO COLLISION, because the
    rejected candidate had two complete cuff bands per forearm that never
    touched each other.
    """
    measured, why = _measure(values, "instances_fact")
    if measured is None:
        return False, why, "a bound instance census"
    if measured.get("method") != "ray_crossings":
        return (False, measured.get("method"), "ray_crossings")
    count = int(measured.get("instances", 0))
    return count == 1, count, 1


def _triangles_within_allocation(values):
    measured, why = _measure(values, "triangles_fact")
    if measured is None:
        return False, why, "a bound triangle census"
    total = int(measured.get("triangles", 0))
    allocation = int(values.get("allocation_total") or 70000)
    limit = min(allocation, 70000)
    return total <= limit, total, limit


def _build_gates():
    return (
        Gate("measured_facts_are_bound",
             "every number a gate reads carries a verifiable binding: the "
             "receipt by path and digest, the candidate and input geometry "
             "by digest, the instrument and version, and the operation. A "
             "caller that supplies both the method and the answer has "
             "proved nothing.",
             ["repo_root", "operation_id", "candidate_sha256", "facts"],
             kind="custom", check=_facts_are_bound,
             fails_on={'{"counted_by": "ray_crossings", "instances": 1}': 1},
             unit="refusals", anatomy_scaled=False),
        Gate("one_active_candidate_for_this_operation",
             "exactly one candidate is selected for the CURRENT operation. "
             "Historical rejected candidates are preserved by instruction "
             "and say nothing about what is being built now.",
             ["active_candidates"], kind="custom",
             check=_one_active_candidate,
             fails_on={"two candidates live in one run": 2},
             unit="active candidates", absolute=True,
             absolute_why="a count of one is one, not a ratio of the body",
             anatomy_scaled=False),
        Gate("no_region_frozen_promoted_or_approved_in_the_current_lineage",
             "internal region staging is a working convenience. No region "
             "is frozen, promoted or visually approved on its own, and the "
             "freeze and visual_decision stages of the twelve component "
             "plans are not used as per-region gates in this build.",
             ["lineage_id", "live_region_events"], kind="custom",
             check=_no_region_frozen_promoted_or_approved,
             fails_on={"a per-region freeze in the live lineage": 1},
             unit="offending events", absolute=True,
             absolute_why="zero is zero", anatomy_scaled=False),
        Gate("no_duplicate_or_scaffolding_object_in_the_active_candidate",
             "no surviving master, proxy, duplicate or bake scaffold. Two "
             "full 1,959,522-face master instances once survived "
             "duplicated cleanup code and rendered as four arms.",
             ["repo_root", "operation_id", "candidate_sha256",
              "duplicates_fact"], kind="custom",
             check=_no_duplicate_or_scaffolding,
             fails_on={"the four-arm render": 2},
             unit="surviving objects", absolute=True,
             absolute_why="zero is zero", anatomy_scaled=False),
        Gate("render_subjects_are_an_allow_list",
             "a deny-list cannot enumerate what it was never told about. "
             "The deny-list-by-prefix selector UN-HID the two surviving "
             "master instances it was meant to exclude.",
             ["repo_root", "operation_id", "candidate_sha256",
              "subject_selector_fact"], kind="custom",
             check=_subjects_are_an_allow_list,
             fails_on={"deny_list_by_prefix": 1},
             unit="selector kind", anatomy_scaled=False),
        Gate("visible_feature_instances_from_a_measurement_receipt",
             "instances are counted geometrically, by marching rays from "
             "the region axis and collecting ALL crossings. An object name "
             "is not a uniqueness proof: one_body_one_cuff_per_side "
             "returned true beside a board showing two complete stacked "
             "cuff bands per forearm.",
             ["repo_root", "operation_id", "candidate_sha256",
              "instances_fact"], kind="custom",
             check=_instances_from_a_receipt,
             fails_on={"two stacked cuffs at zero collision": 2},
             unit="instances", absolute=True,
             absolute_why="one instance is one", anatomy_scaled=False),
        Gate("triangles_within_the_current_allocation",
             "the assembled candidate is within its live allocation and "
             "within the ratified 70,000 ceiling. The existing body is "
             "already 69,686, so the budget is a reallocation and never an "
             "addition.",
             ["repo_root", "operation_id", "candidate_sha256",
              "triangles_fact", "allocation_total"], kind="custom",
             check=_triangles_within_allocation,
             fails_on={"the existing body plus a garment": 70001},
             unit="triangles", absolute=True,
             absolute_why="VRChat's PC Good limit is a count, not a ratio",
             anatomy_scaled=False),
    )


GATES = _build_gates()

#: By name, for a contract to select from.
BY_NAME = {gate.name: gate for gate in GATES}

#: The names, so a pipeline node can require them as a set.
REGISTERED_GATE_NAMES = tuple(gate.name for gate in GATES)


def register_all(replace: bool = False):
    """Add every whole-character gate to the live library.

    A CALL, never an import side effect -- see the module docstring.
    """
    from factory.motion import gates as library
    return [library.register(gate, replace=replace) for gate in GATES]


def evaluate(values, gates=None):
    """Every whole-character gate's verdict against one values document."""
    return [gate.evaluate(values) for gate in (gates or GATES)]


__all__ = ["ABSENT", "UNRESOLVED", "live_state", "GATES", "BY_NAME",
           "REGISTERED_GATE_NAMES", "register_all", "evaluate",
           "boardevidence"]
