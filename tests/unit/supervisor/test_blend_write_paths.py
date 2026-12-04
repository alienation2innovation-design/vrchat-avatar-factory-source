"""No Blender write path may exist that nobody has accounted for.

THE RULE THIS ENFORCES, in Gary's words: *every Blender-mutating
entrypoint must obtain the same capacity-1 writer lease, or fail
closed.* And the corollary that makes it stick: **any future write path
that bypasses the sanctioned mechanism fails CI.**

The mechanism is a ratchet with two halves.

  1. Every tracked module that calls `save_as_mainfile(` must either go
     through `factory.supervisor.blendwriter` / take the lease, OR carry
     an entry in `contracts/pipeline/blend-write-paths.json` saying what
     it is and why it does not need one.
  2. A module in NEITHER category fails this test. That is the half
     that catches the future: a new writer added next month is
     unclassified by construction, so it cannot merge quietly.

WHY A CONTRACT FILE AND NOT A LIST IN THIS TEST. `autonomy_report()`
has to read the same classifications to decide whether unattended
Blender is trustworthy yet. Two copies of that list would drift, and
the thing they would drift about is whether a robot may run Blender
unsupervised. `contracts/rigging/zyvrax-limb-weights.json` is the
cautionary example here: a contract declaring three gates that no code
parses, hand-transcribed into Python and left to rot.

CLASSIFICATIONS ARE NOT ALL EQUAL. `SANCTIONED_WRITER_NEEDS_LEASE` is
an open debt -- the module is a real production stage and must be
converted. The other four are terminal answers. `UNSAFE_HIDDEN_WRITER`
is the loudest: it blocks unattended autonomy on its own.
"""
from __future__ import annotations

import json
import pathlib
import re

import pytest

from factory.supervisor import lease as L
from factory.supervisor.blendwriter import SANCTIONED_NAMES

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
CONTRACT = REPO_ROOT / "contracts" / "pipeline" / "blend-write-paths.json"

CLASSIFICATIONS = (
    "SANCTIONED_WRITER_NEEDS_LEASE",
    "ALREADY_INDIRECTLY_PROTECTED",
    "TEST_OR_FIXTURE",
    "LEGACY_OR_DEAD",
    "UNSAFE_HIDDEN_WRITER",
)

#: The only classification that still owes work. Everything else is a
#: finished answer.
OPEN_DEBT = ("SANCTIONED_WRITER_NEEDS_LEASE", "UNSAFE_HIDDEN_WRITER")


#: The classification census is a separate lane. Until its contract
#: lands these tests have nothing to check -- but the SAFETY property
#: they exist to protect is NOT skipped with them: `autonomy_report`
#: already counts an unclassified writer as unaccounted, and
#: `test_the_autonomy_report_is_honest_about_the_remaining_gap` fails if
#: unattended Blender is called trustworthy while any remain. A missing
#: contract cannot make the factory look safer than it is.
pytestmark = pytest.mark.skipif(
    not CONTRACT.is_file(),
    reason=(f"{CONTRACT.name} not written yet -- the write-path census "
            f"is still running. Autonomy stays untrusted meanwhile; see "
            f"test_the_autonomy_report_is_honest_about_the_remaining_gap"))


@pytest.fixture(scope="module")
def contract():
    return json.loads(CONTRACT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def entries(contract):
    return {row["path"]: row for row in contract["paths"]}


def _all_blend_writers():
    """Every tracked module that CALLS save_as_mainfile."""
    out = []
    for rel in L._tracked(REPO_ROOT):
        source = (REPO_ROOT / rel).read_text(encoding="utf-8",
                                             errors="replace")
        if L._MUTATES in source:
            out.append(rel)
    return sorted(out)


# ---------------------------------------------------------------------
# 1 - the contract is well formed and matches the code
# ---------------------------------------------------------------------

def test_the_contract_declares_its_schema(contract):
    assert contract["schema"] == "af-blend-write-paths/1"


def test_every_entry_is_classified_and_justified(entries):
    for path, row in entries.items():
        assert row["classification"] in CLASSIFICATIONS, path
        assert row.get("why", "").strip(), f"{path} has no justification"
        assert row.get("evidence", "").strip(), f"{path} cites no evidence"


def test_the_classification_vocabulary_matches_the_contract(contract):
    assert list(CLASSIFICATIONS) == contract["classifications"]


def test_no_entry_names_a_file_that_is_gone(entries):
    """A contract naming deleted modules is a contract nobody has run."""
    missing = [p for p in entries if not (REPO_ROOT / p).is_file()]
    assert missing == [], missing


# ---------------------------------------------------------------------
# 2 - THE RATCHET: nothing may write a blend unaccounted for
# ---------------------------------------------------------------------

def test_every_blend_writer_is_protected_or_classified(entries):
    """The load-bearing test. A new writer is unclassified by
    construction, so it cannot merge quietly."""
    protected = set(_all_blend_writers()) - set(
        L.unleased_blend_writers(REPO_ROOT))
    unaccounted = [rel for rel in _all_blend_writers()
                   if rel not in protected and rel not in entries]
    assert unaccounted == [], {
        "unaccounted_blend_writers": unaccounted,
        "what_to_do": (
            "this module mutates a .blend and neither takes the "
            "capacity-1 lease nor appears in "
            "contracts/pipeline/blend-write-paths.json. Route it through "
            "factory.supervisor.blendwriter.BlendWriter, or classify it "
            "in the contract with a justification and evidence. Adding "
            "it as SANCTIONED_WRITER_NEEDS_LEASE is an admission of "
            "debt, not a resolution."),
    }


def test_a_protected_writer_has_left_the_unleased_list():
    """Consistency: the two views cannot disagree about one module."""
    unleased = set(L.unleased_blend_writers(REPO_ROOT))
    for rel in unleased:
        source = (REPO_ROOT / rel).read_text(encoding="utf-8",
                                             errors="replace")
        for name in SANCTIONED_NAMES:
            assert f"{name}(" not in source, (
                f"{rel} uses {name} but is still counted unleased -- the "
                f"census regex and the sanctioned API have drifted")


def test_the_contract_does_not_list_already_protected_modules(entries):
    """An entry that has since been fixed must be DELETED, or the
    contract becomes a place old excuses go to survive."""
    unleased = set(L.unleased_blend_writers(REPO_ROOT))
    stale = [p for p in entries if p not in unleased]
    assert stale == [], {
        "already_protected_but_still_excused": stale,
        "what_to_do": "delete these lines; they take the lease now",
    }


# ---------------------------------------------------------------------
# 3 - the autonomy verdict is derived, not asserted
# ---------------------------------------------------------------------

def test_open_debt_keeps_unattended_blender_untrusted(entries):
    """`unattended_blender_trustworthy` may only become True when every
    reachable production writer is accounted for AND enforced."""
    report = L.autonomy_report(REPO_ROOT)
    debt = [p for p, row in entries.items()
            if row["classification"] in OPEN_DEBT]
    if debt or report["unleased_count"]:
        assert report["unattended_blender_trustworthy"] is False, (
            "the report claims unattended Blender is trustworthy while "
            f"{len(debt)} classified modules still owe a lease and "
            f"{report['unleased_count']} are unleased")


def test_an_unsafe_hidden_writer_blocks_autonomy_on_its_own(entries):
    unsafe = [p for p, row in entries.items()
              if row["classification"] == "UNSAFE_HIDDEN_WRITER"]
    if unsafe:
        assert L.autonomy_report(REPO_ROOT)[
            "unattended_blender_trustworthy"] is False
        for path in unsafe:
            assert entries[path].get("risk_if_unleased", "").strip(), (
                f"{path} is UNSAFE_HIDDEN_WRITER and does not say what "
                f"breaks if it runs concurrently")


def test_the_report_counts_agree_with_the_contract(entries):
    report = L.autonomy_report(REPO_ROOT)
    assert report["unleased_count"] == len(
        L.unleased_blend_writers(REPO_ROOT))
    assert set(entries) <= set(report["unleased_writers"]), (
        "the contract classifies a module the census does not consider "
        "unleased")


# ---------------------------------------------------------------------
# 4 - the sanctioned path is the only shortcut
# ---------------------------------------------------------------------

def test_the_sanctioned_api_binds_the_lease_and_the_report_together():
    """The reason BlendWriter.save exists rather than just the lease:
    two guarantees that were separately forgettable now travel as one."""
    source = (REPO_ROOT / "factory" / "supervisor" / "blendwriter.py"
              ).read_text(encoding="utf-8")
    save = source[source.index("    def save("):]
    assert "self.lease.assert_held()" in save
    assert "save_as_mainfile" in save
    assert "write_stage_report" in save
    assert save.index("assert_held") < save.index("save_as_mainfile") \
        < save.index("write_stage_report"), \
        "lease, then save, then report -- in that order"


def test_bpy_is_not_imported_at_module_scope():
    """The census and the host-side tests import this module without
    Blender. A module-scope `import bpy` would make the safety mechanism
    unimportable everywhere except inside the thing it guards."""
    source = (REPO_ROOT / "factory" / "supervisor" / "blendwriter.py"
              ).read_text(encoding="utf-8")
    for line in source.splitlines():
        if re.match(r"^import bpy|^from bpy", line):
            pytest.fail("bpy is imported at module scope")


# launcher coverage ---------------------------------------------------

def test_the_three_coverage_relations_stay_apart():
    """A stage directory is proof -- the launcher resolves
    STAGE_DIR / f"{stage}.py" and can reach nothing else. A broker
    manifest proves only that a script IS run under an owning launcher,
    never that it is not also run some other way. Merging them would
    promote the weaker evidence."""
    from factory.supervisor import census

    coverage = census.launcher_coverage(".")
    assert set(coverage["covered"]) == (
        set(coverage["covered_by_stage_dir"])
        | set(coverage["covered_by_named_script"]))
    assert not (set(coverage["covered"])
                & set(coverage["run_under_broker_manifest"])), \
        "broker-manifest evidence was counted as proven coverage"


def test_a_launcher_without_the_token_does_not_own_the_transaction(
        tmp_path):
    """A lease with no token leaves the child unable to prove it; a
    token with no lease is a claim. Neither alone is ownership."""
    from factory.supervisor import census

    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "half.py").write_text(
        'STAGE_DIR = REPO_ROOT / "blender_scripts" / "authoring" / "x"\n'
        'blender_exe()\n'
        'with WriterLease(REPO_ROOT):\n'
        '    subprocess.run([...], env=os.environ)\n', encoding="utf-8")
    rows = {r["launcher"]: r for r in census.launchers(tmp_path)}
    assert rows["tools/half.py"]["owns_transaction"] is False


def test_every_owning_launcher_here_both_locks_and_stamps():
    from factory.supervisor import census

    for row in census.launchers("."):
        if row["owns_transaction"] and not row["delegates_to"]:
            assert row["holds_lease"] and row["passes_token"], row


# ---------------------------------------------------------------------
# 5 - THE LAUNCHER-COVERAGE RATCHET (Z31)
#
# `blender_transactions_owned` FAILS while any sanctioned writer cannot
# be proven to run inside an owned transaction. The number it reads is
# `launcher_coverage()["uncovered"]`, and there are two ways to make
# that number fall: cover a writer with a launcher that owns the
# transaction (the work), or stop counting it as a writer (the
# false-green). Both ratchets below exist because only the first is
# legitimate, and a test that watched `uncovered` alone would applaud
# the second.
# ---------------------------------------------------------------------

#: Measured with `tools/lb_qa.py` in place and its five sub-package
#: stage directories declared: 73 sanctioned writers, 68 covered by a
#: stage directory whose launcher holds the lease AND stamps the token,
#: 1 uncovered. May only shrink.
#:
#: 29 -> 8 -> 1 in one session. The 8 -> 1 step is `STAGE_DIRS` plus
#: `census.STAGE_DIRS_RE`, which let ONE launcher declare the five
#: sub-packages honestly instead of rebinding `STAGE_DIR` five times to
#: satisfy a `finditer`.
UNCOVERED_CEILING = 1

#: RETIRED as a number. It was 68 when the population was 77, and the
#: population is now 50 because 27 of those were never writers -- so a
#: floor on the COUNT of covered writers now fails on a correction and
#: says nothing about ownership. What it was protecting ("a launcher
#: stopped owning its transaction") is now asserted directly:
#: `test_every_sanctioned_writer_is_covered` requires the uncovered set
#: to be empty rather than requiring a total to stay high, and the
#: per-launcher `owns_transaction` tests below are unchanged.
#: See tests/unit/supervisor/test_detector_invariants.py.

#: RETIRED as a number, and the concern it names is REAL and is kept.
#: `uncovered` does fall when a writer is reclassified out of
#: SANCTIONED_WRITER_NEEDS_LEASE, and that buys no ownership. But a
#: FLOOR cannot tell that move apart from deleting a false positive,
#: and 27 false positives are exactly what was deleted -- so the number
#: would have failed the correction and passed a collapse that trimmed
#: the contract to match. The anti-false-green duty now sits in
#: test_detector_invariants.py: A binds the live census to the contract
#: in BOTH directions, and J refuses a collapsed detector by requiring
#: every mutation API in the live tree to have a detected writer.

#: The ONE that no launcher in `tools/` reaches, named rather than
#: counted -- so a swap (one newly covered, one newly exposed) cannot
#: hide inside an unchanged total.
#:
#: `entry.py` is not a `tools/` problem and cannot be fixed by any file
#: there. Its launcher is `factory/build.py`, and `census.launchers()`
#: globs `tools/**/*.py` only, so that launcher is invisible to the
#: census AND does not hold the lease. Widening the glob without
#: wrapping the lease makes the number WORSE, not better:
#: `factory/build.py` becomes a recognised launcher that owns nothing,
#: `blender_scripts` lands in `unowned_stage_dirs`, and `entry.py` is
#: still uncovered. Both halves belong in one change, with tests for
#: build.py's error paths.
STILL_UNCOVERED = (
    "blender_scripts/entry.py",
)


@pytest.fixture(scope="module")
def coverage():
    from factory.supervisor import census
    return census.launcher_coverage(REPO_ROOT)


def test_uncovered_writers_are_a_ratchet_that_only_shrinks(coverage):
    uncovered = coverage["uncovered"]
    assert len(uncovered) <= UNCOVERED_CEILING, (
        f"launcher coverage REGRESSED: {len(uncovered)} sanctioned "
        f"writers cannot be proven to run inside an owned transaction, "
        f"up from {UNCOVERED_CEILING}. New: "
        f"{sorted(set(uncovered) - set(STILL_UNCOVERED))}")


def test_every_sanctioned_writer_is_covered(coverage):
    """COMPLETENESS, not a total.

    A count could rise while a real writer went uncovered, and it fell
    from 68 to 43 when 27 non-writers were deleted -- neither of which
    is what "did a launcher stop owning its transaction" means. The
    honest form is that nothing sanctioned is left uncovered.
    """
    assert coverage["uncovered"] == [], {
        "uncovered": coverage["uncovered"],
        "what_to_do": (
            "a sanctioned writer cannot be proven to run inside an "
            "owned transaction. Write the launcher, or reclassify it in "
            "the contract with evidence -- not here."),
    }
    assert coverage["unowned_stage_dirs"] == [],         coverage["unowned_stage_dirs"]


def test_the_writer_population_cannot_shrink_to_make_coverage_look_good(
        coverage, entries):
    """The move this test exists to refuse is unchanged: delete a row
    from the contract, or reclassify a real production writer as
    LEGACY_OR_DEAD, and `uncovered` falls with no launcher written.

    It is no longer refused with a floor. A floor could not distinguish
    that move from deleting a proven false positive, and the tree just
    deleted 27 of those. Instead: every sanctioned entry must still be
    a module the LIVE census finds, and every writer the live census
    finds must still be in the contract. Forgetting a writer now fails
    because the two sides stop agreeing, whatever the total is.
    """
    live = set(L.unleased_blend_writers(REPO_ROOT))
    sanctioned = {p for p, row in entries.items()
                  if row["classification"] == "SANCTIONED_WRITER_NEEDS_LEASE"}
    assert sanctioned <= live, {
        "sanctioned_but_no_longer_detected": sorted(sanctioned - live),
        "what_to_do": "the contract excuses a module the census cannot see",
    }
    assert live <= set(entries), {
        "detected_but_unclassified": sorted(live - set(entries)),
    }
    assert coverage["writers"] == len(sanctioned)


def test_the_remaining_uncovered_writers_are_named_not_merely_counted(
        coverage):
    assert set(coverage["uncovered"]) <= set(STILL_UNCOVERED), (
        f"a writer became uncovered that this lane did not account for: "
        f"{sorted(set(coverage['uncovered']) - set(STILL_UNCOVERED))}")


# ---------------------------------------------------------------------
# 6 - tools/lb_qa.py owns what it claims to own
# ---------------------------------------------------------------------

def _row_for(launcher):
    """BY THE SAME PREDICATE THE CENSUS USES. Re-deriving ownership with
    a second regex here would let this test pass while the measurement
    that actually gates certification disagreed."""
    from factory.supervisor import census
    rows = {r["launcher"]: r for r in census.launchers(REPO_ROOT)}
    return rows.get(launcher)


def test_lb_qa_is_a_launcher_that_owns_its_transaction():
    row = _row_for("tools/lb_qa.py")
    assert row is not None, "census.launchers() does not see tools/lb_qa.py"
    assert row["holds_lease"], "lb_qa does not take the capacity-1 lease"
    assert row["passes_token"], "lb_qa does not stamp the token"
    assert row["owns_transaction"] is True
    assert row["delegates_to"] is None, \
        "lb_qa must own the transaction itself, not inherit the claim"


#: What `tools/lb_qa.py` claims. Coverage is granted per directory, so
#: this tuple IS the claim, and it is pinned rather than counted.
LB_QA_STAGE_DIRS = (
    "blender_scripts/qa",
    "blender_scripts/authoring",
    "blender_scripts/authoring/hand",
    "blender_scripts/authoring/limb",
    "blender_scripts/authoring/palm",
    "blender_scripts/authoring/thumb",
    "blender_scripts/authoring/thumbflesh",
    # 2026-09-22: the two connector writers (extract_connector.py,
    # assemble_region.py) were run by hand with the same command shape
    # and had no owning launcher; lb_qa declares the directory now.
    "blender_scripts/authoring/connector",
)


def test_lb_qa_resolves_the_read_only_evaluated_probe_namespace():
    import tools.lb_qa as lb_qa

    resolved = lb_qa.resolve_stage("posed_hand_probe")
    assert resolved.relative_to(lb_qa.REPO_ROOT).as_posix() == (
        "blender_scripts/qa/posed_hand_probe.py")


def test_lb_qa_declares_exactly_the_stage_directories_it_owns():
    row = _row_for("tools/lb_qa.py")
    assert sorted(row["stage_dirs"]) == sorted(LB_QA_STAGE_DIRS)
    assert row["named_scripts"] == []


def test_the_census_reads_the_declared_set_not_a_rebound_global():
    """`STAGE_DIRS` is parsed as a set. The rejected alternative was
    five `STAGE_DIR = ...` rebindings in one module, which
    `_stage_dirs`'s `finditer` would have credited -- a global assigned
    five times for no reason a reader could infer, purely because a
    regex counts."""
    import tools.lb_qa as lb_qa

    source = pathlib.Path("tools/lb_qa.py").read_text(encoding="utf-8")
    assert source.count("\nSTAGE_DIR = ") == 1, \
        "STAGE_DIR is rebound; declare the set in STAGE_DIRS instead"
    declared = {d.relative_to(lb_qa.REPO_ROOT).as_posix()
                for d in lb_qa.STAGE_DIRS}
    assert declared == set(LB_QA_STAGE_DIRS)


def test_an_ambiguous_stage_name_is_refused_not_guessed(tmp_path):
    """First-match across several declared directories would make WHICH
    module runs depend on tuple order, and turn "can reach nothing else"
    into "reaches whichever I listed first"."""
    import tools.lb_qa as lb_qa

    one, two = tmp_path / "one", tmp_path / "two"
    for d in (one, two):
        d.mkdir()
        (d / "collide.py").write_bytes(b"# stage\n")
    original = lb_qa.STAGE_DIRS
    lb_qa.STAGE_DIRS = (one, two)
    try:
        with pytest.raises(SystemExit) as caught:
            lb_qa.resolve_stage("collide")
        assert "resolves in 2 declared stage directories" in str(caught.value)
    finally:
        lb_qa.STAGE_DIRS = original


def test_lb_qa_cannot_launch_outside_the_directory_it_declares():
    """The census treats a stage directory as PROOF because "the
    launcher resolves STAGE_DIR / f'{stage}.py' and can reach nothing
    else". A stage name carrying a separator would make that false while
    coverage was still credited, so the launcher enforces it."""
    import tools.lb_qa as lb_qa

    for escape in ("../lb_rig/g2_weights", "lb_rig/g2_weights",
                   "qa_tpose.py", "", "."):
        with pytest.raises(SystemExit):
            lb_qa.resolve_stage(escape)

    assert lb_qa.resolve_stage("qa_tpose").name == "qa_tpose.py"


FLAT_AUTHORING = "blender_scripts/authoring"


def _flat(paths):
    return {p for p in paths
            if pathlib.PurePosixPath(p).parent.as_posix() == FLAT_AUTHORING}


def test_lb_qa_reaches_every_flat_authoring_writer_it_claims(coverage,
                                                             entries):
    """Every flat-directory sanctioned writer must actually resolve as a
    stage. A launcher credited with a directory it cannot really run
    would be coverage on paper.

    THIS READ `assert len(claimed) == 21`. Nineteen of those 21 were
    flat `qa_*.py` modules the substring matcher had miscounted as
    Blender writers -- `mesh.materials.append(...)`, `objects.link(...)`,
    the keyword name in `do_unlink=True`, and in a dozen cases the
    string "refusing to write a review pack into canonical data". None
    of them writes a .blend. When they left the contract the count fell
    21 -> 2 and the test failed, reporting a correction as a regression.

    The claim was never about a total. It is that lb_qa can RUN every
    flat writer it is credited with -- so it is now a set equality
    between the flat sanctioned writers and the flat covered ones, plus
    the resolve check on each. A real flat writer going uncovered still
    fails; deleting a module that was never a writer no longer does.
    """
    import tools.lb_qa as lb_qa

    sanctioned = _flat(p for p, row in entries.items()
                       if row["classification"] == "SANCTIONED_WRITER_NEEDS_LEASE")
    claimed = _flat(coverage["covered"])
    assert claimed == sanctioned, {
        "sanctioned_but_not_covered": sorted(sanctioned - claimed),
        "covered_but_not_sanctioned": sorted(claimed - sanctioned),
    }
    assert claimed, "lb_qa is credited with no flat authoring writer at all"
    for rel in sorted(claimed):
        assert lb_qa.resolve_stage(
            pathlib.PurePosixPath(rel).stem).is_file()


# ---------------------------------------------------------------------
# 7 - the token is real: an END-TO-END proof, with a negative control
#
# `passes_token` is a regex over the launcher's source. That is enough
# for the census and not enough for this lane's central claim, which is
# that a child spawned by lb_qa can PROVE an owner exists upstream. So a
# real child is spawned and asked. No Blender is involved: the mechanism
# under test is the environment and the lease, and both are identical
# whichever executable the launcher runs.
# ---------------------------------------------------------------------

PROBE = (
    "import os, sys\n"
    "sys.stdout.write(os.environ.get('AF_BLENDER_TRANSACTION', ''))\n"
)


def test_a_child_launched_by_lb_qa_can_prove_an_owner_upstream(tmp_path):
    import tools.lb_qa as lb_qa

    stage_dir = tmp_path / "authoring"
    stage_dir.mkdir()
    (stage_dir / "probe.py").write_bytes(PROBE.encode("utf-8"))

    result = lb_qa.run_stage("probe", host=True, quiet=True,
                             stage_dir=stage_dir)
    assert result["returncode"] == 0, result
    assert result["lease_held_across_subprocess"] is True
    token = result["transaction_owner"]
    assert token and token.startswith("lb_qa:probe:"), token


def test_the_same_child_run_by_hand_has_no_owner_and_fails_closed(
        tmp_path, monkeypatch):
    """THE NEGATIVE CONTROL. The token must be absent exactly when the
    launcher is absent -- otherwise the assertion above proves nothing
    about lb_qa and only proves that the environment happened to carry a
    variable. `assert_inherited_transaction` is the in-Blender side of
    the same contract, and it must refuse a hand-run script."""
    import os
    import subprocess
    import sys

    from factory.supervisor.lease import (LeaseError,
                                          assert_inherited_transaction)

    probe = tmp_path / "probe.py"
    probe.write_bytes(PROBE.encode("utf-8"))
    env = {k: v for k, v in os.environ.items()
           if k != "AF_BLENDER_TRANSACTION"}
    done = subprocess.run([sys.executable, str(probe)], capture_output=True,
                          text=True, env=env)
    assert done.returncode == 0
    assert done.stdout == "", \
        f"a hand-run child carried a transaction token: {done.stdout!r}"

    monkeypatch.delenv("AF_BLENDER_TRANSACTION", raising=False)
    with pytest.raises(LeaseError):
        assert_inherited_transaction("the probe")


def test_the_token_cannot_be_stamped_without_the_lease(monkeypatch):
    """A launcher that forgot to acquire must not be able to mint a
    token anyway -- a forged token is worse than none, because the child
    trusts it."""
    from factory.supervisor import lease as LL

    monkeypatch.setattr(LL, "_HELD", {}, raising=False)
    with pytest.raises(LL.LeaseError):
        LL.transaction_env()
# ---------------------------------------------------------------------
# 8 - THE MUTATION DETECTOR MATCHES CALLS, NOT SUBSTRINGS (Z32)
#
# `_mentions_mutation` used to dump an AST node with `ast.dump` and ask
# whether the LEAF of each API appeared anywhere in the resulting
# string. The leaves are `save_as_mainfile`, `save_mainfile`, `write`,
# `export_scene`, `export_mesh`, `append` and `link`. Three of those are
# among the commonest identifiers in this tree, so `rows.append(...)`,
# `objects.link(obj)`, a keyword argument named `do_unlink`, a keyword
# argument named `write_still` and a docstring containing the word
# "write" all counted as Blender mutations: 27 of 77 classified modules.
#
# EVERY NEGATIVE CONTROL BELOW IS PAIRED WITH `_leaf_scan_said_yes`,
# which is the replaced implementation. A negative control that the old
# scan would ALSO have passed proves nothing about this fix, so each one
# is driven to failure against the bug it exists to catch.
# ---------------------------------------------------------------------

import ast  # noqa: E402


def _fn(source, name="f"):
    tree = ast.parse(source)
    return next(n for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name == name)


def _detects(source, name="f"):
    from factory.supervisor import census
    return census._mentions_mutation(_fn(source, name))


def _leaf_scan_said_yes(source, name="f"):
    """THE REPLACED IMPLEMENTATION, verbatim, kept as the control.

    Its only job is to prove the cases below are cases the old detector
    got WRONG, rather than cases no detector would ever have matched.
    """
    from factory.supervisor import census
    dumped = ast.dump(_fn(source, name))
    for api in census.MUTATION_APIS:
        leaf = api.rstrip("(.").split(".")[-1]
        if leaf and leaf in dumped:
            return True
    return False


#: (label, source). A REAL persist or export, in the shapes that occur.
REAL_MUTATIONS = (
    ("save_as_mainfile",
     "def f():\n    bpy.ops.wm.save_as_mainfile(filepath='x')\n"),
    ("save_mainfile",
     "def f():\n    bpy.ops.wm.save_mainfile()\n"),
    ("libraries.write",
     "def f():\n    bpy.data.libraries.write(path, {ob})\n"),
    ("export_scene family: fbx",
     "def f():\n    bpy.ops.export_scene.fbx(filepath='a.fbx')\n"),
    ("export_scene family: gltf",
     "def f():\n    bpy.ops.export_scene.gltf(filepath='a.glb')\n"),
    ("export_mesh family: stl",
     "def f():\n    bpy.ops.export_mesh.stl(filepath='a.stl')\n"),
    ("wm.append",
     "def f():\n    bpy.ops.wm.append(directory=d, filename=n)\n"),
    ("wm.link",
     "def f():\n    bpy.ops.wm.link(directory=d, filename=n)\n"),
    ("an unknowable receiver still matches on the operator suffix",
     "def f():\n    get_bpy().ops.wm.save_as_mainfile(filepath='x')\n"),
    ("nested in an inner def, which ast.walk still reaches",
     "def f():\n    def g():\n"
     "        bpy.ops.export_scene.fbx(filepath='a')\n    return g\n"),
)

#: (label, source). Every one of these was a FALSE POSITIVE, and every
#: one is drawn from a real call site named in the Z32 evidence table.
INNOCENT = (
    ("a plain list append -- rows.append, the single biggest cause",
     "def f():\n    rows = []\n    rows.append(1)\n"),
    ("mesh.materials.append -- a scene-graph edit, not a datablock "
     "pulled in from another .blend (qa_deform.py::build_body:84)",
     "def f():\n    mesh.materials.append(mat)\n"),
    ("objects.link -- linking into a collection persists nothing; "
     "linking a LIBRARY does (qa_deform.py::build_armature:103)",
     "def f():\n    bpy.context.collection.objects.link(obj)\n"),
    ("do_unlink= -- a KEYWORD NAME containing 'link' made a function "
     "whose whole job is deletion a writer (qa_deform.py:75)",
     "def f():\n"
     "    bpy.data.objects.remove(obj, do_unlink=True)\n"),
    ("write_still= -- a KEYWORD NAME containing 'write' made a render "
     "helper a writer (lb_retopo/common.py::render_to:657)",
     "def f():\n    bpy.ops.render.render(write_still=True)\n"),
    ("Path.write_text (lb_retopo/common.py::write_json:98)",
     "def f():\n    Path(p).write_text('x')\n"),
    ("sys.stdout.write (lb_retopo/common.py::announce:114)",
     "def f():\n    sys.stdout.write('hi')\n"),
    ("a DOCSTRING -- ast.dump includes string constants, which is the "
     "trap the stage-report census fell into "
     "(lb_quest/common.py::guard_output:105)",
     'def f():\n    """Every write goes through the refusal."""\n'
     "    return 1\n"),
    ("a comment-shaped string naming the operator",
     'def f():\n    note = "calls bpy.ops.wm.append here"\n'
     "    return note\n"),
    ("a bare export_scene with no member -- the family needs one",
     "def f():\n    export_scene()\n"),
    ("a local variable named append",
     "def f():\n    append = 1\n    return append\n"),
)


@pytest.mark.parametrize("label,source", REAL_MUTATIONS,
                         ids=[r[0] for r in REAL_MUTATIONS])
def test_a_real_mutation_call_is_still_detected(label, source):
    """FINDING 1 STAYS CLOSED. Keying on `save_as_mainfile(` alone
    missed an entire family of disk-writing operators; u0_export.py
    produces the FBX that becomes the Unity avatar and was 100% absent.
    All seven APIs, both forms, must still fire."""
    assert _detects(source) is True, label


@pytest.mark.parametrize("label,source", INNOCENT,
                         ids=[i[0][:60] for i in INNOCENT])
def test_an_innocent_call_is_not_a_blender_mutation(label, source):
    assert _detects(source) is False, label


@pytest.mark.parametrize("label,source", INNOCENT,
                         ids=[i[0][:60] for i in INNOCENT])
def test_the_replaced_leaf_scan_got_every_one_of_these_wrong(
        label, source):
    """THE CONTROL ON THE CONTROLS. If the old substring scan had also
    rejected these, the test above would be asserting something no
    detector ever got wrong, and would pass forever without meaning
    anything. Each case must be one the bug actually produced."""
    assert _leaf_scan_said_yes(source) is True, (
        f"{label} is not a case the leaf scan got wrong, so rejecting "
        f"it proves nothing about the fix")


def test_the_family_form_and_the_exact_form_are_not_interchangeable():
    """`export_scene.` is a FAMILY -- any member counts. `wm.append(` is
    an EXACT call -- the chain must end there. Collapsing the two would
    make `mesh.materials.append` match again (the family reading) or
    make `export_scene.gltf` stop matching (the exact reading)."""
    from factory.supervisor import census

    assert census._api_matches(
        ["bpy", "ops", "export_scene", "obj"], "export_scene.") is True
    assert census._api_matches(
        ["bpy", "ops", "export_scene"], "export_scene.") is False
    assert census._api_matches(
        ["bpy", "ops", "wm", "append"], "wm.append(") is True
    assert census._api_matches(
        ["mesh", "materials", "append"], "wm.append(") is False


def test_the_chain_is_read_from_the_call_and_not_from_a_dump():
    from factory.supervisor import census

    tree = ast.parse("bpy.ops.export_scene.fbx(filepath='a')")
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call))
    assert census._call_chain(call.func) == [
        "bpy", "ops", "export_scene", "fbx"]
    # An unknowable receiver yields the suffix alone -- never a wrong
    # prefix that a front-anchored match would then trust.
    tree = ast.parse("get_bpy().ops.wm.link(directory=d)")
    call = next(n for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute))
    assert census._call_chain(call.func) == ["ops", "wm", "link"]


def test_no_mutation_api_was_removed_or_weakened():
    """Z32 is a detector change and MUST NOT be a policy change. The
    seven APIs are the declared boundary; narrowing them would shrink
    the population for a completely different and unreviewed reason."""
    from factory.supervisor import census

    assert census.MUTATION_APIS == (
        "save_as_mainfile(", "save_mainfile(", "libraries.write(",
        "export_scene.", "export_mesh.", "wm.append(", "wm.link(")


# --- the six earlier adversarial findings, end to end ----------------

def _repo(tmp_path, files):
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True,
                   capture_output=True)
    scripts = tmp_path / "blender_scripts"
    scripts.mkdir()
    for name, body in files.items():
        (scripts / name).write_bytes(body.encode("utf-8"))
    subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), check=True,
                   capture_output=True)
    return tmp_path


def test_finding_4_a_cross_module_main_is_still_reached(tmp_path):
    """`mod.main()` is never this module's own `main`. s1_shoulder.py
    sat one `def main():` away from invisibility, and the call-based
    matcher must not have reintroduced that."""
    from factory.supervisor import census

    root = _repo(tmp_path, {
        "saver.py": "import bpy\n"
                    "def main():\n"
                    "    bpy.ops.wm.save_as_mainfile(filepath='x')\n",
        "caller.py": "import saver\n"
                     "def main():\n"
                     "    rows = []\n"
                     "    rows.append(1)\n"
                     "    saver.main()\n",
    })
    writers = census.blend_writers(root)
    assert writers.get("blender_scripts/saver.py") == "direct"
    assert writers.get("blender_scripts/caller.py") == "indirect"


def test_finding_5_an_aliased_import_is_still_resolved(tmp_path):
    """`from m import save_as as persist; persist(x)`."""
    from factory.supervisor import census

    root = _repo(tmp_path, {
        "helper.py": "import bpy\n"
                     "def save_as(p):\n"
                     "    bpy.ops.wm.save_mainfile()\n",
        "user.py": "from helper import save_as as persist\n"
                   "def go():\n"
                   "    persist('x')\n",
    })
    writers = census.blend_writers(root)
    assert writers.get("blender_scripts/user.py") == "indirect"


def test_findings_2_and_3_the_intra_module_wrapper_still_closes(
        tmp_path):
    """A function is a saver if it calls -- within the same file --
    something that mutates. Two hops, not one."""
    from factory.supervisor import census

    root = _repo(tmp_path, {
        "deep.py": "import bpy\n"
                   "def _persist(p):\n"
                   "    bpy.ops.wm.save_as_mainfile(filepath=p)\n"
                   "def wrapper(p):\n"
                   "    _persist(p)\n"
                   "def outer(p):\n"
                   "    wrapper(p)\n",
        "client.py": "import deep\n"
                     "def go():\n"
                     "    deep.outer('x')\n",
    })
    savers = census.saver_function_names(root, census._tracked(root))
    assert savers["blender_scripts/deep.py"] == {
        "_persist", "wrapper", "outer"}
    assert census.blend_writers(root).get(
        "blender_scripts/client.py") == "indirect"


def test_finding_6_an_untracked_mutator_is_still_seen(tmp_path):
    from factory.supervisor import census

    root = _repo(tmp_path, {"tracked.py": "x = 1\n"})
    (root / "blender_scripts" / "sneaky.py").write_bytes(
        b"import bpy\ndef f():\n"
        b"    bpy.ops.wm.save_as_mainfile(filepath='x')\n")
    assert census.untracked_blend_writers(root) == [
        "blender_scripts/sneaky.py"]


def test_a_helper_that_only_appends_to_a_list_carries_nobody(tmp_path):
    """THE WHOLE DEFECT, end to end. Under the leaf scan `collect` was
    a saver of `helper.py`, so `client.py` -- which does nothing but
    call it -- was classified a Blender writer and given a launcher it
    never needed. 27 modules were here."""
    from factory.supervisor import census

    root = _repo(tmp_path, {
        "helper.py": "import bpy\n"
                     "def collect(items):\n"
                     "    out = []\n"
                     "    for i in items:\n"
                     "        out.append(i)\n"
                     "    bpy.context.collection.objects.link(i)\n"
                     "    return out\n"
                     "def main():\n"
                     "    bpy.ops.wm.save_as_mainfile(filepath='x')\n",
        "client.py": "import helper\n"
                     "def go():\n"
                     "    return helper.collect([1, 2])\n",
    })
    savers = census.saver_function_names(root, census._tracked(root))
    assert savers["blender_scripts/helper.py"] == {"main"}, \
        "collect() only appends to a list and links into a collection"
    assert "blender_scripts/client.py" not in census.blend_writers(root)


def test_the_three_known_real_indirect_writers_survive_the_fix():
    """THE POSITIVE CONTROL ON THE LIVE TREE. These three save through
    their package helper and the literal never appears in them. If the
    call-based matcher lost them it would have traded 27 false
    positives for three false negatives, which is the dangerous
    direction -- an unleased writer nobody counts."""
    from factory.supervisor import census

    kinds = census.blend_writers(REPO_ROOT)
    for rel in ("blender_scripts/authoring/lb_rig/g2_weights.py",
                "blender_scripts/authoring/lb_retopo/s0_proxy.py",
                "blender_scripts/authoring/lb_face/f1_shapes.py"):
        assert kinds.get(rel) == "indirect", rel


def test_the_export_stages_are_still_direct_writers():
    """u0_export.py produces the FBX that becomes the Unity avatar."""
    from factory.supervisor import census

    kinds = census.blend_writers(REPO_ROOT)
    for rel in ("blender_scripts/authoring/lb_unity/u0_export.py",
                "blender_scripts/authoring/lb_quest/q4_export.py",
                "blender_scripts/authoring/lb_quest/q8_good_export.py",
                "blender_scripts/authoring/lb_retopo/boards.py"):
        assert kinds.get(rel) == "direct", rel


# ---------------------------------------------------------------------
# 8 - delegated dispatch: nested Lord Z writers are covered ONLY through
#     the closed dispatcher
# ---------------------------------------------------------------------
#
# Coverage is granted per stage DIRECTORY, and `blender_scripts/authoring/
# lord_z/` is one level below the directory lb_qa owns. The nested
# modules are covered when, and only when, `lord_z_component_stage.py`
# imports them STATICALLY and names their callable in a LITERAL
# `(action, component)` registry, rejects every unregistered key, and is
# itself resolved by lb_qa. A JSON field naming a module, a dynamic
# import, a prefix match or an unregistered nested file grants nothing.

from factory.supervisor import census as CENSUS  # noqa: E402

DISPATCHER = "blender_scripts/authoring/lord_z_component_stage.py"
NESTED = "blender_scripts/authoring/lord_z/"


def test_the_lord_z_dispatcher_is_reached_by_lb_qa_and_covers_its_writers():
    report = CENSUS.delegated_dispatch(REPO_ROOT)
    assert report["dispatcher"] == DISPATCHER
    assert report["dispatcher_covered"] is True
    assert report["problems"] == [], report["problems"]
    assert report["uncovered"] == [], report["uncovered"]
    registry = {(r["action"], r["component"]): r["module"]
                for r in report["registry"]}
    assert registry[("measure-foundation", "foundation")] == (
        NESTED + "foundation_probe.py")
    assert NESTED + "foundation_probe.py" in report["covered"]
    assert report["contract_rule"] == CENSUS.DELEGATED_DISPATCH_RULE


def test_the_contract_records_the_delegated_dispatch_rule(contract):
    rule = contract["delegated_dispatch"]
    assert rule["dispatcher"] == DISPATCHER
    assert rule["nested_dir"] == NESTED
    assert rule["rule"] == CENSUS.DELEGATED_DISPATCH_RULE


def test_launcher_coverage_reports_delegated_dispatch_separately(coverage):
    assert "covered_by_delegated_dispatch" in coverage
    assert NESTED + "foundation_probe.py" in coverage[
        "covered_by_delegated_dispatch"]
    # it is a fourth relation, kept apart from the directory proof
    assert NESTED + "foundation_probe.py" not in coverage["covered_by_stage_dir"]


def _mutated_tree(tmp_path, dispatcher_edit=None, extra_nested=None):
    """A copy of the dispatcher and nested package, edited."""
    src = REPO_ROOT / DISPATCHER
    text = src.read_text(encoding="utf-8")
    if dispatcher_edit:
        text = dispatcher_edit(text)
    (tmp_path / DISPATCHER).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / DISPATCHER).write_text(text, encoding="utf-8")
    nested_dir = tmp_path / NESTED
    nested_dir.mkdir(parents=True, exist_ok=True)
    tracked = [DISPATCHER]
    for path in sorted((REPO_ROOT / NESTED).glob("*.py")):
        (nested_dir / path.name).write_text(path.read_text(encoding="utf-8"),
                                            encoding="utf-8")
        tracked.append(NESTED + path.name)
    for name, body in (extra_nested or {}).items():
        (nested_dir / name).write_text(body, encoding="utf-8")
        tracked.append(NESTED + name)
    return tracked


def test_replacing_the_literal_registry_target_with_input_fails_the_census(
        tmp_path):
    def edit(text):
        assert '("measure-foundation", "foundation"): foundation_probe.run,' in text
        return text.replace(
            '("measure-foundation", "foundation"): foundation_probe.run,',
            '(job_action, job_component): '
            'getattr(importlib.import_module(job_module), "run"),')
    tracked = _mutated_tree(tmp_path, dispatcher_edit=edit)
    report = CENSUS.delegated_dispatch(tmp_path, tracked=tracked,
                                       dispatcher_covered=True)
    assert report["problems"], "a non-literal registry must be a finding"
    assert NESTED + "foundation_probe.py" in report["uncovered"]


def test_an_unregistered_nested_writer_fails_the_census(tmp_path):
    rogue = (
        "import bpy\n"
        "from factory.supervisor.lease import assert_inherited_transaction\n"
        "def run(job):\n"
        "    assert_inherited_transaction('rogue')\n"
        "    bpy.ops.wm.save_as_mainfile(filepath=job['out'])\n"
    )
    tracked = _mutated_tree(tmp_path, extra_nested={"rogue_writer.py": rogue})
    report = CENSUS.delegated_dispatch(tmp_path, tracked=tracked,
                                       dispatcher_covered=True)
    assert NESTED + "rogue_writer.py" in report["uncovered"]
    assert any("rogue_writer" in p for p in report["problems"])


def test_a_dispatcher_lb_qa_cannot_reach_covers_nothing(tmp_path):
    tracked = _mutated_tree(tmp_path)
    report = CENSUS.delegated_dispatch(tmp_path, tracked=tracked,
                                       dispatcher_covered=False)
    assert report["covered"] == []
    assert NESTED + "foundation_probe.py" in report["uncovered"]


def test_a_json_string_or_prefix_match_is_not_a_static_import(tmp_path):
    def edit(text):
        return text.replace(
            "from blender_scripts.authoring.lord_z import foundation_probe  # noqa: E402\n",
            "foundation_probe = __import__('blender_scripts.authoring.lord_z."
            "foundation_probe', fromlist=['run'])\n")
    tracked = _mutated_tree(tmp_path, dispatcher_edit=edit)
    report = CENSUS.delegated_dispatch(tmp_path, tracked=tracked,
                                       dispatcher_covered=True)
    assert NESTED + "foundation_probe.py" in report["uncovered"]
    assert any("dynamic" in p.lower() or "static" in p.lower()
               for p in report["problems"])
