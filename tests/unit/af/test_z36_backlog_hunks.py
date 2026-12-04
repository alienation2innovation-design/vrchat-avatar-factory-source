"""The backlog's hunks are APPLICABLE, and the module applies nothing.

A proposal is worth what it can be applied from. z33 proposed five
hunks in prose and two of them cannot be applied as written -- one has
an anchor that matches two byte-identical places, one is a sketch with
``...`` in the code block -- and nobody found out, because prose in a
delivered report is checked by reading it.

So these tests read the REAL target files. Every anchor must resolve
exactly once at this base; no hunk may move a threshold; and running
the whole module must leave every target byte-for-byte unchanged,
because every one of them is outside this lane's owned paths.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import tempfile
import textwrap
from pathlib import Path

import pytest

from tools.af import z36_backlog_hunks as z36

REPO = z36.REPO


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _targets():
    return sorted({item["target"] for item in z36.BACKLOG})


# ---------------------------------------------------------------------
# 1. the hunks resolve
# ---------------------------------------------------------------------

@pytest.mark.parametrize("item", z36.BACKLOG, ids=lambda i: i["id"])
def test_every_anchor_resolves_exactly_once(item):
    """One occurrence, or it is not an anchor.

    Zero means the hunk has rotted against the base. Two or more means
    a text-directed apply picks one arbitrarily -- which is exactly the
    defect that made z33's hunk 2 unusable.
    """
    rows = z36.anchor_report(item)
    assert rows, f"{item['id']} declares no anchor"
    for row in rows:
        assert row["occurrences"] == 1, (
            f"{item['id']} {row['which']} matches {row['occurrences']} "
            f"places in {item['target']}; an anchor must resolve once")


@pytest.mark.parametrize("item", z36.BACKLOG, ids=lambda i: i["id"])
def test_no_hunk_moves_a_threshold(item):
    """Conservation, read from the CODE and not from the prose.

    Every forbidden name and literal occurs the same number of times
    after as before. B3c carries `PINCH_CEILING_MM` across untouched and
    must pass; a hunk that introduced or dropped one must not.
    """
    report = z36.threshold_report(item)
    assert report["introduced"] == [], (
        f"{item['id']} introduces {report['introduced']}")
    assert report["dropped"] == [], (
        f"{item['id']} drops {report['dropped']}")


@pytest.mark.parametrize("item", z36.BACKLOG, ids=lambda i: i["id"])
def test_every_item_says_what_breaks_both_ways(item):
    """The brief's requirement, enforced rather than trusted.

    File, hunk, what breaks if applied, what breaks if not, and whether
    it stands alone. An item that cannot stand alone must name what it
    depends on.
    """
    assert item["breaks_if_applied"], f"{item['id']} says nothing"
    assert item["breaks_if_not"], f"{item['id']} says nothing"
    if not item["independent"]:
        assert item["depends_on"], (
            f"{item['id']} is not independent and names no dependency")


def test_the_module_writes_to_none_of_its_targets():
    """Every target is a forbidden or unowned path. Proved, not promised.

    Behavioural, not a scan for `open(..., "w")`: hash every target,
    run the whole module including the live measurements, hash again.
    A scan would miss a write that went through a helper -- this repo
    has already paid for a census that only saw literal calls.
    """
    before = {name: _sha256(REPO / name) for name in _targets()}

    z36.verify()
    z36.measurements(tempfile.mkdtemp())

    after = {name: _sha256(REPO / name) for name in _targets()}
    assert after == before


# ---------------------------------------------------------------------
# 2. NEGATIVE FIXTURES -- each is a thing that WOULD have been believed
# ---------------------------------------------------------------------

def test_z33_hunk_2s_anchor_really_does_match_two_places():
    """The ambiguity is real, and B3b's anchor is what fixes it.

    NEGATIVE FIXTURE. z33's hunk 2 says "replacing `"stop_reasons": []`
    on the success-path return". Applied to the first match that edits
    `synthetic_control`'s fixture, and `z25._control_results` raises
    ValueError when a control does not return its expected status.
    """
    # AT THE BASE -- B3b consumes one of the two occurrences, so
    # after application the live tree has one and the ambiguity
    # this fixture records would look like it never existed.
    text = z36.base_text("factory/motion/pinchfeasibility.py")

    naive = '        "stop_reasons": [],'
    assert text.count(naive) == 2, (
        "the two byte-identical occurrences are the whole point of this "
        "fixture; if this changed, re-read B3b")

    assert text.count(z36.B3B["anchor"]) == 1


def test_b1b_lands_after_the_face_loss_reads_or_it_is_a_keyerror():
    """Ordering is not cosmetic here.

    NEGATIVE FIXTURE. B1b replaces `delta["faces"]` wholesale. Placed
    before the two face-loss blocks, `delta["faces"]["lost_by_topology"]`
    two statements later is a KeyError. The anchor is what pins the
    position, so the position is asserted.
    """
    # AT THE BASE. This asserts where B1b LANDS in the tree the
    # anchor describes; after the Lead applies it the anchor is
    # gone from the working tree, and that is the application, not
    # rot.
    text = z36.base_text("tools/af/z31_coverage.py")

    anchor_at = text.index(z36.B1B["anchor"])
    by_vertex_at = text.index('by_vertex = delta["faces"]["lost_by_vertex_absence"]')
    by_topology_at = text.index('by_topology = delta["faces"]["lost_by_topology"]')

    assert by_vertex_at < anchor_at
    assert by_topology_at < anchor_at

    # And the replacement really does overwrite the mapping, which is
    # why the order matters at all.
    assert 'delta["faces"] = {' in z36.B1B["replacement"]


def test_z31s_audit_probe_side_has_no_production_caller():
    """B2's blast radius, measured by qualifier and not by name.

    NEGATIVE FIXTURE. A name-only census reports FIVE call sites, three
    of which are z33's own same-named function. Fixing z31 cannot touch
    those, and a reader who believed the five would think B2 was a
    production change.
    """
    direct = z36.callers_of_audit_probe_side()["direct"]
    assert direct, "a census that finds nothing is answering the wrong question"

    z31_sites = [row for row in direct if row["qualifier"] in ("z31", "cov")]
    assert len(z31_sites) >= 2

    # THE CLAIM, and it is not a count. B2's blast radius is zero
    # BECAUSE every site that reaches z31's function is a test. The
    # count was written as `== 2` and that was a transcription of the
    # base, not the claim: inverting the fixtures B2 falsified added
    # four more test call sites and turned a true statement red.
    production = [row for row in z31_sites
                  if not row["file"].startswith("tests/")]
    assert production == [], (
        f"B2 claims zero production callers; found {production}")

    # The ones that are NOT z31's, kept explicit so the difference
    # between the two same-named functions cannot be read as one.
    others = [row for row in direct if row not in z31_sites]
    assert others, "the name-only census reports these too"
    assert all("z33" in row["file"] for row in others)


def test_the_gate_before_shape_would_keyerror_in_the_only_caller():
    """Why B3c had to be reshaped. Measured against both real files.

    NEGATIVE FIXTURE, and the sharpest one here. z33's hunk 3 routes a
    coverage refusal through `_stopped_result`. That result is a
    SKELETON. `z25_evaluated_feasibility.py` reads three keys off the
    `evaluate_side` result at line 1025 that the skeleton does not
    carry, so the refusal would raise before it could be reported.
    """
    from factory.motion import pinchfeasibility as pf

    stopped = pf._stopped_result({"side": "Left"}, ["a coverage refusal"])

    assert "pad_gap_trajectory" not in stopped
    assert "endpoint_pad_vertex_gap_mm" not in stopped
    assert "conditions" not in stopped["opposition"]

    # And z25 really does read all three off the real candidate path.
    # AST, not a substring: `endpoint_pad_vertex_gap_mm` is subscripted
    # across two source lines, so a text scan for it finds nothing and
    # would have reported the risk away.
    tree = ast.parse(z36.base_text("tools/af/z25_evaluated_feasibility.py"))
    read_keys = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "evaluated"
                and isinstance(node.slice, ast.Constant)):
            read_keys.add(node.slice.value)

    assert {"opposition", "pad_gap_trajectory",
            "endpoint_pad_vertex_gap_mm"} <= read_keys, read_keys
    # ...and `opposition` is read one level deeper still.
    assert 'evaluated["opposition"]["conditions"]' in z36.base_text(
        "tools/af/z25_evaluated_feasibility.py")

    # The reshaped hunk keeps every measured field: it names the dict
    # `result` and hands it to the guard, rather than replacing it.
    assert "COVERAGE_GUARD(subject, result)" in z36.B3C["replacement"]
    assert "_stopped_result" not in z36.B3C["replacement"]


def test_stop_reasons_are_strings_so_a_reason_dict_would_be_wrong():
    """The type half of the same finding.

    NEGATIVE FIXTURE. `_validate_subject` returns STRINGS and
    `_stopped_result` does `list(reasons)`. A certificate's reasons are
    DICTS -- z33's own `guard_result` has to render them to strings. A
    hook returning certificate rows would put dicts where every reader
    expects text, and nothing would complain at the boundary.
    """
    from factory.motion import pinchfeasibility as pf
    from tools.af import z33_coverage_gate as gate

    reasons = pf._validate_subject({})
    assert reasons and all(isinstance(row, str) for row in reasons)

    certificate = gate.certify_subject({"side": "Left"}, None)
    assert certificate["reasons"]
    assert all(isinstance(row, dict) for row in certificate["reasons"])

    guarded = gate.guard_result({"status": "PASS", "stop_reasons": []},
                                certificate)
    assert all(isinstance(row, str) for row in guarded["stop_reasons"])


def test_b4_does_not_enlarge_keep_and_does_not_rebaseline():
    """Gary set the ADDITIVE order. The hunk is held to it.

    The replacement may READ `keep`. It may not assign to it, and it may
    not touch the floor that builds it -- enlarging the scored subject
    moves every collision count this campaign has recorded.
    """
    body = z36.B4["replacement"]
    # The hunk is a FRAGMENT of a function body: drop the `return` and
    # dedent, or `ast.parse` sees a return at module level and an
    # unexpected indent.
    tree = ast.parse(textwrap.dedent(
        body.replace("    return region_of, keep, faces, census", "    pass")))

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            assert node.id != "keep", "B4 must not rebind keep"
        if isinstance(node, ast.AugAssign):
            assert not (isinstance(node.target, ast.Name)
                        and node.target.id == "keep")

    # The floor that BUILDS `keep` is never named in the hunk's code.
    # Read as tokens, so the comment above it may still explain it.
    assert "PAD_WEIGHT_FLOOR" not in z36._forbidden_counts(body)

    # The louder variant must be described and must NOT be proposed.
    assert z36.B4["louder_variant_not_proposed"]
    assert "IT IS NOT PROPOSED" in z36.B4["louder_variant_not_proposed"]


def test_b5_names_all_three_tests_and_the_flip():
    """The protocol text is only useful if it names them.

    A lane greps the protocol for the test that just failed. Prose about
    "a family of structural failures" does not match; the node id does.
    """
    text = z36.B5["replacement"]
    for name in ("test_an_empty_session_marker_is_an_ordinary_shell",
                 "test_the_declared_host_from_an_ordinary_shell_is_allowed",
                 "test_the_live_tree_still_has_unread_blocker_rows"):
        assert name in text

    # And it must warn that the third is not a STABLE red.
    assert "turn green under you" in text.lower()


# ---------------------------------------------------------------------
# 3. RECORD IS NOT LIVE STATE
# ---------------------------------------------------------------------

@pytest.mark.record_not_live
def test_a_red_test_is_a_record_about_the_environment_not_about_your_lane(
        tmp_path):
    """`test_the_live_tree_still_has_unread_blocker_rows` flips.

    NEGATIVE FIXTURE. Its redness is a statement about what
    `builds/_agents/` CONTAINS, and three lanes have read it as a
    statement about what they broke. Worse, it is not stable: the moment
    a lane writes its own `result.json` carrying one unclassified or one
    malformed blocker, the glob matches and the test passes.

    So neither its red nor its green says anything about the lane.
    """
    out = z36.lane_blockers_flip(tmp_path)

    assert out["no_builds_agents_dir"]["test_would_pass"] is False
    assert out["delivered_with_empty_blockers"]["test_would_pass"] is False
    # ...and here it goes green, on nothing but the lane's own file.
    assert out["one_object_blocker_with_no_needs"]["test_would_pass"] is True
    assert out["one_bare_string_blocker"]["test_would_pass"] is True

    assert out["one_object_blocker_with_no_needs"]["unclassified_count"] == 1
    assert out["one_bare_string_blocker"]["malformed_count"] == 1


@pytest.mark.record_not_live
def test_injecting_an_empty_argv0_does_not_neutralise_the_signal(
        tmp_path, monkeypatch):
    """The netguard neutralisation is a record of intent, not an effect.

    NEGATIVE FIXTURE. `test_netguard.refusals` sets `argv0=""` so the
    suite does not depend on where it runs. `""` is not `None`, so it
    reaches `_under_worktrees`, and `Path("").resolve()` is the process
    working directory. The `argv0` signal silently becomes a second
    `cwd` signal, and the two tests are red for a reason their own
    helper was written to remove.

    `worktree_signals` maps an empty `sys.argv[0]` to None one line
    earlier, so the module disagrees with itself about what empty means.
    ASSERTED, NOT FIXED: making it agree would make a guard refuse less.
    """
    from factory.generation import netguard as ng

    assert Path("").resolve() == Path.cwd()
    assert ng._under_worktrees(None) is False

    # THE DEFECT, stated so it does not depend on where the suite runs.
    # `""` is not read as "no signal". It is read as the current working
    # directory, so it answers whatever the cwd would have answered.
    assert ng._under_worktrees("") == ng._under_worktrees(os.getcwd())

    report = z36.netguard_empty_argv0()
    assert report["empty_string_is_read_as_the_cwd"] is True
    assert report["under_worktrees_of_none"] is False

    # AND THE CONSEQUENCE, reproduced deterministically rather than
    # observed. The original fixture asserted
    # `_under_worktrees("") is True`, which is only true when the
    # process happens to be running INSIDE a worktree -- so it passed
    # in the lane that wrote it and went red in the main repo. That is
    # item 5's own family: a red that is a record about the
    # environment, not about your lane. Controlling the cwd makes it a
    # statement about the code.
    lane = tmp_path / "worktrees" / "lane-a"
    lane.mkdir(parents=True)
    monkeypatch.chdir(lane)

    assert ng._under_worktrees("") is True
    clean_module = str(tmp_path / "factory" / "generation" / "netguard.py")

    # An empty argv0 does not remove the argv0 signal; it duplicates
    # the cwd one, and the caller injected it precisely to remove it.
    assert "argv0" in ng.worktree_signals(
        module_file=clean_module, cwd=str(tmp_path), argv0="")
    # Passing None -- what the helper meant -- really does remove it.
    assert "argv0" not in ng.worktree_signals(
        module_file=clean_module, cwd=str(tmp_path), argv0=None)


# ---------------------------------------------------------------------
# 4. the backlog as a whole
# ---------------------------------------------------------------------

def test_the_apply_order_is_acyclic_and_puts_dependencies_first():
    order = z36.apply_order()
    assert sorted(order) == sorted(item["id"] for item in z36.BACKLOG)
    position = {key: index for index, key in enumerate(order)}
    for item in z36.BACKLOG:
        for dependency in item["depends_on"]:
            assert position[dependency] < position[item["id"]]


def test_b1b_and_b1c_are_declared_a_mutual_pair():
    """A one-way edge cannot say "only correct together".

    B1b alone doubles the drift; B1c alone removes the only guard. The
    DAG cannot express that without a cycle, so it is reported beside
    the order rather than hidden inside it.
    """
    pairs = z36.mutual_pairs()
    assert any(set(row["pair"]) == {"B1b", "B1c"} for row in pairs)
    assert all(row["why"] for row in pairs)


def test_verify_is_green_at_this_base():
    """The whole backlog, against the real tree."""
    report = z36.verify()
    assert report["all_anchors_resolve"] is True
    assert report["no_threshold_moved"] is True
    assert len(report["items"]) == 10
    # Two of z33's hunks are reported NOT applicable as z33 wrote them.
    not_applicable = [row["id"] for row in report["items"]
                      if row["review"] == z36.NOT_APPLICABLE]
    assert not_applicable == ["B3b", "B3c"]


def test_the_evidence_document_matches_the_module():
    """The committed evidence is generated FROM the module, not typed.

    A hand-written JSON beside a module is two sources of truth, and the
    one nobody runs is the one that rots.
    """
    path = REPO / "docs/r14/evidence/z36-backlog/backlog.json"
    document = json.loads(path.read_text(encoding="utf-8"))

    assert document["schema"] == z36.SCHEMA
    assert [row["id"] for row in document["items"]] == \
        [item["id"] for item in z36.BACKLOG]
    assert document["apply_order"] == z36.apply_order()


# ---------------------------------------------------------------------
# 4. THE LEAD'S APPLICATION -- what was actually taken, and what wasn't
# ---------------------------------------------------------------------

def test_every_hunk_has_a_lead_verdict_with_a_reason():
    """A proposal registry has to say which of its items were taken.

    z36 applied nothing, correctly -- every target was outside its
    owned paths. That makes the application the LEAD's act, and a
    backlog that cannot name its own outcome is a list of suggestions.
    """
    verdicts = z36.LEAD_APPLICATION["verdicts"]
    assert sorted(verdicts) == sorted(item["id"] for item in z36.BACKLOG)

    for key, row in verdicts.items():
        assert row["verdict"] in (z36.APPLIED, z36.DEFERRED), key
        assert row["why"].strip(), f"{key} carries no reason"


def test_b3d_is_deferred_because_its_replacement_does_not_compile_in_place():
    """NEGATIVE FIXTURE. The one hunk that must not be applied.

    B3d reviews `APPLICABLE` -- its anchor resolves exactly once -- and
    an applier that trusted `review` alone would take it. Its
    replacement names two locals that are not bound at the call site,
    so applying it verbatim is a `NameError` in the only production
    caller. `review` answers "does the anchor resolve"; it does not
    answer "is the replacement complete".
    """
    row = z36.LEAD_APPLICATION["verdicts"]["B3d"]
    assert row["verdict"] == z36.DEFERRED
    assert row["unbound_names"] == ["expectation_document", "probe_side"]

    replacement = z36.B3D["replacement"]
    for name in row["unbound_names"]:
        assert name in replacement

    # The names really are absent from the enclosing function at the
    # base -- this is the fact the deferral rests on, not the prose.
    source = z36.base_text("tools/af/z25_evaluated_feasibility.py")
    tree = ast.parse(source)
    site = [node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and any(z36.B3D["anchor"].strip() in ast.unparse(child)
                    for child in ast.walk(node))]
    assert site, "B3d's anchor is not inside any function at the base"
    bound = {n.id for node in site for n in ast.walk(node)
             if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    bound |= {a.arg for node in site for a in node.args.args}
    for name in row["unbound_names"]:
        assert name not in bound, (
            f"{name} IS bound at the call site; re-read B3d, the "
            f"deferral's whole basis was that it is not")


@pytest.mark.record_not_live
def test_an_applied_proposal_registry_must_not_read_its_own_application_as_rot():
    """RECORD IS NOT LIVE STATE, arriving from the other side.

    NEGATIVE FIXTURE. `anchor_report` used to read the WORKING TREE. So
    the moment the Lead applied a hunk, the anchor it had just consumed
    stopped resolving and `all_anchors_resolve` went False -- the
    registry reporting its own success as anchor rot, in the one place
    where those two must never be confused.

    The join that was missing is the base commit. These anchors are a
    statement about `BASE_SHA`, and only reading that commit can check
    it. Simulated here by an applier: consume every anchor in a scratch
    tree, then verify.
    """
    scratch = tempfile.mkdtemp()
    for target in _targets():
        dest = Path(scratch) / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(z36.base_text(target), encoding="utf-8",
                        newline="\n")

    applied = 0
    by_id = {item["id"]: item for item in z36.BACKLOG}
    for key in z36.application_order():
        item = by_id[key]
        dest = Path(scratch) / item["target"]
        text = dest.read_text(encoding="utf-8")
        for akey, rkey in (("anchor", "replacement"),
                           ("companion_anchor", "companion_replacement"),
                           ("companion2_anchor", "companion2_replacement")):
            anchor = item.get(akey)
            if anchor is None:
                continue
            assert text.count(anchor) == 1
            text = text.replace(anchor, item[rkey])
            applied += 1
        dest.write_text(text, encoding="utf-8", newline="\n")
    assert applied >= len(z36.BACKLOG)

    # What the old reader would have concluded about the applied tree.
    live = all(
        (Path(scratch) / item["target"]).read_text(
            encoding="utf-8").count(item["anchor"]) == 1
        for item in z36.BACKLOG)
    assert live is False, (
        "if the anchors survive their own application this fixture is "
        "not reproducing the defect")

    # What the base-bound reader concludes: unchanged, because the
    # record is about a commit and the commit did not move.
    assert z36.verify()["all_anchors_resolve"] is True


def test_the_declared_apply_order_does_not_actually_apply():
    """NEGATIVE FIXTURE, found when the Lead applied this backlog.

    `apply_order()` is a DEPENDENCY order and was read as an
    application order. B3a's 4-line anchor is a substring of B3c's
    22-line anchor on the same file, so applying B3a first rewrites the
    text B3c anchors on and B3c then resolves ZERO times -- while
    `verify()` still reports `all_anchors_resolve: True`, because it
    checks each hunk ALONE against an untouched base.

    Every proposal was verified. The composition was not.
    """
    overlaps = z36.overlapping_anchor_regions()
    assert overlaps, "if nothing overlaps, this fixture records nothing"
    assert [(row["outer"], row["inner"]) for row in overlaps] ==         [("B3c", "B3a")]
    # It only works at all because the outer replacement keeps the
    # inner anchor. If that stopped being true, one of them would have
    # to be re-anchored rather than reordered.
    assert all(row["inner_survives_the_outer_replacement"]
               for row in overlaps)

    declared = z36.dry_run(z36.apply_order())
    assert declared["clean"] is False
    assert declared["failed_at"] == "B3c/anchor"

    assert z36.dry_run(z36.application_order())["clean"] is True

    # And the two orders really are different, so nothing is relying on
    # them coinciding by luck.
    assert z36.application_order() != z36.apply_order()
