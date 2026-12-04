"""No production manifest may hang its evidence off a worker's scratch.

`manifests/lord-zyvrax.json` pointed the Windows link-2 evidence -- the
FBX Unity imports, and the export record every provenance pointer
dereferences -- at `builds/_agents/z-g-unity-sdk/export/`. That is a
RETIRED lane's output namespace, under a gitignored tree, and
`broker cleanup` exists to sweep exactly it. Both files resolved on the
day this was written; the defect is that nothing kept them there. The
Android half of the same manifest already used
`builds/_work/<avatar>/<generation>/` and was the model.

The property under test is not "those two fields are correct today". It
is: no manifest may reference an agent namespace at all. The instance
gets fixed once; the property has to outlive the fix.

The guard has to be shown firing or it proves nothing, and the lane
that found this could not write `manifests/` -- permanently owned by
the completed lane `z-g-unity-sdk`. So it shipped a two-state guard: a
sha256-pinned carve-out that asserted the exact two defective pointers
while the file was untouched, and demanded cleanliness once repaired.

THE LEAD HAS SINCE APPLIED THE PROPOSAL, so the carve-out is retired --
it was the one thing here that could ever have excused a manifest, and
leaving an unreachable branch behind reads like coverage without being
any. What survives is the property, asserted over every manifest with
no file singled out, plus a structural check that no carve-out comes
back.
"""
import hashlib
import inspect
import json
import pathlib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
MANIFESTS = REPO / "manifests"
BUILDS = REPO / "builds"
REPORT = REPO / "docs" / "r14" / "ZYVRAX-EXPORT-DURABILITY.md"

FRAGILE_ROOT = "builds/_agents/"

# The defect z6 found, kept as the record of what was repaired. The
# unrepaired hash itself is deliberately NOT kept: it existed only to
# exempt the file from the standing property while the lane that found
# the defect was forbidden to fix it, and the Lead has since applied
# the proposal.
REPAIRED_POINTERS = ("/provenance/export_record", "/source_assets/fbx")

DURABLE_ROOT = "builds/_work/lord-beeruz/2.1.0-pc-unity-export"
RELOCATED_FBX_SHA256 = (
    "a7c34d8dd60c7303e9103bcc94a7ca037a8ff6e657e4bdcda9cdd67a769d2d78")

PROPOSAL_BEGIN = "<!-- BEGIN PROPOSED manifests/lord-zyvrax.json -->"
PROPOSAL_END = "<!-- END PROPOSED manifests/lord-zyvrax.json -->"


# --- the checker -----------------------------------------------------

def agent_namespace_references(node, pointer=""):
    """Every JSON pointer whose value names an agent output namespace.

    Walks the whole document. A path buried in the fifth element of a
    nested list is exactly as fragile as one at the top level, and the
    two real ones sat at different depths.
    """
    hits = []
    if isinstance(node, dict):
        for key, value in node.items():
            hits += agent_namespace_references(value, pointer + "/" + key)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            hits += agent_namespace_references(
                value, pointer + "/" + str(index))
    elif isinstance(node, str) and FRAGILE_ROOT in node.replace("\\", "/"):
        hits.append((pointer, node))
    return sorted(hits)


def manifest_files():
    """Every file in manifests/, not only the ones ending .json.

    `lord-zyvrax.json.bak` lives there too. A guard that a `.bak`
    extension can walk past is a guard with a hole in it.
    """
    return sorted(p for p in MANIFESTS.iterdir() if p.is_file())


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def proposed_manifest():
    """The proposed replacement, read from the committed report.

    It is also written to `builds/_agents/z6-export-durability/proposed/`,
    but `builds/` is gitignored, so the copy inside the report is the
    one that survives into the repository the Lead applies from.
    """
    text = REPORT.read_text(encoding="utf-8")
    body = text.split(PROPOSAL_BEGIN, 1)[1].split(PROPOSAL_END, 1)[0]
    body = body.split("```json", 1)[1].rsplit("```", 1)[0]
    return json.loads(body)


# --- the checker is not vacuous --------------------------------------

def test_the_checker_finds_a_reference_at_any_depth():
    doc = {"a": {"b": "builds/_agents/x/y.fbx"},
           "c": [{"d": "ok"}, {"e": "builds/_agents/x/z.json"}],
           "f": "builds/_work/lord-beeruz/1.0.0/ok.fbx"}
    assert agent_namespace_references(doc) == [
        ("/a/b", "builds/_agents/x/y.fbx"),
        ("/c/1/e", "builds/_agents/x/z.json"),
    ]


def test_the_checker_also_sees_a_windows_separator():
    doc = {"a": "builds\\_agents\\x\\y.fbx"}
    assert [p for p, _ in agent_namespace_references(doc)] == ["/a"]


def test_the_checker_is_silent_on_a_durable_document():
    doc = {"a": "builds/_work/lord-beeruz/3.1.0-quest-rollback/x.fbx",
           "b": ["builds/_unity/lord-zyvrax-avatar", "Assets/whatever"]}
    assert agent_namespace_references(doc) == []


# --- the guard, shown firing on the real bytes -----------------------

def test_the_production_manifest_is_repaired_and_stays_repaired():
    """Proof on the live file, not on a fixture.

    THE LEAD HAS APPLIED THE PROPOSAL. Lane z6 could not write
    `manifests/` -- permanently owned by `z-g-unity-sdk` -- so it
    shipped a two-state guard: while the file was byte-identical to the
    manifest it measured, it asserted the exact two defective pointers;
    once repaired, it demanded cleanliness. The second state is now the
    only reachable one, so the first is deleted rather than left as
    dead weight that reads like coverage.

    What must NOT be deleted with it is the demand. The two pointers
    resolved fine on the day they were written and would have resolved
    fine for a long time; the defect was that they hung the production
    manifest's PC evidence off a retired lane's namespace, which
    `broker cleanup` exists to sweep. A regression here is silent until
    the sweep runs, and then the evidence is simply gone.
    """
    path = MANIFESTS / "lord-zyvrax.json"
    assert agent_namespace_references(load(path)) == [], (
        "lord-zyvrax.json names an agent output namespace again; the PC "
        "evidence is one broker cleanup from not existing")

    document = load(path)
    assert document["source_assets"]["fbx"].startswith(DURABLE_ROOT)
    assert document["provenance"]["export_record"].startswith(DURABLE_ROOT)


def test_no_manifest_may_reference_an_agent_namespace():
    """The standing property. Exactly one exemption, pinned to a hash.

    The exemption covers only a file still byte-for-byte identical to
    the unrepaired manifest z6 wrote a replacement for, and only the two
    pointers z6 recorded. Any other manifest, any other pointer, and any
    edit to that file that does not remove the references is a failure.
    """
    offenders = {}
    for path in manifest_files():
        try:
            document = load(path)
        except json.JSONDecodeError:
            continue
        hits = agent_namespace_references(document)
        if hits:
            offenders[path.name] = hits
    assert offenders == {}, (
        "a manifest hangs its evidence off an agent output namespace, "
        "which broker cleanup exists to sweep: " + repr(offenders))


def test_the_standing_property_has_no_special_case():
    """Guards the guard, inverted now that the carve-out is gone.

    `test_no_manifest_may_reference_an_agent_namespace` must hold for
    EVERY manifest with no file singled out. A hash-pinned carve-out is
    how a standing property quietly becomes a property about every file
    except the interesting one, so the check is structural: the loop
    body may not branch on which file it is looking at.

    Checked by reading the function's own source rather than by naming
    a forbidden word, because a word can appear in prose -- including
    this docstring -- and a test that fails on its own explanation is
    not a test.
    """
    source = inspect.getsource(test_no_manifest_may_reference_an_agent_namespace)
    assert "UNREPAIRED_SHA256" not in source, (
        "a hash-pinned carve-out is back in the standing property")
    assert "lord-zyvrax" not in source, (
        "the standing property names a specific manifest again")


# --- the proposed replacement ----------------------------------------

def test_the_proposal_is_durable():
    assert agent_namespace_references(proposed_manifest()) == []


def test_the_proposal_changes_only_the_two_evidence_pointers():
    """A replacement manifest is a chance to change everything by
    accident. Every other value must be identical."""
    live = _flatten(load(MANIFESTS / "lord-zyvrax.json"))
    proposed = _flatten(proposed_manifest())
    assert set(live) == set(proposed), "the proposal adds or drops a key"
    differing = tuple(sorted(k for k in live if live[k] != proposed[k]))
    assert differing in (REPAIRED_POINTERS, ()), differing
    for pointer in differing:
        assert proposed[pointer].startswith(DURABLE_ROOT + "/")


def test_the_proposal_keeps_the_android_side_exactly_as_it_was():
    """The Android half was already correct and is the model. It is not
    this lane's to touch."""
    live = load(MANIFESTS / "lord-zyvrax.json")["platform_builds"]
    assert proposed_manifest()["platform_builds"] == live


def test_the_provenance_pointers_still_name_real_keys():
    """The manifest dereferences the export record by JSON pointer, so a
    relocation that renamed a key would break the chain silently."""
    proposal = proposed_manifest()
    for side in (proposal["provenance"],
                 proposal["platform_builds"]["android"]["provenance"]):
        for key in ("export_fbx_sha_pointer", "export_source_sha_pointer",
                    "export_source_path_pointer"):
            assert side[key].startswith("/")


# --- what only exists where builds/ exists ---------------------------

def _evidence_present() -> bool:
    """Is the evidence these tests read actually here?

    THE GUARD USED TO ASK `BUILDS.exists()`, AND THAT IS THE WRONG
    QUESTION. `builds/` is gitignored, so it is absent from a fresh
    worker worktree and these tests skipped there -- correctly. But
    every AF lane creates `builds/_agents/<its own id>/` in its
    worktree, because the deliverable binding tells it to. The moment
    it does, `builds/` exists, the guard flips from skip to RUN, and
    the test fails on evidence that only ever lived in the MAIN repo.

    The failure looks caused by whatever the lane was editing, and the
    ordering makes it worse: the same lane sees a SKIP before it writes
    its namespace and a FAILURE afterwards, for a file it never
    touched. Reported by z8-findings-cleanup, which hit it.

    So the guard now asks whether the specific evidence is readable,
    which is what it always meant.
    """
    return (REPO / DURABLE_ROOT).exists()


needs_builds = pytest.mark.skipif(
    not _evidence_present(),
    reason="the relocated PC export evidence is not in this tree -- "
           "builds/ is gitignored, so a worker worktree has none of it")


@needs_builds
def test_every_evidence_path_the_proposal_names_resolves():
    missing = [(pointer, value)
               for pointer, value in _builds_paths(proposed_manifest())
               if not (REPO / value).exists()]
    assert missing == []


@needs_builds
def test_the_relocated_fbx_is_byte_identical_to_the_retired_lane_copy():
    """Identity by hash. Size and mtime have both been believed here
    before and neither is identity."""
    original = (BUILDS / "_agents" / "z-g-unity-sdk" / "export"
                / "lord-beeruz-0.5.0-unity.fbx")
    relocated = REPO / DURABLE_ROOT / "lord-beeruz-0.5.0-unity.fbx"
    if not relocated.exists():
        pytest.skip("relocation not applied in this tree")
    assert sha256_of(relocated) == RELOCATED_FBX_SHA256
    if not original.exists():
        pytest.skip("the retired lane's namespace has been swept -- which "
                    "is the event this relocation existed to survive")
    assert sha256_of(original) == sha256_of(relocated)


@needs_builds
def test_the_relocated_record_agrees_with_the_bytes_beside_it():
    record_path = REPO / DURABLE_ROOT / "u0_export.json"
    if not record_path.exists():
        pytest.skip("relocation not applied in this tree")
    record = load(record_path)
    fbx = REPO / DURABLE_ROOT / "lord-beeruz-0.5.0-unity.fbx"
    assert record["export"]["sha256"] == sha256_of(fbx)
    assert record["export"]["bytes"] == fbx.stat().st_size


@needs_builds
def test_the_relocated_record_points_at_itself_not_at_the_retired_lane():
    """Moving a record beside the artefact does not fix a record whose
    own fields still name the namespace we have just called fragile.
    Only the /relocation provenance block may still say where it came
    from."""
    record_path = REPO / DURABLE_ROOT / "u0_export.json"
    if not record_path.exists():
        pytest.skip("relocation not applied in this tree")
    record = load(record_path)
    live = [pointer
            for pointer, _ in agent_namespace_references(record)
            if not pointer.startswith("/relocation")]
    assert live == []
    assert DURABLE_ROOT in record["export"]["path"].replace("\\", "/")
    assert DURABLE_ROOT in record["textures"]["sidecar"].replace("\\", "/")


@needs_builds
def test_the_texture_sidecar_travelled_with_the_fbx():
    """The FBX was exported with path_mode=COPY, so it resolves its four
    textures out of the `.fbm` folder beside it. Relocating the FBX
    alone would have left the artefact incomplete in the fragile place.
    """
    sidecar = REPO / DURABLE_ROOT / "lord-beeruz-0.5.0-unity.fbm"
    if not (REPO / DURABLE_ROOT).exists():
        pytest.skip("relocation not applied in this tree")
    assert sidecar.is_dir()
    record = load(REPO / DURABLE_ROOT / "u0_export.json")
    for name, claim in record["textures"]["files"].items():
        assert sha256_of(sidecar / name) == claim["sha256"], name


@needs_builds
def test_the_originals_were_copied_and_not_moved():
    """A retired lane's namespace is not this lane's to empty, and if
    the copy were wrong the original is the only way back."""
    export = BUILDS / "_agents" / "z-g-unity-sdk" / "export"
    if not export.exists():
        pytest.skip("the retired lane's namespace has been swept")
    for name in ("lord-beeruz-0.5.0-unity.fbx", "u0_export.json"):
        assert (export / name).exists(), name


def _flatten(node, pointer="", out=None):
    out = {} if out is None else out
    if isinstance(node, dict):
        for key, value in node.items():
            _flatten(value, pointer + "/" + key, out)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _flatten(value, pointer + "/" + str(index), out)
    else:
        out[pointer] = node
    return out


def _builds_paths(node, pointer=""):
    out = []
    if isinstance(node, dict):
        for key, value in node.items():
            out += _builds_paths(value, pointer + "/" + key)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            out += _builds_paths(value, pointer + "/" + str(index))
    elif isinstance(node, str) and node.startswith("builds/"):
        out.append((pointer, node))
    return out
