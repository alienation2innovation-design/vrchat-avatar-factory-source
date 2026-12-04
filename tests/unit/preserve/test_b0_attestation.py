# tests/unit/preserve/test_b0_attestation.py
"""The committed B0 attestation binds every input by hash and refuses
anything missing, mismatched, stale or failed."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


def _fake_run(tmp_path: Path, verdict="PASS"):
    from factory.preserve import spike, formats
    from factory.fidelity import sealed
    (tmp_path / "factory" / "preserve").mkdir(parents=True)
    for rel in spike.ATTESTED_CODE_FILES:
        p = tmp_path / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(f"# {rel}\n", encoding="utf-8", newline="\n")
    probe = tmp_path / "builds" / "_preserve" / "probe" / "lord-z-full-body"
    formats.write_package(probe, {"V": np.zeros((3, 3)), "F": np.array([[0, 1, 2]])}, {"kind": "preserve-probe", "source_sha256": "a" * 64})
    crops = {"schema": "af-preserve-spike-crops/1", "probe_digest": formats.read_package(probe)[1]["digest"],
             "edge_m": 0.012, "radius_m": 0.05, "min_normal_dot": 0.0, "ambiguity_margin_m": 0.002, "tolerance_m": 1e-9,
             "crops": {name: {"face_ids": [0], "sha256": hashlib.sha256(np.array([0], dtype=np.int64).tobytes()).hexdigest()}
                       for name in spike.CROPS}}
    (tmp_path / "contracts" / "preserve" / "lord-z").mkdir(parents=True)
    (tmp_path / "contracts/preserve/lord-z/spike-crops.json").write_text(json.dumps(crops), encoding="utf-8", newline="\n")
    (tmp_path / "contracts/preserve/lord-z/ownership-rules.json").write_text("{}", encoding="utf-8", newline="\n")
    run = tmp_path / "builds" / "_preserve" / "spike" / "run0"; run.mkdir(parents=True)
    results = [{"crop": n, "vertices": 3, "faces": 1, "owners_match_patch": True, "straddling_faces": 0,
                "closer_to_other_domain": 0, "ambiguous_vertices": 0, "pairs": [], "ambiguous_refused": 0, "ambiguity_evidence": [],
                "pass": verdict == "PASS", "why": "domain isolation held"} for n in spike.CROPS]
    rdig = spike.write_report(run / "spike-report.json", results, probe_digest=crops["probe_digest"],
                              rules_sha256="0" * 64, crops_sha256="0" * 64)
    return tmp_path, run / "spike-report.json", rdig, probe


BLENDER = {"version": "4.5.12", "build_hash": "x", "exe": "blender.exe", "exe_sha256": "e" * 64}
IMPL = "1" * 40


class FakeGit:
    """A repository as three facts: the blobs at each commit, HEAD, and ancestry."""

    def __init__(self, root: Path, head: str, commits: dict, ancestors: dict):
        self.root, self._head, self.commits, self.ancestors = root, head, commits, ancestors

    def head(self) -> str:
        return self._head

    def blob(self, commit: str, rel: str):
        return self.commits.get(commit, {}).get(rel)

    def is_ancestor(self, commit: str, head: str) -> bool:
        return commit == head or commit in self.ancestors.get(head, ())


def _git_with_code_committed(root: Path, *, head: str = IMPL, commit: str = IMPL) -> FakeGit:
    from factory.preserve import spike
    blobs = {rel: (root / rel).read_bytes() for rel in spike.ATTESTED_CODE_FILES}
    return FakeGit(root, head, {commit: blobs}, {head: (commit,)})


def _attest(root, report, rdig, probe, *, git, git_commit=IMPL, blender=BLENDER):
    from factory.preserve import spike
    return spike.write_attestation(out_path=root / "contracts/preserve/lord-z/b0-attestation.json",
                                   report_path=report, report_digest=rdig, probe_package=probe,
                                   crops_path=root / "contracts/preserve/lord-z/spike-crops.json",
                                   rules_path=root / "contracts/preserve/lord-z/ownership-rules.json",
                                   repo_root=root, blender=blender, git_commit=git_commit, git=git)


def test_pass_attestation_round_trips_and_binds_hashes(tmp_path: Path):
    from factory.preserve import spike
    root, report, rdig, probe = _fake_run(tmp_path)
    git = _git_with_code_committed(root)
    att = _attest(root, report, rdig, probe, git=git)
    assert att["verdict"] == "PASS" and set(att["crops"]) == set(spike.CROPS) and att["code"]["git_commit"] == IMPL
    loaded = spike.load_attestation(root / "contracts/preserve/lord-z/b0-attestation.json", root,
                                    expected_digest=att["digest"], git=git, blender=BLENDER)
    assert loaded["raw_report"]["sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()
    # a later HEAD that DESCENDS from the implementation commit still accepts it
    later = FakeGit(root, "2" * 40, git.commits, {"2" * 40: (IMPL,)})
    spike.load_attestation(root / "contracts/preserve/lord-z/b0-attestation.json", root, git=later, blender=BLENDER)


def test_attestation_is_not_written_from_an_uncommitted_or_dirty_tree(tmp_path: Path):
    """The commit the attestation names must CONTAIN the attested code: HEAD
    must be that commit and every attested file's bytes must equal its blob."""
    from factory.preserve import spike, refusals
    root, report, rdig, probe = _fake_run(tmp_path)
    git = _git_with_code_committed(root)
    with pytest.raises(refusals.Refused) as info:                       # not HEAD
        _attest(root, report, rdig, probe, git=git, git_commit="9" * 40)
    assert info.value.code == "B0_EVIDENCE_INVALID" and "HEAD" in info.value.why
    (root / spike.ATTESTED_CODE_FILES[0]).write_text("# uncommitted edit\n", encoding="utf-8", newline="\n")
    with pytest.raises(refusals.Refused) as info2:                      # working bytes differ from the blob
        _attest(root, report, rdig, probe, git=git)
    assert info2.value.code == "B0_EVIDENCE_INVALID" and spike.ATTESTED_CODE_FILES[0] in info2.value.why


@pytest.mark.parametrize("tamper", ["report", "code_tree", "code_blob", "not_ancestor", "blender_exe", "blender_build",
                                    "crops", "digest", "verdict"])
def test_any_mismatch_is_refused(tmp_path: Path, tamper):
    from factory.preserve import spike, refusals
    root, report, rdig, probe = _fake_run(tmp_path, verdict="STOP" if tamper == "verdict" else "PASS")
    out = root / "contracts/preserve/lord-z/b0-attestation.json"
    git = _git_with_code_committed(root)
    if tamper == "verdict":
        with pytest.raises(refusals.Refused) as info:
            _attest(root, report, rdig, probe, git=git)
        assert info.value.code == "B0_EVIDENCE_INVALID"
        return
    att = _attest(root, report, rdig, probe, git=git)
    expected, blender = att["digest"], dict(BLENDER)
    if tamper == "report":
        report.write_text("{}", encoding="utf-8", newline="\n")
    elif tamper == "code_tree":                                          # the tree moved on without a new B0
        (root / spike.ATTESTED_CODE_FILES[0]).write_text("# changed\n", encoding="utf-8", newline="\n")
    elif tamper == "code_blob":                                          # the commit does not carry the attested bytes
        git.commits[IMPL][spike.ATTESTED_CODE_FILES[1]] = b"# other code\n"
    elif tamper == "not_ancestor":                                       # HEAD is on a line that never had the commit
        git = FakeGit(root, "3" * 40, git.commits, {"3" * 40: ()})
    elif tamper == "blender_exe":
        blender["exe_sha256"] = "d" * 64
    elif tamper == "blender_build":
        blender["build_hash"] = "y"
    elif tamper == "crops":
        (root / "contracts/preserve/lord-z/spike-crops.json").write_text("{}", encoding="utf-8", newline="\n")
    elif tamper == "digest":
        expected = "f" * 64
    with pytest.raises(refusals.Refused) as info:
        spike.load_attestation(out, root, expected_digest=expected, git=git, blender=blender)
    assert info.value.code == "B0_EVIDENCE_INVALID"


def test_missing_attestation_is_refused(tmp_path: Path):
    from factory.preserve import spike, refusals
    with pytest.raises(refusals.Refused) as info:
        spike.load_attestation(tmp_path / "absent.json", tmp_path)
    assert info.value.code == "B0_EVIDENCE_INVALID"


def test_repo_git_reads_the_real_repository():
    """RepoGit is the attestation's link to git; it must run (a missing
    `subprocess` import let every unit test pass on FakeGit while the real
    class raised NameError)."""
    from factory.preserve import spike
    git = spike.RepoGit(Path(__file__).resolve().parents[3])
    head = git.head()
    assert len(head) == 40 and git.is_ancestor(head, head)
    assert git.blob(head, "factory/preserve/spike.py") is not None
    assert git.blob(head, "no/such/file.py") is None
