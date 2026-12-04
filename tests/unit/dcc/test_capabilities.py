"""Read-only capability and licensing probes.

EVERY TEST HERE IS A REFUSAL FIXTURE. A probe that can say READY when
it did not prove READY is worth less than no probe at all, because the
rest of the pipeline would then be gated on an assertion. So the
questions asked here are: what did it actually execute, what did it
actually read, and what did it refuse to conclude.

Three properties are load-bearing and each has its own test:

* an UNCONFIGURED tool is ABSENT and NOTHING IS EXECUTED -- an empty
  path is data meaning "not configured", never the current directory
  and never a name to look up on the system path;
* an unread licence can never reach READY, whatever the executable
  says about itself;
* the version comparison is EXACT, the way `factory.blender_locator`
  pins Blender. A range is how a tool drifts under a green gate.

Nothing in this file depends on Wrap or ZBrush existing on the machine
that runs it. The version reader is injected, and the executable's
presence is answered either by a file in `tmp_path` or by an injected
predicate.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from factory.dcc.capabilities import (
    DEFAULT_CONFIG_PATH,
    ToolPin,
    load_pins,
    probe_all,
    probe_one,
    readiness_problems,
)
from factory.dcc.model import DccContractError, ToolObservation, ToolState

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_REGISTRY = REPO_ROOT / "assets" / "TECHNOLOGY.json"

#: The two ids the shipped pin file names. They are also the keys the
#: technology registry must file the records under; a disagreement
#: between the two is a filing error that makes every probe refuse.
SHIPPED_CAPABILITIES = {"faceform-wrap", "zbrush"}


# ---------------------------------------------------------------------------
# runners. None of them can reach a real executable.
# ---------------------------------------------------------------------------

class _Completed:
    def __init__(self, returncode: int, stdout: str, stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class RecordingRunner:
    """Answers a canned result and remembers every argv it was handed."""

    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = ""):
        self.calls: list[list[str]] = []
        self._stdout = stdout
        self._returncode = returncode
        self._stderr = stderr

    def __call__(self, argv):
        self.calls.append(list(argv))
        return _Completed(self._returncode, self._stdout, self._stderr)


class ExplodingRunner:
    """Fails the test if anything tries to execute a program."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, argv):
        self.calls.append(list(argv))
        raise AssertionError(f"a read-only probe executed {argv!r}")


class RaisingRunner:
    """A reader that cannot complete -- a timeout, a refused launch."""

    def __init__(self, error: BaseException):
        self.calls: list[list[str]] = []
        self._error = error

    def __call__(self, argv):
        self.calls.append(list(argv))
        raise self._error


def FakeRunner(stdout: str = "", returncode: int = 0, stderr: str = ""):
    return RecordingRunner(stdout, returncode, stderr)


# ---------------------------------------------------------------------------
# pin files
# ---------------------------------------------------------------------------

UNCONFIGURED_ROW = """[tools.faceform-wrap]
configured = false
exe = ""
exe_sha256 = ""
required_version = ""
version_args = []
version_pattern = ""
mode = "interactive"
use_scope = "EVALUATION_ONLY"
technology_id = "faceform-wrap"
"""

WRAP_PATTERN = r"Wrap\s+([0-9.]+)"


def pins_file(tmp_path: Path, *, configured: bool = False,
              exe: str = "", required_version: str = "",
              version_args: tuple = ("--version",),
              version_pattern: str = WRAP_PATTERN,
              mode: str = "interactive",
              use_scope: str = "EVALUATION_ONLY",
              technology_id: str = "faceform-wrap",
              capability: str = "faceform-wrap",
              extra: str = "", exe_sha256: str | None = None) -> Path:
    if not configured:
        text = UNCONFIGURED_ROW + extra
    else:
        args = ", ".join(json.dumps(a) for a in version_args)
        text = (
            "[tools." + capability + "]\n"
            "configured = true\n"
            "exe = " + json.dumps(exe) + "\n"
            "exe_sha256 = " + json.dumps(
                exe_sha256 if exe_sha256 is not None else
                (_sha256(Path(exe)) if exe and Path(exe).is_file() else "")) + "\n"
            "required_version = " + json.dumps(required_version) + "\n"
            "version_args = [" + args + "]\n"
            "version_pattern = " + json.dumps(version_pattern) + "\n"
            "mode = " + json.dumps(mode) + "\n"
            "use_scope = " + json.dumps(use_scope) + "\n"
            "technology_id = " + json.dumps(technology_id) + "\n"
        ) + extra
    path = tmp_path / "dcc-tools.toml"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def fake_exe(tmp_path: Path, name: str = "Wrap.exe") -> Path:
    exe = tmp_path / "Tools" / name
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("not a real program", encoding="utf-8", newline="\n")
    return exe


def valid_pin(tmp_path: Path, **overrides) -> ToolPin:
    fields = dict(
        capability="faceform-wrap",
        configured=True,
        exe=fake_exe(tmp_path),
        required_version="2025.11",
        version_args=("--version",),
        version_pattern=WRAP_PATTERN,
        mode="INTERACTIVE",
        use_scope="EVALUATION_ONLY",
        technology_id="faceform-wrap",
    )
    fields.update(overrides)
    if "exe_sha256" not in overrides:
        exe = Path(fields["exe"])
        fields["exe_sha256"] = _sha256(exe) if exe.is_file() else None
    return ToolPin(**fields)


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# registries
# ---------------------------------------------------------------------------

def _licence(status: str = "VERIFIED_PRIMARY_SOURCE",
             licence: str = "Proprietary",
             evidence: str = "https://example.invalid/terms") -> dict:
    block = {
        "license": licence,
        "status": status,
        "reviewed_by": "Lead (test fixture)",
        "retrieved_utc": "2026-09-19T00:00:00Z",
    }
    if status == "VERIFIED_PRIMARY_SOURCE":
        block["evidence_url"] = evidence
    if status in ("UNKNOWN", "NOT_APPLICABLE"):
        block["license"] = None
    return block


def _registry(tmp_path: Path, name: str, record: dict | None,
              tech_id: str = "faceform-wrap") -> Path:
    technologies: dict = {}
    if record is not None:
        technologies[tech_id] = dict(record, technology_id=tech_id)
    document = {
        "schema_version": "af-technology-registry/1",
        "title": "test fixture",
        "authored_by": "test",
        "authored_utc": "2026-09-19T00:00:00Z",
        "technologies": technologies,
    }
    path = tmp_path / name
    path.write_text(json.dumps(document, indent=2), encoding="utf-8",
                    newline="\n")
    return path


def cleared_record(**overrides) -> dict:
    record = {
        "name": "Faceform Wrap",
        "source_url": "https://example.invalid/wrap",
        "pinned_version": "2025.11",
        "classification": "SOURCE_AUTHORING",
        "code_license": _licence(evidence="https://example.invalid/eula"),
        "model_license": _licence(status="NOT_APPLICABLE"),
        "dataset_license": _licence(status="NOT_APPLICABLE"),
        "dependency_licenses": [],
        "commercial_use": "yes",
        "redistribution": "Output only; the application is not redistributed.",
        "attribution": "None required.",
        "contamination_risk": "NONE",
        "supported_os": ["Windows"],
        "role_in_factory": "Interactive topology transfer, evaluation pilot.",
        "canonical_output_dependency": False,
        "adoption_status": "ACCEPTED",
        "evidence": [],
        "last_license_review": "2026-09-19",
        "permitted_use_scopes": ["EVALUATION_ONLY"],
    }
    record.update(overrides)
    return record


def clean_registry(tmp_path: Path) -> Path:
    """A registry in which the technology IS cleared for evaluation."""
    return _registry(tmp_path, "clean-registry.json", cleared_record())


def unknown_registry(tmp_path: Path) -> Path:
    """The honest starting state: nobody has read the licence."""
    return _registry(tmp_path, "unknown-registry.json", cleared_record(
        code_license=_licence(status="UNVERIFIED",
                              licence="Proprietary commercial EULA"),
        adoption_status="RESEARCH",
        commercial_use="UNKNOWN",
        contamination_risk="UNKNOWN",
        pinned_version=None,
        permitted_use_scopes=[],
    ))


def empty_registry(tmp_path: Path) -> Path:
    return _registry(tmp_path, "empty-registry.json", None)


# ===========================================================================
# the shipped pin file
# ===========================================================================

def test_shipped_pins_are_unconfigured_and_name_no_version():
    """`config/dcc-tools.toml` must ship with nothing invented.

    Neither Wrap nor ZBrush is installed on this machine, so a path or
    a version in that file would be a guess, and a guess in a pin file
    is indistinguishable from a measurement.
    """
    pins = load_pins(DEFAULT_CONFIG_PATH)
    assert set(pins) == SHIPPED_CAPABILITIES
    for pin in pins.values():
        assert pin.configured is False
        assert pin.exe is None
        assert pin.required_version is None
        assert pin.use_scope == "EVALUATION_ONLY"
        assert pin.mode == "INTERACTIVE"


def test_shipped_pins_probe_to_absent_without_executing_anything():
    runner = ExplodingRunner()
    observed = probe_all(DEFAULT_CONFIG_PATH, REAL_REGISTRY, runner)
    assert {o.capability for o in observed} == SHIPPED_CAPABILITIES
    assert all(o.state is ToolState.ABSENT for o in observed)
    assert runner.calls == []


def test_registry_records_when_present_stay_research_and_non_canonical():
    """The Lead types the two records; this holds whether or not that
    has happened yet. A DCC application that reached ACCEPTED, or became
    a canonical output dependency, on an unread licence is the failure.
    """
    registry = json.loads(REAL_REGISTRY.read_text(encoding="utf-8"))
    records = registry["technologies"]
    for tech_id in sorted(SHIPPED_CAPABILITIES):
        record = records.get(tech_id)
        if record is None:
            continue
        assert record["adoption_status"] == "RESEARCH"
        assert record["canonical_output_dependency"] is False
        assert record["pinned_version"] is None


# ===========================================================================
# an unconfigured pin is ABSENT, and nothing is executed
# ===========================================================================

def test_unconfigured_wrap_is_absent_and_never_searched_on_path(tmp_path):
    pins = pins_file(tmp_path, configured=False)
    runner = RecordingRunner()
    [observed] = probe_all(pins, clean_registry(tmp_path), runner)
    assert observed.state is ToolState.ABSENT
    assert runner.calls == []


def test_unconfigured_empty_path_never_becomes_the_current_directory(tmp_path):
    pins = pins_file(tmp_path, configured=False)
    [observed] = probe_all(pins, clean_registry(tmp_path), RecordingRunner())
    assert observed.exe is None
    assert any("not configured" in reason for reason in observed.reasons)


def test_a_bare_executable_name_is_refused_rather_than_looked_up(tmp_path):
    """There is no fallback to an arbitrary executable. A relative name
    resolves against whatever the current directory happens to be."""
    pins = pins_file(tmp_path, configured=True, exe="Wrap.exe",
                     required_version="2025.11")
    with pytest.raises(DccContractError, match="absolute"):
        load_pins(pins)


def test_a_configured_pin_without_a_version_is_refused(tmp_path):
    pins = pins_file(tmp_path, configured=True, exe="C:/Tools/Wrap/Wrap.exe",
                     required_version="", exe_sha256="a" * 64)
    with pytest.raises(DccContractError, match="required_version"):
        load_pins(pins)


def test_a_configured_pin_without_an_executable_digest_is_refused(tmp_path):
    """exe_sha256 is part of the closed vocabulary and, when configured,
    it is required: a path names a location, not a program."""
    pins = pins_file(tmp_path, configured=True, exe="C:/Tools/Wrap/Wrap.exe",
                     required_version="2025.11", exe_sha256="")
    with pytest.raises(DccContractError, match="exe_sha256"):
        load_pins(pins)


@pytest.mark.parametrize("bad", ["abc", "A" * 64, "0" * 63, "g" * 64,
                                 " " + "0" * 64 + " x"])
def test_a_malformed_executable_digest_is_refused_not_normalised(tmp_path, bad):
    pins = pins_file(tmp_path, configured=True, exe="C:/Tools/Wrap/Wrap.exe",
                     required_version="2025.11", exe_sha256=bad)
    with pytest.raises(DccContractError, match="exe_sha256"):
        load_pins(pins)


def test_a_pin_row_missing_exe_sha256_is_refused_by_name(tmp_path):
    row = UNCONFIGURED_ROW.replace('exe_sha256 = ""\n', "")
    assert "exe_sha256" not in row
    path = tmp_path / "dcc-tools.toml"
    path.write_text(row, encoding="utf-8", newline="\n")
    with pytest.raises(DccContractError, match="exe_sha256"):
        load_pins(path)


def test_the_shipped_pin_files_declare_the_field_and_no_digest(tmp_path):
    """Nothing is installed, so nothing was hashed. Every row carries
    exe_sha256 = "" -- the field exists, and no value was invented."""
    for name in ("dcc-tools.toml", "avatar-tools.toml"):
        pins = load_pins(REPO_ROOT / "config" / name)
        assert pins, name
        for capability, pin in pins.items():
            assert pin.configured is False, (name, capability)
            assert pin.exe_sha256 is None, (name, capability)


def test_a_substituted_executable_is_refused_before_it_is_started(tmp_path):
    """The bytes at the pinned path are not the declared program. The
    probe says REFUSED and the version reader is NEVER called -- not
    even `--version` runs a program nobody identified."""
    pin = valid_pin(tmp_path, exe_sha256="0" * 64)
    calls = []

    def runner(argv):
        calls.append(argv)
        raise AssertionError("must not be reached")

    observed = probe_one(pin, clean_registry(tmp_path), runner)
    assert observed.state is ToolState.REFUSED
    assert any("identity mismatch" in r for r in observed.reasons)
    assert calls == []


def test_a_pin_without_a_declared_digest_is_refused_before_it_is_started(tmp_path):
    pin = valid_pin(tmp_path, exe_sha256=None)
    observed = probe_one(pin, clean_registry(tmp_path),
                         lambda argv: (_ for _ in ()).throw(AssertionError()))
    assert observed.state is ToolState.REFUSED
    assert any("declares no exe_sha256" in r for r in observed.reasons)


def test_an_unknown_key_in_a_pin_is_refused(tmp_path):
    pins = pins_file(tmp_path, configured=False,
                     extra="license_accepted = true\n")
    with pytest.raises(DccContractError, match="license_accepted"):
        load_pins(pins)


def test_an_unconfigured_pin_carrying_a_path_is_refused(tmp_path):
    pins = tmp_path / "dcc-tools.toml"
    pins.write_text(
        UNCONFIGURED_ROW.replace('exe = ""', 'exe = "C:/Tools/Wrap/Wrap.exe"'),
        encoding="utf-8", newline="\n")
    with pytest.raises(DccContractError, match="configured"):
        load_pins(pins)


def test_a_missing_executable_is_absent_and_executes_nothing(tmp_path):
    pin = valid_pin(tmp_path, exe=tmp_path / "Tools" / "NotInstalled.exe")
    runner = ExplodingRunner()
    observed = probe_one(pin, clean_registry(tmp_path), runner)
    assert observed.state is ToolState.ABSENT
    assert "missing" in " ".join(observed.reasons)
    assert runner.calls == []


# ===========================================================================
# an unread licence can never reach READY
# ===========================================================================

def test_unknown_licence_cannot_be_ready(tmp_path):
    observed = probe_one(valid_pin(tmp_path), unknown_registry(tmp_path),
                         FakeRunner(stdout="Wrap 2025.11"))
    assert observed.state is ToolState.LICENSE_ACTION_REQUIRED


def test_the_licence_is_read_before_the_program_is_executed(tmp_path):
    runner = ExplodingRunner()
    observed = probe_one(valid_pin(tmp_path), unknown_registry(tmp_path), runner)
    assert observed.state is ToolState.LICENSE_ACTION_REQUIRED
    assert runner.calls == []


def test_an_unregistered_technology_cannot_be_ready(tmp_path):
    observed = probe_one(valid_pin(tmp_path), empty_registry(tmp_path),
                         ExplodingRunner())
    assert observed.state is ToolState.LICENSE_ACTION_REQUIRED
    assert any("not registered" in reason for reason in observed.reasons)


def test_an_absent_registry_file_is_a_refusal_not_an_empty_pass(tmp_path):
    observed = probe_one(valid_pin(tmp_path), tmp_path / "no-registry.json",
                         ExplodingRunner())
    assert observed.state is ToolState.LICENSE_ACTION_REQUIRED


def test_research_adoption_cannot_be_ready(tmp_path):
    registry = _registry(tmp_path, "research.json",
                         cleared_record(adoption_status="RESEARCH"))
    observed = probe_one(valid_pin(tmp_path), registry,
                         FakeRunner(stdout="Wrap 2025.11"))
    assert observed.state is ToolState.LICENSE_ACTION_REQUIRED
    assert any("RESEARCH" in reason for reason in observed.reasons)


def test_the_record_must_permit_the_scope_the_pin_asks_for(tmp_path):
    registry = _registry(tmp_path, "scoped.json",
                         cleared_record(permitted_use_scopes=[]))
    observed = probe_one(valid_pin(tmp_path), registry,
                         FakeRunner(stdout="Wrap 2025.11"))
    assert observed.state is ToolState.LICENSE_ACTION_REQUIRED
    assert any("EVALUATION_ONLY" in reason for reason in observed.reasons)


def test_canonical_commercial_needs_more_than_evaluation_clearance(tmp_path):
    """An EVALUATION_ONLY clearance is not a sale-bound clearance, and the
    escalation is the whole reason the two scopes are different words.
    The record below SAYS both scopes are permitted and is still refused,
    because it is not a canonical output dependency."""
    registry = _registry(tmp_path, "eval-only.json", cleared_record(
        permitted_use_scopes=["EVALUATION_ONLY", "CANONICAL_COMMERCIAL"]))
    pin = valid_pin(tmp_path, use_scope="CANONICAL_COMMERCIAL")
    observed = probe_one(pin, registry, FakeRunner(stdout="Wrap 2025.11"))
    assert observed.state is ToolState.LICENSE_ACTION_REQUIRED
    assert any("canonical" in reason.lower() for reason in observed.reasons)


def test_a_structurally_invalid_record_cannot_clear_the_gate(tmp_path):
    registry = _registry(tmp_path, "broken.json",
                         cleared_record(supported_os=[]))
    observed = probe_one(valid_pin(tmp_path), registry, ExplodingRunner())
    assert observed.state is ToolState.LICENSE_ACTION_REQUIRED


def test_readiness_problems_refuses_an_unknown_scope():
    problems = readiness_problems(cleared_record(), "PUBLISH",
                                  technology_id="faceform-wrap")
    assert any("PUBLISH" in problem for problem in problems)


# ===========================================================================
# the version comparison is exact
# ===========================================================================

def test_exact_version_mismatch_refuses(tmp_path):
    pins = pins_file(tmp_path, configured=True, exe=str(fake_exe(tmp_path)),
                     required_version="2025.11")
    runner = FakeRunner(stdout="Wrap 2025.10")
    [observed] = probe_all(pins, clean_registry(tmp_path), runner)
    assert observed.state is ToolState.VERSION_MISMATCH
    assert observed.observed_version == "2025.10"
    assert observed.required_version == "2025.11"


def test_the_exact_pinned_version_is_ready(tmp_path):
    observed = probe_one(valid_pin(tmp_path), clean_registry(tmp_path),
                         FakeRunner(stdout="Wrap 2025.11"))
    assert observed.state is ToolState.READY
    assert observed.observed_version == "2025.11"
    assert observed.reasons == ()


def test_unparsable_version_output_is_refused_not_assumed(tmp_path):
    observed = probe_one(valid_pin(tmp_path), clean_registry(tmp_path),
                         FakeRunner(stdout="Faceform application"))
    assert observed.state is ToolState.REFUSED
    assert observed.observed_version is None


def test_a_nonzero_exit_is_refused(tmp_path):
    observed = probe_one(valid_pin(tmp_path), clean_registry(tmp_path),
                         FakeRunner(stdout="Wrap 2025.11", returncode=3))
    assert observed.state is ToolState.REFUSED
    assert any("exit" in reason for reason in observed.reasons)


def test_a_reader_that_cannot_complete_is_refused(tmp_path):
    runner = RaisingRunner(TimeoutError("timed out after 60s"))
    observed = probe_one(valid_pin(tmp_path), clean_registry(tmp_path), runner)
    assert observed.state is ToolState.REFUSED
    assert any("timed out" in reason for reason in observed.reasons)


def test_a_refusal_excerpt_does_not_carry_credentials(tmp_path):
    stderr = ("activation failed: licenseKey=ABCD-1234-EFGH-5678 "
              "token: s3cr3t-value-not-for-logs")
    observed = probe_one(valid_pin(tmp_path), clean_registry(tmp_path),
                         FakeRunner(stdout="", returncode=1, stderr=stderr))
    joined = " ".join(observed.reasons)
    assert observed.state is ToolState.REFUSED
    assert "ABCD-1234-EFGH-5678" not in joined
    assert "s3cr3t-value-not-for-logs" not in joined
    assert "[redacted]" in joined


def test_no_version_reader_means_installed_unverified_not_ready(tmp_path):
    """Executing a third-party program is an ACTION the caller opts into.
    With no reader supplied the probe reports what it saw -- a file on
    disk -- and refuses to call that a verified version."""
    observed = probe_one(valid_pin(tmp_path), clean_registry(tmp_path), None)
    assert observed.state is ToolState.INSTALLED_UNVERIFIED
    assert observed.observed_version is None
    assert any("not verified" in reason for reason in observed.reasons)


def test_the_probe_reports_the_mode_and_scope_it_was_pinned_with(tmp_path):
    pin = valid_pin(tmp_path, mode="INTERACTIVE", use_scope="EVALUATION_ONLY")
    observed = probe_one(pin, clean_registry(tmp_path), None)
    assert isinstance(observed, ToolObservation)
    assert observed.mode == "INTERACTIVE"
    assert observed.use_scope == "EVALUATION_ONLY"
    assert observed.technology_id == "faceform-wrap"


def test_the_executable_predicate_is_injectable(tmp_path):
    """Nothing here may depend on this machine having Wrap installed.
    Presence and identity are two injectable readings; a `present`
    answer with no readable bytes is REFUSED, not assumed."""
    pin = valid_pin(tmp_path, exe=Path("C:/Tools/Wrap/Wrap.exe"),
                    exe_sha256="a" * 64)
    absent = probe_one(pin, clean_registry(tmp_path), None,
                       exists=lambda p: False)
    present = probe_one(pin, clean_registry(tmp_path), None,
                        exists=lambda p: True, digest=lambda p: "a" * 64)
    unreadable = probe_one(pin, clean_registry(tmp_path), None,
                           exists=lambda p: True)
    assert absent.state is ToolState.ABSENT
    assert present.state is ToolState.INSTALLED_UNVERIFIED
    assert unreadable.state is ToolState.REFUSED
    assert any("could not be measured" in r for r in unreadable.reasons)


# ===========================================================================
# the probe installs nothing, buys nothing and reaches no network
# ===========================================================================

SOURCE = (REPO_ROOT / "factory" / "dcc" / "capabilities.py").read_text(
    encoding="utf-8")

FORBIDDEN_TOKENS = (
    "urlopen", "urllib", "httpx", "requests", "socket", "http.client",
    "winget", "choco", "pip install", "curl ", "webbrowser",
    "--accept", "--install", "--activate", "--license-key",
)

PATH_LOOKUP_TOKENS = ("shutil.which", "os.environ", "getenv", "os.defpath")


@pytest.mark.parametrize("token", FORBIDDEN_TOKENS)
def test_the_probe_module_cannot_install_or_reach_a_network(token):
    assert token not in SOURCE


@pytest.mark.parametrize("token", PATH_LOOKUP_TOKENS)
def test_the_probe_module_never_consults_the_system_path(token):
    assert token not in SOURCE


def test_the_probe_module_does_not_import_a_launcher_at_module_scope():
    """The default reader imports it inside the one function that needs
    it, so importing this module can never start anything."""
    assert re.search(r"^(import subprocess|from subprocess)", SOURCE,
                     re.MULTILINE) is None


# ===========================================================================
# a program that cannot report its version
# ===========================================================================

def test_a_configured_pin_may_declare_no_version_command(tmp_path):
    """version_args = [] with an empty pattern: identity is the digest,
    required_version is the label. A pattern beside no command is refused."""
    exe = fake_exe(tmp_path)
    pins = pins_file(tmp_path, configured=True, exe=str(exe),
                     required_version="1.2.0", version_args=(),
                     version_pattern="")
    pin = load_pins(pins)["faceform-wrap"]
    assert pin.version_args == () and pin.version_pattern == ""
    assert pin.required_version == "1.2.0"
    bad = pins_file(tmp_path, configured=True, exe=str(exe),
                    required_version="1.2.0", version_args=(),
                    version_pattern=WRAP_PATTERN)
    with pytest.raises(DccContractError, match="no version command"):
        load_pins(bad)


def test_a_pin_with_no_version_command_is_ready_on_digest_and_starts_nothing(tmp_path):
    pin = valid_pin(tmp_path, version_args=(), version_pattern="")
    calls = []
    observed = probe_one(pin, clean_registry(tmp_path), lambda argv: calls.append(argv))
    assert observed.state is ToolState.READY
    assert observed.observed_version is None
    assert calls == []
    assert any("stronger identity than a version string" in r for r in observed.reasons)
    wrong = valid_pin(tmp_path, version_args=(), version_pattern="", exe_sha256="0" * 64)
    refused = probe_one(wrong, clean_registry(tmp_path), lambda argv: calls.append(argv))
    assert refused.state is ToolState.REFUSED and calls == []
