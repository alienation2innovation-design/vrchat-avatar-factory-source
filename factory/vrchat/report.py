"""The readiness record: machine-readable, and secret-free by build.

Two things worth stating.

**Every observed version is observed.** Nothing in this record is copied
out of the pins. The pin says what is required and appears under
``required``; what the machine actually has appears under ``observed``.
When they agree that is a measurement, not a tautology.

**Credentials cannot get in.** Every value is passed through
``factory.generation.provenance.credential_shaped`` before it is
written, and anything that looks like a token, key or password is
replaced by a note saying what was dropped. A bootstrap talks to
installers and sign-in flows; the one thing its log must never contain
is the thing Gary typed into them.
"""
from __future__ import annotations

import json
from pathlib import Path

from factory.generation.provenance import credential_shaped
from factory.vrchat import unitycli
from factory.vrchat.state import utc_now

SCHEMA = "lb-env1-environment-readiness/1"


def scrub(value):
    """Recursively drop anything credential-shaped, wherever it sits.

    Reuses the AF-C1 detector rather than inventing a second opinion
    about what a secret looks like -- two different answers to that
    question is how one of them ends up wrong. It is shape-based: a
    URL carrying a query string, a bearer credential, a base64 data
    URI.

    THE CHECK IS ON EVERY VALUE, not only on dictionary values. The
    first version of this tested items as it walked a dict and then
    recursed into lists without testing them, so a signed URL sitting
    in an ``argv`` array or a captured stdout tail went straight
    through -- and this record is full of argv arrays and stdout tails.
    """
    reason = credential_shaped(value)
    if reason is not None:
        return f"<dropped: {reason}>"
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(item) for item in value]
    return value


def build_report(*, found: dict, pins: dict, summary: dict,
                 repo_root: Path, frozen: dict, state_dir: Path,
                 history: list, gate: dict | None,
                 executed: list) -> dict:
    unity = found["unity"]
    project = found["project"]
    packages = project.detail.get("packages", {}) or {}
    required = list(pins["project"]["required_packages"])

    report = {
        "schema": SCHEMA,
        "VRCHAT_ENVIRONMENT": summary["state"],
        "timestamp_utc": utc_now(),
        "pins": {
            "verified_utc": pins["verified_utc"],
            "verified_by": pins["verified_by"],
            "unity": pins["unity"]["version"],
            "unity_source": pins["unity"]["source"],
            "dotnet_sdk_major": pins["dotnet"]["sdk_major"],
            "vpm_source": pins["vpm"]["source"],
            "required_packages": required,
            "why_provenance": "a sanctioned session cannot reach the "
                              "network, so these pins were verified "
                              "against official documentation outside "
                              "Dev Mode and carry their source",
        },
        "observed": {
            "vcc": {"version": found["vcc"].version,
                    "path": found["vcc"].path,
                    "present": found["vcc"].present},
            "vcc_installer": {
                "path": found["vcc_installer"].path,
                "sha256": found["vcc_installer"].detail.get("sha256"),
                "bytes": found["vcc_installer"].detail.get("bytes"),
                "signature": found["vcc_installer"].detail.get("signature"),
            },
            # "path" alone stopped being the answer when the winning
            # route became `<dotnet> tool run vpm`. What is recorded is
            # the whole invocation, the pinned package it came from, and
            # every route Windows refused on the way -- because a
            # working route must not quietly erase an App Control
            # finding that is still true.
            "vpm_cli": {
                "version": found["vpm"].version,
                "path": found["vpm"].path,
                "mode": found["vpm"].detail.get("mode"),
                "invocation": found["vpm"].detail.get("invocation"),
                "manifest": found["vpm"].detail.get("manifest"),
                "pinned_package_id": pins["vpm"].get("package_id"),
                "pinned_version": pins["vpm"].get("version"),
                "package_source": pins["vpm"].get("package_source"),
                "attempts": found["vpm"].detail.get("attempts", []),
                "blocked_routes":
                    found["vpm"].detail.get("blocked_routes", []),
                "policy_blocked":
                    found["vpm"].detail.get("policy_blocked", False),
                "global_shim": found["vpm"].detail.get("global_shim"),
            },
            # The provenance the live failure went without. "path" is
            # the executable ACTUALLY chosen, not whichever one PATH
            # happened to offer first, and the candidate list beside it
            # is what makes that choice auditable instead of trusted.
            "dotnet_sdk": {
                "version": found["dotnet"].version,
                "path": found["dotnet"].path,
                "satisfied": found["dotnet"].satisfied,
                "dotnet_root": found["dotnet"].detail.get("dotnet_root"),
                "sdk_dir": found["dotnet"].detail.get("sdk_dir"),
                "selected_because":
                    found["dotnet"].detail.get("selected_because"),
                "candidates_examined":
                    found["dotnet"].detail.get("candidates_examined", []),
                "sdks_by_executable":
                    found["dotnet"].detail.get("examined", []),
            },
            # The state that used to be invisible. A step whose result
            # nothing observes is a step that can never finish, and
            # `vpm install templates` proved it: exit 0, verified, and
            # back on the next plan.
            "vpm_templates": {
                "state": found["templates"].detail.get("state"),
                "required": found["templates"].detail.get(
                    "required_template"),
                "satisfied": found["templates"].satisfied,
                "package_id": found["templates"].detail.get("package_id"),
                "version": found["templates"].version,
                "path": found["templates"].path,
                "installed": sorted(found["templates"].detail.get(
                    "installed_templates", {})),
                "why": found["templates"].detail.get("why"),
            },
            # Full provenance for an EXPERIMENTAL dependency: what was
            # pinned, what answered, and what its own help said it can
            # do. The derived commands are recorded beside the pin so a
            # reader can see they were read rather than invented.
            "unity_cli": {
                "state": found["unity_cli"].detail.get("state"),
                "satisfied": found["unity_cli"].satisfied,
                "version": found["unity_cli"].version,
                "path": found["unity_cli"].path,
                "pinned": found["unity_cli"].detail.get("pinned"),
                "winget": found["unity_cli"].detail.get("winget"),
                "candidates_examined":
                    found["unity_cli"].detail.get("candidates_examined",
                                                  []),
                "editor_command":
                    found["unity_cli"].detail.get("editor_command"),
                "module_command":
                    found["unity_cli"].detail.get("module_command"),
                "capabilities": _capability_summary(
                    found["unity_cli"].detail.get("capabilities")),
                "why": found["unity_cli"].detail.get("why"),
                # Observed, and deliberately NOT a precondition for
                # installing anything. Installing an editor needs no
                # licence; running one does.
                "licence": found["unity_cli"].detail.get("licence"),
            },
            "unity_hub": {
                "present": found["hub"].present,
                "path": found["hub"].path,
                "required": pins["hub"].get("required", False),
                "required_rationale":
                    pins["hub"].get("required_rationale"),
                "vpm_sees_editor":
                    found["unity"].detail.get("vpm_sees_editor"),
            },
            "unity_editor": {
                "version": unity.version,
                "path": unity.path,
                "android_build_support":
                    unity.detail.get("android_module"),
                "other_editors_present":
                    unity.detail.get("unsupported_editors_present", []),
                "note": "an editor other than the pin is never selected",
            },
            "project": {
                "path": project.path or str(
                    repo_root / pins["project"]["path"]),
                "template": pins["project"]["template"],
                "unity_version": project.version,
                "packages": {name: packages.get(name)
                             for name in required},
                "all_packages": packages,
                "resolution_state": (
                    "resolved" if project.satisfied
                    else project.detail.get("why", "not resolved")),
            },
        },
        "outstanding": {
            "steps": summary["outstanding_steps"],
            "human_gates": summary["outstanding_human_gates"],
            "blocking_reasons": summary["blocking_reasons"],
            "current_gate": gate,
        },
        "this_run": {"executed_steps": executed},
        "frozen_masters": frozen,
        "evidence": {
            "state_dir": str(state_dir),
            "checkpoint": str(state_dir / "state.json"),
            "log": str(state_dir / "bootstrap.log"),
            "report": str(state_dir / "environment.json"),
            "history_entries": len(history),
        },
    }
    return scrub(report)


def write_report(report: dict, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    path.write_text(payload, encoding="utf-8")
    return str(path)


def human_lines(report: dict) -> list[str]:
    """The bit Gary actually reads."""
    observed = report["observed"]
    out = [
        "",
        f"  VRCHAT_ENVIRONMENT = {report['VRCHAT_ENVIRONMENT']}",
        "",
        f"  VCC            {_v(observed['vcc']['version'])}"
        f"   {_p(observed['vcc']['path'])}",
        f"  VPM CLI        {_v(observed['vpm_cli']['version'])}"
        f"   {_p(observed['vpm_cli']['path'])}",
        *_vpm_notes(observed['vpm_cli']),
        # Path only when there is actually an SDK. Printing the dotnet
        # executable beside a blank version reads as "installed here",
        # and this machine's whole problem is a runtime with no SDK.
        f"  .NET SDK       {_v(observed['dotnet_sdk']['version'])}"
        f"   {_sdk_path(observed['dotnet_sdk'])}",
        *_dotnet_also_seen(observed['dotnet_sdk']),
        f"  Templates      {_templates_line(observed['vpm_templates'])}",
        f"  Unity CLI      {_v(observed['unity_cli']['version'])}"
        f"   {_p(observed['unity_cli']['path'])}",
        *_unity_cli_notes(observed['unity_cli']),
        *_licence_notes(observed['unity_cli'].get('licence')),
        f"  Unity Hub      "
        f"{'present' if observed['unity_hub']['present'] else '-'}"
        f"   {_p(observed['unity_hub']['path'])}",
        f"  Unity Editor   {_v(observed['unity_editor']['version'])}"
        f"   {_p(observed['unity_editor']['path'])}",
        f"  Android module "
        f"{_yesno(observed['unity_editor']['android_build_support'])}",
        f"  Project        {_p(observed['project']['path'])}",
        f"  com.vrchat.base    "
        f"{_v(observed['project']['packages'].get('com.vrchat.base'))}",
        f"  com.vrchat.avatars "
        f"{_v(observed['project']['packages'].get('com.vrchat.avatars'))}",
        "",
    ]
    outstanding = report["outstanding"]
    if outstanding["blocking_reasons"]:
        out.append("  BLOCKED, and not by anything this command can do:")
        for reason in outstanding["blocking_reasons"]:
            out.append(f"    - {reason}")
        out.append("")
    if outstanding["current_gate"]:
        gate = outstanding["current_gate"]
        out += [
            "  ONE THING TO DO:",
            f"    {gate['action']}",
            "",
            "  Then run the same command again. It resumes; it does not",
            "  start over.",
            "",
        ]
    elif outstanding["steps"]:
        out.append("  Still to do: " + ", ".join(outstanding["steps"]))
        out.append("")
    return out


def _capability_summary(caps) -> dict:
    """Which help pages answered, and what they named. Not the raw text.

    The raw pages are kept on the observation for debugging; the record
    carries the parsed shape, because a readiness record is meant to be
    read.
    """
    if not caps:
        return {}
    return {name: {"commands": page.get("commands", []),
                   "options": page.get("options", []),
                   "returncode": page.get("returncode")}
            for name, page in caps.items()}


def _licence_notes(licence) -> list:
    """The licence, and what it does and does not mean.

    An unreachable licensing client is reported as exactly that. It is
    never printed as "no licence", because it once was, and Gary was
    told to activate a licence he had already activated in Unity Hub.
    """
    if not licence:
        return []
    state = licence.get("state")
    out = [f"  Unity licence  {state}"]
    if state == "client_unavailable":
        out.append("                 the licensing CLIENT is "
                   "unreachable -- this is NOT a missing licence")
        for entry in (licence.get("diagnostics") or {}).get("logs", []):
            mark = "" if entry.get("exists") else "  (absent)"
            out.append(f"                 log: {entry['path']}{mark}")
    elif licence.get("why"):
        out.append(f"                 {licence['why'][:120]}")
    return out


def _unity_cli_notes(cli: dict) -> list:
    """What could and could not be derived -- never silently nothing."""
    out = []
    pinned = cli.get("pinned") or {}
    if cli.get("satisfied"):
        out.append(f"                 (pinned {pinned.get('package_id')} "
                   f"{pinned.get('winget_version')}, experimental)")
    elif cli.get("why"):
        out.append(f"                 {cli['why'][:160]}")
    for key, label in (("editor_command", "editor"),
                       ("module_command", "modules")):
        derived = cli.get(key) or {}
        if derived.get("argv"):
            out.append(f"                 {label}: "
                       f"{' '.join(derived['argv'])}")
        elif derived.get("why"):
            out.append(f"                 {label}: NOT DERIVED -- "
                       f"{derived['why'][:140]}")
    return out


def module_eula_lines(record: dict) -> list:
    """What an acceptance would cover, in Unity's words and no others.

    The CLI exposes no licence identity, no terms text and no URL --
    measured: a module dry run returns ids, names and download sizes and
    nothing else. So this prints Unity's own sentence, the modules the
    CLI resolved, and says plainly that the terms themselves are not
    ours to restate.
    """
    evidence = record.get("module_eula_required")
    if not evidence:
        return []
    subject = evidence.get("subject") or {}
    out = ["", "  UNITY MODULE LICENCE TERMS", ""]
    out.append("  Unity says:")
    # Normalised at render time as well as at capture time: a record
    # written by an earlier run may hold the wrapped, truncated form.
    out.append(f"    \"{unitycli.eula_message(evidence.get('message'))}\"")
    out.append("")
    modules = subject.get("modules") or []
    if modules:
        out.append(f"  Accepting covers these {len(modules)} modules:")
        for module in modules:
            size = module.get("bytes") or 0
            out.append(f"    {module.get('id'):<36} "
                       f"{size / 1024 / 1024:8.0f} MB  "
                       f"{module.get('name', '')}")
        total = subject.get("total_bytes") or 0
        out.append(f"    {'total':<36} {total / 1024 / 1024:8.0f} MB")
        out.append("")
    if subject.get("note"):
        out.append(f"  {subject['note']}")
        out.append("")
    return out


def _templates_line(templates: dict) -> str:
    """State first, because "not installed" and "cannot tell" differ."""
    state = templates.get("state") or "unknown"
    if templates.get("satisfied"):
        return (f"{state}   {templates.get('required')} "
                f"{_v(templates.get('version'))} "
                f"({templates.get('package_id')})")
    installed = templates.get("installed") or []
    seen = f"   saw {installed}" if installed else ""
    return f"{state}{seen}"


def _vpm_notes(vpm: dict) -> list:
    """How vpm is run, and what Windows would not run.

    Silence here is what let a blocked executable read as a missing
    one. If App Control refused something, it is on the summary Gary
    reads, not only in the JSON underneath it.
    """
    out = []
    mode = vpm.get("mode")
    if mode:
        out.append(f"                 (via {mode}"
                   f"{_pinned_suffix(vpm)})")
    for route in vpm.get("blocked_routes", []):
        code = route.get("winerror")
        code_text = f"WinError {code}" if code else "refused"
        out.append(f"                 BLOCKED by App Control "
                   f"({code_text}): {route.get('attempted')}")
    return out


def _pinned_suffix(vpm: dict) -> str:
    package = vpm.get("pinned_package_id")
    version = vpm.get("pinned_version")
    return f", {package} {version}" if package and version else ""


def vpm_check_lines(record: dict) -> list:
    """The live probe, as something a person can read in one screen."""
    out = ["", f"  VPM_EXECUTION = {record.get('VPM_EXECUTION')}", ""]
    pinned = record.get("pinned", {})
    out.append(f"  pinned      {pinned.get('package_id')} "
               f"{pinned.get('version')}")
    manifest = record.get("manifest", {})
    out.append(f"  manifest    {manifest.get('path')}"
               f"   sha256 {(manifest.get('sha256') or '-')[:16]}")
    dotnet = record.get("dotnet", {})
    out.append(f"  dotnet      {_v(dotnet.get('version'))}"
               f"   {_p(dotnet.get('path'))}")
    out.append("")
    for check in record.get("checks", []):
        mark = "PASS" if check.get("ok") else "FAIL"
        out.append(f"  [{mark}] {check['check']:<14} rc="
                   f"{check.get('returncode')}")
        out.append(f"         {' '.join(check.get('argv', []))}")
        if check.get("cwd"):
            out.append(f"         in {check['cwd']}")
        blocked = check.get("blocked")
        if blocked:
            out.append(f"         REFUSED: {blocked.get('attempted')}")
            out.append(f"         WinError {blocked.get('winerror')}"
                       f"  {blocked.get('windows_message', '')[:120]}")
            out.append(f"         source: {blocked.get('source')}")
    if record.get("vpm_version"):
        out.append("")
        out.append(f"  vpm --version -> {record['vpm_version']}")
    if record.get("why"):
        out.append("")
        out.append(f"  {record['why']}")
    fallback = record.get("fallback")
    if fallback:
        out.append("")
        out.append(f"  fallback considered: {fallback.get('considered')}")
        out.append(f"  {fallback.get('verdict')}")
    if record.get("refusals"):
        out.append("")
        for reason in record["refusals"]:
            out.append(f"  refused: {reason}")
    if record.get("next_action"):
        out.append("")
        out.append(f"  NEXT: {record['next_action']}")
    out.append("")
    return out


def _dotnet_also_seen(sdk: dict) -> list:
    """Name the dotnets that were examined and lost, when there were any.

    A single line, and only when it carries information: silence here
    once meant a runtime-only Program Files install was quietly chosen
    over a working SDK nobody could see had been found.
    """
    others = [entry["exe"] for entry in sdk.get("sdks_by_executable", [])
              if entry["exe"] != sdk.get("path")]
    if not others:
        return []
    return [f"                 (also examined: {', '.join(others)})"]


def _sdk_path(sdk: dict) -> str:
    """The path only when there is actually an SDK.

    Printing the dotnet executable beside a blank version reads as
    "installed here", and a runtime with no SDK is exactly the state
    that blocked this machine.
    """
    return _p(sdk["path"]) if sdk.get("version") else ""


def _v(value) -> str:
    return f"{value:<18}" if value else f"{'-':<18}"


def _p(value) -> str:
    return str(value) if value else ""


def _yesno(value) -> str:
    if value is None:
        return "unknown"
    return "yes" if value else "NO (Quest pipeline will need it)"
