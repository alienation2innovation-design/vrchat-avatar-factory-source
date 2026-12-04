"""Turn what was observed into what to do. A pure function.

No subprocess, no filesystem, no clock. Give it a dict of
:class:`~factory.vrchat.probe.Found` and the pins, and it returns the
ordered steps that are still outstanding. That is what makes the whole
matrix -- clean machine, partial machine, already-correct machine,
incompatible Unity, broken packages -- testable without installing
anything.

ORDER IS NOT ARBITRARY. Everything that needs no administrator comes
first: the per-user .NET SDK, the vpm global tool, the templates. Only
then the three that raise UAC, and the editor last because it is the
one that can also stop on a licence dialog. A bootstrap that asked for
elevation first would make Gary approve a dialog before finding out the
run was going to stop anyway.
"""
from __future__ import annotations

from pathlib import Path

from factory.vrchat import probe as probes
from factory.vrchat import steps as step_defs
from factory.vrchat import unitycli


def _needs_winget_for_dotnet(found: dict) -> bool:
    """Has the per-user script already been tried and not worked?

    A machine where a per-user dotnet exists -- under
    %LOCALAPPDATA%\\Microsoft\\dotnet, where dotnet-install.ps1 puts
    it on Windows, or under %USERPROFILE%\\.dotnet -- but which still
    reports no matching SDK has had the script run without the result
    we need, so retrying it would loop. Fall back to winget instead.
    """
    detail = found["dotnet"].detail
    return bool(detail.get("per_user_attempted"))


def _vpm_call(found: dict, repo_root: Path) -> "step_defs.VpmCall":
    """How the OBSERVED machine can run vpm, as one value.

    Taken from the probe's winning invocation rather than rebuilt here,
    because the two must never be able to disagree: the probe proved a
    route works by running it, and this is that exact route.
    """
    vpm = found["vpm"]
    prefix = probes.vpm_prefix(vpm)
    if vpm.satisfied and prefix:
        return step_defs.VpmCall(prefix=prefix,
                                 cwd=probes.vpm_cwd(vpm), usable=True)
    # Nothing can run vpm yet. The bare name is a placeholder for a plan
    # that is only being displayed -- the restore step comes first, and
    # execution re-plans after every step, so this argv is never run.
    return step_defs.VpmCall(prefix=("vpm",), cwd=str(repo_root),
                             usable=False)


def licence_gate(found: dict) -> tuple:
    """Which gate, if any, stands in front of LAUNCHING the Editor.

    Never in front of installing one. The old design put
    `unity_licence` on the editor INSTALL step, and because execution
    stops before running any step that carries a gate, the machine
    deadlocked: editor absent -> licence gate -> editor absent, forever,
    with zero steps executed.

    Returns (gate, why). A gate of None means carry on.
    """
    cli = found["unity_cli"]
    licence = (cli.detail.get("licence") or {}) if cli.satisfied else {}
    state = licence.get("state", unitycli.LICENCE_UNKNOWN)

    if state == unitycli.LICENCE_VALID:
        return None, licence.get("why", "a licence is active")
    if state == unitycli.LICENCE_NONE:
        return step_defs.GATE_UNITY_LICENCE, licence.get("why", "")
    if state == unitycli.LICENCE_UNAUTHENTICATED:
        return step_defs.GATE_UNITY_ACCOUNT, licence.get("why", "")
    if state == unitycli.LICENCE_CLIENT_UNAVAILABLE:
        # A DIFFERENT gate, deliberately. Telling Gary to activate a
        # licence he activated in Unity Hub last week would be the
        # wrong instruction confidently delivered.
        return step_defs.GATE_UNITY_LICENSING_CLIENT, licence.get(
            "why", "")
    # unsupported / unknown: not observable, and an unobservable licence
    # is not a reason to stop. The Editor itself will say so when it
    # runs, and that is a better messenger than a guess here.
    return None, licence.get(
        "why", "licence state is not observable through this CLI")


def _apply_module_eula_gate(steps: list, pins: dict,
                            module_eula) -> list:
    """Unity asked for licence terms. Stop and say so, once.

    Not another install that will be refused the same way: Unity told us
    exactly what it wants, we recorded it, and running the command again
    without consent would only reproduce the refusal.

    Consent lifts the gate. `accept_module_eula` comes either from the
    per-run `--accept-module-eula` flag or from the pin, and either way
    it is a decision Gary made rather than one this code made for him.
    """
    if not module_eula or pins["unity"].get("accept_module_eula"):
        return steps
    gated = []
    for step in steps:
        if step.id in ("unity-editor-repair", "unity-android-module"):
            step = step_defs.replace(
                step, human_gate=step_defs.GATE_UNITY_MODULE_EULA,
                detail={**step.detail, "module_eula": module_eula})
        gated.append(step)
    return gated


def _apply_licence_gate(steps: list, found: dict) -> list:
    """Put the gate on the first step that launches the Editor."""
    gate, why = licence_gate(found)
    if gate is None:
        return steps
    out = []
    for step in steps:
        if step.launches_editor and step.human_gate is None:
            step = step_defs.replace(step, human_gate=gate,
                                     detail={**step.detail,
                                             "licence_gate_why": why})
        out.append(step)
    return out


def _hub_needed(pins: dict, found: dict) -> bool:
    """Is Unity Hub actually required, or only historically expected?

    NOT REQUIRED BY DEFAULT, and that is a decision rather than an
    omission. Unity CLI installs editors and modules on its own, so the
    Hub is no longer on the path to a built avatar, and its own CLI is
    deprecated from Hub 3.18.0 onward. Keeping it because the old VPM
    path expected it would be keeping a UAC prompt and a download for
    nothing.

    It survives as a REPAIR, for one measured condition: the pinned
    editor is on disk and VPM cannot see it. VPM finds editors through
    the Hub's registry, so in that state installing the Hub is the
    actual fix rather than a ritual.
    """
    hub = found["hub"]
    unity = found["unity"]
    if hub.satisfied:
        return False
    if pins["hub"].get("required"):
        return True
    return bool(unity.satisfied
                and unity.detail.get("vpm_sees_editor") is False)


def _editor_steps(pins: dict, found: dict) -> list:
    """The editor, or a refusal that names what the CLI would not say."""
    cli = found["unity_cli"]
    if not cli.satisfied or not cli.path:
        return []                      # the CLI install comes first
    derived = cli.detail.get("editor_command") or {}
    if not derived.get("argv"):
        return []                      # blocking_reasons explains it
    return [step_defs.install_unity_via_cli(pins, derived["argv"],
                                            cli.path)]


def _module_steps(pins: dict, found: dict, repo_root) -> list:
    """Android support -- or the repair that has to come first.

    An editor whose `modules.json` was never written cannot take
    `install-modules`: there is no list for it to read. That is a
    REPAIR, not a reinstall, and it is a different step so the planner
    can never mistake one for the other and loop.
    """
    cli = found["unity_cli"]
    if not cli.satisfied or not cli.path:
        return []

    derived = cli.detail.get("module_command") or {}
    if derived.get("argv"):
        return [step_defs.install_modules_via_cli(pins, derived["argv"],
                                                  cli.path)]

    if derived.get("needs_repair"):
        repair = cli.detail.get("editor_repair") or {}
        if repair.get("argv"):
            # Somewhere the elevated shell can write, that this process
            # can read afterwards. Without it an elevated failure comes
            # back as a bare exit code and nothing else.
            evidence = (Path(repo_root) / pins["state"]["dir"]
                        / "elevated")
            return [step_defs.repair_unity_editor(
                pins, repair["argv"], cli.path,
                reason=repair.get("reason", ""),
                elevated=bool(repair.get("needs_elevation")),
                capture=(str(evidence / "unity-editor-repair.out"),
                         str(evidence / "unity-editor-repair.err")))]
    return []


def plan_steps(found: dict, pins: dict, repo_root: Path, *,
               history=(), module_eula=None) -> list:
    """The outstanding steps, in the order they must happen."""
    project_dir = str(repo_root / pins["project"]["path"])
    out: list = []

    dotnet = found["dotnet"]
    vpm = found["vpm"]
    templates = found["templates"]
    unity_cli = found["unity_cli"]
    unity = found["unity"]
    vcc = found["vcc"]
    installer = found["vcc_installer"]
    project = found["project"]

    # --- no administrator required -----------------------------------
    if not dotnet.satisfied:
        out.append(step_defs.install_dotnet_sdk(
            pins, use_winget=_needs_winget_for_dotnet(found)))

    # One VpmCall, derived once from the observation, handed to every
    # step that needs it. Deriving it per-step is how a stale path gets
    # into one argv and not another.
    call = _vpm_call(found, repo_root)

    if not vpm.satisfied:
        out.append(step_defs.restore_vpm(
            pins, dotnet.path if dotnet.satisfied else None,
            str(repo_root)))

    # GATED ON TEMPLATE STATE, which is what the step actually changes.
    #
    # This used to read `if not project.present`, and that is the whole
    # bug: `vpm install templates` succeeded, verified, and came back on
    # the next plan, because installing templates does not create a
    # project. A step must be gated on its own postcondition or it can
    # never finish.
    #
    # The project condition stays as a second guard, for the reason it
    # was written: on an already-correct machine, reinstalling templates
    # would be a change made for no reason, and rerunning when READY
    # must change nothing.
    if not templates.satisfied and not project.present:
        out.append(step_defs.install_templates(pins, call))

    # --- Unity infrastructure, through Unity's own CLI ---------------
    #
    # The division of labour, stated once: VPM owns everything
    # VRChat-specific -- templates, project creation and registration,
    # com.vrchat.base / com.vrchat.avatars, resolution. Unity CLI owns
    # Unity infrastructure -- editors and modules. Neither is asked to
    # do the other's job, and Unity Hub is no longer on the path at all
    # unless it is needed as a repair.
    if not unity_cli.satisfied:
        out.append(step_defs.install_unity_cli(pins))

    # --- these raise UAC ---------------------------------------------
    if _hub_needed(pins, found):
        if unity_cli.satisfied and unity_cli.path:
            out.append(step_defs.install_hub_via_cli(pins,
                                                     unity_cli.path))
        else:
            out.append(step_defs.install_hub(pins, call))

    if not unity.satisfied:
        out.extend(_editor_steps(pins, found))
    elif not unity.detail.get("android_module", True):
        # The right editor, without the module the Quest pipeline needs.
        out.extend(_module_steps(pins, found, repo_root))

    if not vcc.satisfied:
        if installer.satisfied and installer.path:
            out.append(step_defs.install_vcc(pins, installer.path))
        # No installer, no step. The planner never invents a download.

    # --- the project --------------------------------------------------
    if not project.present:
        nested = project.detail.get("nested") or {}
        if nested.get("adoptable"):
            # There is already a real project one level down. Move it
            # into place; do not download 1.7 GB again to replace
            # something that works.
            out.append(step_defs.adopt_nested_project(pins, project_dir))
        else:
            out.append(step_defs.create_project(pins, call, project_dir))
            out.append(step_defs.resolve_project(pins, call,
                                                 project_dir))
    elif not project.satisfied:
        # Present but wrong. If the Unity version is wrong that is a
        # refusal, not something to resolve away; if packages are
        # missing or broken, resolving is exactly the repair.
        if project.version and project.version != pins["unity"]["version"]:
            pass                        # blocking_reasons() reports it
        else:
            out.append(step_defs.resolve_project(
                pins, call, project_dir))

    return _apply_licence_gate(
        _apply_module_eula_gate(out, pins, module_eula), found)


def deferred_steps(found: dict, pins: dict) -> list:
    """Work that is known to be needed but cannot be described yet.

    Not blocked, and not planned either. The editor and module commands
    are derived from Unity CLI's own `--help`, so on a machine without
    the CLI there is nothing honest to print as an argv. Leaving them
    silently out of the plan would read as "not needed"; inventing a
    command would be the guess this whole design refuses.

    So they are listed as deferred, with the reason. Execution re-plans
    after every step, so they become real steps inside the same run once
    the CLI is installed.
    """
    out: list = []
    cli = found["unity_cli"]
    unity = found["unity"]

    if cli.satisfied:
        # The CLI is here. The one thing that can still be deferred is
        # the module list, which this build refuses to produce until the
        # editor exists -- measured:
        #     install <v> --list-components
        #     {"success": false,
        #      "message": "Editor <v> is not installed."}
        editor = cli.detail.get("editor_command") or {}
        if (not unity.satisfied and not editor.get("argv")
                and (editor.get("resolution") or {}).get(
                    "consulted") is False):
            out.append({
                "id": "unity-editor",
                "title": f"install Unity {pins['unity']['version']}",
                "why": "whether the CLI can resolve this version is "
                       "undetermined until the release catalog is "
                       "consulted, which a session does not do",
            })
        modules = cli.detail.get("module_command") or {}
        # Work already done is neither deferred nor needed. The module
        # command can still read as deferred once Android is installed,
        # because it describes the CLI list rather than the editor.
        if (modules.get("state") == unitycli.MODULES_DEFERRED
                and not unity.detail.get("android_module")):
            out.append({
                "id": "unity-android-module",
                "title": "add Android Build Support",
                # The CLI's own reason, not a remembered one: the ids
                # can be unknown because the editor is absent, or
                # because a session declined to consult the catalog,
                # and those call for different responses.
                "why": modules.get("why") or (
                    "its module ids come from the Unity CLI, which "
                    "has not been asked yet"),
            })
        return out

    if not unity.satisfied:
        out.append({
            "id": "unity-editor",
            "title": f"install Unity {pins['unity']['version']}",
            "why": "its command is derived from `unity install --help`, "
                   "and the Unity CLI is not installed yet",
        })
    elif not unity.detail.get("android_module", True):
        out.append({
            "id": "unity-android-module",
            "title": "add Android Build Support",
            "why": "its module ids come from "
                   "`unity install-modules --help`, and the Unity CLI "
                   "is not installed yet",
        })
    return out


def blocking_reasons(found: dict, pins: dict) -> list[str]:
    """States no command in the plan can fix. Fail closed, name it.

    These are not "not installed yet" -- the plan handles those. These
    are contradictions: a project pinned to the wrong editor, an
    installer that will not verify. Reporting them as BLOCKED with the
    reason is the honest answer; quietly carrying on is not.
    """
    reasons: list[str] = []

    project = found["project"]
    wanted_unity = str(pins["unity"]["version"])
    if (project.present and project.version
            and project.version != wanted_unity):
        reasons.append(
            f"the project at {project.path} is on Unity "
            f"{project.version}, but the pin is {wanted_unity}. Upgrading "
            f"a project across editors is not a bootstrap decision.")

    vcc = found["vcc"]
    installer = found["vcc_installer"]
    if not vcc.satisfied and not installer.satisfied:
        reasons.append(
            "the VRChat Creator Companion is not installed and no "
            f"installer matching {pins['vcc']['installer_glob']} was "
            f"found in {installer.detail.get('searched', {}).get('dir')}")

    # The Unity CLI is present and its help would not answer. This is a
    # blocking reason rather than a silent omission, because the
    # alternative -- guessing a flag on an experimental CLI -- fails
    # halfway through an install with an error about something else.
    cli = found["unity_cli"]
    unity = found["unity"]
    if cli.satisfied and not unity.satisfied:
        editor = cli.detail.get("editor_command") or {}
        undetermined = (editor.get("resolution") or {}).get(
            "consulted") is False
        if not editor.get("argv") and not undetermined:
            reasons.append(
                f"Unity CLI {cli.version} is installed, but the editor "
                f"install command could not be derived from its own "
                f"output: {editor.get('why')}")
    management = unity.detail.get("management") or {}
    if unity.satisfied and management.get("state") == "incomplete":
        repair = (cli.detail.get("editor_repair") or {}) \
            if cli.satisfied else {}
        if cli.satisfied and not repair.get("argv"):
            reasons.append(
                f"Unity {unity.version} is installed but Unity has no "
                f"module metadata for it, and the repair could not be "
                f"derived: "
                f"{repair.get('why') or management.get('why')}")

    if cli.satisfied and unity.satisfied and not unity.detail.get(
            "android_module", True):
        modules = cli.detail.get("module_command") or {}
        # DEFERRED IS NOT BLOCKED. Before the editor exists this build
        # answers `"Editor <v> is not installed."` to --list-components,
        # which is an ordering fact that resolves itself one step later.
        # Only a genuine refusal belongs here.
        if (not modules.get("argv")
                and not modules.get("needs_repair")
                and modules.get("state") != unitycli.MODULES_DEFERRED):
            reasons.append(
                f"Unity {unity.version} has no Android module, and the "
                f"module command could not be derived from Unity CLI's "
                f"own output: {modules.get('why')}")
    if cli.detail.get("state") == "version_mismatch":
        reasons.append(cli.detail.get("why", "Unity CLI version mismatch"))
    if cli.detail.get("state") == "blocked":
        reasons.append(
            f"Windows App Control refused to run the Unity CLI at "
            f"{cli.path}; the Avatar Factory will not weaken the policy")

    signature = installer.detail.get("signature")
    if signature is not None and not signature.get("trusted"):
        reasons.append(
            f"the VCC installer's Authenticode signature is "
            f"{signature.get('Status', 'unverified')}, not Valid. An "
            f"unsigned or altered installer is never run.")

    return reasons


def summarise(found: dict, plan: list, reasons: list[str]) -> dict:
    """One place that decides READY, and on what evidence."""
    outstanding_gates = sorted({s.human_gate for s in plan
                                if s.human_gate})
    ready = not plan and not reasons
    return {
        "ready": ready,
        "state": "READY" if ready else "BLOCKED",
        "outstanding_steps": [s.id for s in plan],
        "outstanding_human_gates": outstanding_gates,
        "blocking_reasons": reasons,
        "components": {name: f.as_dict() for name, f in found.items()},
    }
