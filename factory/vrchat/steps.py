"""What a bootstrap step IS. Data, not control flow.

A step knows its id, why it exists, what to run, whether Windows will
raise a UAC prompt, whether a human must do something no command can do,
and which probe proves it worked afterwards.

THE DISTINCTION THAT DECIDES THE WHOLE USER EXPERIENCE:

  elevation   Windows shows a UAC dialog, Gary clicks Yes, and the
              command carries on in the same run. NOT a stopping point.
              An installer that prompts is a prompt, not a gate.

  human_gate  Something no command line can supply: a Unity licence
              activation, a Unity or VRChat account sign-in, an MFA
              code. THIS is a stopping point -- the checkpoint is
              written first, one action is printed, and the same command
              resumes next time.

Getting that boundary wrong in either direction is the classic failure.
Treat UAC as a gate and Gary is asked to do something he was already
being asked; treat a licence dialog as a prompt and the run hangs
forever on an invisible window.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from factory.vrchat import unitycli

#: Human gates, by the only names this code uses for them.
GATE_UNITY_LICENCE = "unity_licence"
#: NOT a licence gate. "The licensing client cannot be reached" and
#: "you have no licence" are different problems with different actions,
#: and telling Gary to activate a licence he had already activated is
#: how the first one gets mistaken for the second.
GATE_UNITY_LICENSING_CLIENT = "unity_licensing_client"
#: Module licence terms -- Android SDK/NDK and OpenJDK. A consent
#: decision, and therefore Gary's, which is why it is a gate and not a
#: flag this code sets for him.
GATE_UNITY_MODULE_EULA = "unity_module_eula"
GATE_UNITY_ACCOUNT = "unity_account"
GATE_VRCHAT_ACCOUNT = "vrchat_account"

GATE_ACTIONS = {
    GATE_UNITY_LICENCE:
        "Open Unity Hub, sign in, and activate a Unity licence "
        "(Personal is fine). Then run the same bootstrap command again.",
    GATE_UNITY_MODULE_EULA:
        "Unity will not install Android support until its module "
        "licence terms are accepted. Read what Unity presents for "
        "these modules, and if you accept, run "
        "`.\\af-vrchat.cmd bootstrap --accept-module-eula` -- that "
        "passes Unity's own --accept-eula for that one run only. "
        "Nothing here accepts anything on your behalf, and the "
        "accept_module_eula pin stays false.",
    GATE_UNITY_LICENSING_CLIENT:
        "Unity's licensing CLIENT could not be reached -- this is not a "
        "missing licence, and a licence already activated in Unity Hub "
        "is still there. Open Unity Hub once to start the client, then "
        "run the same bootstrap command again. The readiness record "
        "names Unity's own licensing logs if it keeps happening.",
    GATE_UNITY_ACCOUNT:
        "Open Unity Hub and sign in with a Unity account, then run the "
        "same bootstrap command again.",
    GATE_VRCHAT_ACCOUNT:
        "Sign in to VRChat in the Creator Companion, then run the same "
        "bootstrap command again.",
}


@dataclass(frozen=True)
class VpmCall:
    """How to invoke vpm, as one value instead of a bare path.

    A path alone stopped being enough the moment the preferred route
    became `<dotnet> tool run vpm`: that is four argv entries and a
    working directory, and any step that kept only the first of them
    would silently run the dotnet host with no arguments.

    `usable` is false when nothing on the machine can run vpm yet, and
    then `argv` falls back to the bare command name -- good enough for a
    plan that is only being displayed, and never reached by execution,
    because the planner puts the restore step first.
    """

    prefix: tuple[str, ...] = ("vpm",)
    cwd: str | None = None
    usable: bool = False

    def argv(self, *args) -> tuple[str, ...]:
        return self.prefix + tuple(str(a) for a in args)


@dataclass(frozen=True)
class Step:
    id: str
    title: str
    why: str
    argv: tuple[str, ...] = ()
    requires_elevation: bool = False
    human_gate: str | None = None
    verifies: str = ""
    #: Steps whose absence makes this one impossible.
    needs: tuple[str, ...] = ()
    #: Does this step actually LAUNCH the Unity Editor?
    #:
    #: This is what decides where the licence gate goes. Installing an
    #: editor needs no licence -- Unity's CLI downloads and installs on
    #: its own. Running one does. So the gate is attached by the planner
    #: to steps that set this, and to nothing else.
    #:
    #: No step in the bootstrap sets it today: creating and resolving a
    #: VPM project copies a template and resolves packages without ever
    #: starting Unity. The first step that will is the FBX import in
    #: LB-UNITY1, and it inherits the gate by setting this flag.
    launches_editor: bool = False
    #: Where to run it. Not decoration: the .NET SDK finds a local tool
    #: manifest by walking UP from the working directory, so a step that
    #: does not say where it runs is a step that may restore or invoke
    #: the wrong pinned version.
    cwd: str | None = None
    #: How long this step is allowed to take, in seconds.
    #:
    #: `None` means the runner's PROBE budget, which is five minutes and
    #: is right for a question. A step that downloads gigabytes says so
    #: here, because the alternative is what happened on 2026-08-31: the
    #: Unity Editor install was killed twice at exactly 300 seconds with
    #: 2.8 GB still to fetch, by this repo's own wrapper.
    timeout: float | None = None
    #: Should its output be streamed and heartbeated rather than
    #: swallowed until the end? Forty minutes of silence is
    #: indistinguishable from a hang.
    stream: bool = False
    #: An internal repair to perform instead of running a command.
    #: Named rather than a callable so a Step stays serialisable, and so
    #: the plan can be printed and checkpointed like any other.
    action: str | None = None
    #: A postcondition finer than "the component is satisfied", as
    #: (component, detail key).
    #:
    #: `verifies="unity"` is useless for the Android module step: the
    #: editor is ALREADY satisfied when that step runs, so it would be
    #: marked verified while achieving nothing, be re-planned, and trip
    #: the loop guard -- the `vpm-templates` defect one step further on.
    #: What changed is a detail of the component, so that is what is
    #: checked.
    verifies_detail: tuple[str, str] | None = None
    #: Extra facts for the report and the log.
    detail: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "why": self.why,
            "argv": list(self.argv),
            "requires_elevation": self.requires_elevation,
            "human_gate": self.human_gate,
            "verifies": self.verifies,
            "needs": list(self.needs),
            "cwd": self.cwd,
            "launches_editor": self.launches_editor,
            "timeout": self.timeout,
            "stream": self.stream,
            "action": self.action,
            "verifies_detail": (list(self.verifies_detail)
                                if self.verifies_detail else None),
            "detail": dict(self.detail),
        }


def _project_name(pins: dict) -> str:
    """The project's own directory name, taken from the pinned path.

    Derived rather than written twice. A name and a path that can
    disagree eventually will, and the way it shows up is a project
    created somewhere nobody is looking.
    """
    return Path(str(pins["project"]["path"])).name


#: Internal repairs -- work that is a filesystem operation rather than a
#: command. They are still STEPS: planned, logged, verified by the same
#: re-probe as everything else, and recorded in the checkpoint. Doing
#: them quietly outside the state machine would buy a few lines and lose
#: every guarantee the machine exists to provide.
ACTION_ADOPT_NESTED = "adopt-nested-project"


def adopt_nested_project(pins: dict, project_dir: str) -> Step:
    """Move a project VPM created one level too deep into place.

    A repair, not a recreation. The nested project is real: correct
    editor version, resolved `com.vrchat.base` and `com.vrchat.avatars`,
    the whole VRChat SDK on disk. Deleting 1.7 GB of working project and
    downloading it again because a path was wrong would be vandalism
    dressed as tidiness.
    """
    name = _project_name(pins)
    return Step(
        id="project-adopt",
        title=f"adopt the project VPM created at {name}/{name}",
        why="a previous run passed the full project path to `vpm new "
            "-p`, which takes the PARENT, so the project was built one "
            "level too deep; it is valid and is moved into place rather "
            "than rebuilt",
        action=ACTION_ADOPT_NESTED,
        verifies="project",
        timeout=budget(pins, "step"),
        detail={"from": str(Path(project_dir) / name),
                "to": project_dir},
    )


def budget(pins: dict, kind: str) -> float | None:
    """A named execution budget from the pins, in seconds.

    Named rather than numeric at the call site, so that "this is an
    install" is what a step declares, and how long an install may take
    is a decision recorded once, with its evidence, in
    config/vrchat-environment.toml.
    """
    timeouts = pins.get("timeouts") or {}
    value = timeouts.get(f"{kind}_seconds")
    return float(value) if value else None


def replace(step: Step, **changes) -> Step:
    """A copy of a step with fields changed. Steps are frozen."""
    import dataclasses

    return dataclasses.replace(step, **changes)


def install_dotnet_sdk(pins: dict, *, use_winget: bool) -> Step:
    """Prefer the per-user script; winget is the fallback.

    ``dotnet-install.ps1`` is Microsoft's own installer and puts the SDK
    under the user profile, so it needs no administrator at all. That is
    worth reaching for first: every step that avoids UAC is one fewer
    dialog between Gary and a working environment.
    """
    dotnet = pins["dotnet"]
    if use_winget:
        return Step(
            id="dotnet-sdk",
            title=f"install the .NET {dotnet['sdk_major']} SDK (winget)",
            why="the VPM CLI is a dotnet global tool and needs the SDK; "
                "this machine has only the .NET runtime",
            argv=("winget", "install", "--exact", "--id",
                  str(dotnet["winget_id"]), "--source", "winget",
                  "--accept-package-agreements",
                  "--accept-source-agreements"),
            timeout=budget(pins, "install"),
            stream=True,
            requires_elevation=True,
            verifies="dotnet",
            detail={"source": dotnet["source"],
                    "publisher": "Microsoft (official winget package)"},
        )
    script = str(dotnet["install_script_url"])
    command = (
        "$ErrorActionPreference='Stop';"
        "[Net.ServicePointManager]::SecurityProtocol="
        "[Net.SecurityProtocolType]::Tls12;"
        f"$s=Join-Path $env:TEMP 'dotnet-install.ps1';"
        f"Invoke-WebRequest -UseBasicParsing -Uri '{script}' -OutFile $s;"
        f"& $s -Channel {dotnet['sdk_major']}.0"
    )
    return Step(
        id="dotnet-sdk",
        title=f"install the .NET {dotnet['sdk_major']} SDK (per user)",
        why="the VPM CLI is a dotnet global tool and needs the SDK; "
            "this machine has only the .NET runtime",
        argv=("powershell", "-NoProfile", "-NonInteractive", "-Command",
              command),
        timeout=budget(pins, "install"),
        stream=True,
        requires_elevation=False,
        verifies="dotnet",
        detail={"source": dotnet["source"],
                "installer": script,
                # Where the script ACTUALLY puts it on Windows, read
                # off its own output on this machine -- not the
                # ~/.dotnet this once said, which is the Linux
                # default and was never true here.
                "scope": "per-user (%LOCALAPPDATA%\\Microsoft\\dotnet), "
                         "no UAC"},
    )


def restore_vpm(pins: dict, dotnet_path: str | None,
                repo_root: str) -> Step:
    """`dotnet tool restore` -- the repo's own pinned VPM, not a global one.

    This used to be `dotnet tool install --global vrchat.vpm.cli`. That
    command SUCCEEDED on Gary's machine, exit 0, version 0.1.28 -- and
    what it produced could not be run. A global install writes a patched
    copy of Microsoft's apphost to %USERPROFILE%\\.dotnet\\tools\\vpm.exe;
    patching the bytes breaks the signature, and Windows App Control
    refused to launch it (Code Integrity event 3077, policy
    {0283ac0f-fff1-49ae-ada1-8a933130cad6}).

    A LOCAL tool builds no apphost. The SDK reads the package's own
    DotnetToolSettings.xml -- `Runner="dotnet"`, `EntryPoint="vpm.dll"` --
    and runs the DLL through the dotnet host that App Control already
    allows. Same official tool, same official install mechanism, one
    fewer unsigned executable.

    Restore is deterministic because `.config/dotnet-tools.json` pins the
    exact version, and it runs from the repo root because that is the
    directory the SDK searches upward from to find that manifest.
    """
    exe = dotnet_path or "dotnet"
    vpm = pins["vpm"]
    return Step(
        id="vpm-cli",
        title=f"restore the pinned VRChat VPM CLI "
              f"({vpm['package_id']} {vpm['version']})",
        why="VRChat's supported command line for automation; installed "
            "as a repo-owned local tool so no unsigned apphost is "
            "created for Windows App Control to refuse",
        argv=(exe, "tool", "restore"),
        cwd=repo_root,
        timeout=budget(pins, "step"),
        requires_elevation=False,
        verifies="vpm",
        needs=("dotnet",),
        detail={"source": vpm["source"],
                "package_id": vpm["package_id"],
                "version": vpm["version"],
                "package_source": vpm.get("package_source"),
                "manifest": vpm.get("manifest"),
                "scope": "repo-local dotnet tool, no UAC, no apphost"},
    )


def install_templates(pins: dict, vpm: "VpmCall") -> Step:
    """`vpm install templates`, and then PROVE it.

    This step used to declare `verifies=""`, which made "it worked" mean
    "exit code 0". It exited 0, it really had installed the templates,
    and the planner asked for it again on the very next plan -- because
    its gate was *the project does not exist yet*, and installing
    templates does not create a project. Only the loop guard stopped it.

    `verifies="templates"` is the fix: after this runs, the orchestrator
    re-probes and `probe_templates` must independently observe the
    templates through VPM's own `list templates` / `check template`,
    corroborated on disk. Exit 0 proves nothing here -- on this CLI,
    `check template` returns 0 while saying the template does not exist.
    """
    return Step(
        id="vpm-templates",
        title="install the official VPM templates",
        why="`vpm new` needs the official Avatar template; only "
            "VRChat's own templates are installed",
        argv=vpm.argv("install", "templates"),
        cwd=vpm.cwd,
        timeout=budget(pins, "step"),
        requires_elevation=False,
        verifies="templates",
        needs=("vpm",),
    )


def install_unity_cli(pins: dict) -> Step:
    """`winget install --exact --id Unity.CLI --version <pin>`.

    EXACT AND PINNED. Without `--version` winget takes whatever is
    current, and floating an *experimental* CLI during an ordinary
    bootstrap is precisely the wrong behaviour: every flag derived from
    its help output afterwards would be derived from a build nobody
    chose.

    MSIX installs per user, so this normally raises no UAC prompt. If
    Windows does prompt, that is a prompt and the run carries on --
    `requires_elevation` here is a label, not a promise.
    """
    cli = pins["unity_cli"]
    return Step(
        id="unity-cli",
        title=f"install the Unity CLI ({cli['cli_version']}, "
              f"winget {cli['winget_version']})",
        why="Unity's supported automation surface: it installs editors "
            "and modules without Unity Hub, whose CLI is deprecated "
            "from Hub 3.18.0 onward",
        argv=unitycli.install_argv(pins),
        timeout=budget(pins, "install"),
        stream=True,
        requires_elevation=False,
        verifies="unity_cli",
        detail={"source": cli.get("source"),
                "provenance": unitycli.provenance(pins),
                "scope": "per-user MSIX app package",
                "note": "experimental CLI, pinned deliberately; it is "
                        "never floated to a newer beta by a bootstrap"},
    )


def install_unity_via_cli(pins: dict, argv: tuple, cli_path: str) -> Step:
    """The editor, through the Unity CLI, using ITS OWN derived syntax.

    `argv` is not written here. It comes from
    `unitycli.derive_editor_argv`, which reads `unity install --help` on
    the machine and builds the command from what that page actually
    says. If the page does not answer, there is no step -- the planner
    emits a blocking reason naming the gap instead.
    """
    unity = pins["unity"]
    return Step(
        id="unity-editor",
        title=f"install Unity {unity['version']} (Unity CLI)",
        why="the exact editor VRChat supports; a newer one can produce "
            "content that will not load correctly in VRChat",
        argv=(cli_path, *argv),
        # 2,812,392,448 bytes, measured. This is the step the 300-second
        # probe budget killed, twice, at exactly five minutes.
        timeout=budget(pins, "install"),
        stream=True,
        requires_elevation=True,
        # NO LICENCE GATE. This step DOWNLOADS AND INSTALLS an editor,
        # which Unity's CLI does on its own; a licence is what the
        # Editor needs when it RUNS. The gate used to sit here, and
        # because `_execute` stops before running any step that carries
        # one, the editor could never be installed: absent editor ->
        # licence gate -> absent editor, forever, zero steps executed.
        human_gate=None,
        verifies="unity",
        needs=("unity_cli",),
        detail={"version": unity["version"],
                "changeset": unity.get("changeset") or None,
                "source": unity["source"],
                "derived_from": "unity install --help"},
    )


def install_modules_via_cli(pins: dict, argv: tuple,
                            cli_path: str) -> Step:
    """Android support, with module ids taken from the CLI's own output."""
    unity = pins["unity"]
    return Step(
        id="unity-android-module",
        title="add Android Build Support to the pinned editor",
        why="the Quest pipeline will need it and adding it after the "
            "fact is a reinstall",
        argv=(cli_path, *argv),
        timeout=budget(pins, "install"),
        stream=True,
        requires_elevation=True,
        verifies="unity",
        # The editor is ALREADY satisfied when this runs. What this step
        # changes is the module, so that is what is checked -- otherwise
        # it reports success, gets re-planned, and trips the loop guard.
        verifies_detail=("unity", "android_module"),
        needs=("unity_cli", "unity"),
        detail={"modules": list(unity.get("modules", [])),
                "modules_source": unity.get("modules_source"),
                "derived_from": "unity install-modules --help"},
    )


def repair_unity_editor(pins: dict, argv: tuple, cli_path: str,
                        *, reason: str, elevated: bool,
                        capture: tuple | None = None) -> Step:
    """Rewrite an editor whose management metadata was never written.

    Not a reinstall loop: this is planned only when the editor is
    PRESENT and its `modules.json` is missing, and it is the documented
    `--force` route rather than an ordinary install, which this build
    refuses over an existing editor.

    ELEVATED, because that is the actual fault. The original install put
    the editor into `C:\\Program Files` through its elevated helper and
    then failed to write the metadata beside it from an unelevated
    process:

        Access to the path '...\\2022.3.22f1\\modules.json' is denied.

    The factory raises the UAC prompt itself. Telling Gary to open an
    administrator shell and retype a command is the manual
    reconstruction this capability exists to remove, and touching the
    directory's ACLs instead would be worse.
    """
    out_path, err_path = capture or (None, None)
    command = ((cli_path, *argv) if not elevated
               else unitycli.elevated_argv(cli_path, argv,
                                           stdout_path=out_path,
                                           stderr_path=err_path))
    return Step(
        id="unity-editor-repair",
        title=f"repair Unity {pins['unity']['version']} and add "
              f"Android support" + (" (UAC)" if elevated else ""),
        why=reason or "the editor is installed but Unity has no module "
                      "metadata for it",
        argv=command,
        timeout=budget(pins, "install"),
        stream=True,
        requires_elevation=elevated,
        verifies="unity",
        verifies_detail=("unity", "android_module"),
        needs=("unity_cli", "unity"),
        detail={"elevated": elevated,
                "unity_argv": list(argv),
                "reason": reason,
                "captured_stdout": out_path,
                "captured_stderr": err_path,
                "note": "`--force` is Unity's documented way to "
                        "reinstall over an existing editor; nothing "
                        "here writes modules.json by hand"},
    )


def install_hub_via_cli(pins: dict, cli_path: str) -> Step:
    """`unity hub install` -- a REPAIR, not a routine step.

    The Hub is no longer on the path to a built avatar: the CLI installs
    editors and modules itself. It is installed only when the pinned
    editor is on disk and VPM cannot see it, because the Hub's registry
    is what VPM reads and installing it is then the actual fix.
    """
    return Step(
        id="unity-hub",
        title="install Unity Hub (unity hub install)",
        why="the pinned editor is installed but VPM cannot see it; the "
            "Hub's registry is what VPM reads",
        argv=(cli_path, "hub", "install"),
        timeout=budget(pins, "install"),
        stream=True,
        requires_elevation=True,
        verifies="hub",
        needs=("unity_cli",),
        detail={"role": "repair only",
                "rationale": pins["hub"].get("required_rationale")},
    )


def install_hub(pins: dict, vpm: "VpmCall") -> Step:
    """``vpm install hub`` is the official route; winget is the fallback."""
    if vpm.usable:
        return Step(
            id="unity-hub",
            title="install Unity Hub (vpm install hub)",
            why="Unity Hub is how the pinned editor is installed and "
                "licensed",
            argv=vpm.argv("install", "hub"),
            cwd=vpm.cwd,
            timeout=budget(pins, "install"),
            stream=True,
            requires_elevation=True,
            verifies="hub",
            needs=("vpm",),
        )
    return Step(
        id="unity-hub",
        title="install Unity Hub (winget)",
        why="Unity Hub is how the pinned editor is installed and "
            "licensed",
        argv=("winget", "install", "--exact", "--id",
              str(pins["hub"]["winget_id"]), "--source", "winget",
              "--accept-package-agreements", "--accept-source-agreements"),
        timeout=budget(pins, "install"),
        stream=True,
        requires_elevation=True,
        verifies="hub",
    )


def install_unity(pins: dict, vpm: "VpmCall") -> Step:
    """``vpm install unity`` drives the Hub for the pinned editor.

    It brings Android Build Support with it, which is why this is the
    route rather than clicking through the Hub: the Quest pipeline needs
    that module and adding it later is a reinstall.
    """
    unity = pins["unity"]
    return Step(
        id="unity-editor",
        title=f"install Unity {unity['version']} with Android Build "
              f"Support",
        why="the exact editor VRChat supports; a newer one can produce "
            "content that will not load correctly in VRChat",
        argv=vpm.argv("install", "unity"),
        cwd=vpm.cwd,
        timeout=budget(pins, "install"),
        stream=True,
        requires_elevation=True,
        human_gate=GATE_UNITY_LICENCE,
        verifies="unity",
        needs=("vpm", "hub"),
        detail={"version": unity["version"],
                "modules": list(unity.get("modules", [])),
                "source": unity["source"]},
    )


def install_vcc(pins: dict, installer_path: str) -> Step:
    return Step(
        id="vcc",
        title="install the VRChat Creator Companion",
        why="the official human-facing manager, for when Gary wants to "
            "look at projects visually; nothing here drives it",
        argv=(installer_path, "/S"),
        timeout=budget(pins, "install"),
        stream=True,
        requires_elevation=True,
        verifies="vcc",
        detail={"installer": installer_path,
                "note": "signature and product version are verified "
                        "before this runs"},
    )


def create_project(pins: dict, vpm: "VpmCall",
                   project_dir: str) -> Step:
    return Step(
        id="project-create",
        title=f"create the {_project_name(pins)} project",
        why="an official VPM Avatar project is what carries "
            "com.vrchat.base and com.vrchat.avatars",
        # `-p` IS THE PARENT DIRECTORY, and VPM appends the project
        # name to it. Measured from VPM's own stdout on 2026-08-31:
        #
        #   Let's create a project named lord-beeruz-avatar from the
        #   template ...\\VRCTemplates\\Avatar at the path
        #   ...\\builds\\_unity\\lord-beeruz-avatar\\lord-beeruz-avatar
        #
        # Quoted verbatim from that run; the project has since been
        # renamed to lord-zyvrax-avatar. The lesson is about `-p`,
        # not about the name.
        #
        # We had been passing the full project path, so VPM appended
        # the name again and built the project one level too deep. The
        # step exited 0 and its postcondition -- which looks at the
        # canonical path -- correctly found nothing there.
        argv=vpm.argv("new", _project_name(pins),
                      str(pins["project"]["template"]), "-p",
                      str(Path(project_dir).parent)),
        cwd=vpm.cwd,
        timeout=budget(pins, "step"),
        requires_elevation=False,
        verifies="project",
        needs=("vpm", "unity"),
        detail={"template": pins["project"]["template"],
                "path": project_dir,
                "name": _project_name(pins),
                "parent": str(Path(project_dir).parent),
                "note": "vpm new <name> <template> -p <PARENT>; the "
                        "project lands at <parent>/<name>"},
    )


def resolve_project(pins: dict, vpm: "VpmCall",
                    project_dir: str) -> Step:
    return Step(
        id="project-resolve",
        title="resolve the project's VPM dependencies",
        why="brings the locked package set to the state the manifest "
            "declares, and is how a broken package state is repaired",
        argv=vpm.argv("resolve", "project", project_dir),
        cwd=vpm.cwd,
        timeout=budget(pins, "step"),
        requires_elevation=False,
        verifies="project",
        needs=("vpm",),
        detail={"path": project_dir},
    )
