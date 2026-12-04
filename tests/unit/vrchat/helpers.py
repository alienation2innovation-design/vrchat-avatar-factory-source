"""Fakes for the bootstrap matrix. Nothing here installs anything.

The whole point of the injectable runner is that a test can describe a
machine -- clean, half-built, holding the wrong Unity -- as data, and
watch the planner reason about it. ``FakeMachine`` is that description,
and it answers the same commands the real probes ask.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from factory.vrchat import vpm as vpm_module
from factory.vrchat.probe import Ran

PINS = {
    "verified_utc": "2026-08-30T00:00:00Z",
    "verified_by": "test",
    "unity": {"version": "2022.3.22f1",
              "source": "https://creators.vrchat.com/",
              "modules": ["android"],
              "modules_source": "unmeasured",
              "accept_module_eula": False,
              "changeset": "",
              "changeset_source": "unmeasured"},
    "dotnet": {"sdk_major": 8, "source": "https://vcc.docs.vrchat.com/",
               "install_script_url": "https://dot.net/v1/dotnet-install.ps1",
               "winget_id": "Microsoft.DotNet.SDK.8"},
    "vpm": {"tool_id": "vrchat.vpm.cli",
            "source": "https://vcc.docs.vrchat.com/vpm/cli/",
            "package_id": "vrchat.vpm.cli",
            "version": "0.1.28",
            "package_source": "https://api.nuget.org/v3/index.json",
            "manifest": ".config/dotnet-tools.json"},
    "timeouts": {"probe_seconds": 300, "step_seconds": 900,
                 "install_seconds": 14400, "heartbeat_seconds": 30},
    "unity_cli": {"package_id": "Unity.CLI", "winget_source": "winget",
                  "winget_version": "1.0.0.20006",
                  "cli_version": "1.0.0-beta.6", "experimental": True,
                  "publisher": "Unity Technologies Inc.",
                  "installer_type": "msix",
                  "installer_url": "https://public-cdn.cloud.unity3d.com"
                                   "/hub/prod/cli/1.0.0-beta.6/"
                                   "unity-windows-x64.msix",
                  "installer_sha256": "ee7292bed6b25edf5a3e06b2f94a97a4"
                                      "d1c56b6fd2dc31815c8a58f88cb9c33d",
                  "release_date": "2026-08-21",
                  "source": "https://docs.unity3d.com/",
                  "verified_utc": "2026-08-31T00:00:00Z"},
    "hub": {"winget_id": "Unity.UnityHub", "required": False,
            "required_rationale": "Unity CLI installs editors itself",
            "install_via": "unity hub install"},
    "vcc": {"installer_glob": "VRChat_CreatorCompanion_Setup_*.exe",
            "installer_dir": "~/Downloads",
            "expected_publisher_contains": "VRChat",
            "source": "https://vcc.docs.vrchat.com/"},
    "project": {"path": "builds/_unity/lord-zyvrax-avatar",
                "template": "Avatar",
                "required_packages": ["com.vrchat.base",
                                      "com.vrchat.avatars"]},
    "state": {"dir": "builds/_vrchat-env"},
}

PINS_TOML = """
[vrchat]
verified_utc = "2026-08-30T00:00:00Z"
verified_by = "test"

[vrchat.unity]
version = "2022.3.22f1"
source = "https://creators.vrchat.com/"
modules = ["android"]
modules_source = "unity install-modules --help (test)"
accept_module_eula = false
changeset = "testchangeset"
changeset_source = "unity releases (test)"

[vrchat.dotnet]
sdk_major = 8
source = "https://vcc.docs.vrchat.com/"
install_script_url = "https://dot.net/v1/dotnet-install.ps1"
winget_id = "Microsoft.DotNet.SDK.8"

[vrchat.vpm]
tool_id = "vrchat.vpm.cli"
source = "https://vcc.docs.vrchat.com/vpm/cli/"
package_id = "vrchat.vpm.cli"
version = "0.1.28"
package_source = "https://api.nuget.org/v3/index.json"
manifest = ".config/dotnet-tools.json"

[vrchat.timeouts]
probe_seconds = 300
step_seconds = 900
install_seconds = 14400
heartbeat_seconds = 30

[vrchat.unity_cli]
package_id = "Unity.CLI"
winget_source = "winget"
winget_version = "1.0.0.20006"
cli_version = "1.0.0-beta.6"
experimental = true
publisher = "Unity Technologies Inc."
installer_type = "msix"
installer_url = "https://public-cdn.cloud.unity3d.com/hub/prod/cli/1.0.0-beta.6/unity-windows-x64.msix"
installer_sha256 = "ee7292bed6b25edf5a3e06b2f94a97a4d1c56b6fd2dc31815c8a58f88cb9c33d"
release_date = "2026-08-21"
source = "https://docs.unity3d.com/"
verified_utc = "2026-08-31T00:00:00Z"

[vrchat.hub]
winget_id = "Unity.UnityHub"
required = false
required_rationale = "Unity CLI installs editors itself"
install_via = "unity hub install"

[vrchat.vcc]
installer_glob = "VRChat_CreatorCompanion_Setup_*.exe"
installer_dir = "{downloads}"
expected_publisher_contains = "VRChat"
source = "https://vcc.docs.vrchat.com/"

[vrchat.project]
path = "builds/_unity/lord-zyvrax-avatar"
template = "Avatar"
required_packages = ["com.vrchat.base", "com.vrchat.avatars"]

[vrchat.state]
dir = "builds/_vrchat-env"
"""


#: The places a dotnet can live on a Windows machine, named so a test
#: can say WHICH one it is describing. The live defect was exactly a
#: disagreement between the first and the third of these.
PROGRAM_FILES_DOTNET = "C:\\Program Files\\dotnet\\dotnet.exe"
PROGRAM_FILES_X86_DOTNET = "C:\\Program Files (x86)\\dotnet\\dotnet.exe"
PER_USER_DOTNET = ("C:\\Users\\test\\AppData\\Local\\Microsoft\\dotnet"
                   "\\dotnet.exe")
PROFILE_DOTNET = "C:\\Users\\test\\.dotnet\\dotnet.exe"

GLOBAL_TOOLS = "C:\\Users\\test\\.dotnet\\tools"
GLOBAL_SHIM = "C:\\Users\\test\\.dotnet\\tools\\vpm.exe"

#: Where `vpm install templates` really puts them, from its own output:
#:   [INF] Installed VRChat templates to ...\\VRCTemplates
TEMPLATE_ROOT = ("C:\\Users\\test\\AppData\\Local"
                 "\\VRChatCreatorCompanion\\VRCTemplates")

#: An MSIX publishes an app execution alias here -- the same directory
#: winget.EXE itself lives in on the real machine.
UNITY_CLI_EXE = ("C:\\Users\\test\\AppData\\Local\\Microsoft"
                 "\\WindowsApps\\unity.exe")

#: The REAL help pages, captured from Unity CLI 1.0.0-beta.6 on this
#: machine on 2026-08-31 and trimmed. Structurally verbatim: the inline
#: `Usage:` line, the `install|i` alias, the positional `version`
#: argument, and -- crucially -- `--version` sitting under
#: `Global Options:` where it prints the CLI's own version and installs
#: nothing.
UNITY_CLI_HELP = {
    "root": (
        "Usage: unity [options] [command]\n\n"
        "Options:\n"
        "  -V, --version      output the version number\n"
        "  --format <format>  Output format: human, json, tsv, ndjson\n"
        "  -h, --help         display help for command\n\n"
        "Commands:\n"
        "  auth|a             Authenticate\n"
        "  editors|e          Manage installed editors\n"
        "  hub                Unity Hub operations\n"
        "  install|i          Install a Unity editor\n"
        "  install-modules|im Install or list modules\n"
        "  modules            List and manage modules\n"
        "  releases           List available Unity releases\n"),
    "install": (
        "Usage: unity install|i [options] [version]\n\n"
        "Install a Unity editor\n\n"
        "Arguments:\n"
        "  version                            Version of the editor to "
        "install\n"
        "                                     (interactive selection if "
        "omitted)\n\n"
        "Options:\n"
        "  -a, --architecture <architecture>  Editor architecture\n"
        "  -c, --changeset <changeset>        Changeset for archive "
        "installs\n"
        "  -m, --module <module...>           Module IDs to install\n"
        "  --cm, --childModules               Install all child "
        "modules\n"
        "  -f, --force                        Force reinstall\n"
        "  -y, --yes                          Automatically select the "
        "first match\n"
        "  --accept-eula                      Accept all module "
        "license agreements\n"
        "  --dry-run                          Print what would be "
        "downloaded\n"
        "  --resume                           Resume interrupted "
        "downloads from cache\n"
        "  --list-components                  List the editor's "
        "modules, then exit\n"
        "  -h, --help                         display help for "
        "command\n\n"
        "Global Options:\n"
        "  -V, --version                      output the version "
        "number\n"
        "  --format <format>                  Output format\n"
        "  --json                             Shorthand for --format "
        "json\n"
        "  --no-banner                        Suppress the banner\n"
        "  --non-interactive                  Disable interactive "
        "prompts\n"),
    "install-modules": (
        "Usage: unity install-modules|im [options]\n\n"
        "Install or list modules for an installed editor\n\n"
        "Options:\n"
        "  -e, --editor-version <version>     Version of the editor\n"
        "  -m, --module <module...>           Module IDs to install\n"
        "  -l, --list                         List available modules\n"
        "  --all                              Install all modules\n"
        "  --cm, --childModules               Install child modules\n"
        "  --accept-eula                      Accept module licenses\n"
        "  --dry-run                          Print what would be "
        "downloaded\n"
        "  -y, --yes                          Select first match\n"
        "  -h, --help                         display help\n\n"
        "Global Options:\n"
        "  -V, --version                      output the version "
        "number\n"
        "  --non-interactive                  Disable interactive "
        "prompts\n"),
    "hub": (
        "Usage: unity hub [options] [command]\n\n"
        "Commands:\n  install    Install Unity Hub\n"),
    "releases": (
        "Usage: unity releases [options]\n\n"
        "List available Unity releases\n\n"
        "Options:\n"
        "  --lts              Show only LTS releases\n"
        "  --stream <stream>  Filter by release stream\n"
        "  --since <year>     Show releases from this year onwards\n"
        "  --limit <n>        Maximum number of releases to show\n"
        "  -h, --help         display help for command\n\n"
        "Global Options:\n"
        "  -V, --version      output the version number\n"
        "  --non-interactive  Disable interactive prompts\n"),
}

#: The pinned editor's own row from
#:   unity --format ndjson --no-banner releases --lts --since 2022
#: MEASURED, and note `revisionHash: null` -- there is no changeset to
#: supply, which is why the changeset gate came off.
UNITY_RELEASE_ROW = {
    "version": "2022.3.22f1", "architecture": "x86_64",
    "stream": "LTS", "lts": True, "installed": False,
    "revisionHash": None,
}

#: `unity --format json --no-banner install 2022.3.22f1 --dry-run`,
#: measured.
UNITY_DRY_RUN = {
    "success": True, "alreadyInstalled": False,
    "version": "2022.3.22f1", "architecture": "x86_64",
    "downloadSize": 2812392448, "errors": [], "warnings": [],
}

#: What `--list-components` says BEFORE the editor exists. Measured.
UNITY_COMPONENTS_ABSENT = {
    "success": False,
    "message": "Editor 2022.3.22f1 is not installed.",
}

#: A plausible component list for AFTER it exists. The success shape was
#: never measured -- nobody has installed the editor here -- so this is
#: the fake's own, and the tests it backs prove the DERIVATION, not the
#: wording.
UNITY_COMPONENTS = ["android", "android-sdk-ndk-tools",
                    "android-open-jdk", "ios", "webgl",
                    "documentation"]

#: What `unity install 2022.3.22f1 --module android --dry-run` really
#: resolved on this machine: nine modules, 1,786,111,422 bytes. Only the
#: PARENT is ever requested -- the CLI adds the rest itself, logging
#: "Adding module android-ndk-r23b as dependency of
#: android-sdk-ndk-tools".
ANDROID_MODULES = [
    {"id": "android", "name": "Android Build Support",
     "downloadSize": 463586304},
    {"id": "android-open-jdk-11.0.14.1+1", "name": "OpenJDK",
     "downloadSize": 120395628},
    {"id": "android-ndk-r23b", "name": "Android NDK",
     "downloadSize": 752000000},
    {"id": "android-sdk-build-tools-32.0.0",
     "name": "Android SDK Build Tools", "downloadSize": 54100000},
    {"id": "android-sdk-platform-tools-32.0.0",
     "name": "Android SDK Platform Tools", "downloadSize": 11500000},
    {"id": "android-sdk-platforms-31",
     "name": "Android SDK Platforms 31", "downloadSize": 53900000},
    {"id": "android-sdk-platforms-32",
     "name": "Android SDK Platforms 32", "downloadSize": 63000000},
    {"id": "android-sdk-command-line-tools-6.0",
     "name": "Android SDK Command Line Tools",
     "downloadSize": 119629490},
    {"id": "android-sdk-ndk-tools", "name": "Android SDK & NDK Tools",
     "downloadSize": 148000000},
]

#: The five `vpm list templates` reports on 0.1.28. All singular -- the
#: pin used to say "Avatars", which is none of these.
OFFICIAL_TEMPLATES = ("Avatar", "Avatar 2019", "Base", "World",
                      "World 2019")

#: Where a restored local tool's entry point lives, under the pinned
#: version -- the NuGet global packages layout, exactly as
#: `dotnet tool restore` writes it.
VPM_DLL = ("C:\\Users\\test\\.nuget\\packages\\vrchat.vpm.cli"
           "\\0.1.28\\tools\\net8.0\\any\\vpm.dll")

#: A machine environment, as a child process would inherit it. PATH
#: holds Program Files FIRST and does not mention the per-user location
#: at all -- which is the real shape of the machine that exposed the
#: defect, not a contrivance.
BASE_ENV = {
    "LOCALAPPDATA": "C:\\Users\\test\\AppData\\Local",
    "USERPROFILE": "C:\\Users\\test",
    "APPDATA": "C:\\Users\\test\\AppData\\Roaming",
    "ProgramFiles": "C:\\Program Files",
    "ProgramFiles(x86)": "C:\\Program Files (x86)",
    "PATH": "C:\\Windows\\system32;C:\\Program Files\\dotnet",
}


#: The CLI version the pin names, for machines that have it.
CLI_VERSION = "1.0.0-beta.6"


def measured_pins(pins=None, *, changeset="testchangeset",
                  modules=("android",),
                  modules_source="unity install-modules --help") -> dict:
    """PINS as they look once Gary has RECORDED the measurements.

    The repo's real pins ship `changeset = ""` and
    `modules_source = "unmeasured"`, because nobody has run this
    experimental CLI yet and the code refuses to invent its flags. That
    refusal needs testing, and so does the path after the refusal is
    lifted -- so tests that want a fully-measured machine ask for one
    here, explicitly, rather than the fixture quietly pretending.

    The changeset here is deliberately not even changeset-shaped. It is
    a test fixture, never a claim about Unity 2022.3.22f1, and it must
    never be copied into config/vrchat-environment.toml.
    """
    pins = dict(PINS if pins is None else pins)
    pins["unity"] = dict(pins["unity"], changeset=changeset,
                         changeset_source="unity releases (test)",
                         modules=list(modules),
                         modules_source=modules_source)
    return pins


def _norm(path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


class FakeMachine:
    """A machine described as data, answering the probes' questions.

    ``dotnet_installs`` maps an executable path to the SDK versions that
    executable reports -- an empty list meaning a runtime-only install,
    which is precisely what ``C:\\Program Files\\dotnet`` turned out to
    be on Gary's machine. Being in the map is what makes the file exist.
    """

    def __init__(self, *, dotnet_sdks=None, dotnet_installs=None,
                 vpm_version=None, vpm_on_path=True, hub=False,
                 editors=(), vcc=False, signature_status="Valid",
                 env=None, installs_dotnet_to=None,
                 vpm_global_installed=None, vpm_restored=None,
                 vpm_blocked_modes=(), restore_effective=True,
                 templates=(), templates_complete=True,
                 templates_unsupported=False,
                 template_install_effective=True,
                 unity_cli=None, unity_cli_blocked=False,
                 unity_cli_help=None, winget_knows_cli=None,
                 install_cli_effective=True,
                 unity_releases=None, unity_dry_run=None,
                 unity_editor_installed=False, unity_components=None,
                 unity_licence="client_unavailable",
                 unity_modules_listed=(), unity_module_resolution=None,
                 editor_writable=True):
        if dotnet_installs is None:
            # The old, single-dotnet shorthand still works and means the
            # Program Files install, because that is the one every test
            # written before the defect was assuming.
            dotnet_installs = ({PROGRAM_FILES_DOTNET: list(dotnet_sdks)}
                               if dotnet_sdks is not None else {})
        elif dotnet_sdks is not None:
            raise TypeError("pass dotnet_sdks or dotnet_installs, not both")
        self.dotnet_installs = {k: list(v)
                                for k, v in dotnet_installs.items()}
        self.vpm_version = vpm_version
        self.vpm_on_path = vpm_on_path
        #: Is the global apphost shim on disk? Note that installed and
        #: RUNNABLE are separate questions here, on purpose -- that gap
        #: is the whole App Control finding.
        self.vpm_global_installed = (vpm_version is not None
                                     if vpm_global_installed is None
                                     else vpm_global_installed)
        #: Has `dotnet tool restore` put the pinned package in the cache?
        self.vpm_restored = (vpm_version is not None
                             if vpm_restored is None else vpm_restored)
        #: Which execution modes Windows App Control refuses to launch.
        self.vpm_blocked_modes = tuple(vpm_blocked_modes)
        #: Does `dotnet tool restore` actually leave vpm runnable? A
        #: machine where it exits 0 and changes nothing is the point of
        #: verifying steps by re-probing instead of by exit code.
        self.restore_effective = restore_effective
        #: Which templates `vpm list templates` reports.
        self.templates = list(templates)
        #: Are they whole? A listed template whose package.json is
        #: missing is the "incomplete" state, and a listing alone
        #: cannot see it.
        self.templates_complete = templates_complete
        #: A vpm that has never heard of these subcommands.
        self.templates_unsupported = templates_unsupported
        #: Does `vpm install templates` actually leave them installed?
        self.template_install_effective = template_install_effective
        #: The Unity CLI version this machine reports, or None for
        #: "no unity.exe anywhere".
        self.unity_cli = unity_cli
        self.unity_cli_blocked = unity_cli_blocked
        #: Which help pages it prints. Override to model a build whose
        #: help does not answer.
        self.unity_cli_help = dict(UNITY_CLI_HELP if unity_cli_help is
                                   None else unity_cli_help)
        #: winget's separate opinion, which is allowed to disagree.
        self.winget_knows_cli = (unity_cli is not None
                                 if winget_knows_cli is None
                                 else winget_knows_cli)
        self.install_cli_effective = install_cli_effective
        #: The CLI's release catalog, one dict per NDJSON line.
        self.unity_releases = ([dict(UNITY_RELEASE_ROW)]
                               if unity_releases is None
                               else [dict(r) for r in unity_releases])
        #: The dry run payload. Override to model a version the CLI
        #: cannot resolve.
        self.unity_dry_run = (dict(UNITY_DRY_RUN)
                              if unity_dry_run is None
                              else (dict(unity_dry_run)
                                    if unity_dry_run else None))
        #: Does the editor already exist? It decides whether
        #: --list-components can answer at all.
        self.unity_editor_installed = unity_editor_installed
        self.unity_components = (list(UNITY_COMPONENTS)
                                 if unity_components is None
                                 else list(unity_components))
        #: Licence state, defaulting to what this machine ACTUALLY
        #: reports: signed in, and the licensing client unreachable --
        #: with a Unity Personal licence already activated in Hub. The
        #: default is the real situation on purpose, so every test runs
        #: against the state that caused the deadlock.
        self.unity_licence = unity_licence
        #: What `modules list <version>` reports. EMPTY by default,
        #: because that is what this machine really answers: the CLI
        #: installed the editor without writing a `modules.json`, so
        #: every listing that reads local metadata comes back with
        #: nothing.
        #: Can this process create files beside the editor? False is
        #: the real machine: `C:\\Program Files` needs elevation, which
        #: is why the metadata write failed in the first place.
        self.editor_writable = editor_writable
        self.unity_modules_listed = list(unity_modules_listed)
        #: What `install <v> --module <m> --dry-run` resolves. The
        #: measured Android set by default; None to model a CLI that
        #: will not resolve it at all.
        self.unity_module_resolution = (
            list(ANDROID_MODULES) if unity_module_resolution is None
            else (list(unity_module_resolution)
                  if unity_module_resolution else None))
        self.hub = hub
        self.editors = list(editors)
        self.vcc = vcc
        self.signature_status = signature_status
        self.env = dict(BASE_ENV if env is None else env)
        #: (exe, sdk_version) the .NET installer step will create, so a
        #: test can model "the installer really did work" without the
        #: probe having to be told twice.
        self.installs_dotnet_to = installs_dotnet_to
        self.calls: list = []
        self.envs: list = []
        self.cwds: list = []
        self.timeouts: list = []
        self.heartbeats: list = []
        #: argvs that were run with streaming rather than swallowed.
        self.streamed: list = []

    # -- the runner the probes and the orchestrator use ---------------

    def run(self, argv, *, env=None, timeout=None, cwd=None,
            on_line=None, heartbeat=None, progress=None):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        self.envs.append(env)
        self.cwds.append(cwd)
        # Recorded so a test can assert that a 2.8 GB download was not
        # handed the five-minute probe budget.
        self.timeouts.append(timeout)
        self.heartbeats.append(heartbeat)
        if on_line is not None:
            self.streamed.append(list(argv))
            on_line("stdout", f"[fake] running {argv[0]}")
        joined = " ".join(argv)

        mode = vpm_mode(argv)
        lower = [a.lower() for a in argv]

        # --- the Unity CLI itself -------------------------------------
        if lower and lower[0].endswith("unity.exe"):
            if self.unity_cli_blocked:
                return blocked_ran(argv, cwd, "unity-cli")
            if self.unity_cli is None:
                return Ran(tuple(argv), 9009, "", "not recognized",
                           cwd=cwd)
            if lower[1:] == ["--version"]:
                return Ran(tuple(argv), 0, f"{self.unity_cli}\n", "",
                           cwd=cwd)
            if lower[-2:] == ["auth", "status"]:
                logged_in = self.unity_licence != "unauthenticated"
                return Ran(tuple(argv), 0, json.dumps(envelope(
                    "auth", {"loggedIn": logged_in,
                             "sessionState": "fresh",
                             "mode": "oauth"})), "", cwd=cwd)

            if lower[-2:] == ["license", "status"]:
                return Ran(tuple(argv), 0,
                           json.dumps(_licence_payload(
                               self.unity_licence)), "", cwd=cwd)

            if "releases" in lower:
                body = "\n".join(json.dumps(r)
                                  for r in self.unity_releases)
                return Ran(tuple(argv), 0, body + "\n", "", cwd=cwd)

            if lower[-3:-1] == ["modules", "list"] or (
                    "modules" in lower and "list" in lower
                    and "--help" not in lower):
                return Ran(tuple(argv), 0, json.dumps(envelope(
                    "modules", list(self.unity_modules_listed))), "",
                    cwd=cwd)

            if "--module" in lower and "--dry-run" not in lower:
                # A real module install. The editor gains Android
                # support, which is what its postcondition checks.
                self.editors = [dict(e, android=True)
                                for e in self.editors]
                return Ran(tuple(argv), 0, json.dumps(envelope(
                    "install", {"alreadyInstalled": True,
                               "modules": self.unity_module_resolution
                               or []})), "", cwd=cwd)

            if "--module" in lower and "--dry-run" in lower:
                if self.unity_module_resolution is None:
                    return Ran(tuple(argv), 6, json.dumps(envelope(
                        "install", None, success=False, errors=[
                            {"code": "COMMAND_FAILED",
                             "message": "No modules found to "
                                        "install."}])), "", cwd=cwd)
                return Ran(tuple(argv), 0, json.dumps(envelope(
                    "install",
                    {"alreadyInstalled": self.unity_editor_installed,
                     "editor": {"version": "2022.3.22f1",
                                "architecture": "x86_64",
                                "downloadSize": 0},
                     "modules": self.unity_module_resolution})), "",
                    cwd=cwd)

            if "--dry-run" in lower:
                if self.unity_dry_run is None:
                    return Ran(tuple(argv), 1, json.dumps(
                        {"success": False, "errors": ["unresolved"]}),
                        "", cwd=cwd)
                payload = dict(self.unity_dry_run)
                success = bool(payload.pop("success", True))
                payload["alreadyInstalled"] = self.unity_editor_installed
                errors = [{"message": e} for e in
                          payload.pop("errors", []) or []]
                return Ran(tuple(argv), 0, json.dumps(envelope(
                    "install", payload, success=success,
                    errors=errors)), "", cwd=cwd)

            if "--list-components" in lower:
                if not self.unity_editor_installed:
                    # MEASURED: it refuses until the editor exists, and
                    # that is an ordering fact, not a failure.
                    return Ran(tuple(argv), 6, json.dumps(envelope(
                        "install", None, success=False, errors=[
                            {"code": "EDITOR_NOT_INSTALLED",
                             "message": UNITY_COMPONENTS_ABSENT[
                                 "message"]}])), "", cwd=cwd)
                return Ran(tuple(argv), 0, json.dumps(envelope(
                    "install",
                    {"components": self.unity_components})), "",
                    cwd=cwd)

            page = _help_page(lower[1:])
            if page is not None:
                text = self.unity_cli_help.get(page)
                if text is None:
                    return Ran(tuple(argv), 1, "",
                               f"no help for {page}", cwd=cwd)
                return Ran(tuple(argv), 0, text, "", cwd=cwd)
            return Ran(tuple(argv), 0, "", "", cwd=cwd)

        # --- winget ---------------------------------------------------
        if lower[:1] == ["winget"]:
            if lower[1:2] == ["list"]:
                if self.winget_knows_cli:
                    return Ran(
                        tuple(argv), 0,
                        "Name       Id         Version       Source\n"
                        "Unity CLI  Unity.CLI  1.0.0.20006   winget\n",
                        "", cwd=cwd)
                # MEASURED: a huge non-zero code, and the answer is the
                # TEXT. Reading this return code would be a third
                # repetition of the same mistake.
                return Ran(tuple(argv), 2316632084,
                           "No installed package found matching input "
                           "criteria.\n", "", cwd=cwd)
            if lower[1:2] == ["install"] and "unity.cli" in lower:
                if self.install_cli_effective:
                    self.unity_cli = PINS["unity_cli"]["cli_version"]
                    self.winget_knows_cli = True
                return Ran(tuple(argv), 0,
                           "Successfully installed\n", "", cwd=cwd)
            return Ran(tuple(argv), 0, "", "", cwd=cwd)

        if mode is not None:
            if mode in self.vpm_blocked_modes:
                return blocked_ran(argv, cwd, mode)
            if self.vpm_version is None:
                return Ran(tuple(argv), 1, "", "vpm is not available",
                           cwd=cwd)
            if argv[-1:] == ["--version"]:
                return Ran(tuple(argv), 0, f"{self.vpm_version}\n", "",
                           cwd=cwd)
            # MEASURED: `vpm check hub` exits 0 whether or not the
            # Hub is there, and says which in its OUTPUT. The fake
            # reproduces that exactly, because a fake that returns a
            # helpful exit code would hide the bug it caused.
            if lower[-2:] == ["list", "templates"]:
                if self.templates_unsupported:
                    return Ran(tuple(argv), 1, "",
                               "Unrecognized command 'templates'",
                               cwd=cwd)
                said = ["[02:49:26 INF] Official Templates:"]
                said += [f"[02:49:26 INF] {n}: {TEMPLATE_ROOT}\\{n}"
                         for n in self.templates]
                return Ran(tuple(argv), 0, "\n".join(said) + "\n", "",
                           cwd=cwd)

            if lower[-3:-1] == ["check", "template"]:
                name = argv[-1]
                if self.templates_unsupported:
                    return Ran(tuple(argv), 1, "",
                               "Unrecognized command 'template'", cwd=cwd)
                if name in self.templates:
                    slug = name.lower().replace(" ", "")
                    return Ran(
                        tuple(argv), 0,
                        f"[02:49:27 INF] Found com.vrchat.template."
                        f"{slug} version 1.2.0 at "
                        f"{TEMPLATE_ROOT}\\{name}\n", "", cwd=cwd)
                # MEASURED: exit 0 while denying it exists.
                return Ran(
                    tuple(argv), 0,
                    f"[02:49:27 ERR] Cannot find dir {name} for "
                    f"Manifest\n[02:49:27 ERR] Template at {name} "
                    f"does not exist\n", "", cwd=cwd)

            if lower[-2:] == ["install", "templates"]:
                if self.template_install_effective:
                    self.templates = list(OFFICIAL_TEMPLATES)
                return Ran(tuple(argv), 0,
                           f"[02:39:17 INF] Installed VRChat templates "
                           f"to {TEMPLATE_ROOT}\n", "", cwd=cwd)

            if "check hub" in joined:
                said = ("[02:05:31 INF] Found Unity Hub at "
                        "C:\\Program Files\\Unity Hub\\Unity Hub.exe"
                        if self.hub else
                        "[02:05:31 INF] Could not find Unity Hub, "
                        "please install it.")
                return Ran(tuple(argv), 0, said + "\n", "", cwd=cwd)
            if "check unity" in joined:
                wanted = any(e["version"] == PINS["unity"]["version"]
                             for e in self.editors)
                said = ("[02:05:31 INF] Found Supported Editor"
                        if wanted else
                        "[02:05:31 INF] Found No Supported Editors\n"
                        "[02:05:31 INF] Unity is not installed.")
                return Ran(tuple(argv), 0, said + "\n", "", cwd=cwd)
            return Ran(tuple(argv), 0, "", "", cwd=cwd)

        if argv[1:3] == ["tool", "restore"]:
            # The official restore. Deterministic, pinned by the
            # manifest, and it makes the entry-point DLL exist.
            if self.restore_effective:
                self.vpm_restored = True
                if self.vpm_version is None:
                    self.vpm_version = PINS["vpm"]["version"]
            return Ran(tuple(argv), 0,
                       f"Restored {PINS['vpm']['package_id']} "
                       f"{PINS['vpm']['version']}\n", "", cwd=cwd)

        if argv[-1:] == ["--list-sdks"]:
            key = _norm(argv[0])
            for exe, sdks in self.dotnet_installs.items():
                if _norm(exe) == key:
                    body = "".join(
                        f"{v} [{Path(exe).parent}\\sdk]\n" for v in sdks)
                    return Ran(tuple(argv), 0, body, "", cwd=cwd)
            return Ran(tuple(argv), 9009, "", "not recognized", cwd=cwd)
        if argv[-1:] == ["--version"] and "vpm" in Path(argv[0]).stem:
            if self.vpm_version is None:
                return Ran(tuple(argv), 127, "", "not found", cwd=cwd)
            return Ran(tuple(argv), 0, f"{self.vpm_version}\n", "", cwd=cwd)
        if "dotnet-install" in joined:
            # The official script: exits 0, installs per-user, and its
            # PATH edit does not survive its own process.
            if self.installs_dotnet_to:
                exe, version = self.installs_dotnet_to
                self.dotnet_installs.setdefault(exe, []).append(version)
            return Ran(tuple(argv), 0,
                       "dotnet-install: Installation finished\n"
                       "dotnet-install: Adding to current process PATH\n",
                       "", cwd=cwd)
        if "check hub" in joined:
            return Ran(tuple(argv), 0 if self.hub else 1, "", "", cwd=cwd)
        if "check unity" in joined:
            wanted = any(e["version"] == PINS["unity"]["version"]
                         for e in self.editors)
            return Ran(tuple(argv), 0 if wanted else 1, "", "", cwd=cwd)
        if "Get-AuthenticodeSignature" in joined:
            return Ran(tuple(argv), 0, self._signature_block(), "")
        return Ran(tuple(argv), 0, "", "", cwd=cwd)

    def _signature_block(self) -> str:
        return (
            f"Status={self.signature_status}\n"
            "StatusMessage=Signature verified.\n"
            "Subject=CN=VRCHAT INC, O=VRCHAT INC, C=US\n"
            "Issuer=CN=Sectigo Public Code Signing CA R36\n"
            "Thumbprint=3A42426175D5AF3BD547B2916C33D7D43F38859A\n"
            "NotAfter=08/05/2026 19:59:59\n"
            "ProductName=VRChat Creator Companion\n"
            "ProductVersion=2.4.5\n"
            "FileVersion=\n"
            "CompanyName=VRChat Inc\n")

    def exists(self, path):
        """The filesystem, as this machine describes it.

        Several probes answer from disk rather than from a command, so
        the fake has to answer for those paths too or half the
        orchestrator would be untestable.
        """
        text = str(path)
        key = _norm(text)
        if key in {_norm(exe) for exe in self.dotnet_installs}:
            return True
        if text.lower().endswith("dotnet.exe"):
            return False
        if key == _norm(GLOBAL_SHIM):
            return self.vpm_global_installed
        if text.lower().endswith("vpm.dll"):
            return self.vpm_restored and key == _norm(VPM_DLL)
        if text.lower().endswith("modules.json"):
            root = Path(text).parent.name
            entry = next((e for e in self.editors
                          if e.get("version") == root), None)
            return bool(entry and entry.get("modules_json", True))
        if text.lower().endswith("metadata.hub.json"):
            return False
        if text.lower().endswith("unity.exe"):
            return (self.unity_cli is not None
                    and key == _norm(UNITY_CLI_EXE))
        if text.lower().endswith("package.json"):
            name = Path(text).parent.name
            return self.templates_complete and name in self.templates
        if "Unity Hub" in text:
            return self.hub
        if "Creator Companion" in text:
            return self.vcc
        return False

    def writable(self, path):
        """Can a file be created there? Not `os.access` -- see the probe."""
        return self.editor_writable

    def which(self, name):
        if name == "dotnet":
            # PATH-first, exactly as the real `shutil.which` behaves --
            # including the capital .EXE Windows hands back. If nothing
            # is installed in Program Files, PATH has no dotnet.
            for exe in self.dotnet_installs:
                if _norm(exe) == _norm(PROGRAM_FILES_DOTNET):
                    return "C:\\Program Files\\dotnet\\dotnet.EXE"
            return None
        if name == "unity":
            return UNITY_CLI_EXE if self.unity_cli is not None else None
        if name == "vpm":
            if self.vpm_global_installed and self.vpm_on_path:
                return GLOBAL_SHIM
            return None
        return None

    def list_editors(self):
        return list(self.editors)


def vpm_mode(argv) -> str | None:
    """Which VPM route is this argv, if any?

    The fake has to tell them apart for the same reason the real code
    does: `<dotnet> tool run vpm`, `<dotnet> <vpm.dll>` and `vpm.exe`
    are three different executables as far as Windows is concerned, and
    App Control has an opinion about exactly one of them here.
    """
    lower = [a.lower() for a in argv]
    if lower and lower[0].endswith("vpm.exe"):
        return "global-shim"
    if lower[1:4] == ["tool", "run", "vpm"]:
        return "local-tool"
    if len(lower) > 1 and lower[1].endswith("vpm.dll"):
        return "dotnet-dll"
    return None


def envelope(command: str, data=None, *, success=True, errors=()) -> dict:
    """The REAL `--format json` shape this build returns.

    Measured on the machine:

        {"success": false, "command": "license", "data": null,
         "errors": [{"code": "LICENSING_CLIENT_UNAVAILABLE",
                     "message": "Can't reach the Unity licensing
                                 client. ..."}],
         "warnings": []}

    The fake emits this rather than the flattened summary, because the
    flattened one is what a human writes down and the nested one is what
    the code has to survive -- and the difference silently broke the
    editor's dry-run resolution as well as the licence.
    """
    return {"success": success, "command": command, "data": data,
            "errors": [dict(e) for e in errors], "warnings": []}


def _licence_payload(state: str) -> dict:
    """What `unity license status` prints for each state.

    The `client_unavailable` payload is MEASURED -- it is exactly what
    this machine returned while a Unity Personal licence was already
    active in Unity Hub.
    """
    if state == "valid":
        return envelope("license", {
            "licenses": [{"licenseType": "Personal",
                          "state": "active"}]})
    if state == "no_license":
        return envelope("license", {"licenses": []})
    if state == "unauthenticated":
        return envelope("license", None, success=False, errors=[
            {"code": "NOT_SIGNED_IN", "message": "Sign in first."}])
    if state == "unknown":
        return envelope("license", None, success=False, errors=[
            {"code": "SOMETHING_ELSE",
             "message": "an answer this code does not recognise"}])
    if state == "unsupported":
        return envelope("license", None, success=False, errors=[
            {"message": "error: unknown command 'license'"}])
    return envelope("license", None, success=False, errors=[
        {"code": "LICENSING_CLIENT_UNAVAILABLE",
         "message": "Can't reach the Unity licensing client. Check "
                    "your connection and try again."}])


def launching_step(**changes):
    """A step that actually STARTS the Editor.

    The only kind the licence gate belongs on. No step in the bootstrap
    launches Unity today -- creating and resolving a VPM project copies
    a template and resolves packages without ever starting it -- so the
    tests that exercise gate placement build one here. The first real
    one will be the FBX import in LB-UNITY1, which inherits the gate by
    setting `launches_editor=True` and nothing else.
    """
    from factory.vrchat.steps import Step

    base = dict(id="unity-launch",
                title="open the Lord Beeruz project in Unity",
                why="the first operation that actually runs the Editor",
                argv=("unity", "open", "lord-zyvrax-avatar"),
                launches_editor=True, verifies="")
    base.update(changes)
    return Step(**base)


def _help_page(args) -> str | None:
    """Which help page is this argv asking for?"""
    if not args or args[-1] not in ("--help", "-h", "-?"):
        return None
    body = [a for a in args[:-1] if not a.startswith("-")]
    if not body:
        return "root"
    return body[0]


def blocked_ran(argv, cwd, mode) -> Ran:
    """What the real runner returns when Windows refuses the launch.

    WinError 4551 is not invented here -- it is what this machine
    actually raised when App Control refused vpm.exe, recorded
    alongside Code Integrity event 3077.
    """
    message = (f"[WinError 4551] The file could not be run: "
               f"{argv[0]}")
    return Ran(tuple(argv), 126, "", message, cwd=cwd,
               blocked=vpm_module.blocked_evidence(
                   argv=list(argv), cwd=cwd, winerror=4551,
                   message=message,
                   source=f"the executable this process launched "
                          f"directly: {argv[0]}"))


def write_manifest(root: Path, *, package_id=None, version=None) -> Path:
    """The repo-owned local tool manifest, written the way the code does."""
    package_id = package_id or PINS["vpm"]["package_id"]
    version = version or PINS["vpm"]["version"]
    path = vpm_module.manifest_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(vpm_module.manifest_bytes(package_id, version))
    return path


def editor(version, *, android=True, modules_json=True,
           writable=True):
    """An installed editor as the scan reports it.

    `modules_json` is the management metadata Unity writes beside the
    editor. Present by default -- a healthy install -- and False for the
    state this machine was actually left in, where the payload landed
    and the metadata write was refused.
    """
    root = f"C:\\Unity\\{version}"
    return {"version": version, "path": f"{root}\\Editor\\Unity.exe",
            "root": root, "android": android,
            "modules_json": modules_json,
            "writable": writable}


def write_project(root: Path, *, unity="2022.3.22f1",
                  packages=None) -> Path:
    """A Unity/VPM project on disk, exactly as the probe expects it."""
    project = root / PINS["project"]["path"]
    (project / "ProjectSettings").mkdir(parents=True, exist_ok=True)
    (project / "Packages").mkdir(parents=True, exist_ok=True)
    (project / "ProjectSettings" / "ProjectVersion.txt").write_text(
        f"m_EditorVersion: {unity}\n", encoding="utf-8")
    if packages is None:
        packages = {"com.vrchat.base": "3.7.0",
                    "com.vrchat.avatars": "3.7.0"}
    (project / "Packages" / "vpm-manifest.json").write_text(
        json.dumps({"dependencies": {k: {"version": v}
                                     for k, v in packages.items()},
                    "locked": {}}, indent=2), encoding="utf-8")
    return project


def write_installer(root: Path) -> Path:
    downloads = root / "Downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    installer = downloads / "VRChat_CreatorCompanion_Setup_2.4.5.exe"
    installer.write_bytes(b"not a real installer; the probe is mocked")
    return installer
