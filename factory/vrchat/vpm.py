"""How this repo runs VPM, and why it does not run `vpm.exe`.

WHAT WINDOWS REFUSED, AND WHAT IT DID NOT

`dotnet tool install --global vrchat.vpm.cli` succeeded on this machine:
exit 0, version 0.1.28, package on disk. Then App Control refused to
*launch* what that install produced:

    Code Integrity event 3077
    Process:      python.exe
    Blocked file: C:\\Users\\developer\\.dotnet\\tools\\vpm.exe
    Reason:       did not meet Enterprise signing level requirements or
                  violated Code Integrity policy
    Policy ID:    {0283ac0f-fff1-49ae-ada1-8a933130cad6}

That file is the **apphost shim**. A global tool install takes
Microsoft's generic apphost executable, patches the target application's
name into its bytes, and writes the result to
`%USERPROFILE%\\.dotnet\\tools`. Patching the binary is what breaks its
signature, and an unsigned executable is exactly what an Enterprise
signing-level policy exists to refuse. The refusal is correct. Nothing
here tries to talk Windows out of it.

WHAT THE PACKAGE ACTUALLY SHIPS

Read from the installed package on this machine, not assumed:

    tools/net8.0/any/DotnetToolSettings.xml
        <Command Name="vpm" EntryPoint="vpm.dll" Runner="dotnet" />
    tools/net8.0/any/vpm.dll                 43,008 bytes
    tools/net8.0/any/vpm.runtimeconfig.json  net8.0, Microsoft.NETCore.App
    tools/net8.0/any/vpm.deps.json

`Runner="dotnet"` is the whole answer. VPM is a framework-dependent
.NET application whose real entry point is a managed **DLL**. The
apphost is a convenience wrapper, not the program.

So a **local** tool -- `dotnet tool restore` plus `dotnet tool run vpm`
-- never creates or launches an apphost at all. The SDK reads that
manifest, sees `Runner="dotnet"`, and executes `vpm.dll` through the
`dotnet` host: an executable that App Control has already allowed,
because the SDK it belongs to has been running all along.

THIS IS AN EXPECTATION, NOT A PROMISE

A policy that also enforces DLL rules can refuse `vpm.dll` just as it
refused `vpm.exe`. This module cannot know which policy is in force and
does not guess. It builds the invocation, and `factory vrchat vpm-check`
proves it on the real machine or reports a structured refusal. Either
answer is a result; only pretending would be a failure.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

#: Where the repo's own local-tool manifest lives. Microsoft's location,
#: not one this project invented: the SDK searches upward from the
#: working directory for `.config/dotnet-tools.json`.
MANIFEST_RELPATH = Path(".config") / "dotnet-tools.json"

#: The command name the package declares. Read off DotnetToolSettings.xml.
COMMAND = "vpm"

#: Execution modes, most preferred first. The order is the argument.
MODE_LOCAL_TOOL = "local-tool"
MODE_DOTNET_DLL = "dotnet-dll"
MODE_GLOBAL_SHIM = "global-shim"

MODE_WHY = {
    MODE_LOCAL_TOOL:
        "`dotnet tool run` reads the repo's pinned manifest and executes "
        "vpm.dll through the dotnet host; no apphost .exe is created or "
        "launched",
    MODE_DOTNET_DLL:
        "the same framework-dependent execution model, addressed "
        "explicitly: the dotnet host is given the pinned vpm.dll from a "
        "package cache",
    MODE_GLOBAL_SHIM:
        "the patched apphost written by `dotnet tool install --global`; "
        "unsigned by construction, and what App Control refused here",
}

#: Windows errors that mean "a policy refused to run this", as opposed
#: to "this file is missing". 4551 is recorded from what this machine
#: actually raised rather than from a documented name, because that is
#: what the evidence supports.
POLICY_WINERRORS = {
    577: "ERROR_INVALID_IMAGE_HASH -- Windows cannot verify the digital "
         "signature of this file",
    1260: "ERROR_ACCESS_DISABLED_BY_POLICY -- blocked by a software "
          "restriction policy",
    4551: "observed on this machine when App Control refused vpm.exe, "
          "alongside Code Integrity event 3077",
}

#: Phrases that mean a CHILD process was refused by policy, when the
#: refusal reaches us as text on stderr rather than as an OSError -- the
#: shape it takes when `dotnet` launched the blocked file, not us.
#: A heuristic, deliberately: the raw stderr is always kept beside it.
_BLOCK_PHRASES = (
    "code integrity",
    "enterprise signing level",
    "digital signature",
    "blocked by group policy",
    "disabled by policy",
    "winerror 4551",
    "application control",
)

GUIDANCE = (
    "Windows App Control (WDAC / Code Integrity) refused to run this "
    "file. To see the decision: Event Viewer > Applications and Services "
    "Logs > Microsoft > Windows > CodeIntegrity > Operational, and look "
    "for event 3077 naming this path. The Avatar Factory will not "
    "weaken, edit or work around that policy."
)


# =====================================================================
# The manifest -- repo-owned, pinned, and hashed into provenance
# =====================================================================

def manifest_path(repo_root: Path | str) -> Path:
    return Path(repo_root) / MANIFEST_RELPATH


def manifest_document(package_id: str, version: str) -> dict:
    """The exact document written to `.config/dotnet-tools.json`.

    Deliberately the minimal shape every .NET 8 SDK accepts. No
    `rollForward`, no fields this repo cannot justify: a manifest the
    SDK rejects would fail the whole strategy for a decoration.
    """
    return {
        "version": 1,
        "isRoot": True,
        "tools": {
            package_id.lower(): {
                "version": version,
                "commands": [COMMAND],
            },
        },
    }


def manifest_bytes(package_id: str, version: str) -> bytes:
    """Canonical bytes, so the recorded hash means something.

    Two spaces, sorted nowhere (key order is meaningful to a reader),
    LF endings, trailing newline. Written the same way every time on
    every machine, which is what makes the sha256 in the readiness
    record a fact rather than a coincidence of this checkout.
    """
    text = json.dumps(manifest_document(package_id, version), indent=2)
    return (text + "\n").encode("utf-8")


def read_manifest(repo_root: Path | str, *,
                  read=None) -> dict:
    """What the manifest on disk says. Absent is a fact, not an error."""
    path = manifest_path(repo_root)
    out: dict = {"path": str(path), "present": False}
    try:
        raw = read(path) if read is not None else \
            path.read_bytes()
    except OSError:
        out["why"] = "no local tool manifest in this checkout"
        return out
    out["present"] = True
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        out["why"] = f"manifest is not valid JSON: {exc}"
        return out
    tools = doc.get("tools")
    if not isinstance(tools, dict) or not tools:
        out["why"] = "manifest declares no tools"
        return out
    for package_id, entry in tools.items():
        if COMMAND in (entry or {}).get("commands", []):
            out["package_id"] = package_id
            out["version"] = (entry or {}).get("version")
            out["commands"] = list((entry or {}).get("commands", []))
            return out
    out["why"] = f"manifest declares no `{COMMAND}` command"
    return out


def manifest_matches_pin(manifest: dict, pins: dict) -> bool:
    """Does the checked-in manifest agree with the pinned version?

    A disagreement is a refusal rather than a silent upgrade: floating
    to whatever NuGet serves today is exactly what "pinned" rules out.
    """
    wanted_id = str(pins["vpm"]["package_id"]).lower()
    wanted_version = str(pins["vpm"]["version"])
    return (str(manifest.get("package_id", "")).lower() == wanted_id
            and manifest.get("version") == wanted_version)


# =====================================================================
# How VPM is actually invoked
# =====================================================================

@dataclass(frozen=True)
class Invocation:
    """A way to run VPM: the argv prefix, and where to run it."""

    mode: str
    prefix: tuple[str, ...]
    cwd: str | None = None
    detail: dict = field(default_factory=dict)

    def argv(self, *args) -> tuple[str, ...]:
        return self.prefix + tuple(str(a) for a in args)

    def as_dict(self) -> dict:
        return {"mode": self.mode, "prefix": list(self.prefix),
                "cwd": self.cwd, "why": MODE_WHY.get(self.mode, ""),
                **self.detail}


def local_tool_invocation(dotnet_exe: str,
                          repo_root: Path | str) -> Invocation:
    """`<dotnet> tool run vpm`, run from the repo so the manifest is found.

    The cwd is not decoration. The SDK locates a local tool by walking
    UP from the working directory looking for `.config/dotnet-tools.json`;
    run it from anywhere else and the pinned manifest is simply not in
    scope. This is passed explicitly rather than inherited.
    """
    return Invocation(
        mode=MODE_LOCAL_TOOL,
        prefix=(str(dotnet_exe), "tool", "run", COMMAND),
        cwd=str(repo_root),
        detail={"manifest": str(manifest_path(repo_root))},
    )


def dll_invocation(dotnet_exe: str, dll_path: str) -> Invocation:
    """`<dotnet> <vpm.dll>` -- the framework-dependent model, explicit."""
    return Invocation(
        mode=MODE_DOTNET_DLL,
        prefix=(str(dotnet_exe), str(dll_path)),
        cwd=None,
        detail={"entry_point": str(dll_path)},
    )


def global_shim_invocation(shim_path: str) -> Invocation:
    """The patched apphost. Tried last, and never trusted in advance."""
    return Invocation(
        mode=MODE_GLOBAL_SHIM,
        prefix=(str(shim_path),),
        cwd=None,
        detail={"apphost": str(shim_path)},
    )


def package_cache_roots(env: dict) -> list:
    """Where a restored package legitimately lives on this machine.

    Two places, both official, neither a copy this code made: the NuGet
    global packages folder that `dotnet tool restore` populates, and the
    global tool store that `dotnet tool install --global` populates.
    Nothing is ever executed out of a temp directory.
    """
    out = []
    explicit = env.get("NUGET_PACKAGES")
    if explicit:
        out.append(Path(explicit))
    profile = env.get("USERPROFILE") or env.get("HOME")
    if profile:
        out.append(Path(profile) / ".nuget" / "packages")
        out.append(Path(profile) / ".dotnet" / "tools" / ".store")
    return out


def find_tool_dll(pins: dict, env: dict, *, exists) -> dict:
    """Locate the PINNED version's entry-point DLL. Never another one.

    Version-pinned by construction: the path contains the version, so a
    different version on the machine cannot be picked up by accident.
    """
    package_id = str(pins["vpm"]["package_id"]).lower()
    version = str(pins["vpm"]["version"])
    entry = f"{COMMAND}.dll"
    searched: list = []

    for root in package_cache_roots(env):
        # The NuGet global-packages layout.
        base = root / package_id / version / "tools"
        # The global tool store nests the package inside its own dir.
        store = (root / package_id / version / package_id / version
                 / "tools")
        for tools_dir in (base, store):
            for tfm in ("net8.0", "net7.0", "net6.0"):
                candidate = tools_dir / tfm / "any" / entry
                searched.append(str(candidate))
                if exists(str(candidate)):
                    return {"found": True, "path": str(candidate),
                            "package_id": package_id, "version": version,
                            "searched": searched}
    return {"found": False, "package_id": package_id, "version": version,
            "searched": searched,
            "why": f"no {entry} for {package_id} {version} in any "
                   f"package cache; run `dotnet tool restore` first"}


# =====================================================================
# Turning a refusal into evidence instead of a traceback
# =====================================================================

def blocked_evidence(*, argv, cwd, winerror=None, message="",
                     source="", stderr="") -> dict:
    """One shape for "Windows would not run this", whoever noticed.

    `source` names WHICH executable was refused -- the global shim, the
    local tool invocation, or some other child -- because "vpm is
    blocked" and "the dotnet host is blocked" call for entirely
    different responses and must never be reported as the same thing.
    """
    out = {
        "blocked": True,
        "attempted": argv[0] if argv else None,
        "argv": list(argv),
        "cwd": cwd,
        "source": source,
        "winerror": winerror,
        "windows_message": message,
        "guidance": GUIDANCE,
        "policy_recognised": winerror in POLICY_WINERRORS,
    }
    if winerror in POLICY_WINERRORS:
        out["winerror_meaning"] = POLICY_WINERRORS[winerror]
    if stderr:
        out["stderr_tail"] = stderr[-2000:]
    return out


def looks_policy_blocked(text: str) -> bool:
    """Did a CHILD get refused, with the news arriving as text?

    When we launch the blocked file ourselves the OS raises and we catch
    it. When `dotnet` launches it, all we get is its stderr, so this
    reads that -- as a heuristic, with the raw text always preserved
    beside the verdict so a wrong guess is visible rather than binding.
    """
    low = (text or "").lower()
    return any(phrase in low for phrase in _BLOCK_PHRASES)
