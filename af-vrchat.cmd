@echo off
REM ---------------------------------------------------------------------------
REM AF-VRCHAT  --  one operator command, one ready VRChat creator environment.
REM
REM     af-vrchat.cmd status        what is on this machine. Changes nothing.
REM     af-vrchat.cmd plan          what it WOULD do. Changes nothing.
REM     af-vrchat.cmd vpm-check     prove VPM can actually RUN here.
REM     af-vrchat.cmd bootstrap     do it. Idempotent. Resumable.
REM
REM     af-vrchat.cmd bootstrap --accept-module-eula
REM                                 accept Unity's module licence
REM                                 terms for THAT RUN ONLY. Only
REM                                 after bootstrap has stopped at
REM                                 the licence gate and printed
REM                                 what acceptance covers. The
REM                                 config pin stays false.
REM
REM STATE FLOW
REM
REM   .NET 8 -> VPM (repo-local) -> VPM templates -> Unity CLI
REM     -> [Unity Hub only if VPM cannot see the editor]
REM     -> Unity 2022.3.22f1 -> Android support -> VCC
REM     -> Avatar project -> VPM resolve
REM
REM Unity infrastructure goes through Unity CLI, pinned to 1.0.0-beta.6.
REM VPM keeps every VRChat responsibility. See docs\LB-ENV1-UNITY-CLI.md.
REM
REM WHY vpm-check EXISTS
REM
REM Windows App Control refused to launch the global VPM tool on this
REM machine (Code Integrity event 3077 naming .dotnet\tools\vpm.exe).
REM VPM is now run as a repo-owned LOCAL dotnet tool, pinned in
REM .config\dotnet-tools.json, which executes vpm.dll through the trusted
REM dotnet host instead of an unsigned apphost. vpm-check proves that on
REM the real machine: the host runs, the pinned restore works, and
REM `dotnet tool run vpm --version` answers. It restores a NuGet package,
REM so like bootstrap it must be run from an ordinary PowerShell.
REM See docs\LB-ENV1-VPM-APP-CONTROL.md.
REM
REM RUN `bootstrap` FROM AN ORDINARY POWERSHELL, NOT FROM INSIDE A CLAUDE
REM SESSION. `status` and `plan` work anywhere, because observing changes
REM nothing.
REM
REM That is not a style preference and it is not on trust. bootstrap.py
REM refuses to execute when a Claude / Gary OS session marker is in the
REM environment, for the same reason factory.generation.netguard refuses live
REM egress: a sanctioned session cannot mint its own sanction. That rule was
REM written for money. Installing software, elevating through UAC and signing
REM into accounts sit on the same side of it.
REM
REM WHAT TO EXPECT THE FIRST TIME
REM
REM Windows will raise UAC prompts for Unity Hub, the Unity editor and the
REM Creator Companion. Approve them; the run carries on. A UAC dialog is a
REM prompt, not a stopping point.
REM
REM It DOES stop for a Unity licence activation or an account sign-in,
REM because no command line can supply those. When it stops it prints exactly
REM one thing to do, having already written the checkpoint. Do that one thing
REM and run this same command again -- it resumes from the machine's real
REM state rather than starting over.
REM
REM Rerunning when the environment is already READY changes nothing at all.
REM
REM Exit codes match the factory CLI: 0 READY, 1 not ready, 2 usage.
REM
REM Keep this file pure ASCII -- cmd.exe reads it in the OEM codepage.
REM ---------------------------------------------------------------------------
setlocal

set "AF_ROOT=%~dp0"
if "%AF_ROOT:~-1%"=="\" set "AF_ROOT=%AF_ROOT:~0,-1%"

if not exist "%AF_ROOT%\factory\vrchat\bootstrap.py" (
    echo [af-vrchat] FATAL: %AF_ROOT% is not the Avatar Factory repo root.
    echo             Expected: %AF_ROOT%\factory\vrchat\bootstrap.py
    exit /b 2
)

cd /d "%AF_ROOT%"
python -m factory.cli vrchat %*
exit /b %errorlevel%
