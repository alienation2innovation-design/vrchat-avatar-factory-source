@echo off
REM ---------------------------------------------------------------------------
REM AF-WAVE  --  one operator command, N concurrent sanctioned workers.
REM
REM     af-wave.cmd prepare rc1g-wave-a            claim every lane's worktree
REM     af-wave.cmd prepare rc1g-wave-a --dry-run  show the plan, claim nothing
REM     af-wave.cmd launch rc1g-wave-a             preflight, launch, live board
REM     af-wave.cmd launch rc1g-wave-a --dry-run   validate all, launch nothing
REM     af-wave.cmd launch rc1g-wave-a --smoke     one lane, bounded probe
REM     af-wave.cmd status rc1g-wave-a             one-shot board
REM     af-wave.cmd collect rc1g-wave-a            ONE report for the Lead
REM     af-wave.cmd stop   rc1g-wave-a             stop this wave's OWN workers
REM
REM `prepare` THEN `launch`. Launch refuses any lane that was not claimed,
REM and before `prepare` existed that claim was one hand-typed broker command
REM per lane -- N commands in front of the one command that was supposed to be
REM the whole operator interface. `prepare` is idempotent: a lane already
REM claimed is reported and left alone.
REM
REM `collect` is the other end of the same flow: N broker states and N lane
REM reports become ONE report the Lead can act on -- what delivered, whose
REM evidence drifted since it finished, and which decisions need a human.
REM It is read-only and it never judges whether the findings are GOOD.
REM
REM ONLY `launch` REFUSES TO RUN INSIDE A CLAUDE SESSION, and that asymmetry is
REM deliberate. Launch mints sanctioned worker sessions, which a sanctioned
REM session may not do by proxy. Prepare, collect and status validate, read
REM and report; that is Lead work, and the Lead is a session.
REM
REM THE SUBCOMMAND IS REQUIRED. It is not optional shorthand.
REM
REM wave.py's main() carries a shim that prepends "launch" when the first
REM argument is not a known subcommand and does not start with "-". That
REM shim can never fire through THIS file, because this file always passes
REM --repo-root first, so argv[0] is always "--repo-root". Dropping the
REM subcommand here gets you:
REM
REM     af-wave: error: argument command: invalid choice: 'rc1g-wave-a'
REM
REM The header used to document the bare form. It was wrong, and it was
REM wrong for every wave this project has launched.
REM
REM A LEAD SESSION MAY RUN THIS. An ordinary PowerShell may too.
REM
REM It used to refuse any Claude session, on the grounds that a sanctioned
REM session cannot mint its own sanction and would be minting sanctions for
REM its workers by proxy. Gary OS ADR-028 deleted the Gatekeeper: a sanction
REM now carries no capability at all, only attribution and the launcher's
REM credential isolation, so there is nothing left to launder. One-action
REM fan-out from a Lead is the point of this command.
REM
REM WHAT IT STILL REFUSES IS A WAVE INSIDE A WAVE. Every worker carries
REM AF_WAVE_WORKER, and launching from a process that holds it is refused --
REM a wave of waves is exponential. That is lineage, not a guess about which
REM program you are running in. `--dry-run` is exempt everywhere: it spawns
REM nothing at all.
REM
REM This launcher mints nothing itself. It runs the real Gary OS launcher once
REM per lane; each of those mints its own token, writes its own marker, and
REM deletes exactly that marker on exit.
REM
REM Keep this file pure ASCII -- cmd.exe reads it in the OEM codepage.
REM ---------------------------------------------------------------------------
setlocal

set "AF_ROOT=%~dp0"
if "%AF_ROOT:~-1%"=="\" set "AF_ROOT=%AF_ROOT:~0,-1%"

if not exist "%AF_ROOT%\tools\af\wave.py" (
    echo [af-wave] FATAL: %AF_ROOT% is not the Avatar Factory repo root.
    echo           Expected: %AF_ROOT%\tools\af\wave.py
    exit /b 2
)

python "%AF_ROOT%\tools\af\wave.py" --repo-root "%AF_ROOT%" %*
exit /b %errorlevel%
