@echo off
REM ---------------------------------------------------------------------------
REM AF-MESHY  --  one operator command, one generation campaign, once.
REM
REM     af-meshy.cmd preflight lord-zyvrax                    LIVE-0. free.
REM     af-meshy.cmd refs      lord-zyvrax                    build + sheet. free.
REM     af-meshy.cmd run       lord-zyvrax --dry-run          submits nothing
REM     af-meshy.cmd live1     lord-zyvrax --confirm-spend MESHY-LIVE-1
REM     af-meshy.cmd resume    lord-zyvrax                    free, always
REM     af-meshy.cmd status    lord-zyvrax
REM     af-meshy.cmd report    lord-zyvrax
REM     af-meshy.cmd cli-contract
REM
REM ONE COMMAND. Not several terminals, and not several confirmations. An
REM operator who has to run four commands in the right order to spend money
REM safely will one day run three.
REM
REM `lord-zyvrax` is an alias for the campaign id
REM `beeruz-meshy-7-live1`. That id keeps its original spelling:
REM it is a key in the durable spend ledger, and renaming it
REM would orphan every slot already paid for.
REM A campaign id, or a path to a campaign .json, works just as well.
REM
REM --dry-run IS THE DEFAULT POSTURE FOR ANYTHING NEW. It prints the exact
REM request with every image replaced by its view id, its sha256 prefix and
REM its size, and submits nothing.
REM
REM `--confirm-spend` IS REQUIRED FOR EVERY POST THAT COSTS MONEY. A missing
REM token, a wrong token, or the flag being absent all mean the same thing:
REM refuse, and print what was needed.
REM
REM `resume` NEVER COSTS A CREDIT. Interrupt a run at any point -- Ctrl-C, a
REM closed window, a reboot -- and `resume` continues from the durable record.
REM It is the same code path as `run` with the submit branch unreachable.
REM
REM RUN THIS FROM AN ORDINARY POWERSHELL, NOT FROM INSIDE A CLAUDE SESSION.
REM
REM That is not a style preference and it is not on trust:
REM factory.generation.netguard refuses live egress when a Claude / Gary OS
REM session marker is in the environment, when the calling code resolves
REM inside worktrees/, and under pytest. A sanctioned session cannot mint its
REM own sanction, and that rule now covers money as well as workers. LIVE-0
REM and LIVE-1 are Gary's to run, by construction.
REM
REM Exit codes match the factory CLI: 0 ok, 1 refused or failed, 2 usage.
REM
REM Keep this file pure ASCII -- cmd.exe reads it in the OEM codepage.
REM ---------------------------------------------------------------------------
setlocal

set "AF_ROOT=%~dp0"
if "%AF_ROOT:~-1%"=="\" set "AF_ROOT=%AF_ROOT:~0,-1%"

if not exist "%AF_ROOT%\tools\af\campaign.py" (
    echo [af-meshy] FATAL: %AF_ROOT% is not the Avatar Factory repo root.
    echo            Expected: %AF_ROOT%\tools\af\campaign.py
    exit /b 2
)

python "%AF_ROOT%\tools\af\campaign.py" --repo-root "%AF_ROOT%" %*
exit /b %errorlevel%
