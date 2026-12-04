"""The Unity CLI: how it is found, pinned, and asked what it can do.

WHY THIS EXISTS AT ALL

Unity's standalone CLI is the supported automation surface for new
scripts and CI. It installs editors and modules, it exposes
``unity hub install``, and it can operate without Unity Hub at all --
which matters here, because the old Hub CLI is deprecated from Hub
3.18.0 onward and this pipeline was routing every Unity operation
through a component it may not need.

VPM keeps everything VRChat-specific: templates, project creation and
registration, ``com.vrchat.base`` / ``com.vrchat.avatars``, resolution.
Unity CLI takes Unity *infrastructure*: editors and modules. Neither
tool is asked to do the other's job.

THE RULE THIS MODULE IS BUILT AROUND

**The CLI is experimental, and its flags are its own business.** This
module does not carry a table of beta.6 syntax copied out of
documentation written for some other release. It captures the CLI's own
``--help`` and derives the command from that -- and when the help does
not say what it needs to know, it produces **no command at all** and
names exactly which output was missing what.

That is not caution for its own sake. A guessed flag on an experimental
CLI fails at install time, halfway through, with an error about
something else entirely. A refusal to guess fails at plan time, in one
line, naming the gap.

WHAT WAS MEASURED, AND WHEN

Live on this machine, 2026-08-31, read-only::

    winget --version                      -> v1.29.290
    winget list --id Unity.CLI -e         -> rc 2316632084
                                             "No installed package found
                                              matching input criteria."
    shutil.which("unity")                 -> None
    %LOCALAPPDATA%\\Microsoft\\WindowsApps  -> exists, no unity entry
    %ProgramFiles%\\WindowsApps            -> PermissionError (ACL'd)

Note that ``winget list`` answers "not installed" with a **huge**
non-zero return code, not 1. Reading return codes here would be a third
repetition of the mistake this repo has now made twice with VPM.
"""
from __future__ import annotations

import json
import pathlib
import re
from pathlib import Path

#: The app execution alias a Windows MSIX package publishes. This is
#: where `winget.EXE` itself lives on this machine, which is the reason
#: to look here first: an MSIX CLI is reachable by name long before
#: anything has been added to PATH by hand.
ALIAS_DIRS = (("LOCALAPPDATA", Path("Microsoft") / "WindowsApps"),)

EXE = "unity.exe"

#: `winget list` when the package is absent. Measured, and matched on
#: TEXT: the return code for this is 2316632084, which no caller should
#: ever be asked to recognise.
NOT_INSTALLED_PHRASES = (
    "no installed package found",
    "no installed package matching",
)

#: The help pages worth capturing, and the name each is filed under.
#: `unity releases` is included because an archived editor may need a
#: changeset, and if it does, this is where the changeset comes from.
CAPABILITY_COMMANDS = (
    ("root", ("--help",)),
    ("hub", ("hub", "--help")),
    ("install", ("install", "--help")),
    ("install-modules", ("install-modules", "--help")),
    ("releases", ("releases", "--help")),
)

#: Measured global flags. The CLI speaks JSON and NDJSON on request,
#: which is what makes any of this parseable rather than scraped:
#:     unity --format ndjson --no-banner releases ...
#:     unity --format json   --no-banner install <v> --dry-run
JSON = ("--format", "json", "--no-banner")
NDJSON = ("--format", "ndjson", "--no-banner")

#: A section heading, with or without content on the same line. The
#: real CLI writes `Usage: unity install|i [options] [version]` inline
#: and `Options:` on its own -- a parser that only knew the second shape
#: never saw a usage line at all.
_SECTION = re.compile(r"^([A-Za-z][A-Za-z ]*):(?:\s+(.*))?$")
_LONG_OPTION = re.compile(r"(--[A-Za-z][A-Za-z0-9-]*)")
_ANGLE_ARG = re.compile(r"[<\[]([A-Za-z][A-Za-z0-9_.-]*)(?:\.\.\.)?[>\]]")


# =====================================================================
# Discovery
# =====================================================================

def executable_candidates(env: dict, *, which=None) -> list:
    """Every place a Unity CLI could answer from. PATH is not the first.

    An MSIX package does not put anything on PATH in the usual sense --
    it publishes an **app execution alias**, a zero-byte reparse point
    under ``%LOCALAPPDATA%\\Microsoft\\WindowsApps``. That directory
    happens to be on PATH by default, but relying on that is how the
    .NET SDK went missing for a whole milestone. Look in the place, then
    ask PATH, then take whatever ``which`` says.
    """
    out: list = []
    for key, tail in ALIAS_DIRS:
        base = env.get(key)
        if base:
            out.append(str(Path(base) / tail / EXE))
    for entry in (env.get("PATH") or "").split(";"):
        entry = entry.strip().strip('"')
        if entry:
            out.append(str(Path(entry) / EXE))
    if which is not None:
        out.append(which("unity"))
    seen, unique = set(), []
    for item in out:
        if not item:
            continue
        key = str(item).lower()
        if key not in seen:
            seen.add(key)
            unique.append(str(item))
    return unique


def winget_list_argv(pins: dict) -> tuple:
    """Ask winget what it believes is installed. Read-only."""
    return ("winget", "list", "--id", str(pins["unity_cli"]["package_id"]),
            "-e", "--disable-interactivity")


def install_argv(pins: dict) -> tuple:
    """The pinned, exact, non-interactive install.

    ``--version`` is the whole point: without it winget takes whatever
    is current, and the mission for an *experimental* CLI is explicitly
    not to float to a newer beta during an ordinary bootstrap. Raising
    the pin is an edit to the config file, with a new measurement.
    """
    cli = pins["unity_cli"]
    return ("winget", "install", "--exact", "--id", str(cli["package_id"]),
            "--version", str(cli["winget_version"]),
            "--source", str(cli.get("winget_source", "winget")),
            "--accept-package-agreements", "--accept-source-agreements",
            "--disable-interactivity")


def parse_winget_list(ran) -> dict:
    """Did winget say the package is installed, and at what version?

    By TEXT, never by return code -- ``winget list`` answers "not
    installed" with 2316632084.
    """
    text = f"{ran.stdout}\n{ran.stderr}"
    low = text.lower()
    if any(phrase in low for phrase in NOT_INSTALLED_PHRASES):
        return {"installed": False,
                "why": "winget reports no installed package"}
    for line in text.splitlines():
        if "unity.cli" in line.lower():
            # "Unity CLI  Unity.CLI  1.0.0.20006  winget"
            parts = [p for p in re.split(r"\s{2,}", line.strip()) if p]
            version = next((p for p in parts
                            if re.fullmatch(r"[\d.]+", p)), None)
            return {"installed": True, "version": version,
                    "line": line.strip()}
    return {"installed": None,
            "why": "winget's answer could not be read either way"}


# =====================================================================
# Capabilities -- what THIS build of the CLI actually accepts
# =====================================================================

def releases_argv(pins: dict) -> tuple:
    """Ask the CLI's own release catalog what it can resolve.

    `--since` is derived from the pinned version's own year rather than
    written down, so raising the Unity pin does not silently narrow the
    query out from under it.
    """
    version = str(pins["unity"]["version"])
    year = version.split(".")[0]
    return (*NDJSON, "releases", "--lts", "--since", year,
            "--limit", "1000")


def dry_run_argv(pins: dict) -> tuple:
    version = str(pins["unity"]["version"])
    return (*JSON, "install", version, "--dry-run")


def modules_list_argv(pins: dict) -> tuple:
    """`unity modules list <version>` -- the canonical module listing.

    Measured: it reads the INSTALLED editor's own metadata, and answers
    `Editor <v> is not installed.` for one that is absent.
    """
    return (*JSON, "modules", "list", str(pins["unity"]["version"]))


def module_dry_run_argv(pins: dict, module: str) -> tuple:
    """Ask the CLI to resolve a module and its dependencies, installing
    nothing.

    THIS IS THE DISCOVERY THAT WORKS ON THIS MACHINE, and the reason is
    worth writing down. The Unity CLI installed 2022.3.22f1 without
    writing a `modules.json` beside it -- the directory holds only
    `Editor/`, where a Hub-installed editor also has `modules.json` and
    `metadata.hub.json`. So every listing that reads local metadata is
    empty:

        unity modules list 2022.3.22f1        -> data: []
        unity install-modules -e ... -l       -> data: []
        unity install-modules -e ... -m android
            -> Missing module "android". Skipping..
               No modules found to install.

    while the same request against the release catalog succeeds:

        unity install 2022.3.22f1 --module android --dry-run
        -> success, alreadyInstalled: true, and NINE modules resolved
           by name and size.

    So the editor install command doubles as the module installer, and a
    dry run of it is how the module set is measured rather than assumed.
    """
    return (*JSON, "install", str(pins["unity"]["version"]),
            "--module", module, "--dry-run", "--non-interactive",
            "--yes")


def list_components_argv(pins: dict) -> tuple:
    """Measured: this is what this build exposes, and it needs the editor.

    Before the editor exists it answers

        success = false
        message = "Editor 2022.3.22f1 is not installed."

    which is a DEFERRAL, not a failure -- the question simply cannot be
    asked yet.
    """
    version = str(pins["unity"]["version"])
    return (*JSON, "install", version, "--list-components")


def parse_ndjson(text: str) -> list:
    """One JSON object per line, skipping anything that is not one."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def parse_json_object(text: str) -> dict | None:
    """The first JSON object in the output, or None.

    `--no-banner` should make the output pure JSON. This still looks for
    the object rather than assuming the whole stream is one, because a
    warning line prepended by a beta CLI should degrade to "unreadable",
    never to a wrong answer.
    """
    text = (text or "").strip()
    if not text:
        return None
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:
        for end in range(len(text), start, -1):
            chunk = text[start:end]
            try:
                value = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            return value if isinstance(value, dict) else None
        start = text.find("{", start + 1)
    return None


def unwrap(payload) -> tuple:
    r"""Unity CLI's JSON envelope, opened. Measured, not assumed.

    Every `--format json` answer on this build is shaped::

        {
          "success": false,
          "command": "license",
          "data": null,
          "errors": [{"code": "LICENSING_CLIENT_UNAVAILABLE",
                      "message": "Can't reach the Unity licensing
                                  client. ..."}],
          "warnings": []
        }

    The interesting fields live in `data`, and error codes live in
    `errors[].code` -- NOT at the top level. Reading the flattened
    summary shape instead would have quietly broken more than the
    licence: `install --dry-run` reports its version, `alreadyInstalled`
    and `downloadSize` inside `data` too, so the editor would have gone
    on being "unresolvable" for a reason that was never true.

    Returns (body, codes, messages). A payload that is not an envelope
    is returned as its own body, so a flat answer still works.
    """
    if not isinstance(payload, dict):
        return {}, [], []

    codes, messages = [], []
    for entry in payload.get("errors") or []:
        if isinstance(entry, dict):
            if entry.get("code"):
                codes.append(str(entry["code"]))
            if entry.get("message"):
                messages.append(str(entry["message"]))
        elif isinstance(entry, str):
            messages.append(entry)
    if payload.get("code"):
        codes.append(str(payload["code"]))
    if payload.get("message"):
        messages.append(str(payload["message"]))

    if "data" in payload:
        data = payload.get("data")
        if isinstance(data, dict):
            body = dict(data)
        elif isinstance(data, list):
            body = {"items": list(data)}
        else:
            body = {}
    else:
        body = {k: v for k, v in payload.items()
                if k not in ("errors", "warnings", "command")}
    body["success"] = payload.get("success", body.get("success"))
    return body, codes, messages


def catalog_rows(releases: list) -> list:
    """NDJSON rows, each unwrapped if it happens to be an envelope."""
    out = []
    for row in releases:
        if isinstance(row, dict) and "data" in row:
            body, _, _ = unwrap(row)
            items = body.get("items")
            if isinstance(items, list):
                out.extend(i for i in items if isinstance(i, dict))
                continue
            out.append(body)
        elif isinstance(row, dict):
            out.append(row)
    return out


def catalog_entry(releases: list, version: str) -> dict | None:
    """The pinned version's own row, matched EXACTLY.

    Never "latest", never an LTS alias. VRChat pins one editor and
    content built on another may not load correctly, so a near miss is
    a miss.
    """
    for entry in catalog_rows(releases):
        if entry.get("version") == version:
            return entry
    return None


def parse_components(payload: dict | None) -> dict:
    """Module ids from `install <v> --list-components`.

    THE SHAPE OF SUCCESS HERE IS NOT MEASURED. Only the failure was:

        {"success": false,
         "message": "Editor 2022.3.22f1 is not installed."}

    So this reads several plausible shapes and, when none of them fits,
    says so and returns nothing. An unrecognised payload must never
    become an empty module list that reads as "no modules needed".
    """
    if not isinstance(payload, dict):
        return {"available": False,
                "why": "no JSON object came back from --list-components"}
    body, codes, messages = unwrap(payload)
    if body.get("success") is False:
        message = messages[0] if messages else ""
        return {"available": False, "message": message, "codes": codes,
                "editor_missing": "not installed" in message.lower(),
                "why": message or "the CLI reported failure"}

    if "items" in body and isinstance(body["items"], list):
        ids = _component_ids(body["items"])
        if ids:
            return {"available": True, "ids": ids, "key": "data",
                    "raw_keys": sorted(body)}
    for key in ("components", "modules", "result"):
        raw = body.get(key)
        if raw is None:
            continue
        ids = _component_ids(raw)
        if ids:
            return {"available": True, "ids": ids, "key": key,
                    "raw_keys": sorted(body)}
    return {"available": False, "raw_keys": sorted(body),
            "why": "the --list-components payload did not carry a "
                   "recognisable list of module ids; refusing to read "
                   "an unknown shape as an empty one"}


def _component_ids(raw) -> list:
    """Ids out of a list of strings, or of objects with an id-ish key."""
    out = []
    if isinstance(raw, dict):
        raw = raw.get("components") or raw.get("modules") or list(raw)
    if not isinstance(raw, list):
        return out
    for item in raw:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            for key in ("id", "name", "module", "componentId"):
                value = item.get(key)
                if isinstance(value, str) and value:
                    out.append(value)
                    break
    return out


#: Unity's own words when a module install stops for licence terms.
#: Matched on the CLI's message rather than on an exit code, because 6
#: is `COMMAND_FAILED` for everything from "Editor already installed" to
#: "No modules found to install".
EULA_SIGNATURE = (
    "require license acceptance",
    "requires license acceptance",
    "--accept-eula",
)


def needs_module_eula(*texts) -> bool:
    """Did Unity stop because module licence terms need accepting?

    Measured, verbatim, from `unity doctor --tail` for the process that
    returned 6 at 11:11:17.637 on 2026-08-31::

        { command: 'install', code: 'COMMAND_FAILED',
          message: 'One or more modules require license acceptance.
                    Pass --accept-eula to accept all module license
                    terms and proceed.' }
    """
    haystack = " ".join(t or "" for t in texts).lower()
    return any(sign in haystack for sign in EULA_SIGNATURE)


#: Unity's sentence, in full. Not our wording -- this is exactly what
#: `unity install` prints and what its own log records. It is named here
#: so a capture that arrives truncated can be recognised as a truncation
#: of THIS, rather than quoted to Gary half-finished.
EULA_SENTENCE = ("One or more modules require license acceptance. Pass "
                 "--accept-eula to accept all module license terms and "
                 "proceed.")


def eula_message(*texts) -> str:
    """Unity's sentence, returned as Unity wrote it.

    Quoted rather than summarised. The CLI exposes no licence identity,
    no terms text and no URL -- measured: a module dry run returns ids,
    names and sizes and nothing else -- so this sentence is the only
    licence wording Unity gives us, and paraphrasing it would be
    inventing legal text. Which makes quoting it *completely* the whole
    job.

    THE TEXT ARRIVES WRAPPED. Measured, from the real capture:

        unity.exe : Error: One or more modules require license
        acceptance. Pass --accept-eula to accept all module license
        terms and proceed.
        At line:1 char:119
        + ... | Out-Null; & 'C:\\Users\\...\\unity.exe' ...
            + CategoryInfo          : NotSpecified: (...), RemoteException
            + FullyQualifiedErrorId : NativeCommandError

    PowerShell hard-wraps a native command's stderr at the console width
    and decorates it with an error record of its own. A line-by-line
    scan matched the first fragment and quoted Gary a sentence that
    stopped at "...all module license" -- truncated mid-clause, in the
    one piece of text he is being asked to accept.

    So the search runs over the whole text with whitespace collapsed,
    and the sentence is cut at its own full stop.
    """
    for text in texts:
        if not text:
            continue
        # Collapse the wrap (and any indentation) so the sentence is
        # contiguous again, whichever stream it came from.
        flat = " ".join(str(text).split())
        if not needs_module_eula(flat):
            continue
        begin = flat.find("One or more modules")
        if begin < 0:
            continue
        flat = flat[begin:]
        stop = flat.find("proceed.")
        if stop >= 0:
            return flat[:stop + len("proceed.")].strip()
        # No full stop: the capture was cut off. If what we have is a
        # PREFIX of Unity's own sentence, complete it from the sentence
        # rather than quoting half a clause -- this is recognising a
        # truncation of a known verbatim string, not composing one.
        # Anything else is returned exactly as captured.
        partial = flat.strip()
        if EULA_SENTENCE.startswith(partial):
            return EULA_SENTENCE
        return partial
    return EULA_SENTENCE


def eula_subject(resolved: dict | None) -> dict:
    """Exactly what an acceptance would cover, and nothing more.

    Module ids, names and sizes as the CLI resolved them. No licence
    name, no summary of terms, no URL: Unity does not expose any, and a
    plausible-sounding one written here would be worse than none.
    """
    modules = list((resolved or {}).get("modules") or [])
    return {
        "modules": modules,
        "module_ids": [m.get("id") for m in modules],
        "total_bytes": (resolved or {}).get("total_bytes"),
        "licence_text_available": False,
        "note": ("Unity CLI 1.0.0-beta.6 exposes no licence identity, "
                 "terms text or URL for module EULAs -- a module dry "
                 "run returns ids, names and download sizes only. The "
                 "terms themselves are presented by Unity Hub and by "
                 "the module installers. Nothing here restates them."),
    }


def read_captured(path) -> str:
    r"""Read a file PowerShell redirected into, whatever it encoded it as.

    `1>` and `2>` in Windows PowerShell write **UTF-16LE with a BOM**, not
    UTF-8. Measured: the first bytes come back `\xff\xfe` followed by
    wide characters, and a plain UTF-8 read raises before anything can be
    diagnosed -- which would have replaced one silent evidence gap with
    another.

    Sniffs the BOM, falls back to UTF-8, and never raises: this is the
    code that explains failures, so it must not become one.
    """
    try:
        raw = pathlib.Path(path).read_bytes()
    except OSError:
        return ""
    for bom, encoding in ((b"\xff\xfe", "utf-16-le"),
                          (b"\xfe\xff", "utf-16-be"),
                          (b"\xef\xbb\xbf", "utf-8-sig")):
        if raw.startswith(bom):
            return raw.decode(encoding, errors="replace").lstrip("\ufeff")
    return raw.decode("utf-8", errors="replace")


def doctor_tail_argv(lines: int = 200) -> tuple:
    """`unity doctor --tail` -- Unity's own record of what just happened.

    This is how the rc-6 cause was actually found, after an elevated
    wrapper swallowed the child's output. Capturing it on failure turns
    that from a thing someone has to think of into something the
    bootstrap always does.
    """
    return ("--no-banner", "doctor", "--tail", str(lines))


#: Lines of `doctor` output that carry the signed-in person's identity.
#: Dropped before anything is written down: the readiness record is a
#: file Gary shares, and his name and email have no business in it.
_DOCTOR_PII_PREFIXES = ("auth.name", "auth.email", "auth.serviceAccount")


def redact_doctor(text: str, *, keep: int = 60) -> list:
    """Doctor output with the identity lines removed.

    Keeps the diagnostic value -- the recent log lines that name the
    real failure -- and drops the account block entirely rather than
    trying to mask parts of it.
    """
    out = []
    for raw in (text or "").splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.startswith(_DOCTOR_PII_PREFIXES):
            continue
        out.append(line)
    return out[-keep:]


#: Exit code for "the elevated shell never got as far as running the
#: command". Distinct from anything Unity returns, so it can never be
#: read as a Unity result -- and, crucially, never as success.
DID_NOT_RUN = 59


def _ps_quote(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def capture_script(exe: str, args, stdout_path, stderr_path) -> str:
    """The script the elevated shell runs: the command, plus its output.

    `exit $LASTEXITCODE` ALONE IS A TRAP. `$LASTEXITCODE` is set by
    native commands only. If the redirection cannot be opened -- a
    missing parent directory is enough -- the native command never runs,
    the variable is never set, and `exit $null` exits **zero**. That is
    how a repair that never started was recorded as a success, with
    empty output, skipping the diagnosis that only runs on failure.

    So the directory is created here, and a command that did not run
    comes back as `DID_NOT_RUN` rather than as 0.

    THERE IS DELIBERATELY NO `$ErrorActionPreference='Stop'` HERE.
    Measured on this machine, with it set, PowerShell treats a native
    command's *stderr output* as a terminating error and replaces the
    real exit code with 1:

        command                      Stop=true   Stop=false
        exits 6, silent                  6            6
        exits 3, writes both streams     1            3
        exits 0, writes a warning        1            0
        executable does not exist        1           59

    Unity writes to stderr constantly -- `Error: Editor already
    installed in this location.` came back on stderr with rc 6. Under
    `Stop` that becomes rc 1 and the licence refusal is invisible again,
    which is the exact failure this wrapper exists to end. A successful
    install that logs one warning would be reported as a failure too.
    """
    quote = _ps_quote
    inner = " ".join([quote(exe)] + [quote(a) for a in args])
    folder = quote(str(pathlib.PurePath(stdout_path).parent))
    return (
        f"New-Item -ItemType Directory -Force -Path {folder} "
        f"| Out-Null; "
        f"& {inner} 1> {quote(stdout_path)} 2> {quote(stderr_path)}; "
        # The command never ran, so nothing was redirected into
        # the stderr file. PowerShell still knows why: $Error
        # holds it. Write it where the bootstrap already looks.
        f"if ($null -eq $LASTEXITCODE) {{ $Error | Out-String | "
        f"Out-File -FilePath {quote(stderr_path)} -Append "
        f"-Encoding utf8; exit {DID_NOT_RUN} }}; "
        f"exit $LASTEXITCODE")


def editors_list_argv() -> tuple:
    """Ask Unity what editors it has, rather than reading directories."""
    return ("--format", "json", "--no-banner", "editors", "list")


def parse_editors(payload) -> list:
    """Unity's own editor inventory.

    Measured shape -- `unity editors list --format json`::

        {"success": true, "command": "editors", "data": [
          {"version": "2022.3.22f1", "alias": "",
           "architecture": "x86_64",
           "location": "...\\Editor\\2022.3.22f1-x86_64\\Editor\\Unity.exe",
           "modules": "Android, Android SDK & NDK Tools, OpenJDK",
           "default": false}, ...]}

    `modules` is a COMMA-SEPARATED DISPLAY STRING, not a list of ids,
    and an entry with no `location` is a release Unity knows about but
    has not installed. Both are why this is parsed rather than trusted.
    """
    body, _codes, _messages = unwrap(payload)
    # `unwrap` normalises a LIST `data` into {"items": [...]}, so the
    # rows can arrive three ways depending on how far up the envelope
    # is opened. Measured against the real payload -- guessing one shape
    # returned an empty inventory and looked exactly like "no editors".
    rows = body if isinstance(body, list) else (
        body.get("items") or body.get("data"))
    if not isinstance(rows, list):
        return []
    out = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        location = row.get("location")
        if not location:
            # Known to Unity, not installed here.
            continue
        modules = [m.strip() for m in
                   str(row.get("modules") or "").split(",") if m.strip()]
        out.append({
            "version": str(row.get("version") or ""),
            "architecture": row.get("architecture"),
            "path": location,
            "root": str(pathlib.PurePath(location).parent.parent),
            "modules": modules,
            "android": any(m.lower().startswith("android")
                           for m in modules),
        })
    return out


def describe_progress(text: str) -> str:
    """Unity's own progress, summarised for a heartbeat line.

    `unity install` emits one JSON record per tick::

        {"type":"progress","pct":2,"msg":"Downloading 2022.3.22f1...",
         "phase":"download"}

    An ELEVATED step writes those to its capture file, not to our pipe,
    so counting the lines arriving through the pipe reports `0 lines so
    far` however well the install is going -- which is what a hang looks
    like. Measured live: 295 records and 40 KB written while the
    terminal said nothing was happening.
    """
    lines = [line for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return ""
    phase = pct = message = None
    for line in reversed(lines):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get("type") != "progress":
            continue
        phase = record.get("phase")
        pct = record.get("pct")
        message = record.get("msg")
        break
    if message is None:
        return f"{len(lines)} lines written"
    where = f"{phase} " if phase else ""
    amount = f"{pct}% " if isinstance(pct, (int, float)) else ""
    return f"{where}{amount}-- {message} ({len(lines)} lines)"


def elevated_argv(exe: str, args, *, stdout_path=None,
                  stderr_path=None) -> tuple:
    """Run something through a UAC prompt, and wait for it.

    `Start-Process -Verb RunAs` is the supported Windows way to ask for
    elevation; `-Wait -PassThru` is what makes the exit code come back
    instead of the launcher returning instantly and the bootstrap
    "succeeding" while the real work is still going.

    The factory raises the prompt itself. The alternative -- printing a
    command and asking Gary to open an administrator shell and retype it
    -- is the manual reconstruction this whole capability exists to
    remove.
    """
    def quote(value) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    inner = " ".join([quote(exe)] + [quote(a) for a in args])
    if stdout_path and stderr_path:
        # THE ELEVATED PROCESS IS POWERSHELL, NOT UNITY, and that is the
        # whole point. `-Verb RunAs` goes through ShellExecute, which
        # has no stream redirection -- combining it with
        # `-RedirectStandardOutput` is not even a valid parameter set.
        # So the elevated shell runs Unity and redirects into files this
        # process owns and reads back afterwards.
        #
        # Without this the child's output goes to a console that closes,
        # and a failure arrives as a bare exit code. That is exactly how
        # `rc 6` reached Gary with nothing attached to it.
        script = capture_script(exe, args, stdout_path,
                                stderr_path)
        command = (
            f"$p = Start-Process -FilePath 'powershell' -ArgumentList "
            f"'-NoProfile','-NonInteractive','-Command',{quote(script)} "
            f"-Verb RunAs -Wait -PassThru; exit $p.ExitCode")
    else:
        command = (f"$p = Start-Process -FilePath {quote(exe)} "
                   f"-ArgumentList "
                   f"{', '.join(quote(a) for a in args)} "
                   f"-Verb RunAs -Wait -PassThru; exit $p.ExitCode")
    return ("powershell", "-NoProfile", "-Command", command)


def derive_editor_repair_argv(caps: dict, pins: dict, *,
                              management: dict, resolved=None) -> dict:
    """Repair an editor whose management metadata never got written.

    THE SUPPORTED MECHANISM, and why it is this one.

    `install-modules` is the official way to add a module to an existing
    editor, and it cannot work here: it reads `modules.json`, which does
    not exist. `install <version> --module android` resolves correctly
    in a DRY RUN -- `alreadyInstalled: true`, nine modules -- and then
    refuses for real with `Error: Editor already installed in this
    location.` That inconsistency is beta.6's, not ours.

    What is left is the documented `--force`: *"Force reinstall of an
    already-installed editor"*. Run elevated, it rewrites the editor AND
    the metadata it could not write the first time, and installs Android
    in the same pass.

    Nothing here hand-writes `modules.json`. Unity owns that file; a
    version of it invented by this repo would be a fake that looked
    exactly like the real thing.
    """
    version = str(pins["unity"]["version"])
    install = _page(caps, "install")
    options = set(install.get("options", []))

    if management.get("state") != "incomplete":
        return {"argv": None, "why": "the editor's metadata is intact"}
    if "--force" not in options:
        return {"argv": None, "why": (
            f"`unity install --help` offers no `--force`, so this build "
            f"cannot reinstall over an existing editor; its options "
            f"were {sorted(options)}")}
    version_argv = _version_argv(install, version)
    if version_argv is None:
        return {"argv": None, "why": (
            "`unity install --help` shows no way to name the editor")}

    argv = ["install", *version_argv, "--force"]
    # The pinned module, when the CLI has confirmed it resolves. Without
    # that confirmation the repair still runs -- it fixes the metadata,
    # and Android follows as its own step once `install-modules` has a
    # list to read.
    module = (_requested_module(pins, resolved)
              if resolved and resolved.get("resolved") else None)
    if module and "--module" in options:
        # One pass: the editor, its metadata, and Android.
        argv += ["--module", module]
    argv += _unattended(install, pins,
                        eula=bool(pins["unity"].get(
                            "accept_module_eula")))
    return {"argv": tuple(argv), "why": "",
            "module": module,
            "needs_elevation": not management.get("writable", True),
            "reason": management.get("why", "")}


def parse_module_dry_run(payload) -> dict:
    """The module set the CLI resolved, out of the real envelope.

    Measured shape::

        {"success": true, "command": "install",
         "data": {"alreadyInstalled": true,
                  "editor": {"version": "2022.3.22f1", ...},
                  "modules": [{"id": "android",
                               "name": "Android Build Support",
                               "downloadSize": 463586304}, ...]}}
    """
    body, codes, messages = unwrap(payload)
    if not body.get("success"):
        return {"resolved": False, "codes": codes,
                "messages": messages,
                "why": (messages[0] if messages else
                        "the CLI would not resolve that module")}
    modules = body.get("modules")
    if not isinstance(modules, list) or not modules:
        return {"resolved": False,
                "why": "the dry run named no modules to install"}
    entries = [{"id": m.get("id"), "name": m.get("name"),
                "bytes": m.get("downloadSize")}
               for m in modules if isinstance(m, dict) and m.get("id")]
    if not entries:
        return {"resolved": False,
                "why": "the dry run's module list carried no ids"}
    return {
        "resolved": True,
        "ids": [e["id"] for e in entries],
        "modules": entries,
        "total_bytes": sum(e["bytes"] or 0 for e in entries),
        "editor_already_installed": bool(body.get("alreadyInstalled")),
    }


def android_components(ids: list) -> dict:
    """Android support and its children, out of the CLI's OWN ids.

    Matched on the ids the CLI printed, never on a remembered table.
    Unity Hub called the parent `android`; a child list like
    `android-sdk-ndk-tools` / `android-open-jdk` is conventional but is
    only used here if THIS build actually names them.
    """
    lower = {i.lower(): i for i in ids}
    parent = next((lower[k] for k in lower
                   if k in ("android", "android-build-support")), None)
    if parent is None:
        parent = next((lower[k] for k in lower
                       if k.startswith("android") and "-" not in k), None)
    if parent is None:
        return {"found": False, "ids_seen": sorted(ids),
                "why": "no Android component in the CLI's own list"}
    children = sorted(v for k, v in lower.items()
                      if k.startswith("android") and v != parent)
    return {"found": True, "parent": parent, "children": children,
            "modules": [parent, *children], "ids_seen": sorted(ids)}


def parse_help(text: str) -> dict:
    """Sections, commands, arguments and options, from real help output.

    Written against what this build actually prints, not a guess at it::

        Usage: unity install|i [options] [version]

        Arguments:
          version                     Version of the editor to install

        Options:
          -c, --changeset <changeset>  Changeset for archive installs
          -m, --module <module...>     Module IDs to install

        Global Options:
          -V, --version               output the version number

    TWO THINGS THAT WOULD OTHERWISE GO WRONG, both found by running it:

    **Commands carry aliases.** The root page lists `install|i` and
    `install-modules|im`. Taking the token whole means `install` is
    "not among them" and the whole editor step disappears.

    **`--version` is a GLOBAL flag** that prints the CLI's own version.
    It appears on every page. A parser that pooled it with the command's
    own options would build `unity install --version 2022.3.22f1`, which
    asks the CLI to print its version number and install nothing. So
    `Global Options:` is kept separate and never used to build an argv.
    """
    usage, section = [], None
    commands: list = []
    arguments: list = []
    options: set = set()
    global_options: set = set()

    for raw in (text or "").splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        heading = _SECTION.match(line.strip())
        if heading and heading.group(1).strip().lower() in (
                "usage", "arguments", "options", "global options",
                "commands", "description"):
            section = heading.group(1).strip().lower()
            inline = (heading.group(2) or "").strip()
            if section == "usage" and inline:
                usage.append(inline)
                arguments.extend(_ANGLE_ARG.findall(inline))
            continue

        stripped = line.strip()
        found = _LONG_OPTION.findall(stripped)
        if section == "global options":
            global_options.update(found)
        else:
            options.update(found)

        if section == "usage":
            usage.append(stripped)
            arguments.extend(_ANGLE_ARG.findall(stripped))
        elif section == "arguments":
            angle = _ANGLE_ARG.findall(stripped)
            if angle:
                arguments.extend(angle)
            elif not stripped.startswith("-"):
                token = stripped.split()[0]
                # Description lines wrap; "(interactive selection if
                # omitted)" is not an argument name.
                if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", token):
                    arguments.append(token)
        elif section == "commands":
            first = stripped.split()
            if first and not first[0].startswith("-"):
                # `install|i` is one command with an alias, not one
                # command called "install|i".
                commands.extend(part for part in first[0].split("|")
                                if part)

    # A command's own options must not include the global ones, even
    # when a page repeats a name.
    options -= global_options
    return {"usage": usage, "commands": sorted(set(commands)),
            "arguments": sorted({a.lower() for a in arguments}),
            "options": sorted(options),
            "global_options": sorted(global_options)}


def capability_record(captured: dict) -> dict:
    """Parsed help for every page, with the raw text kept beside it."""
    out = {}
    for name, entry in captured.items():
        out[name] = {"argv": entry.get("argv"),
                     "returncode": entry.get("returncode"),
                     "raw": (entry.get("text") or "")[-4000:],
                     **parse_help(entry.get("text") or "")}
    return out


def _page(caps: dict, name: str) -> dict:
    return caps.get(name) or {}


#: What the module step is waiting for, when it is waiting rather than
#: refusing. These are different situations and only one of them is a
#: problem.
MODULES_DEFERRED = "deferred"
MODULES_READY = "ready"
MODULES_BLOCKED = "blocked"


def _unattended(page: dict, pins: dict, *, eula: bool) -> list:
    """Flags that stop an unattended run from hanging, and no others.

    A bootstrap step runs as a subprocess with its output captured and
    nothing on stdin. An interactive prompt there does not prompt -- it
    HANGS, forever, with no indication why. This build offers
    `--non-interactive` and `-y, --yes`, so both are used when the page
    actually lists them.

    `--accept-eula` is deliberately NOT among them by default. It
    accepts module licence agreements, and accepting a licence on Gary's
    behalf is not a thing this code does uninvited -- it is exactly the
    class of decision the human gates exist for. Setting
    [vrchat.unity].accept_module_eula = true is an explicit, recorded
    choice by the person entitled to make it; without it the step fails
    fast and says a licence needs accepting, which is recoverable.
    Hanging is not.
    """
    out: list = []
    options = set(page.get("options", []))
    globals_ = set(page.get("global_options", []))
    if "--non-interactive" in globals_ or "--non-interactive" in options:
        out.append("--non-interactive")
    if "--yes" in options:
        out.append("--yes")
    if eula and "--accept-eula" in options:
        out.append("--accept-eula")
    return out


def derive_editor_argv(caps: dict, pins: dict, *, catalog=None,
                       dry_run=None, interrupted: bool = False) -> dict:
    """How THIS build wants the pinned editor installed. Or nothing, and why.

    THE CHANGESET GATE IS GONE, AND THE MEASUREMENT IS WHY.

    2022.3.22f1 is archived, and the earlier design assumed an archived
    release would need a changeset -- because Unity Hub's own URLs carry
    one. That assumption was wrong for this CLI. Measured:

        unity --format ndjson --no-banner releases --lts --since 2022
        {"version":"2022.3.22f1", "stream":"LTS", "lts":true,
         "installed":false, "revisionHash":null}

        unity --format json --no-banner install 2022.3.22f1 --dry-run
        {"success":true, "alreadyInstalled":false,
         "version":"2022.3.22f1", "downloadSize":2812392448,
         "errors":[], "warnings":[]}

    The catalog resolves it with `revisionHash: null`, and the CLI's own
    dry run says it can install it. There is nothing left for a
    changeset to supply, so requiring one would be a gate invented by
    this repo rather than by the tool.

    THE CHANGESET PATH SURVIVES, for versions the catalog cannot
    resolve. It is a fallback now, not a precondition -- and it is still
    read from `unity releases`, never recalled from memory.

    The version is used EXACTLY. Never `latest`, never an LTS alias:
    VRChat pins one editor and content built on another may not load
    correctly, so a near miss is a miss.

    ``interrupted`` says a previous attempt was cut off mid-download. The
    CLI's own help offers

        --resume    Resume interrupted downloads from cache

    so the retry continues from the cache instead of fetching 2.8 GB
    again. It is added only when the help actually lists it, and only
    when there is something to resume -- a first attempt does not carry
    it, and neither does a retry after a clean failure.
    """
    version = str(pins["unity"]["version"])
    root = _page(caps, "root")
    install = _page(caps, "install")

    if root.get("commands") and "install" not in root["commands"]:
        return {"argv": None, "why": (
            f"`unity --help` lists commands {root['commands']} and "
            f"`install` is not among them; this build does not install "
            f"editors the way the plan assumed")}
    if not install:
        return {"argv": None, "why": (
            "`unity install --help` was never captured, so the syntax "
            "for installing an editor is unknown; nothing is guessed")}

    options = set(install.get("options", []))
    resolved = _resolution(catalog, dry_run, version)

    version_argv = _version_argv(install, version)
    if version_argv is None:
        return {"argv": None, "why": (
            f"`unity install --help` shows no positional <version> and "
            f"no `--version` of its own; its options were "
            f"{sorted(options)}")}

    resume = _resume_argv(install, interrupted)
    if resolved["resolvable"]:
        # The catalog knows it and the CLI's own dry run says it can be
        # installed. Nothing else is needed, and nothing else is added.
        argv = ["install", *version_argv, *resume,
                *_unattended(install, pins, eula=False)]
        return {"argv": tuple(argv), "why": "",
                "resolution": resolved,
                "changeset_required": False,
                "resuming": bool(resume),
                "options_seen": sorted(options)}

    if resolved.get("consulted") is False:
        return {"argv": None, "resolution": resolved, "why": (
            f"whether {version} resolves from the CLI's release "
            f"catalog is undetermined, because this process did not "
            f"consult it. Run the bootstrap from an ordinary "
            f"PowerShell and it will ask.")}

    changeset = str(pins["unity"].get("changeset") or "").strip()
    if "--changeset" not in options:
        return {"argv": None, "resolution": resolved, "why": (
            f"{version} could not be resolved from the CLI's release "
            f"catalog ({resolved['why']}), and this build's "
            f"`unity install --help` offers no `--changeset` fallback")}
    if not changeset:
        return {"argv": None, "resolution": resolved,
                "changeset_required": True, "why": (
                    f"{version} could not be resolved from the CLI's "
                    f"release catalog ({resolved['why']}). This build "
                    f"accepts `--changeset`, so read the revision from "
                    f"`unity releases` and record it as "
                    f"[vrchat.unity].changeset -- it must not be "
                    f"recalled from memory")}
    return {"argv": ("install", *version_argv, "--changeset", changeset,
                     *resume,
                     *_unattended(install, pins, eula=False)),
            "why": "", "resolution": resolved,
            "changeset_required": True,
            "resuming": bool(resume),
            "options_seen": sorted(options)}


def _resume_argv(page: dict, interrupted: bool) -> list:
    """`--resume`, but only when it is both offered and warranted."""
    if not interrupted:
        return []
    return ["--resume"] if "--resume" in set(
        page.get("options", [])) else []


def was_interrupted(history, step_id: str, timeout_code: int) -> bool:
    """Did a previous attempt at this step get cut off mid-flight?

    Read from the durable history rather than inferred, and it means one
    specific thing: the step ran and WE stopped it. A step that failed on
    its own merits has nothing to resume.
    """
    for entry in reversed(list(history or [])):
        if not isinstance(entry, dict) or entry.get("step") != step_id:
            continue
        # The most recent attempt is the only one that matters: if it
        # succeeded, there is no interrupted download left behind.
        return entry.get("returncode") == timeout_code
    return False


def _version_argv(page: dict, version: str) -> list | None:
    """How this page wants the editor version named.

    POSITIONAL FIRST, and that ordering is load-bearing. `--version` is
    a GLOBAL flag on this CLI that prints its own version number and
    installs nothing; the editor version is a positional argument:

        Usage: unity install|i [options] [version]

    Preferring the option would have produced `unity install --version
    2022.3.22f1` -- a command that succeeds, prints "1.0.0-beta.6", and
    leaves the machine exactly as it was.
    """
    if "version" in page.get("arguments", []):
        return [version]
    if "--version" in set(page.get("options", [])):
        return ["--version", version]
    return None


def _resolution(catalog, dry_run, version: str) -> dict:
    """Can the CLI resolve this exact version by itself?

    Two independent answers, and BOTH must agree. A catalog row alone is
    a listing; a dry run alone could succeed against something the pin
    did not name. Together they say: this version, installable, now.
    """
    out = {"resolvable": False, "version": version}

    if catalog is None:
        # Never asked, which is not the same as asked and answered no.
        # Reporting "needs a changeset" here would blame the pin for a
        # question this process declined to put.
        out["consulted"] = False
        out["why"] = ("the release catalog was not consulted, so "
                      "whether this version resolves is undetermined")
        return out
    out["consulted"] = True

    entry = catalog_entry(catalog, version)
    out["catalog_entry"] = entry
    if entry is None:
        out["why"] = "no exactly matching row in `unity releases`"
        return out
    out["revision_hash"] = entry.get("revisionHash")
    out["already_installed"] = bool(entry.get("installed"))

    if dry_run is None:
        out["why"] = "`unity install --dry-run` was not run"
        return out
    body, codes, messages = unwrap(dry_run)
    out["dry_run"] = {k: body.get(k) for k in
                      ("success", "alreadyInstalled", "version",
                       "architecture", "downloadSize")}
    out["dry_run"]["codes"] = codes
    if body.get("version") not in (None, version):
        out["why"] = (f"the dry run answered for "
                      f"{body.get('version')}, not {version}")
        return out
    if not body.get("success"):
        out["why"] = (f"`unity install {version} --dry-run` did not "
                      f"succeed: {messages or codes or body}")
        return out

    out["resolvable"] = True
    out["already_installed"] = bool(body.get("alreadyInstalled")
                                    or out.get("already_installed"))
    out["download_size"] = body.get("downloadSize")
    out["why"] = ("present in the release catalog and accepted by "
                  "`unity install --dry-run`; no changeset needed")
    return out


def derive_module_argv(caps: dict, pins: dict, *, components=None,
                       resolved=None, management=None) -> dict:
    """Android support, with the command and the ids both measured.

    DEFERRED IS NOT BLOCKED. Before the editor exists the CLI answers
    `Editor <v> is not installed.`, which is an ordering fact that
    resolves itself one step later; reporting it as blocked would stop a
    bootstrap that is working perfectly.

    AND THE COMMAND IS `install`, NOT `install-modules`. Measured on
    this machine, with the editor present:

        install-modules -e 2022.3.22f1 -m android
            -> Missing module "android". Skipping..
        install 2022.3.22f1 --module android --dry-run
            -> success, nine modules resolved, editor already installed

    `install-modules` reads the editor's local `modules.json`, which the
    CLI's own editor install never wrote. `install --module` asks the
    release catalog, and reports `alreadyInstalled: true` for the
    editor, so it adds modules without refetching 2.8 GB.

    Only the PARENT module is passed. The CLI resolves the children
    itself -- "Adding module android-ndk-r23b as dependency of
    android-sdk-ndk-tools" -- and its dependency graph is a better
    authority than a list of ours.
    """
    version = str(pins["unity"]["version"])
    root = _page(caps, "root")

    # THE METADATA CHECK COMES FIRST, because it needs no network. A
    # session does not consult the release catalog, so `resolved` is
    # None there -- and returning "deferred" before noticing the missing
    # metadata meant the repair was never derived and the run reported a
    # blocker it had simply not looked for.
    if management is not None and management.get("state") not in (
            None, "healthy"):
        return {"argv": None, "state": MODULES_BLOCKED,
                "needs_repair": True,
                "why": (
                    f"the editor's module metadata is missing, so "
                    f"`install-modules` has nothing to read: "
                    f"{management.get('why')}")}

    if components is None and resolved is None:
        return {"argv": None, "state": MODULES_DEFERRED, "why": (
            "the CLI's module list has not been asked for yet")}

    if components is not None and not components.get("available"):
        if components.get("editor_missing"):
            return {"argv": None, "state": MODULES_DEFERRED, "why": (
                f"module ids come from the CLI, and it answers "
                f"\"{components.get('message')}\" until the editor is "
                f"installed. It is asked again straight after.")}

    if resolved is None or not resolved.get("resolved"):
        why = (resolved or {}).get(
            "why", "the module set was never resolved")
        return {"argv": None, "state": MODULES_BLOCKED, "why": (
            f"the CLI would not resolve Android support for {version}: "
            f"{why}")}

    android = android_components(resolved.get("ids", []))
    if not android["found"]:
        return {"argv": None, "state": MODULES_BLOCKED, "why": (
            f"the CLI resolved {android['ids_seen']}, none of which is "
            f"an Android component")}

    # AN EXISTING EDITOR TAKES `install-modules`, NOT `install`.
    #
    # That is Unity's own contract -- `install` installs an editor,
    # `install-modules` adds modules to one that is already there -- and
    # this machine enforces it: `install 2022.3.22f1 --module android`
    # answers `Error: Editor already installed in this location.` even
    # though its own dry run reports `alreadyInstalled: true` and
    # resolves nine modules. The dry run does not reproduce the guard.
    page = _page(caps, "install-modules")
    if root.get("commands") and "install-modules" not in root["commands"]:
        return {"argv": None, "state": MODULES_BLOCKED, "why": (
            f"`unity --help` lists {root['commands']} and "
            f"`install-modules` is not among them")}
    options = set(page.get("options", []))
    if "--module" not in options:
        return {"argv": None, "state": MODULES_BLOCKED, "why": (
            f"`unity install-modules --help` shows no `--module` "
            f"option; its options were {sorted(options)}")}
    if "--editor-version" in options:
        editor_argv = ["--editor-version", version]
    elif "--version" in options:
        editor_argv = ["--version", version]
    elif "version" in page.get("arguments", []):
        editor_argv = [version]
    else:
        return {"argv": None, "state": MODULES_BLOCKED, "why": (
            f"`unity install-modules --help` shows no way to name the "
            f"editor; its options were {sorted(options)}")}

    parent = _requested_module(pins, resolved)
    eula = bool(pins["unity"].get("accept_module_eula"))
    argv = ["install-modules", *editor_argv, "--module", parent,
            *_unattended(page, pins, eula=eula)]
    return {"argv": tuple(argv), "state": MODULES_READY, "why": "",
            "module_flag": "--module", "requested": parent,
            "android": android, "resolved": resolved,
            "accept_module_eula": eula}


def _requested_module(pins: dict, resolved: dict) -> str:
    """The one module id we ask for. The CLI expands the rest.

    Taken from the pin, and only after the CLI has resolved it -- the
    pin names what to ask for, the dry run proves the CLI knows it.
    """
    wanted = [str(m) for m in pins["unity"].get("modules", [])]
    ids = resolved.get("ids", [])
    for candidate in wanted:
        if candidate in ids:
            return candidate
    return android_components(ids)["parent"]


# =====================================================================
# Licensing -- observed, and never confused with installing
# =====================================================================

#: Installing an editor and USING one are different privileges. Unity's
#: CLI downloads and installs editors on its own; a licence is what the
#: Editor needs when it RUNS. Treating a licence as a precondition for
#: the download is what deadlocked this bootstrap.
LICENCE_VALID = "valid"
LICENCE_NONE = "no_license"
LICENCE_CLIENT_UNAVAILABLE = "client_unavailable"
LICENCE_UNAUTHENTICATED = "unauthenticated"
LICENCE_UNSUPPORTED = "unsupported"
LICENCE_UNKNOWN = "unknown"

#: The code this machine actually returned. It means the licensing
#: client could not be REACHED -- it says nothing whatsoever about
#: whether a licence exists, and a Unity Personal licence had in fact
#: already been activated through Unity Hub when it appeared.
CLIENT_UNAVAILABLE_CODES = frozenset({
    "LICENSING_CLIENT_UNAVAILABLE",
    "LICENSING_CLIENT_NOT_RUNNING",
    "LICENSING_CLIENT_TIMEOUT",
})

#: Unity's own documented Windows log locations for the licensing
#: client. Surfaced as evidence when it cannot be reached -- paths and
#: file metadata only. The contents are not read into the readiness
#: record: they are Unity's logs, they can carry account detail, and the
#: record is a file Gary shares.
LICENSING_LOGS = (
    ("LOCALAPPDATA", "Unity/Unity.Licensing.Client.log"),
    ("LOCALAPPDATA", "Unity/Unity.Entitlements.Audit.log"),
    ("APPDATA", "UnityHub/logs/info-log.json"),
)


def auth_status_argv() -> tuple:
    return (*JSON, "auth", "status")


def licence_status_argv() -> tuple:
    return (*JSON, "license", "status")


def classify_licence(auth: dict | None, licence: dict | None, *,
                     auth_ran=None, licence_ran=None) -> dict:
    """Turn the CLI's two answers into one state. Six of them, on purpose.

    THE DISTINCTION THIS EXISTS TO PROTECT:

        unity auth status     -> {"success":true,"loggedIn":true,
                                  "sessionState":"fresh","mode":"oauth"}
        unity license status  -> {"success":false,
                                  "code":"LICENSING_CLIENT_UNAVAILABLE",
                                  "message":"Can't reach the Unity
                                   licensing client..."}

    on a machine where a Unity Personal licence HAD already been
    activated through Unity Hub. "I cannot reach the licensing client"
    is not "you have no licence", and collapsing the two would tell Gary
    to go and do something he had already done.
    """
    out: dict = {"state": LICENCE_UNKNOWN, "auth": auth,
                 "licence": licence}
    if auth_ran is not None:
        out["auth_argv"] = list(auth_ran.argv)
    if licence_ran is not None:
        out["licence_argv"] = list(licence_ran.argv)

    if _unsupported(auth_ran) or _unsupported(licence_ran):
        out["state"] = LICENCE_UNSUPPORTED
        out["why"] = ("this Unity CLI does not expose `auth status` / "
                      "`license status`; licence state is not "
                      "observable through it")
        return out

    auth_body, _, _ = unwrap(auth)
    licence_body, codes, messages = unwrap(licence)
    out["auth_body"] = auth_body
    out["codes"] = codes

    if auth_body.get("loggedIn") is False:
        out["state"] = LICENCE_UNAUTHENTICATED
        out["why"] = ("the Unity CLI is not signed in, so it cannot "
                      "report a licence either way")
        return out

    if not isinstance(licence, dict):
        out["why"] = ("`unity license status` returned nothing "
                      "readable; refusing to guess a licence state")
        return out

    unavailable = next((c for c in codes
                        if c.upper() in CLIENT_UNAVAILABLE_CODES), None)
    if unavailable:
        detail = messages[0] if messages else (
            "the licensing client could not be reached")
        out["state"] = LICENCE_CLIENT_UNAVAILABLE
        out["code"] = unavailable.upper()
        out["why"] = (
            f"{unavailable.upper()}: {detail} This says the client is "
            f"unreachable, NOT that a licence is missing -- a licence "
            f"activated through Unity Hub is unaffected by it.")
        return out

    if licence_body.get("success") is False:
        out["state"] = LICENCE_UNKNOWN
        out["code"] = codes[0] if codes else None
        out["why"] = (
            f"`unity license status` failed"
            f"{f' ({codes[0]})' if codes else ''}"
            f"{': ' + messages[0] if messages else ''}")
        return out

    entries = _licence_entries(licence_body)
    out["licences"] = entries
    if entries:
        out["state"] = LICENCE_VALID
        out["why"] = f"{len(entries)} licence(s) reported by the CLI"
    else:
        out["state"] = LICENCE_NONE
        out["why"] = ("the CLI reached the licensing client and it "
                      "reported no licence on this machine")
    return out


def _unsupported(ran) -> bool:
    if ran is None:
        return False
    text = f"{ran.stdout}\n{ran.stderr}".lower()
    return any(phrase in text for phrase in
               ("unknown command", "unknown option",
                "error: unknown", "is not a unity command"))


def _licence_entries(payload: dict) -> list:
    for key in ("licenses", "licences", "entries", "data", "result"):
        raw = payload.get(key)
        if isinstance(raw, list):
            return raw
        if isinstance(raw, dict) and raw:
            return [raw]
    # A flat payload that names a licence type is one licence.
    if payload.get("licenseType") or payload.get("type"):
        return [payload]
    return []


def licensing_diagnostics(env: dict, *, stat=None) -> dict:
    """Where to look when the licensing client cannot be reached.

    Unity's documented Windows logs, reported as PATHS AND METADATA and
    nothing else. Their contents are not copied into the record: they
    are Unity's logs, they can carry account detail, and the readiness
    record is a file Gary shares.
    """
    import datetime

    def default_stat(path: Path) -> dict:
        try:
            info = path.stat()
        except OSError:
            return {"exists": False}
        return {
            "exists": True, "bytes": info.st_size,
            "modified_utc": datetime.datetime.fromtimestamp(
                info.st_mtime, datetime.timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"),
        }

    stat = stat or default_stat
    logs = []
    for key, tail in LICENSING_LOGS:
        base = env.get(key)
        if not base:
            continue
        path = Path(base).joinpath(*tail.split("/"))
        logs.append({"path": str(path), **stat(path)})
    return {
        "logs": logs,
        "guidance": (
            "The Unity licensing client could not be reached. This is a "
            "licensing-CLIENT problem, not a missing licence: a licence "
            "activated through Unity Hub is still there. Open Unity Hub "
            "once to start the client, or check the logs above. Nothing "
            "here changes licensing configuration."),
    }


def provenance(pins: dict) -> dict:
    """Everything recorded about what is being installed, and from where."""
    cli = pins["unity_cli"]
    return {
        "package_id": cli["package_id"],
        "winget_version": cli["winget_version"],
        "cli_version": cli["cli_version"],
        "publisher": cli.get("publisher"),
        "installer_type": cli.get("installer_type"),
        "installer_url": cli.get("installer_url"),
        "installer_sha256": cli.get("installer_sha256"),
        "release_date": cli.get("release_date"),
        "winget_source": cli.get("winget_source"),
        "source": cli.get("source"),
        "verified_utc": cli.get("verified_utc"),
        "experimental": bool(cli.get("experimental", True)),
    }
