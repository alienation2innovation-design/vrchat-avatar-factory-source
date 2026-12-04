"""Launch the pinned Unity, run the bridge, read the answer.

THE EDITOR IS NOT GUESSED. LB-ENV1 already discovers the pinned, healthy
editor -- asking Unity CLI rather than reading a directory name, which
is the distinction that cost a whole afternoon when a completed Android
install sat in `2022.3.22f1-x86_64` while everything looked in
`2022.3.22f1`. That discovery is reused here rather than reimplemented.

THE BRIDGE SOURCES LIVE IN THE REPO. `builds/` is a build artefact and
is gitignored, so the C# under `unity/bridge/` is the source of truth
and is COPIED into the project before every run. A bridge edited inside
the project would be work nobody could review and nobody could rebuild.
"""
from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path

from factory.avatar import editor_lock
from factory.avatar import manifest as manifest_mod
from factory.avatar import stage
from factory.vrchat import probe as probes
from factory.vrchat.bootstrap import load_pins, observe

#: Where the repo keeps the Editor bridge, and where it lands.
BRIDGE_SOURCE = Path("unity") / "bridge"
BRIDGE_TARGET = Path("Assets") / "AvatarFactory" / "Editor"

#: Everything the factory writes about a run.
EVIDENCE_DIR = Path("builds") / "_avatar"

#: `-executeMethod` targets, by verb.
ENTRY_POINTS = {"inspect": "AvatarFactory.Bridge.Inspect",
                "describe": "AvatarFactory.Bridge.Describe",
                "assemble": "AvatarFactory.Bridge.Assemble",
                "test": "AvatarFactory.Bridge.Test",
                "build": "AvatarFactory.Bridge.Build",
                "publish-preflight":
                    "AvatarFactory.Bridge.PublishPreflight",
                "publish-upload":
                    "AvatarFactory.Bridge.PublishUpload",
                "auth-probe": "AvatarFactory.Bridge.AuthProbe",
                "auth-login": "AvatarFactory.Bridge.AuthLoginGate",
                "identity-reset":
                    "AvatarFactory.Bridge.IdentityReset",
                "verify": "AvatarFactory.Bridge.AvatarVerify",
                "consent-probe": "AvatarFactory.Bridge.ConsentProbe",
                "apply-metadata":
                    "AvatarFactory.Bridge.ApplyMetadata",
                # MOTION CERTIFICATION. The retargeter is the
                # authority on how this rig moves, and source-side
                # measurement cannot ask it anything.
                "motion-probe": "AvatarFactory.Bridge.MotionProbe",
                # the arm sweep in PLAY MODE: the VRChat SDK's own constraint
                # stage ticks the helpers (unity/bridge/PlayProbe.cs)
                "play-probe": "AvatarFactory.Bridge.PlayProbe"}

#: Verbs whose Editor method returns BEFORE its work is done, so
#: Unity must be left running and the bridge decides when to exit.
#: `BuildAndTest` is async and completes from the editor loop; a
#: `-quit` would kill the editor the moment the method returned.
SELF_EXITING = frozenset({"test", "build", "publish-upload",
                          "auth-probe", "consent-probe",
                          "publish-preflight", "auth-login",
                          "identity-reset", "verify",
                          "apply-metadata", "play-probe"})

#: Verbs that RENDER. `-batchmode -nographics` has no graphics device,
#: so `camera.Render()` draws nothing and produces a blank image --
#: silently, with a perfectly valid file hash. These verbs still run
#: headless (no window), just with a device available.
NEEDS_GRAPHICS = frozenset({"publish-preflight", "publish-upload"})

#: Verbs that require a HUMAN at the keyboard. They run with a visible
#: editor because their whole purpose is an interaction, and Unity
#: auto-cancels dialogs in batch mode -- which would answer for the
#: person instead of asking them.
NEEDS_A_HUMAN = frozenset({"consent-probe"})

#: Verbs that modify the Unity project, and therefore checkpoint.
WRITES_TO_PROJECT = frozenset({"assemble", "publish-upload",
                               "identity-reset"})

#: The platforms an avatar can be built for, as the factory names them
#: mapped to Unity's own `-buildTarget` values.
#:
#: WHY A SEPARATE UNITY RUN PER PLATFORM, rather than the SDK's
#: `BuildAndUploadMultiPlatform`: the SDK derives the platform it is
#: publishing for from `EditorUserBuildSettings.activeBuildTarget`
#: (measured in `VRC_EditorTools.GetCurrentBuildTargetEnum`). Its
#: multi-platform helper is `internal`, carries its state in
#: `SessionState` across domain reloads, and is built around the
#: control panel's UI. Launching Unity once per target is the supported
#: path, and it is the one a factory can actually observe.
PLATFORMS = {"pc": "StandaloneWindows64",
             "android": "Android"}

#: VRChat's own name for each platform, as its API reports it in
#: `VRCUnityPackage.Platform`.
VRCHAT_PLATFORM_NAMES = {"pc": "standalonewindows",
                         "android": "android"}

#: The default. Every existing command keeps working unchanged.
DEFAULT_PLATFORM = "pc"


#: Unity's own exit code when `-executeMethod` names something it
#: cannot find, or the method throws. Distinct from the bridge's own
#: codes, which are 0 PASS / 1 FAIL / 2 the bridge itself crashed.
UNITY_EXECUTE_FAILED = 1


class BridgeError(Exception):
    """The bridge could not be run at all."""


def find_editor(repo_root: Path, *, pins_path=None) -> dict:
    """The pinned editor, or a refusal that says why.

    Never "an editor" -- VRChat pins one, and content built on another
    may not load. A newer Unity being present is not an answer.
    """
    pins = load_pins(pins_path or
                     Path(repo_root) / "config/vrchat-environment.toml")
    found = observe(pins, Path(repo_root))
    unity = found["unity"]
    wanted = str(pins["unity"]["version"])
    if not unity.satisfied or not unity.path:
        raise BridgeError(
            f"Unity {wanted} is not usable on this machine: "
            f"{unity.detail.get('why') or 'not installed'}. "
            f"Run `af-vrchat.cmd bootstrap` first.")
    return {
        "version": wanted,
        "path": unity.path,
        "android_module": bool(unity.detail.get("android_module")),
        "duplicate_editor_dirs":
            unity.detail.get("duplicate_editor_dirs"),
    }


def sync_bridge(repo_root: Path, project_root: Path) -> dict:
    """Copy the repo's Editor bridge into the project, every run.

    Overwritten rather than merged: the repo is the source of truth, and
    a stale bridge left behind in a build directory is exactly the kind
    of invisible difference that makes one machine disagree with
    another.
    """
    source = Path(repo_root) / BRIDGE_SOURCE
    if not source.is_dir():
        raise BridgeError(f"bridge sources are missing: {source}")
    target = Path(project_root) / BRIDGE_TARGET
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    copied = []
    for item in sorted(source.iterdir()):
        if item.is_file():
            shutil.copy2(item, target / item.name)
            copied.append(item.name)
    return {"from": str(source), "to": str(target), "files": copied}


def argv(editor_path: str, project_root: Path, entry: str, *,
         report_path: Path, log_path: Path,
         manifest_path: Path | None = None,
         batch: bool = True, open_panel: bool = False,
         quit_after: bool = True,
         build_timeout: float | None = None,
         thumbnail_path=None, approvals=None,
         needs_graphics: bool = False,
         build_target: str | None = None,
         vrchat_platform: str | None = None,
         dry_run: bool = False,
         hand_plan_path=None, run_identity=None) -> tuple:
    """Unity's own supported automation switches, and nothing else.

    `-batchmode -nographics` is the headless form, and it is enough:
    measured on this machine, the VRChat Public SDK builder IS reachable
    in batch mode once the bridge opens the SDK Control Panel through
    Unity's own `EditorWindow.GetWindow`. `batch` stays a parameter
    because a GUI run is still the right tool for a human watching a
    build, not because headless cannot do the work.
    """
    out = [editor_path]
    # Editor switches a candidate's run was asked to add (AF_UNITY_EDITOR_FLAGS): the SAME closed list the registered launcher applies (tools.runtime_probe.unity_run.editor_flags;
    # anything else raises). 2026-11-19: the bridge built its own command line, so a candidate whose chain ran with --burst-disable-compilation would have been built without it.
    from tools.runtime_probe import unity_run as _ur_flags
    out += _ur_flags.editor_flags()
    if batch:
        out += ["-batchmode"]
        if not needs_graphics:
            out += ["-nographics"]
    if vrchat_platform:
        # The name VRChat uses in `VRCUnityPackage.Platform`, so the
        # upload can ask whether the package it just published is
        # actually attached to the avatar.
        out += ["-afVrchatPlatform", vrchat_platform]
    if build_target:
        # Unity's own switch. The SDK reads the ACTIVE build target to
        # decide which platform it is publishing for, so this one
        # argument is what makes a run an Android run.
        out += ["-buildTarget", build_target]
    out += [
        "-projectPath", str(project_root),
        "-executeMethod", entry,
        "-logFile", str(log_path),
        "-afOut", str(report_path),
    ]
    if manifest_path is not None:
        out += ["-afManifest", str(manifest_path)]
    if open_panel:
        # Opt-in: ask whether this Unity mode can open the SDK panel
        # at all. It decides whether build/upload can ever be headless.
        out += ["-afOpenPanel", "1"]
    if thumbnail_path is not None:
        out += ["-afThumbnail", str(thumbnail_path)]
    if hand_plan_path is not None:
        # The digits the motion probe must drive and measure, derived
        # from the anatomy contract (factory.motion.handprobe). The probe
        # has no hand of its own and refuses to run without one.
        out += ["-afHandPlan", str(hand_plan_path)]
    if run_identity:
        # THIS RUN'S IDENTITY: the bridge (unity/bridge/Bridge.cs Write) stamps it into every report it writes, and `bind_report` refuses a report
        # that carries another run's.
        out += ["-afRunId", run_identity["run_id"], "-afAvatarId", str(run_identity["avatar_id"]), "-afOperation", str(run_identity["operation"])]
        if run_identity.get("candidate_sha256"):
            out += ["-afCandidate", str(run_identity["candidate_sha256"])]
    if dry_run:
        # Runs the upload path and stops before the builder. It proves
        # identity across the scene transition without transmitting.
        out += ["-afDryRun", "1"]
    if approvals:
        # Per-run approval tokens. They are arguments rather than
        # configuration because a setting can be left switched on, and
        # a gate that can be left open is not a gate.
        if approvals.get("rights_confirmed"):
            out += ["-afRightsApproved", "yes"]
        if approvals.get("upload_approved"):
            out += ["-afUploadApproved", "yes"]
    if build_timeout is not None:
        out += ["-afBuildTimeout", str(int(build_timeout))]
        out += ["-afAuthTimeout", str(min(180, int(build_timeout)))]
        out += ["-afLoginTimeout", str(max(60, int(build_timeout) - 60))]
    if batch and quit_after:
        # Without this Unity stays open after the method returns.
        # A self-exiting verb must NOT get it: its work happens after
        # the method returns, and `-quit` would end the editor first.
        out += ["-quit"]
    return tuple(out)


def _vrchat_pids() -> set:
    """PIDs of running VRChat clients, best effort.

    Used ONLY to attribute a launch to this run. Nothing is terminated:
    a Quest-ready avatar is not worth killing somebody's session over,
    and a PID that existed before this run started is, by definition,
    not ours.
    """
    import subprocess

    try:
        done = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq VRChat.exe", "/FO", "CSV",
             "/NH"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return set()
    pids = set()
    for line in done.stdout.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) > 1 and parts[0].lower() == "vrchat.exe":
            try:
                pids.add(int(parts[1]))
            except ValueError:
                continue
    return pids


def read_report(path: Path) -> dict | None:
    """The bridge's answer, or None when it never wrote one."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _candidate_fbx_sha(repo_root, manifest, avatar_id, platform):
    """the sha256 of the candidate FBX this run will import, taken BEFORE launch (None when the manifest does not resolve one: the report is then bound to its run but not to a candidate, and says so)"""
    try:
        from factory.avatar import parity
        return parity.current_bindings(repo_root, manifest, avatar_id, platform).get("fbx_sha256") or None
    except Exception:
        return None


def bind_report(report, report_path, run_identity, started_at, candidate_after=None) -> dict:
    """Does this report belong to THIS run and to the candidate it was started on?  BOUND (stamped with this run's id, avatar, operation and - when the run knew it - the candidate sha256), FOREIGN (stamped with
    another run or candidate, written before this run started, or the candidate bytes changed under the run: refused), UNSTAMPED (no stamp, e.g. an older bridge or a path that bypasses Bridge.Write, or a stamp
    that does not carry the candidate this run was started on: kept as a DIAGNOSTIC and never establishes success), NO_REPORT."""
    if not isinstance(report, dict):
        return {"status": "NO_REPORT"}
    problems = []
    want = run_identity.get("candidate_sha256")
    if want and candidate_after and candidate_after != want:
        problems.append(f"the candidate FBX changed during the run ({want[:12]} -> {candidate_after[:12]})")
    stamp = report.get("af_run")
    try:
        if Path(report_path).stat().st_mtime < started_at - 1.0:
            problems.append("the report is older than this run")
    except OSError:
        pass
    if isinstance(stamp, dict):
        for k in ("run_id", "avatar_id", "operation"):
            if stamp.get(k) != run_identity.get(k):
                problems.append(f"{k}: report {stamp.get(k)!r}, this run {run_identity.get(k)!r}")
        if want and stamp.get("candidate_sha256") not in (None, "") and stamp.get("candidate_sha256") != want:
            problems.append(f"candidate_sha256: report {str(stamp.get('candidate_sha256'))[:12]}, this run {want[:12]}")
        if problems:
            return {"status": "FOREIGN", "problems": problems, "run_id": run_identity["run_id"]}
        if want and not stamp.get("candidate_sha256"):
            return {"status": "UNSTAMPED", "problems": ["the stamp does not carry the candidate this run was started on"], "run_id": run_identity["run_id"]}
        return {"status": "BOUND", "problems": [], "run_id": run_identity["run_id"], "candidate_sha256": want or None}
    return {"status": "FOREIGN" if problems else "UNSTAMPED", "problems": problems or ["the report carries no run stamp"], "run_id": run_identity["run_id"]}


def admit_report(report, binding):
    """(report that may establish this run's result, diagnostic report).  Only a BOUND report establishes success; a FOREIGN one is dropped and an UNSTAMPED one is kept for diagnosis only."""
    st = (binding or {}).get("status")
    if st == "FOREIGN":
        return None, None
    if st == "UNSTAMPED":
        return None, report
    return report, None


def log_tail(path: Path, lines: int = 40) -> list:
    """Unity's log, for when there is no report to read."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return [line for line in text.splitlines() if line.strip()][-lines:]


def compile_errors(path: Path) -> list:
    """Compiler errors from Unity's log.

    A project that does not compile cannot run `-executeMethod` at all,
    so the run produces no report and Unity exits non-zero with the
    reason only in the log. Surfacing it is the difference between
    "something went wrong" and a file and line number.
    """
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out = []
    for line in text.splitlines():
        if ": error CS" in line or line.startswith("Compilation failed"):
            stripped = line.strip()
            if stripped not in out:
                out.append(stripped)
    return out[:40]


def _write_resolved(evidence: Path, name: str, manifest: dict, *,
                    relay_blink_binding=None) -> str:
    """Write the manifest the Editor bridge should actually read.

    The bridge takes a PATH, not a dict, so anything resolved in
    Python -- a platform override, or a manifest a caller built
    in memory -- has to reach disk or it does not reach Unity at all.
    Private bookkeeping keys are stripped: they mean nothing to C#.
    """
    if "relay_blink_binding" in manifest:
        raise ValueError("caller-supplied Relay Blink binding refused")
    evidence.mkdir(parents=True, exist_ok=True)
    resolved = evidence / f"manifest-{name}.json"
    payload = {k: v for k, v in manifest.items()
               if not k.startswith("_")}
    if relay_blink_binding is not None:
        payload["relay_blink_binding"] = relay_blink_binding
    resolved.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return str(resolved)


def _read_log(path: Path) -> str:
    """The Unity log, for the handoff signature. Never fatal."""
    try:
        return Path(path).read_text(encoding="utf-8",
                                    errors="replace")
    except OSError:
        return ""


class _NoGuard:
    def __enter__(self):
        return {}

    def __exit__(self, *a):
        return False


class _unity_guard:
    """context: hold the Unity writer lease, then verify compilation (cached by every compilation input); `blocked` is set, and nothing is launched, when it cannot be verified"""

    def __init__(self, repo_root, verb, project_root, editor, evidence, enabled):
        self.args, self.enabled, self.lease = (repo_root, verb, project_root, editor, evidence), enabled, None

    def __enter__(self):
        if not self.enabled:
            return {}
        repo_root, verb, project_root, editor, evidence = self.args
        from factory.supervisor.lease import WriterLease
        from tools.runtime_probe import unity_run
        self.lease = WriterLease(repo_root, resource="unity", holder="bridge:" + verb, timeout=120)
        self.lease.__enter__()
        bad = unity_run.preflight([editor["path"]], project_root, evidence, memory_repo=repo_root) or unity_run.ram_refusal(repo_root, "AvatarFactory.Bridge." + verb, verb not in NEEDS_GRAPHICS, project_root, stage="job")
        return {"blocked": bad} if bad else {}

    def __exit__(self, *exc):
        if self.lease is not None:
            self.lease.__exit__(*exc)
        return False


def run(repo_root: Path, manifest: dict, *, verb: str = "inspect",
        runner=None, pins_path=None, batch: bool = True,
        timeout: float = 1800.0, on_line=None,
        open_panel: bool = False, thumbnail_path=None,
        approvals=None, dry_run: bool = False,
        platform: str = DEFAULT_PLATFORM) -> dict:
    """One bridge run, start to finish, as a record.

    Returns the record whether it worked or not. A failure that returns
    nothing is a failure nobody can diagnose.
    """
    # RESOLVED, ALWAYS. Unity's working directory is the Unity
    # project, not the repo, so a relative root would send the report
    # and the log inside builds/_unity/<project>/ -- written, but never
    # found again, and the run reported as NO_REPORT.
    repo_root = Path(repo_root).resolve()
    production_runner = runner is None             # only the real launch path takes the Unity lease and the compile preflight; an injected runner never starts Unity
    runner = runner or probes.run_command
    entry = ENTRY_POINTS.get(verb)
    if entry is None:
        raise BridgeError(f"no bridge entry point for verb {verb!r}")

    if platform not in PLATFORMS:
        raise BridgeError(
            f"unknown platform {platform!r}; "
            f"known: {', '.join(sorted(PLATFORMS))}")

    # REGION_ONLY packets (marker travels with the bytes, so copies are caught) never reach Unity, by path or by recorded hash.
    from factory.qa import packet_guard as _PG
    try:
        _PG.assert_mapping_inputs(manifest, repo_root=repo_root, what="bridge manifest")
    except _PG.RegionOnlyRefused as exc:
        raise BridgeError(str(exc)) from exc
    fbx_ref = (manifest.get("source_assets") or {}).get("fbx")
    if isinstance(fbx_ref, str):
        fbx_path = Path(fbx_ref) if Path(fbx_ref).is_absolute() else repo_root / fbx_ref
        if fbx_path.is_file():
            _why = _PG.sha_ruling_refusals(repo_root, (manifest.get("avatar") or {}).get("id") or "", _PG._sha256(fbx_path))
            if _why:
                raise BridgeError(f"unity {verb}: {fbx_ref} is not an eligible production input: {'; '.join(_why)}")
    # FAST_LOOP outputs (builds/_dev, FAST_LOOP.json, fast_loop receipts) never reach Unity.
    from factory.iterate import guard as _fast_guard
    try:
        _fast_guard.assert_manifest_certifiable(manifest, what=f"unity {verb}")
    except _fast_guard.FastLoopRefused as exc:
        raise BridgeError(str(exc)) from exc

    # UNITY HANDOFF: a DIAGNOSTIC or REVIEW_ONLY preview candidate is never a
    # production input. The FBX the manifest names is checked by hash.
    if not dry_run:
        from factory.avatar import carrier_baseline as _cb
        try:
            _cb.require_for_avatar(repo_root, (manifest.get("avatar") or {}).get("id"), where=f"unity {verb}")
        except _cb.BaselineRefused as exc:
            raise BridgeError(str(exc)) from exc
        from factory.avatar import livepreview
        _fbx = (manifest.get("source_assets") or {}).get("fbx")
        if isinstance(_fbx, str):
            _p = Path(_fbx) if Path(_fbx).is_absolute() else repo_root / _fbx
            if _p.is_file():
                try:
                    livepreview.require_production_inputs(
                        repo_root, (manifest.get("avatar") or {}).get("id") or "",
                        {livepreview.sha256_file(_p)}, where=f"unity {verb}")
                except livepreview.PreviewRefused as exc:
                    raise BridgeError(str(exc)) from exc

    # Resolved ONCE, here, so every stage below -- staging, the
    # checkpoint, the Editor bridge -- sees the same manifest and
    # cannot disagree about which FBX is being built.
    try:
        manifest = manifest_mod.for_platform(manifest, platform)
    except manifest_mod.ManifestError as exc:
        raise BridgeError(str(exc)) from exc

    from factory.avatar import relay_blink
    try:
        blink_binding = relay_blink.validate(manifest, repo_root)
    except relay_blink.BlinkError as exc:
        raise BridgeError(str(exc)) from exc

    # Review belongs to the exact neutral source, not yesterday's avatar.
    # Refuse before clearing reports, staging assets or starting Unity.
    from factory.limbs.armprocess import ArmProcessError, require_arm_process
    try:
        arm_process = require_arm_process(repo_root, manifest, verb=verb)
    except ArmProcessError as exc:
        raise BridgeError(str(exc)) from exc

    avatar_id = (manifest.get("avatar") or {}).get("id") or "unknown"
    project_root = repo_root / manifest["unity"]["project"]
    evidence = repo_root / EVIDENCE_DIR / avatar_id
    evidence.mkdir(parents=True, exist_ok=True)
    # PLATFORM-SCOPED, or an Android run silently overwrites the PC
    # run's evidence and the two can never be compared. `pc` keeps the
    # unsuffixed names so every existing path and test stays valid.
    suffix = "" if platform == DEFAULT_PLATFORM else f"-{platform}"
    report_path = evidence / f"{verb}{suffix}-report.json"
    log_path = evidence / f"{verb}{suffix}-unity.log"
    # A stale report from a previous run must never be mistaken for
    # this one's answer.
    # the motion probe also writes its posed hands, (hand-plan-4) the bone
    # transforms of every pose it applied and (limb-runtime-1) the runtime
    # surface of the limb vertices, beside the report
    pinch_poses = evidence / f"{verb}{suffix}-report-pinch-poses.json"
    pose_transforms = evidence / f"{verb}{suffix}-report-pose-transforms.json"
    runtime_mesh = evidence / f"{verb}{suffix}-report-runtime-mesh.json"
    # (pinch-controls-3) the pads at the pose the contact controls ran on
    pinch_control = evidence / f"{verb}{suffix}-report-pinch-control-pose.json"
    for stale in (report_path, log_path, pinch_poses, pose_transforms,
                  runtime_mesh, pinch_control):
        if not stale.exists():
            continue
        try:
            stale.unlink()
        except OSError:
            # A previous Unity may still hold its log open. Move it
            # aside rather than failing the run: what matters is that
            # THIS run cannot mistake a previous run's evidence for its
            # own, and a renamed file serves that as well as a deleted
            # one does.
            try:
                stale.replace(stale.with_suffix(
                    stale.suffix + ".prev"))
            except OSError as exc:
                raise BridgeError(
                    f"{stale} is locked and could not be cleared "
                    f"({exc}); is a previous Unity still running?")

    editor = find_editor(repo_root, pins_path=pins_path)
    if platform == "android" and not editor.get("android_module"):
        # Fail closed and say what is missing. Unity would otherwise
        # accept `-buildTarget Android`, fall back to the active
        # target, and produce a WINDOWS bundle that looks like a
        # success -- the worst possible outcome for a cross-platform
        # upload, because it would attach the wrong bundle.
        raise BridgeError(
            "Android Build Support is not installed for Unity "
            f"{editor.get('version')}, so an Android bundle cannot be "
            "built. Run `af-vrchat.cmd bootstrap` to install it.")
    synced = sync_bridge(repo_root, project_root)

    # Anything that writes into the project takes a checkpoint first
    # and stages its sources by digest. Reading is free; overwriting
    # is not, and a run that cannot be undone is a run nobody should
    # start.
    checkpoint = staged = None
    if verb in WRITES_TO_PROJECT:
        checkpoint = stage.checkpoint(repo_root, manifest)
        staged = stage.stage_sources(repo_root, manifest)
    # DERIVED, not merely read. `manifest.load()` does not attach
    # `_path` -- only the CLI's `_load()` does -- so any other caller
    # produced a valid dict that made this omit `-afManifest`, and the
    # Editor bridge then threw inside File.ReadAllText(null) with
    # nothing saying which argument was missing.
    manifest_file = manifest.get("_path")
    if not manifest_file:
        derived = repo_root / "manifests" / f"{avatar_id}.json"
        # Written out rather than refused: a caller holding a perfectly
        # valid manifest dict should not have to know about a private
        # bookkeeping key, and GUARANTEEING the file exists removes the
        # failure mode instead of trading it for a different one.
        manifest_file = (str(derived) if derived.is_file()
                         else _write_resolved(evidence, "resolved",
                                              manifest))
    if platform != DEFAULT_PLATFORM or blink_binding is not None:
        # The Editor bridge reads its manifest from a FILE. Handing it
        # the on-disk PC manifest would silently build the PC avatar
        # with an Android build target -- the exact failure this whole
        # platform split exists to avoid -- so the resolved manifest is
        # written out beside the evidence and that is what Unity reads.
        manifest_file = _write_resolved(evidence, platform, manifest,
                                        relay_blink_binding=blink_binding)

    if verb in NEEDS_A_HUMAN:
        batch = False

    # THE HAND PLAN, before Unity starts: a manifest whose anatomy is
    # missing, or disagrees with its own finger mapping, is refused here
    # rather than swept with an assumed hand.
    hand_plan = None
    if verb in ("motion-probe", "play-probe"):
        from factory.motion import handprobe
        try:
            hand_plan = handprobe.write_plan(
                repo_root, manifest, evidence / f"hand-plan{suffix}.json")
        except handprobe.HandPlanError as exc:
            raise BridgeError(str(exc)) from exc

    # WHOSE EDITOR IS THIS? Launching blind is what produced Unity's
    # duplicate-instance dialog and the project-path handoff that
    # exited 0 without writing a report. A user's editor is never
    # closed by the factory: it may hold unsaved work.
    owner = editor_lock.observe(project_root, evidence)
    if owner.must_refuse:
        raise BridgeError(editor_lock.refusal(owner, project_root))

    run_identity = {"run_id": uuid.uuid4().hex, "avatar_id": avatar_id, "operation": verb, "candidate_sha256": _candidate_fbx_sha(repo_root, manifest, avatar_id, platform)}
    command = argv(editor["path"], project_root, entry,
                   report_path=report_path, log_path=log_path,
                   manifest_path=(Path(manifest_file)
                                  if manifest_file else None),
                   batch=batch, open_panel=open_panel,
                   thumbnail_path=thumbnail_path,
                   approvals=approvals,
                   needs_graphics=verb in NEEDS_GRAPHICS,
                   build_target=PLATFORMS[platform],
                   vrchat_platform=VRCHAT_PLATFORM_NAMES[platform],
                   dry_run=dry_run,
                   quit_after=verb not in SELF_EXITING,
                   build_timeout=(timeout - 120.0
                                  if verb in SELF_EXITING else None),
                   hand_plan_path=(hand_plan["path"] if hand_plan
                                   else None),
                   run_identity=run_identity)
    extra = {}
    if on_line is not None:
        extra["on_line"] = on_line
        extra["heartbeat"] = 30.0
    # BEFORE, so anything already running is somebody else's. This run
    # may only ever account for processes it can prove it created.
    # THE SHARED PROTECTIONS (tools/runtime_probe/unity_run.py): the capacity-one Unity writer lease is held across the compile preflight and every launch, and scripts that do not VERIFIABLY compile never
    # reach `-executeMethod` (no Safe Mode dialog, no report-less run to diagnose afterwards).  Only the production runner: an injected runner never starts Unity.
    _watchdog = None
    if production_runner and not dry_run:
        from tools.runtime_probe import unity_run as _ur
        _watchdog = _ur.LogWatchdog(log_path)             # a compile error / Safe Mode stops THIS Editor (polite close, then forced); the production run no longer waits on a dialog
        extra["watchdog"] = _watchdog
    run_started = time.time()
    run_binding = {"status": "NOT_APPLICABLE", "note": "an injected runner never starts Unity"}
    diagnostic_report = None
    _guard = _unity_guard(repo_root, verb, project_root, editor, evidence, enabled=production_runner and not dry_run)
    with _guard as _pre:
        if _pre.get("blocked"):
            return {"schema": "af-avatar-bridge-run/1", "verb": verb, "avatar_id": avatar_id, "platform": platform, "build_target": PLATFORMS[platform], "argv": list(command),
                    "returncode": None, "evidence": {"report": str(report_path), "log": str(log_path)}, "report": None, "result": _pre["blocked"]["status"],
                    "errors": _pre["blocked"].get("errors") or _pre["blocked"].get("evidence"), "preflight": _pre["blocked"], "editor_owner": owner.as_dict(), "editor": editor,
                    "launcher_handoff": False, "arm_process": arm_process, "checkpoint": checkpoint, "staged": staged, "bridge": synced}
        clients_before = _vrchat_pids()
        # THE HOST'S OWN BASELINE, taken once before the first launch (a handoff retry never refreshes it): the probe's report binds the
        # hashes the probe saw, which cannot reveal a change made before the probe hashed. `sync_bridge` has already run, and it writes
        # only the bridge scripts, not the prefab.
        host_baseline = None
        if verb == "motion-probe":
            prefab_rel = (manifest.get("unity") or {}).get("prefab")
            if prefab_rel:
                host_baseline = {prefab_rel: _file_sha256(project_root / prefab_rel)}
        ran = runner(list(command), timeout=timeout, **extra)
        clients_after = _vrchat_pids()

        report = read_report(report_path)
        if production_runner:
            run_binding = bind_report(report, report_path, run_identity, run_started, _candidate_fbx_sha(repo_root, manifest, avatar_id, platform))
            report, diagnostic_report = admit_report(report, run_binding)

        # A HANDOFF IS NOT A COMPLETION. When Unity forwards a launch to an
        # editor that already has the project, the launcher exits 0 after a
        # few dozen log lines and writes nothing. Read as "ran, produced
        # no report", that looks like a finished run that failed; it is
        # actually a run that never started. Retried ONCE, after the other
        # editor has gone, rather than reported as an outcome.
        handoff = editor_lock.looks_like_handoff(
            ran.returncode, report is not None, _read_log(log_path))
        if handoff:
            again = editor_lock.observe(project_root, evidence)
            if again.must_refuse:
                raise BridgeError(editor_lock.refusal(again, project_root))
            if again.may_launch:
                if production_runner:
                    from tools.runtime_probe import unity_run as _ur
                    _low = _ur.ram_refusal(repo_root, "AvatarFactory.Bridge." + verb, verb not in NEEDS_GRAPHICS, project_root, stage="job")     # the retry is a new Editor launch
                    if _low:
                        raise BridgeError(_low["message"])
                _watchdog = _watchdog and type(_watchdog)(log_path)
                if _watchdog is not None:
                    extra["watchdog"] = _watchdog
                run_started = time.time()
                ran = runner(list(command), timeout=timeout, **extra)
                clients_after = _vrchat_pids()
                report = read_report(report_path)
                if production_runner:
                    run_binding = bind_report(report, report_path, run_identity, run_started, _candidate_fbx_sha(repo_root, manifest, avatar_id, platform))
                    report, diagnostic_report = admit_report(report, run_binding)
            else:
                raise BridgeError(
                    "Unity handed this launch to an editor that already "
                    f"has {project_root} open (pid {again.pid}), so the "
                    "run never started. That editor is still running; "
                    "wait for it to finish, then re-run.")
    binding_error = None
    if verb in BINDING_VERBS and isinstance(report, dict):
        try:
            record_binding(repo_root, manifest, avatar_id, platform,
                           report_path, report)
        except (OSError, ValueError) as exc:
            # Never fatal to the run, and never silent: a report with no
            # binding is `legacy_unbound` and the human-test gate refuses
            # it, which is the correct consequence of a failed write.
            binding_error = f"{exc.__class__.__name__}: {exc}"
    record = {
        "schema": "af-avatar-bridge-run/1",
        "verb": verb,
        "avatar_id": avatar_id,
        "platform": platform,
        "build_target": PLATFORMS[platform],
        "vrchat_platform": VRCHAT_PLATFORM_NAMES[platform],
        "editor_owner": owner.as_dict(),
        "launcher_handoff": handoff,
        "run_identity": run_identity,
        "run_binding": run_binding,
        "diagnostic_report": diagnostic_report,
        "watchdog": _watchdog.result if _watchdog is not None else None,
        "editor": editor,
        "bridge": synced,
        "checkpoint": checkpoint,
        "staged": staged,
        "arm_process": arm_process,
        "argv": list(command),
        "returncode": ran.returncode,
        "evidence": {"report": str(report_path), "log": str(log_path)},
        "report": report,
        "vrchat_client": {
            "pids_before": sorted(clients_before),
            "pids_after": sorted(clients_after),
            "started_by_this_run":
                sorted(clients_after - clients_before),
            "launched": bool(clients_after - clients_before),
            "note": ("PIDs present before the run belong to someone "
                     "else and are never touched. Nothing is killed "
                     "by this verb."),
        },
    }
    if binding_error:
        record["binding_error"] = binding_error
    if report is None:
        # No report means the method never ran: a compile error, a
        # missing entry point, or a licence refusal. Say which.
        record["errors"] = compile_errors(log_path)
        record["log_tail"] = log_tail(log_path)
        record["result"] = "NO_REPORT"
        if run_binding["status"] == "FOREIGN":
            record["result"] = "REPORT_NOT_THIS_RUN"
        elif run_binding["status"] == "UNSTAMPED":
            record["result"] = "REPORT_UNSTAMPED"                     # a diagnostic: it names no run, so it cannot establish this run's success
        elif _watchdog is not None and _watchdog.result:
            record["result"] = _watchdog.result["status"]
            record["watchdog_stop"] = _watchdog.result
    else:
        record["result"] = report.get("result", "UNKNOWN")
        if verb == "assemble":
            # WHICH POSE THE HUMANOID WAS BUILT FROM, joined against the
            # manifest that asked for it (factory.avatar.humanoid_reference).
            # Recorded, not judged: a MISMATCH here is for the reader of
            # the record; the bridge's own PASS/FAIL already refused a
            # computed_tpose it could not honour.
            from factory.avatar import humanoid_reference
            record["humanoid_reference"] = humanoid_reference.check(
                report, manifest)
    if isinstance(arm_process, dict) and arm_process.get("status") == "DIAGNOSTIC_EXCEPTION":
        # The run happened under the DIAGNOSTIC local-test exception: say so beside the evidence, with the bundle it produced. Not an approval of anything.
        record["diagnostic_exception"] = arm_process
        sidecar = {"schema": "af-local-test-exception-run/1", "verb": verb, "avatar_id": avatar_id, "platform": platform, "exception": arm_process,
                   "result": record.get("result"), "bundle": (report or {}).get("bundle") if isinstance(report, dict) else None}
        (evidence / f"{verb}{suffix}-diagnostic-exception.json").write_text(json.dumps(sidecar, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if verb == "motion-probe":
        # THE HOST, AFTER UNITY EXITED. The report binds the persistent prefab and model hashes from BEFORE the first pose;
        # re-hash them now. A mismatch RAISES: `BridgeError` is the existing fail-closed route (the CLI prints BLOCKED and
        # files nothing), and raising before `_judge_hand_probe` means no later step can turn the result back into PASS.
        # The raw Unity report is left exactly as written, as incident evidence; both hashes go to a sidecar.
        # UNCONDITIONAL after Unity exits, whatever the report says: the host baseline does not depend on the C# having written a binding
        # (its exception path writes none). A report that would be filed (it has a schema) must bind the persistent source or the run
        # fails closed; with no report at all, only a changed baseline refuses.
        filable = isinstance(report, dict) and bool(report.get("schema"))
        integrity = source_integrity(project_root, report if isinstance(report, dict) else {},
                                     baseline=host_baseline, require_binding=filable)
        record["source_integrity"] = integrity
        sidecar = evidence / f"motion-probe{suffix}-source-integrity.json"
        sidecar.write_text(json.dumps(
            dict(integrity, report={"path": str(report_path), "sha256": _file_sha256(report_path),
                                    "result": report.get("result") if isinstance(report, dict) else None}),
            indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if not integrity["unchanged"]:
            # a later run clears `motion-probe-report.json` as stale, so the incident's raw report is kept under its own name
            kept = report_path.with_name(
                f"{report_path.stem}.SOURCE-CHANGED-{(_file_sha256(report_path) or 'unhashed')[:12]}.json")
            if not kept.exists() and Path(report_path).is_file():
                shutil.copyfile(report_path, kept)
            raise BridgeError(
                "motion-probe: the persistent Unity source could not be shown unchanged (it changed while or after the probe ran, or the "
                "report binds nothing to check), so this run cannot be bound to the candidate it measured and is NOT filed or certified. "
                + "; ".join(integrity["problems"])
                + f". The raw Unity report is retained unedited at {report_path} and {kept}; both hashes are in {sidecar}.")
    # the hand acceptance judges the EDIT-MODE motion probe's report; the play
    # probe writes a pose dump only and is judged by factory.limbs.helpergate
    if hand_plan is not None and verb == "motion-probe":
        _judge_hand_probe(repo_root, manifest, record, report, hand_plan,
                          evidence / f"motion-probe{suffix}-acceptance.json")
    return record


#: Verbs whose report becomes the CANDIDATE a person may be sent to wear.
BINDING_VERBS = frozenset({"build", "test"})


def record_binding(repo_root, manifest: dict, avatar_id: str,
                   platform: str, report_path, report: dict) -> dict:
    """Write the candidate binding INTO the build/test report.

    The Unity bridge names the bundle sha and nothing else, so the report
    could not say which blend, FBX or assemble it descended from, and an
    old passing report could sit beside a fresh assemble and still read
    as current. This records, from the manifest as resolved for this run:
    the candidate blend sha256 (manifest blend_source AND the master
    pointer), the imported FBX sha256, the assemble report's sha256 and
    assembled_utc, and the bundle sha256 (re-hashed from the file).
    `parity.evaluate_binding` is what compares it with the present.
    """
    from factory.avatar import parity
    block = parity.bind_candidate(repo_root, manifest, avatar_id, platform,
                                  bundle=report.get("bundle"))
    report["provenance_binding"] = block
    with open(report_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, indent=2, ensure_ascii=False)
                     + "\n")
    return block


def _file_sha256(path):
    import hashlib
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def source_integrity(project_root, report, baseline=None, require_binding=True) -> dict:
    """Is the persistent source the probe measured still the source it measured? Judged by the HOST, after Unity exited.

    The probe records, before its first pose, the sha256 of the persistent prefab and every model asset it read
    (`binding`). A probe can write a PASS report and the project can still change afterwards (2026-10-01: the face-finish
    prefab was re-serialised at shutdown, after the report was written), so the only honest check is to re-hash those files
    here, once the process is gone. Any difference, a missing recorded hash or a missing file makes the report UNUSABLE
    for acceptance, filing or certification. The report itself is never edited: both hashes are retained as evidence.
    """
    bind = (report or {}).get("binding") or {}
    entries = []
    if bind.get("prefab"):
        entries.append(("prefab", bind["prefab"]))
    entries += [("model_asset", item) for item in bind.get("model_assets") or []]
    rows, problems = [], []
    if not entries and require_binding:
        problems.append("the report binds no persistent prefab or model asset (a FAILED report from the probe's exception path binds "
                        "nothing), so a report that would be filed cannot be shown to describe an untouched source")
    for kind, item in entries:
        path, recorded = item.get("path"), item.get("sha256")
        current = _file_sha256(Path(project_root) / path) if path else None
        rows.append({"kind": kind, "path": path, "sha256_recorded": recorded, "sha256_after_exit": current,
                     "unchanged": bool(recorded) and recorded == current})
        if not path or not recorded:
            problems.append(f"{kind} {path!r} has no recorded sha256")
        elif current is None:
            problems.append(f"{kind} {path} is missing after the probe")
        elif current != recorded:
            problems.append(f"{kind} {path} changed after the probe bound it: "
                            f"{recorded[:12]} -> {current[:12]}")
    # the host's own pre-launch hash: it must equal what the probe bound AND what is on disk now
    for path, before in (baseline or {}).items():
        current = _file_sha256(Path(project_root) / path)
        bound = next((i.get("sha256") for _, i in entries if i.get("path") == path), None)
        rows.append({"kind": "host_baseline", "path": path, "sha256_recorded": before, "sha256_after_exit": current,
                     "unchanged": bool(before) and before == current and (bound is None or bound == before)})
        if not before:
            problems.append(f"host baseline for {path} could not be read before the launch")
        elif current != before:
            problems.append(f"{path} differs from the host's pre-launch hash: {before[:12]} -> {str(current)[:12]}")
        elif bound is not None and bound != before:
            problems.append(f"the probe bound {path} at {str(bound)[:12]}, which already differed from the host's pre-launch "
                            f"{before[:12]}: it changed before the probe hashed it")
    inner = (report or {}).get("source_integrity")
    if isinstance(inner, dict) and inner.get("unchanged") is False:
        problems.append("the probe itself reported its persistent source changed: "
                        f"{inner.get('changed')}")
    return {"schema": "af-probe-source-integrity/1", "assets": rows,
            "probe_reported": (inner or {}).get("unchanged") if isinstance(inner, dict) else None,
            "unchanged": not problems, "problems": problems}


def _judge_hand_probe(repo_root, manifest, record, report, hand_plan,
                      out_path) -> None:
    """EXECUTION and ACCEPTANCE, reported separately.

    The probe completing says the sweep ran. Whether every declared digit
    was driven, moved, and the pinch closed on the surface is a different
    question, and a run that completes and fails it is REJECTED -- never
    PASS. The report must also have read the exact FBX the manifest
    stages and been produced from this very plan by this probe version.
    """
    from factory.motion import handprobe
    fbx = (manifest.get("source_assets") or {}).get("fbx")
    expected = ({"fbx_sha256": handprobe._sha(repo_root / fbx)}
                if fbx and (repo_root / fbx).is_file() else None)
    verdict = handprobe.evaluate(report, hand_plan["plan"],
                                 hand_plan["sha256"], expected)
    verdict["hand_plan"] = {"path": hand_plan["path"],
                            "sha256": hand_plan["sha256"]}
    verdict["expected_assets"] = expected
    out_path.write_text(json.dumps(verdict, indent=2, sort_keys=True)
                        + "\n", encoding="utf-8")
    record["hand_plan"] = verdict["hand_plan"]
    record["execution"] = verdict["execution"]
    record["acceptance"] = verdict["acceptance"]
    record["acceptance_failures"] = verdict["failures"]
    record["evidence"]["acceptance"] = str(out_path)
    if verdict["execution"] == "COMPLETED":
        record["result"] = ("PASS" if verdict["acceptance"] == "ACCEPTED"
                            else "REJECTED")
