@echo off
REM ---------------------------------------------------------------------------
REM AF-AVATAR  --  drive Unity and the VRChat SDK from the factory.
REM
REM     af-avatar.cmd check-manifest lord-zyvrax
REM                                 validate the build manifest. Launches
REM                                 nothing. Changes nothing.
REM
REM     af-avatar.cmd inspect lord-zyvrax
REM                                 launch the pinned Unity headless, run the
REM                                 factory's Editor bridge, and prove the
REM                                 VRChat SDK is drivable. Machine-readable.
REM
REM     af-avatar.cmd inspect lord-zyvrax --gui
REM                                 the same, with Unity's interface running.
REM
REM CAN THIS RUN HEADLESS? YES -- MEASURED
REM
REM The VRChat Public SDK reaches its builder through
REM VRCSdkControlPanel.TryGetBuilder<T>, which returns false while the SDK
REM Control Panel window is not open. The obvious conclusion is that Build &
REM Test and Build & Upload need a visible Unity. Measured on this machine,
REM that conclusion is WRONG: in -batchmode -nographics, opening the panel
REM with Unity's own EditorWindow.GetWindow succeeds and the builder becomes
REM reachable as VRC.SDK3A.Editor.VRCSdkControlPanelAvatarBuilder.
REM
REM Run `inspect --open-panel` to see that measured on any machine, rather
REM than trusting this comment. --gui exists for a human who wants to watch
REM a build, not because headless cannot do the work.
REM
REM     af-avatar.cmd test lord-zyvrax
REM                                 Build and Test through VRChat's Public
REM                                 SDK API. Uploads nothing; no account.
REM
REM     af-avatar.cmd publish lord-zyvrax --private
REM                                 PRIVATE publish, behind human gates. The
REM                                 first run stops at a gate and transmits
REM                                 nothing.
REM
REM     af-avatar.cmd verify lord-zyvrax
REM                                 ask VRChat what it ACTUALLY holds:
REM                                 per platform, the package id, asset
REM                                 version, created_at and unity sort
REM                                 number. Reads only. This is the one
REM                                 question that decides link 5, and
REM                                 for the whole life of the floor
REM                                 defect no subcommand could ask it.
REM
REM PRE-HUMAN-TEST CERTIFICATION GATE -- READ docs\PRE-HUMAN-TEST-GATE.md
REM
REM     af-avatar.cmd human-test lord-zyvrax --platform Windows
REM                              --environment LOCAL_BUILD_TEST
REM                              --feature floor
REM                                 prove the EXACT candidate a person
REM                                 is about to wear is internally
REM                                 current and machine-ready. Emits
REM                                 HUMAN_TEST_READY or
REM                                 HUMAN_TEST_NOT_READY, exits 0 only
REM                                 on the first, writes a candidate
REM                                 receipt named by its own hash, and
REM                                 prints the exact physical test.
REM
REM     af-avatar.cmd human-test-result lord-zyvrax
REM                              --candidate <candidate-id> --pass
REM                                 bind the person's answer to the
REM                                 exact candidate they wore.
REM
REM NOBODY IS SENT TO A HEADSET WITHOUT THIS. Gary wore a Windows
REM package that was the FIRST upload ever made -- seven hours older
REM than the viewpoint fix, eleven hours older than the master it was
REM supposed to carry -- while every local report was green, because
REM nothing compared the thing under test with the thing being
REM certified.
REM
REM --environment IS REQUIRED, and it is the distinction that was
REM missing. LOCAL_BUILD_TEST is the bundle in this machine's own
REM client, under Test Avatars. LIVE_SERVER is what VRChat serves. A
REM local Build & Test proves NOTHING about the server, and a physical
REM PASS on it is recorded as exactly that -- it never becomes link 6.
REM
REM --feature states its own prerequisites. `floor` does not require
REM the arm-reach motion gates to be green; `release` requires
REM everything. The KNOWN DEFECT REGISTER prints every time, so an
REM already-known defect is never mistaken for a regression.
REM
REM CERTIFICATION -- READS EVIDENCE, TRANSMITS NOTHING
REM
REM     af-avatar.cmd open-generation lord-zyvrax
REM                                 promoting a master OPENS a release
REM                                 round. Platforms then migrate to it
REM                                 one at a time. Appends one ledger row.
REM
REM     af-avatar.cmd certify-motion lord-zyvrax
REM     af-avatar.cmd certify-motion lord-zyvrax --platform android
REM                                 issue a MOTION CERTIFICATE from the
REM                                 sweep evidence on disk, or refuse and
REM                                 say why. A platform derivative is a
REM                                 different set of bytes that moves
REM                                 differently, so it gets its own.
REM
REM     af-avatar.cmd certify-release lord-zyvrax
REM                                 is every advertised platform at the
REM                                 intended generation, with all six
REM                                 provenance links current, a current
REM                                 Motion Certificate, behavioural parity
REM                                 against the master, and a current
REM                                 physical attestation? Uploads nothing.
REM                                 Builds nothing. Fails closed.
REM
REM     af-avatar.cmd attest lord-zyvrax --platform Windows --worn
REM                                 record that a PERSON wore it, on this
REM                                 platform, at this generation. Refuses
REM                                 on a stale chain, so an attestation can
REM                                 never be back-dated onto a build nobody
REM                                 wore. Gary types it; it is never
REM                                 inferred.
REM
REM SIX-LINK PROVENANCE, PER ADVERTISED PLATFORM
REM
REM     SOURCE -> FBX -> UNITY IMPORT -> BUILD -> SERVER -> PHYSICAL QA
REM
REM Presence is not parity. Two package records on VRChat prove two
REM records, not two builds of one generation -- and the Windows package
REM that put Gary under the floor sat beside a current Android one while
REM the factory called the pair "cross-platform".
REM
REM VRChat exposes NO BUNDLE HASH. Link 5 therefore binds a server package
REM to this factory's own append-only ledger BY TIME, and every report
REM calls that `timestamp_correlation` in those words. It is not a content
REM hash and must never be read as one.
REM
REM PLATFORM_STALE IS A NORMAL STATE
REM
REM During a staged recovery the platforms are legitimately at different
REM generations. Windows at N-1 beside Android at N makes the RELEASE
REM incomplete -- which is true and worth saying -- and it does NOT block
REM Windows being rebuilt and republished. A stale platform is a platform
REM that needs republishing, so staleness is never a reason to refuse the
REM republish. Expect RELEASE_INCOMPLETE between the two uploads: that is
REM the state machine working, not a fault.
REM
REM TWO PLATFORMS, ONE AVATAR
REM
REM     af-avatar.cmd assemble lord-zyvrax --platform android
REM     af-avatar.cmd test     lord-zyvrax --platform android
REM     af-avatar.cmd publish  lord-zyvrax --platform android --private
REM
REM VRChat keeps ONE avatar identity with ONE bundle per platform. A
REM standalone Quest that finds the record but no Android bundle shows the
REM name and thumbnail and then refuses to wear it -- which is what it
REM reports as "unavailable". Through Link or Air Link VRChat runs on the
REM PC and gets the Windows bundle, so the same avatar works there.
REM
REM `--platform` defaults to `pc`, so every command above is unchanged
REM without it. An Android run launches Unity with `-buildTarget Android`,
REM because the SDK decides which platform it is publishing for from the
REM ACTIVE build target. Both platforms upload to the SAME blueprint id;
REM that is what makes them one product rather than two.
REM
REM The Quest model is a DERIVATIVE, built by `python tools/lb_quest.py`
REM from the same frozen master: 58,514 triangles and six renderers become
REM 14,550 and two, on VRChat's mobile shader.
REM
REM GATES, IN ORDER -- TWO MACHINE, THREE HUMAN
REM
REM   SOURCE_PARITY                 links 1-4 for THIS platform. Refuses
REM                                 when the Unity project holds an older
REM                                 import than the FBX the manifest names,
REM                                 or when the assemble report cannot
REM                                 prove which bytes it built from. Sends
REM                                 you to `assemble`, not to `publish`.
REM   MOTION_CERTIFICATE            a current, satisfied Motion Certificate
REM                                 for this artefact at this generation.
REM                                 A green Performance Rank has never once
REM                                 measured whether the arms reach.
REM   AUTH_REQUIRED                 --login opens Unity with VRChat's own SDK
REM                                 panel. The factory never collects a
REM                                 credential; VRChat's login does.
REM   RIGHTS_CONFIRMATION           --confirm-rights
REM   FINAL_PRIVATE_PUBLISH_APPROVAL  --approve-upload
REM
REM The first two are MACHINE gates and are checked before the human ones,
REM so nobody is asked to confirm rights on a bundle the factory already
REM knows is stale. They are deliberately narrow: neither consults link 5
REM or link 6, because a stale server package is the reason to publish and
REM an attestation cannot precede the build it attests.
REM
REM Both approvals are per RUN. They are command-line flags and never
REM configuration, because a setting that can be left switched on is not a
REM gate. VRChat presents its own copyright agreement during the upload;
REM this factory writes no legal text.
REM
REM PRIVATE ONLY in this milestone. Public visibility, marketplace listing
REM and Creator Economy are refused and are later milestones.
REM
REM WHERE AVATAR-SPECIFIC VALUES LIVE
REM
REM manifests\<avatar-id>.json, validated against
REM schema\avatar-build-manifest-0.1.0.schema.json. Never in an Editor
REM script. Lord Zyvrax is the first production implementation of a reusable
REM factory, not a special case with its own code path.
REM
REM The Editor bridge itself is repo-owned, at unity\bridge\, and is copied
REM into the project before every run. builds\ is a build artefact; editing
REM the bridge there would be work nobody could review.
REM
REM HUMAN GATES
REM
REM VRChat authentication and MFA, ownership/copyright confirmation, licence
REM consent, and final publish approval. Nothing here stores a password, a
REM session token or an MFA secret.
REM
REM Exit codes match the factory CLI: 0 pass, 1 refused-or-failed, 2 usage.
REM
REM Keep this file pure ASCII -- cmd.exe reads it in the OEM codepage.
REM ---------------------------------------------------------------------------
setlocal

set "AF_ROOT=%~dp0"
if "%AF_ROOT:~-1%"=="\" set "AF_ROOT=%AF_ROOT:~0,-1%"

if not exist "%AF_ROOT%\factory\avatar\bridge.py" (
    echo [af-avatar] FATAL: %AF_ROOT% is not the Avatar Factory repo root.
    echo             Expected: %AF_ROOT%\factory\avatar\bridge.py
    exit /b 2
)

cd /d "%AF_ROOT%"
python -m factory.cli avatar %*
