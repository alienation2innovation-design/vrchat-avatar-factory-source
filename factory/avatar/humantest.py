"""The PRE-HUMAN-TEST CERTIFICATION GATE.

WHY THIS EXISTS, in one sentence: Gary put on a headset to test an
avatar that the factory had never proved he would actually be wearing.

The Windows package he wore was the FIRST upload ever made -- created
2026-09-01T02:22:51Z, seven hours before the viewpoint conversion was
fixed and eleven before the master it was supposed to carry was
promoted. Every local check was green, on a candidate that was not the
one on the server. Nothing in the factory was capable of noticing,
because nothing was ever asked to compare the thing under test with the
thing being certified.

So this module answers exactly one question, machine-only:

    IS THE EXACT CANDIDATE GARY IS ABOUT TO WEAR INTERNALLY CURRENT
    AND MACHINE-READY?

`HUMAN_TEST_READY` or `HUMAN_TEST_NOT_READY`. Never a paragraph, never
an operator's recollection, and never Claude's confidence.

WHAT IS NEW HERE AND WHAT IS REUSED. Almost everything is reused: the
six-link chain is `parity.chain`, the per-platform state machine is
`release.platform_state`, the generation and attestation history are
`ledger.Ledger`, and the articulation evidence is the Motion
Certificate store. This module adds three things that did not exist:

  1. ENVIRONMENT. A candidate is either the LOCAL_BUILD_TEST bundle
     sitting in the operator's own VRChat client, or the LIVE_SERVER
     package VRChat holds. Those were indistinguishable before, and
     confusing them is the whole defect. A local Build & Test proves
     nothing whatsoever about the server, and this refuses to let it
     try: `LOCAL_BUILD_TEST` reports `server` and `physical_qa` as they
     actually are and never borrows their status.

  2. FEATURE SCOPE. A floor test is not a release. Lord Zyvrax has five
     RED motion gates, all of them arm-reach, all of them known and
     deliberately out of scope for the floor wave. Blocking the floor
     test on them would be a gate that can only ever be satisfied by
     fixing something unrelated -- so a feature-scoped test states its
     own prerequisites, and the KNOWN DEFECT REGISTER is printed every
     time so a known defect is never mistaken for a regression. `release`
     is the scope that requires everything.

  3. THE CANDIDATE RECEIPT. A machine-readable record of exactly what
     was certified, named by its own hash. Gary's physical result binds
     to that hash. An attestation can therefore never drift onto a
     newer build, because the newer build has a different receipt.

ABSENCE OF EVIDENCE IS `HUMAN_TEST_NOT_READY`. Unmeasured, unknown,
stale and ambiguous are all the same answer here.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from factory.avatar import bridge as bridge_mod
from factory.avatar import ledger as ledger_mod
from factory.avatar import localtest as localtest_mod
from factory.avatar import parity as parity_mod
from factory.gitenv import git_env

SCHEMA = "af-human-test-candidate/1"
GATE_SCHEMA = "af-human-test-gate/1"
RESULT_SCHEMA = "af-human-test-result/1"
INDEX_SCHEMA = "af-human-test-index/1"

#: The answers. READY and NOT_READY are the evidence verdicts: the
#: chain is green, or it is not. REFUSED is a different kind of answer
#: and that is why it is spelled differently -- the evidence may be
#: perfect and the machine still cannot say WHICH artifact Gary would
#: put on. "Fix the chain" and "there are two of them" are different
#: instructions, so they are never the same word.
READY = "HUMAN_TEST_READY"
NOT_READY = "HUMAN_TEST_NOT_READY"
REFUSED = "HUMAN_TEST_REFUSED"

#: WHICH AVATAR IS GARY ACTUALLY WEARING. This is the distinction the
#: factory did not have, and its absence is why a stale server package
#: sat behind a green local report for eleven hours.
LOCAL_BUILD_TEST = "LOCAL_BUILD_TEST"
LIVE_SERVER = "LIVE_SERVER"
ENVIRONMENTS = (LOCAL_BUILD_TEST, LIVE_SERVER)

#: Spoken aloud in the test instruction, because "test Zyvrax" is the
#: instruction that cannot be checked afterwards.
ENVIRONMENT_WORDS = {
    LOCAL_BUILD_TEST: "LOCAL SDK TEST AVATAR",
    LIVE_SERVER: "LIVE SERVER AVATAR",
}

#: The links every environment needs. Links 1-4 are the local half:
#: source, export, Unity import, build. No candidate of any kind may be
#: worn without them.
LOCAL_LINKS = ("source", "fbx", "unity_import", "build")


class HumanTestError(Exception):
    """The gate could not even be evaluated. Never a pass."""


# --------------------------------------------------------------------
# feature scopes
# --------------------------------------------------------------------
#
# A feature declares what only a PERSON can answer, and what the
# machine must have proved first. `requires_motion_green` is the line
# between a diagnostic and a release: a floor test does not need the
# arms to reach, and saying it does would make the floor unfixable
# until the arms are.

_QUIT_AND_SCAN = ("fully QUIT VRChat afterwards -- the client holds the log open and it is truncated while it runs",
                  "then run: python tools/lb_vrclog.py scan")

FEATURES = {
    "floor": {
        "question": "does the avatar stand ON the floor, at the right "
                    "height, with its feet on the ground?",
        "passes_when": "the feet are on the floor, the horizon is at "
                       "eye level, and the body is not sunk into or "
                       "floating above the ground",
        "fails_when": "any part of the body is below the floor, the "
                      "view is at knee/ankle height, or the avatar "
                      "hovers",
        "collect": ("a screenshot from a mirror showing the feet and the floor",
                    "a screenshot looking straight ahead, showing the horizon") + _QUIT_AND_SCAN,
        "requires_placement": True,
        "requires_motion_green": False,
        "requires_sdk_clean": True,
        "machine_evidence": ("placement gate", "descriptor viewpoint",
                             "root/hips/head/foot transforms",
                             "candidate provenance links 1-4"),
        "ignore": ("arm reach and elbow position -- known RED and out "
                   "of scope",),
    },
    "eyes": {
        "question": "do the eyes track, blink and look where they "
                    "should?",
        "passes_when": "both eyes move together and the lids follow",
        "fails_when": "one eye diverges, a lid inverts, or gaze is "
                      "locked",
        "collect": ("a video of the FACE from a mirror or the camera: look slowly up, down, left and right with the eyes (not the head), then blink a few times, about 20 seconds",
                    "the client's OSC output recorded by tools/runtime_probe/record_session.py (OSC must be enabled in the Action Menu)") + _QUIT_AND_SCAN,
        "requires_placement": True,
        "requires_motion_green": False,
        "requires_sdk_clean": True,
        # ENFORCED, not just listed: `_face_refusals` refuses unless the manifest declares automatic Eye Look, the assemble report shows
        # both eye bones, the gaze limits and the eyelid mapping configured, and the test report's read-back of the assembled prefab shows
        # Eye Look on with the bones and lids bound. A function the person then judges: that evidence says it is WIRED, never that it works.
        "requires_face": ("eye_look",),
        "machine_evidence": ("eye bones", "Eye Look configuration",
                             "gaze limits", "lid shape keys"),
        "ignore": (),
    },
    "speech": {
        "question": "does the mouth move with my voice, and do the lower "
                    "teeth and tongue move with it?",
        "passes_when": "speaking moves the mouth through visemes and the "
                       "lower teeth and tongue follow the jaw without "
                       "poking through the lips",
        "fails_when": "the mouth stays shut or frozen while speaking, "
                      "the teeth or tongue visibly lag, poke through "
                      "the lips or latch on one shape, or a lip "
                      "inverts",
        "requires_placement": True,
        "requires_motion_green": False,
        "requires_sdk_clean": True,
        "requires_face": ("lip_sync",),
        "collect": ("a video of the FACE and mouth, from a mirror or the camera, while you speak normally for about 15 seconds and then stay silent for 5",
                    "the client's OSC output recorded by tools/runtime_probe/record_session.py (Viseme and Voice; OSC must be enabled in the Action Menu)",
                    "fully QUIT VRChat afterwards (the client holds the log open)"),
        "machine_evidence": ("lip-sync mode VisemeBlendShape",
                             "viseme renderer and 15 shapes",
                             "FX face layer for the companions",
                             "assembled prefab read-back"),
        # NOTHING is waived. The FX layer follows the DISCRETE Viseme value at an unmeasured weight (docs/FACIAL-RUNTIME.md), so the match
        # between the lower teeth/tongue and the body mouth is UNVERIFIED by the machine and is part of what the person judges: visible lag,
        # poking through the lips or latching on one shape is a FAIL.
        "ignore": (),
    },
    "hands": {
        "question": "do the hands and fingers read correctly in "
                    "gestures?",
        "passes_when": "digits close cleanly with no spikes or "
                       "webbing",
        "fails_when": "a vertex spikes, a digit collapses, or the "
                      "finger count reads wrong",
        "collect": ("a close video of EACH HAND, left then right, from a mirror or the camera, using the controller gestures (VRChat Gesture Left/Right): open hand, fist, point, victory, rock and roll, thumbs up, finger gun, open hand again, each held about 2 seconds",
                    "one screenshot of each hand open and one of each hand in a full fist, palm toward the camera and back of hand toward the camera",
                    "one pass of each forearm twisting (palm up to palm down) and each wrist bending up and down, so the wrist and cuff can be seen",
                    "the client's OSC output recorded by tools/runtime_probe/record_session.py (GestureLeft / GestureRight; OSC must be enabled in the Action Menu)") + _QUIT_AND_SCAN,
        "requires_placement": True,
        "requires_motion_green": False,
        "requires_limb_reference": ("reference_pose",),
        "requires_sdk_clean": True,
        "machine_evidence": ("topology", "weighting", "gesture sweeps",
                             "spike/bridge checks"),
        "ignore": (),
    },
    "motion": {
        "question": "does the body move and articulate acceptably in "
                    "full-body tracking?",
        "passes_when": "the limbs track without visible breakage",
        "fails_when": "a joint inverts, an arm cannot reach, or IK "
                      "collapses",
        "collect": ("a video of the WHOLE BODY from a mirror or the camera: stand, walk a few steps, raise each arm to the front, to the side and overhead, bend each elbow, cross the arms in front of the chest, crouch and stand",
                    "a second video from the side for the same sequence") + _QUIT_AND_SCAN,
        "requires_placement": True,
        "requires_motion_green": True,
        "requires_limb_reference": ("reference_pose", "leg_direction", "leg_reference", "leg_stance", "skin_showthrough"),
        "requires_sdk_clean": True,
        "machine_evidence": ("Motion Contract", "required sweeps",
                             "IK matrix", "platform parity"),
        "ignore": (),
    },
    "release": {
        "question": "is this avatar acceptable to ship, as a whole?",
        "passes_when": "everything the machine could not judge is "
                       "acceptable to Gary",
        "fails_when": "anything is not",
        "collect": ("the videos and screenshots every other scope asks for, taken in one session: face and mouth, eyes, hands in gestures, whole body, the outfit from the front and the side, each toggle off and on",) + _QUIT_AND_SCAN,
        "requires_placement": True,
        "requires_motion_green": True,
        "requires_limb_reference": ("reference_pose", "leg_direction", "leg_reference", "leg_stance", "skin_showthrough"),
        "requires_sdk_clean": True,
        "machine_evidence": ("the entire six-link chain",
                             "Motion Certificate",
                             "platform parity"),
        "ignore": (),
    },
    # ---- DIAGNOSTIC runtime scopes (Gary, 2026-10-27) --------------------------------------------------------------------------------------------------
    # Each is its own scope with its own question, evidence and recorded result. None of them is motion acceptance, arm approval, release acceptance or
    # permission to publish; a PASS on one says nothing about another (the ledger row carries the feature name and `diagnostic: true`).
    "blink": {
        "question": "does the avatar blink by itself while idle: both eyelids close and reopen to the normal eyes?",
        "passes_when": "standing still with no input, the lids close fully and reopen to the neutral eyes every few seconds, both together, with no eye left showing, "
                       "no ragged outline and no lid stuck closed",
        "fails_when": "the avatar never blinks, a lid stays closed or half closed, an eye shows through a closed lid, or the reopened eyes differ from the neutral eyes",
        "requires_placement": True,
        "requires_motion_green": False,
        "requires_sdk_clean": True,
        "diagnostic": True,
        "requires_runtime": ("blink",),
        "collect": ("a video of the face, filmed from a mirror or the camera, for at least 20 seconds of standing still with no input",
                    "fully QUIT VRChat afterwards (the client holds the log open)"),
        "ignore": ("eye-look: not implemented (the eyes are painted; there are no eye bones)",
                   "VRChat's own eye-look blink: not configured"),
    },
    "pants_driver": {
        "question": "do the trouser corrective shapes follow actual leg bends through the real contact receivers (contact -> Animator parameter -> shape key), return to zero "
                    "standing, and stay off while the trousers are hidden?",
        "passes_when": "the AFC_Knee_* / AFC_Hip_* values reported over OSC rise as the legs bend, on both sides, and fall back to rest standing; the trousers visibly slim at "
                       "the bend instead of ballooning; with the trousers toggled off the garment stays hidden",
        "fails_when": "a parameter never leaves zero while the legs bend, one side does not respond, a value stays up when standing, the trousers shard, tear or show "
                      "corrective deformation at rest, or hidden trousers reappear",
        "requires_placement": True,
        "requires_motion_green": False,
        "requires_sdk_clean": True,
        "diagnostic": True,
        "requires_runtime": ("pants_driver",),
        "collect": ("a video of the LEGS from a mirror or the camera while crouching slowly and fully, standing, and sitting if a seat exists",
                    "the client's OSC output recorded by tools/runtime_probe/record_session.py (OSC must be enabled in the Action Menu)",
                    "a second pass of the same crouches with the trousers toggled OFF in the menu",
                    "fully QUIT VRChat afterwards (the client holds the log open)"),
        "ignore": ("ballooning that remains: reduced, not removed; it is the thing being measured",
                   "the tail passing through the trousers (known, open)"),
    },
    "clothing_motion": {
        "question": "does the outfit hold together while the legs move: the front banner stays whole, visible and readable (no stretching, no folding under, no disappearing behind the trousers) and the "
                    "trousers do not tear or balloon, through standing, crouching, sitting and back to standing, with the real contact drivers running?",
        "passes_when": "standing, crouching, sitting and standing again: the banner and its gold motif keep their shape and stay in front of the legs (lying over the thighs when seated or crouched), "
                       "the trousers slim at the bend without shards or tears, and everything is back to its resting shape when standing; the AFC_* values over OSC rise with the bend and fall at rest; "
                       "with a garment toggled off it stays hidden and the others do not move",
        "fails_when": "the banner balloons, stretches into jagged shapes, folds under or vanishes behind the trousers, the trousers shard or tear, a shape stays deformed after standing, "
                      "or a hidden garment reappears",
        "requires_placement": True,
        "requires_motion_green": False,
        "requires_sdk_clean": True,
        "diagnostic": True,
        "requires_runtime": ("clothing_motion",),
        "collect": ("a video of the FRONT of the outfit (banner and trousers) from a mirror or the camera: standing still, crouching slowly and fully, standing, sitting if a seat exists, standing again",
                    "the same sequence once from the SIDE so the banner's depth over the thighs can be seen",
                    "the client's OSC output recorded by tools/runtime_probe/record_session.py (OSC must be enabled in the Action Menu)",
                    "one more pass with the banner toggled OFF and then with the trousers toggled OFF in the menu, to show each stays hidden and the other does not move",
                    "fully QUIT VRChat afterwards (the client holds the log open)"),
        "ignore": ("trouser ballooning that remains: reduced, not removed, and not the subject of this correction",
                   "the tail passing through the trousers (known, open)"),
    },
    "driver_telemetry": {
        "question": "what do the real contact receivers report for AFC_Knee_L/R and AFC_Hip_L/R while the wearer stands still, crouches once and stands again: do they sit at their resting values standing, rise with the "
                    "bend and return?  (Telemetry only: nothing about appearance is judged and nothing is repeated that another scope already covers.)",
        "passes_when": "you performed the cued session (stand still, crouch once and hold, stand) with the recorder running; the recorder verified OSC reception BEFORE it started and wrote osc.jsonl and session.json",
        "fails_when": "you could not perform the cued session (the avatar would not load, the client closed).  A recorder that reports OSC_NOT_RECEIVED or PARAMETERS_MISSING is NOT a fail of yours: it is a finding about the setup "
                      "and is reported as such; missing telemetry never establishes that the drivers were inactive",
        "requires_placement": True,
        "requires_motion_green": False,
        "requires_sdk_clean": True,
        "diagnostic": True,
        "requires_runtime": ("driver_telemetry",),
        "collect": ("run tools/runtime_probe/telemetry_session.py OUT_DIR once the avatar is loaded and OSC is enabled in the Action Menu (Options > OSC > Enabled): it listens first and tells you by sound when reception is verified "
                    "(two high beeps = recording started: stand still; one beep = crouch and hold; next beep = stand; three beeps = finished)",
                    "no video and no screenshots are needed for this scope",
                    "fully QUIT VRChat afterwards (the client holds the log open)"),
        "ignore": ("how the banner, trousers or ornaments look: judged by their own scope",
                   "the tail passing through the trousers (known, open)"),
    },
    # ---- limb_tracking (2026-11-20, Codex review R2) ---------------------------------------------------------------------------------------------------
    # The wrist / controller and crouch / stand questions had no scope that could ask them: `motion` is refused under a diagnostic local-test exception (and stays
    # refused), and the garment scopes judge garments.  This one OBSERVES the limbs under the client's own tracking and IK and records it.  It accepts nothing: a
    # PASS means the cued session was performed and recorded, never that the wrists or the crouch are right.
    "limb_tracking": {
        "question": "what do the avatar's wrists and legs do under VRChat's own tracking and IK when the controllers are held in stated physical positions and the wearer does one slow "
                    "stand, crouch, stand?  (Observation for diagnosis only: nothing about the wrists, the crouch or the body's motion is accepted or certified by this scope.)",
        "passes_when": "you performed the cued sequence once with the recorder running and the headset video recording, and the recordings exist; say in your own words what you saw at each step "
                       "(that is recorded as your observation, bound to this build)",
        "fails_when": "you could not perform the sequence (the avatar would not load, tracking was lost, the client closed).  Wrists that look wrong or legs that fold wrongly are NOT a fail of this "
                      "scope: they are the observation it exists to record",
        "requires_placement": True,
        "requires_motion_green": False,
        "requires_sdk_clean": True,
        "diagnostic": True,
        "requires_runtime": ("limb_tracking",),
        "requires_limb_measured": ("reference_pose", "leg_direction", "leg_reference", "leg_stance", "skin_showthrough"),
        "collect": ("wear the avatar in front of a mirror with OSC enabled in the Action Menu (Options > OSC > Enabled), then tell the Lead you are ready: the Lead starts "
                    "tools/runtime_probe/limb_tracking_session.py (the wrist recording with --require-osc --require-wrist-poses: it refuses to start, and stops, unless the head and both wrists are sending pose data, which needs Settings > Tracking & IK > the head and wrist OSC data option accepted by you), which takes a preflight image the Lead LOOKS at (it must show this avatar in the client; frames advancing is not enough), checks the picture is live, and only then SPEAKS each step (about two "
                    "minutes; you never look at a screen).  It records the window video and the client's OSC output (Upright, VelocityY, Grounded, TrackingType, GestureLeft / GestureRight "
                    "when the client sends them; a value the client does not send is reported as absent, never read as zero).  If it says recording did not start, nothing was recorded",
                    "start a VIDEO recording in the headset as well (a video, not screenshots: a still cannot show a path or an offset)",
                    "TWO RECORDINGS IN ONE WEAR: the first (wrists and legs, below) ends with the words 'the next recording follows': stay in VRChat and keep the headset video "
                    "running.  Only the second ends with 'you may now quit VRChat'.  If either says the session is incomplete, stay in VRChat and tell the Lead",
                    "MEASUREMENT (the second recording, about eight minutes, spoken step by step; run by the Lead with --plan measurement --require-osc, which refuses to start unless "
                    "the client's avatar measurements are arriving, and stops and says so if they stop): stand straight, crouch, stand; then YOU switch Settings > Tracking & IK > Avatar Measurement to its other option "
                    "and repeat; switch it back; then change into any stock VRChat avatar and repeat (a control for tracking that is not this avatar); then change back to this "
                    "test avatar.  The tool changes no setting and no avatar: you do, and you restore the setting.  It reads only what the client sends (Upright, TrackingType, "
                    "the avatar's own contact values); what is not sent is reported as unknown",
                    "WRISTS, facing the mirror, each position held about 5 seconds with the real wrists straight: (1) arms relaxed at the sides; (2) both arms straight forward at shoulder height, "
                    "palms DOWN; (3) the same with palms facing each other; (4) the same with palms UP; (5) elbows bent 90 degrees, forearms forward, palms DOWN; (6) both controllers touched "
                    "together in front of the chest.  Say which way the avatar's palms and knuckles face at each step compared with your own",
                    "LEGS, twice (once facing the mirror, once side-on): stand still 3 seconds, crouch slowly and fully over about 3 seconds, hold 3 seconds, stand slowly, stand still 3 seconds",
                    "no judgement of the outfit, the face or the hands' gestures is asked for here",
                    "fully QUIT VRChat afterwards (the client holds the log open, and your answer cannot be recorded until it is closed).  The headset video stays on the headset: tools/af/questbridge.py pulls images only and retrieves no video"),
        "machine_evidence": ("Humanoid reference-pose audit of this import", "signed knee direction measured on this import", "the bound prefab's body layers are VRChat's defaults"),
        "ignore": ("how the outfit, banner or trousers look: judged by their own scopes",
                   "finger openings, cuff separation and armbands: open, not the subject of this session"),
    },
}

#: WHICH DEVICE the person uses is part of the receipt, never assumed.  `default` keeps the historical wording for callers that do not say.
DEVICES = {
    "desktop": "Windows desktop mode (no headset)",
    "pcvr_headset": "PCVR headset",
    "quest_headset": "standalone Quest headset",
}
RUNTIME_DIAGNOSTICS_DIR = Path("contracts") / "pipeline" / "runtime-diagnostics"


def feature_names() -> list:
    return sorted(FEATURES)


# --------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------

def canonical(data) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"),
                      default=str)


def digest(data) -> str:
    return hashlib.sha256(canonical(data).encode("utf-8")).hexdigest()


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def repo_state(repo_root) -> dict:
    """Repository, branch, HEAD and whether the tree is clean.

    A DIRTY TREE IS NOT AUTOMATICALLY A REFUSAL and it is never hidden.
    Uncommitted work is normal mid-wave; an uncommitted change to the
    files the candidate is built FROM is not, and the caller decides.
    What must never happen is a physical result recorded against a SHA
    that does not describe what was tested.

    A tree that is not a repository at all is a REFUSAL rather than an
    exception: a candidate that cannot be tied to a SHA is exactly the
    ambiguous candidate this gate exists to reject, and it should read
    as `HUMAN_TEST_NOT_READY` beside every other reason rather than
    crashing the run that was trying to list them.
    """
    root = Path(repo_root).resolve()
    unavailable = {"repository": str(root), "available": False,
                   "branch": None, "head_sha": None, "clean": None,
                   "uncommitted": [], "uncommitted_count": 0}

    def _git(*args):
        try:
            done = subprocess.run(["git", "-C", str(root), *args],
                                  capture_output=True, timeout=60,
                                  env=git_env())
        except OSError as exc:
            return None, f"git is not available: {exc}"
        if done.returncode != 0:
            return None, ("git " + " ".join(args) + " failed: "
                          + done.stderr.decode("utf-8",
                                               "replace").strip())
        return done.stdout.decode("utf-8", "replace").strip(), None

    porcelain, why = _git("status", "--porcelain")
    if why is not None:
        return dict(unavailable, why=why)
    branch, why = _git("rev-parse", "--abbrev-ref", "HEAD")
    if why is not None:
        return dict(unavailable, why=why)
    head, why = _git("rev-parse", "HEAD")
    if why is not None:
        return dict(unavailable, why=why)

    changed = [line for line in porcelain.splitlines() if line.strip()]
    return {
        "repository": str(root),
        "available": True,
        "branch": branch,
        "head_sha": head,
        "clean": not changed,
        "uncommitted": changed,
        "uncommitted_count": len(changed),
    }


def advertised_for(platform: str):
    for name, key in parity_mod.ADVERTISED_TO_BUILD.items():
        if key == platform:
            return name
    return None


# --------------------------------------------------------------------
# the candidate: which bundle, from which environment
# --------------------------------------------------------------------

def _rehash_bundle(repo_root, bundle_path, expected):
    """G3: hash the bundle FILE now, at gate time.

    The report's `bundle.sha256` is what the file was when Unity wrote
    it. MATCH / MISMATCH / UNMEASURED (no resolvable file). A relative
    path is tried under the repository; nothing outside is guessed.
    """
    if not bundle_path:
        return {"status": "UNMEASURED", "path": None,
                "why": "the report names no bundle path"}
    text = str(bundle_path).replace("\\", "/")
    for path in (Path(text), Path(repo_root) / text):
        if path.is_absolute() and path.is_file():
            try:
                measured = localtest_mod.sha256_file(path)
            except OSError as exc:
                return {"status": "UNMEASURED", "path": str(path),
                        "why": f"could not be hashed: {exc}"}
            return {"status": ("MATCH" if measured == expected
                               else "MISMATCH"),
                    "path": str(path), "measured_sha256": measured,
                    "expected_sha256": expected}
    return {"status": "UNMEASURED", "path": text,
            "why": f"no file at {text}"}


def candidate_facts(repo_root, avatar_id: str, platform: str,
                    environment: str, manifest=None) -> dict:
    """The artefact Gary would actually wear, and how it was produced.

    THE TWO ARE DIFFERENT FILES. `build`/`test` write
    `build-report.json` / `test-report.json`; only the one produced by
    Build & Test is loadable from the SDK's Test Avatars list, and only
    an upload reaches the server. Reading whichever happens to exist
    is how the two came to be confused.

    WITH A MANIFEST the report is chosen BY ITS BINDING (G4): every
    passing report of the family is compared with the current blend, FBX
    and assemble report, and one that binds to the current candidate wins
    over a newer one that does not. If none binds, the legacy
    first-passing choice is returned with `binding` saying why it is not
    the candidate -- the gate refuses on that, this never quietly picks.
    """
    repo_root = Path(repo_root)
    suffix = ("" if platform == bridge_mod.DEFAULT_PLATFORM
              else f"-{platform}")
    evidence = repo_root / bridge_mod.EVIDENCE_DIR / avatar_id

    # Build & Test is the ONLY thing that puts a bundle in the client's
    # Test Avatars list. `build` produces the same bytes and loads
    # nowhere, so it cannot stand in for it.
    order = (("test", "build_and_test"), ("build", "build_only"))
    if environment == LIVE_SERVER:
        order = tuple(reversed(order))
    kinds = [kind for _family, kind in order]

    resolved = _for_platform(manifest, platform) if manifest else None
    rows = parity_mod.passing_reports(repo_root, evidence, suffix, resolved,
                                      avatar_id, platform)
    # THE PREFERRED KIND THAT EXISTS decides; a different kind never
    # outranks it. A bound `build` report must not mask a stale or
    # unbound Build & Test report -- the person is sent to Test Avatars,
    # and the stale entry is exactly what they would find there. Within
    # that kind a report that BINDS to the current candidate wins over a
    # newer one that does not.
    chosen = None
    for kind in kinds:
        mine = [r for r in rows if r["kind"] == kind]
        if not mine:
            continue
        chosen = parity_mod.select_report(mine, [kind]) or sorted(
            mine, key=lambda r: (r["generated_utc"], r["name"]),
            reverse=True)[0]
        break
    if chosen is None:
        return {"evidence": None, "kind": None,
                "loadable_in_client": False,
                "why": f"no passing build or test report for platform "
                       f"{platform!r}"}
    report = chosen["report"]
    bundle = report.get("bundle") or {}
    return {
        "evidence": chosen["name"],
        "kind": chosen["kind"],
        "loadable_in_client": chosen["kind"] == "build_and_test",
        "generated_utc": report.get("generated_utc"),
        "scene": report.get("scene"),
        "prefab": report.get("prefab"),
        "bundle_path": bundle.get("path"),
        "bundle_bytes": bundle.get("bytes"),
        "bundle_sha256": bundle.get("sha256"),
        "placement": report.get("placement"),
        "descriptor_validation": report.get("descriptor_validation"),
        "unity": report.get("unity"),
        "binding": chosen["binding"],
        "bound": ((report.get("provenance_binding") or {})
                  if chosen["binding"] else None),
        "bundle_rehash": _rehash_bundle(repo_root, bundle.get("path"),
                                        bundle.get("sha256")),
        "considered": [{"evidence": r["name"], "kind": r["kind"],
                        "binding": (r["binding"] or {}).get("status")}
                       for r in rows],
    }


# --------------------------------------------------------------------
# ONE AVATAR, ONE CURRENT TEST SLOT
# --------------------------------------------------------------------
#
# Gary must never be asked to choose, wearing a headset, between two
# things that both look like the avatar he asked for. So before the
# gate says READY it counts the Factory-owned local test artifacts that
# bind to the requested avatar, and if there is more than one it
# REFUSES.
#
# WHAT WAS MEASURED FIRST, because the honest answer changed the shape
# of this check. The watched directory holds exactly ONE file:
#
#     .../LocalLow/VRChat/VRChat/Avatars/lord-zyvrax.vrca
#     7,450,104 bytes   sha 293bcf8c...   2026-09-03T11:26:23Z
#
# and the test-report that produced it names that exact absolute path,
# byte count and sha. Build & Test OVERWRITES `<avatar-id>.vrca`, so
# the slot cannot accumulate versions by itself. This check is not
# cleaning up a mess. It is the assertion that the count STAYS one,
# stated where a person is about to act on it.
#
# THE COUNT IS NOT OF EVERY .vrca IN THE DIRECTORY. A third-party test
# avatar, and another Factory avatar's own current slot, are both
# legitimate neighbours -- refusing because they exist would be a gate
# that can never be satisfied and that invites someone to delete
# somebody else's file to pass it. Only artifacts that bind to the
# REQUESTED avatar are counted.

SLOT_SCHEMA = "af-test-slot/1"

ONE_CURRENT = "ONE_CURRENT_TEST_ARTIFACT"
AMBIGUOUS_TEST_AVATARS = "AMBIGUOUS_TEST_AVATARS"
STALE_TEST_ARTIFACT = "STALE_TEST_ARTIFACT"
NO_LOCAL_TEST_ARTIFACT = "NO_LOCAL_TEST_ARTIFACT"
SLOT_UNMEASURED = "TEST_SLOT_UNMEASURED"
SLOT_NOT_ANCHORED = "TEST_SLOT_NOT_ANCHORED"

#: The slot verdicts that make the gate REFUSE. `SLOT_UNMEASURED` and
#: `SLOT_NOT_ANCHORED` are NOT here, and the reason is stated in the
#: receipt every time: they mean the directory VRChat watches for this
#: candidate could not be positively identified, which is a limit on
#: what was proved and not a claim that the slot is empty.
SLOT_REFUSALS = (AMBIGUOUS_TEST_AVATARS, STALE_TEST_ARTIFACT,
                 NO_LOCAL_TEST_ARTIFACT)

#: Separators that make `<avatar-id><sep><something>.vrca` a VARIANT of
#: the requested avatar rather than an unrelated file. These are the
#: names that sit next to each other in the client's list and get
#: picked by mistake.
VARIANT_SEPARATORS = ("-", "_", ".", " ")


def belongs_to(stem: str, avatar_id: str, known_ids) -> bool:
    """Is `<stem>.vrca` an artifact OF the requested avatar?

    `kairo` must not be held responsible for `kairo-quest` when
    `kairo-quest` is itself a declared avatar with its own slot --
    otherwise a repository that grows a second avatar makes the first
    one permanently untestable. So a prefix match only counts when the
    longer name is NOT an avatar in its own right.
    """
    if stem == avatar_id:
        return True
    if stem in set(known_ids or ()):
        return False
    return any(stem.startswith(avatar_id + sep)
               for sep in VARIANT_SEPARATORS)


def _slot_directory(candidate: dict, avatars_dir):
    """Which directory to count, and whether we can PROVE it is the one.

    ANCHORED means the directory is the one that holds this candidate's
    own bundle -- either handed in explicitly, or read from the
    absolute `bundle_path` the build/test report recorded. Only an
    anchored directory may be called empty; an unanchored one is a
    guess, and a guess must never manufacture a refusal.
    """
    if avatars_dir is not None:
        return Path(avatars_dir), "explicit"
    bundle = (candidate or {}).get("bundle_path")
    if bundle:
        path = Path(str(bundle).replace("\\", "/"))
        if path.is_absolute() and path.parent.is_dir():
            return path.parent, "candidate"
    return Path(localtest_mod.DEFAULT_AVATARS_DIR), "default"


def local_test_slot(repo_root, avatar_id: str, candidate: dict,
              environment: str, source=None, avatars_dir=None,
              known_ids=None) -> dict:
    """Exactly one Factory-owned local test artifact, or say which.

    The survivor is BOUND, not merely counted: the avatar it names, the
    generation it carries, its re-hashed sha256, the timestamp the
    build wrote it, and the master and source sha it descends from all
    land in the returned block. A count with nothing attached to it
    would prove that a file exists, which was never the question.
    """
    source = source or {}
    if known_ids is None:
        try:
            from factory.avatar import gc as gc_mod
            known_ids = gc_mod.avatar_ids(repo_root)
        except Exception:                                  # noqa: BLE001
            known_ids = set()

    directory, anchor = _slot_directory(candidate, avatars_dir)
    block = {
        "schema": SLOT_SCHEMA,
        "avatar_id": avatar_id,
        "directory": str(directory),
        "anchor": anchor,
        "anchored": anchor in ("explicit", "candidate"),
        "environment": environment,
        "mine": [],
        "other_factory_avatars": [],
        "foreign": [],
        "count": 0,
        "artifact": None,
        "expected_sha256": (candidate or {}).get("bundle_sha256"),
        "expected_bytes": (candidate or {}).get("bundle_bytes"),
        "built_utc": (candidate or {}).get("generated_utc"),
        "generation": source.get("generation"),
        "intended_generation": source.get("intended_generation"),
        "master": source.get("master"),
        "source_sha256": source.get("source_sha256"),
        "limits": [],
    }

    def out(verdict, why):
        block["verdict"] = verdict
        block["why"] = why
        block["refuses"] = verdict in SLOT_REFUSALS
        return block

    if not directory.is_dir():
        block["limits"].append(
            "the watched directory does not exist on this machine")
        return out(SLOT_UNMEASURED,
                   f"{directory} is not a directory, so the number of "
                   f"local test artifacts is unmeasured -- which is a "
                   f"limit on what was proved, not a count of zero")

    try:
        entries = sorted(directory.glob("*" + localtest_mod.SUFFIX))
    except OSError as exc:                                 # noqa: BLE001
        return out(SLOT_UNMEASURED,
                   f"{directory} could not be listed: {exc}")

    for path in entries:
        stem = path.stem
        row = {"name": path.name, "stem": stem}
        try:
            stat = path.stat()
            row["bytes"] = stat.st_size
            row["modified_utc"] = stat.st_mtime
        except OSError as exc:                             # noqa: BLE001
            row["readable"] = False
            row["why"] = str(exc)
        if belongs_to(stem, avatar_id, known_ids):
            row["path"] = str(path)
            block["mine"].append(row)
        elif stem in set(known_ids or ()):
            block["other_factory_avatars"].append(row)
        else:
            # NOT OURS. Named, never counted, never touched.
            block["foreign"].append(row)
    block["count"] = len(block["mine"])

    if block["count"] > 1:
        names = ", ".join(row["name"] for row in block["mine"])
        return out(AMBIGUOUS_TEST_AVATARS,
                   f"{block['count']} Factory-owned local test "
                   f"artifacts bind to {avatar_id}: {names}. A person "
                   f"asked to 'test {avatar_id}' would be choosing "
                   f"between them, and a physical result recorded "
                   f"against that choice would name a candidate nobody "
                   f"can identify afterwards. ONE avatar, ONE current "
                   f"test generation.")

    if block["count"] == 0:
        if block["anchored"] and environment == LOCAL_BUILD_TEST:
            return out(NO_LOCAL_TEST_ARTIFACT,
                       f"no local test artifact for {avatar_id} in "
                       f"{directory}, which is the directory this "
                       f"candidate's own bundle_path names. A green "
                       f"build report and an absent bundle is exactly "
                       f"the pairing that sends a person to wear "
                       f"something else.")
        block["limits"].append(
            "the directory VRChat watches for this candidate could not "
            "be positively identified, so an empty result is not "
            "evidence that the slot is empty")
        return out(SLOT_NOT_ANCHORED,
                   f"no artifact for {avatar_id} in {directory}, but "
                   f"the directory was resolved by {anchor!r} rather "
                   f"than from this candidate, so this is not a "
                   f"measurement of this candidate's slot")

    artifact = block["mine"][0]
    block["artifact"] = artifact
    if not artifact.get("path"):
        return out(SLOT_UNMEASURED, "the single artifact is unreadable")

    expected = block["expected_sha256"]
    if expected:
        try:
            artifact["sha256"] = localtest_mod.sha256_file(
                artifact["path"])
        except OSError as exc:                             # noqa: BLE001
            return out(SLOT_UNMEASURED,
                       f"{artifact['name']} could not be hashed: {exc}")
        if artifact["sha256"] != expected:
            return out(STALE_TEST_ARTIFACT,
                       f"{artifact['name']} hashes to "
                       f"{artifact['sha256'][:12]} and this candidate "
                       f"was built as {str(expected)[:12]}; the one "
                       f"file in the slot is NOT the one being "
                       f"certified")
    else:
        block["limits"].append(
            "the candidate carries no bundle sha256, so the survivor "
            "was counted and bound by name but not by bytes")

    return out(ONE_CURRENT,
               f"exactly one Factory-owned local test artifact binds to "
               f"{avatar_id}: {artifact['name']}"
               + (f", sha {artifact['sha256'][:12]}"
                  if artifact.get("sha256") else "")
               + f", generation {block['generation']}")


def assembly_facts(repo_root, avatar_id: str, platform: str) -> dict:
    """Placement, SDK validation, performance and humanoid state, from
    the assemble report that produced the scene the bundle was built
    from."""
    repo_root = Path(repo_root)
    suffix = ("" if platform == bridge_mod.DEFAULT_PLATFORM
              else f"-{platform}")
    evidence = repo_root / bridge_mod.EVIDENCE_DIR / avatar_id
    report = _read_json(evidence / f"assemble{suffix}-report.json")
    if report is None:
        return {"present": False,
                "why": f"no assemble{suffix}-report.json"}
    alerts = report.get("sdk_alerts") or {}
    validation = report.get("validation") or {}
    performance = validation.get("performance") or {}
    humanoid = report.get("humanoid") or {}
    return {
        "present": True,
        "generated_utc": report.get("generated_utc"),
        "result": report.get("result"),
        "placement": report.get("placement"),
        "descriptor": report.get("descriptor"),
        "face_fx": report.get("face_fx"),
        "pipeline_manager": report.get("pipeline_manager"),
        "platform_settings": report.get("platform_settings"),
        "humanoid": {
            "animation_type": humanoid.get("animation_type"),
            "skeleton_bones": humanoid.get("skeleton_bones"),
            "mapped_count": humanoid.get("mapped_count"),
            "avatar_is_valid": humanoid.get("avatar_is_valid"),
            "avatar_is_human": humanoid.get("avatar_is_human"),
            "animator_is_human": humanoid.get("animator_is_human"),
            "built_from": humanoid.get("built_from"),
        },
        "rig_pose": report.get("rig_pose"),
        "sdk_validation": {
            "platform": alerts.get("platform"),
            "alert_count": alerts.get("count"),
            "blocking": alerts.get("blocking"),
            "alerts": alerts.get("alerts"),
            "errors": report.get("errors") or [],
            "warnings": report.get("warnings") or [],
        },
        "performance": {
            "overall_rating": performance.get("overall_rating"),
            "performance_rank": performance.get("performance_rank"),
            "scored_against": performance.get("scored_against"),
            "measured": performance.get("measured"),
        },
    }


# --------------------------------------------------------------------
# the known defect register
# --------------------------------------------------------------------

def _inventory_defects(repo_root, manifest: dict, pointer) -> list:
    """Rows from the DERIVED defect inventory (factory/avatar/defect_inventory.py) for the pointer's current candidate.  A product with no inventory for the candidate yields ONE `inventory:MISSING` row in state UNKNOWN: prose that lists
    defects while the inventory omits them is never read as a clean candidate."""
    from factory.avatar import defect_inventory as _DI
    target = str(((manifest.get("provenance") or {}).get("master_pointer")) or "").replace("\\", "/").split("/")
    product = target[1] if len(target) > 2 and target[0] == "avatar-projects" else None
    sha = (pointer or {}).get("current_sha256")
    missing = [{"defect": "inventory:MISSING", "state": "UNKNOWN", "source": "defect-records v2",
                "why": "no derived defect inventory exists for this candidate (product %r, candidate %s): the open-defect list is unknown, not empty" % (product, sha)}]
    if not product or not sha:
        return missing
    inv = _DI.inventory(repo_root, product, candidate_sha256=sha)
    if not inv["present"]:
        return missing
    rows = []
    for d in inv["defects"]:
        if d["status"] in ("closed", "superseded", "withdrawn"):
            continue
        why = d["symptom"] or ""
        crit = (d.get("closure_criterion") or {}).get("text")
        rows.append({"defect": "inventory:" + d["defect_id"],
                     "state": "AESTHETIC_CHOICE" if d["kind"] == "aesthetic_choice" else d["status"].upper(),
                     "source": "defect-records v2",
                     "why": why + (" | closes when: " + crit if crit else "")})
    return rows


def known_defects(repo_root, manifest: dict, motion=None,
                  master_pointer=None) -> list:
    """Everything already known to be wrong with this avatar.

    PRINTED BEFORE EVERY PHYSICAL TEST. Gary must be able to tell a
    known open defect from a regression in the thing he is testing, and
    the only way to guarantee that is to hand him the list.
    """
    rows = []
    for gate in sorted((motion or {}).get("required_failed") or []):
        rows.append({"defect": f"motion:{gate}",
                     "state": "RED",
                     "source": "Motion Certificate",
                     "why": "a required motion gate is not green"})
    for gate in sorted((motion or {}).get("required_unmeasured") or []):
        rows.append({"defect": f"motion:{gate}",
                     "state": "UNMEASURED",
                     "source": "Motion Certificate",
                     "why": "a required motion gate has no measurement"})

    # The master pointer carries the wave's own open list, written by
    # whoever promoted it. It is the closest thing the factory has to
    # an author's note and it is already on disk.
    pointer = master_pointer
    if pointer is None:
        provenance = manifest.get("provenance") or {}
        target = provenance.get("master_pointer")
        if target:
            pointer = _read_json(Path(repo_root) / target)
    for name, why in sorted(((pointer or {}).get("still_open")
                             or {}).items()):
        rows.append({"defect": f"source:{name}",
                     "state": "OPEN",
                     "source": "CURRENT-PC-MASTER.json still_open",
                     "why": why})
    rows.extend(_inventory_defects(repo_root, manifest, pointer))
    return rows


# --------------------------------------------------------------------
# the receipt
# --------------------------------------------------------------------

def build_receipt(repo_root, manifest: dict, advertised: str,
                  environment: str, feature: str,
                  ledger=None, chain=None, motion=None,
                  avatars_dir=None, device=None) -> dict:
    """Every fact the gate judged, in one machine-readable record.

    Named by its own hash, so a physical result recorded against it
    cannot silently come to describe a different build.
    """
    repo_root = Path(repo_root)
    from factory.avatar import carrier_baseline as _CB
    try:
        _CB.require_for_avatar(repo_root, (manifest.get("avatar") or {}).get("id"), where="human-test gate")
    except _CB.BaselineRefused as exc:
        raise HumanTestError(str(exc)) from exc
    if environment not in ENVIRONMENTS:
        raise HumanTestError(
            f"{environment!r} is not an environment a person can test; "
            f"the environments are {list(ENVIRONMENTS)}. An unnamed "
            f"environment is how a local bundle and a server package "
            f"come to be confused.")
    if feature not in FEATURES:
        raise HumanTestError(
            f"{feature!r} is not a declared feature scope; the scopes "
            f"are {feature_names()}")
    if advertised not in parity_mod.advertised_platforms(manifest):
        raise HumanTestError(
            f"{advertised!r} is not an advertised platform of this "
            f"avatar ({parity_mod.advertised_platforms(manifest)}). "
            f"'test Zyvrax' is not a testable instruction; a platform "
            f"is.")

    avatar_id = manifest["avatar"]["id"]
    platform = parity_mod.build_platform(advertised)
    led = ledger or ledger_mod.Ledger.load(repo_root, avatar_id)
    intended = led.intended_generation()
    chain = chain or parity_mod.chain(repo_root, manifest, advertised,
                                      led, intended)

    links = chain["links"]
    source_generation = links["source"].get("generation")
    provenance = parity_mod.provenance_block(
        _for_platform(manifest, platform))
    pointer = _read_json(
        repo_root / (provenance.get("master_pointer") or "nowhere"))

    # The candidate is hoisted because the SLOT is measured against it:
    # the directory that holds this candidate's own bundle is the only
    # directory whose emptiness means anything.
    candidate = candidate_facts(repo_root, avatar_id, platform,
                                environment, manifest=manifest)
    slot = local_test_slot(repo_root, avatar_id, candidate, environment,
                     source={
                         "generation": source_generation,
                         "intended_generation": intended,
                         "master": links["source"].get("declared"),
                         "source_sha256": links["source"].get(
                             "source_sha256")},
                     avatars_dir=avatars_dir)

    body = {
        "schema": SCHEMA,
        "avatar_id": avatar_id,
        "avatar_name": (manifest.get("avatar") or {}).get("name"),
        # THE DEVICE, STATED. Part of the receipt's identity: a desktop session is a different receipt from a headset one, and neither is ever relabelled.
        "device": _device_record(device, advertised),
        "created_at": ledger_mod.utc_now(),

        # 1. repository state
        "repo": repo_state(repo_root),

        # 2. source generation
        "source": {
            "master": links["source"].get("declared"),
            "source_sha256": links["source"].get("source_sha256"),
            "generation": source_generation,
            "promoted_utc": links["source"].get("promoted_utc"),
            "intended_generation": intended,
            "status": links["source"]["status"],
        },

        # 3. export generation
        "export": {
            "fbx": links["fbx"].get("fbx"),
            "fbx_sha256": links["fbx"].get("fbx_sha256"),
            "export_record": links["fbx"].get("export_record"),
            "exported_from_sha256": links["fbx"].get(
                "export_recorded_source_sha256"),
            "status": links["fbx"]["status"],
        },

        # 4. Unity import generation
        "unity_import": {
            "asset_path": links["unity_import"].get("asset_path"),
            "imported_sha256": links["unity_import"].get(
                "imported_sha256"),
            "expected_sha256": links["unity_import"].get(
                "expected_sha256"),
            "project": (manifest.get("unity") or {}).get("project"),
            "status": links["unity_import"]["status"],
        },

        # 5. avatar identity, 6. platform, 14. local vs server
        "identity": {
            "blueprint_id": (manifest.get("publish") or {}).get(
                "blueprint_id"),
            "environment": environment,
            "environment_words": ENVIRONMENT_WORDS[environment],
        },
        "platform": {
            "advertised": advertised,
            "build_platform": platform,
            "vrchat_platform": bridge_mod.VRCHAT_PLATFORM_NAMES.get(
                platform),
            "unity_build_target": bridge_mod.PLATFORMS.get(platform),
        },

        # 13. the build candidate
        "candidate": candidate,

        # 13a. THE CANDIDATE AS IT IS NOW: blend (manifest and pointer),
        # FBX and assemble report, hashed at gate time, and the direct
        # pointer-vs-blend_source comparison (G2).
        "local_binding": _local_binding(repo_root, manifest, platform,
                                        avatar_id),

        # 13b. ONE AVATAR, ONE CURRENT TEST SLOT. Counted and BOUND --
        # avatar, generation, sha, build timestamp, source provenance.
        "test_slot": slot,

        # 7. transforms, 8. humanoid, 9. SDK, 10. performance
        "assembly": assembly_facts(repo_root, avatar_id, platform),

        # 15. server state -- reported, never borrowed
        "server": {
            "status": links["server"]["status"],
            "why": links["server"]["why"],
            "generation": links["server"].get("generation"),
            "server_binding": links["server"].get("server_binding"),
            "package": links["server"].get("package"),
        },

        # physical QA, per environment. An attestation of the LIVE
        # avatar says nothing about a local bundle and the reverse is
        # equally true, so they are never pooled.
        "physical_qa": _physical_state(led, advertised, environment,
                                       source_generation),

        # 16. platform parity, stated without implying release
        "platform_parity": _parity_row(repo_root, manifest, led,
                                       intended),

        # 11/12. what the feature needs and what the machine proved
        "feature": dict(FEATURES[feature], name=feature),

        # 17. known defects
        "known_defects": known_defects(repo_root, manifest, motion,
                                       pointer),
        "motion_certificate": motion,
        "chain": {name: links[name]["status"]
                  for name in parity_mod.LINKS},
    }
    body["candidate_sha256"] = digest(body)
    body["candidate_id"] = (
        f"{avatar_id}:{advertised}:{environment}:"
        f"{source_generation or 'nogeneration'}:"
        f"{body['candidate_sha256'][:12]}")
    return body


def _local_binding(repo_root, manifest: dict, platform: str,
                   avatar_id: str) -> dict:
    cur = parity_mod.current_bindings(
        repo_root, _for_platform(manifest, platform), avatar_id, platform)
    return {"current": cur,
            "pointer_vs_blend_source":
                parity_mod.pointer_vs_blend_source(cur)}


def binding_refusals(receipt: dict, environment: str) -> list:
    """G1-G4: every reason the build/test report is not THIS candidate.

    * a report with no binding block is `legacy_unbound` and is refused
      for a LOCAL_BUILD_TEST request (a LIVE_SERVER request is judged by
      links 5-6, so a legacy report is only flagged there);
    * a block that omits something, or whose hashes / times contradict
      the current blend, FBX or assemble report, is refused everywhere;
    * the bundle file is re-hashed now: a mismatch is refused, and an
      unmeasurable `build` bundle is refused because nothing else will
      ever hash it (a Build & Test bundle is hashed by the slot check);
    * a build older than the assemble it followed is refused;
    * the master pointer and manifest.blend_source must agree.
    """
    out = []
    cand = receipt.get("candidate") or {}
    if not cand.get("bundle_sha256"):
        return out
    binding = cand.get("binding") or {}
    status = binding.get("status")
    considered = ", ".join(
        f"{c['evidence']}={c['binding']}"
        for c in cand.get("considered") or [])
    if status == parity_mod.LEGACY_UNBOUND:
        if environment == LOCAL_BUILD_TEST:
            out.append(
                f"legacy_unbound: {cand.get('evidence')} records no "
                f"candidate binding (blend / FBX / assemble report "
                f"hashes), so nothing shows it descends from the "
                f"current candidate. Re-run the verb with the current "
                f"factory ({considered})")
    elif status in (parity_mod.BINDING_MISMATCH,
                    parity_mod.BINDING_INCOMPLETE):
        out.append(
            f"{status}: no build/test report binds to the current "
            f"candidate; the best one, {cand.get('evidence')}: "
            + "; ".join(binding.get("problems") or []))
    rehash = cand.get("bundle_rehash") or {}
    if rehash.get("status") == "MISMATCH":
        out.append(
            f"the bundle file {rehash.get('path')} hashes to "
            f"{str(rehash.get('measured_sha256'))[:12]} now and the "
            f"report says it was "
            f"{str(rehash.get('expected_sha256'))[:12]}: the bytes on "
            f"disk are not the bytes that were built")
    elif rehash.get("status") == "UNMEASURED"             and cand.get("kind") == "build_only":
        out.append(
            f"the build-only bundle cannot be re-hashed at gate time "
            f"({rehash.get('why')}); nothing else will ever measure it")
    built = cand.get("generated_utc")
    assembled = (((receipt.get("local_binding") or {}).get("current")
                  or {}).get("assembled_utc"))
    if built and assembled and built < assembled:
        out.append(
            f"the candidate was built {built} and the scene was "
            f"assembled {assembled}: the build predates the assemble it "
            f"would be judged by")
    out.extend(f"pointer_vs_blend_source: {why}" for why in
               (receipt.get("local_binding") or {}).get(
                   "pointer_vs_blend_source") or [])
    return out


def _for_platform(manifest: dict, platform: str) -> dict:
    from factory.avatar import manifest as manifest_mod
    return manifest_mod.for_platform(manifest, platform)


def _physical_state(ledger, advertised: str, environment: str,
                    generation) -> dict:
    """Whether a PERSON has worn THIS environment at THIS generation.

    An attestation from an older generation is reported as
    `superseded` and never as current. That is requirement in one
    line: a successful human test of one generation must never apply
    to a newer one.
    """
    current = None
    superseded = []
    for row in ledger.rows:
        if row.get("event") != "platform_attested":
            continue
        if row.get("platform") != advertised:
            continue
        # Rows written before environments existed are SERVER rows:
        # `attest` has always required link 5 to be current.
        row_env = row.get("environment") or LIVE_SERVER
        if row_env != environment:
            continue
        if generation and row.get("generation") == generation:
            current = row
        else:
            superseded.append(row)
    return {
        "environment": environment,
        "generation": generation,
        "status": parity_mod.CURRENT if current else parity_mod.ABSENT,
        "attestation": current,
        "superseded_attestations": superseded,
        "why": ("a person wore this environment at this generation"
                if current else
                "no person has worn this environment at this "
                "generation"),
    }


def _parity_row(repo_root, manifest: dict, ledger, intended) -> dict:
    """Every advertised platform's link status, side by side.

    Reported so that a single-platform diagnostic never reads as
    cross-platform release readiness. It does NOT require the other
    platform to be rebuilt.
    """
    rows = {}
    for name in parity_mod.advertised_platforms(manifest):
        try:
            other = parity_mod.chain(repo_root, manifest, name, ledger,
                                     intended)
        except Exception as exc:                   # pragma: no cover
            rows[name] = {"error": f"{exc.__class__.__name__}: {exc}"}
            continue
        rows[name] = {
            "local_chain_current": other.get("local_chain_current"),
            "server": other["links"]["server"]["status"],
            "physical_qa": other["links"]["physical_qa"]["status"],
            "generation": other.get("generation"),
        }
    return {
        "intended_generation": intended,
        "platforms": rows,
        "note": "per-platform, never pooled. A green row here is that "
                "platform's own state and is not a claim about the "
                "release.",
    }


# --------------------------------------------------------------------
# the gate
# --------------------------------------------------------------------

def current_motion_certificate(repo_root, avatar_id: str, advertised: str,
                               generation, source_sha256):
    """The Motion Certificate this candidate may be judged by, or None.

    Looked up under the LINEAGE id in this order: the platform's own,
    `master`, then `candidate-<sha12>` (an unpromoted test candidate is
    certified as itself). EVERY hit is bound to the bytes under test: its
    `source_sha256` must equal the source link's sha256 and a candidate
    certificate must name that same sha in its `candidate` block. A
    certificate for another candidate, or one that records no hash, is
    REJECTED -- reported, never adopted -- because a passing record for
    other bytes is the exact failure this gate exists to stop.
    Returns `(certificate | None, [rejection reasons])`.
    """
    from factory.avatar import certify as certify_mod
    from factory.motion import store as store_mod

    names = [advertised, "master"]
    if source_sha256:
        names.append(certify_mod.candidate_artifact(source_sha256))
    rejected = []
    for name in names:
        found = store_mod.current(repo_root, avatar_id, name, generation)
        if found is None:
            continue
        if not source_sha256:
            return found, rejected
        if found.get("source_sha256") != source_sha256:
            rejected.append(
                f"{name} certificate {found.get('certificate_id')} is bound to "
                f"{str(found.get('source_sha256'))[:12]}, not the candidate "
                f"{source_sha256[:12]}")
            continue
        block = found.get("candidate")
        if isinstance(block, dict) and block.get("sha256") != source_sha256:
            rejected.append(f"{name} certificate names candidate "
                            f"{str(block.get('sha256'))[:12]}, not {source_sha256[:12]}")
            continue
        return found, rejected
    return None, rejected


def _face_refusals(manifest: dict, platform: str, receipt: dict,
                   spec: dict) -> list:
    """Refusals for a feature scope that is ABOUT the face (`requires_face`).

    A scope that does not list `requires_face` is untouched: floor, hands,
    motion and release keep their semantics, and no avatar is required to
    have a face. Three independent sources must agree, because each can be
    stale or wrong alone: the manifest's DECLARATION, the assemble report's
    facts, and the test report's read-back of the assembled prefab (that
    last one is what a person would actually wear). Missing evidence is a
    refusal, never a pass; none of it says the feature WORKS.
    """
    from factory.avatar import facial

    needs = tuple(spec.get("requires_face") or ())
    if not needs:
        return []
    # `platform` is the ADVERTISED name (Windows/Android); manifest.for_platform takes the BUILD name (pc/android), the same mapping certify uses.
    resolved = _for_platform(manifest, parity_mod.build_platform(platform)) or manifest
    descriptor = resolved.get("descriptor") or {}
    assembly = receipt.get("assembly") or {}
    candidate = receipt.get("candidate") or {}
    out = []
    for need in needs:
        label = {"lip_sync": "speech (lip sync)", "eye_look": "automatic Eye Look"}[need]
        declared = (facial.lip_sync_functional(descriptor) if need == "lip_sync"
                    else facial.eye_look_functional(descriptor))
        if not declared:
            problems = (facial.lip_sync_problems(descriptor) if need == "lip_sync"
                        else facial.eye_look_problems(descriptor))
            out.append(
                f"{label} is not declared functional by the manifest "
                f"({'; '.join(problems) or 'disabled, absent or Default'}); "
                f"a person cannot test a feature the build does not carry")
            continue
        if not assembly.get("present"):
            out.append(f"no assemble report, so {label} is UNMEASURED")
        else:
            report = {"descriptor": assembly.get("descriptor"),
                      "face_fx": assembly.get("face_fx")}
            out += [f"{label}: {why}" for why in
                    facial.assembled_problems(descriptor, report, only=(need,))]
        out += [f"{label}: {why}" for why in facial.built_evidence_problems(
            descriptor, candidate.get("descriptor_validation"), only=(need,))]
    return out


def _device_record(device, advertised: str) -> dict:
    if device is None:   # historical behaviour, now said out loud instead of implied
        name = "pcvr_headset" if parity_mod.build_platform(advertised) == "pc" else "quest_headset"
        return {"name": name, "words": DEVICES[name], "source": "DEFAULT_FOR_PLATFORM (not declared by the caller)"}
    if device not in DEVICES:
        raise HumanTestError(f"unknown device {device!r}; one of {sorted(DEVICES)}")
    if device == "quest_headset" and parity_mod.build_platform(advertised) == "pc":
        raise HumanTestError("a Windows bundle is not tested on a standalone Quest")
    if device in ("desktop", "pcvr_headset") and parity_mod.build_platform(advertised) != "pc":
        raise HumanTestError(f"{device!r} needs the Windows bundle")
    return {"name": device, "words": DEVICES[device], "source": "DECLARED"}


def _runtime_diagnostic_refusals(repo_root, manifest: dict, feature: str, spec: dict) -> list:
    """The diagnostic scopes (blink, pants_driver) test a RUNTIME mechanism: refuse unless the machine can show the mechanism is wired into the exact bound prefab.

    The declaration lives in contracts/pipeline/runtime-diagnostics/<avatar id>.json, NOT in the manifest: the manifest's hash is part of the candidate-bound local-test exception, and a
    declaration of what to observe must not be able to disturb that binding.  Missing evidence is a refusal."""
    needs = tuple(spec.get("requires_runtime") or ())
    if not needs:
        return []
    from factory.avatar import local_test_exception as _lte
    avatar_id = (manifest.get("avatar") or {}).get("id")
    path = Path(repo_root) / RUNTIME_DIAGNOSTICS_DIR / f"{avatar_id}.json"
    doc = _read_json(path)
    out = []
    if not isinstance(doc, dict) or feature not in (doc.get("diagnostics") or {}):
        return [f"{feature}: no runtime-diagnostics declaration for {avatar_id!r} ({path}); a person cannot judge a mechanism the build does not declare"]
    decl = doc["diagnostics"][feature]
    now = _lte.measure(repo_root, manifest)
    project = Path(_lte._abs(repo_root, (manifest.get("unity") or {}).get("project", "")))
    assets = now.get("referenced_controllers_and_assets") or {}
    for rel, needles in (decl.get("must_contain") or {}).items():
        if rel not in assets:
            out.append(f"{feature}: the bound prefab does not reference {rel}")
            continue
        text = (project / rel).read_text(encoding="utf-8", errors="replace")
        for needle in needles:
            if needle not in text:
                out.append(f"{feature}: {rel} does not contain {needle!r}")
    for rel, needles in (decl.get("must_not_contain") or {}).items():
        if rel not in assets:
            out.append(f"{feature}: the bound prefab does not reference {rel}")
            continue
        text = (project / rel).read_text(encoding="utf-8", errors="replace")
        for needle in needles:
            if needle in text:
                out.append(f"{feature}: {rel} contains {needle!r}, which would compete with the descriptor for the same shape")
    if decl.get("owner") == "descriptor":
        out += descriptor_blink_refusals(manifest, feature)
    if decl.get("owner") == "vrchat_default_body_layers":
        out += default_body_layer_refusals(project, (manifest.get("unity") or {}).get("prefab", ""), feature)
    if not (decl.get("must_contain") or decl.get("must_not_contain") or decl.get("owner")):
        out.append(f"{feature}: the declaration names nothing to verify")
    return out


def limb_reference_facts(repo_root, manifest: dict) -> dict:
    """What the import's OWN stored Humanoid reference pose says about the limbs, computed now from the importer .meta (factory.limbs.reference_pose_audit: hand
    side, palm up or down, left / right agreement), and the signed knee direction the chain measured on this import (<builds>/_avatar/<id>/regression/walk/
    leg-direction.json, counted only while it names the import's current model and .meta).  Nothing here is copied from another avatar and no angle limit lives here.
    {"reference_pose": {"state": PASS | FAIL | UNVERIFIED, ...}, "leg_direction": {"state": PASS | FAIL | UNVERIFIED, ...}}.  Editor facts: not VRChat tracking or IK."""
    import hashlib
    from factory.limbs import reference_pose_audit as _rpa
    unity = manifest.get("unity") or {}
    avatar_id = (manifest.get("avatar") or {}).get("id")
    out = {"reference_pose": {"state": "UNVERIFIED", "why": None}, "leg_direction": {"state": "UNVERIFIED", "why": None}, "leg_reference": {"state": "UNVERIFIED", "why": None},
           "leg_stance": {"state": "UNVERIFIED", "why": None}, "skin_showthrough": {"state": "UNVERIFIED", "why": None}}
    meta = None
    try:
        from factory.avatar import local_test_exception as _lte
        name = (manifest.get("source_assets") or {}).get("fbx_as") or Path(str((manifest.get("source_assets") or {}).get("fbx") or "")).name
        meta = Path(_lte._abs(repo_root, unity.get("project", ""))) / str(unity.get("import_root") or "") / (name + ".meta")
        rec = _rpa.audit_meta_file(meta)
        out["reference_pose"] = {"state": "PASS" if rec.get("ok") else "FAIL", "why": None if rec.get("ok") else "; ".join(rec.get("problems") or [])[:600],
                                 "meta_sha256": (rec.get("bound") or {}).get("meta_sha256"), "review": [f.get("code") for f in rec.get("findings") or [] if f.get("level") == "REVIEW"],
                                 "sides": rec.get("sides")}
        lr = rec.get("leg_runtime_requirements") or {}
        out["leg_reference"] = {"state": lr.get("state") or "UNVERIFIED", "why": "; ".join(lr.get("problems") or [])[:700] or None, "judged_by": lr.get("judged_by"),
                                "meta_sha256": (rec.get("bound") or {}).get("meta_sha256")}
        # the stored reference's sideways stance against the model's own bind, as its OWN required fact (review R1 at f25d0cb1: nested under leg_reference, an
        # unreadable model left the aggregate at PASS).  PASS and FAIL are measurements; anything else is UNVERIFIED and is never folded into either.
        stance = _rpa.stance_against_model_file(meta, meta.with_suffix(""))
        st_state = stance.get("state") if stance.get("state") in ("PASS", "FAIL") else "UNVERIFIED"
        out["leg_stance"] = {"state": st_state, "why": ("; ".join(stance.get("problems") or [])[:700] or None) if st_state == "FAIL" else
                             (None if st_state == "PASS" else "the stance of the stored reference against the model could not be measured (%s)" % (stance.get("why") or "no reason given")),
                             "reference_over_hip_width": stance.get("reference_over_hip_width"), "model_over_hip_width": stance.get("model_over_hip_width"),
                             "judged_by": stance.get("judged_by"), "meta_sha256": (rec.get("bound") or {}).get("meta_sha256")}
    except Exception as exc:  # noqa: BLE001 - an import that cannot be read is unverified, never passed
        out["reference_pose"]["why"] = "the import's reference pose could not be read (%s: %s)" % (type(exc).__name__, str(exc)[:200])
        out["leg_reference"]["why"] = out["reference_pose"]["why"]
        out["leg_stance"]["why"] = out["reference_pose"]["why"]
    builds = Path(repo_root) / "builds"                      # where the ship chain writes this candidate's regression records (Chain.work)
    f = builds / "_avatar" / str(avatar_id) / "regression" / "walk" / "leg-direction.json"
    doc = _read_json(f)
    leg = out["leg_direction"]
    if not isinstance(doc, dict):
        leg["why"] = "no signed knee-direction record for this candidate (%s)" % f
    else:
        bound = doc.get("bound") or {}
        now_meta = hashlib.sha256(meta.read_bytes()).hexdigest() if meta is not None and meta.is_file() else None
        model = meta.with_suffix("") if meta is not None else None
        now_model = hashlib.sha256(model.read_bytes()).hexdigest() if model is not None and model.is_file() else None
        if not bound.get("meta_sha256") or not bound.get("model_sha256"):
            leg["why"] = "the knee-direction record does not name the import it was measured on"
        elif bound.get("meta_sha256") != now_meta or bound.get("model_sha256") != now_model:
            leg["why"] = "the knee-direction record was measured on another import (rig, mesh or reference changed since)"
        else:
            leg.update({"state": "PASS" if doc.get("ok") else "FAIL", "why": None if doc.get("ok") else "; ".join(doc.get("problems") or [])[:600], "record": str(f).replace("\\", "/")})
    # covered skin seen through cloth in the chain's dumped poses, knees-out squats included.  The record is VALIDATED here against the files as they are now (review R2
    # at f25d0cb1): the model, its .meta, the measured prefab, the controller that drives the correctives, the measurement's version and settings, the dump run, and
    # an actual measurement for every required pose.  The verdict is recomputed from the pose data; the verdict string is never trusted.
    from tools.phase import skin_showthrough as _ss
    f2 = builds / "_avatar" / str(avatar_id) / "skin-showthrough.json"
    doc2 = _read_json(f2)
    st = out["skin_showthrough"]
    if not isinstance(doc2, dict):
        st["why"] = "no skin-through-cloth record for this candidate (%s); run the ship chain's regression stage on it" % f2
    else:
        def _h(p):
            try:
                return hashlib.sha256(Path(p).read_bytes()).hexdigest() if p is not None and Path(p).is_file() else None
            except OSError:
                return None
        proj = Path(_lte._abs(repo_root, unity.get("project", ""))) if unity.get("project") else None
        rec_inputs = doc2.get("inputs") or {}
        rec_prefab = str((rec_inputs.get("prefab") or {}).get("path") or "")
        ctl_rel = str((rec_inputs.get("controller") or {}).get("path") or "")
        now = {"model": _h(meta.with_suffix("")) if meta is not None else None, "meta": _h(meta),
               "prefab": _h(proj / str(unity.get("prefab"))) if proj is not None and unity.get("prefab") else None,
               "controller": _h(proj / ctl_rel) if proj is not None and ctl_rel else None}
        if rec_prefab and unity.get("prefab") and rec_prefab != str(unity.get("prefab")).replace("\\", "/"):
            state, why = "UNVERIFIED", "the skin-through-cloth record measured another prefab (%s) than the one this candidate ships (%s)" % (rec_prefab, unity.get("prefab"))
        else:
            state, why = _ss.validate_record(doc2, now)
        # 2026-11-26: a FAIL that validated on the current files may be skin seen UP AN OPEN HEM, which the measurement cannot tell from skin through the cloth.  The
        # second record (tools/phase/skin_opening.py) classifies the same samples; it lifts the FAIL only when it is bound to exactly this first record, this
        # classifier and these dump files and every figure holds.  Missing, stale, malformed or undecided: the FAIL stands.  UNVERIFIED is never lifted.
        opening_note = None
        if state == "FAIL":
            f3 = f2.with_name("skin-opening.json")
            doc3 = _read_json(f3)
            if isinstance(doc3, dict):
                from tools.phase import skin_opening as _so
                s3, w3 = _so.resolve(doc2, f2, doc3)
                st["opening_record"] = {"record": str(f3).replace("\\", "/"), "state": s3, "why": w3}
                if s3 == "PASS":
                    state, opening_note = "PASS", w3
                else:
                    why = "%s [opening record: %s]" % (why, w3)
        st.update({"state": state, "why": why if state != "PASS" else None, "record": str(f2).replace("\\", "/")})
        if state == "PASS":
            st["scope"] = "the Editor's dumped poses only; not VRChat IK" + ("; " + opening_note if opening_note else "")
            st["poses_measured"] = sorted((doc2.get("poses") or {}).keys())
    return out


def _limb_reference_refusals(receipt: dict, spec: dict, facts: dict) -> list:
    """A feature that judges the hands or the body's motion is refused while the import's own reference pose is structurally wrong or cannot be read, or (motion
    scopes) while the measured knee direction fails, is missing, or was measured on another import.  UNVERIFIED evidence a scope requires is a refusal, never a pass."""
    needs = tuple(spec.get("requires_limb_reference") or ())
    receipt["limb_reference"] = {k: {a: b for a, b in v.items() if a != "sides"} for k, v in facts.items()}
    out = []
    if "reference_pose" in needs:
        r = facts["reference_pose"]
        if r["state"] == "FAIL":
            out.append("the import's Humanoid reference pose is structurally wrong: %s" % r["why"])
        elif r["state"] != "PASS":
            out.append("the import's Humanoid reference pose is UNVERIFIED: %s" % r["why"])
    if "leg_direction" in needs:
        r = facts["leg_direction"]
        if r["state"] == "FAIL":
            out.append("signed knee direction failed on this import: %s" % r["why"])
        elif r["state"] != "PASS":
            out.append("signed knee direction is UNVERIFIED for this import: %s; run the ship chain's regression stage on this candidate" % r["why"])
    if "leg_reference" in needs:                      # VRChat's documented leg requirement, judged by sign and dominance on the stored reference pose (reference_pose_audit.leg_runtime_requirements)
        r = facts.get("leg_reference") or {"state": "UNVERIFIED", "why": "not measured"}
        if r["state"] == "FAIL":
            out.append("the stored reference pose departs from VRChat's rig guidance for the legs as the factory reads it: %s. This is the stored reference only (not the SDK "
                       "T-Pose or IK-Pose clip, not runtime) and not a demonstrated cause; a motion or release judgement is not offered on a rig in that state" % r["why"])
        elif r["state"] != "PASS":
            out.append("the reference pose's knee bend is UNVERIFIED for this import: %s" % r["why"])
    if "leg_stance" in needs:                         # sideways stance of the stored reference against the model's own bind; missing evidence is not a pass
        r = facts.get("leg_stance") or {"state": "UNVERIFIED", "why": "not measured"}
        if r["state"] == "FAIL":
            out.append("the stored reference pose does not stand as the model is built: %s. Editor fact (stored reference against the model's bind), not runtime" % r["why"])
        elif r["state"] != "PASS":
            out.append("the stance of the stored reference pose is UNVERIFIED for this import: %s" % r["why"])
    if "skin_showthrough" in needs:                   # skin the outfit covers, seen through the cloth in a dumped pose (2026-11-21: reported on a worn z4s; nothing had measured it)
        r = facts.get("skin_showthrough") or {"state": "UNVERIFIED", "why": "not measured"}
        if r["state"] == "FAIL":
            out.append("covered skin shows through the cloth in the Editor's own poses on this import: %s" % r["why"])
        elif r["state"] != "PASS":
            out.append("skin through cloth is UNVERIFIED for this import: %s" % r["why"])
    return out


#: VRCAvatarDescriptor.AnimLayerType.  The layers that drive the BODY: a custom controller on any of them means what a person sees is that controller, not VRChat's own locomotion and IK.
BODY_LAYER_TYPES = {0: "Base", 2: "Additive", 3: "Gesture", 4: "Action", 6: "Sitting", 7: "TPose", 8: "IKPose"}
_LAYER_OVERRIDE = re.compile(r"propertyPath:\s*(customizeAnimationLayers|(?:base|special)AnimationLayers\.Array\.(?:size|data\[\d+\]\.[A-Za-z]+))\s*\n\s*value:[ \t]*([^\n]*)\n\s*objectReference:\s*\{([^}]*)\}")
_SOURCE_PREFAB = re.compile(r"m_SourcePrefab:\s*\{[^}]*guid:\s*([0-9a-f]{32})")


def body_layer_facts(project, prefab_rel) -> dict:
    """The avatar descriptor's playable-layer settings as the bound prefab chain stores them (the runtime prefab and every prefab it is a variant of; the outermost value wins).
    {"read": bool, "customize": int | None, "layers": {"base[0]": {"type", "is_default", "controller"}, ...}, "why": str | None}.  Reads files only."""
    project = Path(project)
    prefab = project / str(prefab_rel)
    out = {"read": False, "customize": None, "layers": {}, "why": None}
    if not prefab_rel or not prefab.is_file():
        out["why"] = "the bound prefab is not on disk (%s)" % prefab
        return out
    guid_to_asset = {}
    for meta in (project / "Assets").rglob("*.prefab.meta"):
        for line in meta.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("guid:"):
                guid_to_asset[line.split(":", 1)[1].strip()] = meta.with_suffix("")
                break
    chain, cur, seen = [], prefab, set()
    while cur is not None and cur.is_file() and cur not in seen:           # outermost first
        seen.add(cur)
        text = cur.read_text(encoding="utf-8", errors="replace")
        chain.append(text)
        m = _SOURCE_PREFAB.search(text)
        cur = guid_to_asset.get(m.group(1)) if m else None
    values = {}
    for text in chain:                                                     # an override in an outer prefab wins over an inner one
        for m in _LAYER_OVERRIDE.finditer(text):
            values.setdefault(m.group(1), (m.group(2).strip(), m.group(3).strip()))
    inner = chain[-1]                                                      # the authored prefab holds the serialized component itself
    m = re.search(r"^\s*customizeAnimationLayers:\s*(\d+)", inner, re.M)
    if not m:                                                              # the chain did not reach the prefab that holds the descriptor (a link that cannot be followed): overrides alone prove nothing
        out["why"] = "no avatar descriptor layer settings found at the end of the bound prefab chain"
        return out
    out["customize"] = int(values["customizeAnimationLayers"][0] or 0) if "customizeAnimationLayers" in values else int(m.group(1))
    for kind in ("base", "special"):
        if re.search(r"^\s*%sAnimationLayers:\s*\n\s*- " % kind, inner, re.M):
            out["why"] = "the authored prefab serializes %sAnimationLayers inline, which this reader does not parse" % kind
            return out
        size = int((values.get("%sAnimationLayers.Array.size" % kind) or ("0", ""))[0] or 0)
        for i in range(size):
            pre = "%sAnimationLayers.Array.data[%d]." % (kind, i)
            ctrl = values.get(pre + "animatorController")
            out["layers"]["%s[%d]" % (kind, i)] = {"type": int((values.get(pre + "type") or ("0", ""))[0] or 0), "is_default": int((values.get(pre + "isDefault") or ("0", ""))[0] or 0),
                                                 "controller": bool(ctrl and "guid" in ctrl[1])}
    out["read"] = True
    return out


def default_body_layer_refusals(project, prefab_rel, feature: str) -> list:
    """A scope that observes VRChat's own tracking and IK: refuse unless every body-driving playable layer of the bound prefab is VRChat's default.  Unreadable is a refusal."""
    f = body_layer_facts(project, prefab_rel)
    if not f["read"]:
        return ["%s: the bound prefab's playable layers could not be read (%s); what drives the body is UNVERIFIED" % (feature, f["why"])]
    out = []
    for key, layer in sorted(f["layers"].items()):
        name = BODY_LAYER_TYPES.get(layer["type"])
        if name and (not layer["is_default"] or layer["controller"]):
            out.append("%s: the %s layer (%s) is not VRChat's default (isDefault %s, custom controller %s); the body would be driven by that controller, not by the client's own locomotion and IK"
                       % (feature, name, key, layer["is_default"], layer["controller"]))
    return out


def descriptor_blink_refusals(manifest: dict, feature: str = "blink") -> list:
    """A blink owned by the avatar descriptor's eyelid slot (VRChat's own automatic blink): the manifest must enable eye look, use Blendshapes eyelids and name the blink shape."""
    eye = ((manifest.get("descriptor") or {}).get("eye_look")) or {}
    out = []
    if not eye.get("enabled"):
        out.append(f"{feature}: the declaration says the descriptor owns the blink, but the manifest does not enable eye look")
    if eye.get("eyelid_type") != "Blendshapes":
        out.append(f"{feature}: the descriptor owns the blink but its eyelid type is {eye.get('eyelid_type')!r}, not 'Blendshapes'")
    if not eye.get("blink_blend_shape"):
        out.append(f"{feature}: the descriptor owns the blink but names no blink blend shape")
    return out


_DESCRIPTOR_BLINK_IGNORE = (
    "the pupil is a rounded patch, not the painted blob: judged by the eyes scope, not this one",
    "the blink is VRChat's own automatic blink driven by the avatar descriptor's eyelid slot; this candidate has no FX blink layer, so what you see is the client's, not the Animator's",
)


_EYES_KNOWN = (
    "the eyelids do NOT follow the gaze in this candidate (the LookUp/LookDown shapes only lift the pupil patch); the scope's 'the lids follow' is not expected here and is not a failure",
    "the pupil is a rounded patch moved on a new eye bone, not the painted blob: its shape differs from z2q's by design (judge whether you accept it)",
    "gaze range is small by design: up/down/inner 10 degrees, outer 6 degrees; at full up the pupil touches the upper lid outline",
)


def scope_ignore(feature_name: str, ignore, receipt: dict) -> list:
    """The scope's ignore lines, corrected for a candidate whose eye look is configured: the blink scope's stock lines say eye look is not implemented, which is false for it."""
    eye = (((receipt.get("assembly") or {}).get("descriptor") or {}).get("eye_look")) or {}
    if feature_name == "blink" and eye.get("enabled"):
        return list(_DESCRIPTOR_BLINK_IGNORE)
    if feature_name == "eyes" and eye.get("enabled"):
        return list(ignore or []) + list(_EYES_KNOWN)
    return list(ignore or [])


def certify(repo_root, manifest: dict, advertised: str,
            environment: str, feature: str = "floor",
            ledger=None, avatars_dir=None, device=None) -> dict:
    """HUMAN_TEST_READY, or every reason it is not.

    FAILS CLOSED. Anything FAILED, STALE, UNKNOWN, UNMEASURED or
    AMBIGUOUS is `HUMAN_TEST_NOT_READY`.
    """
    from factory.qa import packet_guard as _PG
    _PG.assert_mapping_inputs(manifest, repo_root=repo_root, what="human-test certify", product=(manifest.get("avatar") or {}).get("id"))
    from factory.limbs import armdiagnostic
    from factory.motion import certificate as cert_mod
    from factory.motion import store as store_mod

    repo_root = Path(repo_root)
    from factory.iterate import guard as _fast_guard
    try:   # a FAST_LOOP output is never a human-test candidate (manifest FBX / source assets / manifest path)
        _fast_guard.assert_manifest_certifiable(manifest, what="human-test candidate")
    except _fast_guard.FastLoopRefused as exc:
        raise HumanTestError(str(exc)) from exc
    try:   # a diagnostic-review artifact is viewer-only: never a human-test candidate
        armdiagnostic.refuse_diagnostic(repo_root, manifest, verb="human-test")
    except armdiagnostic.DiagnosticLeak as exc:
        raise HumanTestError(str(exc)) from exc
    avatar_id = manifest["avatar"]["id"]
    led = ledger or ledger_mod.Ledger.load(repo_root, avatar_id)
    intended = led.intended_generation()

    if advertised not in parity_mod.advertised_platforms(manifest):
        raise HumanTestError(
            f"{advertised!r} is not an advertised platform of this "
            f"avatar ({parity_mod.advertised_platforms(manifest)})")
    chain = parity_mod.chain(repo_root, manifest, advertised, led,
                             intended)
    generation = chain["links"]["source"].get("generation")

    stored, certificate_rejected = current_motion_certificate(
        repo_root, avatar_id, advertised, generation,
        chain["links"]["source"].get("source_sha256"))
    motion = cert_mod.summarise(stored) if stored else None

    receipt = build_receipt(repo_root, manifest, advertised,
                            environment, feature, ledger=led,
                            chain=chain, motion=motion,
                            avatars_dir=avatars_dir, device=device)
    spec = FEATURES[feature]
    refusals = []
    slot_refusals = []
    refusals += _runtime_diagnostic_refusals(repo_root, manifest, feature, spec)
    if spec.get("requires_limb_reference"):
        refusals += _limb_reference_refusals(receipt, spec, limb_reference_facts(repo_root, manifest))
    if spec.get("requires_limb_measured"):
        refusals += _limb_measured_refusals(receipt, spec, limb_reference_facts(repo_root, manifest))
    from factory.recipes import learning as _learning             # a qualification copy is diagnostic evidence: never a physical test, never the test menu
    refusals += _learning.production_refusals((manifest.get("unity") or {}).get("project"), (manifest.get("source_assets") or {}).get("fbx"))
    if spec.get("diagnostic") and environment == LIVE_SERVER:
        refusals.append(f"feature {feature!r} is a DIAGNOSTIC scope and is never run against the live server")

    # -- the candidate must be tied to a repository state -------------
    repo = receipt["repo"]
    if not repo.get("available"):
        refusals.append(
            f"this candidate cannot be tied to a repository state "
            f"({repo.get('why')}), so a physical result recorded "
            f"against it would name no SHA")

    # -- a DIAGNOSTIC local-test exception (factory.avatar.local_test_exception) --
    # It lets Build & Test run without arm approval for ONE hash-bound candidate. Here it is a stated, standing known defect; it must still bind the candidate being
    # certified; and it can never satisfy a release, a motion judgement or anything about the live server.
    from factory.avatar import local_test_exception as _lte
    if _lte.active_for(repo_root, avatar_id):
        receipt.setdefault("known_defects", []).append({
            "defect": "arm_mechanics", "state": "UNAPPROVED", "source": "local-test exception",
            "why": "arm visual approval is UNAPPROVED and arm-process evidence is MISSING_UNRESOLVED; this candidate is a DIAGNOSTIC local test only"})
        receipt["diagnostic_exception"] = {"active": True, "arm_visual_approval": "UNAPPROVED", "arm_process_evidence": "MISSING_UNRESOLVED"}
        if feature in ("release", "motion"):
            refusals.append(f"feature {feature!r} is refused: this candidate is under a DIAGNOSTIC local-test exception (arm approval UNAPPROVED); it can never support release acceptance or a motion judgement")
        if environment == LIVE_SERVER:
            refusals.append("LIVE_SERVER is refused: this candidate is under a DIAGNOSTIC local-test exception and is never published, uploaded or promoted")
        try:
            _lte.check(repo_root, manifest, verb="test", platform=parity_mod.build_platform(advertised))
        except _lte.ExceptionError as exc:
            refusals.append(f"the local-test exception no longer binds this candidate: {exc}")

    # -- links 1-4, every environment ---------------------------------
    for name in LOCAL_LINKS:
        link = chain["links"][name]
        if link["status"] not in parity_mod.SATISFIED:
            refusals.append(
                f"link {name} is {link['status']}: {link['why']}")

    # -- the candidate itself -----------------------------------------
    cand = receipt["candidate"]
    if not cand.get("bundle_sha256"):
        refusals.append(
            f"no passing {environment} candidate exists for "
            f"{advertised}: {cand.get('why') or cand.get('evidence')}. "
            f"A person cannot test a bundle that was never built.")
    elif environment == LOCAL_BUILD_TEST and not cand[
            "loadable_in_client"]:
        refusals.append(
            "the only passing candidate came from `build`, which "
            "produces the bundle and loads it nowhere. Build & Test "
            "is what puts an avatar in the client's Test Avatars "
            "list; run `af-avatar test` before asking for a physical "
            "test.")

    # -- the candidate must descend from THIS blend, FBX and assemble --
    refusals += binding_refusals(receipt, environment)

    # -- the candidate must not predate the source it claims ----------
    built = cand.get("generated_utc")
    promoted = receipt["source"].get("promoted_utc")
    if built and promoted and built < promoted:
        refusals.append(
            f"the candidate was built {built} and the master it "
            f"claims was promoted {promoted}; a build cannot carry a "
            f"generation that did not yet exist")

    # -- placement, where the feature needs it ------------------------
    if spec["requires_placement"]:
        refusals += _placement_refusals(receipt)

    # -- facial features, where the feature is about them ---------------
    refusals += _face_refusals(manifest, advertised, receipt, spec)

    # -- humanoid / rig ------------------------------------------------
    humanoid = (receipt["assembly"].get("humanoid") or {})
    if receipt["assembly"].get("present"):
        if not humanoid.get("avatar_is_valid"):
            refusals.append(
                "the humanoid Avatar is not valid, so nothing about "
                "how this avatar stands or moves is measurable")
        if not humanoid.get("animator_is_human"):
            refusals.append(
                "the Animator is not humanoid; VRChat will not treat "
                "this as a humanoid avatar")
    else:
        refusals.append(
            f"no assemble report for {advertised}, so placement, "
            f"humanoid state, SDK validation and performance are all "
            f"UNMEASURED for this candidate")

    # -- SDK validation ------------------------------------------------
    if spec["requires_sdk_clean"]:
        sdk = receipt["assembly"].get("sdk_validation") or {}
        blocking = sdk.get("blocking")
        if blocking is None:
            refusals.append(
                "SDK validation was never run for this candidate")
        elif blocking:
            # A candidate-bound allowance for ONE measured performance finding, Windows LOCAL_BUILD_TEST only (factory.avatar.local_test_allowance). It removes exactly
            # that finding from the count when every binding matches; the rating stays reported and is listed as an open known defect. Anything else still refuses.
            from factory.avatar import local_test_allowance as _lta
            allowance = _lta.evaluate(repo_root, manifest, sdk, platform=advertised, environment=environment, feature=feature,
                                      source_sha256=receipt["source"].get("source_sha256"))
            if allowance["allowance_id"]:
                receipt["sdk_allowance"] = allowance
            for item in allowance["allowed"]:
                receipt.setdefault("known_defects", []).append({
                    "defect": item["alert"], "state": "OPEN", "source": "local-test SDK allowance " + str(allowance["allowance_id"]),
                    "why": f"{item['metric']} measures {item['measured']}: rated {item['rating']} for this platform. Allowed for this exact candidate's Windows local test only; "
                           f"the rating is unchanged and it still blocks shipping"})
            remaining = allowance["remaining_blocking"]
            if allowance["allowance_id"] and allowance["problems"]:
                refusals.append("the local-test SDK allowance does not apply to this candidate: " + "; ".join(allowance["problems"]))
            if remaining:
                refusals.append(
                    f"the VRChat SDK reports {remaining} BLOCKING "
                    f"finding(s) for this candidate"
                    + (f" (after {len(allowance['allowed'])} allowed for this local test)" if allowance["allowed"] else ""))
        for problem in sdk.get("errors") or []:
            refusals.append(f"assemble error: {problem}")

    # -- motion, only where the feature is about motion ----------------
    if spec["requires_motion_green"]:
        if motion is None:
            refusals.append(
                f"no Motion Certificate is current at generation "
                f"{generation}; for a {feature} test that is a "
                f"refusal, not a warning")
            refusals.extend(f"rejected: {why}" for why in certificate_rejected)
        else:
            red = sorted(list(motion.get("required_failed") or [])
                         + list(motion.get("required_unmeasured")
                                or []))
            if red:
                refusals.append(
                    f"required motion gates are not green: {red}")

    # -- the environment's own prerequisites ---------------------------
    if environment == LIVE_SERVER:
        server = chain["links"]["server"]
        if server["status"] not in parity_mod.SATISFIED:
            refusals.append(
                f"link server is {server['status']}: {server['why']}. "
                f"Testing the LIVE avatar means wearing whatever "
                f"VRChat holds, and that is not proven to be this "
                f"generation -- use {LOCAL_BUILD_TEST}, or upload "
                f"first with explicit authorisation.")
        elif intended and server.get("generation") \
                and server["generation"] != intended:
            refusals.append(
                f"VRChat holds generation {server['generation']} and "
                f"the intended generation is {intended}; a physical "
                f"test of the live avatar would certify the wrong "
                f"build")

    # -- release scope also demands the whole chain --------------------
    if feature == "release":
        for name in parity_mod.LINKS:
            link = chain["links"][name]
            if link["status"] not in parity_mod.SATISFIED:
                refusals.append(
                    f"release scope requires link {name}, which is "
                    f"{link['status']}")

    # -- ONE AVATAR, ONE CURRENT TEST SLOT ----------------------------
    #
    # Last, and separate. Everything above asks whether the evidence is
    # green; this asks whether the machine can say WHICH artifact a
    # person would put on. A candidate can be perfectly certified and
    # still be one of two files with a claim to the same name, and
    # sending Gary to choose between them is how a physical PASS comes
    # to describe a build nobody can identify afterwards.
    slot = receipt["test_slot"]
    if slot.get("refuses"):
        slot_refusals.append(f"{slot['verdict']}: {slot['why']}")

    result = REFUSED if slot_refusals else (
        NOT_READY if refusals else READY)
    refusals = slot_refusals + refusals
    verdict = {
        "schema": GATE_SCHEMA,
        "result": result,
        "test_slot": slot,
        "avatar_id": avatar_id,
        "platform": advertised,
        "environment": environment,
        "feature": feature,
        "generation": generation,
        "intended_generation": intended,
        "candidate_id": receipt["candidate_id"],
        "candidate_sha256": receipt["candidate_sha256"],
        "refusals": refusals,
        "known_defects": receipt["known_defects"],
        "receipt": receipt,
        "test_instruction": instruction(receipt) if result == READY
                            else None,
        "note": ("HUMAN_TEST_READY means the machine has proved the "
                 "candidate is internally current. It is never a "
                 "claim about how the avatar looks or feels -- that "
                 "is the entire reason a person is being asked."),
    }
    return verdict


def _placement_refusals(receipt: dict) -> list:
    """The floor gate, read from the CANDIDATE and from the scene.

    BOTH, because they are different artefacts. The assemble report
    describes the scene the bundle was built from; the build/test
    report describes the bundle. A candidate built before the scene
    was corrected passes one and fails the other.
    """
    refusals = []
    for where, block in (("the assembled scene",
                          (receipt["assembly"] or {}).get("placement")),
                         ("the built candidate",
                          (receipt["candidate"] or {}).get(
                              "placement"))):
        if block is None:
            refusals.append(
                f"placement is UNMEASURED for {where}; an unmeasured "
                f"floor is not a passed floor")
            continue
        if not block.get("checked"):
            refusals.append(
                f"placement was not checked for {where}: "
                f"{block.get('why')}")
            continue
        if not block.get("standing"):
            problems = block.get("problems") or []
            refusals.append(
                f"placement FAILED for {where}: "
                + ("; ".join(problems) if problems
                   else "not standing"))
    return refusals


def _limb_measured_refusals(receipt: dict, spec: dict, facts: dict) -> list:
    """A DIAGNOSTIC scope that observes a limb needs that limb's Editor facts MEASURED on this exact import, so the observation can be read against them: missing, stale or
    unreadable evidence refuses.  A measured FAIL does not refuse (observing a failing limb is what the scope is for); it is stated in the receipt as an open known defect.
    This relaxes nothing for `hands`, `motion` or `release`, which keep `requires_limb_reference`."""
    receipt["limb_reference"] = {k: {a: b for a, b in v.items() if a != "sides"} for k, v in facts.items()}
    words = {"reference_pose": "the import's Humanoid reference pose", "leg_direction": "signed knee direction", "leg_reference": "the stored reference pose's knee bend against the factory's reading of VRChat's rig guidance",
             "leg_stance": "the stored reference pose's sideways stance against the model's own bind",
             "skin_showthrough": "skin through cloth in the chain's dumped poses"}
    out = []
    for key in tuple(spec.get("requires_limb_measured") or ()):
        r = facts[key]
        if r["state"] == "FAIL":
            receipt.setdefault("known_defects", []).append({"defect": "limb_reference:" + key, "state": "FAIL", "source": "measured on this import", "why": r["why"]})
        elif r["state"] != "PASS":
            out.append("%s is UNVERIFIED for this import: %s; it must be measured on this exact import before a person observes the limb" % (words[key], r["why"]))
    return out


# --------------------------------------------------------------------
# the instruction handed to a person
# --------------------------------------------------------------------

def instruction(receipt: dict) -> dict:
    """The exact physical test, never "try the avatar"."""
    feature = receipt["feature"]
    platform = receipt["platform"]
    environment = receipt["identity"]["environment"]
    candidate = receipt["candidate"]
    local = environment == LOCAL_BUILD_TEST
    return {
        "program": "VRChat",
        "device": (receipt.get("device") or {}).get("words")
                  or ("PCVR headset" if platform["build_platform"] == "pc" else "standalone Quest headset"),
        "device_declared": (receipt.get("device") or {}).get("source"),
        "scope": ("DIAGNOSTIC: judges ONLY this feature. It is not motion acceptance, arm approval, release acceptance or permission to publish or upload, and a PASS or FAIL "
                  "here says nothing about any other feature." if feature.get("diagnostic") else
                  "judges ONLY this feature; a PASS or FAIL here says nothing about any other feature."),
        "platform": platform["advertised"],
        "wear": ENVIRONMENT_WORDS[environment],
        # WHICH ENTRY, SAID LOUDLY, BECAUSE THE WRONG ONE WAS PICKED
        # FOUR TIMES. A published avatar of the same name sits in the
        # ordinary avatar list and is fetched from VRChat's servers; the
        # local Build & Test entry lives under Test Avatars and is never
        # downloaded. They look alike in the menu, and picking the
        # published one produced four physical tests of a build nobody
        # had made that day.
        "where_to_find_it": (
            "VRChat avatar menu -> TEST AVATARS section. NOT the "
            "ordinary avatar list: an avatar of the same name may be "
            "PUBLISHED on your account, and selecting that one wears a "
            "build this run did not produce. Build & Test transmits "
            "nothing; this entry is local to this machine and is "
            "replaced by the next Build & Test."
            if local else
            "the avatar's normal entry in your own avatar list; this "
            "is the LIVE published avatar"),
        # Hot-swap state, reported rather than assumed. --watch-avatars
        # switches a wearer who is ALREADY in a test avatar that gets
        # rebuilt; it cannot move anyone out of a published avatar, so
        # it is convenience and never a prerequisite.
        "live_update": (localtest_mod.watch_avatars_state()
                        if local else None),
        "avatar_name": receipt.get("avatar_name"),
        "blueprint_id": receipt["identity"]["blueprint_id"],
        "candidate_id": receipt["candidate_id"],
        "bundle_sha256": candidate.get("bundle_sha256"),
        "built_utc": candidate.get("generated_utc"),
        "bound_to": {
            "candidate_blend": (candidate.get("bound") or {}).get(
                "candidate_blend"),
            "fbx": (candidate.get("bound") or {}).get("fbx"),
            "assemble_report": (candidate.get("bound") or {}).get(
                "assemble_report"),
        },
        "feature": feature["name"],
        "question": feature["question"],
        "pass_is": feature["passes_when"],
        "fail_is": feature["fails_when"],
        "ignore": scope_ignore(feature["name"], feature.get("ignore"), receipt)
                  + [f"{row['defect']} ({row['state']})"
                     for row in receipt.get("known_defects") or []],
        # NO DEFAULT: a scope that does not declare what to collect used to inherit the floor scope's mirror-feet and horizon screenshots (the hands test asked for feet and horizon).  It now has to say.
        "collect": list(_declared_collect(feature)),
        # The recording command READS THE CLIENT LOG. Named here with
        # the log step beside it, because the person who is about to
        # take the headset off is the only one who can make sure there
        # is a log to read.
        "record_with": (
            "af-avatar.cmd human-test-result " + receipt["avatar_id"]
            + " --candidate " + receipt["candidate_id"]
            + " --pass|--fail"
            + (" [--log <output_log_*.txt>, default the newest]"
               if local else "")),
    }


# --------------------------------------------------------------------
def _declared_collect(feature) -> tuple:
    c = feature.get("collect")
    if not c:
        raise HumanTestError(f"feature {feature.get('name')!r} declares no `collect`: a scope must say what evidence the person is asked for (it may not inherit another scope's)")
    return tuple(c)


# --------------------------------------------------------------------
# storage: a receipt is never mutated
# --------------------------------------------------------------------

def store_dir(repo_root, avatar_id: str) -> Path:
    return (Path(repo_root) / bridge_mod.EVIDENCE_DIR / avatar_id
            / "human-test")


def receipt_path(repo_root, avatar_id: str, receipt: dict) -> Path:
    platform = receipt["platform"]["advertised"]
    environment = receipt["identity"]["environment"]
    generation = receipt["source"].get("generation") or "nogeneration"
    return store_dir(repo_root, avatar_id) / (
        f"{platform}-{environment}-{generation}-"
        f"{receipt['candidate_sha256'][:12]}.json")


def write_receipt(repo_root, receipt: dict) -> Path:
    """Never overwrites: the filename carries the receipt's own hash,
    so a collision is the same bytes."""
    avatar_id = receipt["avatar_id"]
    path = receipt_path(repo_root, avatar_id, receipt)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            json.dumps(receipt, indent=2, sort_keys=True,
                       default=str) + "\n",
            encoding="utf-8", newline="\n")
    return path


def load_receipt(repo_root, avatar_id: str, candidate_id: str):
    directory = store_dir(repo_root, avatar_id)
    if not directory.is_dir():
        return None
    for path in sorted(directory.glob("*.json")):
        data = _read_json(path)
        if data and data.get("candidate_id") == candidate_id:
            return data
    return None


def record_result(repo_root, manifest: dict, candidate_id: str,
                  passed: bool, notes=None, recorded_by=None,
                  ledger=None, local_test=None) -> dict:
    """Bind a PERSON'S result to the exact candidate they wore.

    REFUSES WITHOUT A RECEIPT. A physical result with no candidate is
    an opinion about an unknown build, which is the state this whole
    module exists to make impossible.

    AND REFUSES WITHOUT PROOF OF WHICH AVATAR WAS WORN. A receipt binds
    the result to a candidate the factory BUILT. It says nothing about
    what a person then picked from a menu -- and three times in a row,
    what was picked was a PUBLISHED avatar carrying an old build, while
    every artifact the factory owned was correct. Those three sessions
    produced physical observations about the wrong generation, and each
    one sent somebody looking for a defect in geometry that was fine.

    So for a LOCAL_BUILD_TEST result, `local_test` must be a passing
    verdict from `factory.avatar.localtest.certify`. Absence is not a
    pass: unexamined is exactly the state that produced the false
    reports. `local_test` is injected rather than computed here so the
    caller owns the filesystem and the client log, and so tests never
    reach the real machine. `cli.local_test_evidence` is the caller
    that builds it -- and until it did, this gate refused every local
    result ever recorded, because nothing supplied the evidence it was
    asking for.
    """
    from factory.qa import packet_guard as _PG
    _PG.assert_mapping_inputs(manifest, repo_root=repo_root, what="human-test result", product=(manifest.get("avatar") or {}).get("id"))
    repo_root = Path(repo_root)
    avatar_id = manifest["avatar"]["id"]
    led = ledger or ledger_mod.Ledger.load(repo_root, avatar_id)
    receipt = load_receipt(repo_root, avatar_id, candidate_id)
    if receipt is None:
        return {
            "schema": RESULT_SCHEMA,
            "recorded": False,
            "candidate_id": candidate_id,
            "refusals": [
                f"no candidate receipt {candidate_id!r} is on disk. A "
                f"physical result must bind to the exact candidate "
                f"that was worn; without one there is nothing to bind "
                f"it to."],
        }

    environment = receipt["identity"]["environment"]
    advertised = receipt["platform"]["advertised"]
    generation = receipt["source"].get("generation")

    # WAS THIS CANDIDATE THE THING ACTUALLY WORN?
    if environment == LOCAL_BUILD_TEST:
        verdict = (local_test or {}).get("verdict")
        if verdict not in localtest_mod.PASSING:
            why = (local_test or {}).get("why") or (
                "no client session was examined, so nothing establishes "
                "which avatar was worn")
            return {
                "schema": RESULT_SCHEMA,
                "recorded": False,
                "candidate_id": candidate_id,
                "avatar_id": avatar_id,
                "environment": environment,
                "result": "TEST_INVALID_WRONG_AVATAR",
                "local_test": local_test,
                "refusals": [
                    "the physical result is not bound to this candidate: "
                    + str(why),
                    "a result gathered while wearing a different avatar "
                    "describes a different generation, and recording it "
                    "would send the next reader after a defect that is "
                    "not there",
                ],
            }
    record = {
        "schema": RESULT_SCHEMA,
        "avatar_id": avatar_id,
        "candidate_id": candidate_id,
        "candidate_sha256": receipt["candidate_sha256"],
        "platform": advertised,
        "environment": environment,
        "feature": receipt["feature"]["name"],
        "device": (receipt.get("device") or {}).get("name"),
        "diagnostic": bool(receipt["feature"].get("diagnostic")),
        "generation": generation,
        "at_utc": ledger_mod.utc_now(),
        "result": "PASS" if passed else "FAIL",
        "notes": notes,
        "recorded_by": recorded_by,
        "local_test": local_test,
        "refusals": [],
        "recorded": True,
    }
    # THE ROW CARRIES THE PROOF, NOT JUST THE ANSWER. Without these two
    # fields the ledger records that a person said PASS and says
    # nothing about which avatar was on screen while they said it --
    # which is indistinguishable from the three rows that would have
    # been written during the incident, and those are the rows a later
    # reader has to be able to tell apart. `binding_strength` travels
    # beside the verdict because it says HOW the binding was made, and
    # a pass whose strength is only "file: path + mtime" is a weaker
    # claim than one that also observed the client load it.
    row = led.append(
        "human_test_result", repo_root=repo_root,
        platform=advertised, generation=generation,
        environment=environment,
        candidate_id=candidate_id,
        receipt_sha256=receipt["candidate_sha256"],
        human_test_feature=receipt["feature"]["name"],
        human_test_device=(receipt.get("device") or {}).get("name"),
        human_test_diagnostic=bool(receipt["feature"].get("diagnostic")),
        human_test_result=record["result"],
        local_test_verdict=(local_test or {}).get("verdict"),
        local_test_binding=(local_test or {}).get("binding_strength"),
        recorded_by=recorded_by,
        why=notes or f"physical {record['result']} reported by a "
                     f"person for {environment}")
    led.write(repo_root)
    record["ledger_row"] = row

    # A LOCAL result is a real result and it is NOT link 6. Link 6 is
    # about the avatar VRChat serves, and a local bundle has never been
    # near a server. Said here so no caller has to infer it.
    record["satisfies_link_6"] = False
    record["why_not_link_6"] = (
        "physical QA (link 6) certifies the LIVE published package. A "
        f"{environment} result certifies the bundle on this machine "
        f"and is recorded as exactly that."
        if environment == LOCAL_BUILD_TEST else
        "record the server attestation with `af-avatar attest`, which "
        "refuses unless link 5 is current")
    return record


# --------------------------------------------------------------------
# human-readable
# --------------------------------------------------------------------

def human(verdict: dict) -> list:
    out = ["", f"  PRE-HUMAN-TEST GATE = {verdict['result']}", ""]
    receipt = verdict["receipt"]
    out.append(f"    avatar        {verdict['avatar_id']}"
               f"  ({receipt.get('avatar_name')})")
    out.append(f"    platform      {verdict['platform']}"
               f"   [{receipt['platform']['vrchat_platform']}]")
    out.append(f"    environment   {verdict['environment']}"
               f"   {ENVIRONMENT_WORDS[verdict['environment']]}")
    out.append(f"    feature       {verdict['feature']}")
    out.append(f"    device        {(receipt.get('device') or {}).get('words')}   [{(receipt.get('device') or {}).get('source')}]")
    out.append(f"    generation    {verdict['generation']}"
               f"   (intended {verdict['intended_generation']})")
    out.append(f"    candidate     {verdict['candidate_id']}")
    repo = receipt["repo"]
    out.append(f"    repo          {repo['branch']} @ "
               f"{repo['head_sha'][:12]}"
               f"   {'clean' if repo['clean'] else 'DIRTY'}"
               f" ({repo['uncommitted_count']} uncommitted)")
    out.append("")
    out.append("    LINK              STATUS")
    for name in parity_mod.LINKS:
        out.append(f"      {name:<16}{receipt['chain'][name]}")
    placement = (receipt["candidate"] or {}).get("placement") or {}
    if placement:
        out.append("")
        out.append(f"    placement     standing="
                   f"{placement.get('standing')}"
                   f"  viewpoint_y={placement.get('viewpoint_y')}"
                   f"  foot_above_root="
                   f"{placement.get('foot_above_root')}")
    if receipt.get("known_defects"):
        out.append("")
        out.append("    KNOWN DEFECTS (not regressions)")
        for row in receipt["known_defects"]:
            out.append(f"      {row['state']:<12}{row['defect']}")
    slot = receipt.get("test_slot") or {}
    if slot:
        out.append("")
        out.append(f"    test slot     {slot.get('verdict')}"
                   f"   count={slot.get('count')}"
                   f"   in {slot.get('directory')}")
        for row in slot.get("other_factory_avatars") or []:
            out.append(f"      neighbour   {row['name']}"
                       f"   (another Factory avatar's own slot)")
        for row in slot.get("foreign") or []:
            out.append(f"      not ours    {row['name']}"
                       f"   (never counted, never touched)")
    if verdict["refusals"]:
        out.append("")
        out.append("    REFUSED BECAUSE" if verdict["result"] == REFUSED
                   else "    NOT READY BECAUSE")
        for line in verdict["refusals"]:
            out.append(f"      - {line}")
    instruction_block = verdict.get("test_instruction")
    if instruction_block:
        out.append("")
        out.append("    PHYSICAL TEST")
        out.append(f"      wear        "
                   f"{instruction_block['wear']}")
        out.append(f"      find it     "
                   f"{instruction_block['where_to_find_it']}")
        out.append(f"      question    "
                   f"{instruction_block['question']}")
        out.append(f"      PASS is     {instruction_block['pass_is']}")
        out.append(f"      FAIL is     {instruction_block['fail_is']}")
    out.append("")
    return out
