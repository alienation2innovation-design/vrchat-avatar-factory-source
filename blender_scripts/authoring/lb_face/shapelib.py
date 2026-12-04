"""The atomic shapes, and the recipes built from them.

ARCHITECTURE. Two layers, deliberately.

The ATOMIC layer is named in VRCFaceTracking's Unified Expressions
style -- JawOpen, MouthSmileLeft, EyeClosedRight and so on. These are
single-purpose deformations that a face-tracking runtime can drive
directly, one parameter per shape.

The BAKED layer -- the fifteen ``vrc.v_*`` visemes and the twelve named
expressions -- is a weighted SUM of atomics, baked into shape keys of
its own. Because blend shapes combine linearly, a baked viseme is
numerically identical to driving its atomics at those weights. That is
what lets both layers coexist: VRChat's viseme lip sync drives the baked
shapes today, hardware face tracking drives the atomics later, and
neither needs the face rebuilt.

Every recipe below is a dictionary of atomic name -> weight.
"""
from __future__ import annotations

#: The fifteen Oculus/OVRLipSync visemes VRChat drives from index 0-14.
#: VRChat auto-detects them from ``v_<name>`` or ``vrc.v_<name>`` in the
#: shape-key name, so the prefixed spelling is used.
VISEME_ORDER = ("sil", "pp", "ff", "th", "dd", "kk", "ch", "ss",
                "nn", "rr", "aa", "e", "ih", "oh", "ou")

#: SIL carries a deliberately tiny press. VRChat's own guidance is that
#: the SIL shape must move at least one vertex by a small imperceptible
#: amount -- a zero-delta shape key can be stripped on import, and an
#: avatar whose SIL was optimised away cannot return to rest between
#: words.
VISEMES = {
    "sil": {"MouthPress": 0.06},
    "pp": {"MouthPress": 1.00, "LipPucker": 0.18},
    "ff": {"LipBite": 0.85, "JawOpen": 0.06, "MouthUpperUp": 0.12},
    "th": {"JawOpen": 0.22, "TongueOut": 0.40, "MouthUpperUp": 0.10},
    "dd": {"JawOpen": 0.26, "TongueUp": 0.65},
    "kk": {"JawOpen": 0.30, "TongueUp": 0.22, "MouthStretchLeft": 0.10,
           "MouthStretchRight": 0.10},
    "ch": {"JawOpen": 0.18, "LipPucker": 0.45, "LipFunnel": 0.35},
    "ss": {"JawOpen": 0.09, "MouthStretchLeft": 0.38,
           "MouthStretchRight": 0.38, "MouthPress": 0.22},
    "nn": {"JawOpen": 0.16, "TongueUp": 0.72},
    "rr": {"JawOpen": 0.22, "LipFunnel": 0.38, "LipPucker": 0.26},
    "aa": {"JawOpen": 0.80, "MouthStretchLeft": 0.10,
           "MouthStretchRight": 0.10},
    "e": {"JawOpen": 0.34, "MouthStretchLeft": 0.46,
          "MouthStretchRight": 0.46},
    "ih": {"JawOpen": 0.21, "MouthStretchLeft": 0.30,
           "MouthStretchRight": 0.30},
    "oh": {"JawOpen": 0.48, "LipPucker": 0.44, "LipFunnel": 0.34},
    "ou": {"JawOpen": 0.18, "LipPucker": 0.86, "LipFunnel": 0.55},
}

#: The three shapes VRChat's Avatar Descriptor needs when Eye Look's
#: Eyelids type is set to Blendshapes: Blink, Looking Up, Looking Down.
EYE_LOOK = {
    "Blink": {"EyeClosedLeft": 1.0, "EyeClosedRight": 1.0},
    "LookUp": {"EyeLidFollowUpLeft": 1.0, "EyeLidFollowUpRight": 1.0},
    "LookDown": {"EyeLidFollowDownLeft": 1.0,
                 "EyeLidFollowDownRight": 1.0},
}

#: Emotions. Each is built so that its MOUTH content is light enough to
#: sum with a viseme without swallowing it -- an expression that drives
#: the jaw to 1.0 freezes speech, which the brief forbids.
EXPRESSIONS = {
    "exp_neutral": {"MouthPress": 0.03},
    "exp_happy": {"MouthSmileLeft": 0.85, "MouthSmileRight": 0.85,
                  "EyeSquintLeft": 0.30, "EyeSquintRight": 0.30,
                  "MouthUpperUp": 0.14, "CheekPuff": 0.10},
    "exp_angry": {"BrowDownLeft": 0.85, "BrowDownRight": 0.85,
                  "EyeSquintLeft": 0.35, "EyeSquintRight": 0.35,
                  "MouthFrownLeft": 0.45, "MouthFrownRight": 0.45,
                  "NoseSneerLeft": 0.55, "NoseSneerRight": 0.55,
                  "MouthPress": 0.28},
    "exp_sad": {"BrowInnerUpLeft": 0.80, "BrowInnerUpRight": 0.80,
                "MouthFrownLeft": 0.70, "MouthFrownRight": 0.70,
                "EyeSquintLeft": 0.15, "EyeSquintRight": 0.15,
                "MouthLowerDown": 0.10},
    "exp_surprised": {"JawOpen": 0.42, "EyeWideLeft": 0.90,
                      "EyeWideRight": 0.90, "BrowInnerUpLeft": 0.85,
                      "BrowInnerUpRight": 0.85, "LipFunnel": 0.25},
    "exp_smug": {"MouthSmileLeft": 0.78, "MouthSmileRight": 0.16,
                 "EyeSquintLeft": 0.38, "EyeSquintRight": 0.10,
                 "BrowInnerUpLeft": 0.45, "BrowDownRight": 0.25},
    "exp_pout": {"MouthLowerDown": 0.32, "LipPucker": 0.62,
                 "MouthFrownLeft": 0.34, "MouthFrownRight": 0.34,
                 "BrowInnerUpLeft": 0.40, "BrowInnerUpRight": 0.40},
    "exp_sleepy": {"EyeClosedLeft": 0.62, "EyeClosedRight": 0.62,
                   "BrowDownLeft": 0.14, "BrowDownRight": 0.14,
                   "JawOpen": 0.07, "MouthSmileLeft": 0.10,
                   "MouthSmileRight": 0.10},
    "exp_stoned": {"EyeClosedLeft": 0.46, "EyeClosedRight": 0.46,
                   "EyeSquintLeft": 0.34, "EyeSquintRight": 0.34,
                   "MouthSmileLeft": 0.44, "MouthSmileRight": 0.44,
                   "BrowDownLeft": 0.18, "BrowDownRight": 0.18,
                   "JawOpen": 0.09},
    "exp_deity": {"BrowDownLeft": 0.58, "BrowDownRight": 0.58,
                  "EyeWideLeft": 0.42, "EyeWideRight": 0.42,
                  "MouthPress": 0.48, "NoseSneerLeft": 0.22,
                  "NoseSneerRight": 0.22, "MouthFrownLeft": 0.18,
                  "MouthFrownRight": 0.18},
    "exp_wink_left": {"EyeClosedLeft": 1.0, "EyeSquintRight": 0.18,
                      "MouthSmileLeft": 0.38, "MouthSmileRight": 0.16},
    "exp_wink_right": {"EyeClosedRight": 1.0, "EyeSquintLeft": 0.18,
                       "MouthSmileRight": 0.38, "MouthSmileLeft": 0.16},
}

#: Combination checks the brief asks for by name, plus the ones that
#: matter for a rig that has to speak while it emotes.
COMBINATIONS = {
    "speech_aa_plus_happy": {"vrc.v_aa": 1.0, "exp_happy": 1.0},
    "speech_oh_plus_angry": {"vrc.v_oh": 1.0, "exp_angry": 1.0},
    "speech_e_plus_surprised": {"vrc.v_e": 1.0, "exp_surprised": 1.0},
    "speech_ou_plus_sleepy": {"vrc.v_ou": 1.0, "exp_sleepy": 1.0},
    "speech_ss_plus_stoned": {"vrc.v_ss": 1.0, "exp_stoned": 1.0},
    "blink_plus_lookup": {"Blink": 1.0, "LookUp": 1.0},
    "blink_plus_lookdown": {"Blink": 1.0, "LookDown": 1.0},
    "wink_left_plus_aa": {"exp_wink_left": 1.0, "vrc.v_aa": 1.0},
    "wink_right_plus_ch": {"exp_wink_right": 1.0, "vrc.v_ch": 1.0},
    # The pose MouthClosed actually exists for. On its own it is a
    # counter-rotation against a jaw that has not moved, which is not a
    # pose any FX layer will ever ask for.
    "jaw_plus_mouthclosed": {"JawOpen": 1.0, "MouthClosed": 1.0},
    "jaw_plus_pucker": {"JawOpen": 0.8, "LipPucker": 0.9},
    "jaw_plus_smile": {"JawOpen": 0.7, "MouthSmileLeft": 0.9,
                       "MouthSmileRight": 0.9},
}

#: Shapes whose deltas must stay inside the face. Everything is checked,
#: but these are the ones a reviewer will look at first.
FACE_REGIONS = ("head", "neck")
