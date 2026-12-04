"""The commercial humanoid compatibility envelope.

WHAT THIS RETIRES. `c8_reach.py:59` refuses to run without
`measurements/gary-body.json`, and that refusal was RIGHT for a
forensic wave: the two standard anthropometric conventions disagree
about this rig by 76mm, which is more than half the deficit being
argued about, so a correction picked from either would be a guess
wearing a decimal point. It is WRONG for a commercial product. One
person's tape measurements are runtime evidence of a defect, not a
specification, and `zyvrax_gates.reach_ratio` scoring the avatar
against `arms.gary_reach_over_eye_height` made a private body the
release requirement for a thing strangers wear.

WHAT REPLACES IT. Two profiles, both derived and both cited, whose
DISAGREEMENT is the envelope. An avatar that clears both is wearable
by a body anywhere between them. The disagreement is represented
rather than resolved by fiat, which is what the plan asked for and
what the evidence actually supports.

WHAT IS DELIBERATELY NOT HERE. Percentile profiles -- p05, p50, p95.
Authoring one honestly needs an anthropometric table, and this
repository does not have one. Writing plausible-looking ratios and
labelling them `percentile` would be inventing the exact thing
`c8_reach` refused to invent, one abstraction layer further from
anyone who could check it. `load_all` returns what exists; a motion
contract that requires a profile nobody authored gets a refusal
naming it, not a silent pass.

GARY'S OWN BODY MAY EXIST AS ONE PROFILE, flagged
`owner_reference: true`, used for diagnosis and for explaining his
headset report -- and never as a release requirement unless the
manifest declares `commission: {for: <name>}`. `release_profiles`
enforces that, so an owner-reference profile cannot become a release
gate by being listed in a contract.

NORMALISATION IS AGAINST EYE HEIGHT. VRChat scales a wearer from the
VIEWPOINT, not from skeleton height, so eye height is the denominator
that matches what the platform actually does. Stature is carried
alongside for diagnosis and is never the denominator.
"""
from __future__ import annotations

from pathlib import Path

from factory.motion import contracts as contracts_mod

BODY_SCHEMA = "af-body-profile-1.schema.json"
BODY_DIR = contracts_mod.BODY_DIR

#: Directions, scored SEPARATELY and never pooled. A pooled score is
#: exactly how shoulders 25% wider than human hid an arm chain that
#: fails forward, overhead and across the body.
DIRECTIONS = ("lateral", "forward", "overhead", "cross_body",
              "to_chest")


class BodyProfile:
    """One normalised body, and what it needs to be able to reach."""

    def __init__(self, data: dict, path=None):
        self.data = data
        self.path = str(path) if path else None
        self.digest = contracts_mod.digest(data)

    @property
    def profile_id(self) -> str:
        return self.data["profile_id"]

    @property
    def source(self) -> str:
        return self.data["source"]

    @property
    def owner_reference(self) -> bool:
        return bool(self.data.get("owner_reference"))

    @property
    def provisional(self) -> bool:
        return bool(self.data.get("provisional"))

    def band(self, name: str):
        return (self.data.get("ratios") or {}).get(name)

    def direction(self, name: str):
        return (self.data.get("directions") or {}).get(name)

    def within(self, name: str, value) -> dict:
        """Is a measured ratio inside this body's band?

        Returns a row rather than a bool: `ABOVE` and `BELOW` are
        different findings, and the compensating-proportions detector
        needs to know which.
        """
        band = self.band(name)
        if band is None:
            return {"ratio": name, "verdict": "NOT_DECLARED",
                    "why": f"this profile declares no band for "
                           f"{name!r}"}
        # A PRIOR MAY ARRIVE AS A CENTRAL VALUE WITH NO RANGE, and that is
        # not the same thing as a band. Every ratio in this module's original
        # two profiles is a range, so `low` and `high` were indexed
        # unconditionally; a `prior_ratio` carrying only a `target` reached
        # this line and raised KeyError three tests deep, in
        # `test_the_human_matrix_names_the_subsidised_cell`,
        # `test_control_the_lateral_pass_is_subsidised_not_earned` and
        # `test_the_ratio_bands_are_reported_and_are_said_to_be_diagnostic`.
        #
        # A measurement cannot be inside or outside a range that does not
        # exist. Manufacturing one around the target would be inventing the
        # spread -- the same move this module's own docstring refuses when it
        # explains why no percentile profile was written. So the absence is
        # REPORTED, and it is reported as its own verdict rather than folded
        # into NOT_DECLARED, because the ratio IS declared and its central
        # value is usable for diagnosis.
        if "low" not in band or "high" not in band:
            return {"ratio": name, "verdict": "NO_BAND",
                    "measured": None if value is None else float(value),
                    "target": band.get("target"),
                    "derivation": band.get("derivation"),
                    "provenance_grade": band.get("provenance_grade"),
                    "why": f"{name!r} is carried from a prior that states a "
                           f"central value and no range. There is no band to "
                           f"be inside, so there is no verdict to give."}
        if value is None:
            return {"ratio": name, "verdict": "UNMEASURED",
                    "low": band["low"], "high": band["high"],
                    "why": "the avatar did not measure this ratio"}
        value = float(value)
        if value < band["low"]:
            verdict = "BELOW"
        elif value > band["high"]:
            verdict = "ABOVE"
        else:
            verdict = "WITHIN"
        return {"ratio": name, "verdict": verdict, "measured": value,
                "low": band["low"], "high": band["high"],
                "target": band.get("target"),
                "derivation": band.get("derivation")}


def profile_path(repo_root, profile_id: str) -> Path:
    return Path(repo_root) / BODY_DIR / f"{profile_id}.json"


def load_profile(repo_root, profile_id=None, path=None) -> BodyProfile:
    repo_root = Path(repo_root)
    path = Path(path) if path else profile_path(repo_root, profile_id)
    if not path.is_file():
        raise contracts_mod.ContractError(
            f"no body profile at {path}. A profile that does not "
            f"exist is not a profile an avatar passes: authoring one "
            f"needs a derivation somebody can check, and inventing "
            f"plausible ratios is the exact thing `c8_reach` refused "
            f"to do.", path)
    data = contracts_mod._load_json(path)
    contracts_mod.validate_against(data, BODY_SCHEMA, repo_root, path)
    profile = BodyProfile(data, path=path)
    if profile_id and profile.profile_id != profile_id:
        raise contracts_mod.ContractError(
            f"{path} declares profile_id {profile.profile_id!r} but "
            f"was loaded as {profile_id!r}", path)
    return profile


def load_all(repo_root) -> dict:
    """Every authored profile, by id. Missing ones stay missing."""
    directory = Path(repo_root) / BODY_DIR
    if not directory.is_dir():
        return {}
    out = {}
    for path in sorted(directory.glob("*.json")):
        profile = load_profile(repo_root, path=path)
        out[profile.profile_id] = profile
    return out


def release_profiles(repo_root, wanted, manifest=None) -> dict:
    """The profiles a RELEASE is certified against.

    Refuses two things outright rather than working around them:

      * a profile the contract names and nobody authored -- returned
        as `missing`, so the certificate refuses naming it instead of
        certifying against a shorter list than it asked for;
      * an OWNER-REFERENCE profile, unless the manifest declares a
        commission for that person. Gary's body may explain his
        headset report; it may not be what strangers have to fit.
    """
    available = load_all(repo_root)
    commission = ((manifest or {}).get("commission") or {}).get("for")
    chosen, missing, refused = {}, [], []
    for profile_id in wanted:
        profile = available.get(profile_id)
        if profile is None:
            missing.append(profile_id)
            continue
        if profile.owner_reference and not commission:
            refused.append({
                "profile": profile_id,
                "why": ("this profile is one named person's body. It "
                        "is usable for diagnosis and for explaining a "
                        "headset report, and it is not a release "
                        "requirement unless the manifest declares "
                        "`commission.for`.")})
            continue
        chosen[profile_id] = profile
    return {"profiles": chosen, "missing": missing,
            "refused_owner_reference": refused,
            "commission_for": commission}


def avatar_ratios(arms: dict) -> dict:
    """The avatar's own proportions, as ratios, from measured facts.

    Every value here is a ratio of the avatar's own measurements. The
    absolute millimetres are carried alongside so both sides are
    visible: a report that shows only ratios cannot be checked against
    a tape measure, and one that shows only millimetres cannot be
    compared to a body.
    """
    if not arms:
        return {}
    eye = arms.get("eye_height_m")
    chain = arms.get("chain_mm")

    # STATURE IS THE CROWN, NOT THE BOUNDING BOX. `c9_verify`'s
    # `skull_top_m` is the maximum Z of the body mesh, and on a feline
    # that is an EAR TIP: 158.9mm of ears above the crown, dividing
    # every stature ratio here. Measured on the frozen master, that
    # moved shoulder width from 0.29495 to 0.27028 -- across the 0.28
    # limit, from FAIL to PASS -- and it made eye-height-over-stature
    # read 0.84865 against a human 0.936 when the true figure is
    # 0.9261.
    #
    # `crown_m` is preferred; `skull_top_m` is the fallback for
    # evidence measured before the crown existed, and the fallback is
    # RECORDED rather than silent, because a ratio divided by an ear
    # that does not say so is the defect being fixed.
    skull = arms.get("crown_m") or arms.get("skull_top_m")
    stature_datum = ("crown" if arms.get("crown_m")
                     else ("mesh_top" if arms.get("skull_top_m")
                           else None))
    out = {}

    def ratio(top, bottom):
        if top is None or not bottom:
            return None
        return round(float(top) / float(bottom), 5)

    if eye:
        out["shoulder_to_wrist_over_eye_height"] = ratio(
            arms.get("shoulder_to_wrist_mm"), eye * 1000.0)
        out["shoulder_width_over_eye_height"] = ratio(
            arms.get("biacromial_mm"), eye * 1000.0)
    if skull:
        out["shoulder_width_over_stature"] = ratio(
            arms.get("biacromial_mm"), skull * 1000.0)
        out["arm_chain_over_stature"] = ratio(chain, skull * 1000.0)
        out["eye_height_over_stature"] = ratio(
            (eye * 1000.0) if eye else None, skull * 1000.0)
    if chain:
        out["upper_arm_over_chain"] = ratio(
            arms.get("upper_arm_mm"), chain)
        out["lower_arm_over_chain"] = ratio(
            arms.get("lower_arm_mm"), chain)
        out["hand_over_chain"] = ratio(arms.get("hand_mm"), chain)
    if arms.get("elbow_fraction") is not None:
        out["elbow_fraction"] = round(
            float(arms["elbow_fraction"]), 5)
    out["_absolute_mm"] = {
        key: arms.get(key) for key in
        ("biacromial_mm", "chain_mm", "upper_arm_mm", "lower_arm_mm",
         "hand_mm", "shoulder_to_wrist_mm")
        if arms.get(key) is not None}
    out["_eye_height_m"] = eye
    out["_stature_m"] = skull
    out["_stature_datum"] = stature_datum
    out["_stature_note"] = (
        "the CROWN, with ears and any other ornament excluded"
        if stature_datum == "crown" else
        "the MESH TOP -- no crown was measured, so this denominator "
        "may include ears, horns or a crest. Re-run the stage that "
        "produced these facts to get `crown_m`.")
    # Kept under its own name so the two are never confused again.
    out["_mesh_top_m"] = arms.get("skull_top_m")
    out["_normalisation"] = (
        "eye height, because VRChat scales a wearer from the "
        "VIEWPOINT rather than from skeleton height. Stature is "
        "carried for diagnosis and is never the denominator.")
    return out
