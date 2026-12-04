"""The staged release state machine, and the release certificate.

ANTI-DEADLOCK BY CONSTRUCTION, which is the whole design constraint.

Promoting a master OPENS a release round with an `intended_generation`.
Platforms then migrate to it ONE AT A TIME, because that is how a
recovery actually happens: build Windows, upload Windows, wear it,
attest it, and only then start on Android. During that window the two
platforms are legitimately at different generations.

So `PLATFORM_STALE` is a NORMAL state, not an error. It makes the
RELEASE incomplete -- which is true and worth saying -- and it must
never do either of the two things that would make staged recovery
impossible:

  * it must not invalidate the platform that just advanced;
  * it must not block the stale platform's own rebuild and upload.

A Windows package at generation N-1 beside an Android package at N is
`RELEASE_INCOMPLETE`, names Windows as the stale one, and still lets
Windows be published. That is the shape-of-the-bug test, and it is in
the suite.

WHAT `may_publish` IS ALLOWED TO REFUSE ON. Links 1-4 for THAT
platform, a red required motion gate, and a missing master Motion
Certificate. Not link 5, and not link 6: refusing to publish because
the server is stale would deadlock the recovery, and refusing because
nobody has worn the build yet would make an attestation a
precondition of the build it attests.

FAILS CLOSED. Absence of evidence is failure, not silence.
"""
from __future__ import annotations

from factory.avatar import ledger as ledger_mod
from factory.avatar import parity as parity_mod

# -- per-platform states ---------------------------------------------
SOURCE_READY = "SOURCE_READY"
PLATFORM_BUILT = "PLATFORM_BUILT"
PLATFORM_UPLOADED = "PLATFORM_UPLOADED"
PLATFORM_SERVER_CONFIRMED = "PLATFORM_SERVER_CONFIRMED"
PLATFORM_PHYSICALLY_VERIFIED = "PLATFORM_PHYSICALLY_VERIFIED"
PLATFORM_STALE = "PLATFORM_STALE"
PLATFORM_BLOCKED = "PLATFORM_BLOCKED"

#: The forward order. `PLATFORM_STALE` and `PLATFORM_BLOCKED` are not
#: on it: they are things that are true ABOUT a platform at some point
#: on the line, not further points along it.
PROGRESSION = (SOURCE_READY, PLATFORM_BUILT, PLATFORM_UPLOADED,
               PLATFORM_SERVER_CONFIRMED, PLATFORM_PHYSICALLY_VERIFIED)

# -- release states ---------------------------------------------------
RELEASE_INCOMPLETE = "RELEASE_INCOMPLETE"
RELEASE_CERTIFIED = "RELEASE_CERTIFIED"


def platform_state(chain: dict, ledger, advertised: str,
                   intended_generation=None,
                   motion=None) -> dict:
    """Where one advertised platform actually is.

    `motion` is that platform's Motion Certificate summary, or None.
    None is NOT a pass: a platform with no motion evidence is blocked,
    because the entire point of this layer is that a green
    Performance Rank never again stands in for measured articulation.
    """
    links = chain["links"]
    generation = chain.get("generation")
    intended = intended_generation or chain.get("intended_generation")

    reasons = []
    motion_red = []
    if motion is not None:
        motion_red = list(motion.get("required_failed") or []) + \
            list(motion.get("required_unmeasured") or [])

    # BLOCKED first: a broken local chain or a red motion gate is a
    # statement about the artefact, and it outranks how far along the
    # pipeline the artefact happens to have got.
    if not chain.get("local_chain_current"):
        reasons.append(
            "links 1-4 are not current: "
            + ", ".join(
                f"{name}={links[name]['status']}"
                for name in ("source", "fbx", "unity_import", "build")
                if links[name]["status"] not in parity_mod.SATISFIED))
    if motion_red:
        reasons.append(
            f"required motion gates are not green: "
            f"{sorted(motion_red)}")
    if motion is None:
        reasons.append(
            "no Motion Certificate for this platform; missing "
            "evidence is never a pass")

    state = _progress_state(chain, ledger, advertised)

    stale = bool(intended and generation and generation != intended)
    if stale:
        # STALE describes the SERVER, so it only applies once the
        # server has confirmed something. Before that the platform is
        # simply not there yet, which is a different sentence.
        if state in (PLATFORM_SERVER_CONFIRMED,
                     PLATFORM_PHYSICALLY_VERIFIED):
            state = PLATFORM_STALE
            reasons.append(
                f"the server holds generation {generation} and the "
                f"intended generation is {intended}")

    blocked = bool(reasons) and not stale
    if reasons and not stale:
        state = PLATFORM_BLOCKED

    return {
        "platform": advertised,
        "state": state,
        "generation": generation,
        "intended_generation": intended,
        "stale": stale,
        "blocked": blocked,
        "reasons": reasons,
        "links_not_current": chain.get("links_not_current"),
        "local_chain_current": chain.get("local_chain_current"),
        "chain_current": chain.get("chain_current"),
        "motion_required_failed": sorted(
            (motion or {}).get("required_failed") or []),
        "motion_required_unmeasured": sorted(
            (motion or {}).get("required_unmeasured") or []),
        "at_intended_generation": bool(
            intended and generation and generation == intended),
        # THE ANTI-DEADLOCK LINE. A stale platform is a platform that
        # needs republishing, so being stale must never be a reason to
        # refuse the republish.
        "may_publish": may_publish(chain, motion)["allowed"],
    }


def _progress_state(chain: dict, ledger, advertised: str) -> str:
    links = chain["links"]

    def ok(name):
        return links[name]["status"] in parity_mod.SATISFIED

    if ok("physical_qa"):
        return PLATFORM_PHYSICALLY_VERIFIED
    if ok("server"):
        return PLATFORM_SERVER_CONFIRMED
    if ledger.last("platform_uploaded", advertised):
        return PLATFORM_UPLOADED
    if ok("build"):
        return PLATFORM_BUILT
    return SOURCE_READY


def may_publish(chain: dict, motion=None) -> dict:
    """Whether THIS platform may be published, right now.

    Deliberately narrow. Links 5 and 6 are not consulted: a stale
    server package is the reason to publish, and an attestation
    cannot precede the build it attests.
    """
    links = chain["links"]
    refusals = []
    for name in ("source", "fbx", "unity_import", "build"):
        if links[name]["status"] not in parity_mod.SATISFIED:
            refusals.append({
                "link": name,
                "status": links[name]["status"],
                "why": links[name]["why"]})
    if motion is None:
        refusals.append({
            "link": "motion_certificate",
            "status": parity_mod.ABSENT,
            "why": "no Motion Certificate has been issued for this "
                   "artefact at this generation"})
    else:
        red = sorted(list(motion.get("required_failed") or [])
                     + list(motion.get("required_unmeasured") or []))
        if red:
            refusals.append({
                "link": "motion_certificate",
                "status": "RED",
                "why": f"required motion gates are not green: {red}"})
    return {"allowed": not refusals, "refusals": refusals}


def evaluate(repo_root, manifest: dict, ledger=None,
             motion_by_platform=None,
             master_motion=None,
             parity_by_platform=None) -> dict:
    """The whole release round: every advertised platform, one verdict.

    `motion_by_platform` maps an advertised platform to that
    DERIVATIVE'S Motion Certificate summary; `master_motion` is the
    master's. `parity_by_platform` maps a platform to its behavioural
    parity verdict against the master. All three may be absent, and
    absent is never a pass.
    """
    avatar_id = manifest["avatar"]["id"]
    ledger = ledger or ledger_mod.Ledger.load(repo_root, avatar_id)
    intended = ledger.intended_generation()
    motion_by_platform = motion_by_platform or {}
    parity_by_platform = parity_by_platform or {}

    chains = parity_mod.all_platforms(
        repo_root, manifest, ledger, intended)
    platforms = {}
    for advertised, chain in chains.items():
        state = platform_state(
            chain, ledger, advertised, intended,
            motion_by_platform.get(advertised))
        behaviour = parity_by_platform.get(advertised)
        state["behavioural_parity"] = behaviour
        state["behavioural_parity_ok"] = bool(
            behaviour and behaviour.get("parity_holds"))
        platforms[advertised] = state

    advertised_names = parity_mod.advertised_platforms(manifest)
    refusals = []
    if not advertised_names:
        refusals.append("the manifest advertises no platforms, so "
                        "there is nothing to certify")
    if not intended:
        refusals.append(
            "no release round is open: nothing has recorded a "
            "generation_opened row, so there is no intended "
            "generation to certify against")
    if master_motion is None:
        refusals.append(
            "the master holds no Motion Certificate")
    elif not master_motion.get("satisfied"):
        refusals.append(
            f"the master's Motion Certificate is not satisfied: "
            f"failed={sorted(master_motion.get('required_failed') or [])} "
            f"unmeasured="
            f"{sorted(master_motion.get('required_unmeasured') or [])}")

    stale = sorted(name for name, row in platforms.items()
                   if row["stale"])
    blocked = sorted(name for name, row in platforms.items()
                     if row["blocked"])
    not_verified = sorted(
        name for name, row in platforms.items()
        if row["state"] != PLATFORM_PHYSICALLY_VERIFIED)
    wrong_generation = sorted(
        name for name, row in platforms.items()
        if not row["at_intended_generation"])
    chain_gaps = {name: row["links_not_current"]
                  for name, row in platforms.items()
                  if row["links_not_current"]}
    no_derivative_motion = sorted(
        name for name in advertised_names
        if motion_by_platform.get(name) is None)
    derivative_motion_red = sorted(
        name for name, cert in motion_by_platform.items()
        if cert is not None and not cert.get("satisfied"))
    no_parity = sorted(name for name in advertised_names
                       if not platforms.get(name, {}).get(
                           "behavioural_parity_ok"))

    if stale:
        refusals.append(f"stale platform(s): {stale}")
    if blocked:
        refusals.append(f"blocked platform(s): {blocked}")
    if not_verified:
        refusals.append(
            f"not physically verified at the intended generation: "
            f"{not_verified}")
    if wrong_generation:
        refusals.append(
            f"not at the intended generation: {wrong_generation}")
    if chain_gaps:
        refusals.append(f"provenance links not current: {chain_gaps}")
    if no_derivative_motion:
        refusals.append(
            f"no derivative Motion Certificate: {no_derivative_motion}")
    if derivative_motion_red:
        refusals.append(
            f"derivative Motion Certificate not satisfied: "
            f"{derivative_motion_red}")
    if no_parity:
        refusals.append(
            f"behavioural motion parity against the master is not "
            f"established: {no_parity}")

    result = RELEASE_CERTIFIED if not refusals else RELEASE_INCOMPLETE
    return {
        "schema": "af-release-certificate/1",
        "avatar_id": avatar_id,
        "result": result,
        "intended_generation": intended,
        "advertised_platforms": advertised_names,
        "platforms": platforms,
        "stale_platforms": stale,
        "blocked_platforms": blocked,
        "refusals": refusals,
        "generations_in_order": ledger.generations(),
        "server_binding_note": (
            "Link 5 is bound by timestamp correlation against this "
            "factory's append-only ledger. VRChat exposes no bundle "
            "hash; this is the strongest available binding and it is "
            "NOT a content hash."),
        # Named so a reader cannot mistake the two.
        "recovery": {
            "may_publish": sorted(
                name for name, row in platforms.items()
                if row["may_publish"]),
            "may_not_publish": {
                name: may_publish(chains[name],
                                  motion_by_platform.get(name))
                ["refusals"]
                for name, row in platforms.items()
                if not row["may_publish"]},
            "why": ("A stale platform is a platform that needs "
                    "republishing, so staleness never appears here as "
                    "a refusal. Only that platform's own links 1-4 "
                    "and its motion gates can refuse it."),
        },
    }
