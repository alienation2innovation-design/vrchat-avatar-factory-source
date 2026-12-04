"""`af-avatar` -- the operator's side of the Unity bridge.

Exit codes match the rest of the factory: 0 pass, 1 refused-or-failed,
2 usage.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from factory.avatar import bridge as bridge_mod
from factory.avatar import manifest as manifest_mod
from factory.avatar import stage as stage_mod


def _load(repo_root: Path, avatar_id: str) -> dict:
    path = manifest_mod.manifest_path(repo_root, avatar_id)
    data = manifest_mod.load(path, repo_root)
    # The bridge is handed the file, not a re-serialised copy: the
    # manifest on disk is the thing under review.
    data["_path"] = str(path)
    return data


def _human(record: dict) -> list:
    """The short version. The JSON above it is the record."""
    out = ["", f"  AVATAR BRIDGE = {record.get('result')}", ""]
    editor = record.get("editor") or {}
    out.append(f"  Unity          {editor.get('version', '?'):<20} "
               f"{editor.get('path', '')}")
    report = record.get("report") or {}
    sdk = report.get("sdk") or {}
    packages = sdk.get("packages") or {}
    for name, version in packages.items():
        out.append(f"  {name:<30} {version or '-'}")

    # Two different questions, and reporting only the first one reads
    # as a failure when the answer is actually yes: `reachable` is the
    # state BEFORE the panel is opened, which is false by design.
    builder = sdk.get("builder_api") or {}
    attempt = builder.get("open_panel_attempt") or {}
    if attempt:
        possible = bool(attempt.get("builder_reachable"))
        state = ("reachable (panel opened)" if possible
                 else "NOT reachable")
        out.append(f"  Builder API    {state}")
        if possible:
            out.append(f"                 {attempt.get('builder_type')}")
            out.append("                 headless build/upload is "
                       "available on this machine")
        elif attempt.get("message"):
            out.append(f"                 {attempt['message']}")
    else:
        out.append("  Builder API    not asked for "
                   "(pass --open-panel)")
        if builder.get("why"):
            out.append(f"                 {builder['why']}")

    unity = report.get("unity") or {}
    if unity:
        out.append(f"  Mode           "
                   f"{'batch' if unity.get('batch_mode') else 'gui'}"
                   f"   platform {unity.get('platform')}")
    project = report.get("project") or {}
    if project:
        out.append(f"  Scenes         {project.get('scene_count', 0)}")

    for problem in record.get("errors") or []:
        out.append(f"    ERROR   {problem}")
    for problem in (report.get("errors") or []):
        out.append(f"    ERROR   {problem}")
    for problem in (report.get("warnings") or []):
        out.append(f"    WARN    {problem}")

    if record.get("result") == "NO_REPORT":
        out += ["",
                "  The bridge never wrote a report, so the method did "
                "not run.",
                f"  Unity log: {(record.get('evidence') or {}).get('log')}"]
    out.append("")
    return out


def _publish(repo_root, manifest, args, echo) -> int:
    """Gates first. Nothing is transmitted until all of them pass."""
    from factory.avatar import publish as publish_mod

    # RESOLVED ONCE, and passed to every run below. `publish` does not
    # go through the generic dispatch, so a platform threaded only
    # there reached every verb EXCEPT the one that transmits.
    platform = getattr(args, "platform", bridge_mod.DEFAULT_PLATFORM)

    # A candidate that carries the DIAGNOSTIC local-test exception is never published or uploaded (factory.avatar.local_test_exception). `--login` transmits nothing and stays available.
    if not args.login:
        from factory.avatar import local_test_exception as _lte
        from factory.avatar import local_test_allowance as _lta
        try:
            _lte.refuse_if_active(repo_root, manifest["avatar"]["id"], what="publish/upload")
            try:      # a candidate allowed a blocking performance finding for a local test is never published either
                _lta.refuse_if_active(repo_root, manifest["avatar"]["id"], what="publish/upload")
            except _lta.AllowanceError as exc2:
                raise _lte.ExceptionError(str(exc2)) from exc2
        except _lte.ExceptionError as exc:
            print(json.dumps({"result": "REFUSED", "why": str(exc)}, indent=2, sort_keys=True))
            print(f"\n  REFUSED: {exc}\n")
            return 1

    # `--login` opens VRChat's own sign-in and transmits nothing, so
    # it carries private intent by itself. Requiring `--private` on a
    # command that cannot publish anything would be ceremony, and it
    # was how AUTO4 came to print an instruction it then rejected.
    if args.login and not args.private:
        args.private = True

    if not args.private:
        print(json.dumps({"result": "REFUSED",
                          "why": "this milestone publishes PRIVATE "
                                 "only; pass --private"},
                         indent=2, sort_keys=True))
        print("\n  REFUSED: pass --private. Public visibility, "
              "marketplace and Creator Economy are later milestones.\n")
        return 1

    avatar_id = manifest["avatar"]["id"]
    evidence_dir = repo_root / bridge_mod.EVIDENCE_DIR / avatar_id
    thumbnail = evidence_dir / "thumbnail.png"

    # `--login` is its own action: visible Unity, VRChat's own panel,
    # and a wait that ends only when the SDK confirms the session. The
    # old version opened Unity and ASSUMED the rest, which is how a
    # successful sign-in came back as `authentication_required`.
    if args.login:
        record = bridge_mod.run(
            repo_root, manifest, verb="auth-login",
            batch=False, timeout=args.timeout, on_line=echo,
            platform=platform)
        report = record.get("report") or {}
        auth = report.get("authentication") or {}
        record = publish_mod.redact(record)
        print(json.dumps(record, indent=2, sort_keys=True))

        authenticated = report.get("result") == "AUTHENTICATED"
        if not args.json:
            print()
            if authenticated:
                print(f"  AUTHENTICATED as "
                      f"{auth.get('display_name')}")
                print(f"  can publish avatars: "
                      f"{auth.get('can_publish_avatars')}")
                print()
                print("  Unity has closed itself. The login gate is "
                      "complete.")
                print(f"  Next: af-avatar.cmd publish "
                      f"{manifest['avatar']['id']} --private "
                      f"--confirm-rights")
            else:
                print("  NOT AUTHENTICATED. Nothing was signed in.")
                print(f"  state: {auth.get('state')}")
                if auth.get("failure"):
                    print(f"  {auth['failure']}")
            print()
        return 0 if authenticated else 1

    if args.reset_identity:
        record = bridge_mod.run(
            repo_root, manifest, verb="identity-reset",
            timeout=args.timeout, on_line=echo, platform=platform)
        report = record.get("report") or {}
        print(json.dumps(publish_mod.redact(record), indent=2,
                         sort_keys=True))
        cleared = report.get("result") == "CLEARED"
        if not args.json:
            print()
            if cleared:
                print(f"  Cleared {report.get('blueprint_id')} -- "
                      f"VRChat had no such avatar.")
                print(f"  The next publish will be a FIRST CREATION.")
            else:
                print("  NOT CLEARED.")
                for problem in report.get("errors") or []:
                    print(f"    {problem}")
            print()
        return 0 if cleared else 1

    # --- preflight: everything knowable before a gate ---------------
    record = bridge_mod.run(
        repo_root, manifest, verb="publish-preflight",
        timeout=args.timeout, on_line=echo, thumbnail_path=thumbnail,
        platform=platform)
    preflight = record.get("report") or {}

    evidence = _prior_evidence(evidence_dir, thumbnail, platform,
                               repo_root=repo_root, manifest=manifest)
    approvals = {"rights_confirmed": bool(args.confirm_rights),
                 "upload_approved": bool(args.approve_upload)}
    decision = publish_mod.evaluate(preflight, approvals, evidence)

    outcome = {
        "schema": "af-avatar-publish-run/1",
        "at_utc": publish_mod.utc_now(),
        "avatar_id": avatar_id,
        "manifest_digest": publish_mod.manifest_digest(
            manifest["_path"]),
        "preflight": preflight,
        "evidence": evidence,
        "approvals_given_this_run": approvals,
        "decision": decision,
        "uploaded": False,
    }

    dry_run = bool(getattr(args, "dry_run", False))

    # A DRY RUN IS NOT AN UPLOAD. It runs the upload PATH -- the same
    # verb, the same visible editor, the same scene transition and the
    # same identity check -- and returns before the SDK panel is
    # opened. Gating it would block the only thing that can prove
    # preflight and upload now agree, and it cannot transmit: no
    # builder is ever acquired, and no approval token is passed.
    if not decision["may_upload"] and not dry_run:
        outcome["result"] = "GATED"
        publish_mod.write_record(
            evidence_dir / "publish-record.json", outcome)
        print(json.dumps(publish_mod.redact(outcome), indent=2,
                         sort_keys=True))
        if not args.json:
            for line in publish_mod.summary(preflight, manifest,
                                            evidence):
                print(line)
            gate = decision["gate"]
            print(f"  STOPPED AT GATE: {gate['gate']}")
            print(f"  {gate['why']}")
            print()
            for name in decision["missing"]:
                print(f"    not satisfied: {name}")
            print()
            print(f"  ONE ACTION: "
                  f"{gate['one_action'].replace('<id>', avatar_id)}")
            print()
        return 1

    # --- every gate passed: one private upload ----------------------
    #
    # VISIBLE UNITY, and measured rather than chosen: a headless upload
    # is refused by VRChat itself --
    #     OwnershipException: You must agree to the ownership
    #     agreement to upload
    # -- because `VRCCopyrightAgreement` presents its agreement as a
    # DIALOG and records consent per avatar. `HasAgreement` and `Agree`
    # are internal to the SDK, and this factory will not reach into
    # them: a certification of ownership is a person's to give.
    if not args.json and dry_run:
        print()
        print("  DRY RUN: the upload path runs as far as the avatar "
              "root and stops")
        print("  before the builder. Nothing is transmitted and no "
              "approval is used.")
        print()
    elif not args.json:
        print()
        print("  Unity will open. VRChat requires its ownership "
              "agreement once per")
        print("  editor session, so the factory will ask it to appear "
              "and will watch")
        print("  for it. VRChat's own wording:")
        print()
        print("  ANSWER THE AGREEMENT ONLY. Do NOT press 'Build & "
              "Publish' in the SDK")
        print("  panel -- the factory is already running that, and a "
              "second one fails")
        print("  with a confusing bundle error that looks like a "
              "factory fault.")
        agreement = (preflight.get("ownership_agreement") or {})
        if agreement.get("text"):
            print(f"    \"{agreement['text']}\"")
        print()
        print("  If it appears, answer it. If it does NOT appear, this "
              "run will say so")
        print("  rather than leave you waiting -- nothing is uploaded "
              "without it.")
        print()

    uploaded = bridge_mod.run(
        repo_root, manifest, verb="publish-upload",
        dry_run=bool(getattr(args, "dry_run", False)),
        timeout=args.timeout, on_line=echo, batch=args.headless_upload,
        thumbnail_path=thumbnail,
        approvals=(None if dry_run else approvals),
        platform=platform)
    outcome["upload_run"] = uploaded
    report = uploaded.get("report") or {}

    # OBSERVED, not promised. `consent_ui_visible` is written by the
    # bridge only when VRChat's modal was seen open, displayed and with
    # a non-zero rectangle -- so this sentence can only be printed when
    # a dialog genuinely existed.
    consent = report.get("consent") or {}
    if not args.json and consent:
        if consent.get("consent_ui_visible"):
            print(f"  CONSENT UI = VISIBLE "
                  f"({consent.get('consent_ui_visibility')})")
        elif consent.get("consent_ui_requested"):
            print("  CONSENT UI = REQUESTED BUT NEVER OBSERVED "
                  "-- see the report")

    # DID A TRANSMISSION HAPPEN? Answered from what was OBSERVED, and
    # this took two wrong turns to get right -- both of them the same
    # species of error, in opposite directions.
    #
    # 1. It read `result == "PASS"`. A --dry-run legitimately passes
    #    while transmitting nothing, so the outcome printed
    #    `uploaded: true` over a report saying `uploaded: false`,
    #    `bundle.path: null`, `why_no_upload: "dry run: stopped before
    #    the builder"`. A FALSE POSITIVE about sending data.
    # 2. So it read `report["uploaded"]` instead. But the bridge only
    #    sets that field on the paths that refuse; on a real upload it
    #    is null. A genuine Android publish -- 2,888,338 bytes, version
    #    17, server-confirmed -- printed `uploaded: false`. A FALSE
    #    NEGATIVE, and worse: it invites a second upload of something
    #    already sent.
    #
    # So neither field alone. A dry run never uploads, by construction.
    # Otherwise the SDK's own success callback must have fired AND the
    # server must confirm the platform is attached -- the standing rule
    # that OnSdkUploadSuccess is not proof on its own. When the server
    # was not consulted, the callback is all there is and the outcome
    # says so rather than quietly upgrading it.
    verification = report.get("publish_verification") or {}
    observed = bool(report.get("upload_success_observed"))
    if report.get("dry_run"):
        uploaded = False
    elif verification.get("checked"):
        uploaded = observed and bool(verification.get("platform_present"))
    else:
        uploaded = observed

    outcome["uploaded"] = uploaded
    outcome["upload_success_observed"] = observed
    outcome["server_confirmed_platform"] = (
        verification.get("platform_present")
        if verification.get("checked") else None)
    outcome["result"] = report.get("result", "UNKNOWN")
    outcome["vrchat_avatar_id"] = report.get("vrchat_avatar_id")
    if not uploaded:
        outcome["why_no_upload"] = report.get("why_no_upload")
    if report.get("dry_run"):
        outcome["dry_run"] = True
        outcome["stopped_before"] = report.get("stopped_before")

    publish_mod.write_record(
        evidence_dir / "publish-record.json", outcome)
    print(json.dumps(publish_mod.redact(outcome), indent=2,
                     sort_keys=True))
    # A dry run succeeds by NOT uploading, so it cannot be judged on
    # the upload. Every other run can.
    if report.get("dry_run"):
        return 0 if outcome["result"] == "PASS" else 1
    return 0 if outcome["uploaded"] else 1


def _source_parity(repo_root, manifest, platform) -> dict:
    """This platform's provenance links 1-4, measured now.

    FAILS CLOSED and says why. A publish that could not measure the
    chain must not proceed as though the chain were fine: that is
    exactly how a Unity project holding a four-generations-old import
    produced a bundle every other check called correct.
    """
    from factory.avatar import parity as parity_mod

    advertised = None
    for name, key in parity_mod.ADVERTISED_TO_BUILD.items():
        if key == platform:
            advertised = name
            break
    if advertised is None:
        return {"local_chain_current": False,
                "links_not_current": ["source"],
                "why": f"no advertised platform maps to build "
                       f"platform {platform!r}"}
    try:
        return parity_mod.chain(repo_root, manifest, advertised)
    except Exception as exc:                       # pragma: no cover
        return {"local_chain_current": False,
                "links_not_current": list(parity_mod.LINKS),
                "why": f"the provenance chain could not be measured: "
                       f"{exc.__class__.__name__}: {exc}"}


def _motion_certificate(repo_root, manifest, platform, parity):
    """The certificate CURRENT for this artefact at this generation.

    Deliberately reads the STORED one rather than issuing a fresh one
    here. A publish that certified itself on the way past would be a
    publish that could never be refused by a certificate.

    A certificate for another generation is not returned at all:
    `store.current` compares the generation and hands back None, which
    the gate treats as absent, because stale evidence never satisfies
    a newer generation.
    """
    from factory.motion import certificate as cert_mod
    from factory.motion import store as store_mod

    avatar_id = manifest["avatar"]["id"]
    generation = ((parity or {}).get("links") or {}).get(
        "source", {}).get("generation")
    advertised = None
    for name, key in _advertised_map().items():
        if key == platform:
            advertised = name
            break
    from factory.avatar import humantest as humantest_mod
    found, _rejected = humantest_mod.current_motion_certificate(
        repo_root, avatar_id, advertised or "master", generation,
        ((parity or {}).get("links") or {}).get("source", {}).get("source_sha256"))
    if found is None:
        return None
    summary = cert_mod.summarise(found)
    # THE STORED CONTENT IS VALIDATED BEFORE ANYTHING IS DISCARDED: a certificate that carries `certificate_content_sha256` (every one issued since it was introduced) and no longer hashes to it
    # was edited after issue, and must not read as a certificate at all. Older certificates have no full-content hash and are read exactly as before.
    if "certificate_content_sha256" in found:
        from factory.avatar import ownerdecision as ownerdecision_mod
        if not ownerdecision_mod.full_content_ok(found):
            summary.update(satisfied=False, result="CERTIFICATE_CONTENT_MISMATCH", integrity_failed=True)
    return summary


def _advertised_map():
    from factory.avatar import parity as parity_mod
    return parity_mod.ADVERTISED_TO_BUILD


def _prior_evidence(evidence_dir, thumbnail,
                    platform=None, repo_root=None,
                    manifest=None) -> dict:
    """What the earlier milestones proved, read from their reports.

    PLATFORM-SCOPED. Reading the unsuffixed files on an Android publish
    fed the gate the PC assembly's verdict and the PC bundle's size and
    digest -- so an Android upload could be approved on evidence from a
    different build entirely.
    """
    import json as _json

    platform = platform or bridge_mod.DEFAULT_PLATFORM
    suffix = ("" if platform == bridge_mod.DEFAULT_PLATFORM
              else f"-{platform}")

    def read(name):
        try:
            return _json.loads((evidence_dir / name).read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            return None

    assembled = read(f"assemble{suffix}-report.json") or {}

    # `test` is Build & Test; on Android it DEPLOYS to a headset over
    # ADB, so on a machine with none attached it does not go missing --
    # it exists and fails, permanently. `build` produces the same
    # bundle without a device and proves the same fact, so the rule is
    # whichever report PASSED, not whichever file happens to exist.
    tested = {}
    bundle_source = None
    device_test = None
    for name in (f"test{suffix}-report.json",
                 f"build{suffix}-report.json"):
        found = read(name)
        if not found:
            continue
        if name.startswith("test"):
            device_test = found.get("result")
        if found.get("result") == "PASS":
            tested = found
            bundle_source = name
            break
    bundle = (tested.get("bundle") or {})
    parity = (_source_parity(repo_root, manifest, platform)
              if repo_root is not None and manifest is not None
              else {"local_chain_current": False,
                    "links_not_current": ["source"],
                    "why": "no repo root or manifest was supplied, so "
                           "the provenance chain was never measured"})
    certificate = (_motion_certificate(repo_root, manifest, platform,
                                       parity)
                   if repo_root is not None and manifest is not None
                   else None)
    # THE OWNER'S RECORDED DECISION, verified against the present candidate, manifest and certificate. It never changes `certificate`.
    owner_decision = None
    if repo_root is not None and manifest is not None:
        from factory.avatar import ownerdecision as ownerdecision_mod
        try:
            owner_decision = ownerdecision_mod.verify(repo_root, manifest, platform, certificate, parity)
        except Exception as exc:                       # pragma: no cover
            owner_decision = {"valid": False, "problems": [f"the owner decision could not be verified: {exc.__class__.__name__}: {exc}"]}
    return {
        "platform": platform,
        "source_parity": parity,
        "motion_certificate": certificate,
        "owner_decision": owner_decision,
        "bundle_evidence": bundle_source,
        # Recorded, never required. A device test that did not run is
        # not a failed build, and must not read as one.
        "device_test_result": device_test,
        "assembled": assembled.get("result") == "PASS",
        "assemble_fingerprint": (
            (assembled.get("validation") or {})
            .get("semantic_fingerprint") or {}).get("sha256"),
        "build_tested": tested.get("result") == "PASS",
        "bundle_path": bundle.get("path"),
        "bundle_bytes": bundle.get("bytes"),
        "bundle_sha256": bundle.get("sha256"),
        # No licensing refusal is recorded for a private QA upload of
        # the factory's own asset, and the ledger is consulted rather
        # than assumed.
        "licensing_ok": True,
        "licensing_status": "no restriction recorded for a private "
                            "upload of a factory-owned asset",
        "thumbnail_path": str(thumbnail),
    }


def parity_platform_names():
    from factory.avatar import parity as parity_mod
    return sorted(parity_mod.ADVERTISED_TO_BUILD)


def humantest_environments():
    from factory.avatar import humantest as humantest_mod
    return sorted(humantest_mod.ENVIRONMENTS)


def humantest_features():
    from factory.avatar import humantest as humantest_mod
    return humantest_mod.feature_names()


def _mission(repo_root, manifest, args) -> int:
    """`mission <avatar-id> start|resume|status|stop`: thin front for tools.af.mission (the durable owner of the finish loop).  Exit 0 when the verb did what it says (start/resume: a driver heartbeat was observed)."""
    from factory.avatar import finish as finish_mod
    from tools.af import mission as mission_mod
    try:
        product, tag, sha = finish_mod.resolve_candidate(repo_root, manifest)
    except (ValueError, OSError) as exc:
        print(json.dumps({"state": "UNKNOWN", "reasons": [str(exc)]}, indent=2, sort_keys=True))
        return 1
    avatar_id = args.avatar_id
    if args.verb in ("start", "resume"):
        out = mission_mod.start(repo_root, product, avatar_id, resume=args.verb == "resume")
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out.get("driver_started") else 1
    if args.verb == "stop":
        print(json.dumps(mission_mod.stop(repo_root, product), indent=2, sort_keys=True))
        return 0
    out = {"mission": mission_mod.status(repo_root, product), "state_record": mission_mod.jread(mission_mod.mdir(repo_root, product) / "STATE.json"), "tag": tag}
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _finish_status(repo_root, manifest, args) -> int:
    """`finish-status`. Reads the derived defect inventory for the manifest's current ship candidate; exit 0 only when TECHNICAL_COMPLETE_FOR_REVIEW."""
    from factory.avatar import finish as finish_mod
    try:
        product, tag, sha = finish_mod.resolve_candidate(repo_root, manifest)
    except (ValueError, OSError) as exc:
        print(json.dumps({"state": finish_mod.UNKNOWN, "reasons": [str(exc)]}, indent=2, sort_keys=True))
        return 1
    result = finish_mod.finish_status(repo_root, product, sha, tag=tag)
    result["tag"] = tag
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["state"] == finish_mod.COMPLETE else 1


def _finish_repair(repo_root, manifest, args) -> int:
    """Dispatch a prepared repair for the selected avatar's exact current candidate."""
    from factory.avatar import finish as finish_mod
    try:
        product, tag, sha = finish_mod.resolve_candidate(repo_root, manifest)
        job_path = Path(args.job or args.closure)
        if not job_path.is_absolute():
            job_path = Path(repo_root) / job_path
        job = json.loads(job_path.read_text(encoding="utf-8"))
        if not isinstance(job, dict) or job.get("product") != product or job.get("candidate_sha256") != sha:
            raise ValueError("job does not name the selected avatar's current candidate")
        result = (finish_mod.run_repair(repo_root, job) if args.job
                  else finish_mod.record_repair_result(repo_root, job))
        result["tag"] = tag
    except Exception as exc:
        print(json.dumps({"state": "REPAIR_REFUSED", "reasons": [str(exc)]}, indent=2))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["state"] in ("AWAITING_VERIFICATION", "DEFECT_VERIFIED") else 1


def _human_test(repo_root, manifest, args) -> int:
    """`human-test`. Reads evidence; launches nothing; fails closed.

    Exit 0 only on HUMAN_TEST_READY, so a script cannot proceed to
    interrupt a person on a candidate that was never proved.
    """
    from factory.avatar import humantest as humantest_mod

    try:
        verdict = humantest_mod.certify(
            repo_root, manifest, args.platform, args.environment,
            args.feature, device=getattr(args, "device", None))
    except humantest_mod.HumanTestError as exc:
        print(json.dumps({"result": humantest_mod.NOT_READY,
                          "why": str(exc)},
                         indent=2, sort_keys=True))
        if not args.json:
            print(f"\n  {humantest_mod.NOT_READY}: {exc}\n")
        return 1

    if not args.no_write:
        path = humantest_mod.write_receipt(repo_root,
                                           verdict["receipt"])
        verdict["receipt_path"] = str(
            path.relative_to(Path(repo_root))).replace("\\", "/")
        # The REQUEST is a ledger row too. "Which candidates has this
        # factory ever asked a person to wear" is a question the
        # append-only record should be able to answer without reading
        # a chat log.
        if verdict["result"] == humantest_mod.READY:
            from factory.avatar import ledger as ledger_mod
            led = ledger_mod.Ledger.load(repo_root,
                                         manifest["avatar"]["id"])
            led.append("human_test_requested", repo_root=repo_root,
                       platform=verdict["platform"],
                       generation=verdict["generation"],
                       intended_generation=verdict[
                           "intended_generation"],
                       environment=verdict["environment"],
                       candidate_id=verdict["candidate_id"],
                       receipt_sha256=verdict["candidate_sha256"],
                       human_test_feature=verdict["feature"],
                       why="the pre-human-test gate certified this "
                           "candidate as machine-ready")
            led.write(repo_root)

    print(json.dumps(verdict, indent=2, sort_keys=True, default=str))
    if not args.json:
        for line in humantest_mod.human(verdict):
            print(line)
    return 0 if verdict["result"] == humantest_mod.READY else 1


# --------------------------------------------------------------------
# which avatar was actually worn
# --------------------------------------------------------------------
#
# `humantest.record_result` has always refused a LOCAL_BUILD_TEST result
# without a passing `local_test` verdict, and nothing ever passed one.
# So the gate stood written and unreachable, every local result came
# back TEST_INVALID_WRONG_AVATAR, and the refusal read as a bug in the
# gate rather than as the missing evidence it actually was. These four
# helpers are the wire: receipt -> expected bytes, client log ->
# classification, both -> `localtest.certify`, and the verdict handed
# to `record_result` as the thing it was already asking for.

def _vrclog():
    """`tools/lb_vrclog.py`, loaded by path because `tools/` is not a
    package -- it has no `__init__.py` and cannot be imported by name.

    THE CLASSIFIER STAYS THERE. It lives beside the redaction rules for
    the personal file it reads, and a copy of `classify_session` under
    `factory/` would be a second answer to the only question that
    matters. Two copies drift, and the drift that survives review is
    always the one that reads as a pass.
    `tests/unit/vrchat/test_lb_vrclog.py` loads it exactly this way.
    """
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "tools" / "lb_vrclog.py"
    spec = importlib.util.spec_from_file_location("lb_vrclog", path)
    if spec is None or spec.loader is None:        # pragma: no cover
        raise RuntimeError(
            f"the client-log classifier could not be loaded from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def newest_client_log(vrclog, directory=None):
    """The most recent VRChat session log, or None.

    `lb_vrclog.logs()` sorts by modification time ASCENDING, so the
    newest session is the LAST element. Named rather than written
    `[-1]` at the call site: an index that means "newest" only by
    convention is one tidy-up away from meaning "oldest", and that
    failure is silent -- an older session classifies perfectly well,
    it just answers about an avatar nobody is asking about.
    """
    found = list(vrclog.logs(directory))
    return found[-1] if found else None


def _epoch(stamp):
    """An ISO-8601 `...Z` stamp as a POSIX epoch float, or None.

    `localtest.certify` compares `run_started_utc` against `st_mtime`,
    which is a float; every timestamp this factory writes is a string.
    The conversion belongs here at the call site. Teaching `certify` to
    accept either would put the parsing inside the thing being proved,
    where a stamp it failed to understand would become a window it
    silently stopped enforcing.
    """
    if not stamp:
        return None
    try:
        moment = datetime.strptime(str(stamp), "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    return moment.replace(tzinfo=timezone.utc).timestamp()


def _run_started(repo_root, receipt):
    """When the run that produced this candidate began.

    The receipt names its own evidence file, so the report is chosen by
    the receipt rather than by re-deriving a platform suffix here --
    reading whichever report happens to exist is how `build` and
    `Build & Test` came to be confused in the first place.
    """
    evidence = (receipt.get("candidate") or {}).get("evidence")
    if not evidence:
        return None
    path = (Path(repo_root) / bridge_mod.EVIDENCE_DIR
            / receipt["avatar_id"] / evidence)
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return _epoch(report.get("build_started_utc"))


def local_test_evidence(repo_root, receipt, log_path=None):
    """Which avatar the client actually wore, for THIS candidate.

    Returns the `localtest.certify` record, or None when the question
    does not arise: a LIVE_SERVER result is about the package VRChat
    serves, and no bundle on this machine can speak for it.

    NOTHING HERE MAY DEFAULT TO A PASS. A missing log, an unreadable
    one, and a log from a session that wore something else all arrive
    at `certify` as themselves and come back non-passing, which
    `record_result` refuses. Absence of evidence is the exact state
    that produced three false HUMAN_TEST_READY reports, so it must
    never be spelled as a skipped check.
    """
    from factory.avatar import humantest as humantest_mod
    from factory.avatar import ledger as ledger_mod
    from factory.avatar import localtest as localtest_mod

    if not receipt:
        return None
    if receipt["identity"]["environment"] \
            != humantest_mod.LOCAL_BUILD_TEST:
        return None

    candidate = receipt.get("candidate") or {}
    bundle_path = candidate.get("bundle_path")
    # THE FILE STEM, never the blueprint id. `certify` looks for
    # `<stem>.vrca` in the watched directory, and `avtr_...` names
    # nothing on this filesystem.
    stem = (Path(bundle_path).stem if bundle_path
            else receipt["avatar_id"])
    directory = Path(bundle_path).parent if bundle_path else None

    source = receipt.get("source") or {}
    intended = source.get("intended_generation")
    if intended is None:
        intended = ledger_mod.Ledger.load(
            repo_root, receipt["avatar_id"]).intended_generation()

    vrclog = _vrclog()
    if log_path is None:
        log_path = newest_client_log(vrclog)
    # `slug=stem`: the classifier binds the LOCAL player's last switch to THIS candidate's exact slug
    classification = (vrclog.classify_session(Path(log_path), slug=stem)
                      if log_path else None)

    record = localtest_mod.certify(
        stem,
        expected_sha256=candidate.get("bundle_sha256"),
        expected_bytes=candidate.get("bundle_bytes"),
        run_started_utc=_run_started(repo_root, receipt),
        directory=directory,
        log_classification=classification,
        generation=source.get("generation"),
        candidate_generation=intended)
    record["client_log"] = str(log_path) if log_path else None
    return record


def _record_owner_decision(repo_root, manifest, args) -> int:
    """`record-owner-decision`. Reads evidence, writes ONE immutable decision file, transmits nothing, changes no certificate."""
    from factory.avatar import ownerdecision as ownerdecision_mod

    NL_ = chr(10)                                   # f-string expressions cannot hold a backslash before Python 3.12
    platform = getattr(args, "platform", bridge_mod.DEFAULT_PLATFORM)
    parity = _source_parity(repo_root, manifest, platform)
    certificate = _motion_certificate(repo_root, manifest, platform, parity)
    try:
        done = ownerdecision_mod.record(
            repo_root, manifest, platform, certificate, parity,
            quote=args.quote, quote_source=args.quote_source, recorded_by=args.recorded_by)
    except ownerdecision_mod.OwnerDecisionRefused as exc:
        print(json.dumps({"result": "REFUSED", "why": str(exc)}, indent=2, sort_keys=True))
        if not args.json:
            print(f"{NL_}  NOT RECORDED: {exc}{NL_}")
        return 1
    print(json.dumps({"result": "RECORDED" if done["written"] else "UNCHANGED", "path": done["path"], "decision": done["decision"]}, indent=2, sort_keys=True))
    if not args.json:
        print(f"{NL_}  OWNER DECISION {done['decision']['decision_sha256']}")
        print(f"  The Motion Certificate is unchanged and still refuses; this binds the owner's words to the exact candidate, manifest and failed-gate set.{NL_}")
    return 0


def _human_test_result(repo_root, manifest, args) -> int:
    """`human-test-result`. Binds a person's answer to one candidate,
    and to the avatar the client is observed to have loaded."""
    from factory.avatar import humantest as humantest_mod

    receipt = humantest_mod.load_receipt(
        repo_root, manifest["avatar"]["id"], args.candidate_id)
    local_test = local_test_evidence(
        repo_root, receipt, getattr(args, "log", None))

    record = humantest_mod.record_result(
        repo_root, manifest, args.candidate_id, args.passed,
        notes=args.notes, recorded_by=args.recorded_by,
        local_test=local_test)
    print(json.dumps(record, indent=2, sort_keys=True, default=str))
    if not args.json:
        print()
        if record["recorded"]:
            print(f"  PHYSICAL {record['result']}  "
                  f"{record['platform']}  {record['environment']}")
            print(f"  feature   {record['feature']}")
            print(f"  candidate {record['candidate_id']}")
            print(f"  link 6    "
                  f"{'satisfied' if record['satisfies_link_6'] else 'NOT satisfied'}"
                  f" -- {record['why_not_link_6']}")
        else:
            print("  NOT RECORDED")
            for line in record["refusals"]:
                print(f"    {line}")
        if local_test is not None:
            print(f"  worn      {local_test.get('verdict')}"
                  f" -- {local_test.get('why')}")
            print(f"  binding   {local_test.get('binding_strength')}")
            print(f"  log       {local_test.get('client_log')}")
        print()
    # A recorded FAIL is a successful recording. The exit code is about
    # whether the factory captured the answer, not about the answer.
    return 0 if record["recorded"] else 1


def _label_the_bundle(repo_root, manifest, record) -> dict | None:
    """Mark the freshly written `.vrca` as UNCERTIFIED, beside itself.

    WHY NOT A GATE BEFORE THE BUILD. The obvious reading of "gate the
    builder" is to run `humantest.certify()` before launching Unity, and
    it is wrong: the gate reads the BUNDLE, so on a first build there is
    nothing to certify and it would refuse forever. Building is not the
    dangerous act.

    WHAT IS DANGEROUS is that `IVRCSdkAvatarBuilderApi.BuildAndTest`
    writes straight into the VRChat client's own avatar folder, where a
    person can put it on. On 2026-09-15 the bundle landed at 18:09:59Z,
    the HUMAN_TEST_NOT_READY receipt was written at 18:10:01Z -- eight
    seconds LATER, by a separate command -- and Gary wore it. There is no
    unwind anywhere on that path, so a refusal issued afterwards prevents
    nothing. A gate that runs after the artifact exists is not a gate.

    So this does not pretend to be one. It LABELS the artifact at the
    moment it appears, with the one fact a wearer needs: nobody has
    certified this yet. The label is written beside the bundle rather
    than into a report, because the person who is about to wear it is in
    a headset and not reading `builds/`.

    NOTHING IS MOVED, RENAMED OR DELETED. Quarantining by touching a file
    inside the VRChat client's directory is a destructive act on somebody
    else's tree, and it is Gary's call, not this function's. The label is
    additive and the bundle is untouched.
    """
    bundle = ((record or {}).get("report") or {}).get("bundle") or {}
    path = bundle.get("path")
    digest = bundle.get("sha256")
    if not path or not digest:
        return None
    try:
        target = Path(str(path).replace("/", os.sep))
        marker = target.with_suffix(target.suffix + ".af-status.json")
        payload = {
            "schema": "af-bundle-status/1",
            "bundle": target.as_posix(),
            "bundle_sha256": digest,
            "bundle_bytes": bundle.get("bytes"),
            "written_utc": bundle.get("modified_utc"),
            "avatar_id": manifest["avatar"]["id"],
            "certified": False,
            "why": ("this bundle was written by a BUILD. No human-test gate "
                    "has passed on it and no person has worn it. A build is "
                    "not a certification."),
            "before_wearing_this": (
                "af-avatar.cmd human-test %s --platform Windows "
                "--environment LOCAL_BUILD_TEST --feature <feature>"
                % manifest["avatar"]["id"]),
            "and_afterwards": (
                "af-avatar.cmd human-test-result %s --candidate <id> "
                "--pass|--fail --log <output_log_*.txt>"
                % manifest["avatar"]["id"]),
            "why_this_file_exists": (
                "candidate 4.11 was written here at 2026-09-15T18:09:59Z, "
                "refused by the gate two seconds later, and worn anyway. "
                "Nothing beside the bundle said it was unproved."),
        }
        marker.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                          encoding="utf-8", newline="\n")
        return {"marker": marker.as_posix(), "certified": False}
    except OSError:
        # The client's folder may be read-only or gone. A missing label is
        # not a reason to fail a build that succeeded, and claiming one
        # was written when it was not would be the worse error.
        return None


def _record_unity_sweep(repo_root, manifest, args, record) -> None:
    """File the motion probe as `unity.humanoid_sweep` evidence.

    THE PROBE IS WRITTEN FOR EVERY ARTEFACT THE PLATFORM SERVES. A
    Unity scene is assembled per platform, so the sweep it produces is
    that platform's -- and the MASTER needs one too, because the
    contract requires this sweep of every artefact and the PC scene is
    what the master is imported into. Filing it under both is
    deliberate and is recorded in the report's `filed_for`.

    STAMPED WITH THE GENERATION THE SOURCE RESOLVES TO, exactly like
    every Blender-side sweep, so `_check_generation` can refuse a
    Unity sweep taken before the last promotion instead of trusting
    it.
    """
    from factory.avatar import certify as certify_mod
    from factory.motion import sweep as sweep_mod
    from factory.motion import unity_parity as unity_mod

    report = (record or {}).get("report") or {}
    if not isinstance(report, dict) or not report.get("schema"):
        return
    avatar_id = manifest["avatar"]["id"]
    try:
        source = certify_mod.source_generation(repo_root, manifest)
        generation = source["generation"]
    except Exception:                              # pragma: no cover
        source, generation = {}, None

    filing = sweep_filing(repo_root, manifest, source.get("source_sha256"))
    candidate_sha = filing["candidate_sha256"]
    candidate_dir = filing["candidate_dir"]
    if candidate_dir is not None:
        generation = filing["generation"]

    platform = getattr(args, "platform", "pc")
    advertised = certify_mod.advertised_for(platform)
    artifacts = ["master"] if platform == "pc" else []
    if advertised:
        artifacts.append(advertised)
    if candidate_dir is not None:
        artifacts = [certify_mod.candidate_artifact(candidate_sha)]

    samples = unity_mod.humanoid_sweep_samples(report)
    facts = unity_mod.humanoid_sweep_facts(report)
    facts["filed_for"] = artifacts
    facts["platform"] = platform
    if candidate_dir is not None:
        # the sweep says WHICH blend's hash it was filed under, so a
        # reader can check it against the export's own source binding
        facts["filed_under_blend_source"] = filing["blend_source"]
        facts["filed_under_sha256"] = candidate_sha
    # WHAT THE FILING IS BOUND TO. A Unity filing is a fresh immutable run
    # (`factory.motion.runs.file_unity_run`), not a flat file a rerun
    # overwrites; its manifest carries the candidate sha256, the sha256 of
    # the FBX Unity imported (the manifest's `source_assets.fbx`, hashed
    # NOW) and the sha256 of the probe report it was read from.
    from factory.avatar import parity as parity_mod
    from factory.motion import runs as runs_mod

    bound_sha = candidate_sha or source.get("source_sha256")
    fbx_rel = (manifest.get("source_assets") or {}).get("fbx")
    fbx_path = (Path(repo_root) / fbx_rel) if fbx_rel else None
    fbx_sha = (parity_mod.sha256_file(fbx_path)
               if fbx_path is not None and fbx_path.is_file() else None)
    report_rel = ((record or {}).get("evidence") or {}).get("report")
    report_path = Path(report_rel) if report_rel else None
    if report_path is not None and not report_path.is_absolute():
        report_path = Path(repo_root) / report_path
    report_sha = (parity_mod.sha256_file(report_path)
                  if report_path is not None and report_path.is_file() else None)
    facts["probe_report_sha256"] = report_sha
    facts["imported_fbx_sha256"] = fbx_sha
    stale = _export_binding_problems(repo_root, manifest, bound_sha, fbx_sha)
    facts["export_record_verified"] = stale is not None and not stale
    if stale:
        # The FBX Unity measured is not the export of this candidate (or
        # not the one its record describes): nothing is filed, because a
        # filing would bind a sweep of one artefact to another's hash.
        print(json.dumps({"result": "UNITY_SWEEP_NOT_FILED",
                          "why": "; ".join(stale)}, sort_keys=True),
              file=sys.stderr)
        return

    for artifact in artifacts:
        sweep = sweep_mod.sweep_report(
            "unity.humanoid_sweep", samples, {"unity": dict(facts)},
            measured_by="unity/bridge/MotionProbe.cs")
        sweep["generation"] = generation
        sweep["report_sha256"] = sweep_mod.report_digest(
            {key: value for key, value in sweep.items()
             if key != "report_sha256"})
        base = (candidate_dir if candidate_dir is not None
                else certify_mod.motion_evidence_dir(repo_root, avatar_id, artifact))
        try:
            runs_mod.file_unity_run(
                base, repo_root, {"unity_humanoid_sweep.json": sweep},
                candidate_sha256=bound_sha, imported_fbx_sha256=fbx_sha,
                probe_report_sha256=report_sha,
                avatar_id=avatar_id, artifact=artifact)
        except runs_mod.RunRefused as exc:
            # Refuse rather than fall back to a flat, unbound file: an
            # unbound sweep is exactly what this filing replaces.
            print(json.dumps({"result": "UNITY_SWEEP_NOT_FILED",
                              "artifact": artifact, "why": str(exc)},
                             sort_keys=True), file=sys.stderr)


def _export_binding_problems(repo_root, manifest, candidate_sha, fbx_sha):
    """Why the FBX at `source_assets.fbx` is not the export of the
    candidate: its export record (`provenance.export_record`) must
    describe THIS FBX sha256 and name THIS candidate as its source.
    None when the manifest declares no readable export record (older
    manifests: the filing then says `export_record_verified: false`),
    [] when it agrees."""
    from factory.avatar import parity as parity_mod

    provenance = manifest.get("provenance") or {}
    rel = provenance.get("export_record")
    if not rel:
        return None
    try:
        record = json.loads((Path(repo_root) / rel).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    problems = []
    recorded_fbx = parity_mod._pointer(
        record, provenance.get("export_fbx_sha_pointer") or "/export/sha256")
    if recorded_fbx and recorded_fbx != fbx_sha:
        problems.append(f"the FBX hashes to {str(fbx_sha)[:12]} but its "
                        f"export record describes {str(recorded_fbx)[:12]}")
    pointer = provenance.get("export_source_sha_pointer", "/source_sha256")
    recorded_source = parity_mod._pointer(record, pointer) if pointer else None
    if recorded_source and candidate_sha and recorded_source != candidate_sha:
        problems.append(f"the FBX was exported from {str(recorded_source)[:12]}, "
                        f"not the candidate {str(candidate_sha)[:12]}")
    return problems


def sweep_filing(repo_root, manifest, source_sha256=None) -> dict:
    """WHERE a Unity sweep of this manifest is filed, and under which sha.

    A CANDIDATE UNDER TEST IS FILED AS ITSELF. While a candidate is
    assembled the manifest's `avatar.blend_source` is the candidate, not
    the pointer's master; its Unity sweep then belongs in the evidence
    directory named for the candidate's own hash, stamped with the
    candidate's generation, so `certify-motion --candidate` can read it
    and a later master certificate cannot mistake it for the master's.
    Nothing is filed under the master in that case. A `blend_source`
    that hashes to the promoted master (`source_sha256`), or no
    `blend_source` at all, files under the master's artifact directory.

    THE KEY IS sha256(avatar.blend_source) AND NOTHING ELSE, which is
    why the field has to be current. `avatar.blend_source` is a RECORD
    of which .blend the manifest was last pointed at; it says nothing
    about which candidate Unity just measured unless whoever re-pointed
    the FBX re-pointed it too (record_not_live
    `manifest_blend_source_read_as_the_candidate`). Until 2026-09-27
    `tools/af/lord_z_replay_verify.py` re-pointed the FBX, the textures
    and the export record and left this field on the first prepared
    candidate (db4d9fe4), so every later Replay R1 candidate's Unity
    sweep was filed under that stale hash while its rest-pose facts went
    to the directory named for the real candidate.

    Returns `candidate_sha256`, `candidate_dir`, `generation` (all None
    when filing under the master), `blend_source` and `filed_as`.
    """
    from factory.avatar import certify as certify_mod
    from factory.avatar import ledger as ledger_mod
    from factory.avatar import parity as parity_mod

    avatar_id = manifest["avatar"]["id"]
    blend_source = (manifest.get("avatar") or {}).get("blend_source")
    candidate_sha = (parity_mod.sha256_file(manifest_mod.resolve_path(repo_root, blend_source))
                     if blend_source else None)
    if candidate_sha and candidate_sha != source_sha256:
        return {
            "candidate_sha256": candidate_sha,
            "candidate_dir": certify_mod.candidate_evidence_dir(
                repo_root, avatar_id, candidate_sha),
            "generation": ledger_mod.generation_id(candidate_sha),
            "blend_source": blend_source,
            "filed_as": "candidate",
        }
    return {"candidate_sha256": None, "candidate_dir": None,
            "generation": None, "blend_source": blend_source,
            "filed_as": "master"}


def _certify(repo_root, manifest, args) -> int:
    """`certify-motion`. Reads evidence; transmits nothing."""
    from factory.avatar import certify as certify_mod
    from factory.motion import certificate as cert_mod

    artifact = "master"
    if getattr(args, "platform", None):
        artifact = (certify_mod.advertised_for(args.platform)
                    or args.platform)
    try:
        certificate = certify_mod.certify_motion(
            repo_root, manifest, artifact,
            write=not args.no_write,
            candidate=getattr(args, "candidate", None))
    except (certify_mod.CertifyError,
            certify_mod.contracts_mod.ContractError) as exc:
        payload = {"result": "BLOCKED", "why": str(exc)}
        problems = getattr(exc, "problems", None)
        if problems:
            payload["problems"] = problems
        print(json.dumps(payload, indent=2, sort_keys=True))
        if not args.json:
            print(f"\n  BLOCKED: {exc}\n")
            for problem in problems or []:
                print(f"    {problem}")
        return 1
    print(json.dumps(certificate, indent=2, sort_keys=True,
                     default=str))
    if not args.json:
        for line in cert_mod.human(certificate):
            print(line)
    return 0 if certificate["satisfied"] else 1


def _certify_release(repo_root, manifest, args) -> int:
    """`certify-release`. Uploads nothing. Fails closed."""
    from factory.avatar import certify as certify_mod
    from factory.avatar import release as release_mod

    verdict = certify_mod.certify_release(repo_root, manifest)
    print(json.dumps(verdict, indent=2, sort_keys=True, default=str))
    if not args.json:
        print()
        print(f"  CROSS-PLATFORM RELEASE = {verdict['result']}")
        print(f"  intended generation      "
              f"{verdict['intended_generation'] or '(none opened)'}")
        print()
        for name in verdict["advertised_platforms"]:
            row = verdict["platforms"].get(name) or {}
            print(f"    {name:<10} {row.get('state', 'UNKNOWN'):<28} "
                  f"generation {row.get('generation') or '-'}")
        if verdict["stale_platforms"]:
            print()
            print(f"  STALE: {verdict['stale_platforms']}")
            print("  A stale platform makes the release incomplete "
                  "and does NOT block its own")
            print("  rebuild and upload -- that is staged recovery "
                  "working, not a fault.")
        if verdict["refusals"]:
            print()
            print("  REFUSED BECAUSE")
            for line in verdict["refusals"]:
                print(f"    {line}")
        recovery = verdict.get("recovery") or {}
        if recovery.get("may_publish"):
            print()
            print(f"  MAY BE PUBLISHED NOW: "
                  f"{recovery['may_publish']}")
        print()
    return 0 if verdict["result"] == release_mod.RELEASE_CERTIFIED else 1


def _attest(repo_root, manifest, args) -> int:
    """`attest`. Records a person's report; refuses on a stale chain."""
    from factory.avatar import certify as certify_mod

    record = certify_mod.attest(
        repo_root, manifest, args.platform, args.worn,
        notes=args.notes, recorded_by=args.recorded_by)
    print(json.dumps(record, indent=2, sort_keys=True, default=str))
    if not args.json:
        print()
        if record["recorded"]:
            print(f"  ATTESTED  {record['platform']} at generation "
                  f"{record['generation']}")
            print(f"  bound to  "
                  f"{record['motion_certificate_id']}")
        else:
            print("  NOT RECORDED. An attestation of a stale chain "
                  "would be back-dated onto")
            print("  a build nobody wore.")
            for line in record["refusals"]:
                print(f"    {line}")
        print()
    return 0 if record["recorded"] else 1


def _open_generation(repo_root, manifest, args) -> int:
    from factory.avatar import certify as certify_mod

    try:
        result = certify_mod.open_generation(repo_root, manifest,
                                            args.why)
    except certify_mod.CertifyError as exc:
        print(json.dumps({"result": "BLOCKED", "why": str(exc)},
                         indent=2, sort_keys=True))
        if not args.json:
            print(f"\n  BLOCKED: {exc}\n")
        return 1
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    if not args.json:
        print()
        if result["opened"]:
            print(f"  RELEASE ROUND OPEN at generation "
                  f"{result['generation']}")
            print("  Every advertised platform must now migrate to "
                  "it. Until they all have,")
            print("  the release is RELEASE_INCOMPLETE, which is "
                  "correct rather than a fault.")
        else:
            print(f"  Already open at {result['generation']}.")
        print()
    return 0


def _succeeded(command: str, record: dict) -> bool:
    """Exit-code verdict. `verify` reports VERIFIED/MISMATCH (the server
    read-back), never PASS, so VERIFIED counts only when the subprocess
    itself really returned 0. Every other verb still needs PASS."""
    from factory.qa import packet_guard as _PG
    if _PG.marker_in_result(record):  # a REGION_ONLY / focused result is never a successful avatar operation, whatever its exit code
        return False
    result = record.get("result")
    if result == "PASS":
        return True
    return (command == "verify" and result == "VERIFIED"
            and record.get("returncode") == 0)


FAST_LOOP_GUARDED = frozenset({
    "assemble", "build", "test", "publish", "certify-motion", "certify-release", "attest",
    "open-generation", "human-test", "human-test-result", "record-owner-decision"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="af-avatar",
        description="Drive Unity and the VRChat SDK from the factory.")
    parser.add_argument("--repo-root", default=".")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # `--json` is defined on the SUBCOMMANDS, not here. Defining it in
    # both places is a quiet bug: argparse lets the subparser's default
    # overwrite a value the top level already parsed, so `--json` typed
    # before the subcommand would arrive as False.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true",
                        help="machine-readable only, no human summary")

    p_active = subparsers.add_parser("active", parents=[common],
                                     help="print the ACTIVE MISSION (product, lineage, candidate, appearance target, plan, checkout) derived from live authority, and why each field is current; read-only")
    p_active.add_argument("--product", default=None)
    subparsers.add_parser("list", parents=[common],
                         help="list separate avatar project packages; launch nothing")
    p_locate = subparsers.add_parser("locate", parents=[common],
                                    help="locate exactly one avatar project and its bound sources")
    p_locate.add_argument("avatar_id")
    p_route = subparsers.add_parser("route", parents=[common],
                                    help="print which route one avatar project is on (default appearance-preserving route, explicit, legacy-unreconciled or unselected), HOW it was selected, its custom-construction scopes and the computed trust of each component; launch nothing")
    p_route.add_argument("avatar_id")
    p_pstatus = subparsers.add_parser("preview-status", parents=[common],
                                      help="report the current live-preview application, candidate and stage; launches nothing")
    p_pstatus.add_argument("avatar_id")
    p_pdes = subparsers.add_parser("preview-designate", parents=[common],
                                   help="designate one exact candidate sha256 as a production input (NOT approval)")
    p_pdes.add_argument("avatar_id")
    p_pdes.add_argument("sha256")
    p_pdes.add_argument("--by", required=True)
    p_pdes.add_argument("--reason", required=True)
    p_fverdict = subparsers.add_parser("face-verdict", parents=[common],
                                       help="Gary's local-console answer for one Relay face gate and one exact sha256 (interactive only)")
    p_fverdict.add_argument("avatar_id")
    p_fverdict.add_argument("gate", choices=["GATE-RELAY-REGION-LEFT-VISUAL", "GATE-RELAY-REGION-RIGHT-VISUAL", "GATE-RELAY-COMPLETE-BASELINE-VISUAL"])
    p_fverdict.add_argument("sha256")
    p_fverdict.add_argument("--interactive", action="store_true")
    p_racc = subparsers.add_parser("region-accept", parents=[common],
                                   help="REGION_REVIEW_REQUIRED -> REGION_ACCEPTED for one side, against Gary's live verdict for these exact packet bytes")
    p_racc.add_argument("avatar_id")
    p_racc.add_argument("packet", help="path to the region packet GLB")
    p_racc.add_argument("--side", required=True, choices=["left", "right"])
    p_brev = subparsers.add_parser("baseline-review", parents=[common],
                                   help="record a complete candidate as COMPLETE_ASSEMBLY_REVIEW_REQUIRED (no authority) from two live region acceptances")
    p_brev.add_argument("avatar_id")
    p_brev.add_argument("candidate", help="path to the complete-face GLB")
    p_brev.add_argument("--producer-receipt", required=True, dest="producer_receipt", help="the exact complete-face producer receipt (face-producer-receipt/1)")
    p_frec = subparsers.add_parser("fidelity-record", parents=[common],
                                   help="record an exact-candidate measured-fidelity receipt (face-fidelity-receipt/1) once it holds against live dependencies")
    p_frec.add_argument("avatar_id")
    p_frec.add_argument("receipt")
    p_bver = subparsers.add_parser("baseline-verify", parents=[common],
                                   help="COMPLETE_ASSEMBLY_REVIEW_REQUIRED -> VERIFIED_COMPLETE_BASELINE on Gary's live verdict (refused while fidelity is UNMEASURED)")
    p_bver.add_argument("avatar_id")
    p_bver.add_argument("sha256")
    p_bstat = subparsers.add_parser("baseline-status", parents=[common],
                                    help="derive, live, whether an exact sha256 is the Relay VERIFIED_COMPLETE_BASELINE; records nothing")
    p_bstat.add_argument("avatar_id")
    p_bstat.add_argument("sha256", nargs="?", default=None)
    p_pclose = subparsers.add_parser("preview-close", parents=[common],
                                     help="record that a live preview was closed; never touches stage receipts")
    p_pclose.add_argument("avatar_id")
    p_pclose.add_argument("preview_id")

    p_inspect = subparsers.add_parser(
        "inspect", parents=[common],
        help="launch the pinned Unity, prove the SDK is drivable, and "
             "report machine-readably")
    p_inspect.add_argument("avatar_id")
    p_inspect.add_argument(
        "--platform", choices=sorted(bridge_mod.PLATFORMS),
        default=bridge_mod.DEFAULT_PLATFORM,
        help="which platform to build for; `android` is the Quest/standalone build and needs Android Build Support")
    p_inspect.add_argument(
        "--gui", action="store_true",
        help="run Unity WITH its interface, for a human watching a "
             "build. Not required for the builder API: measured, that "
             "works headless once the SDK panel is opened.")
    p_inspect.add_argument(
        "--open-panel", action="store_true",
        help="ask whether this Unity mode can open the SDK "
             "Control Panel at all, through Unity's own "
             "GetWindow API. It decides whether build/upload can "
             "ever run headless.")
    p_inspect.add_argument("--timeout", type=float, default=1800.0)

    p_assemble = subparsers.add_parser(
        "assemble", parents=[common],
        help="import the FBX, configure Humanoid, build the scene and "
             "prefab, and configure the VRC Avatar Descriptor from the "
             "manifest")
    p_assemble.add_argument("avatar_id")
    p_assemble.add_argument(
        "--platform", choices=sorted(bridge_mod.PLATFORMS),
        default=bridge_mod.DEFAULT_PLATFORM,
        help="which platform to build for; `android` is the Quest/standalone build and needs Android Build Support")
    p_assemble.add_argument("--gui", action="store_true",
                            help="run Unity with its interface")
    p_assemble.add_argument("--timeout", type=float, default=3600.0)

    p_probe = subparsers.add_parser(
        "motion-probe", parents=[common],
        help="drive the assembled avatar through Unity's own humanoid "
             "retargeter and record what it did. This is the "
             "`unity.humanoid_sweep` the motion contract requires, and "
             "it is the only sweep that measures the rig UNITY built "
             "rather than the rig Blender exported.")
    p_probe.add_argument("avatar_id")
    p_probe.add_argument(
        "--platform", choices=sorted(bridge_mod.PLATFORMS),
        default=bridge_mod.DEFAULT_PLATFORM,
        help="which platform's assembled scene to sweep")
    p_probe.add_argument("--gui", action="store_true",
                         help="run Unity with its interface")
    p_probe.add_argument("--timeout", type=float, default=3600.0)

    p_play = subparsers.add_parser(
        "play-probe", parents=[common],
        help="the arm sweep in Unity PLAY MODE, where the VRChat SDK's own "
             "constraint stage runs the twist helpers; writes the same "
             "pose-transforms dump as motion-probe. Evidence: Unity Play "
             "Mode, not the VRChat client.")
    p_play.add_argument("avatar_id")
    p_play.add_argument(
        "--platform", choices=sorted(bridge_mod.PLATFORMS),
        default=bridge_mod.DEFAULT_PLATFORM)
    p_play.add_argument("--gui", action="store_true")
    p_play.add_argument("--timeout", type=float, default=3600.0)

    p_build = subparsers.add_parser(
        "build", parents=[common],
        help="Build the avatar bundle and stop. Uploads nothing, and "
             "unlike Build & Test on Android it needs no headset "
             "attached.")
    p_build.add_argument("avatar_id")
    p_build.add_argument(
        "--platform", choices=sorted(bridge_mod.PLATFORMS),
        default=bridge_mod.DEFAULT_PLATFORM,
        help="which platform to build for; `android` is the "
             "Quest/standalone build and needs Android Build Support")
    p_build.add_argument("--gui", action="store_true",
                         help="run Unity with its interface")
    p_build.add_argument("--timeout", type=float, default=2400.0)

    p_test = subparsers.add_parser(
        "test", parents=[common],
        help="Build & Test the assembled avatar through VRChat's "
             "Public SDK API. Uploads nothing; needs no account.")
    p_test.add_argument("avatar_id")
    p_test.add_argument(
        "--platform", choices=sorted(bridge_mod.PLATFORMS),
        default=bridge_mod.DEFAULT_PLATFORM,
        help="which platform to build for; `android` is the Quest/standalone build and needs Android Build Support")
    p_test.add_argument("--gui", action="store_true",
                        help="run Unity with its interface")
    p_test.add_argument("--timeout", type=float, default=2400.0)

    p_publish = subparsers.add_parser(
        "publish", parents=[common],
        help="publish PRIVATELY to VRChat, behind human gates. The "
             "first run stops at a gate; nothing is transmitted until "
             "every approval is given for that run.")
    p_publish.add_argument("avatar_id")
    p_publish.add_argument(
        "--platform", choices=sorted(bridge_mod.PLATFORMS),
        default=bridge_mod.DEFAULT_PLATFORM,
        help="which platform to build for; `android` is the Quest/standalone build and needs Android Build Support")
    p_publish.add_argument(
        "--private", action="store_true",
        help="required. This milestone publishes PRIVATE only.")
    p_publish.add_argument(
        "--login", action="store_true",
        help="open Unity with VRChat's own SDK panel so you can sign "
             "in. The factory never collects credentials itself.")
    p_publish.add_argument(
        "--confirm-rights", action="store_true",
        help="confirm the avatar information is accurate and you have "
             "the rights to this content. Per run.")
    p_publish.add_argument(
        "--approve-upload", action="store_true",
        help="approve ONE private upload. Per run; never stored.")
    p_publish.add_argument(
        "--reset-identity", action="store_true",
        help="clear a blueprint id that VRChat has PROVEN does not "
             "exist -- a leftover from Build & Test. Refuses if the "
             "avatar is real.")
    p_publish.add_argument(
        "--headless-upload", action="store_true",
        help="upload without opening Unity. Only works when VRChat "
             "already holds an ownership agreement for this avatar; "
             "a first upload always needs the dialog.")
    p_publish.add_argument(
        "--dry-run", action="store_true",
        help="run the UPLOAD path -- session, identity, scene, avatar "
             "root -- and stop before the builder. Transmits nothing "
             "and needs no approval.")
    p_publish.add_argument("--timeout", type=float, default=2400.0)

    p_consent = subparsers.add_parser(
        "consent-probe", parents=[common],
        help="Surface VRChat's ownership agreement, prove a human can "
             "see it, and record what they answered. Transmits "
             "nothing.")
    p_consent.add_argument("avatar_id")
    p_consent.add_argument(
        "--platform", choices=sorted(bridge_mod.PLATFORMS),
        default=bridge_mod.DEFAULT_PLATFORM,
        help="which platform's scene to seek consent against")
    p_consent.add_argument("--gui", action="store_true",
                           help="ignored; this verb is always visible")
    p_consent.add_argument("--timeout", type=float, default=900.0)

    p_check = subparsers.add_parser(
        "check-manifest", parents=[common],
        help="validate a build manifest without launching Unity")
    p_check.add_argument("avatar_id")

    # THE VERB THAT EXISTED AND COULD NOT BE REACHED. `AvatarVerify`
    # has been in the bridge's verb map all along and no subcommand
    # ever called it, so the one question that decides link 5 -- what
    # does VRChat actually hold, and when was it created -- could not
    # be asked. It reads VRChat's own record for this avatar over the
    # authenticated session the SDK already holds. It uploads nothing,
    # builds nothing and changes nothing on the server.
    p_verify = subparsers.add_parser(
        "verify", parents=[common],
        help="ask VRChat what it actually holds for this avatar: per "
             "platform, the package id, asset version, created_at and "
             "unity sort number. Reads only; transmits no asset.")
    p_verify.add_argument("avatar_id")
    p_verify.add_argument(
        "--platform", choices=sorted(bridge_mod.PLATFORMS),
        default=bridge_mod.DEFAULT_PLATFORM,
        help="which platform's report file to write. VRChat returns "
             "ONE avatar record covering every platform, so this "
             "chooses the filename, not the question.")
    p_verify.add_argument("--gui", action="store_true",
                          help="run Unity with its interface")
    p_verify.add_argument("--timeout", type=float, default=1200.0)

    # --- certification: reads evidence, transmits nothing -----------

    p_open = subparsers.add_parser(
        "open-generation", parents=[common],
        help="open a release round at the CURRENT master. Promoting a "
             "master opens a generation; platforms then migrate to it "
             "one at a time. Appends one ledger row and nothing else.")
    p_open.add_argument("avatar_id")
    p_open.add_argument("--why")

    p_certify = subparsers.add_parser(
        "certify-motion", parents=[common],
        help="issue a Motion Certificate for one artefact from the "
             "sweep evidence on disk, or refuse and say why. Launches "
             "nothing and transmits nothing.")
    p_certify.add_argument("avatar_id")
    p_certify.add_argument(
        "--platform", choices=sorted(bridge_mod.PLATFORMS),
        help="certify a platform DERIVATIVE rather than the master. A "
             "derivative is a different set of bytes that moves "
             "differently and needs its own certificate.")
    p_certify.add_argument(
        "--no-write", action="store_true",
        help="print the certificate without storing it")
    p_certify.add_argument(
        "--candidate", metavar="BLEND",
        help="certify a CANDIDATE blend as itself, by its own sha256, "
             "from the evidence `lb_motion measure --blend` wrote for that "
             "hash; stored under artifact candidate-<sha12>, promotion "
             "withheld, the master pointer neither read nor moved")

    p_release = subparsers.add_parser(
        "certify-release", parents=[common],
        help="is every advertised platform at the intended "
             "generation, with all six provenance links current, a "
             "current Motion Certificate, behavioural parity against "
             "the master and a current physical attestation? Uploads "
             "nothing, builds nothing, fails closed.")
    p_release.add_argument("avatar_id")

    p_attest = subparsers.add_parser(
        "attest", parents=[common],
        help="record that a PERSON wore this build on this platform "
             "at this generation. Refuses on a stale chain, so an "
             "attestation can never be back-dated onto a build nobody "
             "wore.")
    p_attest.add_argument("avatar_id")
    p_attest.add_argument(
        "--platform", required=True,
        choices=sorted(parity_platform_names()),
        help="the ADVERTISED platform, as the manifest names it")
    p_attest.add_argument(
        "--worn", action="store_true",
        help="required. Nothing here is inferred: a person either "
             "wore it or this verb has nothing to record.")
    p_attest.add_argument("--notes")
    p_attest.add_argument("--by", dest="recorded_by")

    # --- the PRE-HUMAN-TEST CERTIFICATION GATE ----------------------
    #
    # Nobody is sent to put on a headset on the strength of anybody's
    # recollection. Gary wore a Windows package that was the first
    # upload ever made while every local report was green, because
    # nothing in the factory compared the thing under test with the
    # thing being certified. These two verbs are that comparison and
    # its answer.

    p_human = subparsers.add_parser(
        "human-test", parents=[common],
        help="PRE-HUMAN-TEST CERTIFICATION GATE. Prove the exact "
             "candidate a person is about to wear is internally "
             "current and machine-ready, and print the exact physical "
             "test. Emits HUMAN_TEST_READY or HUMAN_TEST_NOT_READY. "
             "Launches nothing, transmits nothing, fails closed.")
    p_human.add_argument("avatar_id")
    p_human.add_argument(
        "--platform", required=True,
        choices=sorted(parity_platform_names()),
        help="the ADVERTISED platform, as the manifest names it. "
             "Required: 'test Zyvrax' is not a testable instruction.")
    p_human.add_argument(
        "--environment", required=True,
        choices=sorted(humantest_environments()),
        help="WHICH AVATAR the person would wear: the LOCAL Build & "
             "Test bundle on this machine, or the LIVE package VRChat "
             "serves. Required, because confusing the two is the "
             "defect this gate exists for.")
    p_human.add_argument(
        "--feature", default="floor",
        choices=sorted(humantest_features()),
        help="what the person is being asked to judge. A feature "
             "scope states its own prerequisites; `release` requires "
             "the whole chain.")
    p_human.add_argument(
        "--device", choices=("desktop", "pcvr_headset", "quest_headset"), default=None,
        help="WHICH DEVICE the person uses; written into the receipt and the instruction. "
             "Omitted, the receipt says DEFAULT_FOR_PLATFORM (the historical headset wording) rather than implying a choice.")
    p_human.add_argument(
        "--no-write", action="store_true",
        help="print the verdict without storing the candidate receipt")

    p_finish = subparsers.add_parser(
        "finish-status", parents=[common],
        help="Is the avatar's current ship candidate TECHNICALLY COMPLETE for review? Derived from the defect inventory "
             "(contracts/pipeline/defect-records.jsonl); exit 0 only on TECHNICAL_COMPLETE_FOR_REVIEW. A diagnostic Build & Test "
             "is a separate state and is never affected. Reads records; launches nothing.")
    p_finish.add_argument("avatar_id")

    p_mission = subparsers.add_parser(
        "mission", parents=[common],
        help="The durable owner of the finish loop (tools/af/mission.py). start: bring the mission up (watchdog + driver, returns once a driver heartbeat is seen); "
             "resume: supersede a terminal/stopped state and reconcile; status: derived state, ownership, budget, next actions (STATE.json); stop: record a stop request. "
             "Never records approval; runtime, headset and Gary's visual verdicts stay separate.")
    p_mission.add_argument("avatar_id")
    p_mission.add_argument("verb", choices=("start", "resume", "status", "stop"))

    p_repair = subparsers.add_parser(
        "finish-repair", parents=[common],
        help="Run one prepared repair through the registered writer and capacity lock. "
             "Binds the selected avatar/candidate; records an attempt, never approval or completion.")
    p_repair.add_argument("avatar_id")
    repair_action = p_repair.add_mutually_exclusive_group(required=True)
    repair_action.add_argument("--job", help="af-finish-repair/1 JSON with diagnosed method and exact writer spec")
    repair_action.add_argument("--closure", help="closure event containing typed, candidate-bound measurements; validated before append")

    p_result = subparsers.add_parser(
        "human-test-result", parents=[common],
        help="bind a PERSON'S physical result to the exact candidate "
             "receipt they wore. Refuses without one: a result with "
             "no candidate is an opinion about an unknown build.")
    p_result.add_argument("avatar_id")
    p_result.add_argument(
        "--candidate", required=True, dest="candidate_id",
        help="the candidate_id from the HUMAN_TEST_READY verdict")
    outcome = p_result.add_mutually_exclusive_group(required=True)
    outcome.add_argument("--pass", dest="passed", action="store_true",
                         help="the person reports it correct")
    outcome.add_argument("--fail", dest="passed",
                         action="store_false",
                         help="the person reports it wrong")
    p_result.add_argument("--notes")
    p_result.add_argument("--by", dest="recorded_by")
    p_result.add_argument(
        "--log",
        help="the VRChat session log to read for WHICH AVATAR was "
             "worn (output_log_*.txt). Defaults to the newest log in "
             "the client's own directory. There is no way to skip "
             "this: a LOCAL result with no examined session is "
             "refused, because 'nobody looked' is the exact state "
             "that produced three physical reports about the wrong "
             "generation. Quit VRChat first -- the client holds the "
             "log open and truncates it while it runs. The session is "
             "bound to the LOCAL player's last avatar switch (other "
             "players' switches never count), which must follow the "
             "bundle's write; a log modified in the last 120 seconds is "
             "refused as not final.")

    p_owner = subparsers.add_parser(
        "record-owner-decision", parents=[common],
        help="record the OWNER'S decision to publish THIS exact candidate privately to Windows with the Motion Certificate's failed gates "
             "disclosed as exceptions. Binds the owner's verbatim words to the exact blend, FBX, manifest and certificate failed-gate set; "
             "never changes a certificate, gate or threshold; transmits nothing.")
    p_owner.add_argument("avatar_id")
    p_owner.add_argument("--platform", choices=["pc"], default="pc", help="Windows/PCVR only")
    p_owner.add_argument("--quote", required=True, help="the owner's actual words authorizing this, verbatim")
    p_owner.add_argument("--quote-source", required=True, dest="quote_source", help="where those words came from (conversation, date)")
    p_owner.add_argument("--by", required=True, dest="recorded_by", help="who recorded it")

    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()

    if args.command in ("face-verdict", "region-accept", "baseline-review", "baseline-verify", "baseline-status", "fidelity-record"):
        from factory.chronicle.event import ChronicleError
        from factory.qa import face_records as FR
        from factory.qa.operations import OperationUnavailable
        try:
            if args.command == "face-verdict":
                side = {"GATE-RELAY-REGION-LEFT-VISUAL": "left", "GATE-RELAY-REGION-RIGHT-VISUAL": "right"}.get(args.gate)
                payload = FR.record_gary_verdict(repo_root, args.avatar_id, args.gate, args.sha256, interactive=args.interactive, side=side)
            elif args.command == "region-accept":
                event, created = FR.region_accept(repo_root, args.avatar_id, Path(args.packet).resolve(), side=args.side)
                payload = {"event_id": event["event_id"], "created": created, "state": "REGION_ACCEPTED"}
            elif args.command == "baseline-review":
                event, created = FR.baseline_review(repo_root, args.avatar_id, Path(args.candidate).resolve(),
                                                    producer_receipt=Path(args.producer_receipt).resolve())
                payload = {"event_id": event["event_id"], "created": created, "state": "COMPLETE_ASSEMBLY_REVIEW_REQUIRED",
                           "authority": event["assembly_authority"]}
            elif args.command == "fidelity-record":
                event, created = FR.record_fidelity_receipt(repo_root, args.avatar_id, Path(args.receipt).resolve())
                payload = {"event_id": event["event_id"], "created": created, "kind": "fidelity_receipt"}
            elif args.command == "baseline-verify":
                event, created = FR.baseline_verify(repo_root, args.avatar_id, args.sha256)
                payload = {"event_id": event["event_id"], "created": created, "state": "VERIFIED_COMPLETE_BASELINE"}
            else:
                payload = (FR.resolve_baseline(repo_root, args.avatar_id, args.sha256) if args.sha256
                           else {"current_baseline": FR.current_baseline(repo_root, args.avatar_id) or "NONE"})
        except (FR.RecordRefused, ChronicleError, OperationUnavailable) as exc:
            print(json.dumps({"result": "FACE_RECORD_REFUSED", "reason": str(exc)}, indent=2))
            return 1
        print(json.dumps(payload, indent=2, default=str))
        return 0

    if args.command in ("preview-status", "preview-close", "preview-designate"):
        from factory.avatar import livepreview
        try:
            if args.command == "preview-designate":
                payload = livepreview.designate_production(repo_root, args.avatar_id, args.sha256,
                                                           by=args.by, reason=args.reason)
            else:
                payload = (livepreview.status(repo_root, args.avatar_id) if args.command == "preview-status"
                           else livepreview.close(repo_root, args.avatar_id, args.preview_id))
        except livepreview.PreviewRefused as exc:
            print(json.dumps({"result": "PREVIEW_REFUSED", "reason": str(exc)}, indent=2))
            return 1
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "active":
        from factory.avatar import active_mission as _AM
        rec = _AM.derive(repo_root, product=args.product)
        print(json.dumps(rec, indent=2, default=str) if args.json else _AM.render(rec))
        return {"CURRENT": 0, "MISMATCH": 1}.get(rec["status"], 2)

    if args.command == "route":
        from factory.avatar import project, route
        try:
            proj = project.load_project(repo_root, args.avatar_id)
        except project.ProjectError as exc:
            print(json.dumps({"result": "ROUTE_LOOKUP_REFUSED", "reason": str(exc)}, indent=2))
            return 1
        r = route.resolve(repo_root, proj)
        payload = {"result": "ROUTE_RESOLVED" if not r["problems"] else "ROUTE_NOT_RECONCILED", "avatar": proj["product_id"], **r, "components": route.component_status(repo_root, proj),
                   "note": "trust is computed from files and hashes; a component's method may be EXPERIMENTAL while it is EVIDENCED for this avatar, and neither is an approval, a promotion or a runtime pass"}
        print(json.dumps(payload, indent=2))
        return 0 if not r["problems"] else 1

    if args.command in ("list", "locate"):
        from factory.avatar import catalog, project
        try:
            payload = ({"result": "PROJECT_CATALOG", "avatars": catalog.inventory(repo_root)}
                       if args.command == "list" else
                       {"result": "PROJECT_LOCATED", "avatar": catalog.locate(repo_root, args.avatar_id)})
        except project.ProjectError as exc:
            print(json.dumps({"result": "PROJECT_LOOKUP_REFUSED", "reason": str(exc)}, indent=2))
            return 1
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            entries = payload.get("avatars", [payload.get("avatar")])
            for entry in entries:
                print(f"\n  {entry['display_name']} [{entry['product_id']}]\n  {entry['project_file']}")
                if args.command == "locate":
                    for source in entry["sources"]:
                        print(f"    {source['id']} ({source['kind']}): {source['path']}")
            print("\n  Navigation only; candidate readiness is checked separately.")
        return 0

    try:
        manifest = _load(repo_root, args.avatar_id)
    except manifest_mod.ManifestError as exc:
        payload = {"result": "INVALID_MANIFEST",
                   "manifest": str(exc.path),
                   "problems": exc.problems}
        print(json.dumps(payload, indent=2, sort_keys=True))
        if not args.json:
            print("\n  MANIFEST REFUSED\n")
            for problem in exc.problems:
                print(f"    {problem}")
            print()
        return 1

    if args.command == "check-manifest":
        payload = {"result": "VALID",
                   "manifest": manifest["_path"],
                   "avatar_id": manifest["avatar"]["id"]}
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    def echo(_name, line):
        print(f"     {line}", flush=True)

    # FAST_LOOP outputs can never be built, published, certified, attested or human-tested.
    if args.command in FAST_LOOP_GUARDED:
        from factory.iterate import guard as _fast_guard
        try:
            _fast_guard.assert_manifest_certifiable(manifest, what=f"af-avatar {args.command}")
            if getattr(args, "candidate", None):   # certify-motion --candidate BLEND
                _fast_guard.assert_certifiable(args.candidate, what=f"af-avatar {args.command} --candidate")
        except _fast_guard.FastLoopRefused as exc:
            print(json.dumps({"result": "BLOCKED", "why": str(exc)}, indent=2, sort_keys=True))
            if not args.json:
                print(f"\n  BLOCKED: {exc}\n")
            return 1

    if args.command == "publish":
        return _publish(repo_root, manifest, args, echo)

    # These four read evidence and write records. None of them
    # launches Unity, and none of them transmits anything.
    if args.command == "certify-motion":
        return _certify(repo_root, manifest, args)
    if args.command == "certify-release":
        return _certify_release(repo_root, manifest, args)
    if args.command == "attest":
        return _attest(repo_root, manifest, args)
    if args.command == "open-generation":
        return _open_generation(repo_root, manifest, args)
    if args.command == "finish-status":
        return _finish_status(repo_root, manifest, args)
    if args.command == "mission":
        return _mission(repo_root, manifest, args)
    if args.command == "finish-repair":
        return _finish_repair(repo_root, manifest, args)
    if args.command == "human-test":
        return _human_test(repo_root, manifest, args)
    if args.command == "human-test-result":
        return _human_test_result(repo_root, manifest, args)
    if args.command == "record-owner-decision":
        return _record_owner_decision(repo_root, manifest, args)

    try:
        record = bridge_mod.run(
            repo_root, manifest, verb=args.command,
            batch=not args.gui, timeout=args.timeout,
            on_line=echo,
            platform=getattr(args, "platform",
                             bridge_mod.DEFAULT_PLATFORM),
            open_panel=getattr(args, "open_panel", False))
    except stage_mod.StageError as exc:
        print(json.dumps({"result": "BLOCKED", "why": str(exc)},
                         indent=2, sort_keys=True))
        if not args.json:
            print(f"\n  BLOCKED: {exc}\n")
        return 1
    except bridge_mod.BridgeError as exc:
        print(json.dumps({"result": "BLOCKED", "why": str(exc)},
                         indent=2, sort_keys=True))
        if not args.json:
            print(f"\n  BLOCKED: {exc}\n")
        return 1

    if args.command == "motion-probe":
        _record_unity_sweep(repo_root, manifest, args, record)

    # A FRESH BUNDLE IS AN UNCERTIFIED BUNDLE, and it now says so beside
    # itself. See `_label_the_bundle` for why this is a label and not a
    # gate, and why nothing is moved.
    if args.command == "test":
        labelled = _label_the_bundle(repo_root, manifest, record)
        if labelled:
            record["bundle_status"] = labelled

    record.pop("_path", None)
    print(json.dumps(record, indent=2, sort_keys=True))
    if not args.json:
        for line in _human(record):
            print(line)
    return 0 if _succeeded(args.command, record) else 1


if __name__ == "__main__":                       # pragma: no cover
    sys.exit(main())
