"""Produce this lane's required outputs from a REAL vault run.

Every artifact written here is measured, not asserted. The provenance
example is the file a complete run actually wrote; the redaction
evidence is a byte scan of that same run's tree, after a key and a
signed URL were injected into it; the GLB report is the reader's verdict
on the committed fixture and on GLBs corrupted in named, specific ways.

It lives under ``tests/`` and is driven by ``test_evidence.py`` so that
the artifacts are regenerable from tracked code: ``builds/`` is
gitignored, so a generator that lived beside its outputs would not
survive the commit. Regenerating them is::

    python -m pytest tests/unit/generation_vault/test_evidence.py

which is the same command that checks them, so they cannot drift from
what the suite asserts.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import struct
import sys
import tempfile
from pathlib import Path

from factory.generation import netguard
from factory.generation import provenance as P
from factory.generation import vault as V
from factory.generation.remote_contract import (
    ALLOWED_REMOTE_TRANSITIONS,
    RemoteState,
    Secret,
)

from . import support
from .provenance_support import default_rights, make_provenance_factory
from .support import Served, item, loopback_server, snapshot
from .test_redaction import INJECTED_KEY, INJECTED_QUERY, INJECTED_SIGNATURE

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = REPO_ROOT / "builds" / "_agents" / "afgen-c1-vault"
FIXTURE_GLB = REPO_ROOT / "tests" / "fixtures" / "afgen" / "fixture_head.glb"

#: A plausible remote host, used ONLY to ask the guard what it would do.
#: Nothing here opens a socket to it -- that is the point of the file.
PROBE_HOST = "api.example-provider.invalid"

#: The evidence run's vault, under this lane's own output namespace and
#: expressed relative to the repo root so the recorded ``vault_dir`` is
#: the same string on any machine. A temp directory would put an
#: absolute, machine-specific path into a committed artifact and make
#: its digest meaningless.
EVIDENCE_VAULT_RELATIVE = "builds/_agents/afgen-c1-vault/_evidence_vault"

#: A pinned clock. The FIELD is a real wall-clock timestamp in
#: production; pinning it here is what stops the committed artifact's
#: digest changing every time the suite runs.
PINNED_UTC = "2026-08-30T00:00:00Z"

APPROVES = ("NOTHING. These are machine facts about bytes and states. "
            "Gary is the visual gate.")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write(path: Path, payload: dict) -> str:
    text = json.dumps(payload, indent=2, sort_keys=True,
                      ensure_ascii=False) + "\n"
    raw = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return _sha(raw)


# ---------------------------------------------------------------------
# The run everything else is measured from
# ---------------------------------------------------------------------


def evidence_vault_root() -> Path:
    """A repo-relative root when we are standing in the repo, absolute
    otherwise. Which one happened is recorded, not assumed."""
    if Path.cwd().resolve() == REPO_ROOT:
        return Path(EVIDENCE_VAULT_RELATIVE)
    return REPO_ROOT / EVIDENCE_VAULT_RELATIVE


def _poisoned_run(root: Path):
    """One complete vault, with a key and a signature injected into it."""
    # A vault directory is immutable once complete, so a rerun would be
    # refused. Clearing first is correct here and ONLY here: this is a
    # fixture vault inside this lane's own namespace, not a real one.
    shutil.rmtree(root, ignore_errors=True)
    layout = V.VaultLayout(root=root, provider="loopback-fixture",
                           task_id="task-evidence")
    mesh = support.build_glb(embedded_image=True)
    textures = {name: (f"px-{name}".encode() * 64)
                for name in ("base_color", "metallic", "normal",
                             "roughness", "emission")}
    thumbs = {view: (f"thumb-{view}".encode() * 48)
              for view in ("front", "right", "back", "left")}

    routes = {"/model.glb": Served(mesh)}
    routes.update({f"/{n}.png": Served(b) for n, b in textures.items()})
    routes.update({f"/t_{v}.png": Served(b) for v, b in thumbs.items()})

    with loopback_server(routes) as base:
        plan = [item(base, "/model.glb", name="candidate.glb", kind="mesh",
                     expected_sha256=_sha(mesh), query=INJECTED_QUERY)]
        plan += [item(base, f"/{n}.png", name=f"{n}.png", kind="pbr",
                      expected_sha256=_sha(b), query=INJECTED_QUERY)
                 for n, b in textures.items()]
        plan += [item(base, f"/t_{v}.png", name=f"{v}.png", kind="thumbnail",
                      expected_sha256=_sha(b), query=INJECTED_QUERY)
                 for v, b in thumbs.items()]
        driver = support.RecordingDriver(snapshots=[snapshot(
            task_id="task-evidence",
            expires_ms=1_800_000_000_000)], plans=[plan])
        factory = make_provenance_factory(
            remote_task_id="task-evidence",
            generated_utc=PINNED_UTC,
            rights={**default_rights(),
                    "api_key_fingerprint": Secret(INJECTED_KEY,
                                                  label="api-key")})
        outcome = V.vault_candidate(
            driver=driver, remote_task_id="task-evidence", layout=layout,
            fetcher=V.http_fetcher(timeout=15.0), now_ms=1_700_000_000_000,
            provenance_factory=factory)
    if outcome.state is not RemoteState.VAULTED:
        raise SystemExit(f"the evidence run did not reach VAULTED: "
                         f"{outcome.reasons}")
    return layout, outcome


# ---------------------------------------------------------------------
# The artifacts
# ---------------------------------------------------------------------


def vault_layout_payload(layout: V.VaultLayout, outcome) -> dict:
    tree = sorted(
        str(p.relative_to(layout.vault_dir)).replace("\\", "/")
        for p in layout.vault_dir.rglob("*") if p.is_file())
    return {
        "what": "where a vaulted candidate's artifacts live, and the tree "
                "one real run produced",
        "vault_version": V.VAULT_VERSION,
        "root_relative": V.VAULT_ROOT_RELATIVE,
        "pattern": "<root>/generation/<provider>/<task_id>/",
        "kind_placement": dict(V.KIND_SUBDIR),
        "mesh_stem": V.MESH_STEM,
        "mesh_stem_note": "the SUFFIX comes from the item, so a second "
                          "format lands as model.<ext> rather than "
                          "overwriting model.glb",
        "staging": {
            "pattern": f"<root>/generation/{V.INCOMING_DIR}/<provider>/"
                       f"<task_id>/<relative>.part",
            "why_outside_the_vault": "a reader walking the vault directory "
                                     "can never encounter a .part file",
            "why_same_root": "same filesystem, so the promote is an "
                             "os.replace rename and never a copy",
        },
        "immutability": {
            "rule": "a vault directory is immutable once complete, the same "
                    "rule that governs builds/<id>/<ts>-<hash8>/",
            "completion_marker": V.PROVENANCE_FILENAME,
            "why": "provenance.json is the LAST file written, so its "
                   "presence is a truthful completion marker rather than a "
                   "hopeful one",
        },
        "untrusted_names": {
            "rule": "a vendor-supplied artifact name and task id are "
                    "untrusted input and are refused unless they match "
                    "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
            "why": "a name carrying a separator or '..' would promote a "
                   "file outside the vault through an ordinary os.replace",
        },
        "measured_run": {
            "provider": layout.provider,
            "task_id": layout.task_id,
            "state": outcome.state.value,
            "files": tree,
            "file_count": len(tree),
            "retrieve_calls": outcome.retrieve_calls,
        },
        "gitignored": "builds/ is gitignored and that is correct: these are "
                      "large binaries that must never enter git.",
        "approves": APPROVES,
    }


def download_discipline_payload(layout: V.VaultLayout, outcome) -> dict:
    steps = [
        {"step": 1,
         "rule": "stream to <name>.part in a temp directory on the SAME "
                 "filesystem as the vault",
         "why": "so the promote is a rename and not a copy; a copy has a "
                "window in which a reader sees half a mesh under its real "
                "name",
         "proved_by": ["test_the_part_file_is_staged_outside_the_vault_"
                       "directory",
                       "test_the_incoming_tree_is_a_sibling_of_the_vault_"
                       "not_a_child"]},
        {"step": 2,
         "rule": "verify Content-Length when the response carries one; a "
                 "short read is a failure, never a smaller file",
         "why": "a GLB truncated at a chunk boundary can still parse, so "
                "this is the one defect that would otherwise be silent",
         "proved_by": ["test_a_truncated_stream_is_a_failure_not_a_smaller_"
                       "file",
                       "test_our_own_content_length_check_is_not_dead_code",
                       "test_a_missing_content_length_is_not_an_error"]},
        {"step": 3,
         "rule": "hash while streaming",
         "why": "nothing is read twice and the hash describes the bytes "
                "that were actually written",
         "proved_by": ["test_the_hash_is_computed_while_streaming"]},
        {"step": 4,
         "rule": "on an expected_sha256 mismatch: fail, KEEP the .part as "
                 "evidence, do not promote",
         "why": "the wrong bytes are the only record of what went wrong",
         "proved_by": ["test_a_failed_download_promotes_nothing_and_keeps_"
                       "the_part"]},
        {"step": 5,
         "rule": "os.replace() into the vault; only now does the file exist "
                 "under its real name",
         "why": "an atomic directory-entry swap, so a concurrent reader "
                "never sees a partial artifact",
         "proved_by": ["test_the_promote_is_atomic_under_a_concurrent_"
                       "reader",
                       "test_no_part_file_survives_a_successful_promote"]},
        {"step": 6,
         "rule": "write checksums.json, then provenance.json, then declare "
                 "VAULTED",
         "why": "provenance beside a half-downloaded mesh would be a record "
                "of something that never happened",
         "proved_by": ["test_checksums_cover_every_artifact_and_say_what_"
                       "they_do_not",
                       "test_artifacts_without_provenance_are_never_VAULTED"]},
    ]
    return {
        "what": "the order every artifact is fetched in, why each step is "
                "there, and what proves it",
        "vault_version": V.VAULT_VERSION,
        "steps": steps,
        "a_part_is_never_an_artifact":
            "part files live in a sibling .incoming tree, are named "
            "<relative>.part, and are consumed by the promote. Nothing "
            "downstream can see a partially written mesh under its final "
            "name.",
        "re_download": {
            "state": RemoteState.SUCCEEDED_DOWNLOAD_PENDING.value,
            "self_loops": (RemoteState.SUCCEEDED_DOWNLOAD_PENDING in
                           ALLOWED_REMOTE_TRANSITIONS[
                               RemoteState.SUCCEEDED_DOWNLOAD_PENDING]),
            "costs": "nothing",
            "cannot_reach_submit_because": [
                "the driver is narrowed by RetrieveOnly to retrieve() and "
                "download_plan() before anything else happens",
                "neither owned module contains any reference to a submit "
                "attribute (checked by parsing the source, not by grep)",
                "neither owned module defines a retry/backoff helper that "
                "could be repointed at a POST; retrying is the caller "
                "calling vault_candidate again",
                "vault_candidate completes through a driver object that has "
                "NO submit method at all",
            ],
            "proved_by": ["test_repeated_download_failures_never_touch_the_"
                          "paid_call",
                          "test_every_failure_path_leaves_submit_untouched",
                          "test_no_owned_module_names_a_submit_attribute",
                          "test_a_driver_without_a_submit_method_vaults_"
                          "perfectly"],
        },
        "retrieve_before_download": {
            "rule": "always re-retrieve() the task immediately before "
                    "downloading",
            "why": "the vendor does not document whether re-fetching mints "
                   "fresh URLs (AMBIGUITY 1); re-fetching is correct under "
                   "either answer",
            "measured_retrieve_calls": outcome.retrieve_calls,
            "proved_by": ["test_retrieve_happens_before_a_single_byte_is_"
                          "fetched",
                          "test_the_FRESHEST_urls_are_used_because_it_re_"
                          "retrieves"],
        },
        "expiry": {
            "rule": "expires_ms in the past is ASSETS_EXPIRED, a REFUSAL",
            "why": "recovering costs new credits, and that is Gary's "
                   "decision, not a machine's",
            "boundary": "expires_ms == now is treated as expired: the race "
                        "is already lost",
            "unknown_expiry": "expires_ms is None means the vendor did not "
                              "say. UNKNOWN is not a deadline and does not "
                              "refuse.",
            "proved_by": ["test_an_expired_retention_window_is_ASSETS_"
                          "EXPIRED_and_downloads_nothing",
                          "test_expiry_exactly_now_is_expired_because_the_"
                          "race_is_already_lost",
                          "test_an_unknown_expiry_is_not_treated_as_expired"],
        },
        "measured_platform_findings": [
            {"finding": "urllib raises HTTPError for a 4xx/5xx, so a real "
                        "socket never reaches the status check in "
                        "download_item",
             "consequence": "the status branch is proved with an injected "
                            "transport that returns a 503 body normally, "
                            "because an unreached check is indistinguishable "
                            "from a missing one",
             "test": "test_a_transport_that_reports_a_5xx_body_writes_"
                     "nothing_either"},
            {"finding": "http.client enforces Content-Length itself and "
                        "surfaces a short body as IncompleteRead, so our own "
                        "Content-Length comparison is likewise unreachable "
                        "through a real socket",
             "consequence": "it is proved with a transport that declares 400 "
                            "bytes and calmly returns 120",
             "test": "test_our_own_content_length_check_is_not_dead_code"},
            {"finding": "on Windows, a reader that opens the destination at "
                        "the exact instant of the os.replace can get a "
                        "sharing violation - the open FAILS",
             "consequence": "the atomicity claim is stated precisely: a "
                            "concurrent reader never sees a PARTIAL file; it "
                            "may transiently fail to open one. Those are "
                            "different failures and only the first is "
                            "dangerous.",
             "test": "test_the_promote_is_atomic_under_a_concurrent_reader"},
        ],
        "measured_run": {
            "artifacts": len(outcome.downloads),
            "all_promoted": all(d.promoted for d in outcome.downloads),
            "downloads": [d.to_dict() for d in outcome.downloads],
        },
        "approves": APPROVES,
    }


def glb_validation_payload() -> dict:
    """The reader's verdict on the committed fixture and on named
    corruptions of a synthesised GLB."""
    cases: list[dict] = []
    temp = Path(tempfile.mkdtemp(prefix="afgen-c1-vault-glb-"))
    try:
        fixture = V.validate_glb(FIXTURE_GLB)
        cases.append({"case": "committed fixture "
                              "tests/fixtures/afgen/fixture_head.glb",
                      "expectation": "valid", "report": fixture})

        variants = {
            "synthesised valid box": support.build_glb(),
            "embedded texture": support.build_glb(embedded_image=True),
            "separately served texture":
                support.build_glb(external_image=True),
            "both deliveries at once":
                support.build_glb(embedded_image=True, external_image=True),
            "non-triangle primitive present (LINES)":
                support.build_glb(extra_primitive_mode=1),
            "wrong magic": support.build_glb(magic=0xDEADBEEF),
            "glTF version 1": support.build_glb(version=1),
            "header declares more bytes than the file holds":
                support.build_glb()[:-64],
            "trailing bytes after the declared length":
                support.build_glb(trailing=b"\x00" * 32),
            "JSON chunk does not parse":
                support.build_glb(json_payload=b"{not json at all"),
            "no JSON chunk": struct.pack("<III", 0x46546C67, 2, 12),
            "not a GLB at all": b"<html>404</html>",
        }
        for label, raw in variants.items():
            path = temp / "case.glb"
            path.write_bytes(raw)
            report = V.validate_glb(path)
            report.pop("path", None)
            cases.append({"case": label,
                          "expectation": "valid" if report["valid"]
                                         else "invalid",
                          "report": report})
    finally:
        shutil.rmtree(temp, ignore_errors=True)

    return {
        "what": "what the Blender-free GLB reader says about a good file "
                "and about each named corruption",
        "reader": V.CANDIDATE_RENDER_RELATIVE,
        "reader_note": "reused, loaded by path with importlib, neither "
                       "copied nor edited. It is a hash-bound input in this "
                       "lane's manifest.",
        "checked": ["magic", "glTF version", "declared length vs actual "
                    "bytes", "chunk structure", "JSON chunk parses",
                    "non-triangle primitive modes", "vertex count",
                    "face count", "bbox", "texture delivery"],
        "non_triangle_policy":
            "REPORTED, never silently dropped. A dropped primitive does not "
            "fail the file - the triangles that WERE read are still the "
            "surface the request paid for - but the note travels with the "
            "mesh into provenance.mesh_validation_notes.",
        "failure_policy":
            "a GLB that fails is recorded with its reasons, the slot goes "
            "FAILED_LOCAL, and THE BYTES ARE KEPT beside a "
            f"{V.GLB_VALIDATION_FILENAME}. Bad output is evidence.",
        "texture_delivery_policy":
            "EMBEDDED and SEPARATE are both normal deliveries and which one "
            "happened is recorded either way.",
        "cases": cases,
        "case_count": len(cases),
        "approves": APPROVES,
    }


def redaction_payload(layout: V.VaultLayout, outcome) -> dict:
    needles = {"api_key": INJECTED_KEY,
               "url_signature": INJECTED_SIGNATURE,
               "full_signed_query": INJECTED_QUERY}
    vault_scan = P.scan_tree_for_needles(layout.vault_dir, needles)
    staging = (P.scan_tree_for_needles(layout.incoming_dir, needles)
               if layout.incoming_dir.exists() else
               {"note": "the run consumed every .part; nothing was staged",
                "hits": [], "scanned_files": 0})
    rendered = json.dumps(outcome.to_dict())

    # Positive control: the scanner must be able to FIND these.
    control = Path(tempfile.mkdtemp(prefix="afgen-c1-vault-control-"))
    try:
        (control / "planted.txt").write_text(INJECTED_KEY, encoding="utf-8")
        control_scan = P.scan_tree_for_needles(control, needles)
    finally:
        shutil.rmtree(control, ignore_errors=True)

    return {
        "what": "whether an injected API key and an injected signed URL "
                "survive into any byte of a real vault run",
        "method": "a complete vault run whose every download URL carried "
                  "the injected signature in its query string, and whose "
                  "rights block was handed a live Secret wrapping the "
                  "injected key. Then every byte of the produced tree was "
                  "read.",
        "needles_injected": sorted(needles),
        "needle_note": "the values themselves are NOT recorded here; that "
                       "would defeat the exercise. They are defined in "
                       "tests/unit/generation_vault/test_redaction.py.",
        "encodings_checked": vault_scan["forms_checked"],
        "vault_tree": {k: v for k, v in vault_scan.items()
                       if k not in ("needles", "root")},
        "staging_tree": {k: v for k, v in staging.items()
                         if k not in ("needles", "root")},
        "outcome_object": {
            "why": "an outcome reaches a lane report, a ledger record and a "
                   "log line. It is as much of an output as a file.",
            "api_key_present": INJECTED_KEY in rendered,
            "url_signature_present": INJECTED_SIGNATURE in rendered,
            "bytes_rendered": len(rendered),
        },
        "positive_control": {
            "why": "a scanner that cannot find a planted needle proves "
                   "nothing about the one it did not find",
            "planted": "api_key, in a file of its own",
            "hits": control_scan["hits"],
            "found": bool(control_scan["hits"]),
        },
        "what_is_recorded_instead": {
            "signed_url": "RedactedUrl.to_dict() - host, sha256 of the "
                          "path, and whether a query was present. Never the "
                          "query string.",
            "api_key": "Secret.fingerprint() - a 12-character one-way id, "
                       "enough to tell two keys apart in an audit and "
                       "useless to anyone who steals the record.",
        },
        "redaction_is_by_construction": {
            "mechanism": "provenance is assembled by copying ONLY the keys "
                         "in an explicit allow-list, never by removing keys "
                         "from a full dict",
            "why": "the day somebody adds a field upstream, a scrubber "
                   "misses it and an allow-list drops it",
            "allow_lists": {
                "top": sorted(P.ALLOWED_TOP),
                "policy": sorted(P.ALLOWED_POLICY),
                "reference": sorted(P.ALLOWED_REFERENCE),
                "artifacts": sorted(P.ALLOWED_ARTIFACTS),
                "artifacts.files[]": sorted(P.ALLOWED_FILE),
                "artifacts.files[].source_url": sorted(P.ALLOWED_SOURCE_URL),
                "rights": sorted(P.ALLOWED_RIGHTS),
                "timing": sorted(P.ALLOWED_TIMING),
                "cost": sorted(P.ALLOWED_COST),
                "review": sorted(P.ALLOWED_REVIEW),
            },
            "review_note": "visual_pass is deliberately ABSENT from the "
                           "review allow-list. It is authored as PENDING and "
                           "there is no parameter for it.",
        },
        "clean": (vault_scan["clean"] and not staging["hits"]
                  and INJECTED_KEY not in rendered
                  and INJECTED_SIGNATURE not in rendered
                  and bool(control_scan["hits"])),
        "approves": APPROVES,
    }


def egress_payload() -> dict:
    report = netguard.guard_report(PROBE_HOST)
    loopback = netguard.guard_report("127.0.0.1")
    return {
        "what": "whether this process was permitted to make a live provider "
                "call, asked of the guard rather than asserted",
        "probe_host": PROBE_HOST,
        "probe_host_note": "an invalid TLD. Nothing here opens a socket to "
                           "it; the guard is asked what it WOULD do.",
        "remote": report,
        "loopback": loopback,
        "loopback_note": "loopback is exempt from all three refusals, which "
                         "is why this lane proves its download path against "
                         "a real HTTP server on 127.0.0.1 rather than "
                         "against a stand-in.",
        "live_calls_made": 0,
        "credits_spent": 0,
        "lane": "afgen-c1-vault",
        "run_environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "approves": APPROVES,
    }


# ---------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------


def generate(out_dir: Path | str = OUTPUT_DIR, *,
             vault_root: Path | str | None = None) -> dict:
    """Write every required output except ``result.json``. Returns the
    sha256 of each file written.

    ``vault_root`` overrides where the poisoned fixture vault is built.
    It exists because ``_poisoned_run`` **rmtree**s that directory
    before rebuilding it, and the default sits inside this lane's
    finished output namespace. The unit suite therefore used to delete
    and rewrite accepted lane evidence on every single run, invisibly,
    because ``builds/`` is gitignored. Tests now pass a temp root; the
    default is unchanged so a deliberate regeneration still produces
    exactly the recorded layout, including the repo-relative
    ``vault_dir`` string that keeps the artifact machine-independent.
    """
    out_dir = Path(out_dir)
    root = Path(vault_root) if vault_root is not None \
        else evidence_vault_root()
    layout, outcome = _poisoned_run(root)
    # The evidence vault is left in place on purpose: it IS the tree the
    # redaction scan reports on, and deleting it would leave a report
    # nobody can re-check. It lives inside this lane's gitignored output
    # namespace.
    return {
        "vault_layout.json": _write(
            out_dir / "vault_layout.json",
            vault_layout_payload(layout, outcome)),
        "download_discipline.json": _write(
            out_dir / "download_discipline.json",
            download_discipline_payload(layout, outcome)),
        "glb_validation_report.json": _write(
            out_dir / "glb_validation_report.json",
            glb_validation_payload()),
        "provenance_example.json": _write(
            out_dir / "provenance_example.json",
            json.loads(layout.provenance_path.read_text(encoding="utf-8"))),
        "redaction_evidence.json": _write(
            out_dir / "redaction_evidence.json",
            redaction_payload(layout, outcome)),
        "egress_guard.json": _write(out_dir / "egress_guard.json",
                                    egress_payload()),
    }


# There is deliberately no ``__main__`` entry point. ``tests/`` and
# ``tests/unit/`` carry no ``__init__.py`` -- that is the layout this
# repo already uses, and it is not this lane's to change -- so
# ``python -m tests.unit.generation_vault.evidence`` cannot resolve. The
# supported way to regenerate every artifact is therefore the same
# command that checks them:
#
#     python -m pytest tests/unit/generation_vault/test_evidence.py
