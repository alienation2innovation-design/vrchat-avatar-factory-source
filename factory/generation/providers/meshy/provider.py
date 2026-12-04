"""The provider: a ``GenerationProvider`` and a ``RemoteDriver``.

WHY ``generate()`` REFUSES
-------------------------
``GenerationProvider.generate()`` is a **local, blocking** unit of
work: the runner owns a thread, the provider does the job inside one
Python call, and a crash loses at most some electricity. Every one of
those assumptions is false here. The work happens on somebody else's
machine, outlives our process, and **costs money**.

Calling ``generate()`` on this provider would therefore have to spend a
credit inside a call that never passed
:func:`~factory.generation.remote_contract.submit_refusals` — the one
gate this whole wave exists to put in front of a paid POST. So it
refuses, loudly and with the reason. The lifecycle for a hosted
generator is the :class:`~factory.generation.remote_contract.
RemoteDriver` seam below, driven by the ledger.

That refusal is a design decision, not an omission, and it is recorded
as one in the lane's ``result.json``.

SUBMIT IS THE ONLY METHOD THAT SPENDS
-------------------------------------
:meth:`MeshyProvider.submit` is attempted exactly once, never retried,
and every one of its three outcomes is a different type:

  * a receipt, when the vendor returned a task id we read in full;
  * :class:`SubmitRejected`, when the vendor gave a COMPLETE response
    declining the request — no task exists, and the ledger may decide
    to submit this slot again;
  * :class:`SubmissionOutcomeUnknown`, when no complete response came
    back. **We may have been charged.** This is a dead end for any
    automatic process.

A 200 whose task id we could not parse raises
:class:`SubmissionOutcomeUnknown`, not a protocol error. A task id we
did not manage to read is a task id we may still have paid for.

``list_recent`` RAISES
----------------------
Returning ``()`` when listing is unavailable is indistinguishable from
"you have no tasks", and a reconciler that read it as the latter would
license a duplicate payment. So every failure to list — unsupported,
non-2xx, unparseable — raises :class:`ListingUnavailable`. An empty
tuple is returned only for a complete, authoritative, genuinely empty
page.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from factory.generation.contracts import (
    GenerationMode,
    GenerationRefusal,
    GenerationRequest,
    GenerationResult,
    RefusalCode,
    Subject,
    utc_now,
)
from factory.generation.netguard import EgressRefused, guard_report
from factory.generation.provider import (
    Capabilities,
    GenerationProvider,
    ProviderContext,
)
from factory.generation.remote_contract import (
    Disposition as _DISPOSITION,
    DownloadItem,
    PreflightReport,
    RedactedUrl,
    RemoteTaskSnapshot,
    RequestPhase as _PHASE,
    SubmissionPlan,
    SubmissionReceipt,
)

from . import cuff_gate, licence, policies
from .endpoints import (
    API_HOST,
    DOCS_VERSION,
    Endpoint,
    MODEL_MESHY_7,
    MODEL_MESHY_71,
    MeshyProtocolError,
    balance_url,
    create_url,
    list_url,
    parse_balance,
    parse_create,
    parse_task,
    parse_task_list,
    retrieve_url,
    stream_url,
)
from .errors import ErrorReading, task_error_record
from .secret import MissingApiKey, api_key_present
from .stream import StreamOutcome, follow_stream
from .transport import Transport, TransportConfig

PROVIDER_NAME = "meshy"
PROVIDER_VERSION = "afgen-meshy-provider-0.1.0"

__all__ = [
    "PROVIDER_NAME", "PROVIDER_VERSION", "MeshyProvider",
    "ListingUnavailable", "SubmitRejected", "SubmissionOutcomeUnknown",
]


class ListingUnavailable(RuntimeError):
    """Recent tasks could not be listed.

    Raised — never softened into ``()`` — because an empty tuple is
    indistinguishable from "you have no tasks", and reconciliation is
    the only way out of ``SUBMISSION_OUTCOME_UNKNOWN``.
    """


class SubmitRejected(RuntimeError):
    """The vendor gave a complete response DECLINING the request.

    No task was created. Carries the :class:`~.errors.ErrorReading` so
    the ledger can tell a rate-limit rejection (safe to submit again)
    from a bad key (never).
    """

    def __init__(self, message: str, reading: ErrorReading) -> None:
        super().__init__(message)
        self.reading = reading

    @property
    def queue_full(self) -> bool:
        """The account's queue is full. NOT an error: hold the slot."""
        return self.reading.queue_full


class SubmissionOutcomeUnknown(RuntimeError):
    """A paid POST was sent and no complete response came back.

    **We may have been charged.** No automatic path leaves this
    condition; only an explicit reconciliation that consulted the
    remote may resolve it.
    """

    def __init__(self, message: str, reading: ErrorReading | None = None
                 ) -> None:
        super().__init__(message)
        self.reading = reading


class MeshyProvider(GenerationProvider):
    """The hosted provider. The only module allowed to know its name."""

    name = PROVIDER_NAME
    version = PROVIDER_VERSION
    model_ids = (MODEL_MESHY_7, MODEL_MESHY_71)
    provider_name = PROVIDER_NAME          # RemoteDriver's attribute

    def __init__(self, *, transport: Transport | None = None,
                 config: TransportConfig | None = None,
                 env: Mapping[str, str] | None = None,
                 endpoint: Endpoint = Endpoint.MULTI_IMAGE_TO_3D,
                 listing_supported: bool = True,
                 now_utc: Callable[[], str] | None = None) -> None:
        self.transport = transport if transport is not None else Transport(
            config=config, env=env)
        self.default_endpoint = Endpoint(endpoint)
        self.listing_supported = bool(listing_supported)
        self._now_utc = now_utc if now_utc is not None else utc_now
        self._env = env
        #: task id -> the endpoint it was created on. Populated by
        #: submit, and by the ledger when it resumes a slot.
        self._task_endpoints: dict[str, Endpoint] = {}

    # -- GenerationProvider -------------------------------------------

    @property
    def weights_digests(self) -> Mapping[str, str]:
        """Empty, and that is a fact rather than a gap.

        The model runs on the vendor's machines. There are no weight
        files on this disk to hash, so a candidate from this provider
        is pinned by artifact hash + task id + policy digest instead.
        """
        return {}

    @property
    def licence_key(self) -> str:
        return licence.LICENCE_KEY

    @property
    def commercial_use_cleared(self) -> bool:
        """False, and it stays False. See ``licence.py``."""
        return licence.COMMERCIAL_USE_CLEARED

    @property
    def usable_as_training_data(self) -> bool:
        """False because the clause was never read. NOT a finding."""
        return licence.USABLE_AS_TRAINING_DATA

    def capabilities(self) -> Capabilities:
        return Capabilities(
            modes=(GenerationMode.SINGLE_IMAGE, GenerationMode.MULTI_VIEW),
            subjects=(Subject.FULL_FIGURE, Subject.HEAD, Subject.HAND, Subject.ARM, Subject.CUFF),
            # Hosted: the card is the vendor's. This is a true statement
            # about THIS machine, not a claim that no GPU is involved.
            requires_gpu=False,
            max_candidates=1,
            required_vram_gb=0.0,
            # UNKNOWN. No live call has ever been made, so there is no
            # measured duration and 0 would be a lie.
            typical_seconds=None,
            produces_uv=True,
            produces_texture=True,
            # Hosted generation is NOT deterministic and must never be
            # described as such.
            deterministic=False,
        )

    def validate(self, request: GenerationRequest) -> list[str]:
        errors = super().validate(request)
        params = request.params_for(self.name)
        if params:
            policy_id = params.get("policy_id")
            if policy_id is not None and policy_id not in policies.POLICIES:
                errors.append(
                    f"params[{self.name!r}].policy_id={policy_id!r} names no "
                    f"defined request policy; defined policies are "
                    f"{', '.join(sorted(policies.POLICIES))}")
            elif policy_id is not None:
                chosen = policies.POLICIES[policy_id]
                if not chosen.callable_this_wave:
                    errors.append(
                        f"policy {policy_id!r} is DEFINED BUT NOT CALLABLE "
                        f"this wave")
                views = len(request.reference_pack.view_ids)
                if not chosen.min_images <= views <= chosen.max_images:
                    errors.append(
                        f"policy {policy_id!r} accepts {chosen.min_images}-"
                        f"{chosen.max_images} image(s); the reference pack "
                        f"declares {views}")
        return errors

    def generate(self, request: GenerationRequest,
                 ctx: ProviderContext) -> GenerationResult:
        """REFUSES. A hosted generation is not a blocking local call.

        See this module's docstring. Driving a paid, out-of-process,
        multi-day generation through ``generate()`` would spend a credit
        inside a call that never passed ``submit_refusals``.
        """
        raise GenerationRefusal([
            f"{self.name!r} is a HOSTED provider and does not implement the "
            f"local blocking generate() path. Its work happens on the "
            f"vendor's machines, outlives this process, and costs money, so "
            f"it is driven through the RemoteDriver seam (preflight / "
            f"submit / retrieve / stream / list_recent / download_plan) "
            f"under the ledger's spend gate. generate() would have to spend "
            f"a credit inside a call that never passed submit_refusals, "
            f"which is the one thing this wave exists to make impossible",
        ], RefusalCode.CAPABILITY_UNSUPPORTED)

    # -- RemoteDriver -------------------------------------------------

    def api_key_present(self) -> bool:
        return api_key_present(self._env)

    def remember_task(self, remote_task_id: str, endpoint: Endpoint) -> None:
        """Bind a task id to the endpoint it was created on.

        The ledger calls this when it resumes a slot from disk, so a
        retrieve after a reboot addresses the right path instead of
        falling back to this provider's default.
        """
        self._task_endpoints[str(remote_task_id)] = Endpoint(endpoint)

    def endpoint_for(self, remote_task_id: str) -> tuple[Endpoint, bool]:
        """``(endpoint, was_assumed)`` for a task id.

        Assuming is safe here and only here: a retrieve against the
        wrong endpoint is a free 404, never a charge.
        """
        known = self._task_endpoints.get(str(remote_task_id))
        if known is not None:
            return known, False
        return self.default_endpoint, True

    def resolve_policy(self, policy_id: str,
                       overrides: Mapping[str, Any] | None = None
                       ) -> dict[str, Any]:
        """The named policy, as the campaign layer asks for it.

        ADDED AT INTEGRATION. The campaign resolves a policy by calling
        ``driver.resolve_policy`` and refuses a provider that "exposes
        no policy catalogue"; this package published its catalogue as
        module functions instead, so the two never met. With a key
        present LIVE-1 would have refused on its first attempt.

        It also settles a duplicate the audit found: this module and the
        campaign each grew their own uppercase-to-slug mapping and they
        DISAGREED (``_`` here, ``-`` there). Both are legal slot ids, so
        neither was wrong, but two answers for a value that feeds the
        request fingerprint is the kind of drift that later makes one
        intended generation look like two. The provider owns its
        policies, so the provider answers, and ``slot_policy_id`` is
        returned here for the caller to prefer over its own.

        Refuses an unknown id rather than defaulting: inventing a policy
        body would put an unreviewed request behind a reviewed campaign.
        """
        found = policies.policy(policy_id)          # refuses if unknown
        if overrides:
            raise policies.PolicyViolation([
                "Meshy policy overrides are unsupported: they previously "
                "changed the recorded digest without changing the request. "
                "Use a named, reviewed policy with the intended fields"])
        record = found.record()
        body = dict(record)
        return {
            "policy_id": found.policy_id,
            "slot_policy_id": policies.slot_policy_id(found),
            "policy_version": found.version,
            "body": body,
            "source": "PROVIDER",
            "source_note": (
                f"{PROVIDER_NAME} policy catalogue, docs_version "
                f"{found.docs_version}"),
            "callable_this_wave": found.callable_this_wave,
            "projected_credits": found.projected_credits,
        }

    def preflight(self) -> PreflightReport:
        """Auth + reachability + balance. GENERATES NOTHING, SPENDS 0.

        Every refusal is REPORTED rather than raised: preflight is the
        diagnostic, and a preflight that explodes when the egress guard
        stops it tells an operator less than one that says so.
        """
        notes: list[str] = []
        fingerprint = None
        try:
            fingerprint = self.transport.api_key().fingerprint()
        except MissingApiKey as exc:
            notes.extend(exc.reasons)
            return PreflightReport(
                provider=self.name, reachable=False, authenticated=False,
                credit_balance=None, plan_context=licence.PLAN_CONTEXT,
                api_key_fingerprint=None, docs_version=DOCS_VERSION,
                notes=tuple(notes))

        try:
            outcome = self.transport.perform(
                method="GET",
                url=balance_url(self.transport.config.base_url),
                phase=_PHASE.PREFLIGHT)
        except EgressRefused as exc:
            notes.append("egress refused before any socket was opened")
            notes.extend(exc.reasons)
            return PreflightReport(
                provider=self.name, reachable=False, authenticated=False,
                credit_balance=None, plan_context=licence.PLAN_CONTEXT,
                api_key_fingerprint=fingerprint, docs_version=DOCS_VERSION,
                notes=tuple(notes))

        reachable = outcome.status is not None
        authenticated = bool(outcome.ok)
        balance = None
        if outcome.ok:
            try:
                balance = parse_balance(outcome.payload)
            except MeshyProtocolError as exc:
                notes.append(str(exc))
        else:
            notes.append(
                f"balance check returned status={outcome.status}, "
                f"disposition={outcome.disposition.value}")
            if outcome.reading.vendor_message:
                notes.append(f"vendor message: "
                             f"{outcome.reading.vendor_message}")
        notes.append("this call generated nothing and spent 0 credits")

        return PreflightReport(
            provider=self.name, reachable=reachable,
            authenticated=authenticated, credit_balance=balance,
            plan_context=licence.PLAN_CONTEXT,
            api_key_fingerprint=fingerprint, docs_version=DOCS_VERSION,
            notes=tuple(notes))

    def build_request(self, policy_id: str, images: Sequence[bytes], *,
                      extra: Mapping[str, Any] | None = None
                      ) -> dict[str, Any]:
        """The endpoint and body for one request, built by their owner.

        ADDED AFTER THE LIVE-1 POST-MORTEM. The campaign was inventing
        both: an endpoint key as ``f"{provider}:{mode}"`` and a payload
        of its own abstract shape. This provider knows neither, so the
        first real paid attempt was refused before any network call —
        and, because the ledger cannot tell a pre-network refusal from a
        POST that died mid-flight, that refusal burned the slot as
        SUBMISSION_OUTCOME_UNKNOWN.

        Nothing could catch it earlier: the local stand-in driver used
        by every test ignores both fields, so the mismatch was invisible
        until a real key made the real driver run.

        The fix is not a corrected string in the campaign, it is this
        seam: the side that owns the endpoints and the request schema
        builds the request, and the campaign carries it.

        Returns the payload ready to POST plus ``record``, the
        digests-and-sizes projection that is the ONLY part safe to write
        down — a data URI in a ledger is two megabytes of
        protected-character art in a git-adjacent file.
        """
        found = policies.policy(policy_id)
        built = policies.build_payload(found, list(images), extra=extra)
        return {
            "endpoint_key": built.endpoint.value,
            "payload": built.payload,
            "record": built.record(),
            "payload_bytes": built.payload_bytes,
            "policy_digest": built.policy_digest,
        }

    def validate_plan(self, plan: SubmissionPlan) -> list[str]:
        """Every reason this plan cannot be POSTed, WITHOUT posting it.

        Exactly the checks :meth:`submit` runs before it opens a socket,
        exposed so a caller can run them while the slot is still
        AUTHORIZED. A malformed plan then costs a refusal instead of a
        slot: it was the absence of this that turned a typo in an
        endpoint key into an unresolvable paid-attempt record.

        Pre-network by construction. It never touches the transport, so
        an empty list means "the request is well formed", never "the
        vendor will accept it" -- only the POST can answer that.
        """
        problems: list[str] = []
        try:
            endpoint = Endpoint(plan.endpoint_key)
        except ValueError:
            known = ", ".join(sorted(e.value for e in Endpoint))
            return [f"endpoint_key={plan.endpoint_key!r} names no endpoint "
                    f"this provider knows; known endpoints are {known}"]
        problems.extend(policies.payload_refusals(endpoint, plan.payload))
        if isinstance(plan.payload, Mapping):
            problems.extend(policies.preserve_policy_refusals(
                plan.slot.policy_id, endpoint,
                {key: value for key, value in plan.payload.items()
                 if key != "image_urls"}))
        # The cuff policy buys nothing without Gary's approved reference and an exact grant.
        problems.extend(cuff_gate.plan_refusals(plan))
        return problems

    def submit(self, plan: SubmissionPlan) -> SubmissionReceipt:
        """THE PAID CALL. Attempted once, ever. Never retried here."""
        try:
            endpoint = Endpoint(plan.endpoint_key)
        except ValueError:
            raise GenerationRefusal(
                [f"endpoint_key={plan.endpoint_key!r} names no endpoint this "
                 f"provider knows; refusing before any network call"],
                RefusalCode.INVALID_REQUEST) from None

        refusals = self.validate_plan(plan)
        if refusals:
            raise policies.PolicyViolation(refusals)

        outcome = self.transport.perform(
            method="POST", url=create_url(self.transport.config.base_url,
                                          endpoint),
            phase=_PHASE.SUBMIT, payload=dict(plan.payload))

        if outcome.disposition is _DISPOSITION.SUBMISSION_OUTCOME_UNKNOWN:
            raise SubmissionOutcomeUnknown(
                f"the paid submission for slot {plan.slot.slot_id!r} did not "
                f"return a complete response (status={outcome.status}, "
                f"transport_error={outcome.transport_error!r}). WE MAY HAVE "
                f"BEEN CHARGED. Do not submit again: reconcile by listing "
                f"the vendor's recent tasks",
                outcome.reading)

        if not outcome.ok:
            raise SubmitRejected(
                f"the vendor declined the submission for slot "
                f"{plan.slot.slot_id!r} with a complete response "
                f"(status={outcome.status}, "
                f"disposition={outcome.disposition.value}, "
                f"rate_limit={outcome.rate_limit.value}, "
                f"queue_full={outcome.queue_full}); no task was created",
                outcome.reading)

        try:
            remote_task_id = parse_create(outcome.payload)
        except MeshyProtocolError as exc:
            raise SubmissionOutcomeUnknown(
                f"the vendor returned {outcome.status} for slot "
                f"{plan.slot.slot_id!r} but no readable task id ({exc}). A "
                f"task id we could not read is a task id we may still have "
                f"been charged for",
                outcome.reading) from None

        receipt = SubmissionReceipt(
            remote_task_id=remote_task_id, submitted_utc=self._now_utc(),
            http_status=int(outcome.status), endpoint_key=endpoint.value)
        errors = receipt.check()
        if errors:
            raise SubmissionOutcomeUnknown(
                "the vendor's create response did not produce a valid "
                "receipt: " + "; ".join(errors), outcome.reading)
        self.remember_task(remote_task_id, endpoint)
        return receipt

    def retrieve(self, remote_task_id: str) -> RemoteTaskSnapshot:
        """Poll one task. Free and idempotent."""
        endpoint, _assumed = self.endpoint_for(remote_task_id)
        return self.retrieve_at(remote_task_id, endpoint)

    def retrieve_at(self, remote_task_id: str,
                    endpoint: Endpoint) -> RemoteTaskSnapshot:
        """Poll one task at a named endpoint. Free and idempotent."""
        outcome = self.transport.perform(
            method="GET",
            url=retrieve_url(self.transport.config.base_url,
                             Endpoint(endpoint), remote_task_id),
            phase=_PHASE.RETRIEVE)
        if not outcome.ok:
            raise MeshyProtocolError(
                f"could not retrieve task {remote_task_id!r}: "
                f"status={outcome.status}, "
                f"disposition={outcome.disposition.value}, "
                f"vendor_message={outcome.reading.vendor_message!r}")
        return parse_task(outcome.payload)

    def stream(self, remote_task_id: str, on_update: Any = None, *,
               silence_timeout: float | None = None
               ) -> RemoteTaskSnapshot | None:
        """Follow a task live. ``None`` means: go and poll."""
        snapshot, _outcome = self.stream_detail(
            remote_task_id, on_update, silence_timeout=silence_timeout)
        return snapshot

    def stream_detail(self, remote_task_id: str, on_update: Any = None, *,
                      silence_timeout: float | None = None
                      ) -> tuple[RemoteTaskSnapshot | None, StreamOutcome]:
        """:meth:`stream`, plus WHY it ended. A stream failure is never
        a task failure, so the reason is recorded rather than raised."""
        endpoint, _assumed = self.endpoint_for(remote_task_id)
        timeout = (silence_timeout if silence_timeout is not None
                   else self.transport.config.stream_silence_seconds)
        return follow_stream(
            self.transport,
            stream_url(self.transport.config.base_url, endpoint,
                       remote_task_id),
            on_update=on_update, silence_timeout=timeout)

    def follow(self, remote_task_id: str, on_update: Any = None, *,
               silence_timeout: float | None = None
               ) -> tuple[RemoteTaskSnapshot, StreamOutcome]:
        """Stream first, then poll. Both halves are free.

        This is the documented shape — SSE primary, polling fallback —
        implemented once so no caller has to remember that a stream
        that ends is not a task that failed.
        """
        snapshot, outcome = self.stream_detail(
            remote_task_id, on_update, silence_timeout=silence_timeout)
        if snapshot is not None:
            return snapshot, outcome
        polled = self.retrieve(remote_task_id)
        if on_update is not None:
            on_update(polled)
        return polled, outcome

    def list_recent(self, *, limit: int = 10
                    ) -> tuple[RemoteTaskSnapshot, ...]:
        """Recent tasks, newest first. RAISES when listing fails."""
        snapshots, _meta = self.list_recent_detail(limit=limit)
        return snapshots

    def list_recent_detail(self, *, limit: int = 10,
                           endpoint: Endpoint | None = None
                           ) -> tuple[tuple[RemoteTaskSnapshot, ...],
                                      dict[str, Any]]:
        """:meth:`list_recent`, plus the evidence that the page was
        complete and authoritative — which is what makes an EMPTY
        result safe to believe."""
        if not self.listing_supported:
            raise ListingUnavailable(
                f"{self.name!r} cannot list recent tasks in this "
                f"configuration. Raising rather than returning (), which "
                f"is indistinguishable from 'you have no tasks' and would "
                f"license a duplicate paid submission")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ListingUnavailable(
                f"limit must be an integer >= 1; got {limit!r}")

        target = Endpoint(endpoint) if endpoint is not None \
            else self.default_endpoint
        outcome = self.transport.perform(
            method="GET",
            url=list_url(self.transport.config.base_url, target,
                         page_num=1, page_size=limit,
                         sort_by="-created_at"),
            phase=_PHASE.LIST)
        if not outcome.ok:
            raise ListingUnavailable(
                f"listing recent tasks failed: status={outcome.status}, "
                f"disposition={outcome.disposition.value}, "
                f"vendor_message={outcome.reading.vendor_message!r}. "
                f"Raising rather than returning ()")
        try:
            snapshots = parse_task_list(outcome.payload)
        except MeshyProtocolError as exc:
            raise ListingUnavailable(
                f"the task list could not be read in full ({exc}). A list "
                f"we could only half-read is exactly as dangerous as no "
                f"list at all") from None
        meta = {
            "endpoint": target.value,
            "http_status": outcome.status,
            "complete": True,
            "authoritative": True,
            "returned": len(snapshots),
            "limit": int(limit),
            "empty_means": "the vendor completed a list request and "
                           "reported no tasks. This is the ONLY case in "
                           "which an empty result is safe to believe",
        }
        return snapshots[:limit], meta

    def download_plan(self, snapshot: RemoteTaskSnapshot
                      ) -> tuple[DownloadItem, ...]:
        """Every durable artifact this snapshot offers.

        A pure enumeration. It does NOT decide whether the assets have
        expired — that is a state transition to ``ASSETS_EXPIRED``,
        which costs new credits to recover from and is therefore the
        ledger's decision and ultimately a human's. See
        :meth:`assets_expired`.
        """
        assets = snapshot.assets if isinstance(snapshot.assets, Mapping) \
            else {}
        items: list[DownloadItem] = []

        for name, url in sorted((assets.get("model_urls") or {}).items()):
            if isinstance(url, RedactedUrl):
                items.append(DownloadItem(name=f"model.{name}", kind="mesh",
                                          url=url))
        for index, texture_set in enumerate(assets.get("texture_urls") or ()):
            for channel, url in sorted((texture_set or {}).items()):
                if isinstance(url, RedactedUrl):
                    items.append(DownloadItem(
                        name=f"texture.{index}.{channel}", kind="pbr",
                        url=url))
        for name, url in sorted((assets.get("thumbnail_urls") or {}).items()):
            if isinstance(url, RedactedUrl):
                items.append(DownloadItem(name=f"thumbnail.{name}",
                                          kind="thumbnail", url=url))
        for key, kind in (("thumbnail_url", "thumbnail"),
                          ("alpha_thumbnail_url", "thumbnail")):
            url = assets.get(key)
            if isinstance(url, RedactedUrl):
                items.append(DownloadItem(name=key, kind=kind, url=url))
        return tuple(items)

    @staticmethod
    def assets_expired(snapshot: RemoteTaskSnapshot,
                       now_ms: int) -> bool | None:
        """Has the vendor's retention window closed? ``None`` = UNKNOWN.

        UNKNOWN when the vendor reported no ``expires_at``. It is not
        read as "still valid": recovering from an expired asset costs
        new credits, so a guess in that direction spends money.
        """
        if snapshot.expires_ms is None:
            return None
        return int(now_ms) >= int(snapshot.expires_ms)

    # -- records ------------------------------------------------------

    def failure_record(self, snapshot: RemoteTaskSnapshot,
                       raw_task_error: Any = None) -> dict[str, Any]:
        """A FAILED task, with the vendor's words kept verbatim."""
        return {
            "remote_task_id": snapshot.remote_task_id,
            "state": snapshot.state.value,
            "raw_status": snapshot.raw_status,
            "consumed_credits": snapshot.consumed_credits,
            "task_error": task_error_record(raw_task_error) or {
                "verbatim": {
                    "type": snapshot.error_type,
                    "message": snapshot.error_message,
                    "code": snapshot.error_code,
                    "doc_url": None,
                },
                "documented_type": snapshot.error_type in
                                   ("invalid_input", "timeout",
                                    "service_unavailable", "server_error"),
                "documented_code": None,
                "our_reading": None,
                "reading_is_an_interpretation": True,
            },
        }

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base.update({
            "hosted": True,
            "docs_version": DOCS_VERSION,
            "api_host": API_HOST,
            "default_endpoint": self.default_endpoint.value,
            "weights_digests_empty_because": "the model runs on the "
                                             "vendor's machines; there "
                                             "are no weight files here "
                                             "to hash",
            "pinned_by": "artifact hash + remote task id + policy digest",
            "determinism": "hosted generation is NOT deterministic and "
                           "must never be described as such. Downstream "
                           "of the frozen .glb, determinism applies "
                           "normally",
            "produces_uv_basis": "the vendor returns PBR texture sets, "
                                 "which a mesh without UVs could not "
                                 "carry. This is an inference from the "
                                 "documented response shape, not a "
                                 "measurement",
            "local_generate": "REFUSES. See the module docstring",
            "plan_context": licence.plan_context_record(),
        })
        return base

    def egress_guard(self) -> dict[str, Any]:
        """The lane's ``egress_guard.json``: what stopped this process."""
        report = guard_report(API_HOST, allowed_hosts=(API_HOST,))
        report["provider"] = self.name
        report["docs_version"] = DOCS_VERSION
        report["choke_point"] = ("factory/generation/providers/meshy/"
                                 "transport.py :: Transport._open")
        report["loopback_is_exempt"] = ("every test in this lane proves "
                                        "its HTTP behaviour against a "
                                        "mock server on 127.0.0.1")
        return report
