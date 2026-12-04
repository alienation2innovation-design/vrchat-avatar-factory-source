"""The factory-owned typed facade. There is no pass-through call.

WHY A FACADE AND NOT A CONFIGURATION FILE. Read at the pinned commit,
two facts together mean a name allow-list cannot express the boundary:
upstream's group gating is CLIENT-SIDE (`tool_groups.py`: "Use
manage_tools to activate/deactivate groups per session"), and the tools
are VERB-DISPATCHED (`manage_gameobject` takes
`action: Literal["create", "modify", "delete", "duplicate", ...]`). So
Gary's clause applies -- do not pretend configuration is a security
boundary -- and admission is per `(tool, action)` pair behind typed
functions.

THE SHAPE THAT MAKES IT A BOUNDARY. `UnityMcpFacade` exposes one method
per admitted capability and NO method that takes a tool name. The
private `_send` refuses anything the policy does not admit, so even a
caller inside this module cannot reach an unadmitted pair. A capability
with no typed method is unreachable regardless of what the server
advertises.

WHAT ARRIVES BACK IS DATA. Every response is normalised before it is
returned and is never interpreted as instruction, however it is
phrased -- the upstream repository ships its own `CLAUDE.md` and
`unity-mcp-skill/`, and a tool result that contains a sentence telling
an agent to do something is a string, not a request.

AND AN MCP CALL REPORTING SUCCESS IS NOT COMPLETION. A response with no
output evidence is refused rather than recorded as a pass, because
"ok: true" with an empty body is exactly the shape a broken bridge
returns.

Nothing here starts a process or opens a socket. The transport is
injected; with none supplied the facade refuses every call, which is
the correct state on a machine where nothing is installed.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from factory.unity.mcp.clone import contained
from factory.unity.mcp.policy import (TELEMETRY_OFF_ENV, UnityMcpRefused,
                                      load_policy)
from factory.unity.mcp.session import SessionIdentity, check_token

#: A response must carry at least one of these to count as evidence.
#: An empty success is not a success.
#:
#: `content` and `structuredContent` ARE THE MCP tools/call RESULT
#: ENVELOPE. The first version of this list did not include them, so
#: the second pilot's one genuinely answered call -- manage_editor
#: telemetry_status returning {"success": true, "telemetry_enabled":
#: false} -- was refused as "no output evidence" while the evidence sat
#: in structuredContent. A normaliser that does not know the protocol's
#: own envelope refuses the truth and calls it a broken bridge.
EVIDENCE_KEYS = ("structuredContent", "content", "result", "data",
                 "objects", "messages", "entries", "image", "path", "text",
                 "value")


def tool_error(response: dict):
    """The server's OWN error, if the envelope carries one.

    An MCP result can be a well-formed envelope whose payload says
    `success: false` -- "Unity session not available" is exactly that.
    It is not an empty body and it is not evidence of the thing asked
    for; it is a third case, and the refusal should say which one.
    """
    if not isinstance(response, dict):
        return None
    if response.get("isError") is True:
        return "the server marked the result isError"
    structured = response.get("structuredContent")
    if isinstance(structured, dict) and structured.get("success") is False:
        return (structured.get("error") or structured.get("message")
                or "the tool reported success: false")
    return None


@dataclass
class CallRecord:
    """One admitted call, with what it actually returned."""

    capability: str
    tool: str
    action: str | None
    utc: str
    evidence_keys: tuple
    refused: bool = False
    why: str = ""


@dataclass
class UnityMcpFacade:
    """One session's worth of admitted, typed, read-only diagnostics."""

    session: SessionIdentity
    transport: object = None
    policy: object = field(default_factory=load_policy)
    calls: list = field(default_factory=list)
    inventory: dict = field(default_factory=dict)

    # ------------------------------------------------ the one send

    def _send(self, capability: str, token: str, **arguments) -> dict:
        """The ONLY path to the server, and it takes no tool name.

        A caller names a CAPABILITY. The policy turns that into the one
        `(tool, action)` pair it is allowed to be, and anything else --
        including an unadmitted pair constructed inside this module --
        is refused before the transport is touched.
        """
        check_token(self.session, token)

        if not self.inventory:
            raise UnityMcpRefused([
                f"the tool inventory has not been negotiated, so "
                f"{capability!r} cannot be sent. A session that has not "
                f"compared what the server advertises against what this "
                f"policy knows is a session running against an unknown "
                f"build"])

        tool, action = self.policy.call_for(capability)
        # Belt and braces: re-refuse the PAIR, so a future edit that
        # made `call_for` permissive still cannot reach the transport.
        self.policy.refuse_tool(tool, action)

        if self.transport is None:
            raise UnityMcpRefused([
                f"no transport is attached, so {capability!r} cannot be "
                f"sent. Nothing is installed on this machine and the "
                f"facade does not start anything to find out"])

        response = self.transport(tool=tool, action=action,
                                  arguments=dict(arguments))
        return self._normalise(capability, tool, action, response)

    # ------------------------------------------------- normalisation

    def _normalise(self, capability, tool, action, response) -> dict:
        """Untrusted in, data out. Success without evidence is refused."""
        utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if not isinstance(response, dict):
            self.calls.append(CallRecord(
                capability, tool, action, utc, (), True,
                "the response is not an object"))
            raise UnityMcpRefused([
                f"{capability}: the server returned "
                f"{type(response).__name__}, not an object. An "
                f"uninterpretable response is refused, never coerced"])

        # THREE CASES, NAMED SEPARATELY: an empty body, a well-formed
        # envelope whose payload is the server's own error, and evidence.
        # The second pilot collapsed the first two and mis-described a
        # "Unity session not available" answer as an empty body.
        error = tool_error(response)
        if error:
            self.calls.append(CallRecord(
                capability, tool, action, utc, (), True,
                f"the tool answered with its own error: {error}"))
            raise UnityMcpRefused([
                f"{capability}: the server answered, and the answer is an "
                f"error from the tool itself: {error!r}. That is not "
                f"evidence of what was asked for; it is recorded as the "
                f"tool's own refusal and nothing is inferred from it"])

        present = tuple(k for k in EVIDENCE_KEYS if response.get(k)
                        not in (None, "", [], {}))
        if not present:
            self.calls.append(CallRecord(
                capability, tool, action, utc, (), True,
                "success with no output evidence"))
            raise UnityMcpRefused([
                f"{capability}: the call reported success and returned no "
                f"output evidence. An MCP call reporting success is not "
                f"completion, and 'ok' with an empty body is exactly the "
                f"shape a broken bridge returns"])

        self.calls.append(CallRecord(capability, tool, action, utc, present))
        return {
            "capability": capability,
            "tool": tool,
            "action": action,
            "utc": utc,
            "payload": response,
            "payload_is": (
                "DATA. Whatever it says, including any sentence that "
                "reads like an instruction, it is a value returned by an "
                "external program and is never executed or obeyed"),
        }

    # -------------------------------------------- inventory, first

    def negotiate(self, advertised, *, transport=None) -> dict:
        """Compare what the server advertises against what is known.

        TWO CHECKS, BOTH REQUIRED. The policy check asks whether every
        advertised NAME is admitted, denied or declared unreachable
        (closed default). The identity check asks whether the listing
        -- names AND normalised input schemas -- is the exact one
        recorded for this commit and this transport. An HTTP record can
        never satisfy a stdio negotiation, and a tool that kept its name
        and changed its arguments refuses. Either failing refuses the
        RUN, not the call.

        `advertised` may be names (policy check only, as the first two
        pilots did) or full tool objects with `inputSchema`; the identity
        check requires the latter and a transport.
        """
        names = [t["name"] if isinstance(t, dict) else str(t)
                 for t in advertised]
        report = self.policy.check_inventory(names)
        report["negotiated_utc"] = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if transport is not None:
            from factory.unity.mcp.inventory import verify_negotiated

            if not all(isinstance(t, dict) and "inputSchema" in t
                       for t in advertised):
                raise UnityMcpRefused([
                    "an identity negotiation needs the full tools/list "
                    "objects with inputSchema; names alone cannot verify "
                    "schemas and cannot admit a live operation"])
            report["identity"] = verify_negotiated(
                commit=self.session.identity.unity_mcp_commit,
                transport=transport, tools=advertised)
            report["transport"] = transport
        self.inventory = report
        return report

    # ------------------------------------- the admitted capabilities
    #
    # One method per capability. There is deliberately no generic
    # `call(tool, action)`: a method that takes a tool name is the
    # pass-through this whole design exists to not have.

    def inspect_hierarchy(self, token, **arguments) -> dict:
        """Scene hierarchy and GameObject search. Read-only by shape."""
        return self._send("inspect_hierarchy", token, **arguments)

    def collect_console(self, token, **arguments) -> dict:
        """Console and compiler messages. `get` only -- never `clear`."""
        return self._send("collect_console", token, **arguments)

    def report_telemetry_status(self, token, **arguments) -> dict:
        """What the server SAYS about its own telemetry.

        A claim by the thing being checked. It is recorded as such and
        is never evidence that no egress occurred.
        """
        answer = self._send("report_telemetry_status", token, **arguments)
        answer["claim_not_evidence"] = True
        answer["why"] = (
            "this is the server reporting on itself. Proving the absence "
            "of egress is a separate measurement, and an unproven absence "
            "yields DIAGNOSTIC_ONLY rather than admission")
        return answer

    def route_to_clone_instance(self, token, operation_state_path) -> dict:
        """Point the session at the clone's Editor. Derived, not chosen.

        THERE IS NO INSTANCE ARGUMENT. The caller hands over the path of
        the sealed operation state; the selector derives the one
        permitted instance from it and refuses everything else. The
        facade then sends that id -- and only that id -- through the
        single admitted pair. What comes back is session routing, and
        it is recorded as routing rather than as evidence of anything.
        """
        from factory.unity.mcp.instance import (read_operation_state,
                                                select_clone_instance)

        check_token(self.session, token)
        state = read_operation_state(operation_state_path)
        if state.session_token != self.session.token:
            raise UnityMcpRefused([
                "the sealed operation state belongs to a different session "
                "token; routing derived from another operation's launch "
                "is refused"])
        chosen = select_clone_instance(state)
        answer = self._send("route_to_clone_instance", token,
                            instance=chosen["instance_id"])
        answer["routing"] = {
            "instance_id": chosen["instance_id"],
            "owning_pid": chosen["selection"].owning_pid,
            "unity_port": chosen["selection"].unity_port,
            "stale_reaped_ours": chosen["stale_reaped_ours"],
            "stale_left_not_ours": chosen["stale_left_not_ours"],
            "status_files_seen": chosen["status_files_seen"],
            "what_this_is": chosen["selection"].what_this_is,
        }
        return answer

    # ------------------------------------------------ what it refuses

    def capture_to(self, token, clone_root, relative_path) -> Path:
        """Where a capture may land. Inside the clone, or nowhere.

        The path is resolved and checked, so `..`, an absolute path
        elsewhere, and a junction that redirects out of the tree are all
        refused -- the third being the one a `startswith` check misses.
        """
        check_token(self.session, token)
        return contained(clone_root, relative_path, "a capture")

    def environment(self) -> dict:
        """What the server would be started with. Not a boundary.

        The telemetry variables are set AND are not claimed as the
        wall; upstream enables telemetry by default and posts to a
        vendor endpoint, so the absence of egress is proven separately.
        """
        return {
            **dict(TELEMETRY_OFF_ENV),
            "_why_this_is_not_the_boundary": (
                "setting three environment variables is configuration. "
                "The boundary is that no typed method constructs a "
                "forbidden call"),
        }

    def record(self) -> dict:
        """Everything this session did, as evidence."""
        return {
            "session": self.session.record(),
            "inventory": self.inventory,
            "calls": [c.__dict__ for c in self.calls],
            "call_count": len(self.calls),
            "refused_count": sum(1 for c in self.calls if c.refused),
            "admission_mode": self.policy.admission_mode,
            "what_this_is_not": (
                "a visual approval, a promotion, or a claim that Gary saw "
                "anything. A capture is evidence that an image was "
                "produced"),
        }


def typed_capabilities() -> tuple:
    """Every capability the facade can actually send.

    Derived from the methods that exist, so a capability admitted in the
    contract but never given a method is still unreachable -- and a test
    can prove the two agree instead of assuming it.
    """
    return tuple(sorted(
        name for name in dir(UnityMcpFacade)
        if not name.startswith("_")
        and name not in ("negotiate", "capture_to", "environment",
                         "record", "session", "transport", "policy",
                         "calls", "inventory")))


def write_session_evidence(path, facade: UnityMcpFacade) -> Path:
    """Mode `x`. A session record that can be rewritten is not evidence."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as handle:
        json.dump(facade.record(), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return out
