"""The Unity MCP admission policy. Closed, typed, and per (tool, action).

WHY THIS IS NOT A CONFIGURATION FILE WITH A LIST OF NAMES. Two facts
read at the pinned commit `30d22075093d1d35dfb0091c1c7550e9ad948577`
make a name allow-list unable to express the boundary at all:

  * GROUP GATING IS CLIENT-SIDE. `tool_groups.py` documents its own
    mechanism as "Use manage_tools to activate/deactivate groups per
    session", so anything that can speak to the server can re-activate
    a group somebody disabled. A disabled group is a default.
  * THE TOOLS ARE VERB-DISPATCHED. `manage_gameobject` takes
    `action: Literal["create", "modify", "delete", "duplicate", ...]`,
    so admitting that NAME for inspection admits deletion under the
    same name.

Gary's ruling covers exactly this case -- "if upstream cannot enforce a
sufficiently small tool set, do not pretend configuration is a security
boundary" -- so admission is per `(tool, action)` PAIR, resolved through
a typed capability name, and there is no pass-through call anywhere.

AN UNVERIFIED VERB IS UNREACHABLE. Several capabilities the pilot will
eventually want are declared in the contract with
`action_verified: false`, because their verb has not been read from
primary source. `call_for` refuses them by name. Writing a plausible
verb would be a guess, and a guess is indistinguishable from a
measurement once the facade sends it.

THE INVENTORY REFUSES THE RUN, NOT THE CALL. `check_inventory` compares
what the server actually advertises against what this contract knows
about. An unexpected tool is not skipped and not ignored: it means the
server is not the build this policy was written against, and the whole
session refuses.

Nothing here starts a process, opens a socket, or touches Unity. This
module decides; `facade.py` acts, and may only act on what this returns.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = (REPO_ROOT / "contracts" / "unity" /
                 "unity-mcp-capabilities.json")

SCHEMA = "af-unity-mcp-capabilities/1"

#: The commit is the pin. A tag is a label and a label can be moved.
PINNED_COMMIT = "30d22075093d1d35dfb0091c1c7550e9ad948577"
PINNED_TAG = "v10.2.0"

#: Set before the server starts, and NOT relied upon as the boundary.
TELEMETRY_OFF_ENV = {
    "DISABLE_TELEMETRY": "true",
    "UNITY_MCP_DISABLE_TELEMETRY": "true",
    "MCP_DISABLE_TELEMETRY": "true",
}


class UnityMcpRefused(RuntimeError):
    """Every reason this session or call is refused, reported at once."""

    def __init__(self, refusals):
        self.refusals = tuple(str(reason) for reason in refusals)
        super().__init__("; ".join(self.refusals))


@dataclass(frozen=True)
class Capability:
    """One admitted `(tool, action)` pair, under a factory-owned name."""

    capability: str
    tool: str
    action: str | None
    action_verified: bool
    mutates: bool
    claim_not_evidence: bool
    why: str


@dataclass(frozen=True)
class Policy:
    """The closed admission decision. Data in, refusals out."""

    admission_mode: str
    pinned_commit: str
    pinned_tag: str
    allowed: dict
    unreachable: dict
    denied: dict
    telemetry: dict
    transport: dict

    # -------------------------------------------------------- one call

    def call_for(self, capability: str) -> tuple:
        """The ONE `(tool, action)` triple this capability may send.

        A capability that is unknown, unreachable or mutating raises.
        There is no argument by which a caller names a tool directly.
        """
        name = str(capability)
        if name in self.unreachable:
            row = self.unreachable[name]
            raise UnityMcpRefused([
                f"capability {name!r} is declared but UNREACHABLE: "
                f"{row.get('why_unreachable', 'its verb is unverified')}"])
        if name not in self.allowed:
            raise UnityMcpRefused([
                f"capability {name!r} is not admitted; the default is "
                f"CLOSED, so a capability nobody wrote down is refused "
                f"rather than passed through"])
        row = self.allowed[name]
        if not row.action_verified:
            raise UnityMcpRefused([
                f"capability {name!r} names an UNVERIFIED action; the "
                f"facade does not construct a call from a verb nobody "
                f"read from primary source"])
        if row.mutates:
            raise UnityMcpRefused([
                f"capability {name!r} mutates, and admission is "
                f"{self.admission_mode}; mutation is a separate reviewed "
                f"stage and is never enabled automatically"])
        return row.tool, row.action

    def refuse_tool(self, tool: str, action=None) -> None:
        """Refuse a raw `(tool, action)` pair that no capability admits.

        This is the guard the facade calls on anything it is asked to
        send. It is deliberately not the inverse of `denied`: a tool
        absent from BOTH lists is refused too, because the default is
        closed and an unknown tool is the most suspicious kind.
        """
        pair = [(row.tool, row.action) for row in self.allowed.values()]
        if (tool, action) in pair:
            return
        # THE ACTION-SPECIFIC MESSAGE COMES FIRST. `manage_editor` is
        # both admitted for one pair and denied as a name, and the
        # useful refusal is the one that says WHICH action was wrong
        # rather than the one that says the name is denied.
        if any(tool == admitted for admitted, _ in pair):
            raise UnityMcpRefused([
                f"{tool!r} is admitted only for actions "
                f"{sorted(a for t, a in pair if t == tool)!r}, and "
                f"{action!r} is not one of them; admission is per "
                f"(tool, action) pair because the tools are "
                f"verb-dispatched"])
        if tool in self.denied:
            raise UnityMcpRefused([
                f"{tool!r} is denied: {self.denied[tool]}"])
        raise UnityMcpRefused([
            f"{tool!r} is not in the allow-list and not in the deny-list; "
            f"the default is CLOSED, and a tool nobody has heard of is "
            f"refused rather than assumed harmless"])

    # ------------------------------------------------- the whole session

    def check_inventory(self, advertised) -> dict:
        """Compare the NEGOTIATED tool list against what is known.

        An unexpected tool refuses the RUN. It means the server is not
        the build this policy was written against, and a policy written
        against a different build is not a boundary at all.
        """
        seen = sorted({str(name) for name in advertised})
        known = set(self.denied) | {row.tool for row in self.allowed.values()}
        known |= {row.get("tool") for row in self.unreachable.values()
                  if row.get("tool")}

        unexpected = sorted(name for name in seen if name not in known)
        admitted = sorted(row.tool for row in self.allowed.values())
        missing = sorted(name for name in admitted if name not in seen)

        refusals = []
        if unexpected:
            refusals.append(
                f"the server advertises {len(unexpected)} tool(s) this "
                f"policy has never seen: {unexpected}. An unexpected tool "
                f"means this is not the build the policy was written "
                f"against, so the RUN is refused rather than the call")
        if missing:
            refusals.append(
                f"the server does not advertise admitted tool(s) "
                f"{missing}; a capability that cannot be exercised is not "
                f"a passing session")
        if refusals:
            raise UnityMcpRefused(refusals)

        return {
            "advertised_count": len(seen),
            "advertised": seen,
            "admitted_tools": admitted,
            "denied_present": sorted(n for n in seen if n in self.denied),
            "unexpected": [],
            "verdict": "INVENTORY_MATCHES_POLICY",
            "what_this_does_not_say": (
                "that the server honours the denials. It says only which "
                "names it advertised. Enforcement is this policy refusing "
                "to construct the call, never the server declining it"),
        }

    def check_server_identity(self, reported_commit, reported_tag=None
                              ) -> None:
        """Refuse a server that is not the pinned build."""
        refusals = []
        if str(reported_commit) != self.pinned_commit:
            refusals.append(
                f"the server reports commit {reported_commit!r} and the "
                f"pin is {self.pinned_commit!r}; the commit is the pin "
                f"because a tag can be moved")
        if reported_tag is not None and str(reported_tag) != self.pinned_tag:
            refusals.append(
                f"the server reports tag {reported_tag!r} and the pin is "
                f"{self.pinned_tag!r}")
        if refusals:
            raise UnityMcpRefused(refusals)


def load_policy(path=CONTRACT_PATH) -> Policy:
    """Read the contract. Every refusal reason comes from the data."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA:
        raise UnityMcpRefused([
            f"{path} is not an {SCHEMA} contract"])

    upstream = document["upstream"]
    allowed = {}
    for row in document["allowed"]:
        capability = Capability(
            capability=row["capability"],
            tool=row["tool"],
            action=row.get("action"),
            action_verified=bool(row.get("action_verified")),
            mutates=bool(row.get("mutates")),
            claim_not_evidence=bool(row.get("claim_not_evidence")),
            why=row.get("why") or row.get("why_no_action", ""),
        )
        if capability.mutates:
            raise UnityMcpRefused([
                f"capability {capability.capability!r} is listed under "
                f"`allowed` and declares mutates=true; read-only "
                f"admission cannot contain a mutating capability"])
        allowed[capability.capability] = capability

    unreachable = {row["capability"]: row
                   for row in document["declared_but_unreachable"]}
    denied = dict(document["denied"])

    # A tool may appear in BOTH lists only where the deny reason says
    # the NAME is denied while one specific pair is admitted --
    # manage_editor is that case. Anything else is a contract that
    # contradicts itself, which is not a boundary.
    overlap = sorted({row.tool for row in allowed.values()} & set(denied))
    for tool in overlap:
        if "denied as a name" not in str(denied[tool]).lower():
            raise UnityMcpRefused([
                f"{tool!r} is both allowed and denied, and the deny "
                f"reason does not say the NAME is denied while one pair "
                f"is admitted; a contract that contradicts itself is not "
                f"a boundary"])

    return Policy(
        admission_mode=document["admission_mode"],
        pinned_commit=upstream["commit"],
        pinned_tag=upstream["tag"],
        allowed=allowed,
        unreachable=unreachable,
        denied=denied,
        telemetry=document["telemetry"],
        transport=document["transport"],
    )
