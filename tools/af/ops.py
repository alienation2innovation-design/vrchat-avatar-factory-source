"""Factory operations from a shell: the same registry the MCP server exposes (factory/ops; docs/FACTORY-OPERATIONS.md).

    python -m tools.af.ops context --avatar lord-z [--region hands] [--repo PATH] [--json]
    python -m tools.af.ops preservation-verify --product lord-z --parent A.blend --successor B.blend --scope job.json
    python -m tools.af.ops finish-repair --job prepared-job.json [--avatar lord-z-ship-z4c] [--request-id ID]
    python -m tools.af.ops job-status --operation-id ID
    python -m tools.af.ops list
    python -m tools.af.ops handover --status
    python -m tools.af.ops handover --to studio --session <bridge session id> --by "<who>" --reason "<why>"       (terminal only: never a browser control)
    python -m tools.af.ops handover --recover forward|back --by "<who>" --reason "<why>" [--to terminal|studio --session <id>]
    python -m tools.af.ops handover --resolve <operation id> --product <product> --by "<who>" --reason "<why>"
    python -m tools.af.ops handover --resolve-request <studio request id> --by "<who>" --reason "<why>"

`handover` is NOT a registry operation (the MCP server and the Studio bridge do not offer it): it moves writable Lead ownership between interfaces (factory/ops/ownership.py).  It refuses
while any launch is in flight or of uncertain outcome; an interrupted handover blocks both holders until `--recover`.  It prints one JSON document; exit 0 only for TRANSFERRED / RECOVERED /
RESOLVED / a status read.

Every operation prints ONE envelope (af-operation-result/1) as JSON on stdout; `--json` prints it on one line.  Anything an underlying tool prints goes to stderr.
Exit 0 for OK / PENDING, 1 for REFUSED / FAILED / UNKNOWN, 2 for a usage error.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.ops import registry  # noqa: E402


def parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo", default=str(REPO_ROOT), help="the checkout whose records are read (default: this one)")
    common.add_argument("--json", action="store_true", help="print the envelope on one line")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="operation", required=True)
    sub.add_parser("list", parents=[common], help="the registered operations and their arguments")
    h = sub.add_parser("handover", parents=[common], help="move writable Lead ownership between the terminal and Studio (terminal only)")
    h.add_argument("--status", action="store_true", help="who holds ownership, a pending transfer, and what would block a handover now")
    h.add_argument("--to", choices=("terminal", "studio"), help="the receiving interface")
    h.add_argument("--session", help="the receiving interface's session id")
    h.add_argument("--recover", choices=("forward", "back"), help="finish or undo an INTERRUPTED handover")
    h.add_argument("--resolve", metavar="OPERATION_ID", help="explicitly dispose of a launch of uncertain outcome")
    h.add_argument("--product", help="the product of --resolve")
    h.add_argument("--resolve-request", metavar="REQUEST_ID", help="explicitly dispose of a Studio request that was accepted and never reached the launch step (never resubmitted)")
    h.add_argument("--by", help="who decides")
    h.add_argument("--reason", help="why")
    for op in registry.operations().values():
        s = sub.add_parser(op.name, parents=[common], help=op.summary)
        for a in op.args:
            flags = sorted({"--" + a.name, "--" + a.name.replace("_", "-")})
            s.add_argument(*flags, dest=a.name, required=a.required, help="%s (%s)" % (a.description, a.type))
    return p


def main(argv=None) -> int:
    args = vars(parser().parse_args(argv))
    name, repo, one_line = args.pop("operation"), args.pop("repo"), args.pop("json")
    if name == "list":
        ops = registry.operations()
        print(json.dumps([{**cap, "summary": ops[cap["operation"]].summary, "arguments": registry.json_schema(ops[cap["operation"]])} for cap in registry.capabilities()], indent=None if one_line else 1))
        return 0
    if name == "handover":
        return handover(repo, args, one_line)
    with contextlib.redirect_stdout(sys.stderr):
        doc = registry.call(repo, name, {k: v for k, v in args.items() if v is not None})
    print(json.dumps(doc, indent=None if one_line else 1, ensure_ascii=False))
    return 0 if doc["state"] in ("OK", "PENDING") else 1


def handover(repo, a, one_line=False) -> int:
    from factory.ops import ownership as OWN
    from tools.af import mission as MI
    if a.get("resolve_request"):
        doc = OWN.resolve_request(repo, a["resolve_request"], by=a.get("by"), reason=a.get("reason"))
    elif a.get("resolve"):
        doc = OWN.resolve_launch(repo, a.get("product"), a["resolve"], by=a.get("by"), reason=a.get("reason")) if a.get("product") else {"state": "REFUSED", "why": ["--resolve needs --product"]}
    elif a.get("recover"):
        doc = OWN.recover(repo, a["recover"], by=a.get("by"), reason=a.get("reason"), interface=a.get("to"), session=a.get("session"))
    elif a.get("to") and not a.get("status"):
        doc = OWN.hand_over(repo, to_interface=a["to"], to_session=a.get("session"), by=a.get("by"), reason=a.get("reason"))
    else:
        products = OWN._products(repo)
        own = OWN.lead_ownership(repo, interface="terminal", plan=False)
        doc = {"state": "STATUS", "holder": own["holder"], "coordinating_checkout": own["coordinating_checkout"], "transfer_pending": MI.transfer_pending(repo),
               "launches": OWN.launches(repo, products), "would_block_a_handover": OWN.handover_blockers(repo, products)}
    print(json.dumps(doc, indent=None if one_line else 1, ensure_ascii=False, default=str))
    return 0 if doc.get("state") in ("TRANSFERRED", "RECOVERED", "RESOLVED", "STATUS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
