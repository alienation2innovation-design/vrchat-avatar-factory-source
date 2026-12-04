"""The ONE registry of factory operations.  The CLI (tools/af/ops.py) and the MCP server (tools/mcp/factory_ops_server.py) derive their argument schemas from it and both call `call()`,
so an operation, its checks and its refusals are the same thing on every transport.

An operation is a function `(repo, args: dict) -> envelope` registered by name with a typed argument declaration (name, type, required, description).  Types: string, integer, boolean, and
`json` (a JSON object, or a string naming a JSON file relative to the repo).  Every registration also STATES whether the operation can be resumed and whether it can be cancelled, and how or
why not (`resume`, `cancel`: (supported, text)); `capabilities()` is that table, and docs/FACTORY-OPERATIONS.md prints it."""
from __future__ import annotations

from collections import namedtuple

from factory.ops import envelope as E
from factory.ops import jobs as J

Arg = namedtuple("Arg", "name type required description")
Operation = namedtuple("Operation", "name summary args mutating resume cancel fn")

TYPES = ("string", "integer", "boolean", "json")
COMMON = (Arg("request_id", "string", False, "the caller's own key for this request: it is recorded beside the operation id in the executor's record and finds the same job again"),)
_REGISTRY = {}


def register(name, summary, args=(), *, mutating, resume, cancel):
    def deco(fn):
        for a in args:
            if a.type not in TYPES:
                raise ValueError("%s.%s: unknown argument type %r" % (name, a.name, a.type))
        for cap in (resume, cancel):
            if not (isinstance(cap, tuple) and len(cap) == 2 and isinstance(cap[0], bool) and str(cap[1]).strip()):
                raise ValueError("%s: resume and cancel are stated as (supported, how or why not)" % name)
        _REGISTRY[name] = Operation(name, summary, tuple(args) + COMMON, mutating, resume, cancel, fn)
        return fn
    return deco


def operations():
    """{name: Operation}, in registration order."""
    from factory.ops import operations as _ops  # noqa: F401  (registers on import)
    return dict(_REGISTRY)


def capabilities():
    """[{operation, mutating, resume{supported, how}, cancel{supported, how}}]: which operations can be resumed or cancelled, stated once."""
    return [{"operation": op.name, "mutating": op.mutating, "resume": {"supported": op.resume[0], "how": op.resume[1]}, "cancel": {"supported": op.cancel[0], "how": op.cancel[1]}} for op in operations().values()]


def json_schema(op):
    """The JSON Schema of an operation's arguments (the MCP `inputSchema`)."""
    kinds = {"string": {"type": "string"}, "integer": {"type": "integer"}, "boolean": {"type": "boolean"}, "json": {"type": ["object", "string"]}}
    return {"type": "object", "properties": {a.name: dict(kinds[a.type], description=a.description) for a in op.args}, "required": [a.name for a in op.args if a.required], "additionalProperties": False}


def coerce(op, raw):
    """(args, problems): `raw` typed against the declaration.  A CLI value arrives as a string; an MCP value arrives typed.  Unknown and missing arguments are problems, never guesses."""
    decl = {a.name: a for a in op.args}
    args, problems = {}, []
    for k, v in (raw or {}).items():
        a = decl.get(k)
        if a is None:
            problems.append("%s is not an argument of %s (it takes %s)" % (k, op.name, ", ".join(decl)))
        elif v is None:
            continue
        elif a.type == "integer":
            try:
                args[k] = int(v)
            except (TypeError, ValueError):
                problems.append("%s must be an integer" % k)
        elif a.type == "boolean":
            if isinstance(v, bool) or str(v).lower() in ("true", "false", "1", "0"):
                args[k] = v if isinstance(v, bool) else str(v).lower() in ("true", "1")
            else:
                problems.append("%s must be true or false" % k)
        elif a.type == "json":
            if isinstance(v, (dict, str)):
                args[k] = v
            else:
                problems.append("%s must be a JSON object or the path of a JSON file" % k)
        elif not isinstance(v, str):
            problems.append("%s must be a string" % k)
        else:
            args[k] = v
    problems += ["%s is required" % a.name for a in op.args if a.required and a.name not in args]
    return args, problems


def call(repo, name, raw=None, *, read_only=False):
    """Run one registered operation and return its envelope.  This is the only entry point of every transport.
    `read_only` is a property of the transport's surface: a mutating operation is then answered CAPABILITY_UNAVAILABLE, and the caller runs the SAME operation through a surface that has it."""
    raw = dict(raw or {})
    op = operations().get(name)
    op_id = J.operation_id(name, raw)
    if op is None:
        return E.make(name or "?", op_id, state="REFUSED", failure=E.failure("UNSUPPORTED", "no operation %r is registered (registered: %s)" % (name, ", ".join(operations()))),
                      summary="unsupported operation %s; nothing ran" % name)
    if read_only and op.mutating:
        return E.make(name, op_id, state="REFUSED", failure=E.failure("CAPABILITY_UNAVAILABLE", "%s changes state and this surface is read-only" % name),
                      next_permitted=[{"operation": name, "why": "run the same registered operation, with the same arguments and request_id, through the CLI: python -m tools.af.ops %s" % name}],
                      summary="%s is not available on this read-only surface; nothing ran" % name)
    args, problems = coerce(op, raw)
    if problems:
        return E.make(name, op_id, state="REFUSED", failure=E.failure("UNSUPPORTED", "; ".join(problems)), summary="%s was not called in a supported form; nothing ran" % name)
    try:
        doc = op.fn(repo, args)
    except Exception as exc:  # noqa: BLE001 - an operation's own bug is reported as INTERNAL, never as a pass and never as a traceback on the transport
        return E.make(name, op_id, state="FAILED", failure=E.failure("INTERNAL", "%s: %s" % (type(exc).__name__, exc)), summary="%s failed inside the operations layer; no result is claimed" % name)
    bad = E.validate(doc)
    if bad:
        return E.make(name, op_id, state="FAILED", failure=E.failure("INTERNAL", "the operation returned an invalid envelope: " + "; ".join(bad)), summary="%s returned an invalid result; no result is claimed" % name)
    return doc
