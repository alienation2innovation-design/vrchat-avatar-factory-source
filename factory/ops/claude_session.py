"""The native Claude Code session bridge: Studio talks to the UNMODIFIED installed `claude` CLI through its programmatic interface (print mode, stream-json in and out), signed in with
Claude.ai.  Credentials stay inside Claude Code: this module never reads a credential file, never sets or forwards a token, has no API-key path and no fallback of any kind.

BEFORE ANY MODEL DISPATCH (`eligibility`, re-checked on every submit):
  1. the executable exists (`claude` on PATH);
  2. no credential / provider override is in the environment (API key, auth token, OAuth token variable, base URL, Bedrock / Vertex / Foundry switches): present -> refused, no fallback;
  3. `claude auth status` says loggedIn, authMethod claude.ai, apiProvider firstParty, subscriptionType max, and the login has not expired (whitelisted, non-secret fields only);
  4. a fresh local browser observation establishes Usage credits OFF for the CLI's organization. Auth alone never establishes billing. The dated observation expires after at most
     four hours; missing, expired or different-account evidence refuses dispatch. Nothing here can enable credits. This is a UI observation, not a continuous billing API guarantee.
`--bare` is never used (it ignores the Claude.ai sign-in) and permission checks are never bypassed.

WHAT A REQUEST IS.  One submitted prompt = one `claude` process whose stdout goes straight to `<root>/<request id>.stream.jsonl`.  The process belongs to the bridge, not to a browser:
a reload or a lost connection changes nothing, and a reader resumes from its cursor (a line number).  The same request id never starts a second process.  State is DERIVED from that
stream and the recorded process identity (pid + creation time, as tools.af.mission does) -- there is no status field to go stale:
    RUNNING | WAITING_DECISION | DONE | ERROR | USAGE_EXHAUSTED | LOGIN_EXPIRED | CANCELLED | LOST
A permission prompt arrives as DATA (a pending decision) and waits for a person's answer; it is never answered automatically.  Usage exhaustion and an expired login END the request and
PRESERVE the session: the Claude session id is kept, a later request resumes it (`--resume`), and nothing is bought, enabled or rerouted.  A stream that reports paid overage in use is
stopped by the bridge's own monitor even with the browser closed. Cancellation interrupts, and if needed ends, ONLY the process this request recorded.
The stream-json message shapes handled here (init / control_request can_use_tool / control_response / rate_limit_event / result) follow the CLI's programmatic interface as documented; they
are exercised against a stub only and are UNVERIFIED against a live session until dispatch is enabled."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

SCHEMA = "af-claude-request/1"
AUTH_FIELDS = ("loggedIn", "authMethod", "apiProvider", "subscriptionType", "loginExpiresAt")
_OVERRIDE = re.compile(r"(API_KEY|AUTH_TOKEN|OAUTH_TOKEN|BASE_URL|BASEURL|API_BASE|API_PROVIDER|CUSTOM_HEADERS|BEDROCK|VERTEX|FOUNDRY|THIRD_PARTY)")
UNVERIFIED = "UNVERIFIED"
VERIFIED_OFF = "VERIFIED_OFF"
ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")


def env_overrides(env=None):
    """Names (never values) of environment variables that would route Claude Code away from the Claude.ai subscription.  The same rule Studio's own connection probe applies."""
    env = os.environ if env is None else env
    return sorted(k for k in env if k == "AWS_BEARER_TOKEN_BEDROCK" or (re.match(r"^(ANTHROPIC|CLAUDE)_", k) and _OVERRIDE.search(k)))


def find_executable(cmd=None):
    if cmd:
        return list(cmd)
    exe = shutil.which("claude")
    return [exe] if exe else None


def auth_status(cmd, env=None, timeout=20):
    """The whitelisted, non-secret fields of `claude auth status` ({ok, loggedIn, authMethod, apiProvider, subscriptionType, loginExpiresAt} or {ok: False, error}).  No model call."""
    try:
        r = subprocess.run(list(cmd) + ["auth", "status"], capture_output=True, text=True, timeout=timeout, env=env)
        doc = json.loads(r.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": "`claude auth status` gave no readable answer (%s)" % type(exc).__name__}
    if not isinstance(doc, dict) or not isinstance(doc.get("loggedIn"), bool):
        return {"ok": False, "error": "`claude auth status` did not report loggedIn"}
    org = doc.get("orgId")
    return {"ok": True, **{k: doc.get(k) for k in AUTH_FIELDS},
            "organization_sha256": hashlib.sha256(org.strip().lower().encode()).hexdigest() if isinstance(org, str) and org.strip() else None}


def extra_usage_state(path=None, organization_sha256=None, now=None):
    """Read a short-lived, independently observed billing setting, never an auth inference.

    The local receipt is written only after a person/authorized UI operator sees
    Usage credits OFF on the same organization displayed by `claude auth status`.
    This is a dated observation, not a live billing API or a tamper-proof credential.
    No HTTP endpoint creates it. Missing, changed-account or expired observations
    refuse dispatch. No account identifier or credential is exposed.
    """
    unknown = {"state": UNVERIFIED, "why": "Gary must confirm (or authorize observing) Usage credits OFF in Claude.ai for this CLI account. A fresh account-bound observation is required; auth status alone cannot verify billing."}
    if path is None or not organization_sha256:
        return unknown
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        observed, expires = doc["observed_at"], doc["expires_at"]
        now = time.time() if now is None else now
        invalidations = [json.loads(p.read_text(encoding="utf-8"))["detected_at"]
                         for p in Path(path).parent.glob("*.billing-invalidation.json")]
        valid = (doc.get("schema") == "af-billing-observation/1"
                 and doc.get("organization_sha256") == organization_sha256
                 and doc.get("usage_credits_enabled") is False
                 and isinstance(observed, (int, float)) and isinstance(expires, (int, float))
                 and observed <= now < expires and 0 < expires - observed <= 4 * 3600
                 and all(observed > invalidated for invalidated in invalidations)
                 and bool(doc.get("verified_by"))
                 and doc.get("source_url") in ("https://claude.ai/new#settings/usage", "https://claude.ai/settings/usage"))
    except (OSError, ValueError, TypeError, KeyError):
        return unknown
    if not valid:
        return unknown
    return {"state": VERIFIED_OFF, "verification": "browser_observation", "observed_at": observed, "expires_at": expires,
            "why": "Usage credits was observed OFF on this CLI organization. This expires after four hours and is not a continuous billing API check."}


def eligibility(cmd=None, env=None, extra_usage=None, now=None, billing_path=None):
    """{executor, overrides[], auth{}, extra_usage{}, subscription_eligible, dispatch_enabled, problems[{code, detail}]}.  `dispatch_enabled` needs every check; nothing falls back."""
    out = {"executor": None, "overrides": env_overrides(env), "auth": None, "extra_usage": extra_usage_state(), "subscription_eligible": False, "dispatch_enabled": False, "problems": []}
    exe = find_executable(cmd)
    if exe is None:
        out["problems"].append({"code": "MISSING_EXECUTOR", "detail": "no `claude` executable is on PATH: Claude Code is not installed for this user, or not reachable from this process"})
        return out
    out["executor"] = Path(exe[-1]).name
    if out["overrides"]:
        out["problems"].append({"code": "PROVIDER_OVERRIDE", "detail": "credential / provider environment overrides are set (%s): the subscription route is not certain, so nothing is dispatched and nothing falls back" % ", ".join(out["overrides"])})
    auth = out["auth"] = auth_status(exe, env)
    out["extra_usage"] = extra_usage() if extra_usage is not None else extra_usage_state(billing_path, auth.get("organization_sha256"), now)
    if not auth.get("ok"):
        out["problems"].append({"code": "AUTH_UNKNOWN", "detail": auth.get("error")})
    elif not auth["loggedIn"]:
        out["problems"].append({"code": "LOGIN_EXPIRED", "detail": "Claude Code is not signed in: sign in again with `claude auth login` (Claude.ai). The session and its requests are kept"})
    else:
        want = {"authMethod": "claude.ai", "apiProvider": "firstParty", "subscriptionType": "max"}
        wrong = ["%s is %s, not %s" % (k, auth.get(k), v) for k, v in want.items() if auth.get(k) != v]
        if wrong:
            out["problems"].append({"code": "NOT_SUBSCRIPTION", "detail": "the sign-in is not the Claude.ai Max subscription (%s): nothing is dispatched" % "; ".join(wrong)})
        exp = auth.get("loginExpiresAt")
        if exp is not None and _expired(exp, now):
            out["problems"].append({"code": "LOGIN_EXPIRED", "detail": "the Claude.ai login expired; sign in again with `claude auth login`. The session and its requests are kept"})
    out["subscription_eligible"] = not out["problems"]
    if out["extra_usage"].get("state") != VERIFIED_OFF:
        out["problems"].append({"code": "EXTRA_USAGE_UNVERIFIED", "detail": out["extra_usage"].get("why") or "paid extra usage is not established as off"})
    out["dispatch_enabled"] = not out["problems"]
    return out


def _expired(value, now=None):
    now = time.time() if now is None else now
    try:
        if isinstance(value, (int, float)) or str(value).isdigit():
            t = float(value)
            t = t / 1000.0 if t > 1e11 else t                             # epoch milliseconds or seconds
        else:
            t = datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return False                                                      # an unreadable expiry is not read as expired; loggedIn already decided
    return t <= now


class Refused(Exception):
    def __init__(self, code, detail, eligibility=None):
        super().__init__(detail)
        self.code, self.detail, self.eligibility = code, detail, eligibility


class Sessions:
    """The requests of one bridge, kept under `root` (the canonical builds tree: <builds>/_studio/claude).  `cmd`, `env` and `extra_usage` are the test seams; production passes none."""

    def __init__(self, root, cmd=None, env=None, extra_usage=None, read_only_repo=None, ownership_check=None, single_flight=False):
        self.root, self.cmd, self.env, self.extra_usage = Path(root), cmd, env, extra_usage
        self.read_only_repo, self.ownership_check = read_only_repo, ownership_check
        self.prepared_bridge_url, self.prepared_sha256, self.prepared_subject, self.prepared_check = None, None, None, None
        self.single_flight, self._submit_lock = single_flight, threading.Lock()
        self._live = {}                                                   # request id -> the Popen this process started (its stdin is the decision channel)

    def status(self):
        return {**eligibility(self.cmd, self.env, self.extra_usage, billing_path=self.root / "billing-observation.json"),
                "execution_scope": "prepared_factory_operation" if self.prepared_sha256 else ("read_only_factory" if self.read_only_repo else "native"), "selection_binding": "candidate-hash/1"}

    def _f(self, request_id, suffix):
        if not ID.match(str(request_id)):
            raise Refused("BAD_REQUEST", "a request id is letters, digits, dot, dash or underscore")
        return self.root / ("%s.%s" % (request_id, suffix))

    def argv(self, exe, resume=None, mcp_config=None, subject=None):
        """The command line of one request: print mode, stream-json both ways, permission prompts answered by the host (this bridge, relaying a person's answer).  Never --bare; nothing bypassed."""
        a = list(exe) + ["-p", "--output-format", "stream-json", "--input-format", "stream-json", "--verbose", "--permission-prompts", "host"]
        a += ["--permission-mode", "manual", "--permission-prompt-tool", "stdio"]
        a += ["--resume", resume] if resume else []
        if self.read_only_repo:
            repo = Path(self.read_only_repo)
            config = {"mcpServers": {"factory": {"command": sys.executable,
                       "args": [str(repo / "tools/mcp/factory_ops_server.py"), "--repo", str(repo), "--read-only"]}}}
            if subject is not None:
                config["mcpServers"]["factory"]["args"] += ["--subject", json.dumps(subject)]
            if self.prepared_sha256:
                if not self.prepared_bridge_url:
                    raise Refused("PREPARED_UNAVAILABLE", "the prepared operation requires its running localhost bridge")
                config["mcpServers"]["factory"]["args"] += ["--bridge-url", self.prepared_bridge_url, "--prepared-sha256", self.prepared_sha256]
            a += ["--restricted", "--tools", "", "--strict-mcp-config", "--mcp-config", json.dumps(config),
                  "--settings", json.dumps({"disableAllHooks": True}), "--effort", "low"]
        elif mcp_config:
            a += ["--mcp-config", str(mcp_config), "--strict-mcp-config"]
        return a

    def submit(self, request_id, prompt, resume=None, cwd=None, mcp_config=None, subject=None):
        with self._submit_lock:
            return self._submit(request_id, prompt, resume, cwd, mcp_config, subject)

    def _submit(self, request_id, prompt, resume=None, cwd=None, mcp_config=None, subject=None):
        """Start ONE request, or return the state of the request this id already names.  Raises Refused (with the eligibility) when dispatch is not enabled; nothing is launched then."""
        rec_path = self._f(request_id, "request.json")
        digest = hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()
        if self.prepared_sha256:
            try:
                if subject != self.prepared_subject or self.prepared_check is None:
                    raise ValueError("native selection differs from the prepared operation's exact candidate")
                self.prepared_check(subject)
            except (OSError, ValueError) as exc:
                raise Refused("WRONG_CANDIDATE", str(exc)) from exc
        if rec_path.is_file():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            if rec.get("prompt_sha256") != digest or rec.get("subject") != subject or rec.get("resume") != resume or rec.get("prepared_sha256") != self.prepared_sha256:
                raise Refused("REQUEST_ID_REUSED", "request %s was already submitted with a different prompt, selection or session" % request_id)
            return self.state(request_id)                                 # a duplicate: the same request, nothing relaunched
        if subject is not None:
            from factory.ops.selection import resolve
            try:
                if not self.read_only_repo:
                    raise ValueError("selected requests require a bound factory checkout")
                resolve(self.read_only_repo, subject)
            except ValueError as exc:
                raise Refused("WRONG_CANDIDATE", str(exc)) from exc
        if self.single_flight:
            from tools.af.mission import alive
            for p in self.root.glob("*.request.json"):
                try:
                    rec = json.loads(p.read_text(encoding="utf-8"))
                    pending = rec.get("state") == "PREPARED" or alive(rec.get("owner"))
                except (OSError, ValueError):
                    pending = True
                if pending:
                    raise Refused("REQUEST_ACTIVE", "an existing coordinator request is still active or uncertain; reconnect to it before starting another")
        el = self.status()
        if not el["dispatch_enabled"]:
            first = el["problems"][0]
            raise Refused(first["code"], first["detail"], el)
        exe = find_executable(self.cmd)
        self.root.mkdir(parents=True, exist_ok=True)
        with open(rec_path, "x", encoding="utf-8", newline="\n") as fh:   # exclusive: two submitters of one id cannot both start a process
            json.dump({"schema": SCHEMA, "request_id": request_id, "prompt_sha256": digest, "resume": resume, "subject": subject, "prepared_sha256": self.prepared_sha256, "state": "PREPARED"}, fh)
        out = open(self._f(request_id, "stream.jsonl"), "wb")
        err = open(self._f(request_id, "stderr.log"), "wb")
        try:
            proc = subprocess.Popen(self.argv(exe, resume, mcp_config, subject), stdin=subprocess.PIPE, stdout=out, stderr=err, cwd=str(cwd) if cwd else None, env=self.env)
        except OSError as exc:
            rec_path.write_text(json.dumps({"schema": SCHEMA, "request_id": request_id, "prompt_sha256": digest,
                                           "resume": resume, "subject": subject, "prepared_sha256": self.prepared_sha256, "state": "LAUNCH_FAILED", "error": type(exc).__name__}), encoding="utf-8")
            raise Refused("LAUNCH_FAILED", "native Claude process could not start (%s); no request is running" % type(exc).__name__) from exc
        finally:
            out.close()
            err.close()
        from tools.af.mission import ident
        rec = {"schema": SCHEMA, "request_id": request_id, "prompt_sha256": digest, "resume": resume, "subject": subject, "prepared_sha256": self.prepared_sha256, "owner": ident(proc.pid), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        rec_path.write_text(json.dumps(rec), encoding="utf-8", newline="\n")
        self._live[request_id] = proc
        self._send(request_id, {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": str(prompt)}]}})
        threading.Thread(target=self._monitor, args=(request_id, proc), daemon=True).start()
        return self.state(request_id)

    def _monitor(self, request_id, proc):
        """Own process lifecycle even when every browser is closed. No new request/retry."""
        while proc.poll() is None:
            try:
                if self.ownership_check is not None and not self.ownership_check():
                    self.cancel(request_id, grace=0)
                    return
                st = self.state(request_id)
                if st["state"] in ("DONE", "ERROR", "USAGE_EXHAUSTED", "LOGIN_EXPIRED"):
                    if proc.stdin and not proc.stdin.closed:
                        proc.stdin.close()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                    return
            except Exception:  # lost safety check must not leave an unobserved worker running
                if proc.poll() is None:
                    proc.terminate()
                return
            time.sleep(0.2)

    def _send(self, request_id, message):
        proc = self._live.get(request_id)
        if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdin.closed:
            return False
        try:
            proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            proc.stdin.flush()
            return True
        except OSError:
            return False

    def _lines(self, request_id):
        p = self._f(request_id, "stream.jsonl")
        out = []
        if p.is_file():
            for raw in p.read_bytes().split(b"\n")[:-1]:
                if raw.strip():
                    try:
                        out.append(json.loads(raw.decode("utf-8", "replace")))
                    except ValueError:
                        out.append({"type": "unparsed", "text": raw.decode("utf-8", "replace")[:400]})
        return out

    def _answers(self, request_id):
        p = self._f(request_id, "decisions.jsonl")
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []

    def events(self, request_id, after=0, limit=200):
        """{events[{cursor, event}], next_after, state}: the stream from line `after` on.  Reading is idempotent; a reconnecting reader passes the cursor it last saw."""
        lines = self._lines(request_id)
        after = max(0, int(after or 0))
        page = lines[after:after + limit]
        return {"request_id": request_id, "events": [{"cursor": after + i + 1, "event": e} for i, e in enumerate(page)], "next_after": after + len(page), "state": self.state(request_id)}

    def state(self, request_id):
        """The request's state, derived now from its stream, its recorded answers and whether the process it recorded is still that process."""
        rec_path = self._f(request_id, "request.json")
        if not rec_path.is_file():
            raise Refused("NO_SUCH_REQUEST", "no request %s is recorded" % request_id)
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        lines, answers = self._lines(request_id), self._answers(request_id)
        from tools.af.mission import alive
        live = self._live.get(request_id)
        running = (live.poll() is None) if live is not None else alive(rec.get("owner"))
        sid = next((e.get("session_id") for e in lines if e.get("session_id")), None) or rec.get("resume")
        answered = {a.get("decision_id") for a in answers}
        pending = [{"decision_id": e.get("request_id"), "kind": (e.get("request") or {}).get("subtype"), "tool": (e.get("request") or {}).get("tool_name"), "input": (e.get("request") or {}).get("input")}
                   for e in lines if e.get("type") == "control_request" and (e.get("request") or {}).get("subtype") == "can_use_tool" and e.get("request_id") not in answered]
        limits = [e.get("rate_limit_info") or {} for e in lines if e.get("type") == "rate_limit_event"]
        result = next((e for e in reversed(lines) if e.get("type") == "result"), None)
        text = json.dumps(result)[:2000].lower() if result else ""
        out = {"request_id": request_id, "claude_session_id": sid, "cursor_end": len(lines), "pending_decisions": pending if running else [], "usage": limits[-1] if limits else None,
               "running": running, "owned_by_this_process": live is not None, "cancel_requested": any(a.get("cancel") for a in answers), "detail": None}
        if any(x.get("isUsingOverage") for x in limits):
            try:
                with self._f(request_id, "billing-invalidation.json").open("x", encoding="utf-8") as fh:
                    json.dump({"request_id": request_id, "detected_at": time.time(), "reason": "stream reported isUsingOverage"}, fh)
            except FileExistsError:
                pass
            if live is not None and live.poll() is None:                  # paid overage is in use: end this request now, whatever else it was doing
                live.terminate()
                out["running"] = False
            out.update(state="ERROR", detail="the stream reported paid overage in use: the request was stopped; nothing further is dispatched until Gary has reviewed the account's extra-usage setting")
        elif any(x.get("status") == "rejected" for x in limits) or (result and result.get("is_error") and re.search(r"usage limit|rate limit|limit reached", text)):
            reset = next((x.get("resetsAt") for x in reversed(limits) if x.get("resetsAt")), None)
            out.update(state="USAGE_EXHAUSTED", detail="the subscription allowance is used up%s. The session is kept and can be resumed after the reset; nothing was bought, enabled or rerouted"
                       % ((" (Claude reports a reset at %s)" % reset) if reset else ""))
        elif result and result.get("is_error") and re.search(r"authenticat|oauth|unauthorized|\b401\b|log ?in", text):
            out.update(state="LOGIN_EXPIRED", detail="Claude Code reported an authentication failure: sign in again with `claude auth login`. The session is kept and can be resumed")
        elif out["cancel_requested"] and not running:
            out.update(state="CANCELLED", detail="cancelled at its owner's request; the session is kept")
        elif result:
            out.update(state="ERROR" if result.get("is_error") else "DONE", detail=(str(result.get("result") or result.get("subtype") or "")[:300] or None))
        elif running:
            out.update(state="WAITING_DECISION" if pending else "RUNNING")
        else:
            out.update(state="LOST", detail="the process ended without a result; the session %s is kept and can be resumed" % (sid or "(no session id was reported)"))
        return out

    def decide(self, request_id, decision_id, behavior, message=None):
        """Deliver a PERSON's answer to one pending permission prompt.  Only allow or deny; only a prompt that is pending; only through the process this bridge started."""
        if behavior not in ("allow", "deny"):
            raise Refused("BAD_REQUEST", "a decision is allow or deny")
        st = self.state(request_id)
        if decision_id not in [d["decision_id"] for d in st["pending_decisions"]]:
            raise Refused("NO_SUCH_DECISION", "decision %s is not pending on request %s" % (decision_id, request_id))
        response = {"behavior": behavior} if behavior == "allow" else {"behavior": "deny", "message": str(message or "denied in Studio")}
        if not self._send(request_id, {"type": "control_response", "response": {"subtype": "success", "request_id": decision_id, "response": response}}):
            raise Refused("DECISION_CHANNEL_LOST", "this bridge process does not hold the request's input channel (it was restarted): the prompt cannot be answered; cancel or let the request end, then resume the session")
        with open(self._f(request_id, "decisions.jsonl"), "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"decision_id": decision_id, "behavior": behavior, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        return self.state(request_id)

    def cancel(self, request_id, grace=5.0):
        """Stop THIS request: an interrupt through its own input channel, then -- only if it is still the process this request recorded -- its end.  Returns the acknowledged state."""
        st = self.state(request_id)
        if not st["running"]:
            return st
        with open(self._f(request_id, "decisions.jsonl"), "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"cancel": True, "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        proc = self._live.get(request_id)
        if proc is None:
            st = self.state(request_id)
            st["detail"] = "cancel recorded, but this bridge process did not start the request and will not end a process it does not own; it stops at its own end"
            return st
        self._send(request_id, {"type": "control_request", "request_id": "cancel-%s" % request_id, "request": {"subtype": "interrupt"}})
        end = time.time() + grace
        while proc.poll() is None and time.time() < end:
            time.sleep(0.05)
        if proc.poll() is None:
            proc.terminate()                                              # exactly the process this request started, nothing else
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        return self.state(request_id)
