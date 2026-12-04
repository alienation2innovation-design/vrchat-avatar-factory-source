"""Fail-closed evidence contract for autonomous region review."""
from __future__ import annotations

import hashlib
from pathlib import Path


AUTONOMOUS = "AUTONOMOUS_END_REVIEW"
PER_REGION = "PER_REGION"


def sha256(path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def second_judge_stub(*_args, **_kwargs) -> dict:
    return {"judge": "second-judge", "family": "UNCONFIGURED",
            "verdict": "UNAVAILABLE", "verdict_source": "stub"}


def aggregate(verdicts: list[dict]) -> str:
    if any(v.get("verdict") in ("FAIL", "PRESCREEN_FAIL") for v in verdicts):
        return "REJECTED"
    passes = {v.get("family") for v in verdicts
              if v.get("verdict") in ("PASS", "PRESCREEN_PASS") and v.get("family")}
    if len(passes) >= 2:
        return "APPROVED"
    if passes:
        return "JUDGED"
    return "UNAVAILABLE"


def verdict_problems(verdict: dict, *, candidate_sha256: str,
                     repo_root=None) -> list[str]:
    problems = []
    if verdict.get("by") != "automated_judge":
        return ["verdict is not by automated_judge"]
    if verdict.get("candidate_sha256") != candidate_sha256:
        problems.append("automated judge verdict is bound to different candidate bytes")
    if verdict.get("state") != "APPROVED":
        problems.append(f"automated judge state is {verdict.get('state')!r}, not APPROVED")
    judges = verdict.get("judges") or []
    if aggregate(judges) != "APPROVED":
        problems.append("two independent judge families did not concur")
    evidence = verdict.get("evidence") or {}
    for key in ("gate_table", "prescreen_log", "known_bad_control"):
        row = evidence.get(key) or {}
        if len(str(row.get("sha256", ""))) != 64 or not row.get("path"):
            problems.append(f"automated judge evidence {key} is not path+sha bound")
        elif repo_root is not None:
            path = Path(row["path"])
            if not path.is_absolute():
                path = Path(repo_root) / path
            if sha256(path) != row["sha256"]:
                problems.append(f"automated judge evidence {key} does not rehash")
    return problems
