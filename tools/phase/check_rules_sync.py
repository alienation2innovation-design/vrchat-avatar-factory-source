"""Rules sync checker (learning-loop E7 / M8): the rules register must not drift from the contracts.

  RP table  <->  contracts/pipeline/reference-panel-rules.json   (ids and presence, both ways)
  SR table  <->  contracts/pipeline/standing-rules.json          (ids both ways, plus verbatim text and evidence)

Exit 0 when in sync; otherwise exit 1 printing one line per drifted id.
Usage: python -m tools.phase.check_rules_sync [--register P] [--rp-json P] [--sr-json P]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTER = ROOT / "docs" / "sculpt-master" / "rules-register.md"
RP_JSON = ROOT / "contracts" / "pipeline" / "reference-panel-rules.json"
SR_JSON = ROOT / "contracts" / "pipeline" / "standing-rules.json"

_RP_ROW = re.compile(r"^\| (RP-[\w-]+) \|")
_SR_ROW = re.compile(r"^\| (SR-\d+) \| (.*) \| (.*) \|\s*$")


def parse_register(text: str):
    rp, sr = [], {}
    for line in text.splitlines():
        m = _RP_ROW.match(line)
        if m:
            rp.append(m.group(1))
            continue
        m = _SR_ROW.match(line)
        if m:
            sr[m.group(1)] = (m.group(2).strip(), m.group(3).strip())
    return rp, sr


def check(register: Path = REGISTER, rp_json: Path = RP_JSON, sr_json: Path = SR_JSON) -> list[str]:
    problems: list[str] = []
    rp_reg, sr_reg = parse_register(Path(register).read_text(encoding="utf-8"))
    rp_ids = [r["id"] for r in json.loads(Path(rp_json).read_text(encoding="utf-8"))["rules"]]
    for i in sorted(set(rp_reg) - set(rp_ids)):
        problems.append(f"{i}: in register, missing from reference-panel-rules.json")
    for i in sorted(set(rp_ids) - set(rp_reg)):
        problems.append(f"{i}: in reference-panel-rules.json, missing from register")
    for i in sorted({x for x in rp_reg if rp_reg.count(x) > 1}):
        problems.append(f"{i}: duplicated in register")
    if Path(sr_json).exists():
        sr_rows = {r["id"]: r for r in json.loads(Path(sr_json).read_text(encoding="utf-8"))["rules"]}
        for i in sorted(set(sr_reg) - set(sr_rows)):
            problems.append(f"{i}: in register, missing from standing-rules.json")
        for i in sorted(set(sr_rows) - set(sr_reg)):
            problems.append(f"{i}: in standing-rules.json, missing from register")
        for i in sorted(set(sr_reg) & set(sr_rows)):
            if (sr_rows[i]["text"].strip(), sr_rows[i]["evidence"].strip()) != sr_reg[i]:
                problems.append(f"{i}: text or evidence differs between register and standing-rules.json")
    else:
        problems.append(f"{sr_json}: standing-rules.json is missing")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", default=str(REGISTER))
    ap.add_argument("--rp-json", default=str(RP_JSON))
    ap.add_argument("--sr-json", default=str(SR_JSON))
    a = ap.parse_args(argv)
    problems = check(Path(a.register), Path(a.rp_json), Path(a.sr_json))
    for p in problems:
        print("DRIFT", p)
    print("rules sync:", "FAIL" if problems else "OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
