"""Apply the prescreen determinism rule (factory.avatar.prescreen_rule) to an existing torso job's board, seeding the store from a baseline job's judged panels.

    python -m tools.prescreen_rule_run --job v2-c007-rings --baseline v2-c007-bakeasm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.avatar import prescreen_rule as PR  # noqa: E402
from factory.supervisor import torso_job as TJ  # noqa: E402

STORE = REPO / "docs/r14/evidence/base-v1/candidate5/prescreen-panels.json"
KEYS = ["full_front", "full_back", "close_chest", "close_abdomen_navel", "close_obliques_left", "close_tail_socket"]


def panels_of(it):
    jd = TJ.jdir(it)
    st = json.loads((jd / "state.json").read_text("utf-8"))
    bd = Path(st["steps"]["board"]["result"]["dir"])
    return jd, {k: {"render": jd / "board_work/raw/cand_geo" / f"{k}.png", "image": bd / f"{k}.png"} for k in KEYS}, st, bd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--baseline", required=True)
    a = ap.parse_args(argv)
    store = PR.load_store(STORE)
    bjd, bpanels, bst, _ = panels_of(a.baseline)
    bv = bst["steps"]["prescreen"]["result"]["verdict"]
    seeded = PR.seed_candidate_level(store, bpanels, candidate=a.baseline, verdict=bv)
    jd, panels, st, bd = panels_of(a.job)
    header = TJ.prescreen_prompt([]).rsplit("Answer with at most 8 lines", 1)[0].replace("Files:\n", "")
    judge = PR.claude_panel_judge(header, {k: str(v["image"]) for k, v in panels.items()}, cwd=jd, add_dir=bd)
    res = PR.apply_rule(panels, store, judge, candidate=a.job)
    PR.save_store(STORE, store)
    out = {"job": a.job, "baseline": a.baseline, "baseline_verdict": bv, "seeded_panels": seeded, **res}
    ev = REPO / "docs/r14/evidence/base-v1/candidate5/torso-rings" / f"prescreen-rule-{a.job}.json"
    ev.write_text(json.dumps(out, indent=1, default=str), "utf-8")
    print(json.dumps({k: out[k] for k in ("verdict", "changed", "inherited", "blocking", "judge_noise")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
