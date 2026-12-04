# tools/af/preserve_template.py
"""The neutral template's review verbs.

  request  --receipt <manifest>.receipt.json --out <review dir> --result <inspect-result.json>
           files the hash-bound visual request through the component review
           transaction and prints the exact ceremony command Gary runs
  status   the template review's own reader (never the component board)
  approved --manifest <path>
           asks the visual resolver and nothing else; exit 1 on refusal

No verb here approves anything. The answer is typed by Gary at his own
console through `af-avatar.cmd record-visual-decision --interactive`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from factory.preserve import refusals, template, templatereview  # noqa: E402


def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def cmd_request(args) -> int:
    out = templatereview.open_template_request(args.receipt, args.out, args.result, repo_root=REPO_ROOT)
    print(json.dumps({
        "request_id": out.request_id, "request_path": _rel(out.request_path),
        "request_sha256": out.request_sha256, "event_id": out.event_id,
        "review_package_path": str(out.review_package_path),
        "review_package_sha256": out.review_package_sha256,
        "selector_path": _rel(out.selector_path), "result_path": str(out.result_path),
    }, indent=2))
    print("\nCommit the request pair and the chronicle row, then Gary runs at HIS console:\n"
          f"  af-avatar.cmd record-visual-decision --request {_rel(out.request_path)} "
          f"--result {out.result_path.parent / 'visual-decision-result.json'} --interactive")
    return 0


def cmd_status(args) -> int:
    print(json.dumps(templatereview.template_review_status(repo_root=REPO_ROOT), indent=2))
    return 0


def cmd_approved(args) -> int:
    t = template.load_template(args.manifest, REPO_ROOT)
    try:
        answer = template.require_approved(t, REPO_ROOT)
    except refusals.Refused as exc:
        print(json.dumps({"refused": exc.code, "why": exc.why, "evidence": exc.evidence}, indent=2))
        return 1
    print(json.dumps(answer, indent=2, default=str))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    r = sub.add_parser("request")
    r.add_argument("--receipt", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--result", required=True)
    r.set_defaults(fn=cmd_request)
    s = sub.add_parser("status")
    s.set_defaults(fn=cmd_status)
    a = sub.add_parser("approved")
    a.add_argument("--manifest", required=True)
    a.set_defaults(fn=cmd_approved)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except refusals.Refused as exc:
        print(json.dumps({"refused": exc.code, "why": exc.why, "evidence": exc.evidence}, indent=2, default=str))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
