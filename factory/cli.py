"""Factory CLI — entry points: validate | build | report.

Output is machine-readable JSON on stdout. Exit codes: 0 success,
1 validation/build failure, 2 usage/internal error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from factory.validate import validate_spec_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="factory",
        description="Deterministic VRChat avatar factory (M0)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_validate = subparsers.add_parser("validate", help="validate an avatar-spec JSON (schema + semantic rules)")
    p_validate.add_argument("spec", help="path to the avatar-spec JSON file")

    p_build = subparsers.add_parser("build", help="build an avatar from a validated spec (pinned Blender, headless)")
    p_build.add_argument("spec", help="path to the avatar-spec JSON file")
    p_build.add_argument(
        "--builds-root",
        default=None,
        help="override the builds output root (tests/ops only; default from config/factory.toml)",
    )

    p_report = subparsers.add_parser("report", help="print the validation report of a finished build")
    p_report.add_argument("build_dir", help="path to a build directory under builds/")

    p_mcp = subparsers.add_parser(
        "mcp",
        help="controlled Blender MCP authoring/inspection channel (start|stop|status|health|recover|txn)",
    )
    p_mcp.add_argument("mcp_args", nargs=argparse.REMAINDER, help="mcp subcommand and options")

    p_vrchat = subparsers.add_parser(
        "vrchat",
        help="inspect, bootstrap or repair the VRChat creator environment (status|plan|bootstrap)",
    )
    p_vrchat.add_argument("vrchat_args", nargs=argparse.REMAINDER, help="vrchat subcommand and options")

    p_avatar = subparsers.add_parser(
        "avatar",
        help="drive Unity and the VRChat SDK from a build manifest")
    p_avatar.add_argument("avatar_args", nargs=argparse.REMAINDER,
                          help="avatar subcommand and options")

    p_tech = subparsers.add_parser(
        "tech",
        help="third-party technology registry: rights, licences and "
             "adoption (check|show|list)")
    p_tech.add_argument("tech_args", nargs=argparse.REMAINDER,
                        help="tech subcommand and options")

    p_dcc = subparsers.add_parser(
        "dcc",
        help="professional DCC capability and exchange workflow "
             "(status|prepare|seal-return|verify-return|pilot-status|"
             "gateway <capabilities|prepare|attempt|render|seal|verify|"
             "compare|ingest|status>)")
    p_dcc.add_argument("dcc_args", nargs=argparse.REMAINDER,
                       help="dcc subcommand and options")

    args = parser.parse_args(argv)

    if args.command == "dcc":
        from factory.dcc import cli as dcc_cli

        return dcc_cli.main(args.dcc_args)

    if args.command == "mcp":
        from factory import mcp as mcp_module

        return mcp_module.main(args.mcp_args)

    if args.command == "avatar":
        from factory.avatar import cli as avatar_cli

        return avatar_cli.main(args.avatar_args)

    if args.command == "vrchat":
        from factory.vrchat import bootstrap as vrchat_bootstrap

        return vrchat_bootstrap.main(args.vrchat_args)

    if args.command == "tech":
        from factory import techreg

        return techreg.main(args.tech_args)

    if args.command == "validate":
        try:
            result = validate_spec_file(args.spec)
        except OSError as exc:
            print(json.dumps({"status": "error", "message": f"cannot read spec: {exc}"}))
            return 2
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "valid" else 1

    if args.command == "build":
        # Imported lazily so `validate` stays usable even if build deps break.
        from factory.build import BuildRefused, run_build

        try:
            result = run_build(args.spec, builds_root=args.builds_root)
        except OSError as exc:
            print(json.dumps({"status": "error", "message": f"cannot read spec: {exc}"}))
            return 2
        except BuildRefused as exc:
            print(json.dumps({"status": "refused", "errors": exc.errors}, indent=2))
            return 1
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "pass" else 1

    if args.command == "report":
        build_dir = Path(args.build_dir)
        manifest_path = build_dir / "manifest.json"
        if not manifest_path.is_file():
            print(
                json.dumps(
                    {"status": "error", "message": f"no manifest.json in {build_dir}; not a finished build directory"}
                )
            )
            return 2
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        result: dict = {
            "status": manifest_data["status"],
            "manifest": manifest_data,
        }
        report_path = build_dir / "report.json"
        error_path = build_dir / "error.json"
        if report_path.is_file():
            result["report"] = json.loads(report_path.read_text(encoding="utf-8"))
        if error_path.is_file():
            result["error"] = json.loads(error_path.read_text(encoding="utf-8"))
        print(json.dumps(result, indent=2))
        return 0 if manifest_data["status"] == "PASS" else 1

    raise AssertionError(f"unhandled command {args.command!r}")


if __name__ == "__main__":
    sys.exit(main())
