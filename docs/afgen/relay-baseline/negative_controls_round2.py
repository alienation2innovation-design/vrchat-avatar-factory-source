"""Negative controls: break one guard at a time and prove the corresponding regressions fail. The file is restored byte-for-byte after each run."""
import pathlib, subprocess, sys, json

R = pathlib.Path(r"C:\Projects\vrchat-avatar-factory\worktrees\relay-baseline-integration")
F = R / "factory/qa/face_records.py"
orig = F.read_bytes()
TEST = ["tests/unit/qa/test_face_records_live.py", "tests/unit/supervisor/test_record_is_not_live_state.py", "-q", "-p", "no:cacheprovider", "-k", "face or record or baseline or producer or fidelity or source or manifest or region"]

MUTATIONS = {
    "M1 registered-tool check disabled": ("    if not tools:\n        problems.append(f\"no registered trusted {kind} tool", "    if False:\n        problems.append(f\"no registered trusted {kind} tool"),
    "M2 operation-record join skipped entirely": ("    rec, rsha, problems = _load_json_file(Path(repo_root) / ref[\"path\"], \"af-operation-record\")\n    if rec is None or problems:\n        return rec, problems",
                                                 "    return None, []\n    rec, rsha, problems = _load_json_file(Path(repo_root) / ref[\"path\"], \"af-operation-record\")\n    if rec is None or problems:\n        return rec, problems"),
    "M3 approved-source hash comparison disabled": ("    if got != sha:\n        raise RecordRefused(f\"the approved Meshy source at", "    if False:\n        raise RecordRefused(f\"the approved Meshy source at"),
    "M4 approved-source existence check disabled": ("    if not f.is_file():\n        raise RecordRefused(f\"the approved Meshy source bytes are missing", "    if False:\n        raise RecordRefused(f\"the approved Meshy source bytes are missing"),
    "M5 fidelity numbers not recomputed (matched views)": ("            elif v > limit:\n                problems.append(f\"camera {c['name']!r} {metric}", "            elif False:\n                problems.append(f\"camera {c['name']!r} {metric}"),
    "M6 manifest source binding disabled": ("        if not (ms.get(\"sha256_start\") == ms.get(\"sha256_end\") == src[\"sha256\"]) or ms.get(\"unchanged\") is not True:", "        if False:"),
    "M7 plan/writer receipt validation skipped": ("    problems += _iteration_problems(repo_root, product, plan_id, writer_id, approved_source_sha_or_none(repo_root))\n    return rec, problems",
                                                 "    return rec, problems"),
    "M8 recording entry points always available": ("    if not registered_tools(repo_root, kind):\n        from factory.qa import operations", "    if False:\n        from factory.qa import operations"),
}

results = {}
try:
    for name, (old, new) in MUTATIONS.items():
        s = orig.decode("utf-8")
        assert s.count(old) == 1, (name, s.count(old))
        F.write_bytes(s.replace(old, new).encode("utf-8"))
        out = subprocess.run([sys.executable, "-m", "pytest", *TEST], cwd=R, capture_output=True, text=True)
        tail = [l for l in out.stdout.splitlines() if " passed" in l or " failed" in l][-1:]
        failed = sorted({l.split(" - ")[0].replace("FAILED ", "") for l in out.stdout.splitlines() if l.startswith("FAILED")})
        results[name] = {"exit": out.returncode, "summary": tail[0] if tail else out.stdout[-200:], "n_failed": len(failed), "examples": failed[:3]}
finally:
    F.write_bytes(orig)
chk = subprocess.run([sys.executable, "-m", "pytest", *TEST], cwd=R, capture_output=True, text=True)
results["RESTORED (control: must pass)"] = {"exit": chk.returncode, "summary": [l for l in chk.stdout.splitlines() if " passed" in l][-1:]}
print(json.dumps(results, indent=1))
