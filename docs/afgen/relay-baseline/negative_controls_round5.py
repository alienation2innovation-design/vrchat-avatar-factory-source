"""Round-5 negative controls (launcher-correlation guard): break one guard at a time (in face_records.py or operation_ledger.py) and prove the corresponding regressions fail.
Each file is restored byte-for-byte; a final un-mutated run must pass.

    python docs/afgen/relay-baseline/negative_controls_round5.py
"""
import json
import pathlib
import subprocess
import sys

R = pathlib.Path(__file__).resolve().parents[3]
FR = R / "factory/qa/face_records.py"
OLF = R / "factory/qa/operation_ledger.py"
ATF = R / "factory/supervisor/attest.py"
TEST = ["tests/unit/qa/test_face_records_live.py", "tests/unit/supervisor/test_record_is_not_live_state.py", "-q", "-p", "no:cacheprovider"]
NL = chr(10)
QUOTE = chr(34)


def q(text):
    return text.replace("'''", QUOTE)


# (file, old, new). Quote characters are written as ''' inside the strings below and converted, to keep this file easy to read.
MUTATIONS = {
    "N1 [DIRECT] ledger lookup bypassed: an operation JSON a receipt points at is trusted without a canonical completion row": (
        OLF, q("    if not rows:" + NL + "        return None, [f'''no canonical completion row"), q("    if False:" + NL + "        return None, [f'''no canonical completion row")),
    "N2 [DIRECT] exact role sets not enforced (extra, duplicate and missing roles allowed)": (
        OLF, q("    out += _roles_problems('''input''', entry.get('''inputs''') or [], expected['''inputs'''])" + NL + "    out += _roles_problems('''output''', entry.get('''outputs''') or [], expected['''outputs'''])"),
        "    pass"),
    "N3 registry pin == current code hash == declared code hash comparison disabled": (
        OLF, "        elif not (reg[" + QUOTE + "code_sha256" + QUOTE + "] == live == tool.get(" + QUOTE + "code_sha256" + QUOTE + ")):", "        elif False:"),
    "N4 registry-equals-committed-bytes check disabled": (OLF, "    if head.replace(b" + QUOTE + "\\r\\n" + QUOTE + ", b" + QUOTE + "\\n" + QUOTE + ") != raw.replace(b" + QUOTE + "\\r\\n" + QUOTE + ", b" + QUOTE + "\\n" + QUOTE + "):", "    if False:"),
    "N5 launcher attestation PASS requirement disabled": (OLF, "        if verdict.get(" + QUOTE + "transaction_attestation" + QUOTE + ") != attest.PASS:", "        if False:"),
    "N6 rulings join over operation items disabled": (OLF, "            if PG.rejection_ruling(repo_root, product, str(i.get(" + QUOTE + "sha256" + QUOTE + ") or " + QUOTE + QUOTE + ")):", "            if False:"),
    "N7 plan/writer receipt validation skipped": (OLF, "    out += FR._iteration_problems(repo_root, product, entry.get(" + QUOTE + "plan_id" + QUOTE + "), entry.get(" + QUOTE + "writer_id" + QUOTE + "), src)", "    pass"),
    "N8 recording entry points always available": (FR, "    if not [t for t in state[" + QUOTE + "tools" + QUOTE + "] if t[" + QUOTE + "kind" + QUOTE + "] == kind]:", "    if False:"),
    "N9 approved-source hash comparison disabled": (FR, "    if got != sha:" + NL + "        raise RecordRefused(f" + QUOTE + "the approved Meshy source at", "    if False:" + NL + "        raise RecordRefused(f" + QUOTE + "the approved Meshy source at"),
    "N10 fidelity numbers not recomputed": (FR, "            elif v > limit:" + NL + "                problems.append(f" + QUOTE + "camera {c['name']!r} {metric}", "            elif False:" + NL + "                problems.append(f" + QUOTE + "camera {c['name']!r} {metric}"),
    "N11 [LAUNCHER] 'launched by this process' check disabled (a handwritten pair is elevated)": (ATF, "    return bool(got) and got == (sha256_file(parent_path), sha256_file(child_path))", "    return True"),
}

results = {}
originals = {FR: FR.read_bytes(), OLF: OLF.read_bytes(), ATF: ATF.read_bytes()}
try:
    for name, (f, old, new) in MUTATIONS.items():
        s = originals[f].decode("utf-8")
        if s.count(old) != 1:
            results[name] = {"caught": None, "error": f"mutation anchor found {s.count(old)} times"}
            continue
        f.write_bytes(s.replace(old, new).encode("utf-8"))
        out = subprocess.run([sys.executable, "-m", "pytest", *TEST], cwd=R, capture_output=True, text=True)
        f.write_bytes(originals[f])
        tail = [l for l in out.stdout.splitlines() if " passed" in l or " failed" in l][-1:]
        failed = sorted({l.split(" - ")[0].replace("FAILED ", "") for l in out.stdout.splitlines() if l.startswith("FAILED")})
        results[name] = {"caught": out.returncode != 0, "summary": tail[0] if tail else out.stdout[-200:], "n_failed": len(failed), "examples": failed[:3]}
finally:
    for f, b in originals.items():
        f.write_bytes(b)
chk = subprocess.run([sys.executable, "-m", "pytest", *TEST], cwd=R, capture_output=True, text=True)
results["RESTORED (control: must pass)"] = {"exit": chk.returncode, "summary": [l for l in chk.stdout.splitlines() if " passed" in l][-1:]}
print(json.dumps(results, indent=1))
sys.exit(0 if all(v.get("caught") for k, v in results.items() if not k.startswith("RESTORED") and "EQUIVALENT" not in k) and chk.returncode == 0 else 1)
