#!/bin/sh
# T-pose reference regression: compile unity/bridge/TPoseSolver.cs VERBATIM
# against a Vector3/Quaternion shim and the real Json.cs, run it on a
# synthetic A-pose chain (known answer: straight arms on the lateral axis,
# palms down, hinge carried consistently, nothing else moved); then compile
# TPoseReference.cs and Assemble.cs whole against stubs of the other Bridge
# partials and require that every remaining error is a missing Unity type
# (CS0246/CS0234/CS0103) -- a syntax or semantic slip is not.
#
#   sh run.sh [path/to/TPoseSolver.cs] [out_dir]
#       out_dir receives the solver's facts JSON for each case, so the
#       Python reader can be checked against what the C# actually wrote.
#
# Exit 0 every expectation holds, 1 an expectation failed, 2 extract/compile
# error, 77 skipped (no C# compiler, no runtime, or no python).
HERE="$(cd "$(dirname "$0")" && pwd)"
LIVE="${1:-$HERE/../../../unity/bridge/TPoseSolver.cs}"
BRIDGE="$(dirname "$LIVE")"
FACTS_OUT="${2:-}"

CSC=""
for c in "/c/Program Files (x86)/Microsoft Visual Studio"/*/*/MSBuild/Current/Bin/Roslyn/csc.exe \
         "/c/Program Files/Microsoft Visual Studio"/*/*/MSBuild/Current/Bin/Roslyn/csc.exe; do
    [ -f "$c" ] && CSC="$c" && break
done
[ -z "$CSC" ] && CSC="$(command -v csc 2>/dev/null)"
[ -z "$CSC" ] && { echo "SKIP: no C# compiler (VS BuildTools Roslyn csc.exe or csc on PATH)"; exit 77; }

RUN=""
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) ;;
    *) RUN="$(command -v mono 2>/dev/null)"; [ -z "$RUN" ] && { echo "SKIP: csc found but no mono to run it"; exit 77; } ;;
esac

PY=""
for p in python3 python; do
    c="$(command -v $p 2>/dev/null)" && "$c" -c "import sys" >/dev/null 2>&1 && PY="$c" && break
done
[ -z "$PY" ] && { echo "SKIP: no python"; exit 77; }

OUT="$(mktemp -d)" || exit 2
trap 'rm -rf "$OUT"' EXIT
[ -z "$FACTS_OUT" ] && FACTS_OUT="$OUT/facts"
mkdir -p "$FACTS_OUT"

# the frozen reference-1 solver, renamed so it compiles beside the live one:
# the negative regression for the hard-coded "+X is the avatar's left"
sed -e 's/^namespace AvatarFactory$/namespace AvatarFactoryBefore/' \
    -e 's/^using UnityEngine;$/using UnityEngine;\nusing AvatarFactory;/' \
    "$HERE/fixture/TPoseSolver.before-lateral.cs" > "$OUT/Before.g.cs" || exit 2
# the real rig's modelled positions, as `slot x y z` lines
"$PY" - "$HERE/fixture/lord-z-365a8304-modelled.json" "$OUT/lord-z-365a8304-modelled.txt" <<'EOF' || exit 2
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))["positions"]
open(sys.argv[2], "w").write("".join("%s %r %r %r\n" % (k, v["x"], v["y"], v["z"]) for k, v in sorted(d.items())))
EOF

echo "== TPoseSolver.cs verbatim against the shim, on a synthetic A-pose =="
"$CSC" -nologo -langversion:7.3 -r:System.Core.dll -out:"$OUT/tpose_reference.exe" \
    "$HERE/UnityShim.cs" "$HERE/Program.cs" "$BRIDGE/Json.cs" "$LIVE" "$OUT/Before.g.cs" || exit 2
$RUN "$OUT/tpose_reference.exe" "$FACTS_OUT" "$OUT"
rc=$?
echo "tpose_reference exit=$rc"
[ $rc -ne 0 ] && exit $rc

echo "== TPoseReference.cs + Assemble.cs whole, against partial stubs: only missing Unity types may remain =="
"$CSC" -nologo -langversion:7.3 -target:library -r:System.Core.dll -out:"$OUT/full.dll" \
    "$BRIDGE/TPoseReference.cs" "$BRIDGE/Assemble.cs" "$LIVE" "$BRIDGE/Json.cs" "$BRIDGE/Manifest.cs" \
    "$HERE/PartialStubs.cs" > "$OUT/full.txt" 2>&1
"$PY" - "$OUT/full.txt" <<'EOF' || exit 1
import re, sys, collections
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
errors = [l for l in txt.splitlines() if "error CS" in l]
codes = collections.Counter(re.findall(r"error (CS\d+)", txt))
bad = [l for l in errors if not re.search(r"error (CS0246|CS0234|CS0103)\b", l)]
names = collections.Counter(re.findall(r"name '([A-Za-z0-9_.]+)'", "\n".join(errors)))
print("errors: %d  codes: %s" % (len(errors), dict(codes)))
print("missing names: %s" % dict(sorted(names.items())))
if bad:
    print("NOT missing-type errors:")
    for l in bad: print("  " + l)
    sys.exit(1)
if not errors:
    print("(compiled clean -- Unity types were resolvable? check the reference set)")
print("full-file compile: only missing Unity/Editor types remain")
EOF
echo "full-file check exit=0"
exit 0
