#!/bin/sh
# Twist-helper regression (twist-helpers-1): extract the achieved-angle region
# of MotionProbe.cs and the aim-axis region of HelperConstraints.cs VERBATIM,
# compile them, and check them against factory/motion/achieved.py on shared
# fixtures (make_cases.py) and against known answers; then compile BOTH files
# whole against stubs of the other Bridge partials and require that every
# remaining error is a missing Unity/VRC type (CS0246/CS0234/CS0103) -- a
# syntax or semantic slip is not.
#
#   sh run.sh [path/to/MotionProbe.cs] [path/to/HelperConstraints.cs]
#
# Exit 0 every expectation holds, 1 an expectation failed, 2 extract/compile
# error, 77 skipped (no C# compiler, no runtime, or no python).
HERE="$(cd "$(dirname "$0")" && pwd)"
LIVE="${1:-$HERE/../../../unity/bridge/MotionProbe.cs}"
BRIDGE="$(dirname "$LIVE")"
HELPERS="${2:-$BRIDGE/HelperConstraints.cs}"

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

echo "== pure regions, verbatim, against the Python definitions =="
"$PY" "$HERE/extract.py" "$LIVE" "$HELPERS" "$OUT" || exit 2
"$PY" "$HERE/make_cases.py" "$OUT/cases.txt" || exit 2
"$CSC" -nologo -langversion:7.3 -r:System.Core.dll -out:"$OUT/twist_helpers.exe" \
    "$HERE/Program.cs" "$OUT/Live.g.cs" || exit 2
$RUN "$OUT/twist_helpers.exe" "$OUT/cases.txt"
rc=$?
echo "twist_helpers exit=$rc"
[ $rc -ne 0 ] && exit $rc

echo "== MotionProbe.cs + HelperConstraints.cs whole, against partial stubs: only missing Unity types may remain =="
"$CSC" -nologo -langversion:7.3 -target:library -r:System.Core.dll -out:"$OUT/full.dll" \
    "$LIVE" "$HELPERS" "$BRIDGE/Json.cs" "$BRIDGE/Manifest.cs" "$HERE/PartialStubs.cs" > "$OUT/full.txt" 2>&1
"$PY" - "$OUT/full.txt" <<'EOF' || exit 1
import re, sys, collections
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
errors = [l for l in txt.splitlines() if "error CS" in l]
codes = collections.Counter(re.findall(r"error (CS\d+)", txt))
bad = [l for l in errors if not re.search(r"error (CS0246|CS0234|CS0103)\b", l)]
names = collections.Counter(re.findall(r"name '([A-Za-z0-9_.]+)'", "\n".join(errors)))
# a CS0103 on one of the bridge's OWN members is a real slip, not a Unity type
own = [l for l in errors if re.search(r"error CS0103: The name '(Ach|Aim|Reset|Helper|Angle|Driver|D3|D4)", l)]
print("errors: %d  codes: %s" % (len(errors), dict(codes)))
print("missing names: %s" % dict(sorted(names.items())))
if bad or own:
    print("NOT missing-type errors:")
    for l in bad + own: print("  " + l)
    sys.exit(1)
if not errors:
    print("(compiled clean -- Unity types were resolvable? check the reference set)")
print("full-file compile: only missing Unity/VRC/Editor types remain")
EOF
echo "full-file check exit=0"
exit 0
