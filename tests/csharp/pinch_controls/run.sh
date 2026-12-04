#!/bin/sh
# Pinch contact-control regression: extract MotionProbe.cs's pinch path verbatim,
# compile it against the Unity Vector3 shim, run the known-answer controls.
#
#   sh run.sh [path/to/MotionProbe.cs]     (default: the repo's unity/bridge/MotionProbe.cs)
#
# Exit 0 every expectation holds, 1 an expectation failed, 2 extract/compile
# error, 77 skipped (no C# compiler, no runtime, or no python).
HERE="$(cd "$(dirname "$0")" && pwd)"
LIVE="${1:-$HERE/../../../unity/bridge/MotionProbe.cs}"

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

# a python that RUNS (Windows ships a python3 alias that only opens the Store)
PY=""
for p in python3 python; do
    c="$(command -v $p 2>/dev/null)" && "$c" -c "import sys" >/dev/null 2>&1 && PY="$c" && break
done
[ -z "$PY" ] && { echo "SKIP: no python"; exit 77; }

OUT="$(mktemp -d)" || exit 2
trap 'rm -rf "$OUT"' EXIT

"$PY" "$HERE/extract.py" "$LIVE" "$OUT" || exit 2
"$CSC" -nologo -langversion:7.3 -r:System.Core.dll -out:"$OUT/pinch_controls.exe" \
    "$HERE/UnityShim.cs" "$HERE/Program.cs" "$HERE/Selection.cs" "$OUT/Live.g.cs" "$OUT/LiveInj.g.cs" "$OUT/Before.g.cs" "$OUT/BeforeFold.g.cs" || exit 2
$RUN "$OUT/pinch_controls.exe" "$HERE/fixture"
rc=$?
echo "pinch_controls exit=$rc"
exit $rc
