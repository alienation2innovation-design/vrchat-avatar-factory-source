#!/usr/bin/env bash
# BASE-v1 candidate 3: run the full pre-preview verification on one written candidate (read-only on the candidate).
#   tools/run_base_v1_c3_verify.sh <final dir> <atlas dir name under cand-c3>
set -e
DATA=C:/Projects/vrchat-avatar-factory
W=$DATA/worktrees/relay-producer-integration
D=$1
C=$D/base_v1_candidate3.blend
V=$D/verify
B="C:/Tools/Blender/4.5.12/blender.exe"
mkdir -p $V
sha256sum $C > $V/sha_before.txt
cp $DATA/builds/_work/base-v1/cand-c3/final4/verify/verify-spec.json $DATA/builds/_work/base-v1/cand-c3/final4/verify/source_body.npz $V/
$B -b $C --python $W/blender_scripts/qa/base_v1_verify.py -- $V/verify-spec.json $V/verify-result.json 2>&1 | grep -E "Error|Trace" || true
$B -b $C --python $W/tools/blender_uvstats.py -- $V/uvstats.json 2>&1 | grep -E "Error|Trace" || true
$B -b $C --python $W/tools/blender_body_dump.py -- $V/cand_body.npz 2>&1 | grep -E "Error|Trace" || true
$B -b $C --python $W/tools/blender_folds.py 2>&1 | grep -E "^FOLD " > $V/folds.txt || true
for m in textured clay wire; do $B -b $C --python $W/blender_scripts/authoring/base_v1_matched_views.py -- $W/assets/reference/lord-z/base-body-blueprint/v1/cameras.json $D/matched/$m $m 2>&1 | grep -E "Error|Trace" || true; done
cd $W
python -m tools.base_v1_c3_verify --root $DATA/builds/_work/base-v1/cand-c3 --final $D --out $V/verify-python.json > $V/verify-python.log 2>&1
python -m tools.base_v1_c3_sheets --candidate $D/matched --meshy $DATA/builds/_work/base-v1/meshy-mv-1 --plates assets/reference/lord-z/base-body-blueprint/v1 --out $D/sheets > /dev/null
sha256sum $C > $V/sha_after.txt
diff <(cut -d' ' -f1 $V/sha_before.txt) <(cut -d' ' -f1 $V/sha_after.txt) && echo "CANDIDATE_HASH_UNCHANGED_DURING_VERIFICATION"
