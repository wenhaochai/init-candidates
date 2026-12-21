#!/usr/bin/env bash
# Run this first (one 8-GPU node, about 15 min, needs only scripts/prepare_data.sh dev):
#   1. every code file against MANIFEST.tsv and every family's SHA256SUMS
#   2. the short-run path: gain/pa0.25 at seed 1 for 30 steps through the judge, then Dev AgenticBPB on all 495 dev sessions
#   3. the ladder path: train_ot.py at 130m, start gain 0.25, on the dev train split only, 40 steps with evals at 20
#      and 40 (two segments: the second resumes from the first's checkpoint), each scored on 20 dev sessions
#   4. the scorer alone on the step-30 checkpoint of 2 (20 dev sessions)
# Outputs go to $OUT_DIR/smoke. A step that fails stops the script.
set -euo pipefail
source "$(dirname "$0")/env.sh"
S=$OUT_DIR/smoke; mkdir -p "$S"
echo "== 1. manifest"; $PY scripts/check_manifest.py
echo "== 2. short run, 30 steps"
rm -rf "$S/gain/pa0.25_s1_steps30"
MAX_STEPS=30 bash scripts/run_short.sh gain pa0.25 1
R=$S/gain/pa0.25_s1_steps30
$PY -c "import json,sys;d=json.load(open(sys.argv[1]));assert d['ok'],d['error'];print('[smoke] short run ok, Dev AgenticBPB after 30 steps',d['dev_bpb_tool_args'])" "$R/result.json"
echo "== 3. ladder trainer, 40 steps"
L=$S/ladder_130m_g0.25; rm -rf "$L"; mkdir -p "$L"
( cd ladder && export TMPDIR=$L/.tmp TRITON_CACHE_DIR=$L/.tmp/triton TORCHINDUCTOR_CACHE_DIR=$L/.tmp/inductor && mkdir -p "$TMPDIR" \
  && INIT_POST_ATTN=0.25 $PY run_ot.py --size 130m --run "$L" --curve "$L/curve.jsonl" --score_limit 20 --min_train_s 0 \
     -- --seed 0 --sources train --total_steps 40 --eval_steps 20,40 ) > "$L/run_ot.out" 2>&1 \
  || { tail -30 "$L/run_ot.out"; exit 1; }
$PY - "$L" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1] + "/curve.jsonl")]
assert [r["step"] for r in rows] == [20, 40], rows
print("[smoke] ladder ok, Dev AgenticBPB on 20 sessions at steps 20, 40:", [round(r["bpb_tool_args"], 4) for r in rows])
EOF
echo "== 4. scorer alone"
PYTHONPATH=$REPO_ROOT $PY -m nanotb.score --submission gain/pa0.25 --ckpt "$R/seed1/run" \
  --sessions "$DATA_DIR/dev/dev/sessions.jsonl.gz" --limit 20 --gpus "$NPROC" --out "$S/score_alone.json"
$PY -c "import json,sys;d=json.load(open(sys.argv[1]));print('[smoke] scorer ok, bpb_tool_args on 20 sessions',d['bpb_tool_args'])" "$S/score_alone.json"
echo "SMOKE OK"
