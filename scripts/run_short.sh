#!/usr/bin/env bash
# One short run (4,959 steps x 16 windows x 32,768 tokens = 2.60B tokens) of one arm at one seed, trained and scored on
# Dev AgenticBPB by the vendored judge (nanotb/judge.py --mode train), exactly as the cluster runs did
# (cluster/{gain,resdesign,rules}/run_*.sh). Judge seed S = init seed S and data seed 42+S.
#
#   scripts/run_short.sh FAMILY ARM SEED        FAMILY = gain | resdesign | rules
#   e.g. scripts/run_short.sh gain pa0.25 1
#
# Env: DATA_DIR (./data), OUT_DIR (./runs), NPROC (8), WALL (judge wall cap in s; default 1800, sd12_* 3000, sd24_* 3600,
#      resdesign 3000, as on the cluster; scaled by 8/NPROC), MAX_STEPS (smoke: stop after this many steps).
# Output: $OUT_DIR/FAMILY/ARM_sSEED/result.json (dev_bpb_tool_args = Dev AgenticBPB). An arm with result.json is skipped.
set -uo pipefail
[ $# -eq 3 ] || { sed -n 2,13p "$0"; exit 2; }
FAM=$1; ARM=$2; SEED=$3
source "$(dirname "$0")/env.sh"
[ -d "$FAM/$ARM" ] || { echo "no arm $FAM/$ARM"; exit 2; }
( cd "$FAM" && sha256sum -c --quiet SHA256SUMS ) || { echo "sha mismatch in $FAM/SHA256SUMS"; exit 1; }
[ -f "$DATA_DIR/dev/train/tokens.bin" ] && [ -f "$DATA_DIR/dev/dev/sessions.jsonl.gz" ] && [ -f "$DATA_DIR/dev/tokenizer/tokenizer.json" ] \
  || { echo "data missing under $DATA_DIR/dev: run scripts/prepare_data.sh dev"; exit 1; }
case "$FAM/$ARM" in
  gain/sd12_*) W=3000;; gain/sd24_*) W=3600;; resdesign/*) W=3000;; *) W=1800;;
esac
W=${WALL:-$(( W * 8 / NPROC ))}
OUT=$OUT_DIR/$FAM/${ARM}_s$SEED
[ -n "${MAX_STEPS:-}" ] && OUT=$OUT_DIR/smoke/$FAM/${ARM}_s${SEED}_steps$MAX_STEPS
if [ -f "$OUT/result.json" ]; then echo "[skip] $OUT/result.json exists"; exit 0; fi
rm -rf "$OUT"; mkdir -p "$OUT"
export TMPDIR=$OUT/.tmp; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
# the cluster protocol: no time budget (36,000 s), step schedule, lr_mult 1
export NANOTB_TRAIN_SECONDS=36000 NANOTB_WALL_SECONDS=$W LR_MULT=1
export PYTHONPATH=$REPO_ROOT
t0=$(date +%s)
$PY -m nanotb.judge --mode train --submission "$FAM/$ARM" --data "$DATA_DIR/dev" --out "$OUT" --seeds "$SEED" \
  --nproc "$NPROC" --score-gpus "$NPROC" > "$OUT/judge_stdout.log" 2>&1
rc=$?
echo "[arm] $FAM/$ARM s$SEED rc=$rc wall $(( $(date +%s) - t0 )) s"
[ -f "$OUT/result.json" ] && $PY -c "import json,sys;d=json.load(open(sys.argv[1]));print('[result]', sys.argv[2], 'Dev AgenticBPB (dev_bpb_tool_args)', d.get('dev_bpb_tool_args'), 'ok', d.get('ok'), 'error', d.get('error'))" "$OUT/result.json" "$FAM/$ARM s$SEED"
[ $rc -ne 0 ] && tail -30 "$OUT/judge_stdout.log"
exit $rc
