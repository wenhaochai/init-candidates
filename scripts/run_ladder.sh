#!/usr/bin/env bash
# One one-epoch ladder run: Qwen3 at SIZE, start gain G of every post_attn_layernorm, one pass over the 21-source mix
# (64.65B tokens), 10 Dev AgenticBPB evaluations at k/10 of the steps (ladder/run_ot.py + ladder/train_ot.py, as on the
# cluster: cluster/ladder/run_ladder.sh). Resumable: run the same command again and it continues from
# $RUN/ckpt/latest (written every hour and at every segment end); finished eval checkpoints are never re-scored.
#
#   scripts/run_ladder.sh SIZE G [SEED]        SIZE = 130m | 300m | 520m | 1_2b, G = start gain (1.0 = the baseline)
#   e.g. scripts/run_ladder.sh 520m 0.25
#
# Seed 0 (default) uses the data order and init of the published baseline run of that size, so G=1.0 seed 0
# reproduces it (ladder/reference/baseline_curve_<size>.json). Before the first step of a new run, a 50-step probe
# of G=1.0 must match the published training loss (ladder/reference/probe_<size>.json; step 1 within 0.001, steps
# 2-10 within 0.01, up to 50 within 0.2); PROBE=0 skips it.
# Env: DATA_DIR (./data; needs dev/ and store/, scripts/prepare_data.sh full), OUT_DIR (./runs). Needs 8 GPUs as shipped
# (run_ot.py starts train_ot.py with --nproc_per_node=8 and scores on 8 GPUs).
# Output: $OUT_DIR/ladder/<SIZE>_g<G>[_s<SEED>]/curve.jsonl, one row per eval: step, tokens_seen, bpb_tool_args.
set -uo pipefail
[ $# -ge 2 ] || { sed -n 2,18p "$0"; exit 2; }
SIZE=$1; G=$2; SEED=${3:-0}
source "$(dirname "$0")/env.sh"
cd ladder
sha256sum -c --quiet SHA256SUMS || { echo "sha mismatch in ladder/SHA256SUMS"; exit 1; }
RUN=$OUT_DIR/ladder/${SIZE}_g$G; [ "$SEED" = 0 ] || RUN=${RUN}_s$SEED
mkdir -p "$RUN"
export TMPDIR=$RUN/.tmp; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor

probe () {   # 50 steps of the published recipe (G=1.0, seed 0) against the published training loss
  local P=$1; rm -rf "$P"; mkdir -p "$P"
  INIT_POST_ATTN=1.0 $PY -m torch.distributed.run --standalone --nproc_per_node=8 train_ot.py --size "$SIZE" --run "$P" \
    --stop_step 50 > "$P/probe.out" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] && ! grep -q '^SEGMENT_END {"step": 50' "$P/probe.out"; then echo "[probe] train_ot failed rc=$rc"; tail -20 "$P/probe.out"; return 1; fi
  $PY - "$P/train_log.jsonl" "reference/probe_$SIZE.json" <<'PYEOF'
import json, sys
a = {r["step"]: r["loss"] for r in map(json.loads, open(sys.argv[1])) if "loss" in r}
b = {int(k): v for k, v in json.load(open(sys.argv[2]))["loss"].items()}
steps = sorted(s for s in a if s in b and s <= 50)
lim = lambda s: 0.001 if s == 1 else (0.01 if s <= 10 else 0.2)   # bf16 + compiled kernels drift over steps
bad = [s for s in steps if abs(a[s] - b[s]) > lim(s)]
for s in steps: print(f"[probe] step {s}: published {b[s]:.5f} probe {a[s]:.5f} diff {a[s]-b[s]:+.5f}")
ok = set(steps) >= {1, 2, 3, 50} and not bad
print(f"[probe] {'OK' if ok else 'FAIL'}: {len(steps)} steps, over the limit at {bad[:5]}")
sys.exit(0 if ok else 1)
PYEOF
}

if [[ ! -e $RUN/ckpt/latest/meta.json ]]; then
  $PY store_check.py || { echo "token store not ready: run scripts/prepare_data.sh full"; exit 1; }
  if [ "${PROBE:-1}" = 1 ]; then probe "$OUT_DIR/ladder/probe_$SIZE" || exit 1; rm -rf "$OUT_DIR/ladder/probe_$SIZE/ckpt"; fi
fi
export INIT_POST_ATTN=$G
# run_ot.py exits 0 when every step is trained and every eval scored, 99 when its time window ends after a checkpoint.
# The window is the job's end under Slurm (SLURM_JOB_END_TIME), else 24 h. Without Slurm the script starts it again;
# under Slurm it exits 99, so the job script can queue the next job (SUBMIT.md, section 4).
while true; do
  $PY run_ot.py --size "$SIZE" --run "$RUN" --curve "$RUN/curve.jsonl" -- --seed "$SEED"
  rc=$?
  echo "run_ot exit $rc $(date)"
  [ $rc -eq 99 ] && [ -z "${SLURM_JOB_END_TIME:-}" ] && continue
  exit $rc
done
