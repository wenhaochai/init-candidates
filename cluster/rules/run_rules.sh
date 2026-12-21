#!/bin/bash
#SBATCH --job-name=init-qwen3rules
#SBATCH --account=pli
#SBATCH --partition=pli-c
#SBATCH --qos=pli-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH -c 96
#SBATCH --mem=192G
#SBATCH --time=02:15:00
#SBATCH --comment=fetchable
#SBATCH --output=/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/logs/init_qwen3gain_%j.out
#FETCHABLE self-contained: absolute paths only, reads no submit-shell environment
# Inkling init rules on the Qwen3 130M baseline (owner 2026-12-19: 「还有之前要试试的unigram的什么一堆要试的都试试」).
# Base = nanosft/arch/decomp_qwen3/base_rerun (code of wq w9430), copied to src/; each arm dir adds init_rule.py, the
# Inkling study's rule file, applied after the reference draw (checks/cpu_check.py ALL OK for seeds 1-3). The base arm is
# qwen3_gain's pa1.0 at the same seed. Note: with QK-norm and output norms, a matrix scale is removed by RMSNorm except on
# gate_proj, so Kaiming / Xavier / PyTorch default act through gate_proj only here; kaiming_postact (down_proj only) is a
# forward no-op on Qwen3 and is not run.
# Args: SEED=N runs the five arms at seed N (an arm with result.json is skipped); ARMS="..." overrides; SMOKE=1: mimetic, 100 steps.
# --time: 5 arms x 1,014 s (w9430) = 85 min, with margin 135 min.
set -uo pipefail
for a in "$@"; do case "$a" in *=*) export "${a%%=*}"="${a#*=}";; esac; done
SEED=${SEED:-}; SMOKE=${SMOKE:-0}; ARMS=${ARMS:-}
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
module load proxy/default 2>/dev/null || true
export HF_HOME=/scratch/gpfs/KARTHIKN/wc9403/cache/huggingface HF_HUB_OFFLINE=1 WANDB_MODE=offline
export TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export NANOTB_TRAIN_SECONDS=36000 NANOTB_WALL_SECONDS=1800 LR_MULT=1
export PACKED_LEDGER_DIR=/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/logs/packed
REPO=/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init
Q=$REPO/docs/init/qwen3_rules
D=/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_public/dev
OUTROOT=/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/init_qwen3_rules
PY=/scratch/gpfs/KARTHIKN/wc9403/project/slowrun-venv/bin/python
PT=/scratch/gpfs/KARTHIKN/wc9403/tools/packed_task.sh
cd "$REPO"; export PYTHONPATH=$REPO
( cd "$Q" && sha256sum -c --quiet SHA256SUMS ) || { echo "sha mismatch"; exit 1; }
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
gains() {  # trained post_attn_layernorm per layer: mean of the 512 values
  $PY - "$1" <<'PYEOF'
import sys, torch
sd = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
sd = sd.get('model', sd) if isinstance(sd, dict) else sd
ks = sorted(k for k in sd if k.endswith('post_attn_layernorm'))
print('[gain] post_attn_layernorm mean per layer:', ' '.join(f'{float(sd[k].float().mean()):.3f}' for k in ks))
PYEOF
}
if [ "$SMOKE" = 1 ]; then ARMS="mimetic"; SEED=1; export MAX_STEPS=100; OUTROOT=$OUTROOT/smoke_$JID
else [ -n "$SEED" ] || { echo "SEED=N or SMOKE=1"; exit 2; }; ARMS="${ARMS:-kaiming_normal xavier_normal pytorch_default mimetic orthogonal}"; fi
mkdir -p "$OUTROOT"; rc_all=0
for arm in $ARMS; do
  OUT=$OUTROOT/${arm}_s$SEED
  if [ -f "$OUT/result.json" ]; then echo "[skip] $arm s$SEED done"; continue; fi
  rm -rf "$OUT"; mkdir -p "$OUT"; t0=$(date +%s)
  $PT train init-qwen3rule-$arm-s$SEED main 8 30m -- \
    $PY -m nanotb.judge --mode train --submission "$Q/$arm" --data "$D" --out "$OUT" --seeds "$SEED" > "$OUT/judge_stdout.log" 2>&1
  rc=$?; echo "[arm] $arm s$SEED rc=$rc wall $(( $(date +%s) - t0 )) s"
  [ -f "$OUT/result.json" ] && $PY -c "import json;d=json.load(open('$OUT/result.json'));print('[result] $arm s$SEED dev_bpb_tool_args',d.get('dev_bpb_tool_args'),'train_seconds',d.get('train_seconds'))"
  M=$(ls "$OUT"/seed$SEED/run/model.pt 2>/dev/null | head -1); [ -n "$M" ] && gains "$M"
  [ $rc -ne 0 ] && { tail -30 "$OUT/judge_stdout.log"; rc_all=1; }
done
exit $rc_all
