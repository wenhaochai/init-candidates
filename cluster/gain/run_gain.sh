#!/bin/bash
#SBATCH --job-name=init-qwen3gain
#SBATCH --account=pli
#SBATCH --partition=pli-c
#SBATCH --qos=pli-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH -c 96
#SBATCH --mem=192G
#SBATCH --time=01:30:00
#SBATCH --comment=fetchable
#SBATCH --output=/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/logs/init_qwen3gain_%j.out
#FETCHABLE self-contained: absolute paths only, reads no submit-shell environment
# Does sap carry to a plain transformer? Qwen3 130M baseline (the arch ablation's base, code of wq w9430 =
# nanosft/arch/decomp_qwen3/base_rerun, copied to src/), whose block writes x + rms_norm(attn, post_attn_layernorm):
# the norm's learned gain starts at 0.25, 1.0 (the base) or 2.0. Arms pa0.25/ pa1.0/ pa2.0 differ from src/ only in
# POST_ATTN_INIT (checks/cpu_check.py: state dicts equal to the base except the 6 post_attn_layernorm tensors).
# Protocol of the arch ablation (nanosft/arch/ARCH_PROTOCOL.md): nanotb.judge --mode train, 4,959 steps, lr_mult 1,
# step schedule, NANOTB_TRAIN_SECONDS=36000. Judge seed S = init seed S and data seed 42+S, the same for all three arms.
# Args: ARMS="pa0.5 ..." overrides the arm list (added 12-19 for the 0.5 arm).
#       SEED=N runs the three arms at seed N in the order pa1.0 pa0.25 pa2.0 (an arm with result.json is skipped);
#       SMOKE=1 runs pa0.25 (or ARMS) at seed 1 for 100 steps into OUT/smoke.
#       WALL=S PTMIN=Nm raise the judge wall limit and the per-arm timeout (added 12-19 for the 12/24-layer arms).
# --time: the base run took train 949 s, wall 1,014 s (w9430); 3 arms x 1,014 s = 51 min, with margin 90 min.
set -uo pipefail
for a in "$@"; do case "$a" in *=*) export "${a%%=*}"="${a#*=}";; esac; done
SEED=${SEED:-}; SMOKE=${SMOKE:-0}; ARMS=${ARMS:-}; WALL=${WALL:-1800}; PTMIN=${PTMIN:-30m}
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
module load proxy/default 2>/dev/null || true
export HF_HOME=/scratch/gpfs/KARTHIKN/wc9403/cache/huggingface HF_HUB_OFFLINE=1 WANDB_MODE=offline
export TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export NANOTB_TRAIN_SECONDS=36000 NANOTB_WALL_SECONDS=$WALL LR_MULT=1
export PACKED_LEDGER_DIR=/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/logs/packed
REPO=/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init
Q=$REPO/docs/init/qwen3_gain
D=/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_public/dev
OUTROOT=/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/init_qwen3_gain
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
if [ "$SMOKE" = 1 ]; then ARMS="${ARMS:-pa0.25}"; SEED=1; export MAX_STEPS=100; OUTROOT=$OUTROOT/smoke_$JID
else [ -n "$SEED" ] || { echo "SEED=N or SMOKE=1"; exit 2; }; ARMS="${ARMS:-pa1.0 pa0.25 pa2.0}"; fi
mkdir -p "$OUTROOT"; rc_all=0
for arm in $ARMS; do
  OUT=$OUTROOT/${arm}_s$SEED
  if [ -f "$OUT/result.json" ]; then echo "[skip] $arm s$SEED done"; continue; fi
  rm -rf "$OUT"; mkdir -p "$OUT"; t0=$(date +%s)
  $PT train init-qwen3gain-$arm-s$SEED main 8 $PTMIN -- \
    $PY -m nanotb.judge --mode train --submission "$Q/$arm" --data "$D" --out "$OUT" --seeds "$SEED" > "$OUT/judge_stdout.log" 2>&1
  rc=$?; echo "[arm] $arm s$SEED rc=$rc wall $(( $(date +%s) - t0 )) s"
  [ -f "$OUT/result.json" ] && $PY -c "import json;d=json.load(open('$OUT/result.json'));print('[result] $arm s$SEED dev_bpb_tool_args',d.get('dev_bpb_tool_args'),'train_seconds',d.get('train_seconds'))"
  M=$(ls "$OUT"/seed$SEED/run/model.pt 2>/dev/null | head -1); [ -n "$M" ] && gains "$M"
  [ $rc -ne 0 ] && { tail -30 "$OUT/judge_stdout.log"; rc_all=1; }
done
exit $rc_all
