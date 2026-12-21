#!/bin/bash
#SBATCH --job-name=init-qwen3resdesign
#SBATCH --account=pli
#SBATCH --partition=pli-c
#SBATCH --qos=pli-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH -c 96
#SBATCH --mem=192G
#SBATCH --time=03:00:00
#SBATCH --comment=fetchable
#SBATCH --output=/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/logs/init_qwen3resdesign_%j.out
#FETCHABLE self-contained: absolute paths only, reads no submit-shell environment
# Which start of the attention branch's write is best in each residual design? Qwen3 130M (the qwen3_gain base, src/)
# with depth_arch in {preln, lns, deepnorm, keel, hc, mhc, attnres, attnres_block} (ported from marin-pls
# experiments/references/depth_arch_qwen3.py; PORT_REPORT.md) and a learned per-channel LayerScale on every branch:
# lambda_attn starts at LS_ATTN in {2.0, 1.0, 0.5, 0.25, 0.125}, lambda_mlp at 1.0. Arms <arch>_ls<g>/ differ from src/
# only in depth_arch and LS_ATTN (make_arms.py, SHA256SUMS).
# Protocol of the arch ablation (nanosft/arch/ARCH_PROTOCOL.md), as qwen3_gain/run_gain.sh: nanotb.judge --mode train,
# 4,959 steps, lr_mult 1, step schedule, NANOTB_TRAIN_SECONDS=36000. Judge seed S = init seed S and data seed 42+S.
# Args: ARCH=<arch>      the 5 arms of one design, in the order ls1.0 ls0.25 ls2.0 ls0.5 ls0.125 (the typical call)
#       ARMS="a b ..."   explicit arm list (overrides ARCH)
#       SEED=N           seed (required unless SMOKE); an arm with result.json is skipped
#       SMOKE=1          every arch at ls0.25 plus the gate arm preln_g1_ls0.25, seed 1, 30 steps each, into
#                        OUT/smoke_<job>; prints steps/s and peak GPU memory per arm
# Gate arms (TASK_gate.md, GATE_REPORT.md): preln_g1_ls1.0 preln_const_ls1.0 preln_g1_ls0.25 sandwich_g1_pa1.0
# sandwich_g1_pa0.25, via ARMS="...". The g1 gate adds one 512x512 matmul per layer (about +2% of the step); use the
# preln estimate (1,108 s per arm) or the base's (1,014 s) for the sandwich arms: 5 arms ~1.5 h -> --time=02:15:00.
# --time: base (sandwich) arm wall 1,014 s (qwen3_gain w9430; 1,006-1,021 s over its arms): train 941 s + ~75 s compile,
# eval, scoring. Step-time factor per design (estimate; PORT_REPORT.md sec. 6; the smoke measures it): preln, lns 1.05;
# deepnorm, keel 1.08; attnres, attnres_block 1.25; hc 1.35; mhc 1.45. Arm wall = 941 x factor + 120 s (longer compile:
# more graphs) -> preln 1,108 s, keel 1,136 s, attnres 1,296 s, hc 1,390 s, mhc 1,484 s. Typical call = one design's 5
# arms: worst (mhc) 5 x 1,484 = 7,420 s = 2.06 h; with ~45% margin 3:00:00. Faster designs could ask less (preln:
# 5 x 1,108 s = 1.54 h -> 2:15:00); SMOKE needs ~30 min (9 x ~3 min) -> --time=00:45:00 on the submit line.
set -uo pipefail
for a in "$@"; do case "$a" in *=*) export "${a%%=*}"="${a#*=}";; esac; done
SEED=${SEED:-}; SMOKE=${SMOKE:-0}; ARMS=${ARMS:-}; ARCH=${ARCH:-}
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
module load proxy/default 2>/dev/null || true
export HF_HOME=/scratch/gpfs/KARTHIKN/wc9403/cache/huggingface HF_HUB_OFFLINE=1 WANDB_MODE=offline
export TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
# wall cap per arm 3,000 s: 2x the slowest estimate (mhc 1,484 s), so a slow design is not cut by the judge
export NANOTB_TRAIN_SECONDS=36000 NANOTB_WALL_SECONDS=3000 LR_MULT=1
export PACKED_LEDGER_DIR=/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/logs/packed
REPO=/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init
Q=$REPO/docs/init/qwen3_resdesign
D=/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_public/dev
OUTROOT=/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/init_qwen3_resdesign
PY=/scratch/gpfs/KARTHIKN/wc9403/project/slowrun-venv/bin/python
PT=/scratch/gpfs/KARTHIKN/wc9403/tools/packed_task.sh
ALL_ARCHS="preln lns deepnorm keel hc mhc attnres attnres_block"
cd "$REPO"; export PYTHONPATH=$REPO
( cd "$Q" && sha256sum -c --quiet SHA256SUMS ) || { echo "sha mismatch"; exit 1; }
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
lscale() {  # trained LayerScale per layer (mean of the 512 values of ls_attn, ls_mlp); gate arms: theta / W_g per layer
  $PY - "$1" <<'PYEOF'
import sys, torch
sd = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
sd = sd.get('model', sd) if isinstance(sd, dict) else sd
for nm in ('ls_attn', 'ls_mlp'):
    ks = sorted((k for k in sd if k.endswith(nm)), key=lambda k: int(k.split('.')[1]))
    if ks: print(f'[ls] {nm} mean per layer:', ' '.join(f'{float(sd[k].float().mean()):.3f}' for k in ks))
ks = sorted((k for k in sd if k.endswith('attn_gate_theta')), key=lambda k: int(k.split('.')[1]))
if ks: print('[gate] mean sigmoid(theta) per layer:', ' '.join(f'{float(sd[k].float().sigmoid().mean()):.3f}' for k in ks))
ks = sorted((k for k in sd if k.endswith('attn_gate_w')), key=lambda k: int(k.split('.')[1]))
if ks: print('[gate] |W_g|_F per layer:', ' '.join(f'{float(sd[k].float().norm()):.2f}' for k in ks))
PYEOF
}
if [ "$SMOKE" = 1 ]; then
  ARMS=""; for a in $ALL_ARCHS; do ARMS="$ARMS ${a}_ls0.25"; done; ARMS="$ARMS preln_g1_ls0.25"
  SEED=1; export MAX_STEPS=30; OUTROOT=$OUTROOT/smoke_$JID
else
  [ -n "$SEED" ] || { echo "SEED=N or SMOKE=1"; exit 2; }
  if [ -z "$ARMS" ]; then
    [ -n "$ARCH" ] || { echo "ARCH=<arch> or ARMS=\"...\""; exit 2; }
    ARMS="${ARCH}_ls1.0 ${ARCH}_ls0.25 ${ARCH}_ls2.0 ${ARCH}_ls0.5 ${ARCH}_ls0.125"
  fi
fi
for arm in $ARMS; do [ -d "$Q/$arm" ] || { echo "no arm $arm"; exit 2; }; done
mkdir -p "$OUTROOT"; rc_all=0
for arm in $ARMS; do
  OUT=$OUTROOT/${arm}_s$SEED
  if [ -f "$OUT/result.json" ]; then echo "[skip] $arm s$SEED done"; continue; fi
  rm -rf "$OUT"; mkdir -p "$OUT"; t0=$(date +%s)
  KIND=main; [ "$SMOKE" = 1 ] && KIND=other
  $PT train init-qwen3resdesign-$arm-s$SEED $KIND 8 50m -- \
    $PY -m nanotb.judge --mode train --submission "$Q/$arm" --data "$D" --out "$OUT" --seeds "$SEED" > "$OUT/judge_stdout.log" 2>&1
  rc=$?; echo "[arm] $arm s$SEED rc=$rc wall $(( $(date +%s) - t0 )) s"
  [ -f "$OUT/result.json" ] && $PY -c "import json;d=json.load(open('$OUT/result.json'))['seeds']['$SEED'];print('[result] $arm s$SEED dev_bpb_tool_args',d.get('dev_bpb_tool_args'),'train_seconds',d.get('train_seconds'),'steps',d.get('steps'))"
  S=$(ls "$OUT"/seed$SEED/run/summary.json 2>/dev/null | head -1)
  [ -n "$S" ] && $PY -c "import json;s=json.load(open('$S'));print('[speed] $arm steps/s %.3f step_s %.4f peak_mem_gb %.1f compile_s %.0f' % (s['steps']/s['train_seconds'], s['step_s_mean'], s.get('peak_mem_gb', float('nan')), s['compile_s']), 'groups', s.get('param_groups'))"
  M=$(ls "$OUT"/seed$SEED/run/model.pt 2>/dev/null | head -1); [ -n "$M" ] && lscale "$M"
  [ $rc -ne 0 ] && { tail -30 "$OUT/judge_stdout.log"; rc_all=1; }
done
exit $rc_all
