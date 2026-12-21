#!/bin/bash
#SBATCH --job-name=init-qwen3-ladder
#SBATCH --account=pli
#SBATCH --partition=pli-c
#SBATCH --qos=pli-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem-per-gpu=32G
#SBATCH --time=23:00:00
#SBATCH --comment=fetchable-partial
#FETCHABLE self-contained: absolute paths only
# Qwen3 ladder, long runs of the init study (owner 2026-12-19 02:0x: 「都在qwen3上跑吧 ... 先跑qwen3上的长短跑」).
# The published baseline ladder trainer (nanosft/overtrain, copied unchanged except two lines: the start value of
# post_attn_layernorm from INIT_POST_ATTN, and the scorer pinned to the one the published curves used), one epoch,
# seed 0, so every arm pairs with the published baseline run of its size on the same data order.
# Args: SIZE=130m|300m|520m G=<start gain> [SEED=N, default 0 = the published seed], or SMOKE=1 (130m: probe at 1.0, then 20 steps at 0.25).
# Every start resumes from RUN/ckpt/latest (wq --partial); before the first step a probe re-runs the published recipe
# (G=1.0) for 50 steps and must match the published train_log (step 1 within 0.001, steps 2-10 within 0.01, to 50 within 0.2), else exit 1.
set -uo pipefail
for kv in "$@"; do export "$kv"; done
SIZE=${SIZE:-130m}; G=${G:-}; SMOKE=${SMOKE:-0}; SEED=${SEED:-0}
JID=${FETCHED_JOB_ID:-$SLURM_JOB_ID}
export TMPDIR=/scratch/gpfs/KARTHIKN/wc9403/tmp/job/$JID; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export HF_HOME=/scratch/gpfs/KARTHIKN/wc9403/cache/huggingface HF_HUB_OFFLINE=1 WANDB_MODE=offline
export TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H=/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_ladder
PY=/scratch/gpfs/KARTHIKN/wc9403/project/slowrun-venv/bin/python
OUT=/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/init_qwen3_ladder
PUB=/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_overtrain/runs/$SIZE
cd "$H"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1
echo "start $(date) job $JID size $SIZE G ${G:-none} seed $SEED smoke $SMOKE"
( cd $H && sha256sum -c --quiet SHA256SUMS ) || { echo "sha mismatch"; exit 1; }

probe () {   # $1 = probe dir: 50 steps of the published recipe against the published log
  rm -rf "$1"; mkdir -p "$1"
  INIT_POST_ATTN=1.0 $PY -m torch.distributed.run --standalone --nproc_per_node=8 train_ot.py --size $SIZE --run "$1" \
    --stop_step 50 > "$1/probe.out" 2>&1
  local rc=$?   # a teardown abort after the segment saved (w10341: rank 4 SIGABRT after SEGMENT_END) is not a probe failure
  if [ $rc -ne 0 ]; then
    if grep -q '^SEGMENT_END {"step": 50' "$1/probe.out"; then echo "[probe] train_ot exit $rc after SEGMENT_END step 50 (teardown); checking the losses"
    else echo "[probe] train_ot failed rc=$rc"; tail -20 "$1/probe.out"; return 1; fi
  fi
  $PY - "$1/train_log.jsonl" "$PUB/train_log.jsonl" <<'PYEOF'
import json, sys
a = {r["step"]: r["loss"] for r in map(json.loads, open(sys.argv[1])) if "loss" in r}
b = {r["step"]: r["loss"] for r in map(json.loads, open(sys.argv[2])) if "loss" in r}
steps = sorted(s for s in a if s in b and s <= 50)
worst = max(abs(a[s] - b[s]) for s in steps)
for s in (1, 2, 3, 10, 25, 50):
    if s in a and s in b: print(f"[probe] step {s}: published {b[s]:.5f} probe {a[s]:.5f} diff {a[s]-b[s]:+.5f}")
lim = lambda s: 0.001 if s == 1 else (0.01 if s <= 10 else 0.2)   # bf16 + compiled kernels drift over steps
bad = [s for s in steps if abs(a[s] - b[s]) > lim(s)]
ok = set(steps) >= {1, 2, 3, 50} and not bad   # the trainer logs steps 1-3 and every 50th
print(f"[probe] {'OK' if ok else 'FAIL'}: {len(steps)} steps, worst diff {worst:.5f}, over limit at {bad[:5]}")
sys.exit(0 if ok else 1)
PYEOF
}

if [ "$SMOKE" = 1 ]; then
  SIZE=130m; PUB=/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_overtrain/runs/130m
  P=$OUT/smoke_$JID/probe; probe $P || exit 1
  S=$OUT/smoke_$JID/g0.25; rm -rf $S; mkdir -p $S
  INIT_POST_ATTN=0.25 $PY -m torch.distributed.run --standalone --nproc_per_node=8 train_ot.py --size 130m --run $S \
    --stop_step 20 > $S/train.out 2>&1 || { echo "[smoke] g0.25 failed"; tail -20 $S/train.out; exit 1; }
  $PY - $S <<'PYEOF'
import glob, json, sys, torch
d = sys.argv[1]
ck = sorted(glob.glob(d + "/ckpt/*/*.pt")) or sorted(glob.glob(d + "/ckpt/**/*.pt", recursive=True))
print("[smoke] ckpt files", len(ck))
for f in ck:
    sd = torch.load(f, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    g = [float(v.float().mean()) for k, v in sd.items() if k.endswith("post_attn_layernorm")] if isinstance(sd, dict) else []
    if g: print("[gain] post_attn_layernorm mean per layer after 20 steps:", " ".join(f"{x:.3f}" for x in g)); break
print("[smoke] loss step 1/20:", [r["loss"] for r in map(json.loads, open(d + "/train_log.jsonl")) if r.get("step") in (1, 20)])
PYEOF
  rm -rf $P/ckpt $S/ckpt; echo "[smoke] done"; exit 0
fi

[ -n "$G" ] || { echo "G=<gain> required"; exit 2; }
RUN=$OUT/${SIZE}_g$G; [ "$SEED" = 0 ] || RUN=${RUN}_s$SEED; mkdir -p $RUN   # seed 0 pairs with the published run
if [[ ! -e $RUN/ckpt/latest/meta.json ]]; then
  $PY store_check.py || { echo "token store not ready"; exit 1; }
  probe $OUT/probe_${SIZE}_$JID || exit 1; rm -rf $OUT/probe_${SIZE}_$JID/ckpt
fi
export INIT_POST_ATTN=$G
# progress.json for the scheduler's preemption choice (tools/preempt_for_cycles.py, 2026-12-19): the time of the last
# checkpoint, so a stop right after a 10% save is cheap and one just before it is expensive; restart_s = resume cost.
REP=""
if [[ -n "${WQ_JOB_ID:-}" && -n "${WQ_ROOT:-}" && -d "$WQ_ROOT/jobs/$WQ_JOB_ID" ]]; then
  ( while sleep 60; do
      $PY -c "import json,os,time,sys;m=sys.argv[1];t=json.load(open(m))['time'] if os.path.exists(m) else time.time()
p=sys.argv[2];json.dump({'ckpt_ts':t,'ts':time.time(),'restart_s':300},open(p+'.tmp','w'));os.replace(p+'.tmp',p)" \
        "$RUN/ckpt/latest/meta.json" "$WQ_ROOT/jobs/$WQ_JOB_ID/progress.json" 2>/dev/null
    done ) & REP=$!
fi
$PY run_ot.py --size $SIZE --run $RUN --curve $RUN/curve.jsonl -- --seed $SEED
rc=$?
[ -n "$REP" ] && kill $REP 2>/dev/null
echo "run_ot exit $rc $(date)"
exit $rc
