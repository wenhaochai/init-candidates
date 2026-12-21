# How to run the remaining experiments and send the results back

This is the work order for the experiments that are not finished yet. `README.md` explains the study, the setup and the
data. Every command runs from the repo root on one node with 8 H100 80GB GPUs.

## 1. Set up once

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-data.txt
bash scripts/setup_kernels.sh                 # FlashAttention-3 kernel into $HF_HOME
bash scripts/prepare_data.sh dev              # short runs: ~13 GB, checked against data_checksums.json
bash scripts/prepare_data.sh full             # ladder runs only: ~124 GB downloads, ~250 GB tokens
```

With `uv`, add `--index-strategy unsafe-best-match` to `uv pip install` (the PyTorch index also serves some of the pinned
packages, at other versions). Every path is an environment variable: `DATA_DIR` (default `./data`), `OUT_DIR`
(default `./runs`), `HF_HOME`. Use the same `DATA_DIR` and `OUT_DIR` for every step.

## 2. Check the node first

```bash
bash scripts/smoke.sh                         # about 15 min; must end with "SMOKE OK"
for s in 1 2 3; do bash scripts/run_short.sh gain pa1.0 $s; done   # reproduction check, about 17 min each
```

The second line reruns three finished baseline runs. Compare `runs/gain/pa1.0_s<seed>/result.json`
(`dev_bpb_tool_args`) with ours in `results/short_runs.json` (`gain/pa1.0`): seed 1 0.20303, seed 2 0.20478,
seed 3 0.20311. Send these three numbers before you start step 3. The kernels are not bit-deterministic, so a rerun of
the same seed moves a little; we have not measured how much. The spread between seeds is about 0.0008. A difference
larger than that means the node does not reproduce our runs, and your results cannot be paired with ours.

## 3. Run, in this order

Each line is one command. A short run that already has `result.json` is skipped, so a list can be run again after a
stop. A ladder run resumes from its last checkpoint when the same command runs again.

| # | experiment | commands | runs | wall time on 8 H100 |
|---|---|---|---:|---:|
| A | residual designs, seed 1 (8 designs x 5 starts) | `for d in preln lns deepnorm keel hc mhc attnres attnres_block; do for g in 0.125 0.25 0.5 1.0 2.0; do bash scripts/run_short.sh resdesign ${d}_ls$g 1; done; done` | 40 | ~14 h |
| B | smaller attention starts, seeds 1-3 | `for a in pa0.125 pa0.0625; do for s in 1 2 3; do bash scripts/run_short.sh gain $a $s; done; done` | 6 | ~1.7 h |
| C | zero starts, seeds 1-3 | `for a in pa0.0 pm0.0 pa0.0_pm0.0; do for s in 1 2 3; do bash scripts/run_short.sh gain $a $s; done; done` | 9 | ~2.5 h |
| D | 12 layers, seeds 1-3 | `for a in sd12_pa1.0 sd12_pa0.25 sd12_pa0.5 sd12_pa0.125; do for s in 1 2 3; do bash scripts/run_short.sh gain $a $s; done; done` | 12 | ~6 h (estimate) |
| E | 24 layers, the missing seeds | `for s in 2 3; do for a in sd24_pa0.5 sd24_pa0.125; do bash scripts/run_short.sh gain $a $s; done; done; for a in sd24_pa1.0 sd24_pa0.25; do bash scripts/run_short.sh gain $a 3; done` | 6 | ~4.8 h |
| F | one epoch, start 0.25, 300m | `bash scripts/run_ladder.sh 300m 0.25` | 1 | ~17 h + 10 scorings |
| G | one epoch, start 0.25, 520m | `bash scripts/run_ladder.sh 520m 0.25` | 1 | ~39 h + 10 scorings |
| H | one epoch, start 0.25, 1.2B | `bash scripts/run_ladder.sh 1_2b 0.25` | 1 | ~59 h + 10 scorings |

Total: about 150 node-hours, about 1,200 H100 GPU-hours. Short runs (A-E) take about 29 node-hours; the three ladder
runs take the rest. A and the ladder are the priority. Then B-E, in any order.

The ladder runs pair with the published baseline runs of each size (seed 0; their Dev AgenticBPB curves are in
`ladder/reference/`), so you do not run a start-1.0 ladder run. Before the first step, each ladder run trains the published
recipe for 50 steps and checks it against the published training loss. It stops with `[probe] FAIL` if they differ;
send us that log if it happens.

## 4. On a Slurm cluster

One job per row of the table. Short runs fit in one job. A ladder run that is longer than your wall limit resumes when
the same job is submitted again.

```bash
#!/bin/bash
#SBATCH --nodes=1 --gres=gpu:8 --cpus-per-task=64 --mem=500G --time=24:00:00
#SBATCH --job-name=init-F --output=logs/%x_%j.out
# add your --account / --partition / --qos lines here
set -uo pipefail
cd /path/to/init-candidates && source .venv/bin/activate
export DATA_DIR=/path/to/data OUT_DIR=/path/to/runs HF_HOME=/path/to/hf
bash scripts/run_ladder.sh 300m 0.25           # or one row's short-run loop
rc=$?
[ $rc -eq 99 ] && sbatch ladder_300m.sbatch      # the job's time ran out after a checkpoint: queue this file again
exit $rc
```

Save it as `ladder_300m.sbatch` and submit it with `sbatch ladder_300m.sbatch`. Under Slurm, `run_ladder.sh` stops a
few minutes before the job's time limit, after a checkpoint, and exits 99; the last lines then queue the same file
again, which resumes from that checkpoint. Without Slurm, `run_ladder.sh` restarts itself every 24 h and one command
runs to the end. A job killed for another reason loses at most 1 h of training: a checkpoint is written every hour.

## 5. Send the results back

```bash
tar czf init_results.tgz --exclude='*.pt' --exclude='ckpt' --exclude='.tmp' \
  $(cd "$OUT_DIR" && find . -name result.json -o -name curve.jsonl -o -name train_curve.jsonl -o -name train_log.jsonl \
    -o -name judge_stdout.log -o -name 'run_ot.out' | sed "s|^\.|$OUT_DIR|")
```

This packs every result and every training log, without checkpoints (a few hundred MB). Also send:

1. `nvidia-smi` output (GPU model and driver), and `pip freeze`.
2. Any command that ended with a non-zero exit code, with the last 50 lines of its log.
3. Which rows of step 3 are finished.

Keep the checkpoints (`runs/ladder/*/eval/step_*`, `runs/*/*/seed*/run/model.pt`) until we say they can go: we may ask
for one to analyse.
