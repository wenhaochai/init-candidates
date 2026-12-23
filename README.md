# Qwen3 init study: every candidate experiment

To run the experiments that are not finished yet, follow `SUBMIT.md`.

DATA ACCESS: public. Every training and evaluation file is rebuilt from public Hugging Face datasets (`nvidia/Open-SWE-Traces`, `AweAI-Team/Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k`, `AweAI-Team/Scale-SWE`, `nvidia/Nemotron-SFT-Agentic-v4`; tokenizer `marin-community/marin-tokenizer`) by `scripts/prepare_data.sh`. The repository holds no data.

The study asks one question: what start value should the learned gain of a residual branch have when the network trains under hyperball optimization (MuonH and AdamH keep every matrix at a fixed norm)? The model is Qwen3 130M with sandwich norm: each layer writes `x + rms_norm(attn(x), g)`, and the gain `g` of that output norm (`post_attn_layernorm`) starts at 1.0 in the baseline. The arms change this start value (0 to 2), the MLP-output gain, the gain's learning rate, the depth (6, 12, 24 layers), the residual design (8 designs with a LayerScale start), the init rule of the matrices, and the training length (short runs of 2.6B tokens, and one epoch of 64.65B tokens at 130M to 1.2B). The metric is Dev AgenticBPB: bits per UTF-8 byte of the command arguments that the agent writes in tool calls (`bpb_tool_args`), on the 495 dev sessions. Lower is better.

## Layout

| path | what |
|---|---|
| `gain/`, `rules/`, `resdesign/` | short runs. `src/` is the base trainer (`train.py`, `model.py`, `nanotb_common.py`); each arm directory is a complete copy that differs from `src/` in one constant or one added file (`init_rule.py`). Byte copies of the code that ran; `SHA256SUMS` as on the cluster. |
| `nanotb/` | the judge (`judge.py --mode train`: trains an arm with `torchrun`, then scores it), the Dev AgenticBPB scorer (`score.py`, `bpb.py`), the training clock (`clock.py`). |
| `ladder/` | one-epoch runs: `train_ot.py` (trainer), `run_ot.py` (segments, resume, scoring), `code/model.py`, `tokenize_extra.py`, `store_check.py`; `scorer/nanotb/` is the scorer version the published ladder curves used; `reference/` holds the published baseline's first 50 losses and its Dev AgenticBPB curve. |
| `scripts/` | portable entry points: `prepare_data.sh`, `verify_data.py`, `setup_kernels.sh`, `smoke.sh`, `run_short.sh`, `run_ladder.sh`, `check_manifest.py`. |
| `data_pipeline/` | byte copy of `data/` of the public SWE-PreTrain repo (commit 3790e6b): download, convert, split, decontaminate. |
| `results/` | `short_runs.json` (Dev AgenticBPB of every finished short run, per seed), `ladder_curves.json` (every eval of the ladder runs), `compute.json` (every job: state, GPU-hours). |
| `MANIFEST.tsv` | SHA-256 of every code file, its source file and the source's SHA-256. |
| `cluster/` | reference only: the original Slurm scripts, the resdesign port and gate reports (`#SBATCH` lines are specific to the original cluster), CPU check scripts and figure scripts, the six original files that got path edits, and `PATH_EDITS.diff`. Nothing here runs outside that cluster. |

Code changes for portability: six files changed only the constants that held absolute paths (`cluster/PATH_EDITS.diff` shows the full diff, 26 lines). `ladder/train_ot.py`, `ladder/tokenize_extra.py`: data paths now come from `DATA_DIR`. `ladder/run_ot.py`: the scorer path comes from `LADDER_SCORER` (default `ladder/scorer`), the dev sessions from `DATA_DIR`. `nanotb/judge.py`, `nanotb/appl.py`, `ladder/scorer/nanotb/appl.py`: unused defaults (init-mode store, APPL toolkit) now come from environment variables. The code of every arm is unchanged.

## Setup

One Linux node with 8 H100 80GB GPUs, a CUDA 12.8 driver, gcc (for `torch.compile`), `pigz`, and internet.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-data.txt
bash scripts/setup_kernels.sh          # FlashAttention-3 kernel into the HF cache (the runs read it offline)
```

The runs used Python 3.12.11, torch 2.10.0+cu128, triton 3.6.0, numpy 2.5.5, tokenizers 0.23.3, kernels 0.19.1, huggingface_hub 2.5.0 (all pinned in `requirements.txt`) and the FA3 kernel `kernels-community/flash-attn3` version 1 (revision 7cb368cf, build `torch-stable-abi29-cu128`). `Dockerfile` (optional, untested) starts from `nvcr.io/nvidia/pytorch:25.03-py3` and installs the same pins.

With `uv`, use `uv pip install --index-strategy unsafe-best-match ...`: the PyTorch index also serves some pinned packages at other versions, and uv reads only the first index that has a package.

Every path is an environment variable with a relative default: `DATA_DIR=./data`, `OUT_DIR=./runs`, `NPROC=8`, `HF_HOME` (the HF cache).

## Data

```bash
bash scripts/prepare_data.sh dev       # short runs and the smoke test, ~13 GB
bash scripts/prepare_data.sh full      # + the ladder: ~124 GB of downloads, ~68 GB of text, ~250 GB of tokens
```

`dev` builds `DATA_DIR/dev/` from `nvidia/Open-SWE-Traces` v1.1 (agent `DeepSeek-V4-Flash-0731`): repositories are shuffled with `Random(0)`; 3% of them give the dev split (495 resolved sessions, 66 repositories, 16,191,950 tokens, 65,555,631 bytes), the rest give the train split (48,035 sessions, 3,447 repositories, 2,067,548,737 tokens). Each session is rendered in the Llama 3 chat format and tokenized as BOS + text + EOS (`tokens.bin`, uint32; `offsets.npy`, int64 [n, 2]). Every short run trains on `dev/train` and is scored on `dev/dev/sessions.jsonl.gz`.

`full` adds the 20 extra sources of the ladder's 21-source mix (`a`, `b1`-`b5`, `c1`-`c12`, `d1`, `d2`; 1,708,524 sessions): `data_pipeline/build_extra.py` removes every session that shares a repository, a task or a long string with the three evaluation splits, writes `DATA_DIR/extra/<s>/sessions.jsonl.gz`, and `ladder/tokenize_extra.py` tokenizes each into `DATA_DIR/store/<s>/`. Train plus the 20 sources hold 1,756,559 sessions and 64,650,629,491 tokens: one epoch of the ladder. `data_pipeline/README.md` gives every source with its dataset revision and licence (CC BY 4.0; OpenMDW-1.1 for `d1`, `d2`).

Every Hugging Face download is pinned to a commit SHA (`data_pipeline/mix_sources.json`, `data_pipeline/download_dev.py`). The dev data is `nvidia/Open-SWE-Traces` commit `4fa4c2ae9afc`: it holds the v1.1 files, and the `v1.1` tag itself was removed upstream in December 2026. Later commits re-chunk the parquet files and redact two strings in files that no source here reads.

`scripts/verify_data.py dev|full` (run at the end of `prepare_data.sh`) checks the result against `data_checksums.json`: per split and source the session, token and byte counts, the `tokens.bin` size, the SHA-256 of `offsets.npy`, and the SHA-256 of `tokens.bin` for the two dev splits and of `tokenizer.json`. The public pipeline was verified byte-identical to the data the runs read (`data_pipeline/README.md`, "Verification and Exactness").

## Smoke test (run first)

```bash
bash scripts/smoke.sh     # needs only the dev data; about 15 min on 8 GPUs
```

It checks every code file against `MANIFEST.tsv` and the four `SHA256SUMS`, runs 30 steps of `gain/pa0.25` through the judge with full dev scoring, runs 40 steps of the ladder trainer at 130m on the dev train split in two resumed segments with two scored evals, and runs the scorer alone. `python scripts/check_manifest.py` runs the first check alone.

## How to run

Short runs (gain, rules, resdesign): one arm at one seed per call. The judge copies the arm directory, runs `torchrun --standalone --nproc_per_node=$NPROC train.py --data DATA_DIR/dev --out ... --seed S`, then scores the model on the dev split. Seed S sets the init (seed S) and the data order (seed 42+S); the same S gives every arm the same data order. Protocol: 4,959 steps of 16 windows x 32,768 tokens (2.60B tokens), peak lr 0.02 (MuonH, AdamH) and 0.008 (Adam), constant for 20% of the steps, then linear to 0.

```bash
bash scripts/run_short.sh gain pa0.25 1          # -> runs/gain/pa0.25_s1/result.json, key dev_bpb_tool_args
```

Ladder runs: `scripts/run_ladder.sh SIZE G [SEED]` (below). Seed 0 is the data order and init of the published baseline run of that size, so G=1.0 seed 0 reproduces `ladder/reference/baseline_curve_<size>.json`.

Resume: a ladder run writes `RUN/ckpt/latest` every hour, at each of the 10 evals and before it stops. Run the same command again after any stop; it continues from the last checkpoint and scores only the evals not yet in `curve.jsonl`. `run_ot.py` ends a segment after 24 h (exit 99) and the script restarts it. Short runs do not resume: a run without `result.json` starts again from step 0 (about 17 min).

Wall time per run on 8 H100 (from the job records): a 6-layer short run takes 1,002-1,023 s (median 1,012 s: 940-951 s of training, then compile and scoring); a 24-layer run 2,849-2,870 s; 12 layers were not run yet (job limit 2,250 s per arm). Resdesign arms are estimated at 1,108 s (preln, lns) to 1,484 s (mhc) from the step-time factor of each design (`cluster/resdesign/run_resdesign.sh`). Ladder runs: 130m 9.2-10.6 h including 10 scorings; 300m 0.487 s/step (16.7 h of training); 520m 2.30 s/step (39.4 h); 1.2B 3.46 s/step (59.3 h).

Fewer GPUs: short runs take `NPROC=4` (or 2, 1; 16 windows must divide by NPROC). Each GPU then holds 16/NPROC windows of 32,768 tokens at once (the trainer has no gradient accumulation), which may not fit in 80 GB. Tested on two A100 80GB cards: `NPROC=2` runs out of memory in the first step (the logits of one card alone need 63 GiB), and four A100 40GB cards run out of memory too. `NPROC=4` on four A100 80GB cards passed the short run (30 steps), the scoring of all dev sessions and the scorer alone. The data order and the optimizer are unchanged, so results should match up to float reduction order; the wall cap scales by 8/NPROC. The ladder needs 8 GPUs as shipped: `run_ot.py` starts `train_ot.py` with `--nproc_per_node=8` and scores on 8 GPUs; to use fewer, change those two numbers and pass `--micro 1` (gradient accumulation) if memory runs out. With both numbers set to 2 on two A100 80GB cards, a 40-step 130m run with a resume at step 20 ran to the end.

Score any checkpoint alone:

```bash
PYTHONPATH=. python -m nanotb.score --submission gain/pa0.25 --ckpt runs/gain/pa0.25_s1/seed1/run \
    --sessions data/dev/dev/sessions.jsonl.gz --gpus 8 --out score.json          # short runs; key bpb_tool_args
cd ladder && PYTHONPATH=scorer python -m nanotb.score --submission code --ckpt ../runs/ladder/130m_g0.25/eval/step_123311 \
    --sessions ../data/dev/dev/sessions.jsonl.gz --gpus 8 --out score.json       # ladder checkpoints: run from ladder/,
                                                                                  # or the root nanotb/ shadows the scorer
```

## Candidates

State: done = result in `results/`; queued = submitted, not yet run (each was approved; none is held); cancelled = submitted and withdrawn before it ran. Dev AgenticBPB is the mean over the finished seeds (n = number of seeds). Seeds 1-6 of every arm share the data order of their seed number, so arms compare in pairs at the same seed. Short runs: 4,959 steps, 2.60B tokens each.

### Short runs

#### gain

| arm | what it changes | code | command | state (seeds) | Dev AgenticBPB mean (n) |
|---|---|---|---|---|---|
| pa1.0 | baseline: Qwen3 130M, sandwich norm; post_attn_layernorm gain starts at 1.0 (= src/) | `gain/pa1.0/` | `for s in 1 2 3 4 5 6; do scripts/run_short.sh gain pa1.0 $s; done` | done (1,2,3,4,5,6) | 0.20408 (6) |
| pa0.0 | post_attn_layernorm gain starts at 0.0 | `gain/pa0.0/` | `for s in 1 2 3; do scripts/run_short.sh gain pa0.0 $s; done` | queued (1,2,3); cancelled (4,5,6) | - |
| pa0.0625 | post_attn_layernorm gain starts at 0.0625 | `gain/pa0.0625/` | `for s in 1 2 3; do scripts/run_short.sh gain pa0.0625 $s; done` | queued (1,2,3); cancelled (4,5,6) | - |
| pa0.0_pm0.0 | attention gain starts at 0.0, MLP-output gain at 0.0 | `gain/pa0.0_pm0.0/` | `for s in 1 2 3; do scripts/run_short.sh gain pa0.0_pm0.0 $s; done` | queued (1,2,3); cancelled (4,5,6) | - |
| pa0.125 | post_attn_layernorm gain starts at 0.125 | `gain/pa0.125/` | `for s in 1 2 3; do scripts/run_short.sh gain pa0.125 $s; done` | queued (1,2,3); cancelled (4,5,6) | - |
| pa0.125_pm0.5 | attention gain starts at 0.125, MLP-output gain at 0.5 | `gain/pa0.125_pm0.5/` | `for s in 1 2 3 4; do scripts/run_short.sh gain pa0.125_pm0.5 $s; done` | done (1,2,3,4); cancelled (5,6) | 0.20207 (4) |
| pa0.25 | post_attn_layernorm gain starts at 0.25 | `gain/pa0.25/` | `for s in 1 2 3 4 5 6; do scripts/run_short.sh gain pa0.25 $s; done` | done (1,2,3,4,5,6) | 0.19949 (6) |
| pa0.25_frozen | attention gain fixed at 0.25 (lr 0) | `gain/pa0.25_frozen/` | `for s in 1 2 3 4; do scripts/run_short.sh gain pa0.25_frozen $s; done` | done (1,2,3,4); cancelled (5,6) | 0.20477 (4) |
| pa0.25_lr0.25 | attention gain starts at 0.25, its Adam lr x0.25 | `gain/pa0.25_lr0.25/` | `for s in 1 2 3 4 5 6; do scripts/run_short.sh gain pa0.25_lr0.25 $s; done` | done (1,2,3,4,5,6) | 0.20122 (6) |
| pa0.25_pm0.25 | attention gain starts at 0.25, MLP-output gain at 0.25 | `gain/pa0.25_pm0.25/` | `for s in 1 2 3 4 5 6; do scripts/run_short.sh gain pa0.25_pm0.25 $s; done` | done (1,2,3,4,5,6) | 0.20356 (6) |
| pa0.5 | post_attn_layernorm gain starts at 0.5 | `gain/pa0.5/` | `for s in 1 2 3 4 5 6; do scripts/run_short.sh gain pa0.5 $s; done` | done (1,2,3,4,5,6) | 0.20303 (6) |
| pa0.5_pm2.0 | attention gain starts at 0.5, MLP-output gain at 2.0 | `gain/pa0.5_pm2.0/` | `for s in 1 2 3 4; do scripts/run_short.sh gain pa0.5_pm2.0 $s; done` | done (1,2,3,4); cancelled (5,6) | 0.20086 (4) |
| pa1.0_frozen | attention gain fixed at 1.0 (lr 0) | `gain/pa1.0_frozen/` | `for s in 1 2 3 4; do scripts/run_short.sh gain pa1.0_frozen $s; done` | done (1,2,3,4); cancelled (5,6) | 0.20486 (4) |
| pa1.0_lr4 | attention gain starts at 1.0, its Adam lr x4 | `gain/pa1.0_lr4/` | `for s in 1 2 3 4 5 6; do scripts/run_short.sh gain pa1.0_lr4 $s; done` | done (1,2,3,4,5,6) | 0.20162 (6) |
| pa1.0_pm4.0 | attention gain starts at 1.0, MLP-output gain at 4.0 | `gain/pa1.0_pm4.0/` | `for s in 1 2 3 4; do scripts/run_short.sh gain pa1.0_pm4.0 $s; done` | done (1,2,3,4); cancelled (5,6) | 0.20260 (4) |
| pa2.0 | post_attn_layernorm gain starts at 2.0 | `gain/pa2.0/` | `for s in 1 2 3 4 5 6; do scripts/run_short.sh gain pa2.0 $s; done` | done (1,2,3,4,5,6) | 0.20552 (6) |
| pa2.0_pm2.0 | attention gain starts at 2.0, MLP-output gain at 2.0 | `gain/pa2.0_pm2.0/` | `for s in 1 2 3 4; do scripts/run_short.sh gain pa2.0_pm2.0 $s; done` | done (1,2,3,4); cancelled (5,6) | 0.20430 (4) |
| paprof | per-layer start of the attention gain = mean trained gains of pa1.0 (0.60, 0.62, 0.75, 0.94, 1.53, 2.13) | `gain/paprof/` | `for s in 1 2 3 4 5 6; do scripts/run_short.sh gain paprof $s; done` | done (1,2,3,4,5,6) | 0.20330 (6) |
| pm0.0 | post_mlp_layernorm gain starts at 0.0 (attention gain 1.0) | `gain/pm0.0/` | `for s in 1 2 3; do scripts/run_short.sh gain pm0.0 $s; done` | queued (1,2,3); cancelled (4,5,6) | - |
| pm0.25 | post_mlp_layernorm gain starts at 0.25 (attention gain 1.0) | `gain/pm0.25/` | `for s in 1 2 3 4 5 6; do scripts/run_short.sh gain pm0.25 $s; done` | done (1,2,3,4,5,6) | 0.20597 (6) |
| pm2.0 | post_mlp_layernorm gain starts at 2.0 (attention gain 1.0) | `gain/pm2.0/` | `for s in 1 2 3 4 5 6; do scripts/run_short.sh gain pm2.0 $s; done` | done (1,2,3,4,5,6) | 0.20344 (6) |
| pn_as0.25 | pre-norm only (no output norms), trainable attention-write scale starts at 0.25 | `gain/pn_as0.25/` | `for s in 1 2 3 4 5 6; do scripts/run_short.sh gain pn_as0.25 $s; done` | done (1,2,3,4,5,6) | 0.20127 (6) |
| pn_as1.0 | pre-norm only (no output norms), trainable attention-write scale starts at 1.0 | `gain/pn_as1.0/` | `for s in 1 2 3 4 5 6; do scripts/run_short.sh gain pn_as1.0 $s; done` | done (1,2,3,4,5,6) | 0.20526 (6) |
| sd12_pa0.125 | 12 layers, attention gain starts at 0.125 | `gain/sd12_pa0.125/` | `for s in 1 2 3; do scripts/run_short.sh gain sd12_pa0.125 $s; done` | queued (1,2,3) | - |
| sd12_pa0.25 | 12 layers, attention gain starts at 0.25 | `gain/sd12_pa0.25/` | `for s in 1 2 3; do scripts/run_short.sh gain sd12_pa0.25 $s; done` | queued (1,2,3) | - |
| sd12_pa0.5 | 12 layers, attention gain starts at 0.5 | `gain/sd12_pa0.5/` | `for s in 1 2 3; do scripts/run_short.sh gain sd12_pa0.5 $s; done` | queued (1,2,3) | - |
| sd12_pa1.0 | 12 layers, attention gain starts at 1.0 | `gain/sd12_pa1.0/` | `for s in 1 2 3; do scripts/run_short.sh gain sd12_pa1.0 $s; done` | queued (1,2,3) | - |
| sd24_pa0.125 | 24 layers, attention gain starts at 0.125 | `gain/sd24_pa0.125/` | `for s in 1 2 3; do scripts/run_short.sh gain sd24_pa0.125 $s; done` | done (1); queued (2,3) | 0.16538 (1) |
| sd24_pa0.25 | 24 layers, attention gain starts at 0.25 | `gain/sd24_pa0.25/` | `for s in 1 2 3; do scripts/run_short.sh gain sd24_pa0.25 $s; done` | done (1,2); queued (3) | 0.16691 (2) |
| sd24_pa0.5 | 24 layers, attention gain starts at 0.5 | `gain/sd24_pa0.5/` | `for s in 1 2 3; do scripts/run_short.sh gain sd24_pa0.5 $s; done` | done (1); queued (2,3) | 0.16733 (1) |
| sd24_pa1.0 | 24 layers, attention gain starts at 1.0 | `gain/sd24_pa1.0/` | `for s in 1 2 3; do scripts/run_short.sh gain sd24_pa1.0 $s; done` | done (1,2); queued (3) | 0.17271 (2) |

#### rules

| arm | what it changes | code | command | state (seeds) | Dev AgenticBPB mean (n) |
|---|---|---|---|---|---|
| kaiming_normal | every block matrix scaled to Kaiming normal SD sqrt(2/fan_in) | `rules/kaiming_normal/` | `for s in 1 2 3; do scripts/run_short.sh rules kaiming_normal $s; done` | done (1,2,3) | 0.20341 (3) |
| kaiming_postact | sqrt(2) gain on down_proj only (forward no-op on Qwen3: not run) | `rules/kaiming_postact/` | `for s in 1 2 3; do scripts/run_short.sh rules kaiming_postact $s; done` | not run | - |
| mimetic | mimetic attention init (Trockman and Kolter 2023) | `rules/mimetic/` | `for s in 1 2 3; do scripts/run_short.sh rules mimetic $s; done` | done (1,2,3) | 0.20250 (3) |
| orthogonal | every block matrix made orthogonal at its reference norm | `rules/orthogonal/` | `for s in 1 2 3; do scripts/run_short.sh rules orthogonal $s; done` | done (1,2,3) | 0.20239 (3) |
| orthogonal_pa0.25 | orthogonal + attention gain starts at 0.25 | `rules/orthogonal_pa0.25/` | `for s in 1 2 3; do scripts/run_short.sh rules orthogonal_pa0.25 $s; done` | done (1,2,3) | 0.19893 (3) |
| pytorch_default | every block matrix scaled to nn.Linear default SD 1/sqrt(3 fan_in) | `rules/pytorch_default/` | `for s in 1 2 3; do scripts/run_short.sh rules pytorch_default $s; done` | done (1,2,3) | 0.20276 (3) |
| unigram | start logits = train-split unigram log-probabilities (embedding shift + lm_head tilt) | `rules/unigram/` | `for s in 1 2 3; do scripts/run_short.sh rules unigram $s; done` | done (1,2,3) | 0.22469 (3) |
| xavier_normal | every block matrix scaled to Xavier normal SD | `rules/xavier_normal/` | `for s in 1 2 3; do scripts/run_short.sh rules xavier_normal $s; done` | done (1,2,3) | 0.20261 (3) |
| xavier_normal_pa0.25 | Xavier normal + attention gain starts at 0.25 | `rules/xavier_normal_pa0.25/` | `for s in 1 2 3; do scripts/run_short.sh rules xavier_normal_pa0.25 $s; done` | done (1,2,3) | 0.19937 (3) |

#### resdesign

| arm | what it changes | code | command | state (seeds) | Dev AgenticBPB mean (n) |
|---|---|---|---|---|---|
| attnres_block_ls0.125 | residual design attnres_block, attention LayerScale starts at 0.125 (MLP 1.0) | `resdesign/attnres_block_ls0.125/` | `for s in 1; do scripts/run_short.sh resdesign attnres_block_ls0.125 $s; done` | queued (1); cancelled (2,3) | - |
| attnres_block_ls0.25 | residual design attnres_block, attention LayerScale starts at 0.25 (MLP 1.0) | `resdesign/attnres_block_ls0.25/` | `for s in 1; do scripts/run_short.sh resdesign attnres_block_ls0.25 $s; done` | queued (1); cancelled (2,3) | - |
| attnres_block_ls0.5 | residual design attnres_block, attention LayerScale starts at 0.5 (MLP 1.0) | `resdesign/attnres_block_ls0.5/` | `for s in 1; do scripts/run_short.sh resdesign attnres_block_ls0.5 $s; done` | queued (1); cancelled (2,3) | - |
| attnres_block_ls1.0 | residual design attnres_block, attention LayerScale starts at 1.0 (MLP 1.0) | `resdesign/attnres_block_ls1.0/` | `for s in 1; do scripts/run_short.sh resdesign attnres_block_ls1.0 $s; done` | queued (1); cancelled (2,3) | - |
| attnres_block_ls2.0 | residual design attnres_block, attention LayerScale starts at 2.0 (MLP 1.0) | `resdesign/attnres_block_ls2.0/` | `for s in 1; do scripts/run_short.sh resdesign attnres_block_ls2.0 $s; done` | queued (1); cancelled (2,3) | - |
| attnres_ls0.125 | residual design attnres, attention LayerScale starts at 0.125 (MLP 1.0) | `resdesign/attnres_ls0.125/` | `for s in 1; do scripts/run_short.sh resdesign attnres_ls0.125 $s; done` | queued (1); cancelled (2,3) | - |
| attnres_ls0.25 | residual design attnres, attention LayerScale starts at 0.25 (MLP 1.0) | `resdesign/attnres_ls0.25/` | `for s in 1; do scripts/run_short.sh resdesign attnres_ls0.25 $s; done` | queued (1); cancelled (2,3) | - |
| attnres_ls0.5 | residual design attnres, attention LayerScale starts at 0.5 (MLP 1.0) | `resdesign/attnres_ls0.5/` | `for s in 1; do scripts/run_short.sh resdesign attnres_ls0.5 $s; done` | queued (1); cancelled (2,3) | - |
| attnres_ls1.0 | residual design attnres, attention LayerScale starts at 1.0 (MLP 1.0) | `resdesign/attnres_ls1.0/` | `for s in 1; do scripts/run_short.sh resdesign attnres_ls1.0 $s; done` | queued (1); cancelled (2,3) | - |
| attnres_ls2.0 | residual design attnres, attention LayerScale starts at 2.0 (MLP 1.0) | `resdesign/attnres_ls2.0/` | `for s in 1; do scripts/run_short.sh resdesign attnres_ls2.0 $s; done` | queued (1); cancelled (2,3) | - |
| deepnorm_ls0.125 | residual design deepnorm, attention LayerScale starts at 0.125 (MLP 1.0) | `resdesign/deepnorm_ls0.125/` | `for s in 1; do scripts/run_short.sh resdesign deepnorm_ls0.125 $s; done` | queued (1); cancelled (2,3) | - |
| deepnorm_ls0.25 | residual design deepnorm, attention LayerScale starts at 0.25 (MLP 1.0) | `resdesign/deepnorm_ls0.25/` | `for s in 1; do scripts/run_short.sh resdesign deepnorm_ls0.25 $s; done` | queued (1); cancelled (2,3) | - |
| deepnorm_ls0.5 | residual design deepnorm, attention LayerScale starts at 0.5 (MLP 1.0) | `resdesign/deepnorm_ls0.5/` | `for s in 1; do scripts/run_short.sh resdesign deepnorm_ls0.5 $s; done` | queued (1); cancelled (2,3) | - |
| deepnorm_ls1.0 | residual design deepnorm, attention LayerScale starts at 1.0 (MLP 1.0) | `resdesign/deepnorm_ls1.0/` | `for s in 1; do scripts/run_short.sh resdesign deepnorm_ls1.0 $s; done` | queued (1); cancelled (2,3) | - |
| deepnorm_ls2.0 | residual design deepnorm, attention LayerScale starts at 2.0 (MLP 1.0) | `resdesign/deepnorm_ls2.0/` | `for s in 1; do scripts/run_short.sh resdesign deepnorm_ls2.0 $s; done` | queued (1); cancelled (2,3) | - |
| hc_ls0.125 | residual design hc, attention LayerScale starts at 0.125 (MLP 1.0) | `resdesign/hc_ls0.125/` | `for s in 1; do scripts/run_short.sh resdesign hc_ls0.125 $s; done` | queued (1); cancelled (2,3) | - |
| hc_ls0.25 | residual design hc, attention LayerScale starts at 0.25 (MLP 1.0) | `resdesign/hc_ls0.25/` | `for s in 1; do scripts/run_short.sh resdesign hc_ls0.25 $s; done` | queued (1); cancelled (2,3) | - |
| hc_ls0.5 | residual design hc, attention LayerScale starts at 0.5 (MLP 1.0) | `resdesign/hc_ls0.5/` | `for s in 1; do scripts/run_short.sh resdesign hc_ls0.5 $s; done` | queued (1); cancelled (2,3) | - |
| hc_ls1.0 | residual design hc, attention LayerScale starts at 1.0 (MLP 1.0) | `resdesign/hc_ls1.0/` | `for s in 1; do scripts/run_short.sh resdesign hc_ls1.0 $s; done` | queued (1); cancelled (2,3) | - |
| hc_ls2.0 | residual design hc, attention LayerScale starts at 2.0 (MLP 1.0) | `resdesign/hc_ls2.0/` | `for s in 1; do scripts/run_short.sh resdesign hc_ls2.0 $s; done` | queued (1); cancelled (2,3) | - |
| keel_ls0.125 | residual design keel, attention LayerScale starts at 0.125 (MLP 1.0) | `resdesign/keel_ls0.125/` | `for s in 1; do scripts/run_short.sh resdesign keel_ls0.125 $s; done` | queued (1); cancelled (2,3) | - |
| keel_ls0.25 | residual design keel, attention LayerScale starts at 0.25 (MLP 1.0) | `resdesign/keel_ls0.25/` | `for s in 1; do scripts/run_short.sh resdesign keel_ls0.25 $s; done` | queued (1); cancelled (2,3) | - |
| keel_ls0.5 | residual design keel, attention LayerScale starts at 0.5 (MLP 1.0) | `resdesign/keel_ls0.5/` | `for s in 1; do scripts/run_short.sh resdesign keel_ls0.5 $s; done` | queued (1); cancelled (2,3) | - |
| keel_ls1.0 | residual design keel, attention LayerScale starts at 1.0 (MLP 1.0) | `resdesign/keel_ls1.0/` | `for s in 1; do scripts/run_short.sh resdesign keel_ls1.0 $s; done` | queued (1); cancelled (2,3) | - |
| keel_ls2.0 | residual design keel, attention LayerScale starts at 2.0 (MLP 1.0) | `resdesign/keel_ls2.0/` | `for s in 1; do scripts/run_short.sh resdesign keel_ls2.0 $s; done` | queued (1); cancelled (2,3) | - |
| lns_ls0.125 | residual design lns, attention LayerScale starts at 0.125 (MLP 1.0) | `resdesign/lns_ls0.125/` | `for s in 1; do scripts/run_short.sh resdesign lns_ls0.125 $s; done` | queued (1); cancelled (2,3) | - |
| lns_ls0.25 | residual design lns, attention LayerScale starts at 0.25 (MLP 1.0) | `resdesign/lns_ls0.25/` | `for s in 1; do scripts/run_short.sh resdesign lns_ls0.25 $s; done` | queued (1); cancelled (2,3) | - |
| lns_ls0.5 | residual design lns, attention LayerScale starts at 0.5 (MLP 1.0) | `resdesign/lns_ls0.5/` | `for s in 1; do scripts/run_short.sh resdesign lns_ls0.5 $s; done` | queued (1); cancelled (2,3) | - |
| lns_ls1.0 | residual design lns, attention LayerScale starts at 1.0 (MLP 1.0) | `resdesign/lns_ls1.0/` | `for s in 1; do scripts/run_short.sh resdesign lns_ls1.0 $s; done` | queued (1); cancelled (2,3) | - |
| lns_ls2.0 | residual design lns, attention LayerScale starts at 2.0 (MLP 1.0) | `resdesign/lns_ls2.0/` | `for s in 1; do scripts/run_short.sh resdesign lns_ls2.0 $s; done` | queued (1); cancelled (2,3) | - |
| mhc_ls0.125 | residual design mhc, attention LayerScale starts at 0.125 (MLP 1.0) | `resdesign/mhc_ls0.125/` | `for s in 1; do scripts/run_short.sh resdesign mhc_ls0.125 $s; done` | queued (1); cancelled (2,3) | - |
| mhc_ls0.25 | residual design mhc, attention LayerScale starts at 0.25 (MLP 1.0) | `resdesign/mhc_ls0.25/` | `for s in 1; do scripts/run_short.sh resdesign mhc_ls0.25 $s; done` | queued (1); cancelled (2,3) | - |
| mhc_ls0.5 | residual design mhc, attention LayerScale starts at 0.5 (MLP 1.0) | `resdesign/mhc_ls0.5/` | `for s in 1; do scripts/run_short.sh resdesign mhc_ls0.5 $s; done` | queued (1); cancelled (2,3) | - |
| mhc_ls1.0 | residual design mhc, attention LayerScale starts at 1.0 (MLP 1.0) | `resdesign/mhc_ls1.0/` | `for s in 1; do scripts/run_short.sh resdesign mhc_ls1.0 $s; done` | queued (1); cancelled (2,3) | - |
| mhc_ls2.0 | residual design mhc, attention LayerScale starts at 2.0 (MLP 1.0) | `resdesign/mhc_ls2.0/` | `for s in 1; do scripts/run_short.sh resdesign mhc_ls2.0 $s; done` | queued (1); cancelled (2,3) | - |
| preln_const_ls1.0 | gate check: pre-LN + constant gate sigmoid(theta), LayerScale 1.0 | `resdesign/preln_const_ls1.0/` | `for s in 1 2 3; do scripts/run_short.sh resdesign preln_const_ls1.0 $s; done` | cancelled (1,2,3) | - |
| preln_g1_ls0.25 | gate check: pre-LN + gate g1, LayerScale 0.25 | `resdesign/preln_g1_ls0.25/` | `for s in 1 2 3; do scripts/run_short.sh resdesign preln_g1_ls0.25 $s; done` | cancelled (1,2,3) | - |
| preln_g1_ls1.0 | gate check: pre-LN + per-channel sigmoid output gate g1, LayerScale 1.0 | `resdesign/preln_g1_ls1.0/` | `for s in 1 2 3; do scripts/run_short.sh resdesign preln_g1_ls1.0 $s; done` | cancelled (1,2,3) | - |
| preln_ls0.125 | residual design preln, attention LayerScale starts at 0.125 (MLP 1.0) | `resdesign/preln_ls0.125/` | `for s in 1; do scripts/run_short.sh resdesign preln_ls0.125 $s; done` | queued (1); cancelled (2,3) | - |
| preln_ls0.25 | residual design preln, attention LayerScale starts at 0.25 (MLP 1.0) | `resdesign/preln_ls0.25/` | `for s in 1; do scripts/run_short.sh resdesign preln_ls0.25 $s; done` | queued (1); cancelled (2,3) | - |
| preln_ls0.5 | residual design preln, attention LayerScale starts at 0.5 (MLP 1.0) | `resdesign/preln_ls0.5/` | `for s in 1; do scripts/run_short.sh resdesign preln_ls0.5 $s; done` | queued (1); cancelled (2,3) | - |
| preln_ls1.0 | residual design preln, attention LayerScale starts at 1.0 (MLP 1.0) | `resdesign/preln_ls1.0/` | `for s in 1; do scripts/run_short.sh resdesign preln_ls1.0 $s; done` | queued (1); cancelled (2,3) | - |
| preln_ls2.0 | residual design preln, attention LayerScale starts at 2.0 (MLP 1.0) | `resdesign/preln_ls2.0/` | `for s in 1; do scripts/run_short.sh resdesign preln_ls2.0 $s; done` | queued (1); cancelled (2,3) | - |
| sandwich_g1_pa0.25 | gate check: sandwich + gate g1, attention gain 0.25 | `resdesign/sandwich_g1_pa0.25/` | `for s in 1 2 3; do scripts/run_short.sh resdesign sandwich_g1_pa0.25 $s; done` | cancelled (1,2,3) | - |
| sandwich_g1_pa1.0 | gate check: sandwich + gate g1, attention gain 1.0 | `resdesign/sandwich_g1_pa1.0/` | `for s in 1 2 3; do scripts/run_short.sh resdesign sandwich_g1_pa1.0 $s; done` | cancelled (1,2,3) | - |

The `rules` arms apply `init_rule.py` after the reference draw; their baseline is `gain/pa1.0` at the same seed. Resdesign arms are generated from `resdesign/src/` by `resdesign/make_arms.py` (`cluster/resdesign/PORT_REPORT.md` describes the 8 designs, `cluster/resdesign/GATE_REPORT.md` the gate arms).

### Ladder (one epoch, 64.65B tokens)

Start gain G of every `post_attn_layernorm`; everything else is the published baseline recipe of that size (Marin's Qwen3 MuonH ladder: 130m 6 layers x 512, 300m 12 x 768, 520m 24 x 1024, 1.2B 16 x 2048). Seed-0 baselines (G=1.0) are the published runs; they were not rerun here.

| run | what it changes | code | command | steps (tokens) | state | Dev AgenticBPB |
|---|---|---|---|---|---|---|
| 130m G=1.0 seed 0 | the published baseline (reference; not rerun in this study) | `ladder/` | `scripts/run_ladder.sh 130m 1.0` | 123,311 (64.65B) | reference | 0.17298 |
| 130m G=0.25 seed 0 | post_attn_layernorm gain starts at 0.25 | `ladder/` | `scripts/run_ladder.sh 130m 0.25` | 123,311 (64.65B) | done | 0.17096 |
| 130m G=1.0 seed 1 | baseline, second seed | `ladder/` | `scripts/run_ladder.sh 130m 1.0 1` | 123,311 (64.65B) | done | 0.17370 |
| 130m G=0.25 seed 1 | start 0.25, second seed | `ladder/` | `scripts/run_ladder.sh 130m 0.25 1` | 123,311 (64.65B) | done | 0.17140 |
| 130m G=1.0 and 0.25 seed 2; G=0.5 seeds 1, 2 | third seed; start 0.5 | `ladder/` | `scripts/run_ladder.sh 130m 1.0 2` (and so on) | 123,311 (64.65B) | cancelled, not run | - |
| 300m G=1.0 seed 0 | the published baseline (reference) | `ladder/` | `scripts/run_ladder.sh 300m 1.0` | 123,311 (64.65B) | reference | 0.12733 |
| 300m G=0.25 seed 0 | start 0.25 | `ladder/` | `scripts/run_ladder.sh 300m 0.25` | 123,311 (64.65B) | queued; checkpoint at step 61,656 | 0.18152 at step 61,656 (baseline 0.18249) |
| 300m G=1.0 and 0.25 seed 1 | second seed | `ladder/` | `scripts/run_ladder.sh 300m 1.0 1` (and so on) | 123,311 (64.65B) | cancelled, not run | - |
| 520m G=1.0 seed 0 | the published baseline (reference) | `ladder/` | `scripts/run_ladder.sh 520m 1.0` | 61,655 (64.65B) | reference | 0.10264 |
| 520m G=0.25 seed 0 | start 0.25 | `ladder/` | `scripts/run_ladder.sh 520m 0.25` | 61,655 (64.65B) | queued; checkpoint at step 7,740 | 0.19082 at step 6,166 (baseline 0.20019) |
| 1.2B G=1.0 seed 0 | the published baseline (reference) | `ladder/` | `scripts/run_ladder.sh 1_2b 1.0` | 61,655 (64.65B) | reference | 0.09321 |
| 1.2B G=0.25 seed 0 | start 0.25 | `ladder/` | `scripts/run_ladder.sh 1_2b 0.25` | 61,655 (64.65B) | queued, not started | - |

Mean over seeds 0 and 1 at 130m: G=0.25 0.17118, G=1.0 0.17334 (n = 2 each; seed 0 of G=1.0 is the published run).

## Compute

H100 GPU-hours = wall hours x 8 GPUs, from the start and end of every job in the job records (`results/compute.json`), smoke tests included.

| family | jobs (state) | used (H100 GPU-h) | remaining, estimated (H100 GPU-h) |
|---|---|---:|---:|
| gain (short runs, incl. depth) | 63: 43 done, 12 queued, 8 cancelled | 256.5 | 170.0 (upper bound: queued jobs' time limits) |
| rules (incl. combo, unigram) | 10: 10 done | 54.4 | 0 |
| resdesign | 28: 1 done (smoke), 8 queued, 19 cancelled | 2.0 | 152.0 (upper bound: queued jobs' time limits) |
| ladder | 19: 4 done, 3 queued (two partly trained), 2 failed, 10 cancelled | 350.2 | 816.3 (see below) |
| **total** | | **663.1** | **1,138.3** |

Remaining ladder training (scoring not included): 520m G=0.25 resumes at step 7,740 of 61,655 at 2.30 s/step = 34.5 h = 275.6 GPU-h; 1.2B G=0.25 starts new, 61,655 steps at 3.46 s/step = 59.3 h = 474.1 GPU-h; 300m G=0.25 resumes at step 61,656 of 123,311 at 0.487 s/step = 8.3 h = 66.7 GPU-h. Used ladder hours include the published-baseline probes and two segments of each 130m run; the published seed-0 baseline runs themselves were trained before this study and are not counted.
