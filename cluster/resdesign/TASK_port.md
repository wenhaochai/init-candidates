# Task: port 8 residual designs onto the nanotb Qwen3 130m trainer, with a LayerScale on every branch

Write your report to /scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_resdesign/PORT_REPORT.md
(create it early as a skeleton, fill it as you go). Work only inside
/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_resdesign/ (git worktree nanotb-init, branch init-rule;
you may commit there, do NOT push). Read-only: everything else (marin-pls, nanotb, nanosft).

## Goal
The init study found that starting the attention-output gain of Qwen3 130m (Sandwich-LN: x <- x + g * RMSNorm(attn_out))
at 0.25 instead of 1.0 lowers Dev AgenticBPB by 0.0046. We now ask, for each residual design, which start of the
attention branch's write is best. Owner decision: one uniform knob, a LayerScale: every design multiplies each
sublayer's branch output F by a learned per-channel vector (length D=512) before that output meets the residual
stream: lambda_attn (start = LS_ATTN, swept) and lambda_mlp (start = LS_MLP = 1.0, fixed). Both trained by the
trainer's existing Adam group of the norm weights (same lr, betas, eps 1e-20, NO weight decay, like every gain here).

## Base code
Start from /scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_gain/src/{model.py,train.py,nanotb_common.py}
(the Qwen3 130m MuonH trainer: 6 layers, hidden 512, Sandwich-LN = post_attn_layernorm/post_mlp_layernorm; MuonH on
every 2-D block matrix, AdamH on lm_head, Adam on embedding + 1-D params). Copy it to qwen3_resdesign/src/ and add a
CONFIG field `depth_arch` and module constants LS_ATTN, LS_MLP. `depth_arch="sandwich"` must stay bit-identical to the
base (no LayerScale in sandwich: its post-norm gains already are the knob; assert this in a test).

## The designs (copy the definitions EXACTLY from the owner's JAX code)
Reference: /scratch/gpfs/KARTHIKN/wc9403/project/marin-pls/experiments/references/depth_arch_qwen3.py (docstring
lines 1-160 define every design; the code below it implements them in JAX/haliax). Port, with the default variant
flags (dynamic routing, no variant options):
  preln, lns, deepnorm, keel, hc (m=4, dynamic), mhc (m=4, Sinkhorn 20 rounds as specified), attnres (full),
  attnres_block (8 blocks; with 6 layers = 12 sublayers, follow the JAX code's block size rule exactly and state what
  it gives at 6 layers).
Also port each design's init details (deepnorm's (8L)^-1/4 weight scaling, hc/mhc's 1/sqrt(m) on o_proj and down_proj,
mhc's bias inits, attnres zero pseudo-queries and key gains 1, the final head mix of attnres, the readout: sum of streams
for hc/mhc). The PyTorch preln must equal
/scratch/gpfs/KARTHIKN/wc9403/project/nanotb/nanosft/arch/decomp_qwen3/no_postnorm/model.py in function (it is the
arch ablation's pre-norm Qwen3). PyTorch mHC and AttnRes code exists in nanosft/arch/deepseek_v4_1_flash/model.py and
nanosft/arch/kimi_k3/model.py and may help, but the JAX definitions win where they differ.
Where LayerScale sits: F is the branch output exactly where the JAX code adds it to the state: for preln/lns/keel/moda
style h + F, use h + lambda*F; deepnorm LN(a h + lambda*F); keel RN_post(a h + lambda*F(...)); hc/mhc
H <- H A + w (x) (lambda*F); attnres/attnres_block: the sublayer's output source v_i = lambda*F_i (so it enters both
the running sums and the mix). Document each placement in the report.
Optimizer: HC/mHC weights, attnres pseudo-queries and key gains get their own Adam with eps 1e-8 at the recipe's Adam
lr (as the JAX code does; read why in its docstring); their 2-D tensors must NOT go to MuonH. LayerScale vectors go to
the existing 1-D Adam group. Count and print parameters per group.

## Arms
Generate arm directories qwen3_resdesign/<arch>_ls<g>/ (model.py, plus train.py if it differs) for
arch in {preln, lns, deepnorm, keel, hc, mhc, attnres, attnres_block} and g in {2.0, 1.0, 0.5, 0.25, 0.125}: 40 arms
that differ from src/ only in the constants (depth_arch, LS_ATTN). Write make_arms.py and SHA256SUMS
(sha256sum of every arm file and src/*.py).

## Run script
Write qwen3_resdesign/run_resdesign.sh modeled exactly on
/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_gain/run_gain.sh (same judge call, protocol, env,
packed_task, outputs into /scratch/gpfs/KARTHIKN/wc9403/marin_store_big/init_qwen3_resdesign/<arm>_s<seed>), args
ARMS="...", SEED=N, SMOKE=1 (SMOKE: every arch at ls 0.25, seed 1, 30 steps each, into a smoke dir, printing steps/s
and peak memory per arch). Keep the #SBATCH header style, --comment=fetchable, and compute a --time per typical call
from the base's 1,014 s wall plus your estimate of each design's slowdown (say how you estimated). Do NOT submit it.

## Tests (CPU only, run them: della-vis1 via ssh, `nice -n 19`, torch threads 2; python
/scratch/gpfs/KARTHIKN/wc9403/project/slowrun-venv/bin/python -B). Put them in qwen3_resdesign/checks/.
1. sandwich arm: state dict and forward bit-identical to src base (same seed).
2. preln_ls1.0: forward equal to decomp_qwen3/no_postnorm at the same weights (copy weights; LayerScale = 1) within
   bf16 rounding; report max abs diff of the logits.
3. Every design: at init, scaling LS_ATTN by s multiplies each attention branch output by exactly s where it joins
   the state (hook it); MLP unchanged at layer 0.
4. Cross-check against the JAX code at init: find how marin-pls runs scripts/della/depth_arch_cpu_test.py on CPU
   (its header, or `uv run` in /scratch/gpfs/KARTHIKN/wc9403/project/marin-pls; do not install into or modify that repo;
   if a venv is needed, find an existing one, e.g. look for .venv dirs under /scratch/gpfs/KARTHIKN/wc9403/project/marin*).
   For a tiny config (2 layers, hidden 64, 4 heads, vocab 256, seq 16), build the JAX model of each design, copy its
   weights into the PyTorch model, and compare the final hidden state on the same tokens (report rel. error; expect
   < 1e-2 in f32). If the JAX side cannot be run in reasonable effort, say so, and instead do a line-by-line review of
   each design against the JAX source, quoting the JAX lines next to yours.
5. One optimizer step on CPU for each design (tiny config) runs, with finite loss, and the HC/AttnRes params get the
   eps-1e-8 Adam.

## Report
For each design: the formula you implemented, where LayerScale sits, init, param groups, test results, any deviation
from the JAX code and why, and the estimated step-time factor. End with a list of open risks.

Rules: run every step in the foreground (Bash timeout up to 600000 ms, split long steps). Do NOT use run_in_background,
Monitor, subagents (Agent/Task), ScheduleWakeup or CronCreate. Do NOT submit jobs (no sbatch, no wq), do NOT push, do
NOT edit files outside qwen3_resdesign/. Never print or read keys or tokens. Do not stop before PORT_REPORT.md is
complete and all tests have run.
