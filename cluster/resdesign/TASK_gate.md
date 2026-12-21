# Task: gated-attention arms on the residual-design code (run after the port is done)

Write the report to /scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_resdesign/GATE_REPORT.md.
Work only inside /scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_resdesign/ (commit there, do NOT push).
First read PORT_REPORT.md, src/, make_arms.py, run_resdesign.sh and checks/ in that directory (the port of 8 residual
designs with a per-branch LayerScale onto the nanotb Qwen3 130m trainer).

## Question
Gated attention (Qiu et al. 2025, arXiv 2505.06708, position G1): Y' = SDPA_out (.) sigmoid(X W_g), X = the
pre-normalised attention input of the current token (the tensor q_proj reads), elementwise and head-specific (one gate
per head and channel, shape H*head_dim = 512), applied after SDPA and before o_proj. Their input-independent gate
(learned constants, init 0, so sigmoid = 0.5) got 41% of the full gain although it adds no non-linearity (a constant
diagonal scale can be folded into W_o). We ask how much of the gate's gain is just a smaller attention write.

## Add to src/ (default off; existing arms must stay bit-identical: re-run the existing checks)
- CONFIG field `attn_gate` in {"none", "g1", "const"}.
  g1: a Linear W_g of shape (H*head_dim, D), no bias, init exactly like q_proj (same rule, own draw from the seeded
      generator AFTER every existing draw so that all other tensors stay identical to the arm without the gate),
      a 2-D block matrix trained by MuonH like q_proj (Inkling's o_gate_proj is trained the same way).
  const: a 1-D parameter theta of length H*head_dim, init 0, gate sigmoid(theta) for every token, trained by the
      1-D Adam group (same as the LayerScale vectors; no weight decay).
- Gate in float32, multiply, cast back, as Inkling does (nanosft/init/ink/code/model.py, _attn_out_and_sconv).

## Arms (make_arms.py, SHA256SUMS, run_resdesign.sh ARMS must accept them)
  preln_g1_ls1.0        preln, gate g1, attention LayerScale 1.0
  preln_const_ls1.0     preln, gate const, LayerScale 1.0
  preln_g1_ls0.25       preln, gate g1, LayerScale 0.25
  sandwich_g1_pa1.0     sandwich (the base, post_attn_layernorm gain 1.0), gate g1
  sandwich_g1_pa0.25    sandwich, gate g1, post_attn_layernorm gain 0.25
(preln_ls0.5 and preln_ls1.0 already exist in the sweep and are the comparison arms. Note for the report: in sandwich
the post-attention RMSNorm removes any uniform scale of the gate, so a sandwich gain cannot come from a smaller
write; in preln it can.)

## Tests (CPU on della-vis1, nice -n 19, 2 threads, /scratch/gpfs/KARTHIKN/wc9403/project/slowrun-venv/bin/python -B)
1. Every non-gate tensor of each gate arm equals its no-gate arm at the same seed; the only extra tensors are the gate's.
2. const at init: the attention output before o_proj is exactly 0.5 x the no-gate one.
3. sandwich_g1 vs sandwich with a uniform gate c: the block output does not depend on c (post-norm cancels it).
4. g1 gate values at init on real tokens (dev train split as in docs/init/qwen3_combo_checks/calibrate_unigram.py):
   report mean and spread of sigmoid(X W_g) per layer.
5. Optimizer groups: W_g in MuonH, theta in Adam; one CPU step of each arm on a tiny config runs.

Rules: run every step in the foreground (Bash timeout up to 600000 ms). Do NOT use run_in_background, Monitor,
subagents, ScheduleWakeup or CronCreate. Do NOT submit jobs, push, or edit outside qwen3_resdesign/. Never read or
print keys or tokens. Do not stop before GATE_REPORT.md is complete and all tests have run.
