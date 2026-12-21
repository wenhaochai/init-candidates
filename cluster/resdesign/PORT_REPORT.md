# Port of 8 residual designs onto the nanotb Qwen3 130m trainer, with a LayerScale on every branch

Status: complete. All tests pass (CPU, della-vis1). Nothing is submitted or pushed.

## 1. Summary

- `src/` is `qwen3_gain/src/` plus the CONFIG field `depth_arch` (with `hc_streams=4` and `attnres_blocks=8`), the module
  constants `LS_ATTN` and `LS_MLP`, and 8 designs ported from
  `marin-pls/experiments/references/depth_arch_qwen3.py` (default flags, dynamic routing).
- The default is `depth_arch="sandwich"`. It is bit-identical to the base in its state dict, bf16 forward, optimizer
  groups and one MuonH step (test 1).
- The PyTorch port matches the JAX code on 18 cases (8 designs × {JAX init, random routing and norm weights}, plus
  attnres_block at 2 sublayers per block). Worst relative L2 error of the final hidden state: **2.5e-6** (f32; tolerance
  1e-2) (test 4).
- `preln_ls1.0` is bit-identical to `nanosft/arch/decomp_qwen3/no_postnorm`: logits max |diff| = **0** (test 2).
- 40 arms `<arch>_ls<g>/` differ from `src/` in 2 lines only. `SHA256SUMS` covers 123 files.
- **Finding that changes the plan:** with 6 layers, `attnres_block` (8 blocks) is the same function as `attnres`.
  The JAX rule `per_block = max(1, (2L) // attnres_blocks) = max(1, 12 // 8) = 1` gives 12 one-sublayer blocks. The JAX
  code itself gives identical outputs for the two designs (section 3.8). The 5 `attnres_block` arms repeat the
  `attnres` arms up to bf16 rounding. Section 9, risk 1 lists the options.

## 2. Common changes (src/)

`src/model.py` (diff against `qwen3_gain/src/model.py`):
- CONFIG: `depth_arch="sandwich"`, `hc_streams=4`, `attnres_blocks=8`. Constants `LS_ATTN = 1.0`, `LS_MLP = 1.0`.
  `NEW_PARAMS = ("hyper", "query", "key_gain")` names the routing parameters.
- `DT = torch.bfloat16`: the compute dtype, which replaces the literal `torch.bfloat16`. Checks set it to float32 for the
  f32 cross-check. The default leaves every op unchanged (test 1).
- `Block(c, layer)`: the sandwich branch registers exactly the base's tensors, in the base's order. Other designs have
  `post_norm=False` and get `ls_attn`, `ls_mlp` (length 512, start `LS_ATTN`, `LS_MLP`) and their own parameters.
- `Qwen3.hidden`: sandwich runs the base loop unchanged. Every other design runs `_design_state`, then the base's final
  RMSNorm.
- `_scaled(blk, l, j, F)` computes `lam * F` (f32 product, cast to DT) for every branch. The design's state update
  reads this tensor. The test hook `_TAP(l, j, F, lam F)` sees it.
- `compile_blocks()` also compiles the design pieces (`sub_qkv`, `sub_mlp`, the combine functions, hc/mhc routing,
  attnres mixes). Per-sublayer constants (lns factor, hc one-hot read, mhc bias constants) are passed as tensors, so
  layers do not recompile. The dynamo cache limit is raised to 64, because the attnres mix compiles one graph per
  source count (2 to 13).

`src/train.py`: section 4, plus `peak_mem_gb`, `depth_arch`, `ls_attn_init` and `param_groups` in `summary.json` and
`config.json`. One line prints the parameter count of every group.

## 3. Designs

Notation: F = branch output (attention after o_proj, MLP after down_proj). RN = RMSNorm with a learned weight. l =
0-based layer. k = 2l + j (j = 0 attention, j = 1 MLP). L = 6. m = 4. lam = LayerScale (`ls_attn` for j = 0, `ls_mlp`
for j = 1). JAX line numbers refer to `depth_arch_qwen3.py`.

### 3.1 preln
- Formula: `h <- h + lam F(RN(h))`. Final: `RN_final(h)`.
- LayerScale: JAX l.393 `h = h + f` becomes `h + lam*F`.
- Init: base draws. Pre-norms 1. LS as set.
- Parameters per layer: the base's minus the two post norms, plus 2 LS vectors.
- Equals no_postnorm when LS = 1 (test 2: bit-identical).

### 3.2 lns
- Formula: `h <- h + lam F(RN(h) * c_l)`, with `c_l = bf16(rsqrt(l + 1))` in both sublayers. JAX l.363:
  `x = x * jax.lax.rsqrt(... layer ... + 1.0).astype(x.dtype)`, applied after the pre-norm.
- LayerScale: as preln.

### 3.3 deepnorm
- Formula: `h <- LN(a h + lam F(h))`, `a = (2L)^(1/4) = 1.8612`. LN is a mean-centring LayerNorm with a weight and no
  bias (eps 1e-5). There is no pre-norm, so F reads h directly; q/k still pass the QK-norm.
- LayerScale: JAX l.382 `post(h * ((2 * L) ** 0.25) + f)` becomes `LN(a h + lam*F)`.
- Init: v, o, gate, up, down × `(8L)^(-1/4) = 0.3799` (JAX l.325). Checked against the JAX init ratio (0.5 at L = 2)
  and at L = 6.
- Parameters: `post_1` and `post_2` (LayerNorm weights). No `input_layernorm` or `post_attention_layernorm` (deviation 1).

### 3.4 keel
- Formula: `h <- RN_post(2L h + lam F(RN_pre(h)))`, with 2L = 12. Layer 0 attention: `h + lam F(RN_pre(h))`.
  Layer 0 MLP: `RN_post(h + lam F(RN_pre(h)))` (JAX l.386, l.388).
- LayerScale: inside the post norm, on F only.
- Parameters: pre-norms, `post_2` in every layer, `post_1` in layers 1 to 5. Layer 0 has no `post_1` (deviation 2).

### 3.5 hc (m = 4, dynamic)
- Formula, per sublayer, on streams H [N, m, D] in bf16:
  `Hn = RMS(H_s)` (no weight, eps 1e-6). Then:
  - `r = e_{k mod m} + read + s_0 tanh(Hn_s · w_read)`
  - `A = I + res + s_0 tanh(Hn_s · w_res)` (shape [s, o])
  - `w = 1 + write + s_1 tanh(Hn_o · w_write)`
  - `x = sum_s bf16(r_s) H_s`
  - `H_o <- sum_s bf16(A_so) H_s + bf16(w_o) (lam F(RN(x)))`
- The embedding is copied to all 4 streams. Readout: `sum_s H_s` in bf16 (JAX l.739, l.742).
- LayerScale: JAX l.442 `upd = write.astype(H.dtype) * f` becomes `w (x) (lam*F)`.
- Init: o_proj and down_proj × 1/sqrt(4) = 0.5 (JAX l.331). read, res, write, w_read, w_res, w_write = 0. scale = 0.01.
  The port's init matches the JAX init values.
- Parameters per sublayer: read 4, res 16, write 4, w_read 512, w_res 2,048, w_write 512, scale 2. Total 3,098; × 12 =
  37,176. All go to `adam_new`.

### 3.6 mhc (m = 4, Sinkhorn 20 rounds)
- Formula, per sublayer:
  - `mix = (flatten(H) @ bf16(phi)) * rsqrt(mean(H^2 over streams and D) + 1e-6)`, in f32. phi has shape (stream,
    embed, 24).
  - `logits = mix * gain + const + bias`. The 24 columns are read 4, write 4, residual 16 (out, in, row-major).
  - `r = sigmoid`, `w = 2 sigmoid`, `A = Sinkhorn_Liger(res)`: softmax over the inputs, then a column normalisation, then
    19 rounds of row + column normalisation, eps 1e-6.
  - `x = sum_i r_i H_i` (f32, cast to bf16).
  - `H_o <- sum_i A_oi H_i + w_o (lam F)` in f32, stored in bf16 (JAX l.503).
- Readout: the sum of the streams.
- LayerScale: JAX l.503 `write * f32(f)` becomes `w (x) (lam*F)`.
- Init: o and down × 0.5. phi = 0, bias offsets = 0, gains = 0.01. Bias constants: read +8 on stream k mod 4 and -8
  elsewhere; write 0; residual 0 on the diagonal and -8 off it (JAX `_mhc_constants`).
- Parameters per sublayer: phi 49,152, bias 24, gain 3. Total 49,179; × 12 = 590,148. All go to `adam_new`.

### 3.7 attnres (full, dynamic)
- Sources: `v_0` = the embedding, `v_i = lam F_i` for every sublayer output.
- Mix: `sum_i softmax_i((v_i · bf16(q*g)) / RMS(v_i)) v_i`, with f32 logits, f32 softmax, and bf16 weights in an f32
  sum. These are the numerics of JAX `_mix_buf`, which JAX's `attnres` scan uses.
- Inputs: layer 0's attention reads `v_0`. A layer's MLP reads the mix with its `query[1]`. The next layer's attention
  reads the mix with the next layer's `query[0]`. The head reads the mix with `final_query * final_key_gain`.
- LayerScale: JAX l.822 / l.827 `_put(V, R, ..., layer.branch(...))` stores `lam*F`. lam F therefore enters the
  keys (through 1/RMS) and the mixed values.
- Init: queries 0 (uniform mean), key gains 1, final pair 0 and 1.
- Parameters: (2 + 2) × 512 per layer + 1,024 = 13,312, all in `adam_new`. Layer 0's `query[0]` row always gets a zero
  gradient (softmax over one source), as in JAX.

### 3.8 attnres_block (8 blocks)
- Rule: the JAX loop (l.887). `per_block = max(1, (2L) // attnres_blocks)` sublayers per block. Sources: the embedding,
  every finished block's sum of `lam F`, and the running sum of the unfinished block.
- Numerics: JAX `_mix` (the Python loop JAX uses for this design). The key is `RMS(v)` in bf16, the logit is `key · (q*g)`
  in f32 (q not rounded), and the sum is `v_0 bf16(w_0) + v_1 bf16(w_1) + ...` in bf16.
- **At 6 layers:** `per_block = max(1, 12 // 8) = 1`. There are 12 blocks of one sublayer each, the running sum is always
  empty when read, and the function equals attnres. In the JAX code at 2 layers, attnres and attnres_block give the same
  hidden state (`checks/jax_dump.out`, identical RMS values). The port reproduces both, and also the 2-sublayer-per-block
  case (`attnres_blocks=2`) that exercises the running sum.
- LayerScale: the sublayer's source is `lam F` (JAX l.927 `partial = f if ...`).

## 4. Optimizer groups and parameter counts

Groups in `train.py MuonH`:
- MuonH: every 2-D block matrix except routing parameters.
- AdamH: lm_head.
- Adam (eps 1e-20): embedding, plus every 1-D parameter except routing parameters. This includes `ls_attn`, `ls_mlp`,
  deepnorm/keel `post_*`, and the norms.
- **adam_new** (new): every parameter whose name contains `hyper`, `query` or `key_gain`. It uses `torch.optim.Adam`
  with eps 1e-8, betas 0.9/0.98, no weight decay, and the Adam lr schedule (0.008 × lr_mult). It has its own global-norm
  clip at 1 and logs `gnorm_adam_new`. This is `DepthArchMuonHConfig` (`"adam_new": adam(self.new_param_epsilon)`,
  l.952/970).
  - Reason (JAX docstring): at the symmetric hc/mhc init, the true gradient of some routing weights is 0. Float noise
    squared underflows, and with eps 1e-20 one Adam step moves the weight by about 80 × lr.
- Gradients of the new parameters are all-reduced with the Adam group. Unused-parameter safety: the clip skips `None`
  gradients.

Parameter counts at the 130m config (`checks/test5_optstep.out`; LayerScale is part of the Adam count):

| design | MuonH | AdamH (head) | Adam | adam_new | of Adam: LayerScale | total |
|---|---:|---:|---:|---:|---:|---:|
| sandwich (base) | 22,806,528 | 65,667,072 | 65,680,640 | 0 | 0 | 154,154,240 |
| preln, lns, deepnorm | 22,806,528 | 65,667,072 | 65,680,640 | 0 | 6,144 | 154,154,240 |
| keel | 22,806,528 | 65,667,072 | 65,686,272 | 0 | 6,144 | 154,159,872 |
| hc | 22,806,528 | 65,667,072 | 65,680,640 | 37,176 | 6,144 | 154,191,416 |
| mhc | 22,806,528 | 65,667,072 | 65,680,640 | 590,148 | 6,144 | 154,744,388 |
| attnres, attnres_block | 22,806,528 | 65,667,072 | 65,680,640 | 13,312 | 6,144 | 154,167,552 |

(The sandwich row is the base: `opt.counts` of `src/` with its default `depth_arch`.)

## 5. Arms, SHA256SUMS

- `make_arms.py` writes 40 directories `<arch>_ls<g>`, for arch in {preln, lns, deepnorm, keel, hc, mhc, attnres,
  attnres_block} and g in {2.0, 1.0, 0.5, 0.25, 0.125}.
- In `model.py`, exactly 2 lines differ from `src/model.py`: `depth_arch="<arch>",   # qwen3_resdesign arm <name>` and
  `LS_ATTN = <g>`.
- `train.py` and `nanotb_common.py` are byte copies of `src/`. The judge runs the arm directory, so each arm needs all
  three files. They are copies, because the judge refuses hard links.
- `SHA256SUMS` covers 40 × 3 arm files plus `src/*.py` (123 lines). `sha256sum -c` passes.
- Rerun `python make_arms.py` after any edit to `src/`.

## 6. Run script and --time

`run_resdesign.sh` follows `qwen3_gain/run_gain.sh`: the same SBATCH header style, `--comment=fetchable`, `#FETCHABLE`,
env, `packed_task.sh`, `nanotb.judge --mode train`, data and protocol (4,959 steps, lr_mult 1, NANOTB_TRAIN_SECONDS=36000).
Outputs go to `marin_store_big/init_qwen3_resdesign/<arm>_s<seed>`.

Arguments:
- `ARCH=<arch> SEED=N`: the 5 arms of one design, in the order ls1.0, ls0.25, ls2.0, ls0.5, ls0.125.
- `ARMS="..." SEED=N`: an explicit list.
- `SMOKE=1`: all 8 designs at ls0.25, seed 1, `MAX_STEPS=30`, into `smoke_<job>`.

After each arm the script prints:
- `[result]`: dev_bpb_tool_args, train seconds, steps.
- `[speed]`: steps/s, step_s, `peak_mem_gb`, compile_s, group counts.
- `[ls]`: trained LayerScale mean per layer.

Changes against run_gain:
- `NANOTB_WALL_SECONDS=3000`. The base used 1,800, and the slowest design's estimate is 1,484 s.
- packed_task timeout 50 m per arm (base 30 m).
- The `[result]` line reads `result.json["seeds"][SEED]`. run_gain reads the top level, where the key does not exist.

Step-time estimate. No GPU was used; the factors are estimates.
- Method: I counted the extra HBM traffic per step that each design adds, as elementwise and routing passes over
  [N, D] or [N, m, D] tensors, and compared it with the base step of 0.190 s (941 s / 4,959 steps).
- Assumptions: N = 65,536 tokens per GPU; one bf16 [N, D] pass = 67 MB ≈ 27 µs at about 2.5 TB/s.
- I added a margin for lost fusion: the base fuses o_proj, residual, norm and MLP into one compiled graph, and the port
  uses 4 to 5 graphs per layer.

| design | extra traffic (fwd + bwd, per step) | factor | arm wall = 941 s × factor + 120 s |
|---|---|---:|---:|
| preln, lns | LS multiply and add, about 13 [N,D] passes × 12 sublayers (the base's post norms drop out); split graphs | 1.05 | 1,108 s |
| deepnorm, keel | plus an f32 norm of `a h + lam F` per sublayer | 1.08 | 1,136 s |
| attnres, attnres_block | 12 mixes over 2 to 13 sources: about 90 source reads × 2 × 67 MB fwd, × 3 with bwd ≈ 36 GB, plus casts | 1.25 | 1,296 s |
| hc | 268 MB stream state; per sublayer RMS, 3 projections, read, mix, write ≈ 2.2 GB fwd, ≈ 6.6 GB fwd+bwd, × 12 ≈ 80 GB; tiny batched matmuls | 1.35 | 1,390 s |
| mhc | as hc, plus f32 state copies and the update in f32; Sinkhorn on [N,4,4] is small | 1.45 | 1,484 s |

- The 120 s fixed overhead replaces the base's ~75 s, because more graphs need more compile time.
- Typical call = one design's 5 arms. Worst case (mhc): 5 × 1,484 s = 7,420 s = 2.06 h. The header asks `--time=03:00:00`
  (about 45% margin).
- Faster designs fit in less time: preln needs 1.54 h, so `--time=02:15:00` on the submit line is enough.
- SMOKE: 8 × about 3 min, so give it `--time=00:45:00`.
- Run the smoke first. It measures the real factors and peak memory before the 40 × N-seed sweep.

## 7. Tests (checks/, CPU, della-vis1, `nice -n 19`, 2 threads; outputs in `checks/*.out`)

Run them with `bash checks/run_cpu_tests.sh` (tests 1, 2, 3, 5 and the PyTorch side of 4). The JAX side of test 4 is
`checks/jax_dump.py` (header has the command). Test 6 is `checks/test6_compile.py`.

1. **Sandwich = base** (`test1_sandwich.py`): seeds 1 to 3 at the 130m config. Same 81 tensors (names, order, values).
   No LayerScale and no routing tensor. bf16 hidden states and logits are bit-identical. Through each `train.py`:
   the same groups (42 MuonH tensors, 38 Adam tensors), the same loss 8.141490, and weights after one MuonH step
   bit-identical. **PASS.**
2. **preln_ls1.0 = no_postnorm** (`test2_preln.py`): the same seed gives the same init for every shared tensor. With
   randomised norm gains copied over and LS = 1, the bf16 logits on 2 × 512 tokens have **max abs diff 0.000** (logit
   scale 5.9), bit-identical. **PASS.**
3. **LayerScale placement** (`test3_layerscale.py`): every arm against its ls1.0 arm, 6 layers, width 512.
   - At all 12 sublayers, the hooked join equals `g × F` exactly for attention and `F` exactly for the MLP.
   - At layer 0, the attention F is identical across arms, and its join is exactly g × the ls1.0 join (ratios 2.0000,
     0.5000, 0.2500, 0.1250 for all 8 designs). The MLP's LayerScale stays 1.
   - Later layers' F differ across arms, because their inputs carry the scaled write.
   - **PASS.**
4. **JAX cross-check** (`jax_dump.py` → `checks/jax_ref/*.npz`, then `jax_xcheck.py`):
   - JAX setup: marin-pls's own `.venv` with `PYTHONPATH=$PWD:$PWD/lib/levanter/src:$PWD/lib/haliax/src`, so the repo's
     own levanter and haliax are used. The venv's editable installs point at `project/marin`. Nothing was installed or
     modified.
   - Config: 2 layers, hidden 64, 4 heads, MLP 128, vocab 256, seq 16, batch 2, f32, matmul precision highest, RoPE theta
     500,000, vanilla attention with a causal mask.
   - Method: JAX weights are copied into the port with LS = 1. Two weight sets per design: the JAX init, and "rand"
     (norm weights 1 + 0.3 N, routing parameters random).
   - Result: relative L2 error of the final hidden state is between 1.5e-7 and **2.5e-6** (hc rand) over all 18 cases.
     **PASS** (tolerance 1e-2).
   - The same script checks the port's init against the JAX init facts at L = 2 and L = 6 (weight-scale factors, zero
     offsets, 0.01 scales and gains, zero queries, unit key gains). **PASS.**
5. **One optimizer step per design** (`test5_optstep.py`, tiny config, through each arm's `train.py`, 2 steps):
   - Losses are finite. Every routing tensor is in adam_new with eps 1e-8. No routing tensor is in MuonH or in the
     eps-1e-20 group. LayerScales are in the Adam group and move.
   - Tensors moved by adam_new: hc 28/28, mhc 12/12, attnres 6/6, attnres_block 6/6. **PASS.**
   - deepnorm starts at a higher loss (7.96 vs about 6.2; risk 5).
6. Extra: **torch.compile = eager** (`test6_compile.py`, CPU inductor, 3 layers, random routing).
   - f32: hidden relative error ≤ 7.1e-7 and worst gradient relative error ≤ 1.6e-5 for all 8 designs. **PASS.**
   - bf16 (for information): the gradients of some routing tensors carry bf16 noise. Error against the f32 gradient:
     hc `read` 6% eager / 24% compiled; mhc `gain` 36% eager / 6% compiled. All other tensors are within 2 to 6%. See
     risk 3.

Also `checks/smoke_cpu.py`: every design runs forward and backward at a tiny config, and every parameter gets a gradient.

## 8. Deviations from the JAX code, and why

1. **deepnorm has no `ln_1` / `ln_2`.** JAX creates them and never reads them (its branch skips the pre-norm). In
   PyTorch an unread parameter has `grad=None` and would break the trainer's reduce and clip. In JAX it has a zero
   gradient, Adam's step is 0, and its contribution to the clip norm is 0. Leaving it out does not change the function or
   the trajectory. It removes 6,144 parameters.
2. **keel's layer 0 has no `post_1`.** The reason is the same: JAX l.386 `hax.where(first, h + f, post(...))` never uses
   it at layer 0, so it has a zero gradient there.
3. **Norm and combine arithmetic in f32.**
   - deepnorm: `LN(a h + lam F)`. keel: `RN_post(2L h + lam F)`. The port forms the sum and applies the norm (with its
     weight) in f32, then casts to bf16.
   - JAX: the sum is in bf16. haliax LayerNorm computes in the input dtype. RmsNorm normalises in f32 and applies the
     weight in bf16.
   - This follows the base port's `rms_norm`, which already computes in f32 with the weight. Only rounding differs; in
     f32 the two agree (test 4).
4. **LayerScale product in f32**, then cast to bf16. It is exact at the power-of-two starts.
5. **mhc's projection**: `f32(H) @ f32(bf16(phi))`. JAX uses bf16 × bf16 with f32 accumulation. The inputs are the same
   bf16 values, and train.py's TF32 keeps bf16 values exact.
6. **Attention, RoPE, QK-norm, embedding and init draws are the base port's** (FA3 varlen with the document mask,
   truncated-normal draws). The design factors are applied on top of these draws. The JAX check uses Levanter's
   attention with a causal mask (no EOS in the tokens).
7. **No gradient checkpointing or scans.** JAX remat and the two-level scan only save memory. PyTorch keeps every
   activation (risk 2).
8. **attnres and attnres_block follow the numerics of the JAX code path each design takes**: `attnres` → `_attnres_scan`
   / `_mix_buf`; `attnres_block` → `_loop_outputs` / `_mix`. They therefore differ in bf16 rounding even though the
   functions are equal at 6 layers.
9. LayerScale itself is new. JAX has no LayerScale. In the cross-check LS = 1 (the identity). Its placement is the owner's
   rule (section 3, tests 3 and 5).

## 9. Open risks

1. **attnres_block = attnres at 6 layers.** With 8 blocks, `per_block = max(1, 12 // 8) = 1`, so the 5 attnres_block
   arms spend about 5 × 1,300 s per seed on a copy of attnres, which differs only in bf16 rounding. Options:
   - Drop these arms.
   - Set `attnres_blocks` to 4 (3 sublayers per block) or 6 (2 per block); `make_arms.py` would set it.
   - Keep them as a rounding-noise control.
   This is the owner's call; the arms are generated as specified.
2. **Speed and memory are estimates.** No GPU run was made (not allowed here).
   - hc and mhc keep a 268 MB 4-stream state and f32 copies for every sublayer. I estimate +10 to 20 GB of activations.
     The base peak is not recorded, but its CE logit gradient alone is 16.8 GB.
   - attnres keeps every source.
   - The smoke prints `peak_mem_gb` and steps/s per design. Run it before the sweep, and re-size `--time` from it.
3. **bf16 noise in routing gradients.** At a tiny config, the gradients of hc `read` and mhc `gain` differ from f32 by 6
   to 36%, and compiled and eager differ by up to 47%. The JAX code computes these gradients in bf16 too (e.g. the hc read
   is a bf16 dot), so this is inherent to the design, not the port. Adam normalises per coordinate, and the noise averages
   over steps. A seed-to-seed spread above the qwen3_gain spread would point here.
4. **The swept start may wash out quickly.**
   - LayerScale trains with Adam at lr 0.008 (lr_mult 1). One step can change `ls_attn = 0.125` by about 6% per channel.
     The start can therefore be forgotten within about 100 steps. The sandwich gain study had the same lr, so the
     comparison is fair, but small effects are possible. The `[ls]` line prints the trained values.
   - The same `LS_ATTN` is not the same write size across designs. In sandwich, g scales a unit-RMS output. Here lam
     scales the raw F, whose RMS depends on the design: deepnorm scales v, o, MLP by 0.38; hc and mhc scale o by 0.5;
     keel adds lam F to `12 h`.
5. **deepnorm's init state.**
   - The first post-LN lifts the 1/512-scale embedding to unit RMS. Its branches are small (no pre-norm, ×0.38
     weights), so the state starts close to the normalised embedding.
   - The embedding shares its draw with lm_head (Levanter rule, kept in the base port), so the model starts with large
     self-logits. Tiny test: initial loss 7.96 against about 6.2 for the other designs.
   - The JAX code has the same init, so this is not a port error. It may make deepnorm's early training rough.
6. **GPU-only paths are not tested on GPU**: the FA3 varlen call (same code as the base), fused CUDA Adam for adam_new,
   and inductor on GPU. CPU inductor matches eager in f32 (test 6). The smoke covers the GPU paths.
7. **Dynamo cache limit raised to 64** (process-wide) for the attnres mix graphs. If more recompiles appear (warning in
   the log), the mix falls back to eager: slower, still correct.
8. **Cleanup outside the work directory.** CPU test 6 left an inductor cache at `/scratch/gpfs/KARTHIKN/wc9403/tmp/rd_inductor`
   (35 MB). My `rm` of it was denied by the auto-mode check; it is safe to delete.
9. **`checks/jax_ref/*.npz` (8.6 MB) are not committed** (`.gitignore`). Rerun `checks/jax_dump.py` to regenerate them.
