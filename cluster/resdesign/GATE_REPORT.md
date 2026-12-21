# Gated-attention arms on the residual-design code

Status: complete. Every test passes (CPU, della-vis1, `nice -n 19`, 2 threads, slowrun-venv `python -B`). Nothing is
submitted or pushed. Task: `TASK_gate.md`.

## 1. Summary

- `src/model.py` has the new CONFIG field `attn_gate` in {`none`, `g1`, `const`}. The default is `none`.
- The gate multiplies the SDPA output o [N, 512] before o_proj. It runs in f32 and casts back, as Inkling's
  `_attn_out_and_sconv` does.
  - **g1:** `sigmoid(X W_g^T)`. X is the tensor q_proj reads. W_g has shape (512, 512) and is drawn like q_proj, after
    every other draw. MuonH trains it.
  - **const:** `sigmoid(theta)`. theta has length 512, starts at 0 and trains in the 1-D Adam group.
- **Existing arms are unchanged.** src/ and all 40 arms match the pre-gate commit 37f4224 bit for bit: state dict, bf16
  logits and every gradient (gate test 0). The port checks still pass: tests 1, 2, 3, 5, the JAX cross-check and test7.
- **5 gate arms** are in their own directories and in `SHA256SUMS`. The file has 138 lines: 45 arms × 3 files + `src/*.py`.
  `run_resdesign.sh ARMS="..."` accepts the arms. `SMOKE=1` also runs `preln_g1_ls0.25` at 30 steps.
- **Facts for reading the sweep:**
  1. `preln_const_ls1.0` and `preln_ls0.5` are **the same function at init**: their bf16 logits are bit-identical. The two
     arms differ only in how the scale is parametrised and trained.
  2. At layer 0, `preln_g1_ls1.0` starts with an attention write of **0.513×** the no-gate RMS. This is close to
     `preln_ls0.5`.
  3. In sandwich, the post-attention RMSNorm removes a uniform gate c exactly when eps = 0 (≤ 1.1e-6, f32). With the
     trained eps 1e-5, c survives only through eps:
     - c = 0.5: 0.2%
     - c = 0.1: 5.7%
     - c = 0.01: 69%

     The cause is the small RMS of the attention output at layer 0 (0.110).

## 2. Changes

All changes are inside `docs/init/qwen3_resdesign/`.

`src/model.py`:
- CONFIG `attn_gate="none"` and `GATES = ("none", "g1", "const")`.
- `Block` registers `attn_gate_w` (g1, 2-D, zeros) or `attn_gate_theta` (const, 1-D, zeros) last. Every other tensor
  therefore keeps its name and order. `torch.zeros` draws no random numbers.
- `gate_g1(o, x, ln, sc, wg, eps)` builds X with the ops of `block_pre` and `sub_qkv`: pre-norm `ln`, the lns factor `sc`,
  then a cast to DT. deepnorm has no pre-norm, so X = x there. The function returns
  `(o.float() * sigmoid(F.linear(X, W_g).float())).to(o.dtype)`.
- `gate_const(o, theta)` returns `(o.float() * sigmoid(theta.float())).to(o.dtype)`.
- `gate_attn(blk, o, x, ln, sc)` dispatches to the gate. With `none` it returns o itself, so no op is added. It is called:
  - in `Block.forward` (sandwich), between the attention call and `_POST`;
  - in `Qwen3._branch` (every other design), between `attend` and `_AO`.
- `compile_blocks()` compiles both gate functions (`_G1`, `_GC`).
- Test hook `_GTAP(layer, o, o_gated)`.
- `init_weights`:
  - W_g = trunc_normal(−3, 3) / sqrt(512), the q_proj rule. It is drawn in a separate loop after all block linears, so all
    other draws are unchanged (gate test 1).
  - theta is set to 0 at the end. The general 1-D fill sets it to 1 first.
  - No design factor is applied to W_g. deepnorm and hc/mhc scale v, o and the MLP weights, not q. Only preln and
    sandwich arms use the gate.

`src/train.py`:
- No new group. W_g is 2-D in `model.layers`, so it enters MuonH and is batched with q_proj's shape. theta is 1-D, so it
  enters Adam (eps 1e-20, no weight decay).
- `attn_gate` and `POST_ATTN_INIT` are added to the log line and to `summary.json`. The docstring is updated.

`make_arms.py`:
- `GATE_ARMS` writes 5 directories.
- Their model.py differs from src/ only in CONFIG `depth_arch`, CONFIG `attn_gate`, `LS_ATTN` and `POST_ATTN_INIT`.
- `train.py` and `nanotb_common.py` are byte copies of src/.
- The `attnres_blocks=4` rule (B_LINE) for the attnres_block arms is kept. `python make_arms.py` reports
  "45 arms, 138 files". `sha256sum -c` passes.

`run_resdesign.sh`:
- SMOKE arms: the 8 designs at ls0.25, plus `preln_g1_ls0.25`.
- The `[ls]` line prints only the LayerScale tensors that exist.
- New `[gate]` line: mean sigmoid(theta) per layer (const) or |W_g|_F per layer (g1).
- The header comments list the gate arms and their `--time`.

Git note: commit `eba5b59` ("init: research question and kexue.fm notes in blog material") belongs to another session.
At 11:57 it committed my working-tree edits to `src/`, the 40 arms, `SHA256SUMS`, `make_arms.py` and
`run_resdesign.sh`. I did not rewrite that commit. The gate arm directories, the checks and this report are in the
next commit.

## 3. Arms

| arm | design | gate | LS_ATTN | POST_ATTN_INIT | start of the attention write vs no gate | comparison arms |
|---|---|---|---:|---:|---|---|
| preln_g1_ls1.0 | preln | g1 | 1.0 | – | RMS 0.513× at layer 0 | preln_ls1.0, preln_ls0.5 |
| preln_const_ls1.0 | preln | const | 1.0 | – | exactly 0.5×; same function as preln_ls0.5 | preln_ls0.5, preln_ls1.0 |
| preln_g1_ls0.25 | preln | g1 | 0.25 | – | about 0.128× | preln_ls0.25, preln_ls0.125 |
| sandwich_g1_pa1.0 | sandwich | g1 | – | 1.0 | removed by the post-norm if uniform | qwen3_gain pa1.0 (same init, test 1) |
| sandwich_g1_pa0.25 | sandwich | g1 | – | 0.25 | removed by the post-norm if uniform | qwen3_gain pa0.25 (same init, test 1) |

The g1 gate in preln can be split into three parts:

    gain(g1_ls1.0 vs ls1.0) = [ls0.5 vs ls1.0]              a smaller start write
                            + [const_ls1.0 vs ls0.5]        the gate's parametrisation, no input dependence
                            + [g1_ls1.0 vs const_ls1.0]     the input-dependent part

- The first two arms of each bracket start as the same function (const = ls0.5), or nearly (g1 ≈ ls0.5 in write size).
- Each bracket therefore measures one property.
- In sandwich, a uniform scale cannot change the block output (section 4, test 3). Any sandwich_g1 gain must come from the
  non-uniform part of the gate.
- Caveat from PORT_REPORT risk 4: the LayerScale trains with Adam at lr 0.008, so a start value can wash out within about
  100 steps. The `[ls]` and `[gate]` lines print the trained values.

Parameter counts at the 130m config (gate test 5):

| arm | MuonH | AdamH head | Adam | adam_new | gate params |
|---|---:|---:|---:|---:|---:|
| preln_ls1.0 (reference) | 22,806,528 | 65,667,072 | 65,680,640 | 0 | 0 |
| preln_g1_ls* | 24,379,392 | 65,667,072 | 65,680,640 | 0 | +1,572,864 MuonH (+6.9% of MuonH; +1.0% of the total) |
| preln_const_ls1.0 | 22,806,528 | 65,667,072 | 65,683,712 | 0 | +3,072 Adam |
| sandwich_g1_pa* | 24,379,392 | 65,667,072 | 65,680,640 | 0 | +1,572,864 MuonH |

g1 is not iso-parameter: it adds 6 × 512 × 512 parameters. The paper's G1 adds these too.

## 4. Tests

Outputs are in `checks/<name>.out`. To run them:

    ssh della-vis1 "cd docs/init/qwen3_resdesign && bash checks/run_cpu_tests.sh <names>"

Note: `run_cpu_tests.sh` hides indented lines in its summary. The `.out` files have everything.

### Gate test 0: existing arms unchanged (`gate0_unchanged.py`)

- Compares src/ and all 40 arms against their model.py at commit 37f4224, the port before the gate.
- Config: 6 layers, vocab 1024, 2 × 128 tokens, seed 3.
- Result: the state dict (81 to 117 tensors), the bf16 logits and every parameter gradient are bit-identical in **41 of
  41** cases. **PASS.**

### Gate test 1 (task test 1): init (`gate1_init.py`)

- 130m config, seeds 1–3. Pairs:
  - preln_g1_ls1.0 vs preln_ls1.0
  - preln_const_ls1.0 vs preln_ls1.0
  - preln_g1_ls0.25 vs preln_ls0.25
  - sandwich_g1_pa1.0 vs src/
  - sandwich_g1_pa1.0 vs qwen3_gain/pa1.0
  - sandwich_g1_pa0.25 vs qwen3_gain/pa0.25
- In all 18 cases, the 81 shared tensors are equal, with the same names and order.
- The only extra tensors are `layers.{0..5}.attn_gate_w` (g1) or `layers.{0..5}.attn_gate_theta` (const).
- W_g:
  - SD 0.04366 / 0.04362 / 0.04361 against q_proj's 0.04358 / 0.04360 / 0.04366 (seeds 1/2/3). The truncated-normal
    value is 0.9866 / sqrt(512) = 0.04360.
  - |W_g| ≤ 3 / sqrt(512).
  - W_g equals no other tensor.
- theta is 0 everywhere.
- **PASS.**

### Gate test 2 (task test 2): const at init (`gate2_const.py`)

Config: 6 layers, vocab 1024, 2 × 256 tokens, seeds 1–3.

- In all 6 layers, the gated o equals 0.5 × o bitwise (bf16).
- At layer 0, where the input is the same, the gated o equals 0.5 × the no-gate arm's SDPA output bitwise.
- At layer 0, F = o_proj(gated o) equals 0.5 × the no-gate F bitwise.
- |F_attn| ratio const / no gate per layer, seed 1: 0.500, 0.490, 0.397, 0.339, 0.318, 0.307. Seeds 2 and 3 are within
  0.03. Deeper layers fall below 0.5 because their input already carries the smaller writes.
- The logits of preln_const_ls1.0 and preln_ls0.5 are **bit-identical** (seeds 1–3).
- preln_g1_ls1.0: the RMS ratio of the layer-0 F to the no-gate F is **0.5126 / 0.5135 / 0.5126**. The gate mean is 0.500
  and sqrt(E[gate²]) is 0.514.
- **PASS.**

### Gate test 3 (task test 3): sandwich and a uniform gate (`gate3_sandwich.py`)

Setup:
- 6 layers, vocab 1024, 2 × 256 tokens, seed 2.
- The gate is replaced by a uniform value c in two ways: sandwich_g1_pa1.0 with W_g = 0 (c = 0.5), and the const gate with
  theta = logit(c).
- Reference: the no-gate sandwich.
- Metric: the maximum over the 6 block outputs and the final hidden state of the relative L2 difference.

| case | g1, W_g = 0 (c = 0.5) | c = 0.9 | c = 0.5 | c = 0.25 | c = 0.1 | c = 0.01 |
|---|---:|---:|---:|---:|---:|---:|
| (a) f32, eps 0 | 0 | 1.1e-6 | 0 | 0 | 1.1e-6 | 1.1e-6 |
| (b) f32, eps 1e-5 (trained) | 2.0e-3 | 1.6e-4 | 2.0e-3 | 9.9e-3 | 5.7e-2 | 6.9e-1 |
| (c) bf16, eps 1e-5 | 1.2e-2 | 1.3e-2 | 1.2e-2 | 1.6e-2 | 5.8e-2 | 6.9e-1 |

- (a) The block output does not depend on c up to f32 rounding. **PASS** (assert < 1e-5).
- (b) and (c) are reports. The bf16 floor is 1.4e-2 (bf16 vs f32, no gate). In bf16, c ≥ 0.25 stays at or near that floor.
- Why eps matters:
  - `RMSNorm(c a) = a / sqrt(ms(a) + eps / c²)`, so c survives where c · rms(a) approaches sqrt(eps) = 3.2e-3.
  - The RMS of the attention output a, per layer at init: **0.110**, 0.469, 0.568, 0.596, 0.655, 0.622. Layer 0 is the
    weak point.
  - Consequence: a g1 gate near 0.5 in sandwich cannot act as a write-size knob. A gate that closes a whole layer to
    c ≲ 0.1 could. After training, measure the trained gate mean per layer before attributing a sandwich gain to
    non-linearity.
- (d) Contrast, preln with the same uniform c. The attention writes and the final state change by 0.796 (c = 0.5), 1.029
  (c = 0.25) and 1.155 (c = 0.1). **PASS** (> 0.4).
- (e) Contrast, sandwich with g1 at init, where the gate depends on the input. Block outputs change by 0.533. **PASS**
  (> 10 × the floor).

### Gate test 4 (task test 4): g1 gate values at init on real tokens (`gate4_values.py`)

Data: the dev train split `tokens.bin`, 4 windows × 512 tokens (numpy rng seed 7, as in `calibrate_unigram.py`).
Config: 130m, seeds 1–3.

Reference: for an isotropic unit-RMS X, the logit has SD 0.99. sigmoid(N(0, 0.99²)) has mean 0.500 and SD 0.206.

Mean over seeds. Columns: mean, SD over all entries, mean per-channel SD over tokens (SD_tok), SD over channels of the
channel mean (SD_chan). The p05 and p95 percentiles and the fractions < 0.1 and > 0.9 are in the `.out` file.

| layer | sandwich_g1_pa1.0 | preln_g1_ls1.0 | preln_g1_ls0.25 |
|---:|---|---|---|
| 0 | 0.500 / 0.121 / 0.121 / 0.010 | 0.500 / 0.121 / 0.121 / 0.010 | 0.500 / 0.121 / 0.121 / 0.010 |
| 1 | 0.497 / 0.206 / 0.193 / 0.073 | 0.500 / 0.206 / 0.199 / 0.053 | 0.500 / 0.206 / 0.200 / 0.052 |
| 2 | 0.500 / 0.206 / 0.190 / 0.077 | 0.499 / 0.206 / 0.200 / 0.049 | 0.500 / 0.207 / 0.202 / 0.041 |
| 3 | 0.500 / 0.205 / 0.189 / 0.076 | 0.501 / 0.206 / 0.200 / 0.047 | 0.501 / 0.206 / 0.203 / 0.035 |
| 4 | 0.500 / 0.206 / 0.189 / 0.081 | 0.499 / 0.207 / 0.201 / 0.048 | 0.500 / 0.207 / 0.204 / 0.034 |
| 5 | 0.500 / 0.206 / 0.189 / 0.080 | 0.500 / 0.206 / 0.201 / 0.047 | 0.501 / 0.206 / 0.204 / 0.030 |

- Layers 1–5:
  - p05 / p95 are about 0.16 / 0.84.
  - About 1.3% of entries are below 0.1 and 1.3% are above 0.9.
  - Most of the spread is over tokens; the per-channel mean varies less.
- Layer 0 has SD 0.121, not 0.206. The cause is the base model, not the gate:
  - The embedding is drawn at 1/D, so its row RMS is 0.986 / 512 = 1.9e-3, and its mean square (3.7e-6) is below the
    RMSNorm eps of 1e-5.
  - The layer-0 pre-norm therefore outputs RMS sqrt(3.7e-6 / 1.37e-5) = **0.52**, not 1. The logit SD is about 0.51.
  - q, k, v of layer 0 read the same reduced input in every arm, so this holds in every arm with and without a gate.
- The gate starts near 0.5 with no saturation. At init its uniform part halves the write in preln (test 2) and is removed
  in sandwich (test 3).
- **PASS** (gate recomputed inside the hook equals the gate the model applied, bitwise).

### Gate test 5 (task test 5): optimizer groups and one CPU step (`gate5_optstep.py`)

- Tiny config: 2 layers, hidden 64, 4 heads × 16, vocab 256, seq 16. Each arm runs 2 steps through its own `train.py`.
- g1 arms:
  - W_g is in MuonH, in the same shape batch as `q_proj`, and in no Adam group.
  - W_g gets a non-zero gradient and moves.
  - |W_g|_F after / before = 1.000000 (MuonH keeps the norm).
- const arm:
  - theta is in the Adam group (eps 1e-20, weight decay 0) and not in adam_new.
  - theta moves: mean sigmoid(theta) is 0.5000 / 0.5004 after 2 steps.
- Losses are finite:

| arm | loss, step 1 → step 2 |
|---|---|
| preln_g1_ls1.0 | 6.3236 → 6.0788 |
| preln_const_ls1.0 | 6.1321 → 5.8449 |
| preln_g1_ls0.25 | 6.2955 → 6.1825 |
| sandwich_g1_pa1.0 | 6.2288 → 6.0100 |
| sandwich_g1_pa0.25 | 6.4286 → 6.2419 |

- 130m counts against the no-gate arm: g1 adds exactly +1,572,864 MuonH; const adds +3,072 Adam. Nothing else changes.
- CPU inductor, `torch.compile` vs eager in f32. Relative error of the value and the worst gradient:
  - gate_g1: 4.6e-8 / 2.3e-7
  - gate_g1 without the norm: 0 / 1.3e-7
  - gate_const: 0 / 1.5e-7
- **PASS.**

### Port checks rerun after the edit and `make_arms.py`

- `checks/run_cpu_tests.sh`:
  - test1_sandwich: sandwich = qwen3_gain base, seeds 1–3 bit-identical; one MuonH step, loss 8.141490 equal. **PASS**
  - test2_preln: logits max |diff| 0.000 vs no_postnorm. **PASS**
  - test3_layerscale: all 8 designs, ratios 2.0000 / 0.5000 / 0.2500 / 0.1250. **PASS**
  - test5_optstep: all 8 designs. **PASS**
  - jax_xcheck: worst rel L2 2.49e-6; init facts at L = 2 and L = 6. **PASS**
- `checks/test7_blocks4.py`: attnres_blocks 8 vs 4, logits max |diff| 6.6e-2. **OK**
- `sha256sum -c SHA256SUMS`: OK (138 files).
- SMOKE arm list, resolved from the script: the 8 designs at ls0.25 plus `preln_g1_ls0.25`. Every directory exists.

## 5. Run cost (estimate; no GPU was used)

- g1 adds one N × 512 × 512 matmul per layer (×3 with backward). That is about 2% of the step's matmul FLOPs: 6 layers ×
  1 vs 6 × 9.25 dense plus about 250 for lm_head, in units of 512² per token. Add the sigmoid and multiply passes.
- Factor: preln about 1.05 × 1.02. The sandwich arms are close to the base, whose arm wall is 1,014 s.
- 5 gate arms × about 1,150 s ≈ 1.6 h, so `--time=02:15:00`. Example call: `ARMS="preln_g1_ls1.0 preln_const_ls1.0
  preln_g1_ls0.25 sandwich_g1_pa1.0 sandwich_g1_pa0.25" SEED=N`.
- The comparison arms preln_ls1.0, preln_ls0.5, preln_ls0.25 and preln_ls0.125 are in the preln sweep. qwen3_gain pa1.0
  and pa0.25 already ran under the same protocol: the same judge, data and steps. Only the wall cap differs: 3,000 s here
  vs 1,800 s there.
- The sandwich gate arms pass a 2-D o to the compiled `_POST`. That compiles one extra graph shape; the no-gate arms are
  unaffected.

## 6. Risks and open points

1. **eps in sandwich** (test 3b).
   - The "sandwich cannot gain from a smaller write" argument holds while c · rms(a) ≫ 3.2e-3. A gate that learns to shut
     layer 0 (rms(a) = 0.11) to c ≈ 0.1 gets a 5–6% output change through eps.
   - Check after training: run `gate4_values.py` on the trained `model.pt` for the per-layer gate mean. It currently
     loads the init; loading a checkpoint is a small change.
2. **g1 is not iso-parameter**: +1.57 M MuonH parameters. The const arm adds 3,072.
3. **LayerScale and theta learn fast** (Adam lr 0.008; PORT_REPORT risk 4). The start can wash out. Then
   const_ls1.0 vs ls0.5 measures the parametrisation over training, not the start. The `[gate]` and `[ls]` lines print
   the trained values.
4. **GPU paths not tested on GPU**: the compiled gate inside the FA3 path and inductor on GPU. CPU inductor matches eager
   in f32 (test 5). The smoke runs one gate arm.
5. **Layer-0 input RMS 0.52.** This is a property of the base model, not of the gate (test 4). It makes the layer-0 gate
   and the layer-0 q/k/v projections see a smaller input. It affects every arm equally.
