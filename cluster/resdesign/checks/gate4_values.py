"""Gate test 4: g1 gate values sigmoid(X W_g^T) at init on real tokens: 4 windows x 512 tokens of the dev train split
(as docs/init/qwen3_combo_checks/calibrate_unigram.py: tokens.bin, numpy rng seed 7), the full 130m config, seeds 1-3,
arms sandwich_g1_pa1.0, preln_g1_ls1.0 and preln_g1_ls0.25. Per layer: mean, SD over all (token, channel) entries,
the 5th / 95th percentile, the mean over channels of the SD over tokens (input dependence), the SD over channels of the
channel mean (channel and head spread), and the fraction below 0.1 and above 0.9.
Reference: X is RMS-normalised (unit RMS, pre-norm weight 1), W_g entries are N(0, 1/512) truncated at 3 SD
(SD 0.9866 / sqrt(512)), so the logit z = X . w has SD about 0.99 if X were isotropic; sigmoid(N(0, 0.99^2)) has mean
0.5 and SD about 0.20."""
import os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _load import mod  # noqa: E402
torch.set_num_threads(2)
Q = os.path.dirname(HERE)
tok = np.memmap('/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_public/dev/train/tokens.bin', dtype=np.uint32, mode='r')
B, T = 4, 512
rng = np.random.default_rng(7); st = rng.integers(0, len(tok) - T - 1, B)
win = torch.from_numpy(np.stack([np.asarray(tok[s:s + T + 1]).astype(np.int64) for s in st]))
ids = win[:, :-1]
z = torch.randn(1_000_000, generator=torch.Generator().manual_seed(0)) * 0.9866
print(f"reference sigmoid(N(0, 0.99^2)): mean {float(torch.sigmoid(z).mean()):.3f} SD {float(torch.sigmoid(z).std()):.3f}")
summary = {}
for arm in ("sandwich_g1_pa1.0", "preln_g1_ls1.0", "preln_g1_ls0.25"):
    M = mod(f"{Q}/{arm}/model.py")
    cfg = dict(M.CONFIG, seq_len=T)
    cu, ml = M.doc_boundaries(ids)
    rope = M.rope_tables(T, cfg['head_dim'], cfg['rope_theta'], 'cpu')
    cos, sin = rope[0][:T].repeat(B, 1), rope[1][:T].repeat(B, 1)
    for seed in (1, 2, 3):
        m = M.Qwen3(cfg); m.init_weights(seed)
        gates = []
        g1 = M._G1

        def tap(o, x, ln, sc, wg, eps):
            h = M.rms_norm(x, ln, eps) if ln is not None else x
            if sc is not None:
                h = h * sc
            gates.append(torch.sigmoid(torch.nn.functional.linear(h.to(M.DT), wg.to(M.DT)).float()))
            og = g1(o, x, ln, sc, wg, eps)
            assert torch.equal(og, (o.reshape(o.shape[0], -1).float() * gates[-1]).to(o.dtype))
            return og
        M._G1 = tap
        with torch.no_grad():
            m.hidden(ids.flatten(), cos, sin, cu, ml)
        M._G1 = g1
        assert len(gates) == 6
        print(f"{arm} seed {seed} ({ids.numel()} tokens; {int(cu.numel()) - 1} documents)")
        print("  layer   mean     SD    p05    p95  SD_tok  SD_chan  <0.1   >0.9")
        for l, gt in enumerate(gates):
            q = torch.quantile(gt.flatten()[::7], torch.tensor([0.05, 0.95]))
            row = (float(gt.mean()), float(gt.std()), float(q[0]), float(q[1]), float(gt.std(0).mean()),
                   float(gt.mean(0).std()), float((gt < 0.1).float().mean()), float((gt > 0.9).float().mean()))
            summary.setdefault((arm, l), []).append(row)
            print(f"  {l:5d} " + " ".join(f"{v:6.3f}" for v in row[:6]) + f" {row[6]:6.4f} {row[7]:6.4f}")
print("\nmean over seeds 1-3 (mean / SD / SD_tok / SD_chan):")
for (arm, l), rows in summary.items():
    a = np.mean(np.array(rows), 0)
    print(f"  {arm:18s} layer {l}: {a[0]:.3f} / {a[1]:.3f} / {a[4]:.3f} / {a[5]:.3f}")
print("ALL OK")
