import sys, torch
sys.path.insert(0, 'src'); import model as M
torch.set_num_threads(2)
for arch in M.ARCHS:
    c = dict(M.CONFIG, vocab=256, hidden=64, inter=128, layers=2, heads=4, kv_heads=4, head_dim=16, seq_len=16, depth_arch=arch)
    m = M.Qwen3(c); m.init_weights(1)
    ids = torch.randint(0, 256, (2, 16))
    cu, mx = M.doc_boundaries(ids)
    cos, sin = M.rope_tables(16, 16, c['rope_theta'], 'cpu'); cos, sin = cos.repeat(2, 1), sin.repeat(2, 1)
    h = m.hidden(ids.flatten(), cos, sin, cu, mx)
    loss = (h.float() @ m.lm_head.weight.t()).logsumexp(-1).mean(); loss.backward()
    nog = [n for n, p in m.named_parameters() if p.grad is None]
    print(arch, tuple(h.shape), h.dtype, float(h.float().std()), 'no-grad:', nog, 'params', sum(p.numel() for p in m.parameters()))
