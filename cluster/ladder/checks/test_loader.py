"""Check the 12-19 loader change: the new Loader (8 threads, pread) gives exactly the old Loader's batches, and its
throughput on cold data."""
import sys, time, json, importlib.util, numpy as np, torch
torch.Tensor.pin_memory = lambda self: self          # no CUDA on the vis node
sys.path.insert(0, '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_ladder/code')
sys.path.insert(0, '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init')
S = sys.argv[1]
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
old, new = mod(f'{S}/train_ot_old.py', 'old'), mod(f'{S}/train_ot_new.py', 'new')
plan = json.load(open('/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/init_qwen3_ladder/130m_g0.25_s1/plan.json'))
T, B = plan['model']['seq_len'], plan['batch_windows']
so, sn = old.Stream(plan['sources'], 1, T), new.Stream(plan['sources'], 1, T)
for rank in (0, 7):
    lo, ln = old.Loader(so, B, rank, 8, 43, 101800), new.Loader(sn, B, rank, 8, 43, 101800)
    for k in range(20):
        a, b = lo.next('cpu'), ln.next('cpu')
        assert torch.equal(a, b) and torch.equal(lo.uniq, ln.uniq), (rank, k)
    print('rank', rank, '20 steps from 101800 identical', flush=True)
for name, m, st in (('new', new, sn), ('old', old, so)):
    for start in ({'new': 116000, 'old': 118000}[name],):
        L = m.Loader(st, B, 0, 8, 43, start); L.next('cpu')
        t = time.time()
        for _ in range(30): L.next('cpu')
        print(name, 'cold from', start, 'per step %.3f s' % ((time.time() - t) / 30), flush=True)
print('ALL OK')
