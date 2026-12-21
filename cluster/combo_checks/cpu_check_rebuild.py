"""CPU check of the 12-19 fix in the four Adam-group arms (pa1.0_lr4, pa0.25_lr0.25, pa1.0_frozen, pa0.25_frozen): the
warm-up restore in main() rebuilds opt.adam; the rebuild text, run on a fresh MuonH, must keep the two groups with
their "mult" (1.0 and PA_LR_MULT), so step() no longer raises KeyError 'mult' and the gains keep their lr factor."""
import importlib.util, re, sys, torch
R = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_gain'
sys.path.insert(0, '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init')
torch.set_num_threads(2)
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
for arm, want in (('pa1.0_lr4', 4.0), ('pa0.25_lr0.25', 0.25), ('pa1.0_frozen', 0.0), ('pa0.25_frozen', 0.0)):
    for k in ('model', 'nanotb_common'): sys.modules.pop(k, None)
    sys.path.insert(0, f'{R}/{arm}'); t = mod(f'{R}/{arm}/train.py', 't_' + arm.replace('.', '_')); sys.path.pop(0)
    src = open(f'{R}/{arm}/train.py').read()
    reb = re.search(r'\n    (opt\.adam = torch\.optim\.Adam\(.*?fused=True\))', src, re.S).group(1)
    m = t.M.Qwen3(dict(t.M.CONFIG, seq_len=256)); m.init_weights(1); opt = t.MuonH(m)
    for p in opt.adam_params: p.grad = torch.ones_like(p)
    exec(reb.replace('fused=True', 'fused=False'), {'torch': torch, 'opt': opt})
    pa = {id(b.post_attn_layernorm) for b in m.layers}
    before = {id(p): p.detach().clone() for p in opt.adam_params}
    for grp in opt.adam.param_groups: grp['lr'] = 1e-3 * grp['mult']
    opt.adam.step()
    mults = sorted(g['mult'] for g in opt.adam.param_groups)
    moved_pa = max(float((p.detach() - before[id(p)]).abs().max()) for p in opt.adam_params if id(p) in pa)
    ok = mults == sorted([1.0, want]) and (moved_pa == 0) == (want == 0)
    print(arm, 'groups', len(opt.adam.param_groups), 'mults', mults, 'attention gain move %.2e' % moved_pa, 'OK' if ok else 'FAIL'); assert ok
print('ALL OK')
