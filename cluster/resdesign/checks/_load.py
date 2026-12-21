"""Load model.py / train.py of a directory as fresh modules (train.py with that directory's model.py and nanotb_common)."""
import importlib.util, os, sys

REPO = "/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init"   # train.py imports nanotb (the judge's clock)
if REPO not in sys.path:
    sys.path.append(REPO)
_n = [0]


def mod(path, name=None):
    _n[0] += 1
    s = importlib.util.spec_from_file_location(name or f"m{_n[0]}", path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def model_and_train(d):
    """(model module, train module) of directory d; train.M is that model module."""
    M = mod(os.path.join(d, "model.py"))
    NC = mod(os.path.join(d, "nanotb_common.py"))
    old = sys.modules.get("model"), sys.modules.get("nanotb_common")
    sys.modules["model"], sys.modules["nanotb_common"] = M, NC
    try:
        T = mod(os.path.join(d, "train.py"))
    finally:
        for k, v in zip(("model", "nanotb_common"), old):
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    assert T.M is M
    return M, T


def batch(M, c, B, T, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, c["vocab"], (B, T), generator=g)
    cu, mx = M.doc_boundaries(ids)
    cos, sin = M.rope_tables(T, c["head_dim"], c["rope_theta"], "cpu")
    return ids, ids.flatten(), cos.repeat(B, 1), sin.repeat(B, 1), cu, mx
