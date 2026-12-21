"""CPU check of the qwen3_ladder start-gain switch: at 130m and 300m, G=0.25 changes only post_attn_layernorm (to 0.25)
and every other tensor equals the published recipe's (G=1.0) draw bit for bit."""
import os, sys, torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "code"))
import model as M
from train_ot import model_config
ok = True
for size in ("130m", "300m"):
    sds = {}
    for g in ("1.0", "0.25"):
        os.environ["INIT_POST_ATTN"] = g
        m = M.Qwen3(model_config(size, 32768)); m.init_weights(0)
        sds[g] = {k: v.detach().clone() for k, v in m.state_dict().items()}
    diff = [k for k in sds["1.0"] if not torch.equal(sds["1.0"][k], sds["0.25"][k])]
    want = [k for k in sds["1.0"] if k.endswith("post_attn_layernorm")]
    vals = sorted({float(sds["0.25"][k].unique()[0]) for k in want})
    good = sorted(diff) == sorted(want) and vals == [0.25] and all(sds["1.0"][k].eq(1).all() for k in want)
    ok &= good
    print(size, "changed", len(diff), "of", len(sds["1.0"]), "| post_attn tensors", len(want), "values", vals, "OK" if good else "FAIL")
print("ALL OK" if ok else "FAIL")
