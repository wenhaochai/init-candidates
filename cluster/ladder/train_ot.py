"""Overtrain ladder trainer: plain Qwen3 (baselines/qwen3_130m recipe) at four sizes, one epoch over ALL training data.

    torchrun --standalone --nproc_per_node=8 train_ot.py --size 130m --run RUN_DIR [--stop_step N] [--deadline UNIX_TS]

One segment per call: resume from RUN_DIR/ckpt/latest (if any), train until the next eval step, --stop_step, the end, or
the deadline; write a resumable checkpoint every --ckpt_every_s seconds and at the end of the segment; at an eval step
also write RUN_DIR/eval/step_<N>/ (config.json, model.pt, tokenizer.json: the spec 8.2 layout code/model.py loads).
Exits 0 after a clean stop. run_ot.py drives segments and scoring.

Changes from baselines/qwen3_130m/train.py (the rest is that file's recipe, transcribed):
  sizes      Marin's released Qwen3 MuonH ladder (della_muonh_qwen3_scaling.py SIZES): shapes, batch tokens, lr, adam_lr,
             eps, momentum, max_grad_norm and warmup per size; peaks x lr_mult 1.0 (the recipe as is; session fix 2026-12-02)
  schedule   the baseline's (Levanter linear: constant, then linear to 0 over the last 80% of the steps), over one epoch;
             Marin's per-size warmup (0 at 130m, 1000 steps above)
  data       one pass over the union of the train split and the extra subsets; sessions shuffled (seed 0), concatenated
             (BOS ... EOS each), cut into 32768-token windows, windows in the baseline's linear-permutation order
  batch      gradient accumulation (--micro windows per GPU per pass) when a GPU's share does not fit at once
  no clock, no time-aware schedule, no compile warm-up (no training budget)
"""
import argparse
import datetime
import json
import math
import os
import queue
import shutil
import sys
import threading
import time

import numpy as np
import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "code"))
import model as M  # noqa: E402

TOKENIZER = "/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_public/dev/tokenizer/tokenizer.json"
DEV = "/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_public/dev"
STORE = "/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_overtrain"
EXTRA = ["a", "b1", "b2", "b3", "b4", "b5"] + [f"c{i}" for i in range(1, 13)] + ["d1", "d2"]

# Marin's SIZES (hidden, inter, layers, heads, kv, batch in 4096-token sequences, lr, adam_lr, eps, momentum, warmup, mgn)
SIZES = {
    "130m": dict(hidden=512, inter=1792, layers=6, heads=8, kv=8, seqs4k=128, lr=0.02, adam_lr=0.008, eps=1e-20,
                 momentum=0.95, warmup=0, mgn=1.0, schedule="linear"),
    "300m": dict(hidden=768, inter=2688, layers=12, heads=12, kv=12, seqs4k=128, lr=0.01, adam_lr=0.002, eps=1e-15,
                 momentum=0.98, warmup=1000, mgn=1.0, schedule="cosine"),
    "520m": dict(hidden=1024, inter=3584, layers=24, heads=16, kv=8, seqs4k=256, lr=0.01, adam_lr=0.002, eps=1e-15,
                 momentum=0.98, warmup=1000, mgn=1.0, schedule="cosine"),
    "1_2b": dict(hidden=2048, inter=7168, layers=16, heads=16, kv=8, seqs4k=256, lr=0.01, adam_lr=0.0015, eps=1e-15,
                 momentum=0.98, warmup=1000, mgn=2.0, schedule="cosine"),
}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=list(SIZES))
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=1.0)   # the recipe's peaks as is (130m: x0.5 and x1 tie at 32K, README)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--sources", default="all")          # comma list of train,a,b1,... (smoke: a subset)
    ap.add_argument("--micro", type=int, default=0)      # windows per GPU per forward/backward; 0 = size default
    ap.add_argument("--act_ckpt", type=int, default=-1)  # activation checkpointing per block; -1 = size default
    ap.add_argument("--n_evals", type=int, default=10)   # eval checkpoints at k/n_evals of the steps
    ap.add_argument("--eval_steps", default="")          # explicit eval steps (smoke), overrides --n_evals
    ap.add_argument("--total_steps", type=int, default=0)  # schedule length override (smoke); 0 = one epoch
    ap.add_argument("--stop_step", type=int, default=0)  # end this segment at this step (smoke resume test)
    ap.add_argument("--deadline", type=float, default=0)  # unix time: save and stop before it
    ap.add_argument("--save_s", type=float, default=600)  # seconds kept for the final save before the deadline
    ap.add_argument("--ckpt_every_s", type=float, default=3600)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=8192)
    ap.add_argument("--log_every", type=int, default=50)
    return ap.parse_args()


def model_config(size, T):
    s = SIZES[size]
    return dict(vocab=128256, hidden=s["hidden"], inter=s["inter"], layers=s["layers"], heads=s["heads"],
                kv_heads=s["kv"], head_dim=s["hidden"] // s["heads"], rope_theta=500000.0, eps=1e-5, seq_len=T)


def param_counts(c):
    D, I, L, H, KV, hd, V = c["hidden"], c["inter"], c["layers"], c["heads"], c["kv_heads"], c["head_dim"], c["vocab"]
    per_layer = D * H * hd + 2 * D * KV * hd + H * hd * D + 3 * D * I + 4 * D + 2 * hd
    non_emb = L * per_layer + D
    return {"total": non_emb + 2 * V * D, "non_embedding": non_emb, "embedding": V * D, "lm_head": V * D}


# ----------------------------------------------------------------------------------------------------------- data
class Stream:
    """The shuffled, concatenated token stream of all sources, read by window without materializing it."""

    def __init__(self, sources, seed, T):
        self.toks, self.fds, lens, starts, src = [], [], [], [], []
        for k, name in enumerate(sources):
            d = os.path.join(DEV, "train") if name == "train" else os.path.join(STORE, name)
            off = np.load(os.path.join(d, "offsets.npy"))
            self.toks.append(np.memmap(os.path.join(d, "tokens.bin"), dtype=np.uint32, mode="r"))
            self.fds.append(os.open(os.path.join(d, "tokens.bin"), os.O_RDONLY))   # window() reads with pread
            assert self.toks[-1].shape[0] == off[-1, 1], f"{d}: tokens.bin length != last offset"
            starts.append(off[:, 0]); lens.append(off[:, 1] - off[:, 0]); src.append(np.full(len(off), k, np.int16))
        starts, lens, src = np.concatenate(starts), np.concatenate(lens), np.concatenate(src)
        perm = np.random.default_rng(seed).permutation(len(lens))   # session-level shuffle
        self.start, self.len, self.src = starts[perm], lens[perm], src[perm]
        self.cum = np.concatenate([[0], np.cumsum(self.len)])
        self.sessions, self.tokens, self.T = len(lens), int(self.cum[-1]), T
        self.n = self.tokens // T   # whole windows; the last partial window is dropped

    def window(self, w):
        lo, hi = w * self.T, (w + 1) * self.T
        k = int(np.searchsorted(self.cum, lo, "right")) - 1
        out, pos = np.empty(self.T, np.int64), lo
        while pos < hi:
            a = pos - self.cum[k]
            take = min(int(self.len[k] - a), hi - pos)
            s0 = int(self.start[k] + a)
            # pread, not a memmap slice: the read releases the GIL, so the loader threads overlap their file reads
            # (a cold window from the file system takes ~30 ms; the same tokens as the memmap slice, 12-19 speed fix)
            buf = os.pread(self.fds[self.src[k]], take * 4, s0 * 4)
            assert len(buf) == take * 4
            out[pos - lo:pos - lo + take] = np.frombuffer(buf, np.uint32)
            pos += take; k += 1
        return out


class Loader:
    """Background thread: for step s, the global batch is windows perm[(s*B + j) % n], j < B (Levanter linear
    permutation, as the baseline); this rank takes its B/world slice."""

    THREADS = 8

    def __init__(self, stream, B, rank, world, data_seed, start_step):
        self.st, self.n = stream, stream.n
        rng = np.random.default_rng(data_seed)
        while True:
            a = int(rng.integers(1, self.n))
            if math.gcd(a, self.n) == 1:
                break
        self.a, self.b = a, int(rng.integers(0, self.n))
        self.B, self.bl = B, B // world
        self.lo = rank * self.bl
        # THREADS daemon threads; thread i builds steps start+i, start+i+THREADS, ...; next() takes them in step order.
        # One thread with one queue was bound by cold file reads (0.4-0.5 s a step, 12-19), more than the GPU step.
        self.qs = [queue.Queue(maxsize=2) for _ in range(self.THREADS)]
        self.step, self.k = start_step, 0
        for i in range(self.THREADS):
            threading.Thread(target=self._run, args=(i,), daemon=True).start()

    def wid(self, i):
        return (self.a * (i % self.n) + self.b) % self.n

    def _run(self, i):
        s = self.step + i
        while True:
            allw = [self.st.window(self.wid(s * self.B + j)) for j in range(self.B)]
            ids = np.stack(allw[self.lo:self.lo + self.bl])
            uniq = torch.from_numpy(np.unique(np.concatenate(allw)))
            self.qs[i].put((torch.from_numpy(ids).pin_memory(), uniq.pin_memory()))
            s += self.THREADS

    def next(self, device):
        ids, uniq = self.qs[self.k % self.THREADS].get()
        self.k += 1
        self.uniq = uniq.to(device, non_blocking=True)
        return ids.to(device, non_blocking=True)


# --------------------------------------------------------------------------------------------- loss (chunked CE)
def _ce_chunk(h, W, tgt, w, inv_n, out):
    logits = (h @ W.t()).float()
    lse = torch.logsumexp(logits, -1)
    tl = logits.gather(1, tgt[:, None]).squeeze(1)
    loss = ((lse - tl) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p = p - torch.nn.functional.one_hot(tgt, logits.shape[1]).to(p.dtype)
    out.copy_((p * (w * inv_n)[:, None]).to(torch.bfloat16))
    return loss


_ce_chunk_c = None


class ChunkedCE(torch.autograd.Function):
    """The baseline's chunked CE; the lm_head gradient is ADDED to gW_out times `scale` (gradient accumulation)."""

    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk, gW_out, scale):
        W = W32.to(torch.bfloat16)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        f = _ce_chunk_c or _ce_chunk
        g = torch.empty(h.shape[0], W.shape[0], dtype=torch.bfloat16, device=h.device)
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, h.shape[0], chunk):
            loss += f(h[i:i + chunk], W, tgt[i:i + chunk], w[i:i + chunk], inv_n, g[i:i + chunk])
        gW_out.add_(g.t() @ h, alpha=scale)
        gh = g @ W
        del g
        ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None, None


# ------------------------------------------------------------------------------------------------------ optimizer
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(G, steps=5, eps=1e-5):
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def norm_preserving(P, U, lr):
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def clip_(grads, max_norm):
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    torch._foreach_mul_(grads, torch.clamp(max_norm / norm, max=1.0))
    return norm


def _adamh(W, g, mu, nu, lr, b1, b2, bc1, bc2, eps):
    mu.lerp_(g, 1 - b1)
    nu.mul_(b2).addcmul_(g, g, value=1 - b2)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    W.copy_(norm_preserving(W[None], u[None], lr)[0])


_adamh_c = _adamh


class MuonH:
    """The baseline's MuonH (block matrices) + AdamH (lm_head) + Adam (embedding, norms), per-size hyperparameters."""

    def __init__(self, model, momentum, eps, max_grad_norm, beta1=0.9, beta2=0.98):
        self.m, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.muon = [p for blk in model.layers for n, p in blk.named_parameters() if p.ndim == 2]
        self.buf = [torch.zeros_like(p) for p in self.muon]
        self.groups = {}
        for i, p in enumerate(self.muon):
            self.groups.setdefault(tuple(sorted(p.shape)), []).append(i)
        self.head = model.lm_head.weight
        self.h_mu, self.h_nu, self.t = torch.zeros_like(self.head), torch.zeros_like(self.head), 0
        self.adam_params = [model.embed.weight] + [p for p in model.parameters() if p.ndim == 1]
        assert sum(p.numel() for p in self.muon + [self.head] + self.adam_params) == sum(p.numel() for p in model.parameters())
        self.adam = torch.optim.Adam(self.adam_params, lr=0.0, betas=(beta1, beta2), eps=eps, weight_decay=0.0, fused=True)

    def state_dict(self):
        return {"buf": self.buf, "h_mu": self.h_mu, "h_nu": self.h_nu, "t": self.t, "adam": self.adam.state_dict()}

    def load_state_dict(self, sd):
        torch._foreach_copy_(self.buf, sd["buf"])
        self.h_mu.copy_(sd["h_mu"]), self.h_nu.copy_(sd["h_nu"])
        self.t = sd["t"]
        self.adam.load_state_dict(sd["adam"])

    @torch.no_grad()
    def step(self, lr, adam_lr, wait):
        self.t += 1
        stats = {}
        wait("muon")
        g = [p.grad for p in self.muon]
        stats["gnorm_muon"] = clip_(g, self.mgn)
        torch._foreach_mul_(self.buf, self.m)
        torch._foreach_add_(self.buf, g)
        upd = torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))
        for key, idx in self.groups.items():
            ps = [self.muon[i] for i in idx]
            tr = [p.shape[0] > p.shape[1] for p in ps]
            U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
            P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
            newP = norm_preserving(P, newton_schulz(U), lr)
            for p, t, q in zip(ps, tr, newP.unbind(0)):
                p.copy_(q.mT if t else q)
        wait("head")
        gh = self.head.grad
        stats["gnorm_head"] = clip_([gh], self.mgn)
        dev = gh.device
        _adamh_c(self.head, gh, self.h_mu, self.h_nu, torch.tensor(lr, device=dev), self.b1, self.b2,
                 torch.tensor(1 - self.b1 ** self.t, device=dev), torch.tensor(1 - self.b2 ** self.t, device=dev), self.eps)
        wait("adam")
        stats["gnorm_adam"] = clip_([p.grad for p in self.adam_params], self.mgn)
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr
        self.adam.step()
        return stats


def lr_factor(t, total, warmup, decay=0.8, schedule="linear"):
    """The recipe's schedule per size (della_muonh_qwen3_scaling.py SIZES; session fix 2026-12-02):
    linear (130m): Levanter linear: linear warmup, constant, then linear to 0 over the last int(0.8 * total) steps;
    cosine (300m/520m/1_2b): linear warmup over `warmup` steps, then optax cosine_decay_schedule over total - warmup steps
    to min_lr_ratio 0 (Levanter cosine with decay=None)."""
    if schedule == "cosine":
        if warmup and t < warmup:
            return (t + 1) / warmup
        d = max(1, total - warmup)
        p = min(1.0, (t - warmup) / d)
        return 0.5 * (1.0 + math.cos(math.pi * p))
    if warmup and t < warmup:
        return (t + 1) / warmup
    decay_steps = int(decay * total)
    stable = total - decay_steps
    if t < stable:
        return 1.0
    return max(0.0, 1.0 - (t - stable) / decay_steps)


# ----------------------------------------------------------------------------------------------------- checkpoints
def save_ckpt(path, model, opt, meta):
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "meta": meta}, os.path.join(tmp, "state.pt"))
    json.dump(meta, open(os.path.join(tmp, "meta.json"), "w"), indent=1)
    old = path + ".old"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(path):
        os.rename(path, old)
    os.rename(tmp, path)
    shutil.rmtree(old, ignore_errors=True)


def save_eval(path, model, c, meta):
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    torch.save(model.state_dict(), os.path.join(tmp, "model.pt"))
    json.dump({"model": c, "meta": meta}, open(os.path.join(tmp, "config.json"), "w"), indent=1)
    shutil.copy(TOKENIZER, os.path.join(tmp, "tokenizer.json"))
    if os.path.exists(path):
        shutil.rmtree(path)
    os.rename(tmp, path)


def checksum(model):
    return float(sum(p.detach().double().abs().sum().item() for p in model.parameters()))


# ----------------------------------------------------------------------------------------------------------- main
def main():
    args = parse()
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))   # rank 0 saves while others wait
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.backends.cuda.matmul.allow_tf32 = True
    S = SIZES[args.size]
    T = args.seq_len
    B = S["seqs4k"] * 4096 // T                       # windows per step: Marin's batch tokens
    assert B % world == 0
    bl = B // world
    micro = args.micro or {"130m": 2, "300m": 1, "520m": 1, "1_2b": 1}[args.size]
    act_ckpt = args.act_ckpt if args.act_ckpt >= 0 else {"130m": 0, "300m": 0, "520m": 0, "1_2b": 0}[args.size]
    assert bl % micro == 0
    n_micro = bl // micro
    c = model_config(args.size, T)
    sources = ["train"] + EXTRA if args.sources == "all" else args.sources.split(",")
    stream = Stream(sources, args.seed, T)
    total = args.total_steps or stream.n // B          # one epoch; the last partial batch is dropped
    evals = [int(x) for x in args.eval_steps.split(",")] if args.eval_steps else \
        [round(k * total / args.n_evals) for k in range(1, args.n_evals + 1)]
    ck_dir = os.path.join(args.run, "ckpt", "latest")

    model = M.Qwen3(c).to(device)
    model.init_weights(args.seed)
    opt = MuonH(model, S["momentum"], S["eps"], S["mgn"])
    step = 0
    if os.path.exists(os.path.join(ck_dir, "state.pt")):
        sd = torch.load(os.path.join(ck_dir, "state.pt"), map_location=device, weights_only=False)
        model.load_state_dict(sd["model"])
        opt.load_state_dict(sd["opt"])
        step = sd["meta"]["step"]
        assert sd["meta"]["total_steps"] == total and sd["meta"]["size"] == args.size, "checkpoint from another plan"
        if rank == 0:
            cs = checksum(model)
            print(f"resumed step {step} from {ck_dir}; param checksum {cs:.6f} (saved {sd['meta'].get('checksum')})",
                  flush=True)
            if sd["meta"].get("checksum") is not None:
                assert abs(cs - sd["meta"]["checksum"]) <= 1e-9 * abs(cs), "restored weights differ from the saved ones"
        del sd
    nxt = [e for e in evals if e > step]
    stop = min([total] + nxt[:1] + ([args.stop_step] if args.stop_step else []))
    if step >= total:
        if rank == 0:
            print("already done", flush=True)
        dist.destroy_process_group()
        return

    rope = M.rope_tables(T, c["head_dim"], c["rope_theta"], device)
    cos, sin = rope[0].repeat(micro, 1), rope[1].repeat(micro, 1)
    global _ce_chunk_c, _adamh_c
    if args.compile:
        M.compile_blocks()
        _ce_chunk_c = torch.compile(_ce_chunk)
        _adamh_c = torch.compile(_adamh)

    loader = Loader(stream, B, rank, world, 42 + args.seed, step)
    gW = torch.zeros_like(model.lm_head.weight)
    group_of = {p: "muon" for p in opt.muon}
    group_of.update({p: "adam" for p in opt.adam_params})
    works = {"muon": [], "head": [], "adam": []}
    emb = model.embed.weight
    emb_rows = {}
    sync = [False]

    def _reduce_hook(p):   # all-reduce each gradient after the last micro-batch's backward produced it
        if not sync[0]:
            return
        if p is emb:   # exact: rows absent from the global batch are zero on every rank
            idx = loader.uniq
            rows = p.grad.index_select(0, idx)
            emb_rows["v"] = (idx, rows)
            works["adam"].append(dist.all_reduce(rows, op=dist.ReduceOp.AVG, async_op=True))
            return
        works[group_of[p]].append(dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True))

    for p in group_of:
        p.register_post_accumulate_grad_hook(_reduce_hook)

    def wait(group):
        for wk in works[group]:
            wk.wait()
        works[group] = []
        if group == "adam" and emb_rows:
            idx, rows = emb_rows.pop("v")
            emb.grad.index_copy_(0, idx, rows)

    w_mask = torch.ones(micro, T, device=device)
    w_mask[:, -1] = 0
    w_mask = w_mask.flatten()

    def hidden(ids, cu):
        if not act_ckpt:
            return model.hidden(ids, cos, sin, cu, T)
        x = model.embed(ids).to(torch.bfloat16)
        for blk in model.layers:
            x = torch.utils.checkpoint.checkpoint(blk, x, cos, sin, cu, T, use_reentrant=False)
        return M.rms_norm(x, model.norm, c["eps"])

    def fwd_bwd(ids_all):
        gW.zero_()
        tot = 0.0
        for m in range(n_micro):
            ids = ids_all[m * micro:(m + 1) * micro]
            cu, _ = M.doc_boundaries(ids)
            ids = ids.flatten()
            sync[0] = m == n_micro - 1
            h = hidden(ids, cu)
            loss = ChunkedCE.apply(h, model.lm_head.weight, torch.roll(ids, -1), w_mask, args.ce_chunk, gW, 1.0 / n_micro)
            if sync[0]:
                works["head"].append(dist.all_reduce(gW, op=dist.ReduceOp.AVG, async_op=True))
            (loss / n_micro).backward()
            tot += loss.detach() / n_micro
        model.lm_head.weight.grad = gW
        return tot

    peak_lr, peak_alr = S["lr"] * args.lr_mult, S["adam_lr"] * args.lr_mult
    pc = param_counts(c)
    assert pc["total"] == sum(p.numel() for p in model.parameters())
    tok_step = B * T
    if rank == 0:
        os.makedirs(args.run, exist_ok=True)
        plan = {"size": args.size, "model": c, "params": pc, "sources": sources, "sessions": stream.sessions,
                "stream_tokens": stream.tokens, "windows": stream.n, "batch_windows": B, "micro": micro,
                "n_micro": n_micro, "act_ckpt": act_ckpt, "tokens_per_step": tok_step, "total_steps": total,
                "eval_steps": evals, "peak_lr": peak_lr, "peak_adam_lr": peak_alr, "warmup": S["warmup"],
                "momentum": S["momentum"], "eps": S["eps"], "max_grad_norm": S["mgn"], "seed": args.seed,
                "lr_mult": args.lr_mult}
        json.dump(plan, open(os.path.join(args.run, "plan.json"), "w"), indent=1)
        print("PLAN", json.dumps(plan), f"segment {step} -> {stop}", flush=True)
        logf = open(os.path.join(args.run, "train_log.jsonl"), "a", buffering=1)

    def meta():
        return {"step": step, "tokens_seen": step * tok_step, "total_steps": total, "size": args.size,
                "time": time.time(), "checksum": checksum(model)}

    t_seg = time.time()
    t_ck = t_seg
    losses, t_log, n_log = [], time.time(), 0
    reason = "stop"
    while step < stop:
        ids = loader.next(device)
        f = lr_factor(step, total, S["warmup"], schedule=S["schedule"])
        loss = fwd_bwd(ids)
        st = opt.step(peak_lr * f, peak_alr * f, wait)
        for p in model.parameters():
            p.grad = None
        step += 1
        losses.append(loss)
        n_log += 1
        if step % args.log_every == 0 or step <= 3 or step == stop:
            ls = torch.stack(losses).float().mean().item()
            torch.cuda.synchronize()
            dt = (time.time() - t_log) / n_log
            if rank == 0:
                rec = {"step": step, "tokens": step * tok_step, "loss": ls, "lr_factor": f, "step_s": dt,
                       "tok_s": tok_step / dt, "mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                       **{k: v.item() for k, v in st.items()}}
                print(json.dumps(rec), flush=True)
                logf.write(json.dumps(rec) + "\n")
            if not math.isfinite(ls):
                raise SystemExit(f"non-finite loss at step {step}")
            losses, t_log, n_log = [], time.time(), 0
        if step % 10 and step < stop:
            continue
        # one decision for all ranks (every 10 steps): deadline or hourly checkpoint
        flag = torch.tensor([0, 0], device=device)
        if rank == 0:
            now = time.time()
            flag[0] = int(bool(args.deadline) and now > args.deadline - args.save_s)
            flag[1] = int(now - t_ck > args.ckpt_every_s)
        dist.broadcast(flag, 0)
        if flag[0]:
            reason = "deadline"
            break
        if flag[1] and step < stop:
            if rank == 0:
                save_ckpt(ck_dir, model, opt, meta())
                print(f"checkpoint step {step}", flush=True)
            dist.barrier()
            t_ck = time.time()

    if rank == 0:
        m = meta()
        if step in evals:
            save_eval(os.path.join(args.run, "eval", f"step_{step:07d}"), model, c, m)
        save_ckpt(ck_dir, model, opt, m)
        print("SEGMENT_END", json.dumps({"step": step, "reason": reason, "seconds": time.time() - t_seg,
                                         "checksum": m["checksum"]}), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
