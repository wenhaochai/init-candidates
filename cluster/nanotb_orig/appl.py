"""APPL (AgenticPPL v0.2.0) of a submission's model M (spec 8.3 step 4); reported, not ranked.

  python -m nanotb.appl --submission DIR --ckpt OUT_DIR --out APPL.json [--splits heldout,dev] [--gpus 8]

1. Each release trajectory is rendered with the marin tokenizer's chat template by the toolkit's own renderer
   (agenticppl.render.render, typed byte spans; checked with measure.same_spans against the canonical spans), as the
   toolkit does for our models.
2. M tokenizes the rendering; bits per token come from nanotb.bpb.token_bits (the BPB windows; a trajectory that fits
   in M.context is one window, so a model that sees the whole trajectory is scored as the toolkit scores it).
3. Token byte ranges: M.token_offsets(text) (character offsets) if M has it, else an incremental decode of the ids
   (each token starts where the text decoded so far ends; tokens inside one multi-byte character share its start).
4. The pick ranges are mapped to tokens with agenticppl.measure (range_rows, capped_bits / prob_mean). The default
   pick set obsgain-easy is capped_bits: positive bits, lower is better (v0.2.0 convention).
Result: {splits: {split: {agenticppl, picks_name, n_ranges, plain_ppl, picks: {...}}}, docs_unmatched, ...}.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

TOOLKIT = "/scratch/gpfs/KARTHIKN/wc9403/tools/AgenticPPL"
TOKDIR = "/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/synth_analysis/agent_corpus_chat/tokenizer"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TOOLKIT not in sys.path:
    sys.path.insert(0, TOOLKIT)


def render_all(docs):
    """[(text, spans, matched)] with the marin template, via the toolkit's renderer."""
    from agenticppl.measure import same_spans
    from agenticppl.render import Renderer
    rd = Renderer(TOKDIR)
    out = []
    for d in docs:
        text, spans = rd(d["messages"])
        out.append((text, spans, same_spans(d["text"], d["spans"], text, spans)))
    return out


def decode_offsets(M, ids, text):
    """Character (start, end) of each token by incremental decoding; None if the pieces do not rebuild text."""
    n = len(ids)
    st = np.zeros(n, np.int64)
    en = np.zeros(n, np.int64)
    pos = 0
    prefix = read = 0
    prev_text = ""
    pieces = []
    for i in range(n):
        new = M.detokenize(ids[prefix:i + 1])
        if len(new) > len(prev_text) and not new.endswith("�"):
            delta = new[len(prev_text):]
            st[read:i + 1] = pos
            pos += len(delta)
            en[read:i + 1] = pos
            pieces.append(delta)
            prefix, read = read, i + 1
            prev_text = M.detokenize(ids[prefix:read])
        # else: the token ends inside a character (or adds no text); it joins the next emitted piece
    st[read:] = pos
    en[read:] = pos
    if "".join(pieces) != text:
        return None
    return np.stack([st, en], 1)


def worker(submission, ckpt, docs_idx, part_out, device=None):
    import torch
    from agenticppl.data import trajectories
    from agenticppl.measure import token_bytes
    from nanotb.bpb import token_bits
    from nanotb.score import load_model
    t0 = time.time()
    if device is None:
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    docs = trajectories(os.path.join(TOOLKIT, "release"))
    docs = [docs[i] for i in docs_idx]
    M = load_model(submission, ckpt, device)
    rend = render_all(docs)
    out = {}
    for d, (text, spans, matched) in zip(docs, rend):
        ids = list(M.tokenize(text))
        off = np.asarray(M.token_offsets(text), np.int64).reshape(-1, 2) if hasattr(M, "token_offsets") else \
            decode_offsets(M, ids, text)
        ok = off is not None and len(off) == len(ids)
        s, e = token_bytes(text, off) if ok else (np.zeros(len(ids), np.int64), np.zeros(len(ids), np.int64))
        bits = token_bits(M, ids, device)
        out[d["id"]] = {"spans": spans if (matched and ok) else None, "start": s, "end": e, "bits": bits,
                        "matched": bool(matched), "offsets_ok": bool(ok)}
    import pickle
    with open(part_out + ".tmp", "wb") as f:
        pickle.dump({"docs": out, "seconds": time.time() - t0}, f)
    os.replace(part_out + ".tmp", part_out)


def run(submission, ckpt, out, splits=("heldout", "dev"), gpus=8, picks=None, env=None, log=None, timeout=None,
        limit=None):
    import pickle
    from agenticppl import __version__
    from agenticppl.data import pick_sets, trajectories
    from agenticppl.measure import agenticppl_of, plain_ppl
    t0 = time.time()
    data = os.path.join(TOOLKIT, "release")
    docs = trajectories(data)
    idx = [i for i, d in enumerate(docs) if d["split"] in splits]
    if limit:
        idx = idx[:limit]
    sets = pick_sets(data, [picks] if picks else None)
    pdir = (out or "appl") + ".parts"
    os.makedirs(pdir, exist_ok=True)
    nw = max(1, gpus)
    shards = [idx[r::nw] for r in range(nw)]
    if gpus == 0:
        import torch
        worker(submission, ckpt, shards[0], f"{pdir}/part0.pkl", torch.device("cpu"))
    else:
        procs = []
        for r in range(nw):
            json.dump(shards[r], open(f"{pdir}/idx{r}.json", "w"))
            e = dict(env if env is not None else os.environ)
            e["CUDA_VISIBLE_DEVICES"] = str(r)
            e["PYTHONPATH"] = HERE + (":" + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
            cmd = [sys.executable, "-m", "nanotb.appl", "--worker", "--submission", submission, "--ckpt", ckpt,
                   "--idx", f"{pdir}/idx{r}.json", "--part", f"{pdir}/part{r}.pkl"]
            procs.append(subprocess.Popen(cmd, env=e, cwd=HERE, stdout=log, stderr=subprocess.STDOUT if log else None))
        codes = []
        for p in procs:
            try:
                codes.append(p.wait(timeout=None if timeout is None else max(1, timeout - (time.time() - t0))))
            except subprocess.TimeoutExpired:
                for q in procs:
                    q.kill()
                raise TimeoutError(f"APPL exceeded {timeout} s")
        if any(codes):
            raise RuntimeError(f"APPL workers failed with exit codes {codes}")
    per = {}
    for r in range(nw):
        p = f"{pdir}/part{r}.pkl"
        if os.path.exists(p):
            per.update(pickle.load(open(p, "rb"))["docs"])
    model = {k: (v["spans"], v["start"], v["end"]) for k, v in per.items()}
    bits = {k: v["bits"] for k, v in per.items()}
    sel = [docs[i] for i in idx]
    res = {"agenticppl_version": __version__, "convention": "capped_bits sets are positive bits (lower is better)",
           "submission": os.path.abspath(submission), "ckpt": os.path.abspath(ckpt), "template": TOKDIR,
           "docs_unmatched": sum(1 for v in per.values() if not v["matched"]),
           "docs_bad_offsets": sum(1 for v in per.values() if not v["offsets_ok"]), "splits": {}}
    for sp in splits:
        ds = [d for d in sel if d["split"] == sp]
        if not ds:
            continue
        pk = {name: agenticppl_of(ds, ps["ranges"], model, bits, ps["combine"]) for name, ps in sets.items()
              if sp in ps["splits"]}
        first = next(iter(pk), None)
        res["splits"][sp] = {"n_docs": len(ds), "picks_name": first, "agenticppl": pk[first]["agenticppl"] if first else None,
                             "n_ranges": pk[first]["n_ranges"] if first else 0, "plain_ppl": plain_ppl(ds, model, bits),
                             "picks": pk}
    res["seconds"] = time.time() - t0
    if out:
        json.dump(res, open(out, "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True, help="submission dir (model.py) or a model .py file")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--splits", default="heldout,dev")
    ap.add_argument("--picks", default=None)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--idx", default=None)
    ap.add_argument("--part", default=None)
    a = ap.parse_args()
    if a.worker:
        worker(a.submission, a.ckpt, json.load(open(a.idx)), a.part)
        return
    res = run(a.submission, a.ckpt, a.out, tuple(a.splits.split(",")), a.gpus, a.picks, limit=a.limit)
    print(json.dumps({sp: {k: v[k] for k in ("n_docs", "picks_name", "agenticppl", "n_ranges", "plain_ppl")}
                      for sp, v in res["splits"].items()} | {"docs_unmatched": res["docs_unmatched"],
                                                            "docs_bad_offsets": res["docs_bad_offsets"]}))


if __name__ == "__main__":
    main()
