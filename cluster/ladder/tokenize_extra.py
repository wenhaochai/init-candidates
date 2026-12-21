"""Pre-tokenize one /data/train/extra subset into the shared overtrain token store (run once per subset).

    python tokenize_extra.py --subset a [--threads 32] [--limit N]

Writes marin_store_big/nanotb_overtrain/<subset>/: tokens.bin (uint32), offsets.npy (int64 [n, 2], [start, end) per
session), ids.txt (session id per row), meta.json (counts, source size/mtime, check against the subset's stats.json).
Encoding is nanotb.export_data._encode exactly (the train split's): ids = tokenizer.encode(text, add_special_tokens=False)
(the text starts with <|begin_of_text|>, parsed as BOS 128000), BOS prepended only if missing, then EOS 128001.
Output goes to <subset>.tmp and is renamed when complete; a source file that changes during the run fails the run.
"""
import argparse
import gzip
import json
import os
import queue
import subprocess
import threading
import time

import numpy as np
from tokenizers import Tokenizer

SRC = "/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_public/dev/train/extra"
OUT = "/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_overtrain"
TOK = "/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_public/dev/tokenizer/tokenizer.json"
BOS, EOS = 128000, 128001


def accept(check, stats):
    """Sessions and bytes must equal stats.json. Tokens must equal it, or exceed it by exactly stats["removed"]: every
    subset with sessions removed after the contamination inspection (a +8, b1 +1, c1 +4, c9 +1, 2026-12-02) counts one
    token more than its stats.json, i.e. the stats update subtracted each removed session's tokens minus one."""
    if check["sessions"][0] != check["sessions"][1] or check["bytes"][0] != check["bytes"][1]:
        return False
    return check["tokens"][0] - check["tokens"][1] in (0, int(stats.get("removed") or 0))


def reader(path, q, batch_bytes, limit):
    p = subprocess.Popen(["pigz", "-dc", path], stdout=subprocess.PIPE, bufsize=1 << 24)
    texts, ids, nb, n = [], [], 0, 0
    for line in p.stdout:
        r = json.loads(line)
        texts.append(r["text"]); ids.append(r["id"]); nb += len(r["text"]); n += 1
        if nb >= batch_bytes:
            q.put((texts, ids)); texts, ids, nb = [], [], 0
        if limit and n >= limit:
            break
    if texts:
        q.put((texts, ids))
    p.stdout.close(); p.kill() if limit else p.wait()
    if not limit and p.returncode != 0:
        q.put(RuntimeError(f"pigz exit {p.returncode}"))
    q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)        # sessions (test only; output goes to <subset>.limit<N>)
    ap.add_argument("--batch_mb", type=int, default=256)
    a = ap.parse_args()
    os.environ["RAYON_NUM_THREADS"] = str(a.threads)
    src = os.path.join(SRC, a.subset, "sessions.jsonl.gz")
    st0 = os.stat(src)
    stats = json.load(open(os.path.join(SRC, a.subset, "stats.json")))
    name = a.subset + (f".limit{a.limit}" if a.limit else "")
    final, tmp = os.path.join(OUT, name), os.path.join(OUT, name + ".tmp")
    os.makedirs(tmp, exist_ok=True)
    tok = Tokenizer.from_file(TOK)
    q = queue.Queue(maxsize=3)
    threading.Thread(target=reader, args=(src, q, a.batch_mb << 20, a.limit), daemon=True).start()
    fout = open(os.path.join(tmp, "tokens.bin"), "wb")
    fid = open(os.path.join(tmp, "ids.txt"), "w")
    lens, n_tok, n_bytes, n_missing_bos, t0 = [], 0, 0, 0, time.time()
    while True:
        item = q.get()
        if item is None:
            break
        if isinstance(item, Exception):
            raise item
        texts, ids = item
        encs = tok.encode_batch(texts, add_special_tokens=False)
        for t, e, sid in zip(texts, encs, ids):
            x = e.ids
            if not x or x[0] != BOS:
                x = [BOS] + x
                n_missing_bos += 1
            arr = np.asarray(x + [EOS], dtype=np.uint32)
            fout.write(arr.tobytes())
            lens.append(len(arr)); n_tok += len(arr); n_bytes += len(t.encode("utf-8"))
            fid.write(sid + "\n")
        print(f"{a.subset}: {len(lens):,} sessions {n_tok/1e9:.3f} B tokens {time.time()-t0:.0f} s "
              f"({n_tok/(time.time()-t0)/1e6:.2f} M tok/s)", flush=True)
    fout.close(); fid.close()
    st1 = os.stat(src)
    if (st1.st_size, st1.st_mtime) != (st0.st_size, st0.st_mtime):
        raise SystemExit(f"{src} changed during the run: re-run")
    ends = np.cumsum(np.asarray(lens, dtype=np.int64))
    off = np.stack([ends - np.asarray(lens, dtype=np.int64), ends], 1)
    np.save(os.path.join(tmp, "offsets.npy"), off)
    toks = np.memmap(os.path.join(tmp, "tokens.bin"), dtype=np.uint32, mode="r")
    assert len(toks) == n_tok and (toks[off[:, 0]] == BOS).all() and (toks[off[:, 1] - 1] == EOS).all()
    check = {"sessions": [len(lens), stats.get("sessions")], "tokens": [n_tok, stats.get("tokens")],
             "bytes": [n_bytes, stats.get("bytes")]}
    ok = accept(check, stats) if not a.limit else None
    meta = {"subset": a.subset, "sessions": len(lens), "tokens": n_tok, "bytes": n_bytes,
            "missing_bos_added": n_missing_bos, "source": src, "source_size": st0.st_size,
            "source_mtime": st0.st_mtime, "stats_json": stats, "check_vs_stats [ours, stats.json]": check,
            "matches_stats": ok, "tokenizer": TOK, "seconds": round(time.time() - t0, 1),
            "encoding": "encode(text, add_special_tokens=False); BOS prepended if missing; + EOS"}
    json.dump(meta, open(os.path.join(tmp, "meta.json"), "w"), indent=1)
    if os.path.exists(final):
        os.rename(final, final + f".old{int(time.time())}")
    os.rename(tmp, final)
    print("DONE", json.dumps({k: meta[k] for k in ("subset", "sessions", "tokens", "matches_stats", "seconds")}), flush=True)
    if ok is False:
        raise SystemExit(f"MISMATCH vs stats.json: {check}")


if __name__ == "__main__":
    main()
