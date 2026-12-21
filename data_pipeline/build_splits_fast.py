#!/usr/bin/env python3
"""Fast parallel drop-in replacement for data/build_splits.py.

Produces byte-identical outputs after decompression (and byte-identical tokens.bin / offsets.npy)
in the exact same record order as build_splits.py for both `--preset dev` and `--preset final`:
  - Pass 1 scans flash.jsonl.gz and/or pro.jsonl.gz in parallel using block-level zlib decompression
    and bounded regex extraction of (repo_key, resolved) with a safe JSON decoder fallback.
  - Pass 2 streams ordered chunks of raw JSONL lines through a bounded worker pool; workers perform
    JSON parsing, malformed() filtering, split assignment, chat rendering, optional tokenization, and
    per-chunk RFC 1952 gzip member compression (level 1).
  - The main process resolves the order-dependent eval deduplication rule
    ("one trajectory per (model, instance_id) in heldout/dev"), writes concatenated gzip members
    and token buffers in exact order, and computes cumulative int64 token offsets.

Usage:
  python data/build_splits_fast.py --work-dir ./work --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json \
      --out ./swe_pretrain_data --workers 16
  python data/build_splits_fast.py --preset final --work-dir ./work \
      --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json --out ./final_data --workers 16
"""
import argparse
from collections import deque
import json
from multiprocessing import Pool
import os
from pathlib import Path
import random
import re
import sys
import zlib

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from build_splits import (  # noqa: E402
    BOS,
    CONTROL,
    DSML_MARKER,
    EOS,
    META,
    input_paths_for_model,
    malformed,
    render,
    resolve_split_args,
)

CHUNK_BYTES = 2 * 1024 * 1024
CHUNK_MAX_LINES = 64

# Anchored to byte 0 of the JSON object; matches only scalar metadata fields before "resolved"
_RE_RESOLVED = re.compile(
    rb'^\{\s*(?:"(?:id|model|dataset|task_source|instance_id|repo|language|category|license)"\s*:\s*'
    rb'(?:"(?:[^"\\]|\\.)*"|null|-?\d+)\s*,\s*)*"resolved"\s*:\s*(1|0|true|false|null)\s*,'
)
# Anchored to the end of the JSON object; matches unescaped repo_key string
_RE_REPO_KEY = re.compile(rb',\s*"repo_key"\s*:\s*"([^"\\]*)"\s*\}\s*$')

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

try:
    import msgspec as _msgspec

    class _Pass1Struct(_msgspec.Struct):
        repo_key: str
        resolved: int | bool | float | None = None

    _PASS1_DECODER = _msgspec.json.Decoder(_Pass1Struct)
except ImportError:
    _PASS1_DECODER = None


def iter_gz_lines(path, limit=None, block_size=4 * 1024 * 1024):
    """Yield raw UTF-8 JSONL lines (without trailing LF) from single- or multi-member gzip files."""
    if limit is not None and limit <= 0:
        return
    count = 0
    rem = b""
    decomp = zlib.decompressobj(zlib.MAX_WBITS | 32)
    with open(path, "rb") as f:
        buf = f.read(block_size)
        while buf:
            out = decomp.decompress(buf)
            if out:
                parts = (rem + out).split(b"\n")
                rem = parts.pop()
                for ln in parts:
                    if not ln:
                        continue
                    yield ln
                    count += 1
                    if limit is not None and count >= limit:
                        return
            if decomp.eof:
                unused = decomp.unused_data
                decomp = zlib.decompressobj(zlib.MAX_WBITS | 32)
                buf = unused if unused else f.read(block_size)
            else:
                buf = f.read(block_size)
        tail = decomp.flush()
        if tail:
            rem += tail
        if rem:
            yield rem


def _pass1_scan_file(args):
    path, limit, resolved_only = args
    repos = set()
    for ln in iter_gz_lines(path, limit=limit):
        if resolved_only:
            m1 = _RE_RESOLVED.match(ln, 0, 2048)
            if m1 is not None:
                val = m1.group(1)
                if val != b"1" and val != b"true":
                    continue
                m2 = _RE_REPO_KEY.search(ln, max(0, len(ln) - 512))
                if m2 is not None:
                    repos.add(m2.group(1).decode("utf-8"))
                    continue
            if _orjson is not None:
                r = _orjson.loads(ln)
                if r["resolved"] == 1:
                    repos.add(r["repo_key"])
            elif _PASS1_DECODER is not None:
                r = _PASS1_DECODER.decode(ln)
                if r.resolved == 1:
                    repos.add(r.repo_key)
            else:
                r = json.loads(ln)
                if r["resolved"] == 1:
                    repos.add(r["repo_key"])
        else:
            m2 = _RE_REPO_KEY.search(ln, max(0, len(ln) - 512))
            if m2 is not None:
                repos.add(m2.group(1).decode("utf-8"))
            elif _orjson is not None:
                repos.add(_orjson.loads(ln)["repo_key"])
            elif _PASS1_DECODER is not None:
                repos.add(_PASS1_DECODER.decode(ln).repo_key)
            else:
                repos.add(json.loads(ln)["repo_key"])
    return repos


def _gzip1(data: bytes) -> bytes:
    if not data:
        return b""
    c = zlib.compressobj(1, zlib.DEFLATED, zlib.MAX_WBITS | 16)
    return c.compress(data) + c.flush()


def _empty_gzip1() -> bytes:
    c = zlib.compressobj(1, zlib.DEFLATED, zlib.MAX_WBITS | 16)
    return c.flush()


_TOK = None
_SPLIT_OF = None
_DO_TOK = True


def _init_worker(split_of, tok_path, do_tok):
    global _TOK, _SPLIT_OF, _DO_TOK
    _SPLIT_OF = split_of
    _DO_TOK = bool(do_tok)
    if _DO_TOK and _TOK is None:
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_file(str(tok_path))


def _encode(text):
    ids = _TOK.encode(text, add_special_tokens=False).ids
    if not ids or ids[0] != BOS:
        ids = [BOS] + ids
    return np.asarray(ids + [EOS], dtype=np.uint32)


def _process_chunk(lines):
    dropped = {}
    dropped_failures = {"dev": 0, "heldout": 0}

    tr_sessions = 0
    tr_bytes = 0
    tr_repos = set()
    tr_resolved = 0
    tr_by_model = {}
    tr_trace_parts = []
    tr_sess_parts = []
    tr_tok_parts = []
    tr_tok_lens = []

    eval_candidates = []

    for raw in lines:
        r = json.loads(raw)
        why = malformed(r)
        if why:
            k = f"{r['model']}:{why}"
            dropped[k] = dropped.get(k, 0) + 1
            continue
        repo_key = r["repo_key"]
        sp = _SPLIT_OF.get(repo_key, "train")
        if sp != "train":
            if r["resolved"] != 1:
                dropped_failures[sp] += 1
                continue
            text = render(r)
            text_nbytes = len(text.encode("utf-8"))
            r["split"] = sp
            trace_gz = _gzip1((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
            sess_gz = _gzip1((json.dumps({**{k: r.get(k) for k in META}, "text": text}, ensure_ascii=False) + "\n").encode("utf-8"))
            if sp == "dev" and _DO_TOK:
                arr = _encode(text)
                tok_bytes = arr.tobytes()
                tok_len = int(len(arr))
            else:
                tok_bytes = None
                tok_len = 0
            eval_candidates.append((sp, r["model"], r["instance_id"], repo_key, text_nbytes, trace_gz, sess_gz, tok_bytes, tok_len))
        else:
            text = render(r)
            tr_sessions += 1
            tr_bytes += len(text.encode("utf-8"))
            tr_repos.add(repo_key)
            tr_resolved += int(r["resolved"] == 1)
            model = r["model"]
            tr_by_model[model] = tr_by_model.get(model, 0) + 1
            r["split"] = "train"
            tr_trace_parts.append((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
            tr_sess_parts.append((json.dumps({**{k: r.get(k) for k in META}, "text": text}, ensure_ascii=False) + "\n").encode("utf-8"))
            if _DO_TOK:
                arr = _encode(text)
                tr_tok_parts.append(arr.tobytes())
                tr_tok_lens.append(int(len(arr)))

    tr_trace_gz = _gzip1(b"".join(tr_trace_parts)) if tr_trace_parts else b""
    tr_sess_gz = _gzip1(b"".join(tr_sess_parts)) if tr_sess_parts else b""
    tr_tok_bytes = b"".join(tr_tok_parts) if tr_tok_parts else b""

    return (
        dropped,
        dropped_failures,
        (tr_sessions, tr_bytes, tr_repos, tr_resolved, tr_by_model, tr_trace_gz, tr_sess_gz, tr_tok_bytes, tr_tok_lens),
        eval_candidates,
    )


def _iter_line_chunks(paths, limit=None, chunk_bytes=CHUNK_BYTES, chunk_max_lines=CHUNK_MAX_LINES):
    buf = []
    nbytes = 0
    for path in paths:
        for ln in iter_gz_lines(path, limit=limit):
            buf.append(ln)
            nbytes += len(ln)
            if nbytes >= chunk_bytes or len(buf) >= chunk_max_lines:
                yield buf
                buf = []
                nbytes = 0
    if buf:
        yield buf


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preset", choices=["dev", "final"], default=None, help="Split configuration preset (dev or final)")
    ap.add_argument("--work-dir", required=True, help="Directory holding normalized flash.jsonl.gz / pro.jsonl.gz")
    ap.add_argument("--tokenizer", default=None, help="Path to tokenizer.json (required unless --no-tokenize is set)")
    ap.add_argument("--out", required=True, help="Destination dataset directory")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--heldout-frac", type=float, default=None)
    ap.add_argument("--dev-frac", type=float, default=None)
    ap.add_argument("--only", default=None, help="Keep records of one model (flash, pro, or both)")
    ap.add_argument("--exclude-eval-from", default=None, help="Exclude repos appearing in this model from eval splits")
    ap.add_argument("--tokenize", default=True, action=argparse.BooleanOptionalAction, help="Write tokens.bin and offsets.npy")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.tokenize and not a.tokenizer:
        ap.error("--tokenizer is required unless --no-tokenize is passed")

    n_workers = max(1, a.workers)
    only, excl, hfrac, dfrac, splits = resolve_split_args(a)
    in_paths = input_paths_for_model(a.work_dir, only)
    excl_paths = input_paths_for_model(a.work_dir, excl) if excl else []

    p1_tasks = [(p, a.limit, True) for p in in_paths] + [(p, a.limit, False) for p in excl_paths]
    if p1_tasks:
        with Pool(min(len(p1_tasks), n_workers)) as p1:
            p1_res = p1.map(_pass1_scan_file, p1_tasks)
        keys = set().union(*p1_res[:len(in_paths)])
        if excl_paths:
            keys -= set().union(*p1_res[len(in_paths):])
    else:
        keys = set()
    keys = sorted(keys)
    random.Random(0).shuffle(keys)
    nh, nd = round(len(keys) * hfrac), round(len(keys) * dfrac)
    split_of = {k: "heldout" for k in keys[:nh]} | {k: "dev" for k in keys[nh:nh + nd]}

    out = Path(a.out)
    files, stats = {}, {}
    for sp in splits:
        (out / sp).mkdir(parents=True, exist_ok=True)
        want_tok = a.tokenize and sp != "heldout"
        files[sp] = (
            open(out / sp / "traces.jsonl.gz", "wb"),
            open(out / sp / "sessions.jsonl.gz", "wb"),
            open(out / sp / "tokens.bin", "wb") if want_tok else None,
        )
        stats[sp] = {"sessions": 0, "tokens": 0, "bytes": 0, "repos": set(), "by_model": {}, "resolved": 0, "dropped_failures": 0}

    tok_lens = {sp: [] for sp in splits if sp != "heldout"}
    dropped = {}
    taken = set()

    def consume(res):
        c_dropped, c_dfail, tr_pack, eval_cands = res
        for k, v in c_dropped.items():
            dropped[k] = dropped.get(k, 0) + v
        stats["dev"]["dropped_failures"] += c_dfail["dev"]
        if "heldout" in stats:
            stats["heldout"]["dropped_failures"] += c_dfail["heldout"]

        tr_sessions, tr_bytes, tr_repos, tr_resolved, tr_by_model, tr_trace_gz, tr_sess_gz, tr_tok_bytes, tr_lens = tr_pack
        if tr_sessions:
            f_tr, f_ss, f_tb = files["train"]
            f_tr.write(tr_trace_gz)
            f_ss.write(tr_sess_gz)
            if f_tb is not None:
                f_tb.write(tr_tok_bytes)
            s = stats["train"]
            s["sessions"] += tr_sessions
            s["bytes"] += tr_bytes
            s["repos"].update(tr_repos)
            s["resolved"] += tr_resolved
            for m, cnt in tr_by_model.items():
                s["by_model"][m] = s["by_model"].get(m, 0) + cnt
            if f_tb is not None:
                s["tokens"] += len(tr_tok_bytes) // 4
                tok_lens["train"].extend(tr_lens)

        for sp, model, instance_id, repo_key, text_nbytes, trace_gz, sess_gz, tok_bytes, tlen in eval_cands:
            dedup_key = (model, instance_id)
            if dedup_key in taken:
                stats[sp]["dropped_repeats"] = stats[sp].get("dropped_repeats", 0) + 1
                continue
            taken.add(dedup_key)
            f_tr, f_ss, f_tb = files[sp]
            f_tr.write(trace_gz)
            f_ss.write(sess_gz)
            s = stats[sp]
            s["sessions"] += 1
            s["bytes"] += text_nbytes
            s["repos"].add(repo_key)
            s["resolved"] += 1
            s["by_model"][model] = s["by_model"].get(model, 0) + 1
            if f_tb is not None:
                f_tb.write(tok_bytes)
                s["tokens"] += tlen
                tok_lens[sp].append(tlen)

    max_inflight = max(6, n_workers * 3)
    pending = deque()
    with Pool(n_workers, initializer=_init_worker, initargs=(split_of, a.tokenizer, a.tokenize)) as pool:
        for raw_chunk in _iter_line_chunks(in_paths, limit=a.limit):
            while len(pending) >= max_inflight:
                consume(pending.popleft().get())
            pending.append(pool.apply_async(_process_chunk, (raw_chunk,)))
        while pending:
            consume(pending.popleft().get())

    empty_gz = _empty_gzip1()
    rule = (
        f"repo_key Random(0) shuffle; heldout {hfrac}, dev {dfrac} of eligible repos; heldout/dev successful only"
        if "heldout" in splits
        else f"repo_key Random(0) shuffle; dev {dfrac} of eligible repos; dev successful only"
    )
    for sp, (f_tr, f_ss, f_tb) in files.items():
        if f_tr.tell() == 0:
            f_tr.write(empty_gz)
        if f_ss.tell() == 0:
            f_ss.write(empty_gz)
        f_tr.close()
        f_ss.close()
        if f_tb is not None:
            f_tb.close()
            lens = np.asarray(tok_lens[sp], dtype=np.int64)
            off_arr = np.empty((len(lens), 2), dtype=np.int64)
            if len(lens):
                ends = np.cumsum(lens, dtype=np.int64)
                off_arr[:, 0] = ends - lens
                off_arr[:, 1] = ends
            np.save(out / sp / "offsets.npy", off_arr)
        s = stats[sp]
        s["repos"] = len(s["repos"])
        if sp == "heldout" or not a.tokenize:
            s["tokens"] = None
        payload = {"split": sp, **s}
        if "heldout" in splits or excl is not None:
            payload["only"] = only
            payload["exclude_eval_from"] = excl
        payload["rule"] = rule
        with open(out / sp / "stats.json", "w", encoding="utf-8") as sf:
            json.dump(payload, sf, indent=1)
        print(sp, json.dumps(s))
    print("dropped malformed trajectories", dropped)
    with open(out / "dropped.json", "w", encoding="utf-8") as df:
        json.dump({"malformed_think_dropped": dropped}, df)


if __name__ == "__main__":
    main()
