#!/usr/bin/env python3
"""Assemble the combined 21-source SWE-PreTrain training split in main-line order.

Concatenates `train`, `a`, `b1`..`b5`, `c1`..`c12`, `d1`, `d2` (or a selected subset in main-line order)
into one split directory matching the layout of `<data>/train/` (`docs/DATA_FORMAT.md`):
  - `sessions.jsonl.gz`   concatenated gzip stream over all sessions in main-line order
  - `stats.json`          aggregate split statistics (`sessions`, `bytes`, `tokens`, `repos`, `resolved`)
  - `manifest.json`       per-source `sessions`, `bytes`, `jsonl_sha256`, `gz_sha256`, and index ranges
  - `tokens.bin` + `offsets.npy`  (`uint32` token stream and `int64 [N, 2]` session spans, when `--tokenize` is set)
  - `LICENSE.OpenMDW-1.1` retained when `d1` or `d2` is included

Usage:
    # Build combined sessions.jsonl.gz + manifest.json + stats.json
    python data/build_mix.py \
        --train-dir ./swe_pretrain_data/train \
        --extra-dir ./extra_sources \
        --out ./swe_pretrain_mix/train \
        --workers 16

    # Also write tokens.bin and offsets.npy (reusing ./swe_pretrain_data/train/tokens.bin when present)
    python data/build_mix.py \
        --train-dir ./swe_pretrain_data/train \
        --extra-dir ./extra_sources \
        --out ./swe_pretrain_mix/train \
        --tokenize \
        --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json \
        --workers 16
"""
import argparse
import hashlib
import json
from multiprocessing import Pool
import os
import shutil
import sys
import time
import zlib

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from build_splits import BOS, EOS  # noqa: E402
from download_mix import SOURCES_JSON, load_mix_spec, resolve_source_names  # noqa: E402

COPY_BUF = 16 << 20


def _empty_gzip1() -> bytes:
    c = zlib.compressobj(1, zlib.DEFLATED, zlib.MAX_WBITS | 16)
    return c.flush()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(COPY_BUF)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _scan_source_gz(args):
    src_name, src_dir = args
    gz_path = os.path.join(src_dir, "sessions.jsonl.gz")
    if not os.path.isfile(gz_path):
        raise FileNotFoundError(f"Missing sessions.jsonl.gz for source {src_name!r}: {gz_path}")

    gz_sha = hashlib.sha256()
    jsonl_sha = hashlib.sha256()
    gz_bytes = 0
    jsonl_bytes = 0
    sessions = 0
    text_bytes = 0
    resolved_1 = 0
    repos = set()

    decomp = zlib.decompressobj(zlib.MAX_WBITS | 32)
    rem = b""

    def handle_line(ln: bytes):
        nonlocal sessions, text_bytes, resolved_1
        if not ln:
            return
        r = json.loads(ln)
        sessions += 1
        text_bytes += len(r["text"].encode("utf-8"))
        if r.get("resolved") == 1:
            resolved_1 += 1
        rk = r.get("repo_key")
        if rk:
            repos.add(rk)

    with open(gz_path, "rb") as f:
        buf = f.read(4 << 20)
        new_file_chunk = True
        while buf:
            if new_file_chunk:
                gz_sha.update(buf)
                gz_bytes += len(buf)
            out = decomp.decompress(buf)
            if out:
                jsonl_sha.update(out)
                jsonl_bytes += len(out)
                parts = (rem + out).split(b"\n")
                rem = parts.pop()
                for ln in parts:
                    handle_line(ln)
            if decomp.eof:
                unused = decomp.unused_data
                decomp = zlib.decompressobj(zlib.MAX_WBITS | 32)
                if unused:
                    buf = unused
                    new_file_chunk = False
                else:
                    buf = f.read(4 << 20)
                    new_file_chunk = True
            else:
                buf = f.read(4 << 20)
                new_file_chunk = True
        tail = decomp.flush()
        if tail:
            jsonl_sha.update(tail)
            jsonl_bytes += len(tail)
            rem += tail
        if rem:
            handle_line(rem)

    return {
        "source": src_name,
        "sessions": sessions,
        "bytes": text_bytes,
        "jsonl_bytes": jsonl_bytes,
        "jsonl_sha256": jsonl_sha.hexdigest(),
        "gz_bytes": gz_bytes,
        "gz_sha256": gz_sha.hexdigest(),
        "resolved": resolved_1,
        "repos": sorted(repos),
    }


_TOK = None


def _init_tok(tok_path):
    global _TOK
    from tokenizers import Tokenizer
    _TOK = Tokenizer.from_file(tok_path)


def _tok_chunk(raw_lines):
    texts = [json.loads(ln)["text"] for ln in raw_lines]
    encs = _TOK.encode_batch(texts, add_special_tokens=False)
    parts = []
    lens = []
    for e in encs:
        ids = e.ids
        if not ids or ids[0] != BOS:
            ids = [BOS] + ids
        arr = np.asarray(ids + [EOS], dtype=np.uint32)
        parts.append(arr.tobytes())
        lens.append(int(len(arr)))
    return b"".join(parts), lens


def _iter_raw_line_batches(gz_path, batch_lines=128, batch_bytes=4 << 20):
    from build_splits_fast import iter_gz_lines

    buf = []
    nb = 0
    for ln in iter_gz_lines(gz_path):
        buf.append(ln)
        nb += len(ln)
        if len(buf) >= batch_lines or nb >= batch_bytes:
            yield buf
            buf = []
            nb = 0
    if buf:
        yield buf


def resolve_source_dirs(selected_names, train_dir, extra_dir):
    out = {}
    for name in selected_names:
        if name == "train":
            if not train_dir:
                raise ValueError("--train-dir is required when `train` is included in --sources")
            out[name] = train_dir
        else:
            if not extra_dir:
                raise ValueError(f"--extra-dir is required when extra source {name!r} is included in --sources")
            out[name] = os.path.join(extra_dir, name)
    return out


def build_mix(
    out_dir,
    train_dir=None,
    extra_dir=None,
    sources="all",
    tokenize=False,
    tokenizer_path=None,
    recompute_tokens=False,
    workers=8,
    spec_path=SOURCES_JSON,
):
    t0 = time.time()
    if tokenize and not tokenizer_path:
        raise ValueError("--tokenizer is required when --tokenize is enabled")

    spec = load_mix_spec(spec_path)
    selected = resolve_source_names(spec, sources)
    # Enforce canonical main-line order from mix_sources.json regardless of CLI argument order
    canonical_order = [s["source"] for s in spec["sources"] if s["source"] in set(selected)]
    by_name = {s["source"]: s for s in spec["sources"]}
    src_dirs = resolve_source_dirs(canonical_order, train_dir, extra_dir)

    os.makedirs(out_dir, exist_ok=True)
    scan_jobs = [(name, src_dirs[name]) for name in canonical_order]
    n_workers = max(1, workers)
    with Pool(min(n_workers, len(scan_jobs))) as pool:
        scanned_list = pool.map(_scan_source_gz, scan_jobs)
    scanned = {d["source"]: d for d in scanned_list}

    # Concatenate sessions.jsonl.gz in main-line order
    out_gz = os.path.join(out_dir, "sessions.jsonl.gz")
    tmp_gz = out_gz + ".tmp"
    combined_gz_sha = hashlib.sha256()
    combined_gz_bytes = 0
    wrote_any = False
    with open(tmp_gz, "wb") as fo:
        for name in canonical_order:
            s_info = scanned[name]
            if s_info["sessions"] == 0:
                continue
            src_gz = os.path.join(src_dirs[name], "sessions.jsonl.gz")
            with open(src_gz, "rb") as fi:
                while True:
                    chunk = fi.read(COPY_BUF)
                    if not chunk:
                        break
                    fo.write(chunk)
                    combined_gz_sha.update(chunk)
                    combined_gz_bytes += len(chunk)
                    wrote_any = True
        if not wrote_any:
            empty = _empty_gzip1()
            fo.write(empty)
            combined_gz_sha.update(empty)
            combined_gz_bytes += len(empty)
    os.replace(tmp_gz, out_gz)

    # Optional tokenization into tokens.bin + offsets.npy
    per_source_tokens = {}
    if tokenize:
        tok_out = os.path.join(out_dir, "tokens.bin")
        off_out = os.path.join(out_dir, "offsets.npy")
        tok_tmp = tok_out + ".tmp"
        all_offsets = []
        cum_tokens = 0

        need_pool = any(
            recompute_tokens
            or not (
                os.path.isfile(os.path.join(src_dirs[n], "tokens.bin"))
                and os.path.isfile(os.path.join(src_dirs[n], "offsets.npy"))
            )
            for n in canonical_order
        )
        tok_pool = Pool(n_workers, initializer=_init_tok, initargs=(tokenizer_path,)) if need_pool else None
        try:
            with open(tok_tmp, "wb") as ftok:
                for name in canonical_order:
                    sdir = src_dirs[name]
                    expected_n = scanned[name]["sessions"]
                    sbin = os.path.join(sdir, "tokens.bin")
                    soff = os.path.join(sdir, "offsets.npy")
                    if not recompute_tokens and os.path.isfile(sbin) and os.path.isfile(soff):
                        off = np.load(soff)
                        if off.shape != (expected_n, 2):
                            raise RuntimeError(
                                f"{soff} shape {off.shape} does not match session count {expected_n}"
                            )
                        n_tok = int(off[-1, 1]) if expected_n else 0
                        if os.path.getsize(sbin) != n_tok * 4:
                            raise RuntimeError(
                                f"{sbin} byte size {os.path.getsize(sbin)} != {n_tok * 4}"
                            )
                        if expected_n:
                            mm = np.memmap(sbin, dtype=np.uint32, mode="r")
                            k = min(expected_n, 64)
                            if not ((mm[off[:k, 0]] == BOS).all() and (mm[off[:k, 1] - 1] == EOS).all()):
                                raise RuntimeError(f"{sbin} failed BOS..EOS boundary check")
                            del mm
                            with open(sbin, "rb") as fi:
                                while True:
                                    b = fi.read(COPY_BUF)
                                    if not b:
                                        break
                                    ftok.write(b)
                            all_offsets.append(off.astype(np.int64) + cum_tokens)
                        per_source_tokens[name] = (cum_tokens, cum_tokens + n_tok, n_tok)
                        cum_tokens += n_tok
                    else:
                        src_gz = os.path.join(sdir, "sessions.jsonl.gz")
                        lens = []
                        for tok_bytes, batch_lens in tok_pool.imap(_tok_chunk, _iter_raw_line_batches(src_gz)):
                            if tok_bytes:
                                ftok.write(tok_bytes)
                            lens.extend(batch_lens)
                        if len(lens) != expected_n:
                            raise RuntimeError(f"Tokenized {len(lens)} sessions for {name}, expected {expected_n}")
                        if lens:
                            arr_l = np.asarray(lens, dtype=np.int64)
                            ends = np.cumsum(arr_l, dtype=np.int64)
                            off = np.stack([ends - arr_l, ends], axis=1)
                            n_tok = int(ends[-1])
                            all_offsets.append(off + cum_tokens)
                        else:
                            n_tok = 0
                        per_source_tokens[name] = (cum_tokens, cum_tokens + n_tok, n_tok)
                        cum_tokens += n_tok
        finally:
            if tok_pool is not None:
                tok_pool.close()
                tok_pool.join()

        os.replace(tok_tmp, tok_out)
        full_off = np.concatenate(all_offsets, axis=0) if all_offsets else np.empty((0, 2), dtype=np.int64)
        np.save(off_out, full_off)
    else:
        cum_tokens = None

    if any(n in ("d1", "d2") for n in canonical_order):
        omdw = os.path.join(REPO_ROOT, "LICENSES", "OpenMDW-1.1.txt")
        if os.path.isfile(omdw):
            shutil.copy2(omdw, os.path.join(out_dir, "LICENSE.OpenMDW-1.1"))

    manifest_sources = []
    union_repos = set()
    cum_sessions = 0
    total_text_bytes = 0
    total_jsonl_bytes = 0
    total_resolved = 0

    for name in canonical_order:
        s_info = scanned[name]
        meta = by_name[name]
        union_repos.update(s_info["repos"])
        s_start = cum_sessions
        s_end = cum_sessions + s_info["sessions"]
        cum_sessions = s_end
        total_text_bytes += s_info["bytes"]
        total_jsonl_bytes += s_info["jsonl_bytes"]
        total_resolved += s_info["resolved"]

        entry = {
            "source": name,
            "order": meta["order"],
            "dataset_id": meta["dataset_id"],
            "revision": meta["revision"],
            "harness": meta["harness"],
            "model": meta["model"],
            "license": meta["license"],
            "sessions": s_info["sessions"],
            "session_range": [s_start, s_end],
            "bytes": s_info["bytes"],
            "jsonl_bytes": s_info["jsonl_bytes"],
            "jsonl_sha256": s_info["jsonl_sha256"],
            "gz_bytes": s_info["gz_bytes"],
            "gz_sha256": s_info["gz_sha256"],
            "repos": len(s_info["repos"]) if s_info["repos"] else None,
            "resolved": s_info["resolved"],
        }
        if tokenize:
            t_start, t_end, n_tok = per_source_tokens[name]
            entry["tokens"] = n_tok
            entry["token_range"] = [t_start, t_end]
        else:
            entry["tokens"] = None
        manifest_sources.append(entry)

    stats = {
        "split": "train",
        "sessions": cum_sessions,
        "tokens": cum_tokens,
        "bytes": total_text_bytes,
        "repos": len(union_repos),
        "resolved": total_resolved,
        "sources": canonical_order,
    }
    manifest = {
        "schema_version": 1,
        "order": canonical_order,
        "sessions": cum_sessions,
        "bytes": total_text_bytes,
        "jsonl_bytes": total_jsonl_bytes,
        "gz_bytes": combined_gz_bytes,
        "gz_sha256": combined_gz_sha.hexdigest(),
        "tokens": cum_tokens,
        "repos": len(union_repos),
        "resolved": total_resolved,
        "tokenized": bool(tokenize),
        "seconds": round(time.time() - t0, 1),
        "sources": manifest_sources,
    }

    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as sf:
        json.dump(stats, sf, indent=2)
        sf.write("\n")
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
        mf.write("\n")

    print(
        f"Built mix ({len(canonical_order)} sources): sessions={cum_sessions:,} "
        f"bytes={total_text_bytes:,} tokens={cum_tokens} ({manifest['seconds']}s)",
        flush=True,
    )
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train-dir", default=None, help="Built Flash `train` split directory")
    ap.add_argument("--extra-dir", default=None, help="Root directory containing built extra sources (`a`, `b1`..`d2`)")
    ap.add_argument("--out", required=True, help="Output directory for the combined training split")
    ap.add_argument("--sources", default="all", help="Comma-separated source names or aliases (default: all)")
    ap.add_argument("--tokenize", default=False, action=argparse.BooleanOptionalAction, help="Also write tokens.bin and offsets.npy")
    ap.add_argument("--tokenizer", default=None, help="Path to tokenizer.json (required with --tokenize)")
    ap.add_argument("--recompute-tokens", action="store_true", help="Re-tokenize even if a source already has tokens.bin")
    ap.add_argument("--workers", type=int, default=8, help="Worker processes for scanning and tokenization")
    a = ap.parse_args()

    try:
        build_mix(
            out_dir=a.out,
            train_dir=a.train_dir,
            extra_dir=a.extra_dir,
            sources=a.sources,
            tokenize=a.tokenize,
            tokenizer_path=a.tokenizer,
            recompute_tokens=a.recompute_tokens,
            workers=a.workers,
        )
    except ValueError as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
