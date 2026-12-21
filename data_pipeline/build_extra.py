#!/usr/bin/env python3
"""Build decontaminated extra training sources (`a`, `b1`..`b5`, `c1`..`c12`, `d1`, `d2`).

Each extra source is normalized to the SWE-PreTrain chat template (`data/build_splits.py:render`) and filtered
against all three evaluation splits (`dev/dev`, `final/dev`, `final/heldout`) in the exact order used for the
21-source training mix:

  - Source `a` (`pro_extra_a`):
      Input: `<final-dir>/train/{traces,sessions}.jsonl.gz` (built by `convert.py --source both` + `build_splits_fast.py --preset final`).
      1. Drop trajectories whose `repo_key` or `instance_id` appears in any of the three evaluation splits.
      2. Index 64-char tool-call argument strings (64-bit blake2b) and 128-UTF-8-byte windows (stride 64, verified
         by both 64-bit polynomial rolling hash and 64-bit blake2b) of evaluation assistant text and tool arguments.
         Scan every 128-byte window (stride 1) of candidate trace fields; drop any trajectory with an exact >=64-char
         eval argument match, any 128-byte eval argument window match, or an eval assistant-text window match that
         appears in fewer than 5 candidate repositories.
      3. Strip trajectory metadata to `{id: "x/" + sha1(old_id)[:16], repo_key, language, resolved, text}` and
         apply post-inspection upstream-overlap removals (`data/upstream_overlap_drops.json`).

  - Sources `b1`..`b5` (`openhands_extra_b`, OpenHands non-Flash models from `nvidia/Open-SWE-Traces`):
      1. Drop trajectories matching any evaluation `repo_key`, `instance_id`, or bare repository name.
      2. Normalize messages (`convert.py:norm_messages`), drop malformed think/DSML/control trajectories, and render.
      3. Index 128-code-point windows (stride 1) of evaluation assistant `content`/`thinking` and >=64-char eval tool
         argument leaves. Scan candidate rendered text at 64-code-point stride across `b1`..`b5`; keep a trajectory
         iff every matched window hash and argument hash occurs in >= 5 distinct candidate repositories across `b1`..`b5`.
      4. Normalize unknown resolution flags (`resolved == -1 -> null`), strip metadata, and apply post-inspection
         upstream-overlap removals.

  - Sources `c1`..`c12` (`other_harness_extra_c`, Claude-Code / mini-swe-agent / OpenCode / SWE-agent from
    `nvidia/Open-SWE-Traces`) and `d1`..`d2` (`nemotron_extra_d`, `nvidia/Nemotron-SFT-Agentic-v4`):
      1. Normalize messages, drop malformed turns, append harness tool definitions (`### Tools ... <tools>...</tools>`)
         to the system prompt, and drop if chat control tokens appear in the resulting system prompt.
      2. Drop trajectories matching any evaluation `repo_key`, lowercased `instance_id`, or another owner's fork/rename
         of an evaluation repository (`repo_key` ending in `_<eval_repo_name>`).
      3. Index >=64-char eval tool argument leaves and 128-code-point windows (stride 64, double 64-bit rolling hash)
         of stripped evaluation assistant `thinking`/`content`. Exempt boilerplate hashes that already appear in the
         public Flash `train` split (`<dev-dir>/train/traces.jsonl.gz`), then drop any candidate with a non-exempt
         argument or stride-1 window match on rendered `text`.
      4. Strip metadata and apply post-inspection upstream-overlap removals.

Usage:
    python data/build_extra.py \
        --sources all \
        --raw-dir ./raw_data \
        --dev-dir ./swe_pretrain_data \
        --final-dir ./final_data \
        --out-dir ./extra_sources \
        --work-dir ./work_extra \
        --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json \
        --workers 32
"""
import argparse
from collections import Counter
import glob
import gzip
import hashlib
import json
from multiprocessing import Pool
import os
import sys
import time
import zlib

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

np.seterr(over="ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from build_splits import BOS, CONTROL, EOS, malformed, render  # noqa: E402
from build_splits_fast import iter_gz_lines  # noqa: E402
from convert import norm_messages  # noqa: E402
from download_mix import SOURCES_JSON, load_mix_spec, resolve_source_names  # noqa: E402

DROPS_JSON = os.path.join(HERE, "upstream_overlap_drops.json")
W_LEN = 128
EVAL_STRIDE = 64
MIN_ARG_CHARS = 64
MIN_BOILERPLATE_REPOS = 5
NEMOTRON_CHUNK_BYTES = 256 << 20

# Bloom filter size: 2^23 bits = 1 MiB (fits in per-core L2 cache, zero false negatives)
BLOOM_BITS_LOG2 = 23
BLOOM_MIX = np.uint64(0xBF58476D1CE4E5B9)

# Rolling hash constants matching the three upstream builders
A_BASE = 0x9E3779B97F4A7C15
A_INV = pow(A_BASE, -1, 1 << 64)

B_BASE = 0x9E3779B97F4A7C15 | 1
B_INV = pow(B_BASE, -1, 1 << 64)
B_K1 = np.uint64(0xBF58476D1CE4E5B9)

CD_B1 = 0x9E3779B97F4A7C15
CD_B2 = 0xC2B2AE3D27D4EB4F


def _gzip1(data: bytes) -> bytes:
    if not data:
        return b""
    c = zlib.compressobj(1, zlib.DEFLATED, zlib.MAX_WBITS | 16)
    return c.compress(data) + c.flush()


def _empty_gzip1() -> bytes:
    c = zlib.compressobj(1, zlib.DEFLATED, zlib.MAX_WBITS | 16)
    return c.flush()


def blake8_bytes(b: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little")


def blake8_str(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def load_overlap_drops(path=DROPS_JSON):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {k: set(v) for k, v in data.get("drops", {}).items()}


def eval_split_dirs(dev_dir, final_dir):
    out = [
        ("dev/dev", os.path.join(dev_dir, "dev")),
        ("final/heldout", os.path.join(final_dir, "heldout")),
        ("final/dev", os.path.join(final_dir, "dev")),
    ]
    for label, p in out:
        for fn in ("traces.jsonl.gz", "sessions.jsonl.gz"):
            fp = os.path.join(p, fn)
            if not os.path.isfile(fp):
                raise FileNotFoundError(f"Missing evaluation file for {label}: {fp}")
    return out


def _build_bloom(sorted_u64: np.ndarray) -> np.ndarray:
    bloom = np.zeros(1 << (BLOOM_BITS_LOG2 - 3), dtype=np.uint8)
    if len(sorted_u64) == 0:
        return bloom
    h = (sorted_u64 * BLOOM_MIX) >> np.uint64(64 - BLOOM_BITS_LOG2)
    byte_idx = (h >> np.uint64(3)).astype(np.intp)
    bit_mask = (np.uint8(1) << (h & np.uint64(7)).astype(np.uint8))
    np.bitwise_or.at(bloom, byte_idx, bit_mask)
    return bloom


def _bloom_candidates(bloom: np.ndarray, vals: np.ndarray) -> np.ndarray:
    if len(vals) == 0:
        return np.empty(0, dtype=np.intp)
    h = (vals * BLOOM_MIX) >> np.uint64(64 - BLOOM_BITS_LOG2)
    byte_idx = (h >> np.uint64(3)).astype(np.intp)
    bit_mask = (np.uint8(1) << (h & np.uint64(7)).astype(np.uint8))
    return np.nonzero(bloom[byte_idx] & bit_mask)[0]


def json_str_leaves(obj, min_len=0):
    out = []
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            if len(cur) >= min_len:
                out.append(cur)
        elif isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return out


def parse_arg_leaves(raw_args, min_len=MIN_ARG_CHARS):
    if raw_args is None:
        return []
    val = raw_args
    if isinstance(raw_args, str):
        try:
            val = json.loads(raw_args)
        except Exception:
            val = raw_args
    return json_str_leaves(val, min_len=min_len)


def repo_key_from(repo, iid):
    if repo:
        return repo.replace("/", "_").lower()
    if iid:
        return iid.rsplit("_pr", 1)[0].lower()
    return None


def find_open_swe_root(raw_dir, open_swe_dir=None):
    for cand in ([open_swe_dir] if open_swe_dir else [os.path.join(raw_dir, "open_swe_traces"), raw_dir]):
        if cand and os.path.isdir(os.path.join(cand, "data")):
            return cand
    raise FileNotFoundError(f"Could not find Open-SWE-Traces `data/` directory under {open_swe_dir or raw_dir}")


def find_nemotron_root(raw_dir, nemotron_dir=None):
    for cand in ([nemotron_dir] if nemotron_dir else [os.path.join(raw_dir, "nemotron_sft_agentic_v4"), raw_dir]):
        if cand and (
            os.path.isfile(os.path.join(cand, "data", "tool_calling.jsonl"))
            or os.path.isfile(os.path.join(cand, "data", "knowledge_agent.jsonl"))
        ):
            return cand
    raise FileNotFoundError(f"Could not find Nemotron-SFT-Agentic-v4 `data/*.jsonl` under {nemotron_dir or raw_dir}")


# ======================================================================================
# Source `a`: UTF-8 byte rolling windows on structured `final/train` records
# ======================================================================================

_A_PW = np.ones(1, dtype=np.uint64)
_A_IPW = np.ones(1, dtype=np.uint64)


def _a_grow(n):
    global _A_PW, _A_IPW
    if len(_A_PW) >= n:
        return
    m = max(n, 2 * len(_A_PW), 1 << 20)
    a = np.full(m, A_BASE, dtype=np.uint64)
    a[0] = 1
    _A_PW = np.cumprod(a, dtype=np.uint64)
    b = np.full(m, A_INV, dtype=np.uint64)
    b[0] = 1
    _A_IPW = np.cumprod(b, dtype=np.uint64)


def a_win_hashes_bytes(b: bytes) -> np.ndarray:
    n = len(b)
    if n < W_LEN:
        return np.empty(0, dtype=np.uint64)
    _a_grow(n + 1)
    s = np.frombuffer(b, dtype=np.uint8).astype(np.uint64)
    p = np.zeros(n + 1, dtype=np.uint64)
    np.cumsum(s * _A_PW[:n], dtype=np.uint64, out=p[1:])
    return (p[W_LEN:] - p[:-W_LEN]) * _A_IPW[: n - W_LEN + 1]


def _a_parts_of(r):
    c = {"asst_content": [], "asst_thinking": [], "arg": [], "user": [], "tool": [], "system": []}
    if r.get("system"):
        c["system"].append(r["system"])
    for m in r["messages"]:
        role = m.get("role")
        if role == "assistant":
            if m.get("content"):
                c["asst_content"].append(m["content"])
            if m.get("thinking"):
                c["asst_thinking"].append(m["thinking"])
            for tc in m.get("tool_calls") or []:
                # Preserve exact walk order of nested dicts/lists
                a = tc.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except Exception:
                        c["arg"].extend([a] if a else [])
                        continue
                c["arg"].extend(s for s in _a_leaves_ordered(a) if s)
        elif role == "tool":
            if m.get("content"):
                c["tool"].append(m["content"])
        else:
            if m.get("content"):
                c["user"].append(m["content"])
    return c


def _a_leaves_ordered(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _a_leaves_ordered(v)
    elif isinstance(o, list):
        for v in o:
            yield from _a_leaves_ordered(v)


def build_eval_index_a(dev_dir, final_dir, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    npz_path = os.path.join(cache_dir, "eval_index_a.npz")
    ids_path = os.path.join(cache_dir, "eval_ids_a.json")
    if os.path.isfile(npz_path) and os.path.isfile(ids_path):
        return npz_path, ids_path

    repos, insts = set(), set()
    roll_parts, blk_parts, cat_parts = [], [], []
    argx = set()
    for _, sp_dir in eval_split_dirs(dev_dir, final_dir):
        for ln in iter_gz_lines(os.path.join(sp_dir, "traces.jsonl.gz")):
            r = json.loads(ln)
            repos.add(r["repo_key"])
            insts.add(r["instance_id"])
            c = _a_parts_of(r)
            for k, flag in (("asst_content", 1), ("asst_thinking", 1), ("arg", 2)):
                for s in c[k]:
                    b = s.encode("utf-8")
                    if flag == 2 and len(s) >= MIN_ARG_CHARS:
                        argx.add(blake8_bytes(b))
                    h = a_win_hashes_bytes(b)[::EVAL_STRIDE]
                    if len(h):
                        starts = range(0, len(b) - W_LEN + 1, EVAL_STRIDE)
                        roll_parts.append(h)
                        blk_parts.append(
                            np.fromiter((blake8_bytes(b[i:i + W_LEN]) for i in starts), dtype=np.uint64, count=len(h))
                        )
                        cat_parts.append(np.full(len(h), flag, dtype=np.uint8))

    if roll_parts:
        roll = np.concatenate(roll_parts)
        blk = np.concatenate(blk_parts)
        cat = np.concatenate(cat_parts)
        order = np.lexsort((blk, roll))
        roll, blk, cat = roll[order], blk[order], cat[order]
        new = np.ones(len(roll), dtype=bool)
        new[1:] = (roll[1:] != roll[:-1]) | (blk[1:] != blk[:-1])
        gid = np.cumsum(new) - 1
        flags = np.zeros(int(gid[-1]) + 1, dtype=np.uint8)
        np.bitwise_or.at(flags, gid, cat)
        u_roll = roll[new]
        u_blk = blk[new]
    else:
        u_roll = np.empty(0, dtype=np.uint64)
        u_blk = np.empty(0, dtype=np.uint64)
        flags = np.empty(0, dtype=np.uint8)

    ax = np.array(sorted(argx), dtype=np.uint64)
    np.savez(npz_path, roll=u_roll, blk=u_blk, flags=flags, argx=ax)
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump({"repos": sorted(repos), "instances": sorted(insts)}, f)
    return npz_path, ids_path


_A_G = {}


def _init_a_scan(npz_path, ids_path):
    z = np.load(npz_path)
    _A_G["roll"] = z["roll"]
    _A_G["blk"] = z["blk"]
    _A_G["flags"] = z["flags"]
    _A_G["bloom"] = _build_bloom(_A_G["roll"])
    _A_G["argx"] = set(int(x) for x in z["argx"].tolist())
    with open(ids_path, encoding="utf-8") as f:
        ids = json.load(f)
    _A_G["repos"] = set(ids["repos"])
    _A_G["insts"] = set(ids["insts"] if "insts" in ids else ids["instances"])


def _a_scan_chunk(chunk):
    roll = _A_G["roll"]
    blk = _A_G["blk"]
    flags = _A_G["flags"]
    bloom = _A_G["bloom"]
    argx_set = _A_G["argx"]
    erepos = _A_G["repos"]
    einsts = _A_G["insts"]
    n_roll = len(roll)
    out = []

    for idx, raw in chunk:
        r = json.loads(raw)
        rk = r["repo_key"]
        iid = r["instance_id"]
        if rk in erepos or iid in einsts:
            out.append((idx, r["id"], rk, True, False, ()))
            continue
        c = _a_parts_of(r)
        has_argx = any(len(s) >= MIN_ARG_CHARS and blake8_bytes(s.encode("utf-8")) in argx_set for s in c["arg"])
        matched_g = set()
        if n_roll:
            for strs in c.values():
                if not strs:
                    continue
                b = b"\x00".join(s.encode("utf-8") for s in strs)
                h = a_win_hashes_bytes(b)
                if not len(h):
                    continue
                cand0 = _bloom_candidates(bloom, h)
                if not len(cand0):
                    continue
                sub_h = h[cand0]
                pos = np.searchsorted(roll, sub_h)
                pos[pos >= n_roll] = n_roll - 1
                hit_mask = roll[pos] == sub_h
                if not np.any(hit_mask):
                    continue
                for p, j0 in zip(cand0[hit_mask].tolist(), pos[hit_mask].tolist()):
                    bb = blake8_bytes(b[p:p + W_LEN])
                    j = int(j0)
                    hval = h[p]
                    while j < n_roll and roll[j] == hval:
                        if int(blk[j]) == bb:
                            matched_g.add(j)
                            break
                        j += 1
        has_arg_win = any(int(flags[g]) & 2 for g in matched_g)
        out.append((idx, r["id"], rk, False, has_argx or has_arg_win, tuple(sorted(matched_g))))
    return out


def _chunked_enum(iterable, size=48):
    buf = []
    for item in iterable:
        buf.append(item)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def build_source_a(dev_dir, final_dir, out_dir, work_dir, drops, tokenizer_path=None, workers=8, limit=None):
    t0 = time.time()
    cache_dir = os.path.join(work_dir, "cache")
    npz_path, ids_path = build_eval_index_a(dev_dir, final_dir, cache_dir)
    traces_path = os.path.join(final_dir, "train", "traces.jsonl.gz")
    sessions_path = os.path.join(final_dir, "train", "sessions.jsonl.gz")
    offsets_path = os.path.join(final_dir, "train", "offsets.npy")
    if not os.path.isfile(traces_path) or not os.path.isfile(sessions_path):
        raise FileNotFoundError(f"Missing final/train files under {final_dir}")

    scan_rows = []
    with Pool(max(1, workers), initializer=_init_a_scan, initargs=(npz_path, ids_path)) as pool:
        it = _chunked_enum(enumerate(iter_gz_lines(traces_path, limit=limit)), size=48)
        for batch in pool.imap(_a_scan_chunk, it):
            scan_rows.extend(batch)

    hrepos = {}
    for idx, oid, rk, excluded, _, gs in scan_rows:
        if excluded:
            continue
        for g in gs:
            hrepos.setdefault(g, set()).add(rk)
    nrep = {g: len(s) for g, s in hrepos.items()}

    drop_ids = drops.get("a", set())
    keep_map = {}
    st = Counter()
    st["input"] = len(scan_rows)
    for idx, oid, rk, excluded, hard_drop, gs in scan_rows:
        if excluded:
            st["dropped_eval_repo_or_instance"] += 1
            continue
        if hard_drop or any(nrep[g] < MIN_BOILERPLATE_REPOS for g in gs):
            st["dropped_long_string"] += 1
            continue
        nid = "x/" + hashlib.sha1(oid.encode("utf-8")).hexdigest()[:16]
        if nid in drop_ids:
            st["dropped_upstream_overlap"] += 1
            continue
        keep_map[idx] = (oid, nid)

    src_offsets = np.load(offsets_path) if os.path.isfile(offsets_path) else None
    tok = None
    if tokenizer_path and src_offsets is None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tokenizer_path)

    dst_dir = os.path.join(out_dir, "a")
    os.makedirs(dst_dir, exist_ok=True)
    tmp_gz = os.path.join(dst_dir, "sessions.jsonl.gz.tmp")
    total_bytes = 0
    total_tokens = 0 if (src_offsets is not None or tok is not None) else None
    total_resolved = 0
    repos = set()
    kept_n = 0

    buf_lines = []
    with open(tmp_gz, "wb") as fo:
        for idx, raw in enumerate(iter_gz_lines(sessions_path, limit=limit)):
            if idx not in keep_map:
                continue
            oid, nid = keep_map[idx]
            r = json.loads(raw)
            if r["id"] != oid:
                raise RuntimeError(f"Row {idx} id mismatch between traces and sessions: {r['id']} vs {oid}")
            text = r["text"]
            rec = {
                "id": nid,
                "repo_key": r["repo_key"],
                "language": r["language"],
                "resolved": r["resolved"],
                "text": text,
            }
            buf_lines.append((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
            if len(buf_lines) >= 64:
                fo.write(_gzip1(b"".join(buf_lines)))
                buf_lines.clear()
            kept_n += 1
            total_bytes += len(text.encode("utf-8"))
            repos.add(r["repo_key"])
            total_resolved += int(r["resolved"] == 1)
            if src_offsets is not None and idx < len(src_offsets):
                total_tokens += int(src_offsets[idx, 1] - src_offsets[idx, 0])
            elif tok is not None:
                ids = tok.encode(text, add_special_tokens=False).ids
                total_tokens += len(ids) + 1 + (0 if ids and ids[0] == BOS else 1)
        if buf_lines:
            fo.write(_gzip1(b"".join(buf_lines)))
        if kept_n == 0:
            fo.write(_empty_gzip1())

    out_gz = os.path.join(dst_dir, "sessions.jsonl.gz")
    os.replace(tmp_gz, out_gz)
    stats = {
        "source": "a",
        "sessions": kept_n,
        "bytes": total_bytes,
        "repos": len(repos),
        "tokens": total_tokens,
        "resolved": total_resolved,
        "filters": dict(st),
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(dst_dir, "stats.json"), "w", encoding="utf-8") as sf:
        json.dump(stats, sf, indent=1)
    print(f"[a] kept={kept_n} bytes={total_bytes} repos={len(repos)} ({stats['seconds']}s)", flush=True)
    return stats


# ======================================================================================
# Sources `b1`..`b5`: OpenHands non-Flash subsets from `nvidia/Open-SWE-Traces`
# ======================================================================================

B_MODEL_DIRS = {
    "b1": "qwen38_flash_next",
    "b2": "qwen35_122b",
    "b3": "minimax_m25",
    "b4": "qwen38_27b",
    "b5": "qwen36_27b",
}
B_DIR_TO_SRC = {v: k for k, v in B_MODEL_DIRS.items()}

_B_POW = None
_B_INV = None


def _b_pows(n):
    global _B_POW, _B_INV
    if _B_POW is None or len(_B_POW) < n:
        m = max(n, 1 << 22)
        p = np.cumprod(np.full(m, B_BASE, dtype=np.uint64))
        _B_POW = np.concatenate([np.array([1], dtype=np.uint64), p[:-1]])
        iv = np.cumprod(np.full(m, B_INV, dtype=np.uint64))
        _B_INV = np.concatenate([np.array([1], dtype=np.uint64), iv[:-1]])
    return _B_POW, _B_INV


def b_win_hashes_cp(s: str, stride: int) -> np.ndarray:
    cp = np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)
    n = len(cp)
    if n < W_LEN:
        return np.empty(0, dtype=np.uint64)
    pw, inv = _b_pows(n)
    x = (cp + np.uint64(1)) * B_K1
    pref = np.concatenate([np.array([0], dtype=np.uint64), np.cumsum(x * inv[:n], dtype=np.uint64)])
    st = np.arange(0, n - W_LEN + 1, stride)
    return (pref[st + W_LEN] - pref[st]) * pw[st + W_LEN - 1]


def build_eval_index_b(dev_dir, final_dir, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    win_p = os.path.join(cache_dir, "eval_win_b.npy")
    arg_p = os.path.join(cache_dir, "eval_arg_b.npy")
    keys_p = os.path.join(cache_dir, "eval_keys_b.json")
    if os.path.isfile(win_p) and os.path.isfile(arg_p) and os.path.isfile(keys_p):
        return win_p, arg_p, keys_p

    keys, iids, names, wins, args = set(), set(), set(), [], set()
    for _, sp_dir in eval_split_dirs(dev_dir, final_dir):
        for ln in iter_gz_lines(os.path.join(sp_dir, "traces.jsonl.gz")):
            r = json.loads(ln)
            keys.add(r["repo_key"])
            iids.add(r["instance_id"])
            if r.get("repo"):
                names.add(r["repo"].split("/")[-1].lower())
            for m in r["messages"]:
                if m["role"] != "assistant":
                    continue
                for t in (m.get("content"), m.get("thinking")):
                    if t:
                        h = b_win_hashes_cp(t, 1)
                        if len(h):
                            wins.append(h)
                for c in m.get("tool_calls") or []:
                    for s in parse_arg_leaves(c.get("arguments") or "", min_len=MIN_ARG_CHARS):
                        args.add(blake8_str(s))

    u_wins = np.unique(np.concatenate(wins)) if wins else np.empty(0, dtype=np.uint64)
    np.save(win_p, u_wins)
    np.save(arg_p, np.array(sorted(args), dtype=np.uint64))
    with open(keys_p, "w", encoding="utf-8") as f:
        json.dump({"repo_key": sorted(keys), "instance_id": sorted(iids), "repo_name": sorted(names)}, f)
    return win_p, arg_p, keys_p


_B_G = {}


def _init_b_worker(win_p, arg_p, keys_p, tok_path):
    _B_G["win"] = np.load(win_p)
    _B_G["arg"] = set(int(x) for x in np.load(arg_p).tolist())
    with open(keys_p, encoding="utf-8") as f:
        k = json.load(f)
    _B_G["keys"] = set(k["repo_key"])
    _B_G["iids"] = set(k["instance_id"])
    _B_G["names"] = set(k["repo_name"])
    if tok_path:
        from tokenizers import Tokenizer
        _B_G["tok"] = Tokenizer.from_file(tok_path)
    else:
        _B_G["tok"] = None


def _b_convert_file(job):
    path, raw_oh_root, parts_root, limit = job
    import pyarrow.parquet as pq

    rel = os.path.relpath(path, raw_oh_root)
    mdir = rel.split(os.sep)[0]
    src = B_DIR_TO_SRC[mdir]
    tag = rel.replace(os.sep, "__").replace(".parquet", "")
    pdir = os.path.join(parts_root, src)
    os.makedirs(pdir, exist_ok=True)
    done_p = os.path.join(pdir, f"{tag}.json")
    all_p = os.path.join(pdir, f"{tag}.all.gz")
    side_p = os.path.join(pdir, f"{tag}.side.json.gz")
    if not limit and os.path.isfile(done_p) and os.path.isfile(all_p) and os.path.isfile(side_p):
        with open(done_p, encoding="utf-8") as f:
            return json.load(f)

    ewin = _B_G["win"]
    earg = _B_G["arg"]
    ekeys = _B_G["keys"]
    eiids = _B_G["iids"]
    enames = _B_G["names"]
    tok = _B_G["tok"]

    st = Counter()
    lines = []
    side = []
    rows = 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=256):
        for r in b.to_pylist():
            rows += 1
            st["rows"] += 1
            rk = repo_key_from(r["repo"], r["instance_id"])
            nm = (r["repo"] or rk).split("/")[-1].lower()
            if rk in ekeys:
                st["drop_eval_repo"] += 1
                continue
            if r["instance_id"] in eiids:
                st["drop_eval_instance"] += 1
                continue
            if nm in enames:
                st["drop_eval_repo_name"] += 1
                continue
            msgs = r["messages"] if isinstance(r["messages"], list) else json.loads(r["messages"])
            system, ms = norm_messages(msgs)
            rec = {"system": system, "messages": ms}
            why = malformed(rec)
            if why:
                st["drop_malformed_" + why] += 1
                continue
            text = render(rec)
            hw = b_win_hashes_cp(text, EVAL_STRIDE)
            if len(hw) and len(ewin):
                pos = np.minimum(np.searchsorted(ewin, hw), len(ewin) - 1)
                mw = sorted({int(x) for x in hw[ewin[pos] == hw].tolist()})
            else:
                mw = []
            ha = sorted({
                h
                for m in ms
                for c in m.get("tool_calls") or []
                for h in (blake8_str(s) for s in parse_arg_leaves(c.get("arguments") or "", min_len=MIN_ARG_CHARS))
                if h in earg
            })
            nid = "x/" + hashlib.sha1(f"{mdir}/{r['trajectory_id']}".encode("utf-8")).hexdigest()[:16]
            raw_res = int(r["resolved"])
            resolved = None if raw_res == -1 else raw_res
            out = {
                "id": nid,
                "repo_key": rk,
                "language": r["language"],
                "resolved": resolved,
                "text": text,
            }
            lines.append((json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8"))
            if tok is not None:
                ntok = len(tok.encode(text, add_special_tokens=False).ids)
                ntok = ntok + 1 if text.startswith("<|begin_of_text|>") else ntok + 2
            else:
                ntok = None
            st["candidates"] += 1
            side.append([nid, rk, resolved, ntok, len(text.encode("utf-8")), mw, ha])
            if limit and rows >= limit:
                break
        if limit and rows >= limit:
            break

    with open(all_p + ".tmp", "wb") as fo:
        fo.write(_gzip1(b"".join(lines)) if lines else _empty_gzip1())
    os.replace(all_p + ".tmp", all_p)
    with gzip.open(side_p + ".tmp", "wt", encoding="utf-8") as fo:
        json.dump(side, fo)
    os.replace(side_p + ".tmp", side_p)

    res = {"file": rel, "source": src, "tag": tag, "stats": dict(st)}
    if not limit:
        with open(done_p + ".tmp", "w", encoding="utf-8") as fo:
            json.dump(res, fo)
        os.replace(done_p + ".tmp", done_p)
    return res


def _b_filter_part(job):
    src, tag, parts_root, boiler_w, boiler_a, drop_ids = job
    pdir = os.path.join(parts_root, src)
    with gzip.open(os.path.join(pdir, f"{tag}.side.json.gz"), "rt", encoding="utf-8") as f:
        side = json.load(f)

    keep_lines = []
    st = Counter()
    repos = set()
    has_tok = True
    tok_sum = 0
    with gzip.open(os.path.join(pdir, f"{tag}.all.gz"), "rb") as f:
        for line, (nid, rk, resolved, ntok, nbytes, mw, ma) in zip(f, side):
            bad_w = any(h not in boiler_w for h in mw)
            bad_a = any(h not in boiler_a for h in ma)
            if bad_w or bad_a:
                st["drop_hash"] += 1
                continue
            if nid in drop_ids:
                st["drop_upstream_overlap"] += 1
                continue
            st["kept"] += 1
            st["bytes"] += nbytes
            if resolved == 1:
                st["resolved"] += 1
            elif resolved is None:
                st["resolved_unknown"] += 1
            if ntok is None:
                has_tok = False
            else:
                tok_sum += ntok
            repos.add(rk)
            keep_lines.append(line)

    gz_bytes = _gzip1(b"".join(keep_lines)) if keep_lines else b""
    return src, tag, gz_bytes, dict(st), tok_sum if has_tok else None, sorted(repos)


def build_sources_b(selected_b, raw_dir, dev_dir, final_dir, out_dir, work_dir, drops,
                    open_swe_dir=None, tokenizer_path=None, workers=8, limit=None):
    t0 = time.time()
    os_root = find_open_swe_root(raw_dir, open_swe_dir=open_swe_dir)
    raw_oh_root = os.path.join(os_root, "data", "openhands")
    cache_dir = os.path.join(work_dir, "cache")
    parts_root = os.path.join(work_dir, "parts_b")
    win_p, arg_p, keys_p = build_eval_index_b(dev_dir, final_dir, cache_dir)

    # Discover all available b1..b5 shards so cross-subset boilerplate repo counts match the 5-subset build
    ordered_parts_by_src = {}
    all_files = []
    for src, mdir in B_MODEL_DIRS.items():
        mdir_p = os.path.join(raw_oh_root, mdir)
        if not os.path.isdir(mdir_p):
            if src in selected_b:
                raise FileNotFoundError(f"Missing OpenHands directory for {src}: {mdir_p}")
            continue
        files = sorted(glob.glob(os.path.join(mdir_p, "**", "*.parquet"), recursive=True))
        if not files and src in selected_b:
            raise FileNotFoundError(f"No parquet shards for {src} under {mdir_p}")
        ordered_parts_by_src[src] = [
            os.path.relpath(f, raw_oh_root).replace(os.sep, "__").replace(".parquet", "") for f in files
        ]
        all_files.extend(files)

    jobs = sorted(all_files, key=lambda p: -os.path.getsize(p))
    conv_stats = {}
    with Pool(max(1, workers), initializer=_init_b_worker, initargs=(win_p, arg_p, keys_p, tokenizer_path)) as pool:
        for res in pool.imap_unordered(_b_convert_file, [(f, raw_oh_root, parts_root, limit) for f in jobs]):
            conv_stats[(res["source"], res["tag"])] = res["stats"]

    win_repos, arg_repos = {}, {}
    for src, tags in ordered_parts_by_src.items():
        for tag in tags:
            with gzip.open(os.path.join(parts_root, src, f"{tag}.side.json.gz"), "rt", encoding="utf-8") as f:
                side = json.load(f)
            for _, rk, _, _, _, mw, ma in side:
                for h in mw:
                    win_repos.setdefault(h, set()).add(rk)
                for h in ma:
                    arg_repos.setdefault(h, set()).add(rk)

    boiler_w = {h for h, s in win_repos.items() if len(s) >= MIN_BOILERPLATE_REPOS}
    boiler_a = {h for h, s in arg_repos.items() if len(s) >= MIN_BOILERPLATE_REPOS}

    filter_jobs = [
        (src, tag, parts_root, boiler_w, boiler_a, drops.get(src, set()))
        for src in selected_b
        for tag in ordered_parts_by_src[src]
    ]
    part_results = {}
    with Pool(max(1, workers)) as pool:
        for src, tag, gz_bytes, st, tok_sum, repos in pool.imap_unordered(_b_filter_part, filter_jobs):
            part_results[(src, tag)] = (gz_bytes, st, tok_sum, repos)

    results = {}
    for src in selected_b:
        dst_dir = os.path.join(out_dir, src)
        os.makedirs(dst_dir, exist_ok=True)
        tmp_gz = os.path.join(dst_dir, "sessions.jsonl.gz.tmp")
        agg = Counter()
        c_agg = Counter()
        repos = set()
        tok_total = 0
        tok_known = True
        wrote_any = False
        with open(tmp_gz, "wb") as fo:
            for tag in ordered_parts_by_src[src]:
                gz_bytes, st, tok_sum, rlist = part_results[(src, tag)]
                if gz_bytes:
                    fo.write(gz_bytes)
                    wrote_any = True
                agg.update(st)
                c_agg.update(conv_stats[(src, tag)])
                repos.update(rlist)
                if tok_sum is None:
                    tok_known = False
                else:
                    tok_total += tok_sum
            if not wrote_any:
                fo.write(_empty_gzip1())
        os.replace(tmp_gz, os.path.join(dst_dir, "sessions.jsonl.gz"))
        stats = {
            "subset": src,
            "sessions": agg["kept"],
            "resolved": agg["resolved"],
            "resolved_unknown": agg["resolved_unknown"],
            "tokens": tok_total if (tok_known and tokenizer_path) else None,
            "bytes": agg["bytes"],
            "repos": len(repos),
            "filters": {**dict(c_agg), **dict(agg)},
            "seconds": round(time.time() - t0, 1),
        }
        with open(os.path.join(dst_dir, "stats.json"), "w", encoding="utf-8") as sf:
            json.dump(stats, sf, indent=1)
        print(f"[{src}] kept={stats['sessions']} bytes={stats['bytes']} repos={stats['repos']}", flush=True)
        results[src] = stats
    return results


# ======================================================================================
# Sources `c1`..`c12` and `d1`..`d2`: non-OpenHands harnesses & Nemotron-SFT-Agentic-v4
# ======================================================================================

C_SUBDIRS = {
    "c1": "claudecode/qwen38_27b",
    "c2": "claudecode/qwen38_flash_next",
    "c3": "minisweagent/qwen36_27b",
    "c4": "minisweagent/qwen38_27b",
    "c5": "minisweagent/qwen38_flash_next",
    "c6": "opencode/qwen38_27b",
    "c7": "opencode/qwen38_flash_next",
    "c8": "sweagent/minimax_m25",
    "c9": "sweagent/qwen35_122b",
    "c10": "sweagent/qwen36_27b",
    "c11": "sweagent/qwen38_27b",
    "c12": "sweagent/qwen38_flash_next",
}
D_KEYS = {
    "d1": "tool_calling",
    "d2": "knowledge_agent",
}

_CD_POW = {}


def _cd_powers(base, n):
    cur = _CD_POW.get(base)
    if cur is None or len(cur[0]) < n:
        m = max(n, 1 << 22)
        if cur is not None:
            m = max(m, 2 * len(cur[0]))
        pw = np.empty(m, dtype=np.uint64)
        pw[0] = 1
        pw[1:] = np.uint64(base)
        pw = np.cumprod(pw, dtype=np.uint64)
        inv = pow(base, -1, 1 << 64)
        pi = np.empty(m, dtype=np.uint64)
        pi[0] = 1
        pi[1:] = np.uint64(inv)
        pi = np.cumprod(pi, dtype=np.uint64)
        cur = (pw, pi)
        _CD_POW[base] = cur
    return cur


def _cd_codepoints(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64) + np.uint64(1)


def _cd_prefix(s: np.ndarray, base: int) -> np.ndarray:
    pw, _ = _cd_powers(base, len(s) + 1)
    p = np.zeros(len(s) + 1, dtype=np.uint64)
    np.cumsum(s * pw[:len(s)], dtype=np.uint64, out=p[1:])
    return p


def _cd_windows_at(p: np.ndarray, base: int, idx: np.ndarray) -> np.ndarray:
    _, pi = _cd_powers(base, len(p))
    return (p[idx + W_LEN] - p[idx]) * pi[idx]


def _cd_all_windows(p: np.ndarray, base: int) -> np.ndarray:
    n = len(p) - 1 - W_LEN + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    _, pi = _cd_powers(base, len(p))
    return (p[W_LEN:W_LEN + n] - p[:n]) * pi[:n]


def tools_block(tools):
    return (
        "### Tools\n\nYou may call one or more functions to assist with the user query.\n"
        "You are provided with function signatures within <tools> </tools> tags:\n\n<tools>\n"
        + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        + "\n</tools>"
    )


def parse_tools(tl):
    if tl is None:
        return []
    if isinstance(tl, str):
        tl = json.loads(tl)
    return [json.loads(x) if isinstance(x, str) else x for x in tl]


def has_eval_repo_suffix(rk: str, eval_bare_names: set) -> bool:
    """True iff `rk` ends with `_<name>` for any bare repository name in `eval_bare_names`."""
    pos = rk.find("_")
    while pos != -1:
        if rk[pos + 1:] in eval_bare_names:
            return True
        pos = rk.find("_", pos + 1)
    return False


def build_eval_index_cd(dev_dir, final_dir, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    npz_p = os.path.join(cache_dir, "eval_index_cd.npz")
    keys_p = os.path.join(cache_dir, "eval_keys_cd.json")
    if os.path.isfile(npz_p) and os.path.isfile(keys_p):
        return npz_p, keys_p

    repos_h, iids_h, args_h = set(), set(), set()
    repo_keys, bare_names = set(), set()
    w1_parts, w2_parts = [], []

    for _, sp_dir in eval_split_dirs(dev_dir, final_dir):
        for ln in iter_gz_lines(os.path.join(sp_dir, "traces.jsonl.gz")):
            r = json.loads(ln)
            rk = (r["repo_key"] or "").lower()
            repo_keys.add(r["repo_key"])
            repos_h.add(blake8_str(rk))
            if r.get("repo") and "/" in r["repo"]:
                bare_names.add(r["repo"].split("/")[1].lower())
            if r.get("instance_id"):
                iids_h.add(blake8_str(r["instance_id"].lower()))
            for m in r["messages"]:
                if m["role"] != "assistant":
                    continue
                for c in m.get("tool_calls") or []:
                    for s in parse_arg_leaves(c.get("arguments"), min_len=MIN_ARG_CHARS):
                        args_h.add(blake8_str(s))
                for seg in (m.get("thinking"), m.get("content")):
                    seg = (seg or "").strip()
                    if len(seg) < W_LEN:
                        continue
                    s = _cd_codepoints(seg)
                    idx = np.arange(0, len(s) - W_LEN + 1, EVAL_STRIDE)
                    w1_parts.append(_cd_windows_at(_cd_prefix(s, CD_B1), CD_B1, idx))
                    w2_parts.append(_cd_windows_at(_cd_prefix(s, CD_B2), CD_B2, idx))

    if w1_parts:
        w1 = np.concatenate(w1_parts)
        w2 = np.concatenate(w2_parts)
        order = np.argsort(w1, kind="stable")
        w1, w2 = w1[order], w2[order]
    else:
        w1 = np.empty(0, dtype=np.uint64)
        w2 = np.empty(0, dtype=np.uint64)

    np.savez(
        npz_p,
        repos=np.array(sorted(repos_h), dtype=np.uint64),
        iids=np.array(sorted(iids_h), dtype=np.uint64),
        args=np.array(sorted(args_h), dtype=np.uint64),
        w1=w1,
        w2=w2,
    )
    with open(keys_p, "w", encoding="utf-8") as f:
        json.dump({"repo_keys": sorted(repo_keys), "bare_names": sorted(bare_names)}, f)
    return npz_p, keys_p


_CD_G = {}


def _cd_window_hit_hashes(text: str) -> set:
    e1 = _CD_G["w1"]
    if len(e1) == 0:
        return set()
    s = _cd_codepoints(text)
    if len(s) < W_LEN:
        return set()
    p1 = _cd_prefix(s, CD_B1)
    w1 = _cd_all_windows(p1, CD_B1)
    cand0 = _bloom_candidates(_CD_G["bloom"], w1)
    if len(cand0) == 0:
        return set()
    sub_w1 = w1[cand0]
    idx = np.searchsorted(e1, sub_w1)
    np.minimum(idx, len(e1) - 1, out=idx)
    mask = e1[idx] == sub_w1
    if not np.any(mask):
        return set()
    cand = cand0[mask]
    p2 = _cd_prefix(s, CD_B2)
    w2 = _cd_windows_at(p2, CD_B2, cand)
    e2 = _CD_G["w2"]
    out = set()
    for pos, h2 in zip(cand.tolist(), w2.tolist()):
        h1 = w1[pos]
        ih1 = int(h1)
        if ih1 in out:
            continue
        lo = int(np.searchsorted(e1, h1, "left"))
        hi = int(np.searchsorted(e1, h1, "right"))
        if h2 in e2[lo:hi]:
            out.add(ih1)
    return out


def _init_cd_boilerplate(npz_p):
    z = np.load(npz_p)
    _CD_G["w1"] = z["w1"]
    _CD_G["w2"] = z["w2"]
    _CD_G["bloom"] = _build_bloom(_CD_G["w1"])
    _CD_G["args_s"] = set(int(x) for x in z["args"].tolist())


def _cd_boilerplate_chunk(lines):
    ew, ea = set(), set()
    args_s = _CD_G["args_s"]
    for raw in lines:
        r = json.loads(raw)
        ew.update(_cd_window_hit_hashes(render(r)))
        for m in r["messages"]:
            for c in m.get("tool_calls") or []:
                for a in parse_arg_leaves(c.get("arguments"), min_len=MIN_ARG_CHARS):
                    x = blake8_str(a)
                    if x in args_s:
                        ea.add(x)
    return ew, ea


def build_train_exempt_cd(dev_dir, npz_p, cache_dir, workers=8):
    exempt_p = os.path.join(cache_dir, "train_exempt_cd.npz")
    if os.path.isfile(exempt_p):
        return exempt_p
    train_traces = os.path.join(dev_dir, "train", "traces.jsonl.gz")
    if not os.path.isfile(train_traces):
        raise FileNotFoundError(f"Missing Flash train traces for boilerplate exemption: {train_traces}")

    def _chunks():
        buf = []
        for ln in iter_gz_lines(train_traces):
            buf.append(ln)
            if len(buf) >= 128:
                yield buf
                buf = []
        if buf:
            yield buf

    all_w, all_a = set(), set()
    with Pool(max(1, workers), initializer=_init_cd_boilerplate, initargs=(npz_p,)) as pool:
        for ew, ea in pool.imap_unordered(_cd_boilerplate_chunk, _chunks()):
            all_w.update(ew)
            all_a.update(ea)
    np.savez(exempt_p, w=np.array(sorted(all_w), dtype=np.uint64), a=np.array(sorted(all_a), dtype=np.uint64))
    return exempt_p


def _init_cd_worker(npz_p, keys_p, exempt_p, tok_path):
    z = np.load(npz_p)
    _CD_G["w1"] = z["w1"]
    _CD_G["w2"] = z["w2"]
    _CD_G["bloom"] = _build_bloom(_CD_G["w1"])
    _CD_G["repos_s"] = set(int(x) for x in z["repos"].tolist())
    _CD_G["iids_s"] = set(int(x) for x in z["iids"].tolist())
    _CD_G["args_s"] = set(int(x) for x in z["args"].tolist())
    with open(keys_p, encoding="utf-8") as f:
        kd = json.load(f)
    _CD_G["repo_keys"] = set(kd["repo_keys"])
    _CD_G["bare_names"] = set(kd["bare_names"])
    ex = np.load(exempt_p)
    _CD_G["ex_w"] = set(int(x) for x in ex["w"].tolist())
    _CD_G["ex_a"] = set(int(x) for x in ex["a"].tolist())
    if tok_path:
        from tokenizers import Tokenizer
        _CD_G["tok"] = Tokenizer.from_file(tok_path)
    else:
        _CD_G["tok"] = None


def _iter_cd_unit_rows(unit):
    src, kind, key, path, unit_name, byte_s, byte_e = unit
    if kind == "ost":
        import pyarrow.parquet as pq

        cols = ["instance_id", "repo", "language", "trajectory_id", "messages", "tools", "resolved"]
        for b in pq.ParquetFile(path).iter_batches(batch_size=64, columns=cols):
            for r in b.to_pylist():
                msgs = r["messages"] if isinstance(r["messages"], list) else json.loads(r["messages"])
                yield {
                    "old_id": f"{key}/{r['trajectory_id']}",
                    "msgs": msgs,
                    "tools": r["tools"],
                    "repo": r["repo"],
                    "instance_id": r["instance_id"],
                    "language": r["language"],
                    "resolved": r["resolved"],
                }
    else:
        with open(path, "rb") as fh:
            if byte_s > 0:
                fh.seek(byte_s - 1)
                fh.readline()
            while fh.tell() < byte_e:
                ln = fh.readline()
                if not ln:
                    break
                if not ln.strip():
                    continue
                r = json.loads(ln)
                yield {
                    "old_id": f"{key}/{r.get('uuid')}",
                    "msgs": r["messages"],
                    "tools": r.get("tools"),
                    "repo": None,
                    "instance_id": None,
                    "language": None,
                    "resolved": None,
                }


def _cd_process_unit(job):
    unit, parts_root, drop_ids, limit = job
    src, kind, key, path, unit_name, byte_s, byte_e = unit
    od = os.path.join(parts_root, src)
    os.makedirs(od, exist_ok=True)
    out_gz = os.path.join(od, f"{unit_name}.jsonl.gz")
    stat_p = os.path.join(od, f"{unit_name}.json")
    if not limit and os.path.isfile(stat_p) and os.path.isfile(out_gz):
        with open(stat_p, encoding="utf-8") as f:
            return json.load(f)

    repos_s = _CD_G["repos_s"]
    iids_s = _CD_G["iids_s"]
    args_s = _CD_G["args_s"]
    ex_a = _CD_G["ex_a"]
    ex_w = _CD_G["ex_w"]
    eval_rks = _CD_G["repo_keys"]
    eval_bare = _CD_G["bare_names"]
    tok = _CD_G["tok"]

    st = Counter()
    repos = set()
    lines = []
    with open(out_gz + ".tmp", "wb") as fo:
        for r in _iter_cd_unit_rows(unit):
            if limit and st["raw"] >= limit:
                break
            st["raw"] += 1
            system, ms = norm_messages(r["msgs"])
            why = malformed({"messages": ms})
            if why:
                st[f"drop_malformed_{why}"] += 1
                continue
            tools = parse_tools(r["tools"])
            sysx = (system or "").strip()
            if tools:
                tb = tools_block(tools)
                sysx = f"{sysx}\n\n{tb}" if sysx else tb
            if any(c in sysx for c in CONTROL):
                st["drop_control_in_system_or_tools"] += 1
                continue
            rk = repo_key_from(r["repo"], r["instance_id"])
            if rk is not None and (rk in eval_rks or blake8_str(rk) in repos_s):
                st["drop_eval_repo"] += 1
                continue
            if r["instance_id"] and blake8_str(r["instance_id"].lower()) in iids_s:
                st["drop_eval_instance"] += 1
                continue
            if rk is not None and has_eval_repo_suffix(rk, eval_bare):
                st["drop_eval_repo_other_owner"] += 1
                continue

            bad_arg = False
            for m in ms:
                for c in m.get("tool_calls") or []:
                    for a in parse_arg_leaves(c.get("arguments"), min_len=MIN_ARG_CHARS):
                        hh = blake8_str(a)
                        if hh in args_s and hh not in ex_a:
                            bad_arg = True
                            break
                    if bad_arg:
                        break
                if bad_arg:
                    break
            if bad_arg:
                st["drop_hash"] += 1
                continue

            text = render({"system": sysx, "messages": ms})
            win_hits = _cd_window_hit_hashes(text)
            if win_hits and (win_hits - ex_w):
                st["drop_hash"] += 1
                continue

            nid = "x/" + hashlib.sha1(r["old_id"].encode("utf-8")).hexdigest()[:16]
            if nid in drop_ids:
                st["drop_upstream_overlap"] += 1
                continue

            res_val = r["resolved"]
            resolved = int(res_val) if res_val is not None else None
            out = {
                "id": nid,
                "repo_key": rk,
                "language": r["language"],
                "resolved": resolved,
                "text": text,
            }
            lines.append((json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8"))
            if len(lines) >= 64:
                fo.write(_gzip1(b"".join(lines)))
                lines.clear()

            st["kept"] += 1
            st["bytes"] += len(text.encode("utf-8"))
            if tok is not None:
                ids = tok.encode(text, add_special_tokens=False).ids
                st["tokens"] += len(ids) + 1 + (0 if ids and ids[0] == BOS else 1)
            if resolved is not None:
                st[f"resolved_{resolved}"] += 1
            if rk:
                repos.add(rk)

        if lines:
            fo.write(_gzip1(b"".join(lines)))

    os.replace(out_gz + ".tmp", out_gz)
    meta = {
        "source": src,
        "unit": unit_name,
        "stats": dict(st),
        "repos": sorted(repos),
        "has_tokens": tok is not None,
    }
    if not limit:
        with open(stat_p + ".tmp", "w", encoding="utf-8") as sf:
            json.dump(meta, sf)
        os.replace(stat_p + ".tmp", stat_p)
    return meta


def build_sources_cd(selected_cd, raw_dir, dev_dir, final_dir, out_dir, work_dir, drops,
                     open_swe_dir=None, nemotron_dir=None, tokenizer_path=None, workers=8, limit=None):
    t0 = time.time()
    cache_dir = os.path.join(work_dir, "cache")
    parts_root = os.path.join(work_dir, "parts_cd")
    npz_p, keys_p = build_eval_index_cd(dev_dir, final_dir, cache_dir)
    exempt_p = build_train_exempt_cd(dev_dir, npz_p, cache_dir, workers=workers)

    need_c = any(s in C_SUBDIRS for s in selected_cd)
    need_d = any(s in D_KEYS for s in selected_cd)
    os_root = find_open_swe_root(raw_dir, open_swe_dir=open_swe_dir) if need_c else None
    nem_root = find_nemotron_root(raw_dir, nemotron_dir=nemotron_dir) if need_d else None

    units_by_src = {}
    all_jobs = []
    for src in selected_cd:
        if src in C_SUBDIRS:
            sub = C_SUBDIRS[src]
            base_dir = os.path.join(os_root, "data", *sub.split("/"))
            files = sorted(glob.glob(os.path.join(base_dir, "**", "*.parquet"), recursive=True))
            if not files:
                raise FileNotFoundError(f"No parquet shards found for {src} under {base_dir}")
            us = []
            for f in files:
                rel = os.path.relpath(f, base_dir)
                uname = rel.replace(os.sep, "__").replace(".parquet", "")
                u = (src, "ost", sub, f, uname, 0, 0)
                us.append(u)
                all_jobs.append((u, parts_root, drops.get(src, set()), limit))
            units_by_src[src] = sorted(us, key=lambda x: x[4])
        else:
            key = D_KEYS[src]
            jf = os.path.join(nem_root, "data", f"{key}.jsonl")
            if not os.path.isfile(jf):
                raise FileNotFoundError(f"Missing Nemotron JSONL for {src}: {jf}")
            size = os.path.getsize(jf)
            us = []
            for j, s in enumerate(range(0, max(1, size), NEMOTRON_CHUNK_BYTES)):
                uname = f"c{j:04d}"
                u = (src, "nem", key, jf, uname, s, min(size, s + NEMOTRON_CHUNK_BYTES))
                us.append(u)
                all_jobs.append((u, parts_root, drops.get(src, set()), limit))
            units_by_src[src] = sorted(us, key=lambda x: x[4])

    # Schedule largest units first for worker load balance
    all_jobs.sort(key=lambda j: -(os.path.getsize(j[0][3]) if j[0][1] == "ost" else (j[0][6] - j[0][5])))
    unit_meta = {}
    with Pool(
        max(1, workers),
        initializer=_init_cd_worker,
        initargs=(npz_p, keys_p, exempt_p, tokenizer_path),
        maxtasksperchild=8,
    ) as pool:
        done = 0
        for meta in pool.imap_unordered(_cd_process_unit, all_jobs):
            unit_meta[(meta["source"], meta["unit"])] = meta
            done += 1
            if done % 25 == 0 or done == len(all_jobs):
                print(f"[c/d] {done}/{len(all_jobs)} units complete ({time.time() - t0:.0f}s)", flush=True)

    results = {}
    lic_src = os.path.join( os.path.dirname(HERE), "LICENSES", "OpenMDW-1.1.txt")
    for src in selected_cd:
        dst_dir = os.path.join(out_dir, src)
        os.makedirs(dst_dir, exist_ok=True)
        tmp_gz = os.path.join(dst_dir, "sessions.jsonl.gz.tmp")
        st = Counter()
        repos = set()
        tok_known = bool(tokenizer_path)
        wrote_any = False
        with open(tmp_gz, "wb") as fo:
            for u in units_by_src[src]:
                uname = u[4]
                meta = unit_meta[(src, uname)]
                st.update(meta["stats"])
                repos.update(meta["repos"])
                if not meta.get("has_tokens"):
                    tok_known = False
                part_gz = os.path.join(parts_root, src, f"{uname}.jsonl.gz")
                if os.path.getsize(part_gz) > 0:
                    with open(part_gz, "rb") as fi:
                        while True:
                            chunk = fi.read(16 << 20)
                            if not chunk:
                                break
                            fo.write(chunk)
                    wrote_any = True
            if not wrote_any:
                fo.write(_empty_gzip1())
        out_gz = os.path.join(dst_dir, "sessions.jsonl.gz")
        os.replace(tmp_gz, out_gz)
        if src in D_KEYS and os.path.isfile(lic_src):
            import shutil

            shutil.copy2(lic_src, os.path.join(dst_dir, "LICENSE.OpenMDW-1.1"))

        res_counts = {k[len("resolved_"):]: v for k, v in st.items() if k.startswith("resolved_")}
        stats = {
            "subset": src,
            "sessions": st["kept"],
            "bytes": st["bytes"],
            "tokens": st["tokens"] if tok_known else None,
            "repos": len(repos) if src in C_SUBDIRS else None,
            "resolved": res_counts or None,
            "file_bytes": os.path.getsize(out_gz),
            "filters": {
                "input": st["raw"],
                "dropped_malformed": sum(v for k, v in st.items() if k.startswith("drop_malformed_")),
                "dropped_control_tokens_in_system_or_tools": st["drop_control_in_system_or_tools"],
                "dropped_eval_repo": st["drop_eval_repo"],
                "dropped_eval_instance": st["drop_eval_instance"],
                "dropped_eval_repo_other_owner": st["drop_eval_repo_other_owner"],
                "dropped_long_string_match": st["drop_hash"],
                "dropped_upstream_overlap": st["drop_upstream_overlap"],
                "kept": st["kept"],
            },
            "seconds": round(time.time() - t0, 1),
        }
        with open(os.path.join(dst_dir, "stats.json"), "w", encoding="utf-8") as sf:
            json.dump(stats, sf, indent=1)
        print(f"[{src}] kept={stats['sessions']} bytes={stats['bytes']} repos={stats['repos']}", flush=True)
        results[src] = stats
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--sources",
        default="extra",
        help="Comma-separated extra source names (a,b1..b5,c1..c12,d1,d2) or aliases (all, extra, b, c, d)",
    )
    ap.add_argument("--raw-dir", required=True, help="Root directory containing raw upstream datasets")
    ap.add_argument("--dev-dir", required=True, help="Built public development split directory (<dev-dir>/{train,dev})")
    ap.add_argument("--final-dir", required=True, help="Built final split directory (<final-dir>/{train,dev,heldout})")
    ap.add_argument("--out-dir", required=True, help="Destination directory (<out-dir>/<source>/sessions.jsonl.gz)")
    ap.add_argument("--work-dir", required=True, help="Scratch directory for resumable intermediate hash/part files")
    ap.add_argument("--open-swe-dir", default=None, help="Optional override directory for nvidia/Open-SWE-Traces")
    ap.add_argument("--nemotron-dir", default=None, help="Optional override directory for nvidia/Nemotron-SFT-Agentic-v4")
    ap.add_argument("--tokenizer", default=None, help="Optional path to tokenizer.json to populate token counts")
    ap.add_argument("--workers", type=int, default=16, help="Worker processes")
    ap.add_argument("--limit", type=int, default=None, help="Optional per-unit row cap for smoke testing")
    a = ap.parse_args()

    spec = load_mix_spec(SOURCES_JSON)
    try:
        names = [s for s in resolve_source_names(spec, a.sources) if s != "train"]
    except ValueError as exc:
        ap.error(str(exc))
    if not names:
        ap.error("No extra sources selected (`train` is built by convert.py + build_splits_fast.py)")

    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.work_dir, exist_ok=True)
    drops = load_overlap_drops()

    if "a" in names:
        build_source_a(
            dev_dir=a.dev_dir,
            final_dir=a.final_dir,
            out_dir=a.out_dir,
            work_dir=a.work_dir,
            drops=drops,
            tokenizer_path=a.tokenizer,
            workers=a.workers,
            limit=a.limit,
        )

    sel_b = [s for s in names if s in B_MODEL_DIRS]
    if sel_b:
        build_sources_b(
            selected_b=sel_b,
            raw_dir=a.raw_dir,
            dev_dir=a.dev_dir,
            final_dir=a.final_dir,
            out_dir=a.out_dir,
            work_dir=a.work_dir,
            drops=drops,
            open_swe_dir=a.open_swe_dir,
            tokenizer_path=a.tokenizer,
            workers=a.workers,
            limit=a.limit,
        )

    sel_cd = [s for s in names if s in C_SUBDIRS or s in D_KEYS]
    if sel_cd:
        build_sources_cd(
            selected_cd=sel_cd,
            raw_dir=a.raw_dir,
            dev_dir=a.dev_dir,
            final_dir=a.final_dir,
            out_dir=a.out_dir,
            work_dir=a.work_dir,
            drops=drops,
            open_swe_dir=a.open_swe_dir,
            nemotron_dir=a.nemotron_dir,
            tokenizer_path=a.tokenizer,
            workers=a.workers,
            limit=a.limit,
        )


if __name__ == "__main__":
    main()
