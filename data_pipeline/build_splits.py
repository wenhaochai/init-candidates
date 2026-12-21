#!/usr/bin/env python3
"""Data build step 2 (reference single-pass builder): repo-disjoint splits, chat rendering, and tokenization.

Inputs in <work-dir>/ (produced by data/convert.py):
  flash.jsonl.gz  normalized DeepSeek-V4-Flash-0731 trajectories
  pro.jsonl.gz    normalized DeepSeek-V4-Pro-High trajectories (required when building --preset final or --only pro)

Presets:
  --preset dev    (default) Flash only; heldout_frac=0.0, dev_frac=0.03 -> <out>/{train,dev}/
  --preset final  Pro only, excluding Flash repositories from eligible evaluation repos;
                  heldout_frac=0.09, dev_frac=0.03 -> <out>/{train,dev,heldout}/

Rules:
  - Partition eligible evaluation repo_keys (sorted, then shuffled with Random(0)):
    first round(N * heldout_frac) for heldout, next round(N * dev_frac) for dev, and train for all remaining repos.
  - Eligible evaluation repositories have at least one resolved trajectory (resolved == 1) and are absent from
    --exclude-eval-from when specified.
  - Evaluation splits (dev, heldout) keep only resolved trajectories (resolved == 1), at most one per
    (model, instance_id), and drop unresolved runs from evaluation repositories so zero repositories overlap.
  - Trajectories with malformed <think> blocks, raw DSML markers, or literal chat control tokens inside payloads are
    dropped before splitting.

Usage:
  python data/build_splits.py --work-dir ./work --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json --out ./swe_pretrain_data
  python data/build_splits.py --preset final --work-dir ./work --tokenizer ./swe_pretrain_data/tokenizer/tokenizer.json --out ./final_data
"""
import argparse
import gzip
import json
from multiprocessing import Pool
from pathlib import Path
import random

import numpy as np

BOS, EOS = 128000, 128001
META = ("id", "model", "dataset", "task_source", "instance_id", "repo", "repo_key", "language", "category", "license",
        "resolved", "finish_reason")
CONTROL = ("<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
           "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
DSML_MARKER = chr(0xFF5C) + "DSML" + chr(0xFF5C)
MODEL_ALIASES = {
    "flash": "DeepSeek-V4-Flash-0731",
    "pro": "DeepSeek-V4-Pro-High",
    "both": None,
}


def normalize_model_selector(val):
    if val is None:
        return None
    return MODEL_ALIASES.get(val.lower(), val)


def resolve_split_args(a):
    if a.preset == "final":
        only = normalize_model_selector(a.only) if a.only is not None else "DeepSeek-V4-Pro-High"
        excl = normalize_model_selector(a.exclude_eval_from) if a.exclude_eval_from is not None else "DeepSeek-V4-Flash-0731"
        hfrac = a.heldout_frac if a.heldout_frac is not None else 0.09
        dfrac = a.dev_frac if a.dev_frac is not None else 0.03
    else:
        only = normalize_model_selector(a.only) if a.only is not None else "DeepSeek-V4-Flash-0731"
        excl = normalize_model_selector(a.exclude_eval_from)
        hfrac = a.heldout_frac if a.heldout_frac is not None else 0.0
        dfrac = a.dev_frac if a.dev_frac is not None else 0.03
    splits = ("train", "dev", "heldout") if (hfrac > 0.0 or a.preset == "final") else ("train", "dev")
    return only, excl, hfrac, dfrac, splits


def input_paths_for_model(work_dir, model):
    w = Path(work_dir)
    names = [
        name for name in ("flash", "pro")
        if not (model and (("Flash" in model) != (name == "flash")))
    ]
    paths = []
    for name in names:
        p = w / f"{name}.jsonl.gz"
        if not p.is_file():
            raise FileNotFoundError(f"Missing input file: {p}")
        paths.append(p)
    return paths


def render(r):
    out = ["<|begin_of_text|>"]
    if r.get("system"):
        out.append(f"<|start_header_id|>system<|end_header_id|>\n{r['system'].strip()}<|eot_id|>")
    for m in r["messages"]:
        if m["role"] == "assistant":
            body = []
            if m.get("thinking"):
                body.append(f"<think>\n{m['thinking'].strip()}\n</think>")
            if m.get("content"):
                body.append(m["content"].strip())
            for c in m.get("tool_calls") or []:
                try:
                    args = json.loads(c["arguments"])
                except Exception:
                    args = c["arguments"]
                body.append("<tool_call>\n" + json.dumps({"name": c["name"], "arguments": args}, ensure_ascii=False) + "\n</tool_call>")
            out.append("<|start_header_id|>assistant<|end_header_id|>\n" + "\n".join(body) + "<|eot_id|>")
        elif m["role"] == "tool":
            out.append(f"<|start_header_id|>tool<|end_header_id|>\n<tool_response>{m['content'] or ''}</tool_response><|eot_id|>")
        else:
            out.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n{(m['content'] or '').strip()}<|eot_id|>")
    return "".join(out)


def malformed(r):
    """Return a drop reason if any message payload contains leaked control/think/DSML tags, else None."""
    for m in r["messages"]:
        texts = [m.get("content") or "", m.get("thinking") or ""] + [c.get("arguments") or "" for c in m.get("tool_calls") or []]
        for t in texts:
            if DSML_MARKER in t:
                return "dsml"
            if any(c in t for c in CONTROL):
                return "control"
            if m["role"] == "assistant" and ("<think>" in t or "</think>" in t):
                return "think"
    return None


_TOK = None
_TOKENIZER_PATH = None


def _init_tok(tok_path):
    global _TOK, _TOKENIZER_PATH
    _TOKENIZER_PATH = str(tok_path)
    from tokenizers import Tokenizer
    _TOK = Tokenizer.from_file(_TOKENIZER_PATH)


def _encode(text):
    global _TOK
    if _TOK is None:
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_file(_TOKENIZER_PATH)
    ids = _TOK.encode(text, add_special_tokens=False).ids
    if not ids or ids[0] != BOS:
        ids = [BOS] + ids
    return np.asarray(ids + [EOS], dtype=np.uint32)


def records(work_dir, limit=None, model="DeepSeek-V4-Flash-0731"):
    for p in input_paths_for_model(work_dir, model):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if limit is not None and i >= limit:
                    break
                yield json.loads(line)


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

    only, excl, hfrac, dfrac, splits = resolve_split_args(a)
    keys = {r["repo_key"] for r in records(a.work_dir, a.limit, only) if r["resolved"] == 1}
    if excl:
        keys -= {r["repo_key"] for r in records(a.work_dir, a.limit, excl)}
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
            gzip.open(out / sp / "traces.jsonl.gz", "wt", encoding="utf-8", compresslevel=1),
            gzip.open(out / sp / "sessions.jsonl.gz", "wt", encoding="utf-8", compresslevel=1),
            open(out / sp / "tokens.bin", "wb") if want_tok else None,
        )
        stats[sp] = {"sessions": 0, "tokens": 0, "bytes": 0, "repos": set(), "by_model": {}, "resolved": 0, "dropped_failures": 0}
    offsets = {sp: [] for sp in splits if sp != "heldout"}
    pool = Pool(max(1, a.workers), initializer=_init_tok, initargs=(a.tokenizer,)) if a.tokenize else None
    batch = []

    def flush():
        if not batch:
            return
        texts = [render(r) for _, r in batch]
        if pool is not None:
            tok_inputs = [t for (sp, _), t in zip(batch, texts) if sp != "heldout"]
            toks = iter(pool.map(_encode, tok_inputs, chunksize=8)) if tok_inputs else iter(())
        else:
            toks = iter(())
        for (sp, r), text in zip(batch, texts):
            tr, ss, tb = files[sp]
            r["split"] = sp
            tr.write(json.dumps(r, ensure_ascii=False) + "\n")
            ss.write(json.dumps({**{k: r.get(k) for k in META}, "text": text}, ensure_ascii=False) + "\n")
            s = stats[sp]
            s["sessions"] += 1
            s["bytes"] += len(text.encode("utf-8"))
            s["repos"].add(r["repo_key"])
            s["resolved"] += int(r["resolved"] == 1)
            s["by_model"][r["model"]] = s["by_model"].get(r["model"], 0) + 1
            if tb is not None:
                arr = next(toks)
                offsets[sp].append((s["tokens"], s["tokens"] + len(arr)))
                s["tokens"] += len(arr)
                tb.write(arr.tobytes())
        batch.clear()

    dropped = {}
    taken = set()
    for r in records(a.work_dir, a.limit, only):
        why = malformed(r)
        if why:
            dropped[f"{r['model']}:{why}"] = dropped.get(f"{r['model']}:{why}", 0) + 1
            continue
        sp = split_of.get(r["repo_key"], "train")
        if sp != "train":
            if r["resolved"] != 1:
                stats[sp]["dropped_failures"] += 1
                continue
            if (r["model"], r["instance_id"]) in taken:
                stats[sp]["dropped_repeats"] = stats[sp].get("dropped_repeats", 0) + 1
                continue
            taken.add((r["model"], r["instance_id"]))
        batch.append((sp, r))
        if len(batch) >= 512:
            flush()
    flush()
    if pool is not None:
        pool.close()
        pool.join()

    rule = (
        f"repo_key Random(0) shuffle; heldout {hfrac}, dev {dfrac} of eligible repos; heldout/dev successful only"
        if "heldout" in splits
        else f"repo_key Random(0) shuffle; dev {dfrac} of eligible repos; dev successful only"
    )
    for sp, (tr, ss, tb) in files.items():
        tr.close()
        ss.close()
        if tb is not None:
            tb.close()
            np.save(out / sp / "offsets.npy", np.asarray(offsets[sp], dtype=np.int64).reshape(-1, 2))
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
