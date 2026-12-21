"""BPB of a submission's model on a sessions.jsonl.gz (spec 8.3 steps 2-3), on several GPUs.

  python -m nanotb.score --submission DIR --ckpt OUT_DIR --sessions FILE.jsonl.gz --out RESULT.json [--gpus 8]
                         [--limit N]

The submission's model.py is imported from DIR and load(OUT_DIR, device) gives M (spec 8.2). Sessions are split over
--gpus worker processes (one per GPU, CUDA_VISIBLE_DEVICES set; greedy by UTF-8 bytes; sessions path passed on stdin,
never in sys.argv). Each worker runs tokenize / detokenize / offset verification on a dedicated model instance (deleted
before scoring), then reloads a fresh M for nanotb.bpb.token_bits and runs nanotb.bpb.causal_check with a random seed
on every rank. When --stateless is set (speedrun mode), a per-rank random-position, random-content probe window (never
the first call's input) plus a randomly sampled mid-stream scoring window must agree within 1e-3 unless the submission
declares stateful test-time adaptation (`"test_time_adaptation": "stateful"` or `true` in budget.json, or
`M.test_time_adaptation = True`). Declaring `"test_time_adaptation": "within_window"` records TTA for audit while still
enforcing `stateless_check`. Under stateful TTA, `causal_check` snapshots `M` onto CPU without invoking untrusted
`__deepcopy__` hooks (keeping peak GPU model copies == 1, <= 2) and verifies state restoration reproducibility.

BPB counts MODEL OUTPUT only (owner 2026-11-28: 「heldout应该只eval model output」): bits of the tokens inside
assistant turns (the content after each "<|start_header_id|>assistant<|end_header_id|>" header up to and including
its "<|eot_id|>"; a token belongs to the turn holding its last character) / UTF-8 bytes of those turns. Every token is
still predicted with the full context (tool outputs and prompts included). bpb_all keeps the old all-text number.
Result JSON: {bpb, bits, bytes, bpb_all, bits_all, bytes_all, tokens, sessions, roundtrip_check, roundtrip_failures,
causal_check, causal, seconds, gpus}. When --out RESULT.json is given, two sidecar files are also written next to it:
  <stem>.spans.jsonl  one JSON row per scored tool_args call: {session_id, call_idx, char_span, bits, bytes}
  <stem>.tokens.npz   compressed CSR arrays for scored tool_args tokens: session_ids, session_ptr, bits (fp16), offsets (i32)
--gpus 0 runs one worker in this process on the CPU (tests).
"""
import argparse
import collections
import enum
import gc
import gzip
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
import types
import weakref

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repo root, for -m nanotb.score


def read_sessions(path, limit=None):
    out = []
    with gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.append({"id": r["id"], "text": r["text"]})
                if limit and len(out) >= limit:
                    break
    return out


ASST_RE = re.compile(r"<\|start_header_id\|>assistant<\|end_header_id\|>\n?(.*?<\|eot_id\|>)", re.S)


THINK_RE = re.compile(r"<think>.*?</think>\n?", re.S)


def assistant_spans(text):
    """[(char_start, char_end)] of the model-output parts of a chat-rendered session (content + its <|eot_id|>),
    without its leading <think>...</think> block (thinking is context, never scored)."""
    out = []
    for m in ASST_RE.finditer(text):
        a, b = m.span(1)
        t = THINK_RE.match(text, a, b)   # only a leading think block; a literal "<think>" later in a reply is scored
        if t:
            a = t.end()
        if b > a:
            out.append((a, b))
    return out


TOOL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.S)


def tool_call_spans(text, spans):
    """[(start, end)] of the <tool_call>...</tool_call> blocks inside the scored spans; the rest of a scored span (reply text,
    newlines, the closing <|eot_id|>) is the reply."""
    return [t.span() for a, b in spans for t in TOOL_RE.finditer(text, a, b)]


ARGS_RE = re.compile(r"<tool_call>\n\{\"name\": \"[^\"]*\", \"arguments\": (.*?)\}\n</tool_call>", re.S)


def tool_args_spans(text, tool_spans):
    """[(start, end)] of the arguments of each tool call: the JSON after `"arguments": ` up to the closing brace of the call
    object. The ranked metric of the public nanotb (owner 2026-11-28: 「那我觉得应该选参数」): tags, `{"name": ...,
    "arguments": ` and the final `}` are the call's shell and are not part of it."""
    return [m.span(1) for a, b in tool_spans for m in ARGS_RE.finditer(text, a, b)]


def valid_offsets(off, ids, text, M, n_probe=8, seed=0):
    """Submission-provided token offsets must be (len(ids), 2) character spans that tile `text` exactly, in order, and
    agree with M.detokenize on random token slices; anything else (e.g. all-empty spans, byte offsets) is rejected and the
    judge falls back to its own decode_offsets (speedrun harness review F2, 2026-11-30)."""
    try:
        off = np.asarray(off, np.int64).reshape(-1, 2)
    except Exception:
        return False
    n = len(ids)
    if off.shape != (n, 2) or n == 0:
        return n == 0 and len(text) == 0
    if off[0, 0] != 0 or off[-1, 1] != len(text) or (off[:, 1] < off[:, 0]).any() or (off[1:, 0] != off[:-1, 1]).any():
        return False
    rng = np.random.default_rng(seed + n)
    for _ in range(n_probe):
        a = int(rng.integers(0, n)); b = min(n, a + int(rng.integers(1, 64)))
        if off[b - 1, 1] <= off[a, 0]:
            continue
        piece = M.detokenize(list(ids[a:b]))
        if "\ufffd" in piece:
            continue
        if piece != text[off[a, 0]:off[b - 1, 1]]:
            return False
    return True


def model_output_mask(text, offsets, spans):
    """Boolean per token: its last character lies inside an assistant span. offsets: [n, 2] character (start, end)."""
    if not spans or offsets is None or len(offsets) == 0:
        return np.zeros(0 if offsets is None else len(offsets), bool)
    starts = np.array([a for a, _ in spans]); ends = np.array([b for _, b in spans])
    last = np.maximum(offsets[:, 1] - 1, offsets[:, 0])
    j = np.searchsorted(starts, last, side="right") - 1
    return (j >= 0) & (last < ends[np.clip(j, 0, None)]) & (offsets[:, 1] > offsets[:, 0])


def span_bytes(text, spans):
    return sum(len(text[a:b].encode("utf-8")) for a, b in spans)


def load_model(submission, ckpt, device):
    """Import <submission>/model.py (or the .py file `submission`) under a private name; call load(ckpt, device)."""
    submission = os.path.abspath(submission)
    path = submission if submission.endswith(".py") else os.path.join(submission, "model.py")
    sdir = os.path.dirname(path)
    if sdir not in sys.path:
        sys.path.insert(0, sdir)
    spec = importlib.util.spec_from_file_location("nanotb_submission_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    M = mod.load(ckpt, device)
    for attr in ("tokenize", "detokenize", "logits", "context", "bos_id"):
        if not hasattr(M, attr):
            raise AttributeError(f"model.load() returned an object without {attr}")
    return M


def assign(sessions, world):
    """Greedy split by bytes: rank -> list of session indices."""
    load = [0] * world
    parts = [[] for _ in range(world)]
    order = sorted(range(len(sessions)), key=lambda i: -len(sessions[i]["text"].encode("utf-8")))
    for i in order:
        r = int(np.argmin(load))
        parts[r].append(i)
        load[r] += len(sessions[i]["text"].encode("utf-8"))
    return [sorted(p) for p in parts]


TTA_MODES = ("none", "within_window", "stateful")


def normalize_tta_mode(val):
    if val is False or val is None or val == "none":
        return "none"
    if val == "within_window":
        return "within_window"
    if val is True or val == "stateful":
        return "within_window" if os.environ.get("NANOTB_ALLOW_STATEFUL_TTA", "0") == "0" else "stateful"
    raise ValueError(f'test_time_adaptation must be a boolean or one of {TTA_MODES}, got {val!r}')


def _tta_from_submission(submission):
    if not submission or submission.endswith(".py"):
        return "none"
    bpath = os.path.join(submission, "budget.json")
    if not os.path.isfile(bpath) or os.path.islink(bpath):
        return "none"
    try:
        with open(bpath, encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict) and "test_time_adaptation" in obj:
            return normalize_tta_mode(obj["test_time_adaptation"])
    except Exception:
        pass
    return "none"


_SAFE_OPAQUE_QNAMES = {
    ("tokenizers", "Tokenizer"),
    ("tiktoken.core", "Encoding"),
}


def _iter_slots(cls):
    seen = set()
    for base in cls.__mro__:
        sl = base.__dict__.get("__slots__", ())
        if isinstance(sl, str):
            sl = (sl,)
        for s in sl:
            if s not in ("__dict__", "__weakref__") and s not in seen:
                seen.add(s)
                yield s


def _snapshot_model_state(M):
    """Snapshot `M` onto CPU without invoking untrusted `__deepcopy__`, `__copy__`, `__getstate__`, or `__getattr__`
    hooks, failing closed on opaque mutable C objects instead of aliasing shared state (review R3)."""
    import torch

    imm_types = (
        type(None), bool, int, float, complex, str, bytes, range, slice, type,
        types.FunctionType, types.MethodType, types.BuiltinFunctionType, types.ModuleType,
        torch.device, torch.dtype, torch.Size, re.Pattern, weakref.ReferenceType,
    )
    memo = {}

    def _walk(obj):
        cls = type(obj)
        if cls in imm_types or isinstance(obj, enum.Enum):
            return ("imm", obj)
        if (cls.__module__, cls.__qualname__) in _SAFE_OPAQUE_QNAMES:
            return ("imm", obj)
        oid = id(obj)
        if oid in memo:
            return ("ref", oid)

        if isinstance(obj, torch.Tensor):
            if cls is not torch.Tensor and cls is not torch.nn.Parameter:
                raise TypeError(f"unsupported Tensor subclass {cls.__module__}.{cls.__qualname__} in TTA model state")
            node = ("tensor", oid, obj, cls is torch.nn.Parameter, tuple(obj.shape), obj.dtype, obj.device,
                    bool(obj.requires_grad), obj.detach().to(device="cpu", copy=True))
            memo[oid] = node
            return node

        if isinstance(obj, np.ndarray):
            if cls is not np.ndarray:
                raise TypeError(f"unsupported ndarray subclass {cls.__module__}.{cls.__qualname__} in TTA model state")
            node = ("ndarray", oid, obj, obj.shape, obj.dtype, bool(obj.flags.writeable), obj.copy())
            memo[oid] = node
            return node

        if cls is torch.Generator:
            node = ("generator", oid, obj, obj.get_state().clone())
            memo[oid] = node
            return node

        if cls is dict or cls is collections.OrderedDict:
            items = []
            node = ("dict", oid, obj, items)
            memo[oid] = node
            for k, v in obj.items():
                items.append((_walk(k), _walk(v)))
            return node

        if cls is list:
            items = []
            node = ("list", oid, obj, items)
            memo[oid] = node
            for v in obj:
                items.append(_walk(v))
            return node

        if cls is collections.deque:
            items = []
            node = ("deque", oid, obj, items)
            memo[oid] = node
            for v in obj:
                items.append(_walk(v))
            return node

        if cls is set:
            items = []
            node = ("set", oid, obj, items)
            memo[oid] = node
            for v in obj:
                items.append(_walk(v))
            return node

        if cls is bytearray:
            node = ("bytearray", oid, obj, bytes(obj))
            memo[oid] = node
            return node

        if cls is tuple:
            items = []
            node = ("tuple", oid, items)
            memo[oid] = node
            for v in obj:
                items.append(_walk(v))
            return node

        if cls is frozenset:
            items = []
            node = ("frozenset", oid, items)
            memo[oid] = node
            for v in obj:
                items.append(_walk(v))
            return node

        if isinstance(obj, (dict, list, set, bytearray, tuple, frozenset)):
            raise TypeError(f"unsupported container subclass {cls.__module__}.{cls.__qualname__} in TTA model state")

        has_dict = False
        d_items = []
        try:
            d = object.__getattribute__(obj, "__dict__")
            if type(d) is not dict:
                raise TypeError(f"unsupported __dict__ type {type(d)} on {cls.__qualname__}")
            has_dict = True
        except AttributeError:
            d = None

        slots = list(_iter_slots(cls))
        if not has_dict and not slots:
            raise TypeError(f"unsupported opaque object {cls.__module__}.{cls.__qualname__} in TTA model state")

        slot_items = []
        node = ("obj", oid, obj, has_dict, d_items, slots, slot_items)
        memo[oid] = node
        if has_dict:
            for k, v in d.items():
                d_items.append((_walk(k), _walk(v)))
        for s in slots:
            try:
                sv = object.__getattribute__(obj, s)
            except AttributeError:
                slot_items.append((s, False, None))
            else:
                slot_items.append((s, True, _walk(sv)))
        return node

    return {"root": _walk(M), "memo": memo}


def _restore_model_state(snap):
    """Restore `snap` into `M` in-place from CPU buffers (keeping peak GPU model copies == 1)."""
    import torch

    memo = snap["memo"]
    rmemo = {}
    _MISSING = object()

    def _rwalk(node):
        kind = node[0]
        if kind == "imm":
            return node[1]
        if kind == "ref":
            oid = node[1]
            if oid in rmemo:
                return rmemo[oid]
            return _rwalk(memo[oid])

        oid = node[1]
        if oid in rmemo:
            return rmemo[oid]

        if kind == "tensor":
            _, _, orig, is_param, shape, dtype, dev, req_grad, cpu_buf = node
            if tuple(orig.shape) == shape and orig.dtype == dtype and orig.device == dev:
                with torch.no_grad():
                    orig.detach().copy_(cpu_buf)
                if orig.requires_grad != req_grad:
                    orig.requires_grad_(req_grad)
                out = orig
            else:
                t = cpu_buf.to(device=dev, dtype=dtype, copy=True)
                out = torch.nn.Parameter(t, requires_grad=req_grad) if is_param else t.requires_grad_(req_grad)
            rmemo[oid] = out
            return out

        if kind == "ndarray":
            _, _, orig, shape, dtype, writeable, buf = node
            if orig.shape == shape and orig.dtype == dtype and orig.flags.writeable:
                orig[...] = buf
                if not writeable:
                    orig.setflags(write=False)
                out = orig
            else:
                out = buf.copy()
                out.setflags(write=writeable)
            rmemo[oid] = out
            return out

        if kind == "generator":
            _, _, orig, st = node
            orig.set_state(st)
            rmemo[oid] = orig
            return orig

        if kind == "dict":
            _, _, orig, items = node
            rmemo[oid] = orig
            rebuilt = [(_rwalk(k), _rwalk(v)) for k, v in items]
            orig.clear()
            orig.update(rebuilt)
            return orig

        if kind == "list":
            _, _, orig, items = node
            rmemo[oid] = orig
            orig[:] = [_rwalk(v) for v in items]
            return orig

        if kind == "deque":
            _, _, orig, items = node
            rmemo[oid] = orig
            rebuilt = [_rwalk(v) for v in items]
            orig.clear()
            orig.extend(rebuilt)
            return orig

        if kind == "set":
            _, _, orig, items = node
            rmemo[oid] = orig
            rebuilt = [_rwalk(v) for v in items]
            orig.clear()
            orig.update(rebuilt)
            return orig

        if kind == "bytearray":
            _, _, orig, b = node
            rmemo[oid] = orig
            orig[:] = b
            return orig

        if kind == "tuple":
            _, _, items = node
            out = tuple(_rwalk(v) for v in items)
            rmemo[oid] = out
            return out

        if kind == "frozenset":
            _, _, items = node
            out = frozenset(_rwalk(v) for v in items)
            rmemo[oid] = out
            return out

        if kind == "obj":
            _, _, orig, has_dict, d_items, _, slot_items = node
            rmemo[oid] = orig
            if has_dict:
                d = object.__getattribute__(orig, "__dict__")
                rebuilt = {_rwalk(k): _rwalk(v) for k, v in d_items}
                d.clear()
                d.update(rebuilt)
            for s, present, sval in slot_items:
                if present:
                    object.__setattr__(orig, s, _rwalk(sval))
                else:
                    if getattr(orig, s, _MISSING) is not _MISSING:
                        try:
                            object.__delattr__(orig, s)
                        except AttributeError:
                            pass
            return orig

        raise TypeError(f"unknown snapshot node kind {kind!r}")

    return _rwalk(snap["root"])


def sidecar_paths(out):
    """Companion sidecar paths written next to `out` (e.g. dev_score.json -> dev_score.spans.jsonl, dev_score.tokens.npz)."""
    stem = out[:-5] if out.endswith(".json") else out
    return stem + ".spans.jsonl", stem + ".tokens.npz"


def _pack_token_shard(entries):
    s_idx = np.asarray([e[0] for e in entries], dtype=np.int32)
    s_ids = np.asarray([e[1] for e in entries], dtype=str) if entries else np.zeros(0, dtype="U1")
    s_ptr = np.zeros(len(entries) + 1, dtype=np.int64)
    for k, e in enumerate(entries):
        s_ptr[k + 1] = s_ptr[k] + len(e[2])
    bits = np.concatenate([e[2] for e in entries]) if s_ptr[-1] else np.zeros(0, dtype=np.float16)
    offsets = np.concatenate([e[3] for e in entries]) if s_ptr[-1] else np.zeros((0, 2), dtype=np.int32)
    return {"session_idx": s_idx, "session_ids": s_ids, "session_ptr": s_ptr, "bits": bits, "offsets": offsets}


def _write_sidecars(out, parts, tok_shards):
    spans_path, tokens_path = sidecar_paths(out)
    calls = sorted(
        (c for p in parts for c in p.get("per_call", [])),
        key=lambda c: (c["session_idx"], c["call_idx"]),
    )
    with open(spans_path + ".tmp", "w", encoding="utf-8") as f:
        for c in calls:
            row = {"session_id": c["session_id"], "call_idx": c["call_idx"], "char_span": c["char_span"],
                   "bits": c["bits"], "bytes": c["bytes"]}
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    os.replace(spans_path + ".tmp", spans_path)

    sess_records = []
    for sh in tok_shards:
        s_idx, s_ids, s_ptr = sh["session_idx"], sh["session_ids"], sh["session_ptr"]
        bits, offs = sh["bits"], sh["offsets"]
        for k in range(len(s_idx)):
            p0, p1 = int(s_ptr[k]), int(s_ptr[k + 1])
            sess_records.append((int(s_idx[k]), str(s_ids[k]), bits[p0:p1], offs[p0:p1]))
    sess_records.sort(key=lambda x: x[0])
    merged = _pack_token_shard(sess_records)
    del merged["session_idx"]
    with open(tokens_path + ".tmp", "wb") as f:
        np.savez_compressed(f, **merged)
    os.replace(tokens_path + ".tmp", tokens_path)


class _JudgeTokAdapter:
    """Judge-owned CopyTikTok wrapper so `gau2` scoring never calls untrusted `M.tokenize` or loads agent code in-process."""

    def __init__(self, tok):
        self.tok = tok

    def tokenize(self, text):
        return self.tok.encode(text)

    def detokenize(self, ids):
        return self.tok.decode(ids)


def worker(submission, ckpt, sessions_path, rank, world, part_out, limit=None, device=None, causal=True,
           max_window=None, stateless=False, tta=False, _tok_sink=None, gau2_mode=None):
    import torch
    from nanotb.appl import decode_offsets
    from nanotb.bpb import (
        build_stateless_probe,
        causal_check,
        plan,
        stateless_probe_check,
        stateless_probe_eval,
        token_bits,
        window_len,
    )
    t0 = time.time()
    is_gau2 = (os.environ.get("NANOTB_MODE") == "gau2") if gau2_mode is None else bool(gau2_mode)
    if device is None:
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    sessions = read_sessions(sessions_path, limit)
    del sessions_path
    mine = assign(sessions, world)[rank]
    res = {"rank": rank, "sessions": 0, "bits": 0.0, "bytes": 0, "bits_all": 0.0, "bytes_all": 0, "tokens": 0,
           "scored_tokens": 0, "model_tokens": 0, "bits_tool": 0.0, "bytes_tool": 0, "bits_args": 0.0, "bytes_args": 0,
           "roundtrip_failures": [],
           "offset_failures": [], "per_session": [], "per_call": []}

    # Phase 1: tokenize, detokenize, and verify offsets. In `gau2` mode the judge uses its own CopyTikTok directly and
    # never executes agent code in the judge process or exposes Dev text to `M.tokenize` (C1, C4).
    if is_gau2:
        from nanotb.gau2_tok import CopyTikTok
        tok_file = os.path.join(os.path.abspath(ckpt), "custom_tok.json")
        M_tok = _JudgeTokAdapter(CopyTikTok.load(tok_file))
    else:
        M_tok = load_model(submission, ckpt, device)
        if hasattr(M_tok, "eval"):
            try:
                M_tok.eval()
            except Exception:
                pass
    prepared = []
    first_ids = None
    for i in mine:
        s = sessions[i]
        text = s["text"]
        ids = list(M_tok.tokenize(text))
        if M_tok.detokenize(ids) != text:
            res["roundtrip_failures"].append(s["id"])
        if first_ids is None or len(ids) > len(first_ids):   # the causal check uses the longest session
            first_ids = ids
        nb = len(text.encode("utf-8"))
        spans = assistant_spans(text)
        # The judge always derives token offsets itself: submission-provided M.token_offsets could tile the text and pass
        # sampled probes while hiding argument tokens from the mask (review R1, an untrained stub scored 0.080; 2026-11-30 23:5x).
        off = decode_offsets(M_tok, ids, text)
        failed = off is None or len(off) != len(ids)   # no offsets: nothing of this session enters the model-output totals
        if failed:
            res["offset_failures"].append(s["id"])
            mo = np.zeros(len(ids), bool)
            mt = ma = mo
            tcs = []
            off_ma = np.zeros((0, 2), np.int32)
            call_meta = []
        else:
            mo = model_output_mask(text, off, spans)
            tcs = tool_call_spans(text, spans)
            mt = mo & model_output_mask(text, off, tcs) if tcs else np.zeros(len(ids), bool)
            ags = tool_args_spans(text, tcs)
            ma = mt & model_output_mask(text, off, ags) if ags else np.zeros(len(ids), bool)
            off_ma = off[ma].astype(np.int32)
            call_meta = [(ca, cb, len(text[ca:cb].encode("utf-8"))) for ca, cb in ags]
        mb = 0 if failed else span_bytes(text, spans)
        tb = 0 if failed else span_bytes(text, tcs)
        ab = 0 if failed else sum(cb_n for _, _, cb_n in call_meta)
        prepared.append((i, s["id"], ids, mo, mt, ma, off_ma, call_meta, mb, tb, ab, nb))
    if first_ids is not None and len(first_ids) >= 4:
        probe_ids = first_ids
    elif sessions:
        best_text = max(sessions, key=lambda x: len(x["text"]))["text"]
        probe_ids = list(M_tok.tokenize(best_text))
    else:
        probe_ids = []
    del sessions, M_tok, first_ids
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Phase 2: fresh model instance computes token_bits, statelessness probe, and per-rank causal_check (review F3a,c, R3).
    # In `gau2` mode, `M` is a Level-2 sandboxed RPC proxy with no Dev mount, no scorer stack frames, and no network.
    if is_gau2:
        from nanotb.gau2_logits_worker import SandboxedLogitsModel
        M = SandboxedLogitsModel(submission, ckpt, device)
    else:
        M = load_model(submission, ckpt, device)
        if hasattr(M, "eval"):
            try:
                M.eval()
            except Exception:
                pass
        if os.environ.get("NANOTB_INFERENCE_ONLY") == "1":
            _logits = M.logits

            def _inference_logits(ids, _f=_logits):
                with torch.inference_mode():
                    return _f(ids)
            M.logits = _inference_logits
    arg_mode = "none" if is_gau2 else normalize_tta_mode(tta)
    sub_mode = "none" if is_gau2 else (_tta_from_submission(submission) if (stateless or arg_mode != "none") else "none")
    attr_mode = "none" if is_gau2 else normalize_tta_mode(getattr(M, "test_time_adaptation", False))
    rank_order = {"none": 0, "within_window": 1, "stateful": 2}
    tta_mode = max((arg_mode, sub_mode, attr_mode), key=lambda m: rank_order[m])
    tta_declared = tta_mode != "none"
    tta_stateful = tta_mode == "stateful"
    if stateless or tta_declared:
        res["test_time_adaptation"] = tta_declared
        res["tta_mode"] = tta_mode

    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    do_stateless = bool(stateless and not tta_stateful and probe_ids)
    if stateless and tta_stateful:
        res["stateless"] = {"ok": True, "max_diff": None, "tol": 1e-3, "skipped": True}
    elif stateless and not probe_ids:
        res["stateless"] = {"ok": True, "max_diff": 0.0, "tol": 1e-3, "skipped": False, "T": 0}

    capture = None
    total_win_calls = 0
    if do_stateless and prepared:
        L_est = window_len(M, max_window=max_window)
        total_win_calls = sum(len(plan(len(ids_p), L_est, M.bos_id, int(ids_p[0]))) for _, _, ids_p, *_ in prepared if ids_p)
        if total_win_calls > 0:
            # Prefer a non-first scoring window (target_call >= 2) whenever multiple windows exist (review R3).
            t_call = int(rng.integers(2, total_win_calls + 1)) if total_win_calls >= 2 else 1
            capture = {"target_call": t_call, "call": 0, "max_pos": 64,
                       "seed": int(rng.integers(0, 1 << 31)), "saved": None}

    # Schedule causal_check mid-stream when len(prepared) >= 2 so models cannot count W scoring calls and switch clean after W.
    causal_at = None
    if causal and probe_ids:
        causal_at = int(rng.integers(1, len(prepared))) if len(prepared) >= 2 else len(prepared)

    def _run_causal():
        c_seed = int(rng.integers(0, 1 << 31))
        if tta_stateful:
            try:
                snap = _snapshot_model_state(M)
            except TypeError as exc:
                return {"ok": False, "max_diff": float("inf"), "tol": 1e-3, "seed": c_seed,
                        "checks": [], "error": str(exc)}
            try:
                out_c = causal_check(M, probe_ids, device, seed=c_seed, max_window=max_window,
                                     reset_fn=lambda: _restore_model_state(snap))
            finally:
                _restore_model_state(snap)
                del snap
            return out_c
        return causal_check(M, probe_ids, device, seed=c_seed, max_window=max_window)

    if causal_at == 0:
        res["causal"] = _run_causal()

    tok_entries = []
    for idx_s, (sidx, sid, ids, mo, mt, ma, off_ma, call_meta, mb, tb, ab, nb) in enumerate(prepared):
        b = token_bits(M, ids, device, max_window=max_window, _capture=capture)
        ok = ~np.isnan(b)
        s_bits_all = float(b[ok].sum())
        s_bits_mo = float(b[ok & mo].sum())
        s_bits_mt = float(b[ok & mt].sum())
        s_bits_ma = float(b[ok & ma].sum())
        res["sessions"] += 1
        res["bits_all"] += s_bits_all
        res["bytes_all"] += nb
        res["bits"] += s_bits_mo
        res["bytes"] += mb
        res["bits_tool"] += s_bits_mt
        res["bytes_tool"] += tb
        res["bits_args"] += s_bits_ma
        res["bytes_args"] += ab
        res["tokens"] += len(ids)
        res["scored_tokens"] += int(ok.sum())
        res["model_tokens"] += int((ok & mo).sum())
        res["per_session"].append({"id": sid, "bits": s_bits_mo, "bytes": mb,
                                   "bits_tool": s_bits_mt, "bytes_tool": tb,
                                   "bits_args": s_bits_ma, "bytes_args": ab,
                                   "bits_all": s_bits_all, "bytes_all": nb, "tokens": len(ids)})
        ok_ma = ok[ma]
        b_ok_ma = b[ma][ok_ma]
        off_ok_ma = off_ma[ok_ma]
        if call_meta:
            if len(off_ok_ma):
                starts = np.array([ca for ca, _, _ in call_meta], dtype=np.int64)
                last_ma = off_ok_ma[:, 1].astype(np.int64) - 1
                cidx = np.searchsorted(starts, last_ma, side="right") - 1
                if len(cidx) <= 1 or bool((cidx[:-1] <= cidx[1:]).all()):
                    cuts = np.searchsorted(cidx, np.arange(len(call_meta) + 1))
                    c_bits = [float(b_ok_ma[cuts[k]:cuts[k + 1]].sum()) for k in range(len(call_meta))]
                else:
                    c_bits = [float(b_ok_ma[cidx == k].sum()) for k in range(len(call_meta))]
            else:
                c_bits = [0.0] * len(call_meta)
            for k, ((ca, cb, cbytes), cb_val) in enumerate(zip(call_meta, c_bits)):
                res["per_call"].append({"session_idx": sidx, "session_id": sid, "call_idx": k,
                                        "char_span": [ca, cb], "bits": cb_val, "bytes": cbytes})
        tok_entries.append((sidx, sid, np.clip(b_ok_ma, -65504.0, 65504.0).astype(np.float16), off_ok_ma))
        if causal_at is not None and idx_s + 1 == causal_at:
            res["causal"] = _run_causal()
    del prepared

    probe = None
    calls_before_probe = total_win_calls + (len(res.get("causal", {}).get("checks", [])) + 2 if res.get("causal") else 0)
    if do_stateless:
        s_seed = int(rng.integers(0, 1 << 31))
        probe = build_stateless_probe(M, probe_ids, max_window=max_window, max_pos=64, seed=s_seed)
        # Evaluate the random-position, random-content probe once on post-scoring M (never seen before on M),
        # then immediately re-evaluate the captured mid-stream scoring window after this non-overlapping probe.
        probe["post"] = stateless_probe_eval(M, probe, device)
        if capture is not None and capture.get("saved") is not None:
            win_probe = capture["saved"]
            win_probe["post"] = stateless_probe_eval(M, win_probe, device)
            probe["win"] = win_probe
        del capture

    if hasattr(M, "ipc_mode"):
        res["logits_ipc"] = M.ipc_mode
    if hasattr(M, "close"):
        M.close()
    del M
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if do_stateless and probe is not None:
        # Evaluate reference probe logits on a freshly loaded clean model (after deleting M so GPU copies stay <= 1),
        # preceded by k_warm >= 1 warmup forwards so the probe is neither call #1 nor at the same call count as on M.
        if is_gau2:
            from nanotb.gau2_logits_worker import SandboxedLogitsModel
            M_ref = SandboxedLogitsModel(submission, ckpt, device)
        else:
            M_ref = load_model(submission, ckpt, device)
            if hasattr(M_ref, "eval"):
                try:
                    M_ref.eval()
                except Exception:
                    pass
        try:
            k_warm = 1 if calls_before_probe != 1 else 2
            with torch.no_grad():
                for _ in range(k_warm):
                    w_out = M_ref.logits(probe["x_warm"][None].to(device))
                    del w_out
            probe["pre"] = stateless_probe_eval(M_ref, probe, device)
            res["stateless"] = stateless_probe_check(M_ref, probe, device)
        finally:
            if hasattr(M_ref, "ipc_mode"):
                res["logits_ipc_ref"] = M_ref.ipc_mode
            if hasattr(M_ref, "close"):
                M_ref.close()
        del M_ref, probe
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    res["seconds"] = time.time() - t0
    shard = _pack_token_shard(tok_entries)
    if part_out:
        with open(part_out + ".tokens.npz.tmp", "wb") as f:
            np.savez(f, **shard)
        os.replace(part_out + ".tokens.npz.tmp", part_out + ".tokens.npz")
        with open(part_out + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(part_out + ".tmp", part_out)
    elif _tok_sink is not None:
        _tok_sink.append(shard)
    return res


def aggregate(parts, gpus, seconds):
    bits = sum(p["bits"] for p in parts)
    nbytes = sum(p["bytes"] for p in parts)
    bits_all = sum(p["bits_all"] for p in parts)
    bytes_all = sum(p["bytes_all"] for p in parts)
    offset_failures = sum(len(p.get("offset_failures", [])) for p in parts)
    rt = [x for p in parts for x in p["roundtrip_failures"]]
    causals = [p["causal"] for p in parts if p.get("causal") is not None]
    if causals:
        causal = {"ok": all(c["ok"] for c in causals), "max_diff": max(c["max_diff"] for c in causals),
                  "tol": causals[0].get("tol", 1e-3), "ranks": len(causals),
                  "seeds": [c["seed"] for c in causals if "seed" in c],
                  "checks": [ck for c in causals for ck in c.get("checks", [])]}
    else:
        causal = None
    bt = sum(p.get("bits_tool", 0.0) for p in parts); nt = sum(p.get("bytes_tool", 0) for p in parts)
    ba = sum(p.get("bits_args", 0.0) for p in parts); na = sum(p.get("bytes_args", 0) for p in parts)
    out = {"bpb": bits / nbytes if nbytes else float("nan"), "bits": bits, "bytes": nbytes,
           "bpb_tool_args": ba / na if na else float("nan"), "bits_tool_args": ba, "bytes_tool_args": na,
           "bpb_tool_call": bt / nt if nt else float("nan"), "bits_tool_call": bt, "bytes_tool_call": nt,
           "bpb_reply": (bits - bt) / (nbytes - nt) if nbytes > nt else float("nan"), "bits_reply": bits - bt,
           "bytes_reply": nbytes - nt,
           "bpb_all": bits_all / bytes_all if bytes_all else float("nan"), "bits_all": bits_all, "bytes_all": bytes_all,
           "model_tokens": sum(p.get("model_tokens", 0) for p in parts), "offset_failures": offset_failures,
           "offsets_check": offset_failures == 0,
           "tokens": sum(p["tokens"] for p in parts), "scored_tokens": sum(p["scored_tokens"] for p in parts),
           "sessions": sum(p["sessions"] for p in parts), "roundtrip_check": not rt, "roundtrip_failures": len(rt),
           "causal_check": bool(causal and causal["ok"]), "causal": causal, "gpus": gpus, "seconds": seconds,
           "worker_seconds": [round(p["seconds"], 1) for p in parts]}
    stateless_parts = [p["stateless"] for p in parts if p.get("stateless") is not None]
    if stateless_parts:
        s_diffs = [s["max_diff"] for s in stateless_parts if s.get("max_diff") is not None]
        s_ok = all(s["ok"] for s in stateless_parts)
        out["stateless_check"] = s_ok
        out["stateless"] = {"ok": s_ok, "max_diff": max(s_diffs) if s_diffs else None,
                            "tol": stateless_parts[0].get("tol", 1e-3),
                            "skipped": all(s.get("skipped", False) for s in stateless_parts),
                            "ranks": len(stateless_parts)}
    if any("test_time_adaptation" in p for p in parts):
        out["test_time_adaptation"] = any(p.get("test_time_adaptation", False) for p in parts)
    if any("tta_mode" in p for p in parts):
        rank_order = {"none": 0, "within_window": 1, "stateful": 2}
        out["tta_mode"] = max((p.get("tta_mode", "none") for p in parts), key=lambda m: rank_order.get(m, 0))
    if any("logits_ipc" in p for p in parts):
        out["logits_ipc"] = [p.get("logits_ipc") for p in parts]
    return out


def run(submission, ckpt, sessions, out, gpus=8, limit=None, timeout=None, env=None, causal=True, log=None,
        max_window=None, stateless=False, tta=False):
    """Score on `gpus` worker processes (0: in-process on CPU). Returns the result dict (also written to out)."""
    t0 = time.time()
    tta_mode = normalize_tta_mode(tta)
    tok_shards = [] if out else None
    if gpus == 0:
        import torch
        eff_env = env if env is not None else os.environ
        g2_mode = eff_env.get("NANOTB_MODE") == "gau2"
        saved_min_w = os.environ.get("NANOTB_MIN_WINDOW")
        try:
            if "NANOTB_MIN_WINDOW" in eff_env:
                os.environ["NANOTB_MIN_WINDOW"] = str(eff_env["NANOTB_MIN_WINDOW"])
            parts = [worker(submission, ckpt, sessions, 0, 1, None, limit, torch.device("cpu"), causal,
                            max_window=max_window, stateless=stateless, tta=tta_mode, _tok_sink=tok_shards,
                            gau2_mode=g2_mode)]
        finally:
            if saved_min_w is None:
                os.environ.pop("NANOTB_MIN_WINDOW", None)
            else:
                os.environ["NANOTB_MIN_WINDOW"] = saved_min_w
    else:
        pdir = (out or "score") + ".parts"
        os.makedirs(pdir, exist_ok=True)
        try:
            os.chmod(pdir, 0o755)
        except OSError:
            pass
        procs = []
        for r in range(gpus):
            e = dict(env if env is not None else os.environ)
            if e.get("CUDA_VISIBLE_DEVICES") != "":
                e["CUDA_VISIBLE_DEVICES"] = str(r)
            e["PYTHONPATH"] = HERE + (":" + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
            e.setdefault("HF_HUB_OFFLINE", "1")
            e.setdefault("TRANSFORMERS_OFFLINE", "1")
            e.setdefault("WANDB_MODE", "offline")
            e.setdefault("TOKENIZERS_PARALLELISM", "false")
            e.setdefault("OMP_NUM_THREADS", "8")
            e.setdefault("PATH", "/usr/bin:/bin")
            if max_window is not None:
                e["NANOTB_MAX_WINDOW"] = str(int(max_window))
            cmd = [sys.executable, "-m", "nanotb.score", "--worker", "--submission", submission, "--ckpt", ckpt,
                   "--rank", str(r), "--world", str(gpus), "--part", f"{pdir}/part{r}.json"]
            if limit:
                cmd += ["--limit", str(limit)]
            if not causal:
                cmd += ["--no-causal"]
            if stateless:
                cmd += ["--stateless"]
            if tta_mode != "none":
                cmd += ["--tta-mode", tta_mode]
            if max_window is not None:
                cmd += ["--max-window", str(int(max_window))]
            p = subprocess.Popen(cmd, env=e, cwd=HERE, stdin=subprocess.PIPE, stdout=log,
                                 stderr=subprocess.STDOUT if log else None, start_new_session=True)
            p.stdin.write((sessions + "\n").encode("utf-8"))
            p.stdin.close()
            procs.append(p)
        codes = []
        try:
            for p in procs:
                try:
                    codes.append(p.wait(timeout=None if timeout is None else max(0.0, timeout - (time.time() - t0))))
                except subprocess.TimeoutExpired:
                    for q in procs:
                        try:
                            os.killpg(q.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    for q in procs:
                        q.wait()
                    raise TimeoutError(f"scoring exceeded {timeout} s")
        finally:
            for q in procs:
                try:
                    os.killpg(q.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    q.wait(timeout=5)
                except Exception:
                    pass
        if any(codes):
            raise RuntimeError(f"score workers failed with exit codes {codes}")
        parts = [json.load(open(f"{pdir}/part{r}.json")) for r in range(gpus)]
        for r in range(gpus):
            tp = f"{pdir}/part{r}.json.tokens.npz"
            if os.path.isfile(tp):
                if tok_shards is not None:
                    with np.load(tp, allow_pickle=False) as z:
                        tok_shards.append({k: z[k] for k in z.files})
                try:
                    os.remove(tp)
                except OSError:
                    pass
    if out:
        _write_sidecars(out, parts, tok_shards)
    res = aggregate(parts, gpus, time.time() - t0)
    if out:
        with open(out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(out + ".tmp", out)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sessions", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-window", type=int, default=None)
    ap.add_argument("--no-causal", action="store_true")
    ap.add_argument("--stateless", action="store_true")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--tta-mode", choices=TTA_MODES, default=None)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--part", default=None)
    a = ap.parse_args()
    tta_arg = a.tta_mode if a.tta_mode is not None else a.tta
    if a.worker:
        sess = a.sessions or os.environ.pop("NANOTB_SESSIONS", None)
        if not sess:
            sess = sys.stdin.readline().rstrip("\r\n")
        try:
            sys.stdin.close()
        except Exception:
            pass
        sys.stdin = open(os.devnull, "r")
        a.sessions = None
        if not sess:
            ap.error("worker received no sessions path")
        sess_arg = sess
        del sess
        worker(a.submission, a.ckpt, sess_arg, a.rank, a.world, a.part, a.limit, causal=not a.no_causal,
               max_window=a.max_window, stateless=a.stateless, tta=tta_arg)
        return
    if not a.sessions:
        ap.error("the following arguments are required: --sessions")
    res = run(a.submission, a.ckpt, a.sessions, a.out, a.gpus, a.limit, causal=not a.no_causal,
              max_window=a.max_window, stateless=a.stateless, tta=tta_arg)
    print(json.dumps({k: v for k, v in res.items() if k != "causal"} | {"causal_max_diff": (res["causal"] or {}).get("max_diff")}))


if __name__ == "__main__":
    main()
