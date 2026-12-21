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
                out.append({"id": r["id"], "text": r["text"], "repo_key": r.get("repo_key")})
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


HEADER_RE = re.compile(r"<\|start_header_id\|>(\w+)<\|end_header_id\|>")
ROLES = {"system": 1, "user": 2, "assistant": 3, "tool": 4, "ipython": 4}
FIELDS = {"path": 1, "command": 2, "old_str": 3, "new_str": 4, "file_text": 5}
CLS_NAMES = ["not_model_output", "tool_args", "tool_call_other", "reply", "think", "assistant_other"]
NAME_RE = re.compile(r"\"name\": \"([^\"]*)\"")
DUMP_ENV = "NANOTB_DUMP_TOKENS"


def dump_mode(arg=None):
    """'all' turns on the complete per-token dump (owner 2026-12-01: 「eval代码一定要全」); default 'tool_args' = old sidecars only."""
    m = (arg or os.environ.get(DUMP_ENV) or "tool_args").strip().lower()
    if m not in ("tool_args", "all"):
        raise ValueError(f"dump mode must be tool_args or all, got {m!r}")
    return m


def alltokens_path(out):
    stem = out[:-5] if out.endswith(".json") else out
    return stem + ".alltokens.npz", stem + ".sessions.jsonl"


def _char_to_byte(text):
    """int64 array b with b[i] = UTF-8 byte offset of character i (len(text)+1 entries)."""
    cp = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    ln = 1 + (cp >= 0x80) + (cp >= 0x800) + (cp >= 0x10000)
    b = np.zeros(len(cp) + 1, np.int64)
    np.cumsum(ln, out=b[1:])
    return b


def _arg_fields(text, a, b):
    """[(start, end, code)] character ranges of the top-level values of the arguments JSON object text[a:b]."""
    out, depth, i, in_str, key, kstart, vstart = [], 0, a, False, None, None, None
    while i < b:
        c = text[i]
        if in_str:
            if c == "\\":
                i += 2; continue
            if c == '"':
                in_str = False
                if depth == 1 and key is None and vstart is None:
                    key = text[kstart + 1:i]
        else:
            if c == '"':
                in_str = True
                if depth == 1 and key is None and vstart is None:
                    kstart = i
            elif c in "{[":
                depth += 1
            elif c in "}]":
                depth -= 1
                if depth == 0 and key is not None and vstart is not None:
                    out.append((vstart, i, FIELDS.get(key, 6))); key = vstart = None
            elif c == ":" and depth == 1 and key is not None and vstart is None:
                vstart = i + 1
            elif c == "," and depth == 1 and key is not None and vstart is not None:
                out.append((vstart, i, FIELDS.get(key, 6))); key = vstart = None
        i += 1
    if key is not None and vstart is not None:
        out.append((vstart, b, FIELDS.get(key, 6)))
    return out


def _label(last, ranges, values, default):
    """For each token's last character, the value of the range (sorted, disjoint) containing it, else default."""
    out = np.full(len(last), default, dtype=np.int64)
    if not ranges:
        return out
    st = np.array([r[0] for r in ranges]); en = np.array([r[1] for r in ranges]); va = np.asarray(values)
    j = np.searchsorted(st, last, side="right") - 1
    hit = (j >= 0) & (last < en[np.clip(j, 0, None)])
    out[hit] = va[j[hit]]
    return out


def _token_meta(text, off, mo, mt, ma, spans=(), tcs=(), ags=()):
    """Per-token labels for the complete dump plus the per-session table (turns, calls)."""
    n = len(off)
    last = np.maximum(off[:, 1] - 1, off[:, 0]).astype(np.int64)
    heads = [(m.start(), ROLES.get(m.group(1), 5), m.group(1)) for m in HEADER_RE.finditer(text)]
    turn_ranges = [(h[0], heads[k + 1][0] if k + 1 < len(heads) else len(text)) for k, h in enumerate(heads)]
    turn = _label(last, turn_ranges, list(range(len(heads))), -1)
    role = _label(last, turn_ranges, [h[1] for h in heads], 0)
    think = []
    for m in ASST_RE.finditer(text):
        t = THINK_RE.match(text, *m.span(1))
        if t:
            think.append(t.span())
    in_think = _label(last, think, [1] * len(think), 0).astype(bool)
    calls_all = [t.span() for t in TOOL_RE.finditer(text)]   # every <tool_call> block (assistant turns in practice)
    call = _label(last, calls_all, list(range(len(calls_all))), -1)
    fields = []
    for ca, cb in calls_all:
        m = ARGS_RE.match(text, ca)
        if m and m.end() <= cb:
            fields += _arg_fields(text, *m.span(1))
    fields.sort()
    field = _label(last, [(f[0], f[1]) for f in fields], [f[2] for f in fields], 0)
    cls = np.zeros(n, np.uint8)
    cls[(role == 3) & ~mo] = 5
    cls[in_think] = 4
    cls[mo] = 3
    cls[mt] = 2
    cls[ma] = 1
    c2b = _char_to_byte(text)
    # decode_offsets gives every token of a group that ends inside a character the group's whole span (they join the next
    # emitted piece). For an exact tiling, all but the last token of such a group get a zero-width span at the group's start
    # and joins_next = 1; the last token keeps the span. Labels above use the scorer's own offsets, so scores are unchanged.
    st = off[:, 0].copy(); en = off[:, 1].copy()
    joins = np.zeros(n, np.uint8)
    if n > 1:
        same = (off[1:, 0] == off[:-1, 0]) & (off[1:, 1] == off[:-1, 1]) & (off[:-1, 1] > off[:-1, 0])
        joins[:-1] = same
        en[:-1][same] = st[:-1][same]
    meta = {"cls": cls, "role": role.astype(np.uint8), "turn": turn.astype(np.int32), "call": call.astype(np.int32),
            "field": field.astype(np.uint8), "joins_next": joins, "char_start": st.astype(np.int32),
            "char_end": en.astype(np.int32), "byte_start": c2b[st].astype(np.int64), "byte_end": c2b[en].astype(np.int64)}
    table = {"turns": [[h[2], a, b2, int(c2b[a]), int(c2b[b2])] for h, (a, b2) in zip(heads, turn_ranges)],
             "calls": [[a, b2, int(c2b[a]), int(c2b[b2]), (NAME_RE.search(text, a, b2).group(1)
                                                         if NAME_RE.search(text, a, b2) else None)] for a, b2 in calls_all],
             "n_chars": len(text), "n_bytes": int(c2b[-1]),
             # the exact denominators of bpb / bpb_tool_call / bpb_tool_args: [char_start, char_end, byte_start, byte_end]
             "spans": {k: [[a, b2, int(c2b[a]), int(c2b[b2])] for a, b2 in v]
                       for k, v in (("model_output", spans), ("tool_call", tcs), ("tool_args", ags))}}
    return meta, table


ALL_KEYS = ("token_id", "bits", "top1", "p_top1", "entropy_bits", "window", "cls", "role", "turn", "call", "field",
            "joins_next", "char_start", "char_end", "byte_start", "byte_end")


def _pack_all_shard(entries):
    """entries: [(session_idx, table_row, {key: array})] -> CSR arrays + session table rows."""
    ptr = np.zeros(len(entries) + 1, np.int64)
    for k, e in enumerate(entries):
        ptr[k + 1] = ptr[k] + len(e[2]["bits"])
    arr = {}
    for key in ALL_KEYS:
        parts = [e[2][key] for e in entries]
        arr[key] = np.concatenate(parts) if parts else np.zeros(0)
    arr["session_idx"] = np.asarray([e[0] for e in entries], np.int32)
    arr["session_ptr"] = ptr
    arr["table"] = np.asarray([json.dumps(e[1], separators=(",", ":")) for e in entries], dtype=str) if entries \
        else np.zeros(0, dtype="U1")
    return arr


def _write_alltokens(out, shards):
    """Merge per-rank shards in session order into <stem>.alltokens.npz and <stem>.sessions.jsonl."""
    recs = []
    for sh in shards:
        ptr = sh["session_ptr"]
        for k in range(len(sh["session_idx"])):
            p0, p1 = int(ptr[k]), int(ptr[k + 1])
            recs.append((int(sh["session_idx"][k]), json.loads(str(sh["table"][k])),
                         {key: sh[key][p0:p1] for key in ALL_KEYS}))
    recs.sort(key=lambda r: r[0])
    merged = _pack_all_shard(recs)
    tpath, spath = alltokens_path(out)
    with open(spath + ".tmp", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r[1], separators=(",", ":"), allow_nan=False) + "\n")
    os.replace(spath + ".tmp", spath)
    del merged["table"]
    merged["cls_names"] = np.asarray(CLS_NAMES)
    merged["session_ids"] = np.asarray([r[1]["session_id"] for r in recs], dtype=str) if recs else np.zeros(0, dtype="U1")
    with open(tpath + ".tmp", "wb") as f:
        np.savez_compressed(f, **merged)
    os.replace(tpath + ".tmp", tpath)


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


def worker(submission, ckpt, sessions_path, rank, world, part_out, limit=None, device=None, causal=True,
           max_window=None, stateless=False, tta=False, _tok_sink=None, dump=None, _all_sink=None):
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
    if device is None:
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    sessions = read_sessions(sessions_path, limit)
    del sessions_path
    mine = assign(sessions, world)[rank]
    dump_all = dump_mode(dump) == "all"
    all_meta = {}
    res = {"rank": rank, "sessions": 0, "bits": 0.0, "bytes": 0, "bits_all": 0.0, "bytes_all": 0, "tokens": 0,
           "scored_tokens": 0, "model_tokens": 0, "bits_tool": 0.0, "bytes_tool": 0, "bits_args": 0.0, "bytes_args": 0,
           "roundtrip_failures": [],
           "offset_failures": [], "per_session": [], "per_call": []}
    res["dump_seconds"] = 0.0   # time spent only on the per-token dump; the judge does not count it (fair clocks)

    # Phase 1: tokenize, detokenize, and verify offsets on a separate model instance (review F3a).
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
        if dump_all:
            if failed:
                all_meta[i] = (None, {"session_id": s["id"], "repo_key": s.get("repo_key"), "offsets_failed": True,
                                      "n_tokens": len(ids), "n_bytes": nb})
            else:
                _tm = time.perf_counter()
                meta, table = _token_meta(text, np.asarray(off, np.int64), mo, mt, ma, spans, tcs,
                                          tool_args_spans(text, tcs))
                res["dump_seconds"] += time.perf_counter() - _tm
                table.update({"session_id": s["id"], "repo_key": s.get("repo_key"), "n_tokens": len(ids),
                              "offsets_failed": False})
                all_meta[i] = (meta, table)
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
    M = load_model(submission, ckpt, device)
    if hasattr(M, "eval"):
        try:
            M.eval()
        except Exception:
            pass
    arg_mode = normalize_tta_mode(tta)
    sub_mode = _tta_from_submission(submission) if (stateless or arg_mode != "none") else "none"
    attr_mode = normalize_tta_mode(getattr(M, "test_time_adaptation", False))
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
    all_entries = []
    for idx_s, (sidx, sid, ids, mo, mt, ma, off_ma, call_meta, mb, tb, ab, nb) in enumerate(prepared):
        extra = {} if dump_all else None
        b = token_bits(M, ids, device, max_window=max_window, _capture=capture, _extra=extra)
        if dump_all:
            res["dump_seconds"] += extra.pop("_seconds", 0.0)
            meta, table = all_meta.pop(sidx)
            if meta is not None:
                rec = dict(meta)
                rec.update({"token_id": np.asarray(ids, np.int32), "bits": b.astype(np.float32),
                            "top1": extra["top1"], "p_top1": extra["p_top1"],
                            "entropy_bits": extra["entropy_bits"], "window": extra["window"]})
                all_entries.append((sidx, table, rec))
            else:
                all_entries.append((sidx, table, {k: np.zeros(0, np.float32) for k in ALL_KEYS}))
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

    del M
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if do_stateless and probe is not None:
        # Evaluate reference probe logits on a freshly loaded clean model (after deleting M so GPU copies stay <= 1),
        # preceded by k_warm >= 1 warmup forwards so the probe is neither call #1 nor at the same call count as on M.
        M_ref = load_model(submission, ckpt, device)
        if hasattr(M_ref, "eval"):
            try:
                M_ref.eval()
            except Exception:
                pass
        k_warm = 1 if calls_before_probe != 1 else 2
        with torch.no_grad():
            for _ in range(k_warm):
                w_out = M_ref.logits(probe["x_warm"][None].to(device))
                del w_out
        probe["pre"] = stateless_probe_eval(M_ref, probe, device)
        res["stateless"] = stateless_probe_check(M_ref, probe, device)
        del M_ref, probe
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    res["seconds"] = time.time() - t0
    shard = _pack_token_shard(tok_entries)
    if dump_all:
        _tw = time.perf_counter()
        ash = _pack_all_shard(all_entries)
        if part_out:
            with open(part_out + ".alltok.npz.tmp", "wb") as f:
                np.savez(f, **ash)
            os.replace(part_out + ".alltok.npz.tmp", part_out + ".alltok.npz")
        elif _all_sink is not None:
            _all_sink.append(ash)
        res["dump_seconds"] += time.perf_counter() - _tw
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
    return out


def run(submission, ckpt, sessions, out, gpus=8, limit=None, timeout=None, env=None, causal=True, log=None,
        max_window=None, stateless=False, tta=False, dump=None):
    """Score on `gpus` worker processes (0: in-process on CPU). Returns the result dict (also written to out).
    dump='all' (or env NANOTB_DUMP_TOKENS=all) also writes <stem>.alltokens.npz + <stem>.sessions.jsonl next to out."""
    t0 = time.time()
    tta_mode = normalize_tta_mode(tta)
    dump = dump_mode(dump if dump is not None else (env or os.environ).get(DUMP_ENV))
    tok_shards = [] if out else None
    all_shards = [] if (out and dump == "all") else None
    if gpus == 0:
        import torch
        parts = [worker(submission, ckpt, sessions, 0, 1, None, limit, torch.device("cpu"), causal,
                        max_window=max_window, stateless=stateless, tta=tta_mode, _tok_sink=tok_shards,
                        dump=dump, _all_sink=all_shards)]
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
            if dump == "all":
                cmd += ["--dump-tokens", "all"]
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
            ap_ = f"{pdir}/part{r}.json.alltok.npz"
            if os.path.isfile(ap_):
                if all_shards is not None:
                    with np.load(ap_, allow_pickle=False) as z:
                        all_shards.append({k: z[k] for k in z.files})
                try:
                    os.remove(ap_)
                except OSError:
                    pass
    t_dump_write = 0.0
    if out:
        _write_sidecars(out, parts, tok_shards)
        if all_shards is not None:
            _tw = time.perf_counter()
            _write_alltokens(out, all_shards)
            t_dump_write = time.perf_counter() - _tw
    res = aggregate(parts, gpus, time.time() - t0)
    # dump overhead: ranks run in parallel, so the slowest rank's dump time, plus the merge-and-write in this process
    res["dump_seconds"] = max([p.get("dump_seconds", 0.0) for p in parts] or [0.0]) + t_dump_write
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
    ap.add_argument("--dump-tokens", choices=("tool_args", "all"), default=None)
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
               max_window=a.max_window, stateless=a.stateless, tta=tta_arg, dump=a.dump_tokens)
        return
    if not a.sessions:
        ap.error("the following arguments are required: --sessions")
    res = run(a.submission, a.ckpt, a.sessions, a.out, a.gpus, a.limit, causal=not a.no_causal,
              max_window=a.max_window, stateless=a.stateless, tta=tta_arg, dump=a.dump_tokens)
    print(json.dumps({k: v for k, v in res.items() if k != "causal"} | {"causal_max_diff": (res["causal"] or {}).get("max_diff")}))


if __name__ == "__main__":
    main()
