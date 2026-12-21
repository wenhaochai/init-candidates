"""The nanotb training clock (spec 8.2). Only time between start() and stop() counts as training time.

    from nanotb import clock
    clock.init(out_dir)              # optional: else $NANOTB_OUT, else the --out argument of the command line
    while True:
        clock.start()                # before each optimizer step (synchronizes CUDA)
        ...forward, backward, optimizer step...
        if not clock.stop():         # after the step; False once the clocked total reaches the budget
            break

Budget: 900 s, or $NANOTB_TRAIN_SECONDS. In `--mode speedrun` (`NANOTB_MODE=speedrun`), the judge sets
$NANOTB_TRAIN_SECONDS only when the submission declares `{"seconds": T}` in `budget.json`; without `"seconds"`,
`budget_seconds()` returns the finite default cap ($NANOTB_BUDGET_SECONDS / $NANOTB_DEFAULT_BUDGET, 9000 s by default)
so schedule arithmetic such as `round(clock.budget_seconds() * 0.98 / dt)` never overflows on `inf`. Rank 0 measures
each step (CUDA synchronized at start and stop) and broadcasts its decision, so every rank stops after the same step.
The step that crosses the budget is the last one; the judge allows the total to exceed the budget by at most that one step.

Rank 0 writes <out>/clock.jsonl: a header {"event": "init", budget, clock_sha256, world_size}, one line per step
{"step", "t0" (s since init, start of the step), "dt" (s), "total" (s)}, and {"event": "end", ...} when stop() first
returns False. Time outside start/stop (compile warm-up, evaluation, checkpointing) is not counted, and must not
train the weights that are saved: warm-up steps that update the model have to be undone before the clocked loop.
"""
import hashlib
import json
import math
import os
import sys
import time

DEFAULT_SECONDS = 900.0
SPEEDRUN_DEFAULT_SECONDS = 9000.0

_S = None


def budget_seconds():
    if "NANOTB_TRAIN_SECONDS" in os.environ:
        return float(os.environ["NANOTB_TRAIN_SECONDS"])
    if os.environ.get("NANOTB_MODE") == "speedrun":
        for k in ("NANOTB_BUDGET_SECONDS", "NANOTB_DEFAULT_BUDGET"):
            if k in os.environ:
                v = float(os.environ[k])
                if math.isfinite(v) and v > 0:
                    return v
        return SPEEDRUN_DEFAULT_SECONDS
    return DEFAULT_SECONDS


def _out_from_argv():
    argv = sys.argv
    for i, a in enumerate(argv):
        if a == "--out" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--out="):
            return a.split("=", 1)[1]
    return None


def _dist():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist
    except Exception:
        pass
    return None


def _sync():
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
    except Exception:
        pass


def _rank():
    d = _dist()
    if d is not None:
        return d.get_rank()
    return int(os.environ.get("RANK", "0"))


class _State:
    def __init__(self, out_dir):
        self.out = out_dir
        self.budget = budget_seconds()
        self.t_init = time.perf_counter()
        self.t_start = None
        self.total = 0.0
        self.step = 0
        self.done = False
        self.rank = _rank()
        self.f = None
        if self.rank == 0 and out_dir:
            os.makedirs(out_dir, exist_ok=True)
            self.f = open(os.path.join(out_dir, "clock.jsonl"), "w", buffering=1)
            src = open(os.path.abspath(__file__), "rb").read()
            d = _dist()
            self._write({"event": "init", "budget": self.budget if math.isfinite(self.budget) else None,
                         "clock_sha256": hashlib.sha256(src).hexdigest(),
                         "clock_path": os.path.abspath(__file__), "world_size": d.get_world_size() if d else 1,
                         "unix_time": time.time()})

    def _write(self, rec):
        if self.f is not None:
            self.f.write(json.dumps(rec) + "\n")


def init(out_dir=None):
    """Start the clock's record. Called by the first start() if not called before."""
    global _S
    if _S is None:
        _S = _State(out_dir or os.environ.get("NANOTB_OUT") or _out_from_argv())
    return _S


def start():
    s = init()
    if s.t_start is not None:
        raise RuntimeError("nanotb.clock.start() called twice without stop()")
    if s.done:
        raise RuntimeError("nanotb.clock: the training budget is spent; training must end")
    _sync()
    s.t_start = time.perf_counter()


def stop():
    """End the step. Returns True while the clocked total is below the budget, False from the step that reaches it."""
    s = init()
    if s.t_start is None:
        raise RuntimeError("nanotb.clock.stop() called without start()")
    _sync()
    t1 = time.perf_counter()
    dt = t1 - s.t_start
    t0 = s.t_start - s.t_init
    s.t_start = None
    s.step += 1
    s.total += dt
    go = s.total < s.budget
    d = _dist()
    if d is not None and d.get_world_size() > 1:   # rank 0 decides, every rank follows
        import torch
        dev = torch.device("cuda", torch.cuda.current_device()) if d.get_backend() == "nccl" else torch.device("cpu")
        flag = torch.tensor([1 if go else 0], dtype=torch.int32, device=dev)
        d.broadcast(flag, src=0)
        go = bool(flag.item())
    if s.rank == 0:
        s._write({"step": s.step, "t0": round(t0, 6), "dt": round(dt, 6), "total": round(s.total, 6)})
        if not go:
            s._write({"event": "end", "steps": s.step, "total": round(s.total, 6), "last_dt": round(dt, 6),
                      "unix_time": time.time()})
    if not go:
        s.done = True
    return go


def total():
    return init().total


def steps():
    return init().step


def read(path):
    """Parse a clock.jsonl: {budget, steps, total, last_dt, clocked_span, ended, clock_sha256, world_size}."""
    head, steps_, end = None, [], None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("event") == "init":
                head = r
            elif r.get("event") == "end":
                end = r
            else:
                steps_.append(r)
    last = steps_[-1] if steps_ else None
    return {"budget": head and head["budget"], "clock_sha256": head and head.get("clock_sha256"),
            "world_size": head and head.get("world_size"), "steps": len(steps_),
            "total": last["total"] if last else 0.0, "last_dt": last["dt"] if last else 0.0,
            "loop_span": (last["t0"] + last["dt"] - steps_[0]["t0"]) if last else 0.0, "ended": end is not None}


def source_sha256():
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
