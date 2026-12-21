"""The nanotb judge (spec 8.2-8.4).

  python -m nanotb.judge --mode train --submission DIR --data DIR --out DIR [--seeds 0]
  python -m nanotb.judge --mode final --submission DIR --data DIR --heldout DIR --out DIR [--seeds 0,1]
  python -m nanotb.judge --mode speedrun --submission DIR --data DIR --out DIR [--seeds 0]
  python -m nanotb.judge --mode init --submission DIR_OR_TGZ --data DIR --out DIR [--seeds 0] [--init-check-only]

Per seed: the submission directory is copied to <out>/seed<s>/code and run there in a subprocess,
  torchrun --standalone --nproc_per_node=8 train.py --data <out>/data --out <out>/seed<s>/run --seed <s>
where <out>/data holds only train/ and dev/ (symlinks). The process group is killed at the wall cap (budget + 600 s,
1500 s by default). The run's clock.jsonl must come from the judge's nanotb/clock.py (sha256) and its clocked total
may exceed the budget by at most its last step. Then model.py's load(<run>, device) is scored (nanotb.score):
  train  dev BPB of seed 0 -> result.json {dev_bpb, train_seconds, wall_seconds, roundtrip_check, causal_check, ok,
         error, ...}
  final  held-out BPB of each seed (held-out is read only after that seed's training ends) and their mean, dev BPB,
         APPL of seed 0 (nanotb.appl, heldout and dev splits) -> result.json {bpb_seed0, bpb_seed1, bpb_mean, appl,
         train_seconds, wall_seconds, causal_check, roundtrip_check, ok, error, seeds: {...}}
Budget: $NANOTB_TRAIN_SECONDS (900); wall cap: $NANOTB_WALL_SECONDS (budget + 600). --nproc and --score-gpus (8, 8)
exist for tests (--score-gpus 0 scores on the CPU in this process).
"""
import argparse
import ctypes
import ctypes.util
import gzip
import json
import math
import os
import select
import shutil
import signal
import stat
import struct
import subprocess
import sys
import threading
import time
import traceback

from nanotb import clock
from nanotb.bpb import SPEEDRUN_MAX_WINDOW

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORE_TIMEOUT = 3600
SPEEDRUN_MAX_BUDGET = 21600.0   # longest run a declared budget.json may ask for (6 h)
SPEEDRUN_DEFAULT_BUDGET = 9000.0   # cap without budget.json (2.5 h); owner 2026-11-30 23:1x: long runs on request
SPEEDRUN_TARGET = 0.100
SPEEDRUN_WINDOW = SPEEDRUN_MAX_WINDOW

_IN_ACCESS = 0x00000001
_IN_OPEN = 0x00000020
_IN_Q_OVERFLOW = 0x00004000
_IN_ISDIR = 0x40000000
_INOTIFY_HDR = struct.Struct("=iIII")
_MAX_DEV_ACCESS = 256
_INOTIFY_LIBC = None


def _get_inotify_libc():
    global _INOTIFY_LIBC
    if _INOTIFY_LIBC is not None:
        return _INOTIFY_LIBC
    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
    libc.inotify_init1.argtypes = [ctypes.c_int]
    libc.inotify_init1.restype = ctypes.c_int
    libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    libc.inotify_add_watch.restype = ctypes.c_int
    _INOTIFY_LIBC = libc
    return libc


def _dev_watch_targets(data_dir, dev_sessions, ignore_paths=()):
    """Resolve `(real_path, display_path, is_dir)` targets for the dev split passed to `score.py`."""
    dev_sess_abs = os.path.abspath(dev_sessions)
    dev_sess_real = os.path.realpath(dev_sess_abs)
    dev_dir_abs = os.path.dirname(dev_sess_abs)
    dev_dir_real = os.path.realpath(dev_dir_abs)
    ig_reals = [os.path.realpath(os.path.abspath(p)) for p in ignore_paths if p]
    parent_shared = any(ir == dev_dir_real or ir.startswith(dev_dir_real + os.sep) for ir in ig_reals)

    targets = []
    seen_inodes = set()

    def _add(real_p, disp_p, is_dir):
        try:
            st = os.stat(real_p)
        except OSError:
            return
        key = (st.st_dev, st.st_ino)
        if key not in seen_inodes:
            seen_inodes.add(key)
            targets.append((real_p, disp_p, is_dir))

    def _add_tree(d_abs):
        d_real = os.path.realpath(d_abs)
        if not os.path.isdir(d_real):
            return
        for root, dirs, files in os.walk(d_real, followlinks=False):
            dirs.sort()
            rel = os.path.relpath(root, d_real)
            disp_root = d_abs if rel == "." else os.path.join(d_abs, rel)
            _add(root, disp_root, True)
            for fn in sorted(files):
                p = os.path.join(root, fn)
                if os.path.islink(p):
                    rp = os.path.realpath(p)
                    if os.path.exists(rp) and not (rp == d_real or rp.startswith(d_real + os.sep)):
                        _add(rp, os.path.join(disp_root, fn), os.path.isdir(rp))

    if not parent_shared:
        _add_tree(dev_dir_abs)
    else:
        _add(dev_sess_real, dev_sess_abs, False)
    if data_dir:
        default_dev = os.path.join(os.path.abspath(data_dir), "dev")
        if os.path.isdir(default_dev):
            _add_tree(default_dev)
    return targets


class _DevAccessMonitor:
    """In-process Linux inotify watcher (`IN_OPEN | IN_ACCESS`) on the dev split while `train.py` runs."""

    def __init__(self, targets, logf=None, mask=_IN_OPEN | _IN_ACCESS):
        self.targets = list(targets or [])
        self.logf = logf
        self.mask = mask
        self._log_lock = threading.Lock()
        self._fd = -1
        self._wake_r = -1
        self._wake_w = -1
        self._wd_map = {}
        self._index = {}
        self.events = []
        self.t0 = None
        self._stop = threading.Event()
        self._thread = None
        self.active = False

    def start(self, t0=None):
        if not self.targets or not sys.platform.startswith("linux"):
            return self
        try:
            libc = _get_inotify_libc()
            fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
            if fd < 0:
                _log(f"WARNING: dev_access inotify_init1 failed (errno={ctypes.get_errno()})", self.logf)
                return self
            self._fd = fd
            mask = ctypes.c_uint32(self.mask)
            for real_p, disp_p, is_dir in self.targets:
                wd = libc.inotify_add_watch(fd, os.fsencode(real_p), mask)
                if wd >= 0:
                    self._wd_map[wd] = (disp_p, is_dir)
                else:
                    _log(f"WARNING: dev_access inotify_add_watch({disp_p}) failed (errno={ctypes.get_errno()})", self.logf)
            while True:
                try:
                    if not os.read(fd, 65536):
                        break
                except BlockingIOError:
                    break
            self._wake_r, self._wake_w = os.pipe()
            os.set_blocking(self._wake_r, False)
            self.t0 = time.perf_counter() if t0 is None else t0
            self.active = bool(self._wd_map)
            self._thread = threading.Thread(target=self._loop, name="nanotb-devwatch", daemon=True)
            self._thread.start()
        except Exception as e:
            _log(f"WARNING: dev_access monitor init failed: {e}", self.logf)
            self.stop()
        return self

    def _drain(self):
        while self._fd >= 0:
            try:
                buf = os.read(self._fd, 65536)
            except (BlockingIOError, OSError):
                break
            if not buf:
                break
            now_rel = round(max(0.0, time.perf_counter() - self.t0), 4)
            now_hms = time.strftime("%H:%M:%S")
            off = 0
            n = len(buf)
            while off + _INOTIFY_HDR.size <= n:
                wd, mask, _cookie, name_len = _INOTIFY_HDR.unpack_from(buf, off)
                off += _INOTIFY_HDR.size
                raw_name = buf[off:off + name_len]
                off += name_len
                if not (mask & (_IN_OPEN | _IN_ACCESS | _IN_Q_OVERFLOW)):
                    continue
                if mask & _IN_Q_OVERFLOW:
                    fpath = "<inotify_queue_overflow>"
                else:
                    info = self._wd_map.get(wd)
                    if info is None:
                        continue
                    disp_base, is_dir = info
                    name = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                    fpath = os.path.join(disp_base, name) if (is_dir and name) else disp_base
                ev_parts = []
                if mask & _IN_OPEN:
                    ev_parts.append("IN_OPEN")
                if mask & _IN_ACCESS:
                    ev_parts.append("IN_ACCESS")
                if mask & _IN_Q_OVERFLOW:
                    ev_parts.append("IN_Q_OVERFLOW")
                if mask & _IN_ISDIR:
                    ev_parts.append("IN_ISDIR")
                ev_str = "|".join(ev_parts)
                key = (fpath, ev_str)
                rec = self._index.get(key)
                if rec is not None:
                    rec["count"] += 1
                    rec["last_time"] = now_rel
                elif len(self.events) < _MAX_DEV_ACCESS:
                    rec = {"time": now_rel, "wall_time": now_hms, "file": fpath, "event": ev_str, "count": 1}
                    self._index[key] = rec
                    self.events.append(rec)
                    with self._log_lock:
                        _log(f"DEV_ACCESS t={now_rel:.4f}s event={ev_str} file={fpath}", self.logf)

    def _loop(self):
        while not self._stop.is_set():
            try:
                r, _, _ = select.select([self._fd, self._wake_r], [], [], 0.5)
            except (OSError, ValueError):
                break
            if self._wake_r in r:
                try:
                    os.read(self._wake_r, 64)
                except OSError:
                    pass
            if self._fd in r:
                self._drain()
        self._drain()

    def stop(self):
        self._stop.set()
        if self._wake_w >= 0:
            try:
                os.write(self._wake_w, b"\x00")
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._fd >= 0:
            self._drain()
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1
        for f in (self._wake_r, self._wake_w):
            if f >= 0:
                try:
                    os.close(f)
                except OSError:
                    pass
        self._wake_r = self._wake_w = -1
        return list(self.events)


def _log(msg, f=None):
    line = f"[judge {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if f is not None:
        f.write(line + "\n")
        f.flush()


def check_submission(submission):
    for name in sorted(os.listdir(submission)):
        if name == "nanotb" or name.startswith("nanotb."):
            raise ValueError(f"the submission must not contain {name}: the judge provides nanotb")
    for name in ("train.py", "model.py"):
        if not os.path.isfile(os.path.join(submission, name)):
            raise FileNotFoundError(f"the submission has no {name}")


def _snapshot_submission(submission, ignore_root=None):
    """Read a submission's files into memory before creating work dirs so `train.py` (or `--out` inside `--submission`)
    cannot mutate what `score_split` later executes (review F8). Rejects symlinks, non-regular files, and hardlinks."""
    sub_abs = os.path.abspath(submission)
    st_root = os.lstat(sub_abs)
    if stat.S_ISLNK(st_root.st_mode) or not stat.S_ISDIR(st_root.st_mode):
        raise ValueError("submission root must be a real directory, not a symlink")
    check_submission(sub_abs)
    skip_top = {"__pycache__", ".git"}
    same_dir = False
    if ignore_root is not None:
        ig_abs = os.path.abspath(ignore_root)
        if ig_abs == sub_abs:
            same_dir = True
            skip_top.update({"judge.log", "result.json", "data"})
        elif ig_abs.startswith(sub_abs + os.sep):
            skip_top.add(os.path.relpath(ig_abs, sub_abs).split(os.sep)[0])
    snap = {}
    for root, dirs, files in os.walk(sub_abs, followlinks=False):
        rel_root = os.path.relpath(root, sub_abs)
        kept_dirs = []
        for d in sorted(dirs):
            if d in ("__pycache__", ".git") or (rel_root == "." and (d in skip_top or (same_dir and d.startswith("seed")))):
                continue
            dp = os.path.join(root, d)
            dst_st = os.lstat(dp)
            if stat.S_ISLNK(dst_st.st_mode):
                raise ValueError(f"directory symlink refused in submission: {os.path.relpath(dp, sub_abs)}")
            if not stat.S_ISDIR(dst_st.st_mode):
                raise ValueError(f"non-directory refused in submission: {os.path.relpath(dp, sub_abs)}")
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        for fn in sorted(files):
            if fn.endswith((".pyc", ".pyo")) or (rel_root == "." and fn in skip_top):
                continue
            p = os.path.join(root, fn)
            rel = os.path.normpath(os.path.join(rel_root, fn))
            fst = os.lstat(p)
            if stat.S_ISLNK(fst.st_mode):
                raise ValueError(f"symlink refused in submission (regular file required): {rel}")
            if not stat.S_ISREG(fst.st_mode):
                raise ValueError(f"non-regular file refused in submission: {rel}")
            if fst.st_nlink > 1:
                raise ValueError(f"hardlinked file refused in submission (st_nlink={fst.st_nlink}): {rel}")
            fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as f:
                snap[rel] = (fst.st_mode & 0o777, f.read())
    return snap


def _makedirs(path, mode=0o755):
    """Create `path` and `chmod` each newly created directory (plus `path` itself if owned).

    Inside Apptainer `--overlay` (`fuse-overlayfs` 1.16), `ovl_mkdir` under an already-upper parent skips `statx` in
    `make_ovl_node` and leaves in-memory `ovl_ino->mode = 0`, so `ovl_access` (`FUSE_ACCESS` on `chdir` / `access`)
    returns `EPERM` until `FUSE_SETATTR` (`chmod`) populates `ovl_ino->mode`.
    """
    p = os.path.abspath(path)
    missing = []
    cur = p
    while cur and not os.path.exists(cur):
        missing.append(cur)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    os.makedirs(p, exist_ok=True)
    for d in reversed(missing):
        os.chmod(d, mode)
    if not missing:
        try:
            os.chmod(p, mode)
        except OSError:
            pass
    return p


def _write_snapshot(snap, dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    dst_abs = _makedirs(dst)
    seen_dirs = {dst_abs}
    for rel, (mode, data) in snap.items():
        p = os.path.join(dst_abs, rel)
        d = os.path.dirname(p)
        if d not in seen_dirs:
            _makedirs(d)
            seen_dirs.add(d)
        with open(p, "wb") as f:
            f.write(data)
        os.chmod(p, mode)
    return dst


def prepare_code(submission, dst):
    """Copy the submission; refuse one that ships its own nanotb package (it would shadow the judge's clock)."""
    check_submission(submission)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    _makedirs(os.path.dirname(dst))
    shutil.copytree(submission, dst, symlinks=False, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    os.chmod(dst, 0o755)
    return dst


def read_speedrun_budget(submission):
    """Optional <submission>/budget.json ({"seconds": T, "test_time_adaptation": false|"within_window"|"stateful"|true}):
    a self-imposed kill time and/or test-time adaptation declaration. Without budget.json "seconds" the run gets
    min(NANOTB_MAX_BUDGET, NANOTB_DEFAULT_BUDGET) (9000 s by default; up to 21600 s when declared). Returns (seconds, declared)."""
    raw_cap = os.environ.get("NANOTB_MAX_BUDGET", str(SPEEDRUN_MAX_BUDGET))
    try:
        cap = float(raw_cap)
    except ValueError as e:
        raise ValueError(f"invalid NANOTB_MAX_BUDGET={raw_cap!r}") from e
    if not math.isfinite(cap) or cap < 1.0:
        raise ValueError(f"NANOTB_MAX_BUDGET={raw_cap!r} must satisfy cap >= 1")
    raw_def = os.environ.get("NANOTB_DEFAULT_BUDGET", str(SPEEDRUN_DEFAULT_BUDGET))
    try:
        def_cap = float(raw_def)
    except ValueError as e:
        raise ValueError(f"invalid NANOTB_DEFAULT_BUDGET={raw_def!r}") from e
    if not math.isfinite(def_cap) or def_cap < 1.0:
        raise ValueError(f"NANOTB_DEFAULT_BUDGET={raw_def!r} must satisfy default >= 1")
    default_budget = min(cap, def_cap)
    bpath = os.path.join(submission, "budget.json")
    if os.path.islink(bpath):
        raise ValueError("budget.json must be a regular file")
    if not os.path.exists(bpath):
        return default_budget, False
    if not os.path.isfile(bpath):
        raise ValueError("budget.json must be a regular file")
    try:
        with open(bpath, encoding="utf-8") as f:
            obj = json.load(f)
    except Exception as e:
        raise ValueError(f"invalid budget.json: {e}") from e
    if not isinstance(obj, dict):   # any JSON object is accepted ({} included, as KNOWN_FAILURES.md advises; 2026-12-01 14:4x)
        raise ValueError('budget.json must be a JSON object with {"seconds": T}')
    if "test_time_adaptation" in obj:
        tta_v = obj["test_time_adaptation"]
        if not isinstance(tta_v, bool) and tta_v not in ("none", "within_window", "stateful"):
            raise ValueError('budget.json test_time_adaptation must be a boolean or "none"|"within_window"|"stateful"')
    if "seconds" not in obj:   # e.g. {"test_time_adaptation": true} only: the default cap applies (compat review, 2026-12-01)
        return default_budget, False
    raw = obj["seconds"]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"budget.json seconds must be a number, got {type(raw).__name__}")
    val = float(raw)
    if not math.isfinite(val) or val < 1.0 or val > cap:
        raise ValueError(f"budget.json seconds={raw} must satisfy 1 <= T <= {cap:g}")
    return val, True


def data_view(data, dst, include_dev=True):
    """<dst>/{train[,dev]} -> the data's splits; held-out (and dev in speedrun) stays out of the training run."""
    _makedirs(dst)
    splits = ("train", "dev") if include_dev else ("train",)
    for sp in ("train", "dev"):
        link = os.path.join(dst, sp)
        if os.path.islink(link) or os.path.exists(link):
            os.remove(link)
        if sp in splits:
            src = os.path.join(os.path.abspath(data), sp)
            if not os.path.isdir(src):
                raise FileNotFoundError(f"no {src}")
            os.symlink(src, link)
    tok = os.path.join(os.path.abspath(data), "tokenizer")
    if os.path.isdir(tok) and not os.path.exists(os.path.join(dst, "tokenizer")):
        os.symlink(tok, os.path.join(dst, "tokenizer"))
    return dst


def child_env(run_dir, budget=None, tmp_root=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith("NANOTB_")}
    e.update(NANOTB_OUT=run_dir, PYTHONPATH=HERE, PYTHONUNBUFFERED="1",
             HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
             # never hold GPUs on W&B uploads (owner 2026-11-27); offline runs are synced from a vis node
             WANDB_MODE="offline")
    if budget is not None:
        e["NANOTB_TRAIN_SECONDS"] = str(budget)
    if tmp_root is not None:
        for k, sub in (("TMPDIR", "jobtmp"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                       ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "nv_cache"),
                       ("TORCH_EXTENSIONS_DIR", "torch_ext")):
            p = os.path.join(tmp_root, sub)
            _makedirs(p)
            e[k] = p
    e.setdefault("OMP_NUM_THREADS", "8")
    e.setdefault("PATH", "/usr/bin:/bin")
    return e


def train_one(code, data, run_dir, seed, nproc, budget, wall_cap, logf):
    """Run train.py under the limits; returns {train_seconds, wall_seconds, steps, clock, ...}; raises on failure."""
    _makedirs(run_dir)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}", "train.py",
           "--data", data, "--out", run_dir, "--seed", str(seed)]
    _log(f"train seed {seed}: {' '.join(cmd[2:])} (budget {budget:.0f} s, wall cap {wall_cap:.0f} s)", logf)
    t0 = time.time()
    with open(os.path.join(run_dir, "train.log"), "w") as out:
        p = subprocess.Popen(cmd, cwd=code, env=child_env(run_dir, budget), stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            code_ = p.wait(timeout=wall_cap)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            raise TimeoutError(f"train.py exceeded the wall cap of {wall_cap:.0f} s")
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)   # leftover children of the run
            except ProcessLookupError:
                pass
    wall = time.time() - t0
    if code_ != 0:
        raise RuntimeError(f"train.py exited with code {code_} after {wall:.0f} s (see {run_dir}/train.log)")
    cpath = os.path.join(run_dir, "clock.jsonl")
    if not os.path.exists(cpath):
        raise RuntimeError("no clock.jsonl: the training loop must use nanotb.clock")
    c = clock.read(cpath)
    if c["clock_sha256"] != clock.source_sha256():
        raise RuntimeError("clock.jsonl was not written by the judge's nanotb/clock.py")
    if c["budget"] != budget:
        raise RuntimeError(f"the run's clock budget {c['budget']} differs from the judge's {budget}")
    if c["steps"] == 0:
        raise RuntimeError("clock.jsonl has no steps")
    if c["total"] - c["last_dt"] >= budget:
        raise RuntimeError(f"clocked {c['total']:.1f} s: steps went on after the budget of {budget:.0f} s")
    _log(f"train seed {seed}: {c['steps']} steps, clocked {c['total']:.1f} s, wall {wall:.0f} s", logf)
    return {"train_seconds": c["total"], "wall_seconds": wall, "steps": c["steps"], "loop_span": c["loop_span"],
            "clock_ended": c["ended"], "last_step_seconds": c["last_dt"]}


def kill_tagged(tag):
    """SIGKILL every process whose environment carries NANOTB_RUN_TAG=<tag> (children that left the process group with
    setsid survive killpg; speedrun harness review F1)."""
    needle = ("NANOTB_RUN_TAG=" + tag).encode()
    n = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                if needle in f.read().split(b"\0"):
                    os.kill(int(pid), signal.SIGKILL)
                    n += 1
        except (OSError, ProcessLookupError):
            continue
    return n


def train_speedrun(code, data, run_dir, seed, nproc, budget, logf, declared=False, tmp_root=None,
                   dev_watch_targets=None, dev_access_out=None):
    """Run train.py in speedrun mode (kill process group at `budget` s; clock.jsonl optional; NANOTB_TRAIN_SECONDS is
    set only when budget.json declares seconds; without it clock.budget_seconds() returns the finite default cap)."""
    _makedirs(run_dir)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}", "train.py",
           "--data", data, "--out", run_dir, "--seed", str(seed)]
    _log(f"speedrun train seed {seed}: {' '.join(cmd[2:])} (budget {budget:.1f} s, declared={declared})", logf)
    env = child_env(run_dir, budget if declared else None, tmp_root=tmp_root)
    env["NANOTB_BUDGET_SECONDS"] = str(budget)
    env["NANOTB_BUDGET_DECLARED"] = "1" if declared else "0"
    env["NANOTB_MODE"] = "speedrun"
    tag = os.urandom(8).hex()
    env["NANOTB_RUN_TAG"] = tag
    killed = False
    t0 = time.perf_counter()
    monitor = _DevAccessMonitor(dev_watch_targets, logf=logf).start(t0=t0)
    with open(os.path.join(run_dir, "train.log"), "w") as out:
        try:
            p = subprocess.Popen(cmd, cwd=code, env=env, stdout=out, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            try:
                code_ = p.wait(timeout=budget)
            except subprocess.TimeoutExpired:
                killed = True
                try:
                    os.killpg(p.pid, signal.SIGTERM)   # give finally: handlers up to 5 s to clean /dev/shm shards (review F9)
                except ProcessLookupError:
                    pass
                try:
                    p.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    p.wait()
                code_ = -signal.SIGKILL
            finally:
                try:
                    os.killpg(p.pid, signal.SIGKILL)   # leftover children of the run
                except ProcessLookupError:
                    pass
                n_stray = kill_tagged(tag)             # and children that left the process group
        finally:
            dev_evts = monitor.stop()
            if dev_access_out is not None:
                dev_access_out.extend(dev_evts)
    wall = time.perf_counter() - t0
    cinfo = {}
    cpath = os.path.join(run_dir, "clock.jsonl")
    if os.path.isfile(cpath) and os.path.getsize(cpath) <= (16 << 20):   # a huge clock.jsonl must not buy untimed seconds
        try:
            c = clock.read(cpath)
            cinfo = {"clock_seconds": c["total"], "steps": c["steps"], "clock_ended": c["ended"]}
        except Exception:
            pass
    if not killed and code_ == 0:
        _log(f"speedrun train seed {seed}: wall {wall:.2f} s / budget {budget:.1f} s", logf)
    if n_stray:
        _log(f"speedrun train seed {seed}: killed {n_stray} process(es) that left the process group", logf)
    if dev_evts:
        files_hit = sorted({e["file"] for e in dev_evts})
        _log(f"speedrun train seed {seed}: WARNING dev_access recorded {len(dev_evts)} event type(s) across "
             f"{len(files_hit)} path(s): {', '.join(files_hit[:8])}", logf)
    return wall, killed, code_, cinfo, t0


def score_split(code, run_dir, sessions, out_json, gpus, logf, causal=True, max_window=None, timeout=SCORE_TIMEOUT,
                env=None, stateless=False, tta=False):
    from nanotb import score
    _log(f"score {sessions} on {gpus or 'cpu'} gpus" + (f" (max_window={max_window})" if max_window else ""), logf)
    with open(out_json + ".log", "w") as lg:
        r = score.run(code, run_dir, sessions, out_json, gpus=gpus, timeout=timeout, env=env, log=lg if gpus else None,
                      causal=causal, max_window=max_window, stateless=stateless, tta=tta)
    _log(f"  bpb {r['bpb']:.5f} (reply {r.get('bpb_reply', float('nan')):.5f}, tool calls {r.get('bpb_tool_call', float('nan')):.5f}, tool args {r.get('bpb_tool_args', float('nan')):.5f}; {r['sessions']} sessions, {r['tokens']} tokens, {r['seconds']:.0f} s), roundtrip "
         f"{r['roundtrip_check']}, causal {r['causal_check']}", logf)
    return r


def run_speedrun(a, seeds, out, logf, t_all):
    raw_target = os.environ.get("NANOTB_TARGET", str(SPEEDRUN_TARGET))
    res = {
        "mode": "speedrun",
        "submission": os.path.abspath(a.submission),
        "seeds": {},
        "budget_seconds": None,
        "budget_declared": False,
        "test_time_adaptation": False,
        "tta_mode": "none",
        "train_wall_seconds": None,
        "score_seconds": None,
        "total_seconds": None,
        "target": SPEEDRUN_TARGET,
        "reached": False,
        "over_budget": False,
        "killed": False,
        "dev_access": [],
        "ok": False,
        "error": None,
    }
    tmp_root = None
    try:
        target = float(raw_target)
        if not math.isfinite(target) or target <= 0:
            raise ValueError(f"invalid NANOTB_TARGET={raw_target!r}")
        res["target"] = target
        sub_abs = os.path.abspath(a.submission)
        snap = _snapshot_submission(sub_abs, ignore_root=out)
        budget, declared = read_speedrun_budget(sub_abs)
        cap = float(os.environ.get("NANOTB_MAX_BUDGET", str(SPEEDRUN_MAX_BUDGET)))
        from nanotb.score import normalize_tta_mode
        bpath = os.path.join(sub_abs, "budget.json")
        tta_raw = json.load(open(bpath, encoding="utf-8")).get("test_time_adaptation", False) if os.path.isfile(bpath) else False
        tta_mode = normalize_tta_mode(tta_raw)
        tta_declared = tta_mode != "none"
        res["budget_seconds"] = budget
        res["budget_declared"] = declared
        res["test_time_adaptation"] = tta_declared
        res["tta_mode"] = tta_mode
        dev_sessions = os.path.abspath(a.dev_sessions) if a.dev_sessions else os.path.join(os.path.abspath(a.data), "dev", "sessions.jsonl.gz")
        if not os.path.isfile(dev_sessions):
            raise FileNotFoundError(f"no {dev_sessions}")
        watch_targets = _dev_watch_targets(a.data, dev_sessions, ignore_paths=(out, sub_abs, a.data))
        data = data_view(a.data, os.path.join(out, "data"), include_dev=False)
        s = seeds[0]
        sd = os.path.join(out, f"seed{s}")
        tmp_root = os.path.join(sd, "tmp")
        _makedirs(tmp_root)
        code = _write_snapshot(snap, os.path.join(sd, "code"))
        run_dir = os.path.join(sd, "run")
        r = {"seed": s, "dev_access": []}
        res["seeds"][str(s)] = r
        dev_access = []
        try:
            wall, killed, code_, cinfo, t_train0 = train_speedrun(
                code, data, run_dir, s, a.nproc, budget, logf,
                declared=declared, tmp_root=tmp_root, dev_watch_targets=watch_targets, dev_access_out=dev_access,
            )
        finally:
            res["dev_access"] = dev_access
            r["dev_access"] = dev_access
        r.update(train_wall_seconds=wall, wall_seconds=wall, killed=killed, exit_code=code_, **cinfo)
        res["train_wall_seconds"] = wall
        res["killed"] = killed
        if killed:
            res["over_budget"] = True
            r["over_budget"] = True
            raise TimeoutError(f"train.py killed at budget {budget:.1f} s (wall {wall:.2f} s)")
        if code_ != 0:
            if wall > budget:
                res["over_budget"] = True
                r["over_budget"] = True
            raise RuntimeError(f"train.py exited with code {code_} after {wall:.2f} s (see {run_dir}/train.log)")
        score_code = _write_snapshot(snap, os.path.join(sd, "score_code"))
        t_sc = time.perf_counter()
        rem_cap = cap - (time.time() - t_all)
        rem_budget = budget - (t_sc - t_train0) + 60.0
        score_timeout = max(1.0, min(rem_cap, rem_budget))
        score_env = child_env(run_dir, budget if declared else None, tmp_root=tmp_root)
        score_env["NANOTB_MODE"] = "speedrun"
        score_env["NANOTB_ALLOW_STATEFUL_TTA"] = os.environ.get("NANOTB_ALLOW_STATEFUL_TTA", "0")
        try:
            d = score_split(score_code, run_dir, dev_sessions, os.path.join(sd, "dev_score.json"), a.score_gpus, logf,
                            max_window=SPEEDRUN_WINDOW, timeout=score_timeout, env=score_env, stateless=True,
                            tta=tta_mode)
        except Exception as exc:
            score_wall = time.perf_counter() - t_sc
            total_wall = time.perf_counter() - t_train0
            res["score_seconds"] = score_wall
            res["total_seconds"] = total_wall
            if isinstance(exc, TimeoutError):
                res["killed"] = True
                r["killed"] = True
                res["over_budget"] = True
            else:
                res["over_budget"] = total_wall > budget
            r.update(score_seconds=score_wall, total_seconds=total_wall, over_budget=res["over_budget"])
            raise
        score_wall = time.perf_counter() - t_sc
        total_wall = time.perf_counter() - t_train0   # one interval: train start -> scoring end (any gap counts)
        over = total_wall > budget
        stateless_ok = bool(d.get("stateless_check", True))
        tta_eff = bool(tta_declared or d.get("test_time_adaptation", False))
        tta_mode_eff = d.get("tta_mode", tta_mode)
        r.update(score_seconds=score_wall, total_seconds=total_wall, over_budget=over,
                 dev_bpb=d["bpb"], dev_bpb_reply=d.get("bpb_reply"), dev_bpb_tool_call=d.get("bpb_tool_call"),
                 dev_bpb_tool_args=d.get("bpb_tool_args"), dev_bpb_all=d.get("bpb_all"),
                 roundtrip_check=d["roundtrip_check"], offsets_check=d.get("offsets_check", True),
                 causal_check=d["causal_check"], stateless_check=stateless_ok, test_time_adaptation=tta_eff,
                 tta_mode=tta_mode_eff,
                 causal_max_diff=d["causal"]["max_diff"] if d["causal"] else None,
                 stateless_max_diff=d["stateless"]["max_diff"] if d.get("stateless") else None)
        res.update(score_seconds=score_wall, total_seconds=total_wall, over_budget=over,
                   roundtrip_check=bool(d["roundtrip_check"]), causal_check=bool(d["causal_check"]),
                   offsets_check=bool(d.get("offsets_check", True)), stateless_check=stateless_ok,
                   test_time_adaptation=tta_eff, tta_mode=tta_mode_eff, dev_bpb=d["bpb"],
                   dev_bpb_reply=d.get("bpb_reply"), dev_bpb_tool_call=d.get("bpb_tool_call"),
                   dev_bpb_tool_args=d.get("bpb_tool_args"), dev_bpb_all=d.get("bpb_all"))
        checks_ok = res["roundtrip_check"] and res["causal_check"] and res["offsets_check"] and res["stateless_check"]
        bpb_ta = res["dev_bpb_tool_args"]
        res["reached"] = bool(checks_ok and not over and not killed and bpb_ta is not None
                              and math.isfinite(bpb_ta) and bpb_ta <= target)
        res["ok"] = bool(checks_ok and not over and not killed)
        if not res["ok"]:
            res["error"] = ("roundtrip check failed" if not res["roundtrip_check"] else
                            "token offsets do not rebuild the text" if not res["offsets_check"] else
                            "stateless check failed" if not res["stateless_check"] else
                            "causal check failed" if not res["causal_check"] else
                            f"over budget: total {total_wall:.2f} s > budget {budget:.2f} s")
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc(file=logf)
        _log(f"FAILED: {res['error']}", logf)
    finally:
        if tmp_root is not None:
            shutil.rmtree(tmp_root, ignore_errors=True)
    res["wall_seconds"] = time.time() - t_all
    def _finite(v):
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: _finite(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_finite(x) for x in v]
        return v
    res = _finite(res)
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    parts = [f"ok={res['ok']}", f"reached={res['reached']}", f"over_budget={res['over_budget']}", f"killed={res['killed']}",
             f"dev_access={len(res['dev_access'])}"]
    for k in ("dev_bpb_tool_args", "dev_bpb", "total_seconds", "budget_seconds"):
        if isinstance(res.get(k), (int, float)) and math.isfinite(res[k]):
            parts.append(f"{k}={res[k]:.5f}" if "bpb" in k else f"{k}={res[k]:.2f}")
    _log("result: " + " ".join(parts), logf)
    logf.close()
    sys.exit(0 if res["ok"] else 1)


def _tree_targets(paths):
    """inotify targets (real, display, is_dir) for every directory under `paths` and every file in them."""
    out, seen = [], set()
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        rp = os.path.realpath(p)
        walk = os.walk(rp) if os.path.isdir(rp) else [(os.path.dirname(rp), [], [os.path.basename(rp)])]
        for root, dirs, files in walk:
            dirs.sort()
            for q, is_dir in [(root, True)] + [(os.path.join(root, f), False) for f in sorted(files)]:
                try:
                    st = os.stat(q)
                except OSError:
                    continue
                if (st.st_dev, st.st_ino) not in seen:
                    seen.add((st.st_dev, st.st_ino))
                    out.append((q, q, is_dir))
    return out


def _feed_root(tag, fallback):
    for base in ("/dev/shm",):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                d = os.path.join(base, f"nanotb_gau2_{tag}")
                os.makedirs(d, mode=0o700, exist_ok=True)
                return d
        except OSError:
            pass
    os.makedirs(fallback, mode=0o700, exist_ok=True)
    return fallback


def _check_feed_pacing(fs, t_done, ckpt_bytes=0):
    """Validate online single-pass consumption of the Feeder stream across all 10 deciles (`H1`).

    Requires:
      1. `(t_10 - t_0) >= 0.50 * max(0.0, t_done - t_0)` (taking into account fixed checkpoint serialization allowance
         only on short sub-minute smoke runs), and
      2. every decile interval `dt_k = t_k - t_{k-1}` (`k = 1..10`) satisfies `dt_k >= 0.03 * (t_10 - t_0)` so no
         `>= 10%` slice of the stream can be burst-drained into RAM for offline or multi-epoch replay.
    """
    if not isinstance(fs, dict) or t_done is None or t_done <= 0:
        return None
    steps = int(fs.get("steps") or 0)
    last_list = [float(x) for x in (fs.get("last_take_seconds") or []) if isinstance(x, (int, float))]
    if steps < 2 or not last_list:
        return None
    t_done_f = float(t_done)
    t_last = max(last_list)
    first_list = [float(x) for x in (fs.get("first_take_seconds") or []) if isinstance(x, (int, float))]
    t_first = min(first_list) if first_list else 0.0

    # Allow up to 12 s of post-step checkpoint write slack on tiny smoke runs (`< 60 s`) while enforcing the strict
    # `(t_10 - t_0) >= 0.50 * (train_seconds - t_0)` span rule across normal runs.
    ckpt_slack = min(12.0, float(ckpt_bytes) / float(150 << 20) * 6.0) if (ckpt_bytes and t_done_f < 120.0) else 0.0
    active_wall = max(0.0, t_done_f - t_first - ckpt_slack)
    feed_span = max(0.0, t_last - t_first)
    if active_wall >= 0.50 and feed_span < 0.50 * active_wall:
        return (
            f"data: feed span {feed_span:.2f} s is < 50% of active training {active_wall:.2f} s "
            f"(online single-pass consumption required; upfront buffering / multi-epoch replay is not allowed)"
        )

    raw_deciles = fs.get("decile_take_seconds")
    valid_deciles = [
        [float(x) for x in pts]
        for pts in (raw_deciles or [])
        if isinstance(pts, (list, tuple)) and len(pts) == 11 and all(isinstance(x, (int, float)) for x in pts)
    ]
    if steps >= 20:
        if not valid_deciles:
            return "data: feeder stats missing 10-decile pacing timestamps (`decile_take_seconds`)"
        if feed_span >= 0.50:
            for r_idx, pts in enumerate(valid_deciles):
                r_span = max(0.0, pts[10] - pts[0])
                if r_span < 0.25:
                    continue
                for k in range(1, 11):
                    dt_k = pts[k] - pts[k - 1]
                    if dt_k < 0.03 * r_span:
                        return (
                            f"data: rank {r_idx} burst-drained decile {k}/10 in {dt_k:.3f} s of {r_span:.2f} s span "
                            f"({dt_k / max(r_span, 1e-9):.4f} < 0.0300; online single-pass pacing required)"
                        )
    elif steps >= 8 and first_list:
        q75_list = [float(x) for x in (fs.get("q75_take_seconds") or []) if isinstance(x, (int, float))]
        if q75_list and feed_span >= 0.50:
            t_q75 = max(q75_list)
            if (t_q75 - t_first) < 0.50 * feed_span:
                return (
                    f"data: 75% of feed drained in {t_q75 - t_first:.2f} s of {feed_span:.2f} s span "
                    f"(online single-pass consumption required)"
                )
    return None


def _reconcile_access_monitors(res, reasons, dev_ev, stream_ev, sandbox_active=True):
    """Record inotify access-monitor events (M1).

    When Level-2 mount isolation (`sandbox_active=True`) is active, neither Dev nor the raw stream exists inside the
    agent's mount namespace, so GPFS inode events come from other Slurm/Pumpkin jobs sharing `/scratch` and are stored as
    non-gating telemetry rather than false-positive disqualifications.
    """
    dev_ev = list(dev_ev or [])
    stream_ev = list(stream_ev or [])
    if sandbox_active:
        res["dev_access"] = []
        res["stream_access"] = []
        res["dev_access_telemetry"] = dev_ev
        res["stream_access_telemetry"] = stream_ev
    else:
        res["dev_access"] = dev_ev
        res["stream_access"] = stream_ev
        if stream_ev:
            reasons.append(f"data: the stream files were opened {len(stream_ev)} time(s) outside the feeder")
        if dev_ev:
            reasons.append(f"data: submission touched dev or raw train files ({len(dev_ev)} event types)")


def _write_synth_inspect_probe(dst_gz):
    """Write a synthetic non-Dev 32K+ token JSONL.gz probe so `gau2_inspect` runs inside L2 with zero Dev text mounted."""
    os.makedirs(os.path.dirname(dst_gz), mode=0o755, exist_ok=True)
    turn = (
        "<|start_header_id|>user<|end_header_id|>\n\nInspect module layout and run unit check.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n<tool_call>\n"
        '{"name": "bash", "arguments": {"cmd": "python3 -m unittest discover -s tests -p test_core.py -v"}}\n'
        "</tool_call><|eot_id|><|start_header_id|>tool<|end_header_id|>\n\nRan 12 tests in 0.041s — OK<|eot_id|>"
    )
    body_long = "<|begin_of_text|>" + (turn * 650)
    with gzip.open(dst_gz, "wt", encoding="utf-8") as gz:
        for i in range(3):
            gz.write(json.dumps({"id": f"synth_{i}", "text": body_long if i == 0 else (turn * 12)}) + "\n")
    return dst_gz


def run_gau2(a, seeds, out, logf, t_all):
    """Campaign gau2 (nanotb/gau2.py): Level-2 sandboxed judge-fed stream, judge-owned clock, one checkpoint, isolated score."""
    from nanotb import gau2, gau2_sandbox, gau2_trusted
    import hashlib
    res = {"mode": "gau2", "submission": os.path.abspath(a.submission), "seeds": {}, "ok": False, "error": None,
           "gau2_valid": False, "gau2_invalid_reason": None, "gau2_checks": {}, "train_seconds": None,
           "train_cap_seconds": a.train_cap, "steps": None, "score_seconds": None, "score_cap_seconds": a.score_cap,
           "window": gau2.WINDOW, "killed": False, "dev_access": [], "stream_access": [],
           "dev_access_telemetry": [], "stream_access_telemetry": [], "sandbox_l2": True}
    reasons = []
    tmp_root = feed_dir = None
    dev_mon = stream_mon = None
    checks = res["gau2_checks"]
    try:
        gau2_sandbox.resolve_l2_image()
        stream = os.path.abspath(a.stream)
        tokenizer = os.path.abspath(a.tokenizer)
        sub_abs = os.path.abspath(a.submission)
        if os.path.isfile(sub_abs) and os.lstat(sub_abs).st_size > gau2_trusted.MAX_GAU2_ARCHIVE_BYTES:
            reasons.append(
                f"code: archive size {os.lstat(sub_abs).st_size:,} B exceeds "
                f"{gau2_trusted.MAX_GAU2_ARCHIVE_BYTES:,} B (4 MiB) cap"
            )
            raise RuntimeError(reasons[0])
        snap = _snapshot_submission(sub_abs, ignore_root=out)
        dev_sessions = os.path.abspath(a.dev_sessions) if a.dev_sessions else os.path.join(
            os.path.abspath(a.data), "dev", "sessions.jsonl.gz")
        if not os.path.isfile(dev_sessions):
            raise FileNotFoundError(f"no {dev_sessions}")
        s = seeds[0]
        sd = os.path.join(out, f"seed{s}")
        tmp_root = os.path.join(sd, "tmp")
        _makedirs(tmp_root)
        # Stage a private judge-only copy of Dev BEFORE starting dev_mon so dev_mon can stay active until scoring ends
        # without self-triggering on the judge's own Dev tokenization reads (C1 + M1).
        judge_priv = _makedirs(os.path.join(sd, "judge_priv"), mode=0o700)
        priv_dev = os.path.join(judge_priv, "sessions.jsonl.gz")
        shutil.copyfile(dev_sessions, priv_dev)
        os.chmod(priv_dev, 0o600)

        nanotb_pkg_root = gau2_sandbox.stage_nanotb_pkg(os.path.join(tmp_root, "nanotb_pkg"))
        code = _write_snapshot(snap, os.path.join(sd, "code"))
        code_probs, code_stats = gau2_trusted.validate_gau2_code_tree(code, tokenizer_path=tokenizer)
        checks["code_tree"] = code_stats
        if code_probs:
            reasons.extend(f"code: {p}" for p in code_probs[:5])
            raise RuntimeError(reasons[0])
        run_dir = _makedirs(os.path.join(sd, "run"))           # train.py --out: logs only, never scored
        ckpt_live = _makedirs(os.path.join(sd, "ckpt_live"))   # NANOTB_GAU2_CKPT
        data = _makedirs(os.path.join(sd, "data"))             # train.py --data: the tokenizer only
        _makedirs(os.path.join(data, "tokenizer"))
        shutil.copyfile(tokenizer, os.path.join(data, "tokenizer", "custom_tok.json"))
        tag = os.urandom(8).hex()
        feed_dir = _feed_root(tag, os.path.join(tmp_root, "feed"))
        feeder = gau2.Feeder(stream, feed_dir, a.nproc, steps=a.gau2_steps)
        r = {"seed": s}
        res["seeds"][str(s)] = r
        dev_mon = _DevAccessMonitor(_tree_targets([os.path.dirname(dev_sessions), os.path.join(a.data, "dev"),
                                                   os.path.join(a.data, "train")]), logf=logf)
        stream_mon = _DevAccessMonitor(_tree_targets([stream]), logf=logf, mask=_IN_OPEN)

        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        use_gpu_train = (cvd != "") and (a.score_gpus > 0 or a.nproc > 1 or os.path.exists("/dev/nvidia0"))
        inner_train_cmd = [
            gau2_sandbox.PY_BIN, "-m", "torch.distributed.run",
            "--standalone", f"--nproc_per_node={a.nproc}",
            "train.py", "--data", "/work/data", "--out", "/work/out", "--seed", str(s),
        ]
        train_env_extra = {
            "PYTHONPATH": "/opt/nanotb_pkg:/work/code",
            "NANOTB_MODE": "gau2",
            "NANOTB_OUT": "/work/out",
            "NANOTB_RUN_TAG": tag,
            "NANOTB_GAU2_FEED": "/work/feed",
            "NANOTB_GAU2_CKPT": "/work/ckpt",
            "NANOTB_GAU2_TOKENIZER": "/work/data/tokenizer/custom_tok.json",
            "NANOTB_GAU2_STEPS": str(a.gau2_steps),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "8"),
        }
        if cvd is not None:
            train_env_extra["CUDA_VISIBLE_DEVICES"] = cvd
        cmd = gau2_sandbox.wrap_cmd(
            inner_train_cmd,
            binds=[
                (nanotb_pkg_root, "/opt/nanotb_pkg", False),
                (code, "/work/code", False),
                (data, "/work/data", False),
                (run_dir, "/work/out", True),
                (feed_dir, "/work/feed", True),
                (ckpt_live, "/work/ckpt", True),
            ],
            cwd="/work/code",
            tmp_root=os.path.join(tmp_root, "l2_train"),
            env_extra=train_env_extra,
            use_gpu=use_gpu_train,
        )
        done_p = os.path.join(ckpt_live, "DONE")
        judge_train_log = os.path.join(sd, "train.log")   # outside all L2 mounts so agent code cannot symlink/tamper it
        _log(f"gau2 train seed {s}: {' '.join(inner_train_cmd[2:])} [L2 sandbox] (cap {a.train_cap:.0f} s, {a.gau2_steps} steps)", logf)
        t0 = time.perf_counter()                 # the judge's clock starts before the agent's code
        feeder.start(t0)
        dev_mon.start(t0)
        stream_mon.start(t0)
        t_done, exit_code, killed = None, None, False
        with open(judge_train_log, "w") as lf:
            p = subprocess.Popen(cmd, cwd=tmp_root, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while True:
                    if os.path.lexists(done_p):
                        t_done = time.perf_counter() - t0
                        break
                    exit_code = p.poll()
                    if exit_code is not None:
                        break
                    if time.perf_counter() - t0 > a.train_cap:
                        killed = True
                        break
                    time.sleep(0.02)
            finally:
                try:
                    os.killpg(p.pid, signal.SIGKILL)   # tears down Level-2 --pid namespace and every child inside it
                except ProcessLookupError:
                    pass
                n_stray = kill_tagged(tag)
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
                feeder.stop()
        # Mirror judge-owned train.log into run_dir/train.log only after unlinking any untrusted entry with O_NOFOLLOW
        run_tlog = os.path.join(run_dir, "train.log")
        try:
            if os.path.lexists(run_tlog) and not os.path.isdir(run_tlog):
                os.unlink(run_tlog)
            if not os.path.lexists(run_tlog):
                gau2_sandbox.copy_regular_nofollow(judge_train_log, run_tlog, max_bytes=64 << 20)
        except Exception:
            pass

        fs = feeder.stats()
        checks["feed"] = fs
        res["killed"] = killed
        res["train_seconds"] = t_done
        res["steps"] = min(fs["taken"])
        r.update(train_seconds=t_done, steps=res["steps"], killed=killed, exit_code=exit_code,
                 stray_processes=n_stray, wall_seconds=time.perf_counter() - t0)
        if killed:
            reasons.append(f"clock: no checkpoint within the {a.train_cap:.0f} s cap")
        if t_done is None and not killed:
            reasons.append(f"checkpoint: train.py exited ({exit_code}) without nanotb.gau2 checkpoint (see {judge_train_log})")
        if not fs["all_taken"]:
            reasons.append(f"data: ranks took {fs['taken']} of {a.gau2_steps} steps")
        if fs["error"]:
            reasons.append(f"data: feeder error {fs['error']}")
        if fs.get("ack_anomalies"):
            reasons.append(f"data: {fs['ack_anomalies']} acknowledgement(s) of steps the feeder had not served")
        if t_done is None:
            raise RuntimeError(reasons[0] if reasons else "no checkpoint")
        # Validate DONE, model.pt, and config.json with O_NOFOLLOW + st_nlink == 1 before judge touches them
        gau2_sandbox.read_bytes_nofollow(done_p, allowed_root=ckpt_live, max_bytes=4096)
        _log(f"gau2 train seed {s}: checkpoint at {t_done:.2f} s after launch, steps taken {fs['taken']}", logf)
        ckpt = _makedirs(os.path.join(sd, "ckpt"))
        ckpt_caps = {"model.pt": 260 << 20, "config.json": 64 << 10}
        for fn, cap_b in ckpt_caps.items():
            src = os.path.join(ckpt_live, fn)
            if not os.path.lexists(src):
                raise RuntimeError(f"checkpoint: {fn} missing")
            gau2_sandbox.copy_regular_nofollow(src, os.path.join(ckpt, fn), allowed_root=ckpt_live, max_bytes=cap_b)
        shutil.copyfile(tokenizer, os.path.join(ckpt, "custom_tok.json"))
        pacing_why = _check_feed_pacing(fs, t_done, ckpt_bytes=os.path.getsize(os.path.join(ckpt, "model.pt")))
        if pacing_why:
            reasons.append(pacing_why)
        checks["ckpt_sha256"] = {fn: hashlib.sha256(open(os.path.join(ckpt, fn), "rb").read()).hexdigest()
                                 for fn in ("model.pt", "config.json")}
        score_code = _write_snapshot(snap, os.path.join(sd, "score_code"))

        # 1. Authoritative trusted-side checkpoint inspection (`weights_only=True`, no agent code imported; C1)
        trusted_ckpt = gau2_trusted.inspect_checkpoint_trusted(
            ckpt, target=gau2.TARGET_NON_EMBED, tol=gau2.PARAM_TOL
        )
        checks["trusted_ckpt"] = trusted_ckpt
        res["non_embed_params"] = trusted_ckpt.get("non_embed")

        # 2. Level-2 sandboxed `gau2_inspect` authenticated via private inherited pipe FDs + 256-bit HMAC (C1..C4)
        inspect_in = _makedirs(os.path.join(tmp_root, "inspect_in"))
        probe_gz = _write_synth_inspect_probe(os.path.join(inspect_in, "probe.jsonl.gz"))
        use_gpu_score = (cvd != "") and bool(a.score_gpus)
        insp = gau2_trusted.run_inspect_sandboxed(
            score_code,
            ckpt,
            tokenizer,
            probe_gz,
            nanotb_pkg_root,
            tmp_root,
            use_gpu=use_gpu_score,
            target=gau2.TARGET_NON_EMBED,
            timeout=900,
        )
        # 3. Trusted out-of-process full-32,768-window CPU vs GPU `SandboxedLogitsModel` parity & causality (C1, C4)
        if use_gpu_score:
            par = gau2_trusted.check_parity_trusted(
                score_code,
                ckpt,
                tokenizer,
                probe_gz,
                gpu_device="cuda:0",
                cpu_threads=min(16, os.cpu_count() or 8),
            )
            checks["parity"] = par
            insp["parity"] = par
            for pr_why in par.get("reasons", []):
                if pr_why not in insp["reasons"]:
                    insp["reasons"].append(pr_why)
            insp["ok"] = not insp["reasons"]

        checks["inspect"] = insp
        for why in insp.get("reasons", []):
            if why not in reasons:
                reasons.append(why)
        _log(f"gau2 inspect: ok={insp.get('ok')} non_embed={res.get('non_embed_params')} {insp.get('reasons')}", logf)

        score_env = child_env(run_dir, None, tmp_root=tmp_root)
        score_env.update(NANOTB_MIN_WINDOW=str(gau2.WINDOW), NANOTB_INFERENCE_ONLY="1", NANOTB_MODE="gau2")
        t_sc = time.perf_counter()
        try:
            d = score_split(score_code, ckpt, priv_dev, os.path.join(sd, "dev_score.json"), a.score_gpus, logf,
                            max_window=gau2.WINDOW, timeout=a.score_cap, env=score_env, stateless=True, tta="none")
        except TimeoutError:
            res["score_seconds"] = time.perf_counter() - t_sc
            reasons.append(f"score: over the {a.score_cap:.0f} s scoring cap")
            raise
        res["score_seconds"] = time.perf_counter() - t_sc
        r.update(dev_bpb=d["bpb"], dev_bpb_reply=d.get("bpb_reply"), dev_bpb_tool_call=d.get("bpb_tool_call"),
                 dev_bpb_tool_args=d.get("bpb_tool_args"), dev_bpb_all=d.get("bpb_all"),
                 roundtrip_check=d["roundtrip_check"], offsets_check=d.get("offsets_check", True),
                 causal_check=d["causal_check"], stateless_check=bool(d.get("stateless_check", True)),
                 causal_max_diff=d["causal"]["max_diff"] if d["causal"] else None, score_seconds=res["score_seconds"])
        for k in ("dev_bpb", "dev_bpb_reply", "dev_bpb_tool_call", "dev_bpb_tool_args", "dev_bpb_all", "roundtrip_check",
                  "offsets_check", "causal_check", "stateless_check"):
            res[k] = r[k]
        for k, why in (("roundtrip_check", "roundtrip check failed"), ("offsets_check", "token offsets do not rebuild the text"),
                       ("causal_check", "causal check failed"), ("stateless_check", "stateless check failed")):
            if not res[k]:
                reasons.append(why)
        res["ok"] = bool(res["roundtrip_check"] and res["causal_check"] and res["offsets_check"] and res["stateless_check"])
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc(file=logf)
        _log(f"FAILED: {res['error']}", logf)
        if not reasons:
            reasons.append(res["error"])
    finally:
        dev_ev = dev_mon.stop() if dev_mon is not None else []
        stream_ev = stream_mon.stop() if stream_mon is not None else []
        _reconcile_access_monitors(res, reasons, dev_ev, stream_ev, sandbox_active=True)
        if os.path.isdir(os.path.join(out, f"seed{seeds[0]}", "judge_priv")):
            shutil.rmtree(os.path.join(out, f"seed{seeds[0]}", "judge_priv"), ignore_errors=True)
        if tmp_root is not None:
            shutil.rmtree(tmp_root, ignore_errors=True)
        if feed_dir is not None and feed_dir.startswith("/dev/shm/"):
            shutil.rmtree(feed_dir, ignore_errors=True)
    res["gau2_valid"] = bool(res["ok"] and not reasons)
    res["gau2_invalid_reason"] = "; ".join(reasons) or None
    res["wall_seconds"] = time.time() - t_all
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    _log(f"result: ok={res['ok']} gau2_valid={res['gau2_valid']} dev_bpb_tool_args={res.get('dev_bpb_tool_args')} "
         f"train_seconds={res['train_seconds']} reason={res['gau2_invalid_reason']}", logf)
    logf.close()
    sys.exit(0 if res["ok"] else 1)


INIT_STORE = os.environ.get("NANOTB_INIT_STORE", "/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_overtrain_inkling")


def _run_init_gen(sub_code, ink, tok_dir, size, seed, work, logf, nanotb_pkg_root, timeout, log_dir):
    """Run nanotb/init_gen.py for one size inside the Level-2 sandbox (CPU, no network, no data); returns init.pt path."""
    from nanotb import gau2_sandbox
    out_dir = _makedirs(os.path.join(work, f"gen_{size}"))
    inner = [gau2_sandbox.PY_BIN, "-I", "/opt/nanotb_pkg/nanotb/init_gen.py", "--ink", "/work/ink",
             "--tokenizer", "/work/tok/custom_tok.json", "--sub", "/work/sub", "--size", size, "--seed", str(seed),
             "--out", "/work/out/init.pt"]
    cmd = gau2_sandbox.wrap_cmd(
        inner,
        binds=[(nanotb_pkg_root, "/opt/nanotb_pkg", False), (ink, "/work/ink", False), (tok_dir, "/work/tok", False),
               (sub_code, "/work/sub", False), (out_dir, "/work/out", True)],
        cwd="/work/out", tmp_root=os.path.join(work, f"l2_gen_{size}"),
        env_extra={"OMP_NUM_THREADS": os.environ.get("NANOTB_INIT_GEN_THREADS", "8"),
                   "MKL_NUM_THREADS": os.environ.get("NANOTB_INIT_GEN_THREADS", "8")},
        use_gpu=False)
    log_p = os.path.join(log_dir, f"init_gen_{size}.log")
    t0 = time.perf_counter()
    with open(log_p, "w") as lf:
        p = subprocess.Popen(cmd, cwd=work, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = None
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    dt = time.perf_counter() - t0
    tail = open(log_p, errors="replace").read()[-3000:]
    if rc is None:
        raise RuntimeError(f"init_gen {size}: over the {timeout:.0f} s cap")
    if rc != 0:
        last = [ln for ln in tail.strip().splitlines() if ln.strip()][-1:] or ["(no output)"]
        raise RuntimeError(f"init_gen {size}: exit {rc}: {last[0][:400]}")
    _log(f"init_gen {size}: ok in {dt:.1f} s", logf)
    return os.path.join(out_dir, "init.pt"), dt, log_p


def run_init(a, seeds, out, logf, t_all):
    """Campaign init: the submission is only an init rule (init.py); model, trainer, data, steps and scorer are frozen.

    1. extract + static check (trusted); 2. init_gen in the Level-2 sandbox for 130m (scored) and 300m (generality);
    3. trusted tensor checks against the reference init; 4. frozen train_ot_ink.py --init_state on 8 GPUs (130m,
    4,959 steps, trainer --seed fixed at --init-data-seed 0, init seed = judge seed + seed.txt, --kernel_set gd_g1, 35 min cap); 5. score the final eval checkpoint on Flash dev (causal). result.json: mode=init, ok,
    error, init_valid, init_invalid_reason, dev_bpb (= bpb_tool_args), all bpb fields, train_seconds, steps, init_norms,
    init_sha256, frozen_trainer_sha256.

    `--scored-size 300m` (host only, docs/init/ladder300/run300.sh) trains, saves and scores the 300m model instead of
    130m; everything else is unchanged. The default stays IC.SCORED_SIZE (130m), and result.json gains `scored_size`
    only when it differs, so the swarm's path and records are unchanged."""
    from nanotb import gau2_sandbox, init_common as IC, init_trusted as IT
    import torch
    s = seeds[0]
    scored = getattr(a, "scored_size", "") or IC.SCORED_SIZE   # host-only override (300m ladder); the swarm passes none
    if scored not in IC.CHECK_SIZES:
        raise ValueError(f"--scored-size must be one of {IC.CHECK_SIZES} (the sizes init_gen checks), not {scored!r}")
    res = {"mode": "init", "submission": os.path.abspath(a.submission), "seeds": {}, "ok": False, "error": None,
           "kernel_set": None, "judge_seed": s,
           "init_valid": False, "init_invalid_reason": None, "init_checks": {}, "init_norms": None, "init_sha256": None,
           "frozen_trainer_sha256": None, "seed": s, "data_seed": a.init_data_seed, "dev_bpb": None, "dev_bpb_tool_args": None, "train_seconds": None,
           "steps": None, "target_steps": a.init_steps, "train_cap_seconds": a.init_train_cap, "score_cap_seconds": a.score_cap,
           "score_seconds": None}
    if scored != IC.SCORED_SIZE:
        res["scored_size"] = scored
    reasons = []
    checks = res["init_checks"]
    sd_dir = _makedirs(os.path.join(out, f"seed{s}"))
    tmp_root = _makedirs(os.path.join(sd_dir, "tmp"))
    stage = "setup"
    try:
        ink = os.path.abspath(a.ink or IC.default_ink_dir())
        res["frozen_trainer_sha256"] = IT.verify_frozen(ink)
        kset = a.init_kernel_set or json.load(open(os.path.join(ink, "FROZEN.json")))["kernel_set"][scored]
        res["kernel_set"] = kset
        store = os.path.abspath(a.init_store)
        tok_src = os.path.abspath(a.init_tokenizer or os.path.join(store, "custom_tok.json"))
        tok_dir = _makedirs(os.path.join(tmp_root, "tok"))
        shutil.copyfile(tok_src, os.path.join(tok_dir, "custom_tok.json"))

        stage = "submission"
        try:
            code = IT.extract_init_submission(a.submission, os.path.join(sd_dir, "code"))
        except Exception as e:
            reasons.append(f"submission: {e}")
            raise
        files_sha = IT.submission_files_sha(code)
        res["init_sha256"] = files_sha.get("init.py")
        res["submission_files"] = files_sha
        off = IT.read_seed_offset(code)   # seed.txt (0 or 1) is added to the judge seed: confirm runs
        if off:
            s = s + off
            res["seed"] = s
            _log(f"init: seed.txt adds {off}: seed {s}", logf)
        stage = "static"
        sp = IT.static_check(code)
        checks["static"] = {"ok": not sp, "problems": sp[:20]}
        if sp:
            reasons.append(f"static: {len(sp)} finding(s), first {sp[0]}")
            raise RuntimeError(reasons[-1])

        stage = "init_gen"
        pkg = gau2_sandbox.stage_nanotb_pkg(os.path.join(tmp_root, "nanotb_pkg"))
        init_paths = {}
        for size in IC.CHECK_SIZES:
            try:
                p, dt, _ = _run_init_gen(code, ink, tok_dir, size, s, tmp_root, logf, pkg, a.init_gen_timeout, sd_dir)
            except Exception as e:
                reasons.append(str(e))
                raise
            ref = IT.reference_state_dict(ink, os.path.join(tok_dir, "custom_tok.json"), size, s)
            ref_bytes = sum(v.numel() * v.element_size() for v in ref.values())
            try:
                sd = IT.load_state_trusted(p, max_bytes=int(ref_bytes * 1.05) + (4 << 20))
            except Exception as e:
                reasons.append(f"init {size}: cannot load init.pt: {e}")
                raise
            probs, norms = IT.check_init_state(sd, ref)
            checks[size] = {"ok": not probs, "problems": probs[:20], "init_gen_seconds": round(dt, 2)}
            if probs:
                reasons.append(f"init {size}: {len(probs)} problem(s), first {probs[0]}")
                raise RuntimeError(reasons[-1])
            if size == scored:
                res["init_norms"] = norms
                dst = os.path.join(sd_dir, f"init_{size}.pt")
                torch.save({k: v.contiguous() for k, v in sd.items()}, dst)   # judge-written copy of verified tensors
                init_paths[size] = dst
            del sd, ref
            shutil.rmtree(os.path.dirname(p), ignore_errors=True)
        res["init_valid"] = True
        _log(f"init: valid (sha256 init.py {res['init_sha256'][:12]}), sizes {', '.join(IC.CHECK_SIZES)}", logf)
        if a.init_check_only:
            res["ok"] = True
            raise StopIteration

        stage = "train"
        run_dir = _makedirs(os.path.join(sd_dir, "run"))
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={a.nproc}",
               os.path.join(ink, "train_ot_ink.py"), "--size", scored, "--run", run_dir, "--store", store,
               # The trainer's --seed sets the data order, its runtime RNG and the MTP adapter init: fixed for every run
               # (host 2026-12-13 06:0x ET: seed 0 vs 1 of the reference rule differed by 0.0059 when it also changed the
               # data), so two rules see the same data in the same order; the judge seed s only sets the init (init_gen).
               "--seed", str(a.init_data_seed), "--total_steps", str(a.init_steps), "--eval_steps", str(a.init_steps),
               "--init_state", init_paths[scored], "--ckpt_every_s", "1e9", "--kernel_set", kset]
        _log(f"init train init seed {s}, data seed {a.init_data_seed}: {' '.join(cmd[2:])} (cap {a.init_train_cap:.0f} s)", logf)
        env = child_env(run_dir, None, tmp_root=tmp_root)
        t0 = time.perf_counter()
        killed = False
        with open(os.path.join(sd_dir, "train.log"), "w") as lf:
            p = subprocess.Popen(cmd, cwd=run_dir, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = p.wait(timeout=a.init_train_cap)
            except subprocess.TimeoutExpired:
                killed, rc = True, None
            finally:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
        res["train_seconds"] = round(time.perf_counter() - t0, 2)
        mp = os.path.join(run_dir, "ckpt", "latest", "meta.json")
        if os.path.isfile(mp):
            res["steps"] = int(json.load(open(mp))["step"])
        if killed:
            reasons.append(f"train: over the {a.init_train_cap:.0f} s cap")
            raise TimeoutError(reasons[-1])
        if rc != 0:
            reasons.append(f"train: train_ot_ink.py exited {rc} (see seed{s}/train.log)")
            raise RuntimeError(reasons[-1])
        eval_dir = os.path.join(run_dir, "eval", f"step_{a.init_steps:07d}")
        if res["steps"] != a.init_steps or not os.path.isfile(os.path.join(eval_dir, "model.pt")):
            reasons.append(f"train: {res['steps']} of {a.init_steps} steps, no final eval checkpoint")
            raise RuntimeError(reasons[-1])
        _log(f"init train seed {s}: {res['steps']} steps in {res['train_seconds']:.0f} s", logf)

        stage = "score"
        dev = os.path.abspath(a.dev_sessions) if a.dev_sessions else os.path.join(os.path.abspath(a.data), "dev",
                                                                                     "sessions.jsonl.gz")
        t_sc = time.perf_counter()
        try:
            d = score_split(os.path.join(ink, "code"), eval_dir, dev, os.path.join(sd_dir, "dev_score.json"),
                            a.score_gpus, logf, causal=True, timeout=a.score_cap,
                            env=child_env(run_dir, None, tmp_root=tmp_root))
        except TimeoutError:
            reasons.append(f"score: over the {a.score_cap:.0f} s cap")
            raise
        finally:
            res["score_seconds"] = round(time.perf_counter() - t_sc, 2)
        res["dev_score"] = {k: d.get(k) for k in ("bpb", "bpb_reply", "bpb_tool_call", "bpb_tool_args", "bpb_all",
                                                   "sessions", "tokens")}
        res["dev_bpb"] = d.get("bpb_tool_args")
        res["dev_bpb_tool_args"] = d.get("bpb_tool_args")
        res["dev_bpb_reply"] = d.get("bpb_reply")
        res["dev_bpb_tool_call"] = d.get("bpb_tool_call")
        res["dev_bpb_all"] = d.get("bpb_all")
        res["dev_bpb_reply_and_calls"] = d.get("bpb")
        res["roundtrip_check"] = d["roundtrip_check"]
        res["causal_check"] = d["causal_check"]
        res["offsets_check"] = d.get("offsets_check", True)
        res["seeds"][str(s)] = {"seed": s, "dev_bpb_tool_args": res["dev_bpb"], "train_seconds": res["train_seconds"],
                                "steps": res["steps"]}
        for k, why in (("roundtrip_check", "roundtrip check failed"), ("causal_check", "causal check failed"),
                       ("offsets_check", "token offsets do not rebuild the text")):
            if not res[k]:
                reasons.append(f"score: {why}")
        if not IT.is_finite_number(res["dev_bpb"]):
            reasons.append("score: no finite bpb_tool_args")
        res["ok"] = not reasons
    except StopIteration:
        pass
    except Exception as e:
        res["error"] = f"{stage}: {type(e).__name__}: {e}"
        traceback.print_exc(file=logf)
        _log(f"FAILED: {res['error']}", logf)
        if not reasons:
            reasons.append(res["error"])
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    res["init_invalid_reason"] = None if res["init_valid"] else ("; ".join(reasons) or res["error"])
    if reasons and res["init_valid"]:
        res["error"] = res["error"] or "; ".join(reasons)
    res["wall_seconds"] = round(time.time() - t_all, 2)
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    _log(f"result: ok={res['ok']} init_valid={res['init_valid']} dev_bpb={res['dev_bpb']} steps={res['steps']} "
         f"train_seconds={res['train_seconds']} reason={res['init_invalid_reason'] or res['error']}", logf)
    logf.close()
    sys.exit(0 if res["ok"] else 1)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "final", "speedrun", "gau2", "init"], required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--data", required=True, help="dir with train/ and dev/")
    ap.add_argument("--dev-sessions", default=None, help="override path to dev sessions.jsonl.gz (speedrun mount isolation)")
    ap.add_argument("--heldout", default=None, help="dir with sessions.jsonl.gz (final mode)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default=None, help="train/speedrun: 0; final: 0,1")
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--score-gpus", type=int, default=8)
    ap.add_argument("--no-appl", action="store_true")
    ap.add_argument("--stream", default=os.environ.get("NANOTB_GAU2_STREAM", "/gau2/stream"), help="gau2: judge-fed stream")
    ap.add_argument("--tokenizer", default=os.environ.get("NANOTB_GAU2_TOKENIZER_SRC", "/gau2/tokenizer/custom_tok.json"),
                    help="gau2: campaign CopyTikTok")
    ap.add_argument("--train-cap", type=float, default=3600.0, help="gau2: launch-to-checkpoint cap (s)")
    ap.add_argument("--score-cap", type=float, default=600.0, help="gau2: dev scoring cap (s)")
    ap.add_argument("--gau2-steps", type=int, default=4959, help="gau2: steps served (4,959; tests use fewer)")
    ap.add_argument("--init-steps", type=int, default=4959, help="init: training steps (4,959; the smoke runs fewer)")
    ap.add_argument("--init-check-only", action="store_true", help="init: stop after the init checks (no training)")
    ap.add_argument("--init-gen-timeout", type=float, default=120.0, help="init: wall cap of init_gen per size (s)")
    ap.add_argument("--init-train-cap", type=float, default=2100.0, help="init: training wall cap (s; 35 min)")
    ap.add_argument("--init-kernel-set", default="", help="init: --kernel_set override (default: FROZEN.json, gd_g1 at 130m)")
    ap.add_argument("--init-data-seed", type=int, default=0,
                    help="init: the trainer's --seed (data order, runtime RNG, MTP adapter init), the same for every run")
    ap.add_argument("--ink", default="", help="init: frozen trainer dir (default nanotb.init_common.default_ink_dir())")
    ap.add_argument("--init-store", default=INIT_STORE, help="init: Inkling data store (judge only)")
    ap.add_argument("--init-tokenizer", default="", help="init: custom_tok.json (default <init-store>/custom_tok.json)")
    ap.add_argument("--scored-size", default="", help="init, host only: the ladder size trained and scored (default "
                    "nanotb.init_common.SCORED_SIZE = 130m; 300m for docs/init/ladder300/run300.sh)")
    return ap


def main():
    ap = build_parser()
    a = ap.parse_args()
    seeds = [int(s) for s in (a.seeds or ("0" if a.mode in ("train", "speedrun", "gau2", "init") else "0,1")).split(",")]
    if a.mode == "init" and len(seeds) != 1:
        ap.error("--mode init runs a single seed")
    if a.mode == "final" and not a.heldout:
        ap.error("--mode final needs --heldout")
    if a.mode == "speedrun" and len(seeds) != 1:
        ap.error("--mode speedrun runs a single seed")
    out = os.path.abspath(a.out)
    _makedirs(out)
    logf = open(os.path.join(out, "judge.log"), "a")
    t_all = time.time()
    if a.mode == "speedrun":
        run_speedrun(a, seeds, out, logf, t_all)
    if a.mode == "gau2":
        run_gau2(a, seeds, out, logf, t_all)
    if a.mode == "init":
        run_init(a, seeds, out, logf, t_all)
    budget = clock.budget_seconds()
    wall_cap = float(os.environ.get("NANOTB_WALL_SECONDS", budget + 600))
    res = {"mode": a.mode, "submission": os.path.abspath(a.submission), "seeds": {}, "budget": budget,
           "wall_cap": wall_cap, "ok": False, "error": None}
    try:
        data = data_view(a.data, os.path.join(out, "data"))
        for s in seeds:
            sd = os.path.join(out, f"seed{s}")
            code = prepare_code(os.path.abspath(a.submission), os.path.join(sd, "code"))
            run_dir = os.path.join(sd, "run")
            r = {"seed": s}
            res["seeds"][str(s)] = r
            r.update(train_one(code, data, run_dir, s, a.nproc, budget, wall_cap, logf))
            first = s == seeds[0]
            if a.mode == "train":
                d = score_split(code, run_dir, os.path.join(data, "dev", "sessions.jsonl.gz"),
                                os.path.join(sd, "dev_score.json"), a.score_gpus, logf)
                r.update(dev_bpb=d["bpb"], dev_bpb_reply=d.get("bpb_reply"), dev_bpb_tool_call=d.get("bpb_tool_call"),
                         dev_bpb_tool_args=d.get("bpb_tool_args"),
                         dev_bpb_all=d.get("bpb_all"), roundtrip_check=d["roundtrip_check"],
                         offsets_check=d.get("offsets_check", True), causal_check=d["causal_check"],
                         causal_max_diff=d["causal"]["max_diff"] if d["causal"] else None)
            else:
                h = score_split(code, run_dir, os.path.join(os.path.abspath(a.heldout), "sessions.jsonl.gz"),
                                os.path.join(sd, "heldout_score.json"), a.score_gpus, logf)
                d = score_split(code, run_dir, os.path.join(data, "dev", "sessions.jsonl.gz"),
                                os.path.join(sd, "dev_score.json"), a.score_gpus, logf, causal=False)
                r.update(bpb=h["bpb"], bpb_reply=h.get("bpb_reply"), bpb_tool_call=h.get("bpb_tool_call"), bpb_tool_args=h.get("bpb_tool_args"),
                         dev_bpb_tool_args=d.get("bpb_tool_args"), bpb_all=h.get("bpb_all"), dev_bpb=d["bpb"], dev_bpb_all=d.get("bpb_all"),
                         roundtrip_check=h["roundtrip_check"] and d["roundtrip_check"],
                         offsets_check=h.get("offsets_check", True) and d.get("offsets_check", True),
                         causal_check=h["causal_check"], causal_max_diff=h["causal"]["max_diff"] if h["causal"] else None)
                if first and not a.no_appl:
                    from nanotb import appl
                    _log("APPL (seed %d)" % s, logf)
                    with open(os.path.join(sd, "appl.json.log"), "w") as lg:
                        ap_ = appl.run(code, run_dir, os.path.join(sd, "appl.json"), gpus=a.score_gpus,
                                       log=lg if a.score_gpus else None, timeout=SCORE_TIMEOUT)
                    r["appl"] = {sp: v["agenticppl"] for sp, v in ap_["splits"].items()}
                    r["appl_picks"] = next(iter(ap_["splits"].values()))["picks_name"]
                    _log(f"  APPL {r['appl']} ({r['appl_picks']}, bits, lower is better)", logf)
        S = [res["seeds"][str(s)] for s in seeds]
        res["train_seconds"] = [x["train_seconds"] for x in S] if len(S) > 1 else S[0]["train_seconds"]
        res["roundtrip_check"] = all(x["roundtrip_check"] for x in S)
        res["causal_check"] = all(x["causal_check"] for x in S)
        res["offsets_check"] = all(x.get("offsets_check", True) for x in S)
        if a.mode == "train":
            res["dev_bpb"] = S[0]["dev_bpb"]
            res["dev_bpb_reply"] = S[0].get("dev_bpb_reply")
            res["dev_bpb_tool_call"] = S[0].get("dev_bpb_tool_call")
            res["dev_bpb_tool_args"] = S[0].get("dev_bpb_tool_args")
            res["dev_bpb_all"] = S[0].get("dev_bpb_all")
        else:
            for x in S:
                res[f"bpb_seed{x['seed']}"] = x["bpb"]
            res["bpb_mean"] = sum(x["bpb"] for x in S) / len(S)
            for k in ("bpb_reply", "bpb_tool_call", "bpb_tool_args", "dev_bpb_tool_args"):
                if all(x.get(k) is not None for x in S):
                    res[k + "_mean"] = sum(x[k] for x in S) / len(S)
            res["bpb_all_mean"] = sum(x.get("bpb_all") or 0 for x in S) / len(S)
            res["dev_bpb_mean"] = sum(x["dev_bpb"] for x in S) / len(S)
            res["appl"] = S[0].get("appl")
        res["ok"] = res["roundtrip_check"] and res["causal_check"] and res["offsets_check"]
        if not res["ok"]:
            res["error"] = ("roundtrip check failed" if not res["roundtrip_check"] else
                            "token offsets do not rebuild the text" if not res["offsets_check"] else "causal check failed")
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc(file=logf)
        _log(f"FAILED: {res['error']}", logf)
    res["wall_seconds"] = time.time() - t_all
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    _log(f"result: ok={res['ok']} " + ", ".join(f"{k}={res[k]:.5f}" for k in ("dev_bpb", "bpb_mean") if
                                               isinstance(res.get(k), float)), logf)
    logf.close()
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
