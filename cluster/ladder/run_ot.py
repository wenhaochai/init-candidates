"""Drive one overtrain run inside a resumable wq job: score pending eval checkpoints, train the next segment, repeat.

    python run_ot.py --size 130m --run STORE_RUN_DIR --curve nanosft/overtrain/130m/curve.jsonl [-- train_ot args]

Each eval checkpoint (RUN/eval/step_N) is scored on the dev split by the LIVE judge's scorer (live/nanotb/score.py,
causal, the model's full 32768 context, dump='all': dev_score.json + .alltokens.npz + .sessions.jsonl next to it), on the
job's 8 GPUs after the training processes have exited; one row per checkpoint goes to the curve. Exit codes (wq --partial):
0 = all steps trained and every eval scored; 99 = out of time, resume on the next host; 1 = failure.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
LIVE = "/scratch/gpfs/KARTHIKN/wc9403/project/nanotb/live/versions/20261201-232053-dump"   # the scorer of the published ladder curves
DEV_SESSIONS = "/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_public/dev/dev/sessions.jsonl.gz"
PY = sys.executable


def log(*a):
    print(time.strftime("%F %T"), "run_ot:", *a, flush=True)


def scored_steps(curve):
    if not os.path.exists(curve):
        return set()
    return {json.loads(l)["step"] for l in open(curve) if l.strip()}


def score_one(d, curve, size, limit):
    sys.path.insert(0, LIVE)
    from nanotb import score   # live/nanotb (a versioned symlink; its target is recorded)
    version = os.path.realpath(os.path.join(LIVE, "nanotb"))
    meta = json.load(open(os.path.join(d, "config.json")))["meta"]
    out = os.path.join(d, "dev_score.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = LIVE
    t0 = time.time()
    with open(out + ".log", "w") as lg:
        r = score.run(os.path.join(HERE, "code"), d, DEV_SESSIONS, out, gpus=8, limit=limit, env=env, causal=True,
                      log=lg, dump="all")
    row = {"size": size, "step": meta["step"], "tokens_seen": meta["tokens_seen"],
           "frac": meta["step"] / meta["total_steps"], "bpb_tool_args": r.get("bpb_tool_args"), "bpb": r["bpb"],
           "bpb_all": r.get("bpb_all"), "bpb_reply": r.get("bpb_reply"), "bpb_tool_call": r.get("bpb_tool_call"),
           "sessions": r["sessions"], "tokens": r["tokens"], "roundtrip_check": r["roundtrip_check"],
           "causal_check": r["causal_check"], "score_seconds": round(time.time() - t0, 1),
           "dump_seconds": r.get("dump_seconds"), "ckpt": d, "scorer": version, "limit": limit,
           "scored_at": time.strftime("%FT%T")}
    with open(curve, "a") as f:
        f.write(json.dumps(row) + "\n")
    log("scored", json.dumps(row))
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--curve", required=True)
    ap.add_argument("--score_limit", type=int, default=None)   # smoke: score only this many dev sessions
    ap.add_argument("--score_est_s", type=float, default=900)  # time kept for scoring one eval checkpoint
    ap.add_argument("--min_train_s", type=float, default=1800)  # do not start a segment with less than this left
    ap.add_argument("--max_segments", type=int, default=100)
    a, rest = ap.parse_known_args()
    rest = [x for x in rest if x != "--"]
    os.makedirs(a.run, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.curve)), exist_ok=True)
    end = float(os.environ.get("SLURM_JOB_END_TIME") or time.time() + 86400) - 120
    log(f"size {a.size} run {a.run}; {(end - time.time()) / 3600:.2f} h until the job's end")
    fails = 0
    for seg in range(a.max_segments):
        done = scored_steps(a.curve)
        for d in sorted(glob.glob(os.path.join(a.run, "eval", "step_*"))):
            if d.endswith(".tmp") or int(d.rsplit("_", 1)[1]) in done:
                continue
            if end - time.time() < a.score_est_s:
                log("no time to score", d); sys.exit(99)
            score_one(d, a.curve, a.size, a.score_limit)
        plan = json.load(open(os.path.join(a.run, "plan.json"))) if os.path.exists(os.path.join(a.run, "plan.json")) else None
        mp = os.path.join(a.run, "ckpt", "latest", "meta.json")
        step = json.load(open(mp))["step"] if os.path.exists(mp) else 0
        if plan and step >= plan["total_steps"]:
            missing = [e for e in plan["eval_steps"] if e not in scored_steps(a.curve)]
            if not missing:
                log(f"DONE: {step} steps, all {len(plan['eval_steps'])} evals scored"); sys.exit(0)
            log("finished training but evals unscored and no checkpoint dir:", missing); sys.exit(1)
        if end - time.time() < a.min_train_s:
            log("too little time for a training segment"); sys.exit(99)
        cmd = [PY, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8", os.path.join(HERE, "train_ot.py"), "--size", a.size,
               "--run", a.run, "--deadline", str(end - a.score_est_s)] + rest
        log("segment", seg, "from step", step, ":", " ".join(cmd))
        rc = subprocess.call(cmd)
        if rc != 0:
            fails += 1
            log("train_ot exit", rc, f"(failure {fails} of 2 allowed per job start)")
            if fails > 2:
                sys.exit(1)
            continue
        step2 = json.load(open(mp))["step"] if os.path.exists(mp) else 0
        if step2 == step:
            log("segment made no progress"); sys.exit(1 if end - time.time() > a.min_train_s else 99)
    sys.exit(99)


if __name__ == "__main__":
    main()
