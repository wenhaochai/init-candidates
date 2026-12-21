#!/usr/bin/env python3
"""Data build step 1: normalize raw OpenHands trajectories (Flash parquet and/or Pro JSONL) into structured JSONL records.

Sources:
  flash  nvidia/Open-SWE-Traces v1.1, data/openhands/deepseek_v4_flash_0731/{scale-swe,swe-rebench-v2}/*.parquet
  pro    AweAI-Team/Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k (*.jsonl), with repository names resolved from
         matching Flash tasks and AweAI-Team/Scale-SWE's task metadata table (processed_to_upload.jsonl).

Record schema:
  {id, model, dataset, task_source, instance_id, repo, language, category, license, resolved,
   finish_reason, system, messages: [{role: user|assistant|tool, content, thinking?, tool_calls?: [{name, arguments}]}],
   tools, repo_key}
  - assistant `content` has any <think>...</think> stripped into `thinking` (kept as context, never scored).
  - tool-call `arguments` is a JSON string.

Usage:
  python data/convert.py --source flash --raw-dir ./raw_data --out-dir ./work
  python data/convert.py --source both  --raw-dir ./raw_data --out-dir ./work --workers 16
"""
import argparse
import glob
import gzip
import json
from multiprocessing import Pool
import os
import re
import zlib

THINK = re.compile(r"<think>(.*?)</think>\s*", re.S)


def norm_messages(msgs):
    """Return (system, messages) in normalized record format."""
    system, out = None, []
    for m in msgs:
        r, c = m.get("role"), m.get("content") or ""
        if isinstance(c, list):
            c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
        if r == "system":
            system = c
            continue
        rec = {"role": r, "content": c}
        if r == "assistant":
            th = [m["reasoning_content"]] if m.get("reasoning_content") else []
            th += THINK.findall(c)
            rec["content"] = THINK.sub("", c).strip()
            if th:
                rec["thinking"] = "\n\n".join(t.strip() for t in th)
            calls = []
            for tc in m.get("tool_calls") or []:
                f = tc.get("function", tc)
                a = f.get("arguments")
                calls.append({
                    "name": f.get("name"),
                    "arguments": a if isinstance(a, str) else json.dumps(a, ensure_ascii=False),
                })
            if calls:
                rec["tool_calls"] = calls
        elif r not in ("user", "tool"):
            continue
        out.append(rec)
    return system, out


def repo_key_of(r):
    """Lowercased owner_repo split key."""
    if r.get("repo"):
        return r["repo"].replace("/", "_").lower()
    return r["instance_id"].rsplit("_pr", 1)[0].lower()


def _gzip1(data: bytes) -> bytes:
    c = zlib.compressobj(1, zlib.DEFLATED, zlib.MAX_WBITS | 16)
    return c.compress(data) + c.flush()


def find_flash_parquets(raw_dir, open_swe_dir=None):
    roots = [open_swe_dir] if open_swe_dir else [raw_dir, os.path.join(raw_dir, "open_swe_traces")]
    for root in roots:
        if not root:
            continue
        pat = os.path.join(root, "data", "openhands", "deepseek_v4_flash_0731", "*", "*.parquet")
        files = sorted(glob.glob(pat))
        if files:
            return files
    raise FileNotFoundError(
        f"No DeepSeek-V4-Flash parquet shards found under {open_swe_dir or raw_dir} "
        "(expected data/openhands/deepseek_v4_flash_0731/*/*.parquet)"
    )


def find_pro_jsonl(raw_dir, pro_dir=None):
    roots = [pro_dir] if pro_dir else [os.path.join(raw_dir, "scale_swe_distilled_pro"), raw_dir]
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        files = sorted(
            p for p in glob.glob(os.path.join(root, "*.jsonl"))
            if os.path.basename(p) != "processed_to_upload.jsonl"
        )
        if files:
            return files[0]
    raise FileNotFoundError(
        f"No Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k JSONL found under {pro_dir or raw_dir}"
    )


def find_scale_swe_meta(raw_dir, scale_swe_dir=None):
    candidates = []
    if scale_swe_dir:
        candidates.append(
            scale_swe_dir if os.path.isfile(scale_swe_dir) else os.path.join(scale_swe_dir, "processed_to_upload.jsonl")
        )
    candidates.extend([
        os.path.join(raw_dir, "scale_swe", "processed_to_upload.jsonl"),
        os.path.join(raw_dir, "processed_to_upload.jsonl"),
    ])
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return None


def _convert_flash_row(r, src):
    md = r["metadata"] if isinstance(r["metadata"], dict) else json.loads(r["metadata"] or "{}")
    msgs = r["messages"] if isinstance(r["messages"], list) else json.loads(r["messages"])
    system, ms = norm_messages(msgs)
    tl = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
    tools = json.dumps([json.loads(x) if isinstance(x, str) else x for x in tl], ensure_ascii=False)
    rec = {
        "id": "flash/" + r["trajectory_id"],
        "model": "DeepSeek-V4-Flash-0731",
        "dataset": "nvidia/Open-SWE-Traces@v1.1",
        "task_source": src,
        "instance_id": r["instance_id"],
        "repo": r["repo"],
        "language": r["language"],
        "category": md.get("category"),
        "license": r["license"],
        "resolved": int(r["resolved"]),
        "finish_reason": None,
        "system": system,
        "messages": ms,
        "tools": tools,
    }
    rec["repo_key"] = repo_key_of(rec)
    return rec


def load_flash(raw_dir, limit=0, open_swe_dir=None):
    import pyarrow.parquet as pq

    rows = []
    for f in find_flash_parquets(raw_dir, open_swe_dir=open_swe_dir):
        src = os.path.basename(os.path.dirname(f))
        for b in pq.ParquetFile(f).iter_batches(batch_size=512):
            for r in b.to_pylist():
                rows.append(_convert_flash_row(r, src))
                if limit and len(rows) >= limit:
                    return rows
    return rows


def _flash_file_worker(args):
    path, cap = args
    import pyarrow.parquet as pq

    src = os.path.basename(os.path.dirname(path))
    lines = []
    meta = []
    missing_repo = 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=512):
        for r in b.to_pylist():
            rec = _convert_flash_row(r, src)
            lines.append((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
            meta.append((rec["instance_id"], rec["repo"], rec["repo_key"], rec["language"], rec["license"]))
            if rec["repo"] is None:
                missing_repo += 1
            if cap and len(lines) >= cap:
                break
        if cap and len(lines) >= cap:
            break
    return (_gzip1(b"".join(lines)) if lines else b""), meta, missing_repo


def write_flash(raw_dir, out_path, limit=0, workers=1, open_swe_dir=None):
    files = find_flash_parquets(raw_dir, open_swe_dir=open_swe_dir)
    repo_of = {}
    by_key = {}
    total = 0
    missing_repo = 0

    with open(out_path, "wb") as fo:
        if limit or workers <= 1:
            for f in files:
                rem = (limit - total) if limit else 0
                gz, meta, miss = _flash_file_worker((f, rem))
                if gz:
                    fo.write(gz)
                for iid, repo, rk, lang, lic in meta:
                    repo_of[iid] = repo
                    by_key.setdefault(rk, (repo, lang, lic))
                total += len(meta)
                missing_repo += miss
                if limit and total >= limit:
                    break
        else:
            with Pool(min(workers, len(files))) as pool:
                for gz, meta, miss in pool.imap(_flash_file_worker, [(f, 0) for f in files]):
                    if gz:
                        fo.write(gz)
                    for iid, repo, rk, lang, lic in meta:
                        repo_of[iid] = repo
                        by_key.setdefault(rk, (repo, lang, lic))
                    total += len(meta)
                    missing_repo += miss

    if total == 0:
        with open(out_path, "wb") as fo:
            fo.write(_gzip1(b""))
    return total, missing_repo, repo_of, by_key


def _load_flash_lookup_from_gz(flash_gz):
    repo_of = {}
    by_key = {}
    with gzip.open(flash_gz, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            repo_of[r["instance_id"]] = r["repo"]
            by_key.setdefault(r["repo_key"], (r["repo"], r["language"], r["license"]))
    return repo_of, by_key


def build_pro_lookups(raw_dir, out_dir, open_swe_dir=None, scale_swe_dir=None, flash_lookup=None, require_meta=False):
    if flash_lookup is not None:
        repo_of, by_key = dict(flash_lookup[0]), dict(flash_lookup[1])
    else:
        flash_gz = os.path.join(out_dir, "flash.jsonl.gz")
        if os.path.isfile(flash_gz):
            repo_of, by_key = _load_flash_lookup_from_gz(flash_gz)
        else:
            _, _, repo_of, by_key = _scan_flash_metadata(raw_dir, open_swe_dir=open_swe_dir)

    meta_path = find_scale_swe_meta(raw_dir, scale_swe_dir=scale_swe_dir)
    if meta_path:
        with open(meta_path, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                if d.get("user") and d.get("repo"):
                    repo_of.setdefault(d["instance_id"], f"{d['user']}/{d['repo']}")
    elif require_meta:
        raise FileNotFoundError(
            f"Scale-SWE metadata file processed_to_upload.jsonl not found under {scale_swe_dir or raw_dir}"
        )

    meta_repo = {v.replace("/", "_").lower(): v for v in repo_of.values() if v}
    return repo_of, by_key, meta_repo


def _scan_flash_metadata(raw_dir, open_swe_dir=None):
    import pyarrow.parquet as pq

    repo_of = {}
    by_key = {}
    total = 0
    missing = 0
    cols = ["instance_id", "repo", "language", "license"]
    for f in find_flash_parquets(raw_dir, open_swe_dir=open_swe_dir):
        for b in pq.ParquetFile(f).iter_batches(batch_size=2048, columns=cols):
            for r in b.to_pylist():
                total += 1
                if r["repo"] is None:
                    missing += 1
                rk = repo_key_of(r)
                repo_of[r["instance_id"]] = r["repo"]
                by_key.setdefault(rk, (r["repo"], r["language"], r["license"]))
    return total, missing, repo_of, by_key


_PRO_LOOKUP = None


def _init_pro_worker(lookup):
    global _PRO_LOOKUP
    _PRO_LOOKUP = lookup


def _convert_pro_line(line, lookup):
    repo_of, by_key, meta_repo = lookup
    d = json.loads(line)
    ei = d.get("extra_info") or {}
    iid = ei.get("instance_id")
    system, ms = norm_messages([{"role": "system", "content": d.get("system")}] + d["messages"])
    tools_val = d.get("tools")
    tools = tools_val if isinstance(tools_val, str) else json.dumps(tools_val, ensure_ascii=False)
    rec = {
        "id": "pro/" + d["id"],
        "model": "DeepSeek-V4-Pro-High",
        "dataset": "AweAI-Team/Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k",
        "task_source": "scale-swe",
        "instance_id": iid,
        "repo": repo_of.get(iid),
        "language": None,
        "category": None,
        "license": None,
        "resolved": int(str(ei.get("success")).lower() == "true"),
        "finish_reason": ei.get("finish_reason"),
        "system": system,
        "messages": ms,
        "tools": tools,
    }
    rk = repo_key_of(rec)
    repo, lang, lic = by_key.get(rk, (None, None, None))
    if not rec["repo"]:
        owner, _, name = rk.partition("_")
        rec["repo"] = repo or meta_repo.get(rk) or (f"{owner}/{name}" if name else None)
    rec["language"] = lang or "python"
    rec["license"] = lic
    rec["repo_key"] = rk
    return rec


def _pro_chunk_worker(lines):
    out = []
    missing = 0
    for ln in lines:
        rec = _convert_pro_line(ln, _PRO_LOOKUP)
        if rec["repo"] is None:
            missing += 1
        out.append((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
    return (_gzip1(b"".join(out)) if out else b""), len(out), missing


def _iter_jsonl_chunks(path, limit=0, chunk_lines=128):
    buf = []
    seen = 0
    with open(path, "rb") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            buf.append(ln)
            seen += 1
            if len(buf) >= chunk_lines:
                yield buf
                buf = []
            if limit and seen >= limit:
                break
    if buf:
        yield buf


def load_pro(raw_dir, lookup, limit=0, pro_dir=None):
    rows = []
    pro_path = find_pro_jsonl(raw_dir, pro_dir=pro_dir)
    with open(pro_path, "rb") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            rows.append(_convert_pro_line(ln, lookup))
            if limit and len(rows) >= limit:
                break
    return rows


def write_pro(raw_dir, out_path, lookup, limit=0, workers=1, pro_dir=None):
    pro_path = find_pro_jsonl(raw_dir, pro_dir=pro_dir)
    total = 0
    missing_repo = 0
    with open(out_path, "wb") as fo:
        if workers <= 1:
            _init_pro_worker(lookup)
            for chunk in _iter_jsonl_chunks(pro_path, limit=limit):
                gz, n, miss = _pro_chunk_worker(chunk)
                if gz:
                    fo.write(gz)
                total += n
                missing_repo += miss
        else:
            with Pool(workers, initializer=_init_pro_worker, initargs=(lookup,)) as pool:
                for gz, n, miss in pool.imap(_pro_chunk_worker, _iter_jsonl_chunks(pro_path, limit=limit)):
                    if gz:
                        fo.write(gz)
                    total += n
                    missing_repo += miss
    if total == 0:
        with open(out_path, "wb") as fo:
            fo.write(_gzip1(b""))
    return total, missing_repo


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--source",
        choices=["flash", "pro", "both"],
        default="flash",
        help="Upstream trajectory source(s) to normalize",
    )
    ap.add_argument("--raw-dir", required=True, help="Root directory containing downloaded upstream dataset files")
    ap.add_argument("--out-dir", required=True, help="Output work directory for normalized .jsonl.gz files")
    ap.add_argument("--open-swe-dir", default=None, help="Optional override directory for nvidia/Open-SWE-Traces")
    ap.add_argument("--pro-dir", default=None, help="Optional override directory for Scale-SWE Pro JSONL")
    ap.add_argument("--scale-swe-dir", default=None, help="Optional override directory or file for Scale-SWE metadata")
    ap.add_argument("--workers", type=int, default=8, help="Worker processes for parallel file/chunk conversion")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on rows per source for smoke testing (0 = all)")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    cap = f", limit={a.limit}" if a.limit else ""
    flash_lookup = None

    if a.source in ("flash", "both"):
        out_flash = os.path.join(a.out_dir, "flash.jsonl.gz")
        n_fl, miss_fl, repo_of, by_key = write_flash(
            a.raw_dir, out_flash, limit=a.limit, workers=max(1, a.workers), open_swe_dir=a.open_swe_dir
        )
        flash_lookup = (repo_of, by_key)
        print(f"flash: {n_fl} rows -> {out_flash} (repo missing: {miss_fl}{cap})")

    if a.source in ("pro", "both"):
        lookup = build_pro_lookups(
            a.raw_dir,
            a.out_dir,
            open_swe_dir=a.open_swe_dir,
            scale_swe_dir=a.scale_swe_dir,
            flash_lookup=flash_lookup,
        )
        out_pro = os.path.join(a.out_dir, "pro.jsonl.gz")
        n_pr, miss_pr = write_pro(
            a.raw_dir, out_pro, lookup, limit=a.limit, workers=max(1, a.workers), pro_dir=a.pro_dir
        )
        print(f"pro: {n_pr} rows -> {out_pro} (repo missing: {miss_pr}{cap})")


if __name__ == "__main__":
    main()
