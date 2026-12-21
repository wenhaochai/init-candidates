#!/usr/bin/env python3
"""Download raw Hugging Face files for any subset of the 21-source SWE-PreTrain training mix.

Reads `data/mix_sources.json` and calls `huggingface_hub.snapshot_download` (or `hf_hub_download` when `--file`
is given) into structured subdirectories under `--raw-dir`, reusing any files already present on disk.

Usage:
    # Download all 21 sources (plus Scale-SWE repo metadata for source `a`) and the default tokenizer
    python data/download_mix.py --raw-dir ./raw_data --tokenizer-dir ./swe_pretrain_data/tokenizer

    # Download a subset of sources (comma-separated ids or group aliases: all, extra, b, c, d)
    python data/download_mix.py --raw-dir ./raw_data --sources train,a,b1,d1

    # Download one specific file from a source (for verification or incremental mirrors)
    python data/download_mix.py --raw-dir ./raw_data --sources b4 \
        --file data/openhands/qwen38_27b/scale-swe/train-00005-of-00006.parquet
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
SOURCES_JSON = os.path.join(HERE, "mix_sources.json")

DATASET_SUBDIRS = {
    "nvidia/Open-SWE-Traces": "open_swe_traces",
    "AweAI-Team/Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k": "scale_swe_distilled_pro",
    "AweAI-Team/Scale-SWE": "scale_swe",
    "nvidia/Nemotron-SFT-Agentic-v4": "nemotron_sft_agentic_v4",
}


def load_mix_spec(path=SOURCES_JSON):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_source_names(spec, raw_arg):
    all_names = [s["source"] for s in spec["sources"]]
    by_name = {s["source"]: s for s in spec["sources"]}
    if not raw_arg or raw_arg.strip() == "all":
        return all_names
    groups = {
        "all": all_names,
        "extra": [n for n in all_names if n != "train"],
        "b": [n for n in all_names if n.startswith("b")],
        "c": [n for n in all_names if n.startswith("c")],
        "d": [n for n in all_names if n.startswith("d")],
    }
    chosen = []
    seen = set()
    for tok in raw_arg.split(","):
        tok = tok.strip()
        if not tok:
            continue
        expanded = groups.get(tok, [tok])
        for name in expanded:
            if name not in by_name:
                raise ValueError(f"Unknown source {name!r}; valid sources: {', '.join(all_names)}")
            if name not in seen:
                seen.add(name)
                chosen.append(name)
    if not chosen:
        raise ValueError("No sources selected")
    return chosen


def dataset_local_dir(raw_dir, dataset_id, overrides):
    if dataset_id in overrides and overrides[dataset_id]:
        return overrides[dataset_id]
    if dataset_id == "nvidia/Open-SWE-Traces":
        # Reuse flat <raw_dir>/data/... layout created by data/download_dev.py when present
        if os.path.isdir(os.path.join(raw_dir, "data")) and not os.path.isdir(os.path.join(raw_dir, "open_swe_traces")):
            return raw_dir
    sub = DATASET_SUBDIRS.get(dataset_id, dataset_id.replace("/", "__"))
    return os.path.join(raw_dir, sub)


def copy_license_files(nemotron_dir=None, tokenizer_dir=None):
    lic_dir = os.path.join(REPO_ROOT, "LICENSES")
    if nemotron_dir and os.path.isdir(nemotron_dir):
        omdw = os.path.join(lic_dir, "OpenMDW-1.1.txt")
        if os.path.isfile(omdw):
            shutil.copy2(omdw, os.path.join(nemotron_dir, "LICENSE.OpenMDW-1.1"))
    if tokenizer_dir and os.path.isdir(tokenizer_dir):
        for src_name, dst_name in (("Llama-3-LICENSE.txt", "LICENSE"), ("Llama-3-NOTICE.txt", "NOTICE")):
            src = os.path.join(lic_dir, src_name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(tokenizer_dir, dst_name))


def download_selected(
    raw_dir,
    sources="all",
    tokenizer_dir=None,
    single_file=None,
    with_scale_swe_meta=None,
    max_workers=8,
    dir_overrides=None,
    spec_path=SOURCES_JSON,
):
    from huggingface_hub import hf_hub_download, snapshot_download

    spec = load_mix_spec(spec_path)
    selected_names = resolve_source_names(spec, sources)
    by_name = {s["source"]: s for s in spec["sources"]}
    overrides = dir_overrides or {}
    os.makedirs(raw_dir, exist_ok=True)

    if single_file:
        if len(selected_names) != 1:
            raise ValueError("--file requires selecting exactly one source in --sources")
        entry = by_name[selected_names[0]]
        dst_dir = dataset_local_dir(raw_dir, entry["dataset_id"], overrides)
        os.makedirs(dst_dir, exist_ok=True)
        print(f"[{entry['source']}] Downloading {entry['dataset_id']}@{entry['revision']}:{single_file} -> {dst_dir} ...")
        out_path = hf_hub_download(
            repo_id=entry["dataset_id"],
            repo_type="dataset",
            revision=entry["revision"],
            filename=single_file,
            local_dir=dst_dir,
        )
        if entry["dataset_id"] == "nvidia/Nemotron-SFT-Agentic-v4":
            copy_license_files(nemotron_dir=dst_dir)
        return [out_path]

    # Group patterns by (dataset_id, revision) while preserving source order
    grouped = []
    group_index = {}
    for name in selected_names:
        entry = by_name[name]
        key = (entry["dataset_id"], entry["revision"])
        if key not in group_index:
            group_index[key] = len(grouped)
            grouped.append({"dataset_id": entry["dataset_id"], "revision": entry["revision"], "sources": [], "patterns": []})
        g = grouped[group_index[key]]
        g["sources"].append(name)
        for pat in entry["path_patterns"]:
            if pat not in g["patterns"]:
                g["patterns"].append(pat)

    need_meta = with_scale_swe_meta if with_scale_swe_meta is not None else ("a" in selected_names)
    if need_meta:
        meta = spec["auxiliary_datasets"]["scale_swe_meta"]
        grouped.append({
            "dataset_id": meta["dataset_id"],
            "revision": meta["revision"],
            "sources": ["scale_swe_meta"],
            "patterns": list(meta["path_patterns"]),
        })

    downloaded_dirs = []
    for g in grouped:
        dst_dir = dataset_local_dir(raw_dir, g["dataset_id"], overrides)
        os.makedirs(dst_dir, exist_ok=True)
        label = ",".join(g["sources"])
        print(f"[{label}] Downloading {g['dataset_id']} (revision={g['revision']}) into {dst_dir} ...")
        snapshot_download(
            repo_id=g["dataset_id"],
            repo_type="dataset",
            revision=g["revision"],
            local_dir=dst_dir,
            allow_patterns=g["patterns"],
            max_workers=max_workers,
        )
        if g["dataset_id"] == "nvidia/Nemotron-SFT-Agentic-v4":
            copy_license_files(nemotron_dir=dst_dir)
        downloaded_dirs.append(dst_dir)

    if tokenizer_dir:
        tok_spec = spec["auxiliary_datasets"]["tokenizer"]
        os.makedirs(tokenizer_dir, exist_ok=True)
        print(f"[tokenizer] Downloading {tok_spec['repo_id']} into {tokenizer_dir} ...")
        snapshot_download(
            repo_id=tok_spec["repo_id"],
            repo_type=tok_spec.get("repo_type", "model"),
            revision=tok_spec.get("revision", "main"),
            local_dir=tokenizer_dir,
            allow_patterns=tok_spec["path_patterns"],
            max_workers=max_workers,
        )
        copy_license_files(tokenizer_dir=tokenizer_dir)
        downloaded_dirs.append(tokenizer_dir)

    return downloaded_dirs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", required=True, help="Root directory for downloaded raw upstream datasets")
    ap.add_argument(
        "--sources",
        default="all",
        help="Comma-separated source names (train,a,b1..b5,c1..c12,d1,d2) or aliases (all, extra, b, c, d)",
    )
    ap.add_argument("--tokenizer-dir", default=None, help="Optional destination directory for tokenizer.json")
    ap.add_argument("--file", default=None, help="Optional single repo-relative filename to download for one source")
    ap.add_argument("--open-swe-dir", default=None, help="Override local directory for nvidia/Open-SWE-Traces")
    ap.add_argument("--pro-dir", default=None, help="Override local directory for Scale-SWE Pro trajectories")
    ap.add_argument("--scale-swe-dir", default=None, help="Override local directory for AweAI-Team/Scale-SWE metadata")
    ap.add_argument("--nemotron-dir", default=None, help="Override local directory for nvidia/Nemotron-SFT-Agentic-v4")
    ap.add_argument(
        "--scale-swe-meta",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Download AweAI-Team/Scale-SWE task metadata (default: enabled automatically when source `a` is selected)",
    )
    ap.add_argument("--max-workers", type=int, default=8, help="Concurrent download threads for snapshot_download")
    ap.add_argument(
        "--prefetch-kernels",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Also prefetch kernels-community/flash-attn3 (version=1) into HF cache (requires CUDA PyTorch)",
    )
    a = ap.parse_args()

    overrides = {
        "nvidia/Open-SWE-Traces": a.open_swe_dir,
        "AweAI-Team/Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k": a.pro_dir,
        "AweAI-Team/Scale-SWE": a.scale_swe_dir,
        "nvidia/Nemotron-SFT-Agentic-v4": a.nemotron_dir,
    }
    try:
        download_selected(
            raw_dir=a.raw_dir,
            sources=a.sources,
            tokenizer_dir=a.tokenizer_dir,
            single_file=a.file,
            with_scale_swe_meta=a.scale_swe_meta,
            max_workers=a.max_workers,
            dir_overrides=overrides,
        )
    except ValueError as exc:
        ap.error(str(exc))

    if a.prefetch_kernels:
        sys.path.insert(0, HERE)
        from download_dev import prefetch_fa3_kernel

        prefetch_fa3_kernel()

    print("Done.")


if __name__ == "__main__":
    main()
