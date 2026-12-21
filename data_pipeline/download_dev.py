#!/usr/bin/env python3
"""Download raw nvidia/Open-SWE-Traces v1.1 Flash parquet files, the default tokenizer, and the FA3 kernel cache.

Usage:
    python data/download_dev.py --raw-dir ./raw_data --tokenizer-dir ./swe_pretrain_data/tokenizer
    python data/download_dev.py --kernels-only
"""
import argparse
import os
import shutil
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FA3_REPO = "kernels-community/flash-attn3"
FA3_VERSION = 1


def prefetch_fa3_kernel():
    """Prefetch kernels-community/flash-attn3 (version=1) into HF cache; exit non-zero on any failure."""
    try:
        import torch
        from kernels import install_kernel
    except ImportError as exc:
        sys.exit(
            f"ERROR: Cannot prefetch {FA3_REPO} (version={FA3_VERSION}): {exc}.\n"
            "swe_pretrain.judge runs with HF_HUB_OFFLINE=1 and requires the FlashAttention-3 kernel in your local HF cache.\n"
            "Install CUDA-enabled `torch` and `kernels` in your GPU training environment and run:\n"
            "  python data/download_dev.py --kernels-only\n"
            "(Or pass --no-prefetch-kernels if downloading dataset files on a separate non-CUDA host.)"
        )
    if getattr(torch.version, "cuda", None) is None:
        sys.exit(
            f"ERROR: Cannot prefetch {FA3_REPO} (version={FA3_VERSION}): PyTorch was not built with CUDA "
            "(torch.version.cuda is None).\n"
            "swe_pretrain.judge runs with HF_HUB_OFFLINE=1 and requires the FlashAttention-3 kernel in your local HF cache.\n"
            "Run kernel prefetch inside your CUDA Python environment (sharing HF_HOME) before launching swe_pretrain.judge:\n"
            "  python data/download_dev.py --kernels-only\n"
            "(Or pass --no-prefetch-kernels if downloading dataset files on a separate non-CUDA host.)"
        )
    print(f"Prefetching {FA3_REPO} (version={FA3_VERSION}) into local HF cache ...")
    try:
        path = install_kernel(FA3_REPO, version=FA3_VERSION, backend="cuda")
    except Exception as exc:
        sys.exit(
            f"ERROR: Failed to prefetch {FA3_REPO} (version={FA3_VERSION}): {type(exc).__name__}: {exc}\n"
            "Verify internet access and a supported Linux CUDA PyTorch build, then run:\n"
            "  python data/download_dev.py --kernels-only"
        )
    print(f"Cached FA3 kernel at {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", default=None, help="Destination directory for Open-SWE-Traces parquet files")
    ap.add_argument("--tokenizer-dir", default=None, help="Destination directory for tokenizer.json")
    ap.add_argument("--dataset-repo", default="nvidia/Open-SWE-Traces")
    ap.add_argument("--revision", default="4fa4c2ae9afc6b397bc50391d43450c79993c138", help="Git revision of nvidia/Open-SWE-Traces (the v1.1 data; the v1.1 tag was removed upstream)")
    ap.add_argument("--tokenizer-repo", default="marin-community/marin-tokenizer")
    ap.add_argument(
        "--kernels-only",
        action="store_true",
        help="Only prefetch kernels-community/flash-attn3 (version=1) into the local HF cache",
    )
    ap.add_argument(
        "--prefetch-kernels",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Prefetch kernels-community/flash-attn3 (version=1) into the local HF cache for offline training",
    )
    a = ap.parse_args()
    if a.kernels_only and not a.prefetch_kernels:
        ap.error("--kernels-only cannot be combined with --no-prefetch-kernels")
    if not a.kernels_only and (not a.raw_dir or not a.tokenizer_dir):
        ap.error("--raw-dir and --tokenizer-dir are required unless --kernels-only is set")

    if not a.kernels_only:
        from huggingface_hub import snapshot_download

        os.makedirs(a.raw_dir, exist_ok=True)
        os.makedirs(a.tokenizer_dir, exist_ok=True)

        print(f"Downloading {a.dataset_repo} (revision={a.revision}) Flash parquet shards into {a.raw_dir} ...")
        snapshot_download(
            repo_id=a.dataset_repo,
            repo_type="dataset",
            revision=a.revision,
            local_dir=a.raw_dir,
            allow_patterns=["data/openhands/deepseek_v4_flash_0731/*/*.parquet"],
        )

        print(f"Downloading {a.tokenizer_repo} into {a.tokenizer_dir} ...")
        snapshot_download(
            repo_id=a.tokenizer_repo,
            revision="a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2",
            repo_type="model",
            local_dir=a.tokenizer_dir,
            allow_patterns=["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
        )

        lic_dir = os.path.join(REPO_ROOT, "LICENSES")
        for src_name, dst_name in (("Llama-3-LICENSE.txt", "LICENSE"), ("Llama-3-NOTICE.txt", "NOTICE")):
            src = os.path.join(lic_dir, src_name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(a.tokenizer_dir, dst_name))

    if a.kernels_only or a.prefetch_kernels:
        prefetch_fa3_kernel()

    print("Done.")


if __name__ == "__main__":
    main()
