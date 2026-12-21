#!/usr/bin/env bash
# Download the FlashAttention-3 kernel every model.py loads (kernels.get_kernel("kernels-community/flash-attn3",
# version=1)) into the Hugging Face cache ($HF_HOME). The judge and the trainers run with HF_HUB_OFFLINE=1, so this
# must run once, online, in the same Python environment. The cluster runs used revision
# 7cb368cf8278b583132eb72cbf312d54586df2e2 (build torch-stable-abi29-cu128-x86_64-linux).
set -euo pipefail
cd "$(dirname "$0")/.."
HF_HUB_OFFLINE=0 ${PY:-python} - <<'EOF'
from kernels import get_kernel
k = get_kernel("kernels-community/flash-attn3", version=1)
print("FA3 kernel:", getattr(k, "__file__", k))
EOF
