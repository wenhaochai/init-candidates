# Sourced by every script in scripts/. Every path comes from an environment variable with a relative default.
#   DATA_DIR  data root (default ./data): dev/{train,dev,tokenizer}, extra/<subset>, store/<subset>
#   OUT_DIR   run outputs (default ./runs)
#   NPROC     GPUs on the node (default 8)
#   HF_HOME   Hugging Face cache; the FlashAttention-3 kernel must be in it (scripts/setup_kernels.sh)
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"
export DATA_DIR=$(mkdir -p "${DATA_DIR:-./data}" && cd "${DATA_DIR:-./data}" && pwd)
export OUT_DIR=$(mkdir -p "${OUT_DIR:-./runs}" && cd "${OUT_DIR:-./runs}" && pwd)
export NPROC=${NPROC:-8}
PY=${PY:-python}
# the judge and the trainers run offline: the FA3 kernel is read from the HF cache, W&B (if used) stays offline
export HF_HUB_OFFLINE=1 WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
