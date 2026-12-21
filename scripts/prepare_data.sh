#!/usr/bin/env bash
# Build the data every run reads, from public Hugging Face datasets, with data_pipeline/ (a byte copy of data/ of the
# public SWE-PreTrain repo at commit 3790e6b; data_pipeline/README.md documents each step). Then check it against
# data_checksums.json (scripts/verify_data.py).
#
#   scripts/prepare_data.sh dev     short runs and the smoke test: DATA_DIR/dev/{train,dev,tokenizer}
#                                   (nvidia/Open-SWE-Traces v1.1, DeepSeek-V4-Flash-0731: 48,035 train sessions,
#                                   2,067,548,737 tokens; 495 dev sessions, 16,191,950 tokens; ~13 GB)
#   scripts/prepare_data.sh full    dev plus the 20 extra sources of the ladder (a, b1-b5, c1-c12, d1, d2):
#                                   DATA_DIR/extra/<s>/sessions.jsonl.gz (decontaminated text, ~68 GB) and
#                                   DATA_DIR/store/<s>/tokens.bin (tokenized, ~250 GB); raw downloads ~124 GB
#
# Env: DATA_DIR (./data), RAW_DIR (DATA_DIR/raw), WORK_DIR (DATA_DIR/work), WORKERS (16), TOK_THREADS (32),
#      LIMIT (0; N > 0 keeps N rows per source: a test slice, which does not match data_checksums.json),
#      SUBSETS (the extra subsets to build and tokenize; default all 20), SKIP_DOWNLOAD=1 (RAW_DIR already filled).
# Needs: python with requirements-data.txt, pigz (ladder/tokenize_extra.py decompresses with it), internet.
set -euo pipefail
MODE=${1:-}; case "$MODE" in dev|full) ;; *) sed -n 2,17p "$0"; exit 2;; esac
source "$(dirname "$0")/env.sh"
RAW_DIR=${RAW_DIR:-$DATA_DIR/raw}; WORK_DIR=${WORK_DIR:-$DATA_DIR/work}; WORKERS=${WORKERS:-16}; LIMIT=${LIMIT:-0}
TOK=$DATA_DIR/dev/tokenizer/tokenizer.json
ALL="a b1 b2 b3 b4 b5 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 d1 d2"; SUBSETS=${SUBSETS:-$ALL}
LIM=(); [ "$LIMIT" -gt 0 ] && LIM=(--limit "$LIMIT")
export HF_HUB_OFFLINE=0   # downloads
mkdir -p "$RAW_DIR" "$WORK_DIR"

# 1. download (resumable)
if [ "${SKIP_DOWNLOAD:-0}" != 1 ]; then
  if [ "$MODE" = dev ]; then
    $PY data_pipeline/download_dev.py --raw-dir "$RAW_DIR" --tokenizer-dir "$DATA_DIR/dev/tokenizer" --no-prefetch-kernels
  else
    $PY data_pipeline/download_mix.py --raw-dir "$RAW_DIR" --tokenizer-dir "$DATA_DIR/dev/tokenizer"
  fi
fi
# 2. normalize raw rows (flash = the dev data; both = flash + the Scale-SWE Pro rows that source a and the final split use)
$PY data_pipeline/convert.py --source $([ "$MODE" = dev ] && echo flash || echo both) --raw-dir "$RAW_DIR" \
  --out-dir "$WORK_DIR" --workers "$WORKERS" "${LIM[@]}"
# 3. the dev dataset: train + dev splits, rendered and tokenized (what --data of every short run points to)
$PY data_pipeline/build_splits_fast.py --preset dev --work-dir "$WORK_DIR" --tokenizer "$TOK" --out "$DATA_DIR/dev" \
  --workers "$WORKERS" "${LIM[@]}"
if [ "$MODE" = full ]; then
  # 4. the final split: only an input of the decontamination in step 5 (no run trains or scores on it)
  $PY data_pipeline/build_splits_fast.py --preset final --work-dir "$WORK_DIR" --tokenizer "$TOK" \
    --out "$WORK_DIR/final_data" --workers "$WORKERS" "${LIM[@]}"
  # 5. the 20 extra sources, decontaminated against dev/dev, final/dev and final/heldout
  $PY data_pipeline/build_extra.py --sources "$(echo $SUBSETS | tr ' ' ',')" --raw-dir "$RAW_DIR" --dev-dir "$DATA_DIR/dev" \
    --final-dir "$WORK_DIR/final_data" --out-dir "$DATA_DIR/extra" --work-dir "$WORK_DIR/extra" --tokenizer "$TOK" \
    --workers "$WORKERS" "${LIM[@]}"
  # 6. tokenize each extra source into the store the ladder trainer reads (ladder/tokenize_extra.py, as on the cluster)
  for s in $SUBSETS; do
    [ -f "$DATA_DIR/store/$s/meta.json" ] && { echo "[skip] store/$s exists"; continue; }
    $PY ladder/tokenize_extra.py --subset "$s" --threads "${TOK_THREADS:-32}"
  done
fi
# 7. check sizes, counts and checksums (a LIMIT slice is reported, not failed)
$PY scripts/verify_data.py "$MODE" $([ "$LIMIT" -gt 0 ] && echo --slice)
