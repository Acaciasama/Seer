#!/usr/bin/env bash
set -euo pipefail

MODEL=${MODEL:-Qwen2.5-7B-Instruct}
INDEX_DATASET=${INDEX_DATASET:-pg19}
OUTPUT_MODEL=${OUTPUT_MODEL:-${MODEL}_${INDEX_DATASET}_index}
N_LIST=${N_LIST:-512}
PQ_M=${PQ_M:-64}
PQ_NBITS=${PQ_NBITS:-8}
NPROBE=${NPROBE:-64}
BSZ=${BSZ:-1}
MODEL_PATH=${MODEL_PATH:-}

python -m longbench.ivfpq_pred \
  ${MODEL_PATH:+--model_path "$MODEL_PATH"} \
  --model "$MODEL" \
  --torch \
  --index_dataset "$INDEX_DATASET" \
  --n_list "$N_LIST" \
  --pq_m "$PQ_M" \
  --pq_nbits "$PQ_NBITS" \
  --nprobe "$NPROBE" \
  --bsz "$BSZ" \
  --output_model_name "$OUTPUT_MODEL" \
  --clear_pred \
  --all

python -m longbench.eval --model "$OUTPUT_MODEL" --torch
