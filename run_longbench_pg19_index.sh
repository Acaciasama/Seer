#!/usr/bin/env bash
set -euo pipefail

MODEL=${MODEL:-llama-3.1-8B-Instruct}
OUTPUT_MODEL=${OUTPUT_MODEL:-llama-3.1-8B-Instruct_pg19_index}
INDEX_DATASET=${INDEX_DATASET:-pg19}
N_LIST=${N_LIST:-512}
PQ_M=${PQ_M:-64}
PQ_NBITS=${PQ_NBITS:-8}
NPROBE=${NPROBE:-64}
BSZ=${BSZ:-1}
MODEL_PATH=${MODEL_PATH:-}
DATASETS=${DATASETS:-}

cmd=(
  python -m longbench.ivfpq_pred
  --model "$MODEL"
  --torch
  --index_dataset "$INDEX_DATASET"
  --n_list "$N_LIST"
  --pq_m "$PQ_M"
  --pq_nbits "$PQ_NBITS"
  --nprobe "$NPROBE"
  --bsz "$BSZ"
  --output_model_name "$OUTPUT_MODEL"
  --clear_pred
)

if [[ -n "$MODEL_PATH" ]]; then
  cmd+=(--model_path "$MODEL_PATH")
fi

if [[ -n "$DATASETS" ]]; then
  cmd+=(--datasets "$DATASETS")
else
  cmd+=(--all)
fi

"${cmd[@]}"

python -m longbench.eval --model "$OUTPUT_MODEL" --torch
