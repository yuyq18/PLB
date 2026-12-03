#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    printf 'Select one GPU per run, for example: CUDA_VISIBLE_DEVICES=1 bash scripts/run_main.sh\n' >&2
    exit 1
fi

# Train the three included datasets with their fixed archived best parameters.
# Yelp data are not distributed; see README.md for separate Yelp commands.
for dataset in Office Beauty Grocery; do
    for backbone in t5 llama; do
        printf 'PLB: dataset=%s backbone=%s GPU=%s; fixed best parameters from configs/main.json\n' "$dataset" "$backbone" "$CUDA_VISIBLE_DEVICES"
        checkpoint="outputs/${dataset}/${backbone}/seed42"
        python -m plb.train --dataset "$dataset" --backbone "$backbone"
        python -m plb.evaluate --checkpoint "$checkpoint"
    done
done
