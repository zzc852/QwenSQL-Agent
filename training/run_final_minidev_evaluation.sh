#!/usr/bin/env bash
# Run the final held-out Mini-Dev evaluation once.  This script never trains.
set -Eeuo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: bash training/run_final_minidev_evaluation.sh <mini_dev_sqlite.json> <mini_dev_sqlite_root>" >&2
  exit 2
fi

PROJECT_ROOT="${PROJECT_ROOT:-/mnt/workspace}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/mnt/workspace}"
DATASET="$1"
DATABASES_ROOT="$2"
ADAPTER="${ADAPTER:-/mnt/workspace/medium/adapter-v1/v0-20260807-144616/checkpoint-110}"
MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-/mnt/workspace/modelscope-cache}"
MAX_RECORDS="${MAX_RECORDS:-0}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="$WORKSPACE_ROOT/final-minidev/$RUN_ID"

if [[ ! -d "$PROJECT_ROOT/app" ]]; then
  echo "ERROR: PROJECT_ROOT must contain app/. Got: $PROJECT_ROOT" >&2
  exit 2
fi
if [[ ! -d "$ADAPTER" ]]; then
  echo "ERROR: LoRA adapter not found: $ADAPTER" >&2
  exit 2
fi

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MODELSCOPE_CACHE
mkdir -p "$RUN_DIR"

echo "=== [1/3] Preparing held-out Mini-Dev prompts (no gold SQL enters model input) ==="
python3 -m app.prepare_independent_sqlite_eval \
  --dataset "$DATASET" \
  --databases-root "$DATABASES_ROOT" \
  --output-dir "$RUN_DIR/prepared" \
  --max-records "$MAX_RECORDS"

echo "=== [2/3] Running Qwen + best LoRA adapter on held-out prompts ==="
CUDA_VISIBLE_DEVICES=0 swift infer \
  --adapters "$ADAPTER" \
  --val_dataset "$RUN_DIR/prepared/eval-input.jsonl" \
  --stream false \
  --temperature 0 \
  --max_new_tokens 512 \
  --result_path "$RUN_DIR/predictions.jsonl"

echo "=== [3/3] Executing predictions and evaluator-only gold SQL ==="
python3 -m app.evaluate_independent_execution \
  --predictions "$RUN_DIR/predictions.jsonl" \
  --gold-records "$RUN_DIR/prepared/gold-records.json" \
  --databases-root "$DATABASES_ROOT" \
  --output "$RUN_DIR/execution-report.json"

echo "=== Final held-out Mini-Dev evaluation complete ==="
echo "Run directory: $RUN_DIR"
