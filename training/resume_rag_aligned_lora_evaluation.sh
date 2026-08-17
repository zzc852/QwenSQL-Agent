#!/usr/bin/env bash
# Continue a RAG-aligned LoRA experiment after training already completed.
# This script deliberately does not train or overwrite an adapter.

set -Eeuo pipefail

RUN_DIR="${1:?Usage: bash training/resume_rag_aligned_lora_evaluation.sh /mnt/workspace/rag-aligned-lora/<run-id>}"
PROJECT_ROOT="${PROJECT_ROOT:-/mnt/workspace}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/mnt/workspace}"
BIRD_ROOT="${BIRD_ROOT:-/root/datapilot-work/20260806T074609Z-smoke/bird/train}"
REFERENCE_REPORT="${REFERENCE_REPORT:-$WORKSPACE_ROOT/medium/eval/lora-execution-clean-20260812.json}"

require_file() { [[ -f "$1" ]] || { echo "Required file does not exist: $1" >&2; exit 1; }; }
require_directory() { [[ -d "$1" ]] || { echo "Required directory does not exist: $1" >&2; exit 1; }; }
require_directory "$RUN_DIR"
require_directory "$PROJECT_ROOT/app"
require_file "$RUN_DIR/sft/valid.jsonl"
require_file "$REFERENCE_REPORT"
require_file "$BIRD_ROOT/train.json"
require_directory "$BIRD_ROOT/train_databases"

ADAPTER="$(find "$RUN_DIR/adapter" -type d -name 'checkpoint-*' -print | sort -V | tail -n 1)"
if [[ -z "$ADAPTER" ]]; then
  echo "No checkpoint directory found under: $RUN_DIR/adapter" >&2
  exit 1
fi
REFERENCE_PREDICTIONS="$(python3 - "$REFERENCE_REPORT" <<'PY'
import json
import sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
path = report.get("predictions")
if not isinstance(path, str) or not path:
    raise SystemExit("Reference report does not record a predictions path.")
print(path)
PY
)"
require_file "$REFERENCE_PREDICTIONS"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$WORKSPACE_ROOT/modelscope-cache}"

echo "=== Resuming DataPilot retrieval-aware LoRA evaluation ==="
echo "Existing adapter: $ADAPTER"
echo "No additional LoRA training will run."
echo

echo "[1/3] Re-evaluating full-schema LoRA reference..."
python3 -m app.evaluate_bird_execution \
  --predictions "$REFERENCE_PREDICTIONS" \
  --bird-train "$BIRD_ROOT/train.json" \
  --databases-root "$BIRD_ROOT/train_databases" \
  --output "$RUN_DIR/full-schema-reference-execution.json"

echo
echo "[2/3] Generating and executing SQL with the RAG-aligned adapter..."
swift infer \
  --adapters "$ADAPTER" \
  --val_dataset "$RUN_DIR/sft/valid.jsonl" \
  --stream false \
  --temperature 0 \
  --max_new_tokens 512 \
  --result_path "$RUN_DIR/rag-aligned-predictions.jsonl"

python3 -m app.evaluate_bird_execution \
  --predictions "$RUN_DIR/rag-aligned-predictions.jsonl" \
  --bird-train "$BIRD_ROOT/train.json" \
  --databases-root "$BIRD_ROOT/train_databases" \
  --output "$RUN_DIR/rag-aligned-execution.json"

echo
echo "[3/3] Writing the controlled comparison summary..."
python3 -m app.summarize_execution_experiment \
  --reference "$RUN_DIR/full-schema-reference-execution.json" \
  --candidate "$RUN_DIR/rag-aligned-execution.json" \
  --candidate-label "RAG-aligned LoRA (adaptive Hybrid compact JOIN hints)" \
  --title "DataPilot retrieval-aware LoRA 实验结论" \
  --output "$RUN_DIR/experiment-summary.json"

echo
echo "Evaluation is complete."
echo "Adapter: $ADAPTER"
echo "Summary: $RUN_DIR/experiment-summary.json"
