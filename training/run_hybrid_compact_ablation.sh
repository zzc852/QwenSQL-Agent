#!/usr/bin/env bash
# One-command RAG v2 experiment: prepare -> infer -> execute -> compare.
#
# Controlled variables:
# - same fixed BIRD Train-derived 51-question validation subset;
# - same Qwen + LoRA adapter;
# - same current execution evaluator.
#
# Changed variable:
# - Hybrid (keyword + dense + JOIN-path) table selection, rendered in the
#   compact table(column) format seen during LoRA training.

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/mnt/workspace}"
BIRD_ROOT="${BIRD_ROOT:-/root/datapilot-work/20260806T074609Z-smoke/bird/train}"
ADAPTER="${ADAPTER:-/mnt/workspace/medium/adapter-v1/v0-20260807-144616/checkpoint-110}"
REFERENCE_REPORT="${REFERENCE_REPORT:-/mnt/workspace/medium/eval/lora-execution-clean-20260812.json}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_DIR="${WORKSPACE_ROOT}/batch-rag/hybrid-compact/${RUN_ID}"

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Required file does not exist: $1" >&2
    exit 1
  fi
}

require_directory() {
  if [[ ! -d "$1" ]]; then
    echo "Required directory does not exist: $1" >&2
    exit 1
  fi
}

require_directory "$PROJECT_ROOT"
require_directory "$ADAPTER"
require_file "$REFERENCE_REPORT"
require_file "$BIRD_ROOT/train.json"
require_directory "$BIRD_ROOT/train_databases"
require_file "$WORKSPACE_ROOT/medium/sft/valid.jsonl"

# The saved full-schema report records the exact prediction JSONL used by the
# old run.  Re-evaluating it with the current evaluator prevents a comparison
# from being affected by an old empty-hint parsing behaviour.
REFERENCE_PREDICTIONS="$(python3 - "$REFERENCE_REPORT" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
value = report.get('predictions')
if not isinstance(value, str) or not value:
    raise SystemExit('Reference report does not record a predictions path.')
print(value)
PY
)"
require_file "$REFERENCE_PREDICTIONS"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$WORKSPACE_ROOT/modelscope-cache}"

mkdir -p "$RUN_DIR"

echo "=== DataPilot RAG v2 compact ablation ==="
echo "Run directory: $RUN_DIR"
echo "Adapter: $ADAPTER"
echo "Fixed validation: $WORKSPACE_ROOT/medium/sft/valid.jsonl"
echo

cd "$PROJECT_ROOT"

echo "[1/4] Preparing 51 Hybrid RAG prompts in LoRA-compatible compact format..."
python3 -m app.prepare_schema_rag_validation \
  --input-validation-jsonl "$WORKSPACE_ROOT/medium/sft/valid.jsonl" \
  --bird-train "$BIRD_ROOT/train.json" \
  --databases-root "$BIRD_ROOT/train_databases" \
  --output-jsonl "$RUN_DIR/hybrid-compact-valid.jsonl" \
  --manifest "$RUN_DIR/hybrid-compact-manifest.json" \
  --mode hybrid \
  --hybrid-context-format compact \
  --max-tables 4 \
  --glossary data/schema_glossary.example.json \
  --modelscope-cache "$MODELSCOPE_CACHE" \
  --embedding-device cpu

echo
echo "[2/4] Re-evaluating full-schema LoRA predictions with the same evaluator..."
python3 -m app.evaluate_bird_execution \
  --predictions "$REFERENCE_PREDICTIONS" \
  --bird-train "$BIRD_ROOT/train.json" \
  --databases-root "$BIRD_ROOT/train_databases" \
  --output "$RUN_DIR/full-schema-reference-execution.json"

echo
echo "[3/4] Generating SQL for all 51 Hybrid RAG prompts with Qwen + LoRA..."
swift infer \
  --adapters "$ADAPTER" \
  --val_dataset "$RUN_DIR/hybrid-compact-valid.jsonl" \
  --stream false \
  --temperature 0 \
  --max_new_tokens 512 \
  --result_path "$RUN_DIR/hybrid-compact-predictions.jsonl"

echo
echo "[4/4] Executing Hybrid SQL and summarising the controlled experiment..."
python3 -m app.evaluate_bird_execution \
  --predictions "$RUN_DIR/hybrid-compact-predictions.jsonl" \
  --bird-train "$BIRD_ROOT/train.json" \
  --databases-root "$BIRD_ROOT/train_databases" \
  --output "$RUN_DIR/hybrid-compact-execution.json"

python3 -m app.summarize_execution_experiment \
  --reference "$RUN_DIR/full-schema-reference-execution.json" \
  --candidate "$RUN_DIR/hybrid-compact-execution.json" \
  --candidate-label "Hybrid RAG compact + LoRA" \
  --output "$RUN_DIR/experiment-summary.json"

echo
echo "RAG v2 compact ablation is complete."
