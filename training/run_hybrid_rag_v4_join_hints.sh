#!/usr/bin/env bash
# One-command Schema RAG v4 experiment:
# same adaptive Hybrid retrieval as v3, but compact schema plus minimal JOIN
# hints.  This isolates the next diagnosed bottleneck: SQL/JOIN generation.

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/mnt/workspace}"
BIRD_ROOT="${BIRD_ROOT:-/root/datapilot-work/20260806T074609Z-smoke/bird/train}"
ADAPTER="${ADAPTER:-/mnt/workspace/medium/adapter-v1/v0-20260807-144616/checkpoint-110}"
REFERENCE_REPORT="${REFERENCE_REPORT:-/mnt/workspace/medium/eval/lora-execution-clean-20260812.json}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_DIR="${WORKSPACE_ROOT}/batch-rag/hybrid-v4/${RUN_ID}"

require_file() { [[ -f "$1" ]] || { echo "Required file does not exist: $1" >&2; exit 1; }; }
require_directory() { [[ -d "$1" ]] || { echo "Required directory does not exist: $1" >&2; exit 1; }; }
require_directory "$PROJECT_ROOT"
require_directory "$ADAPTER"
require_file "$REFERENCE_REPORT"
require_file "$BIRD_ROOT/train.json"
require_directory "$BIRD_ROOT/train_databases"
require_file "$WORKSPACE_ROOT/medium/sft/valid.jsonl"

REFERENCE_PREDICTIONS="$(python3 - "$REFERENCE_REPORT" <<'PY'
import json
import sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
path = report.get('predictions')
if not isinstance(path, str) or not path:
    raise SystemExit('Reference report does not record a predictions path.')
print(path)
PY
)"
require_file "$REFERENCE_PREDICTIONS"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$WORKSPACE_ROOT/modelscope-cache}"
mkdir -p "$RUN_DIR"
cd "$PROJECT_ROOT"

echo "=== DataPilot Hybrid Schema RAG v4: compact schema + JOIN hints ==="
echo "Fixed validation questions: 51"
echo "Run directory: $RUN_DIR"
echo

echo "[1/5] Building adaptive 4-to-6-table Hybrid RAG prompts with concise JOIN hints..."
python3 -m app.prepare_schema_rag_validation \
  --input-validation-jsonl "$WORKSPACE_ROOT/medium/sft/valid.jsonl" \
  --bird-train "$BIRD_ROOT/train.json" \
  --databases-root "$BIRD_ROOT/train_databases" \
  --output-jsonl "$RUN_DIR/hybrid-v4-valid.jsonl" \
  --manifest "$RUN_DIR/hybrid-v4-manifest.json" \
  --mode hybrid \
  --hybrid-context-format compact_joins \
  --max-tables 6 \
  --adaptive-max-tables \
  --glossary data/schema_glossary.example.json \
  --modelscope-cache "$MODELSCOPE_CACHE" \
  --embedding-device cpu

echo
echo "[2/5] Measuring gold-table coverage of the same adaptive retrieval..."
python3 -m app.diagnose_schema_rag_coverage \
  --input-validation-jsonl "$WORKSPACE_ROOT/medium/sft/valid.jsonl" \
  --bird-train "$BIRD_ROOT/train.json" \
  --databases-root "$BIRD_ROOT/train_databases" \
  --output "$RUN_DIR/adaptive6-coverage.json" \
  --max-tables 6 \
  --adaptive-max-tables \
  --glossary data/schema_glossary.example.json \
  --modelscope-cache "$MODELSCOPE_CACHE" \
  --embedding-device cpu

echo
echo "[3/5] Re-evaluating full-schema LoRA predictions with the same evaluator..."
python3 -m app.evaluate_bird_execution \
  --predictions "$REFERENCE_PREDICTIONS" \
  --bird-train "$BIRD_ROOT/train.json" \
  --databases-root "$BIRD_ROOT/train_databases" \
  --output "$RUN_DIR/full-schema-reference-execution.json"

echo
echo "[4/5] Generating and executing SQL with Qwen + LoRA + Hybrid RAG JOIN hints..."
swift infer \
  --adapters "$ADAPTER" \
  --val_dataset "$RUN_DIR/hybrid-v4-valid.jsonl" \
  --stream false \
  --temperature 0 \
  --max_new_tokens 512 \
  --result_path "$RUN_DIR/hybrid-v4-predictions.jsonl"

python3 -m app.evaluate_bird_execution \
  --predictions "$RUN_DIR/hybrid-v4-predictions.jsonl" \
  --bird-train "$BIRD_ROOT/train.json" \
  --databases-root "$BIRD_ROOT/train_databases" \
  --output "$RUN_DIR/hybrid-v4-execution.json"

echo
echo "[5/5] Classifying remaining errors and producing the controlled experiment summary..."
python3 -m app.classify_schema_rag_errors \
  --execution-report "$RUN_DIR/hybrid-v4-execution.json" \
  --coverage-report "$RUN_DIR/adaptive6-coverage.json" \
  --output "$RUN_DIR/error-diagnosis.json"

python3 -m app.summarize_execution_experiment \
  --reference "$RUN_DIR/full-schema-reference-execution.json" \
  --candidate "$RUN_DIR/hybrid-v4-execution.json" \
  --candidate-label "Adaptive Hybrid RAG v4 JOIN hints + LoRA" \
  --title "DataPilot Text-to-SQL RAG v4 实验结论" \
  --output "$RUN_DIR/experiment-summary.json"

echo
echo "Hybrid Schema RAG v4 chapter is complete."
