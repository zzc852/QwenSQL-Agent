#!/usr/bin/env bash
# One controlled final RAG experiment:
# Train a new LoRA adapter on the same BIRD Train-derived split, but with the
# same compact Hybrid Schema RAG + JOIN-hint prompt format used at inference.

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/mnt/workspace}"
BIRD_ROOT="${BIRD_ROOT:-/root/datapilot-work/20260806T074609Z-smoke/bird/train}"
SOURCE_SFT_DIR="${SOURCE_SFT_DIR:-$WORKSPACE_ROOT/medium/sft}"
REFERENCE_REPORT="${REFERENCE_REPORT:-$WORKSPACE_ROOT/medium/eval/lora-execution-clean-20260812.json}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_DIR="${WORKSPACE_ROOT}/rag-aligned-lora/${RUN_ID}"
SFT_DIR="$RUN_DIR/sft"
TRAIN_OUTPUT="$RUN_DIR/adapter"

require_file() { [[ -f "$1" ]] || { echo "Required file does not exist: $1" >&2; exit 1; }; }
require_directory() { [[ -d "$1" ]] || { echo "Required directory does not exist: $1" >&2; exit 1; }; }
require_directory "$PROJECT_ROOT"
require_file "$BIRD_ROOT/train.json"
require_directory "$BIRD_ROOT/train_databases"
require_file "$SOURCE_SFT_DIR/train.jsonl"
require_file "$SOURCE_SFT_DIR/valid.jsonl"
require_file "$REFERENCE_REPORT"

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
mkdir -p "$RUN_DIR"
cd "$PROJECT_ROOT"

prepare_split() {
  local name="$1"
  echo "Building RAG-aligned $name prompts..."
  python3 -m app.prepare_schema_rag_sft \
    --input-jsonl "$SOURCE_SFT_DIR/$name.jsonl" \
    --bird-train "$BIRD_ROOT/train.json" \
    --databases-root "$BIRD_ROOT/train_databases" \
    --output-jsonl "$SFT_DIR/$name.jsonl" \
    --manifest "$SFT_DIR/$name-manifest.json" \
    --max-tables 6 \
    --adaptive-max-tables \
    --glossary data/schema_glossary.example.json \
    --modelscope-cache "$MODELSCOPE_CACHE" \
    --embedding-device cpu
}

echo "=== DataPilot retrieval-aware LoRA experiment ==="
echo "Fixed BIRD Train-derived split: 461 train / 51 validation"
echo "Hypothesis: train on the same compact Hybrid RAG + JOIN-hint prompt used at inference."
echo "This is the final RAG improvement experiment; it is not Mini-Dev evaluation."
echo "Run directory: $RUN_DIR"
echo

echo "[1/5] Preparing retrieval-aware training and validation data..."
prepare_split train
prepare_split valid

echo
echo "[2/5] Training a new Qwen LoRA adapter (rank=8, alpha=32, 1 epoch)..."
CUDA_VISIBLE_DEVICES=0 swift sft \
  --model "$MODEL_ID" \
  --train_type lora \
  --dataset "$SFT_DIR/train.jsonl" \
  --val_dataset "$SFT_DIR/valid.jsonl" \
  --torch_dtype bfloat16 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --learning_rate 1e-4 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_accumulation_steps 16 \
  --eval_strategy steps \
  --eval_steps 50 \
  --save_strategy steps \
  --save_steps 50 \
  --save_total_limit 2 \
  --logging_steps 5 \
  --max_length 2048 \
  --warmup_ratio 0.05 \
  --dataloader_num_workers 4 \
  --output_dir "$TRAIN_OUTPUT"

# ms-swift 3.x stores checkpoints under output_dir/v0-<run-id>/checkpoint-N,
# while some releases place them directly under output_dir.  Search both
# layouts so a completed training run can continue to evaluation reliably.
ADAPTER="$(find "$TRAIN_OUTPUT" -type d -name 'checkpoint-*' -print | sort -V | tail -n 1)"
if [[ -z "$ADAPTER" ]]; then
  echo "Training completed but no checkpoint directory was found under: $TRAIN_OUTPUT" >&2
  exit 1
fi
echo "Selected final adapter: $ADAPTER"

echo
echo "[3/5] Re-evaluating the full-schema LoRA reference on the same 51 questions..."
python3 -m app.evaluate_bird_execution \
  --predictions "$REFERENCE_PREDICTIONS" \
  --bird-train "$BIRD_ROOT/train.json" \
  --databases-root "$BIRD_ROOT/train_databases" \
  --output "$RUN_DIR/full-schema-reference-execution.json"

echo
echo "[4/5] Generating and executing SQL using the new RAG-aligned LoRA adapter..."
swift infer \
  --adapters "$ADAPTER" \
  --val_dataset "$SFT_DIR/valid.jsonl" \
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
echo "[5/5] Writing the controlled comparison summary..."
python3 -m app.summarize_execution_experiment \
  --reference "$RUN_DIR/full-schema-reference-execution.json" \
  --candidate "$RUN_DIR/rag-aligned-execution.json" \
  --candidate-label "RAG-aligned LoRA (adaptive Hybrid compact JOIN hints)" \
  --title "DataPilot retrieval-aware LoRA 实验结论" \
  --output "$RUN_DIR/experiment-summary.json"

python3 - "$RUN_DIR/run-manifest.json" "$ADAPTER" <<'PY'
import json
import sys
from pathlib import Path
output, adapter = map(Path, sys.argv[1:])
output.write_text(json.dumps({
    "purpose": "Final RAG-aligned LoRA experiment on a fixed BIRD Train-derived subset; not Mini-Dev.",
    "adapter": str(adapter),
    "training_records": 461,
    "validation_records": 51,
    "context": "adaptive Hybrid Schema RAG, compact schema plus candidate JOIN hints",
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

echo
echo "Retrieval-aware LoRA chapter is complete."
echo "Adapter: $ADAPTER"
echo "Summary: $RUN_DIR/experiment-summary.json"
