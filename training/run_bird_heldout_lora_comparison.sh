#!/usr/bin/env bash
# Run one reproducible large-scale Text-to-SQL LoRA comparison in PAI-DSW.
#
# Protocol:
#   1. Download/cache official BIRD Train once below /mnt/workspace.
#   2. Deterministically split eligible read-only records into train/dev/test.
#   3. Train Qwen3-4B with LoRA using train, choose checkpoint on dev.
#   4. Run raw Qwen and Qwen+LoRA on the identical answer-free held-out test.
#   5. Compare SQL result rows in SQLite and write an auditable JSON summary.
#
# This is an in-domain record-level held-out comparison.  It is deliberately
# not described as an official hidden BIRD test or a Mini-Dev score.

set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/mnt/workspace/work/datapilot-lora}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/mnt/workspace}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}"
SEED="${SEED:-20260814}"
MODEL_CACHE="${MODELSCOPE_CACHE:-$WORKSPACE_ROOT/modelscope-cache}"
BIRD_CACHE_ROOT="${BIRD_CACHE_ROOT:-$WORKSPACE_ROOT/bird-train-cache}"
BIRD_TRAIN_URL="${BIRD_TRAIN_URL:-https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-bird-train-heldout"
RUN_ROOT="$WORKSPACE_ROOT/bird-heldout-experiment/$RUN_ID"
SPLIT_DIR="$RUN_ROOT/split"
TRAIN_OUTPUT="$RUN_ROOT/adapter"

if [[ ! -f "$PROJECT_ROOT/app/prepare_bird_heldout_experiment.py" ]]; then
  echo "ERROR: PROJECT_ROOT must contain the held-out experiment package. Got: $PROJECT_ROOT" >&2
  exit 2
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: Python was not found: $PYTHON_BIN" >&2
  exit 2
fi
if ! command -v swift >/dev/null 2>&1; then
  echo "ERROR: ms-swift is missing. Use the PAI-DSW PyTorch image used for the earlier LoRA run." >&2
  exit 2
fi

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MODELSCOPE_CACHE="$MODEL_CACHE"
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$RUN_ROOT" "$BIRD_CACHE_ROOT" "$MODEL_CACHE"

echo "=== DataPilot BIRD Train held-out LoRA comparison ==="
echo "Model: $MODEL_ID"
echo "Seed: $SEED"
echo "Run directory: $RUN_ROOT"
echo "Protocol: BIRD Train record-level 75% train / 10% dev / 15% fixed test"
echo "LoRA: q/k/v/o, rank=16, alpha=32, dropout=0.05, lr=5e-5, 2 epochs"
nvidia-smi || true
df -h "$WORKSPACE_ROOT" || true

ARCHIVE="$BIRD_CACHE_ROOT/train.zip"

# Earlier interactive runs may have placed the official data in a different
# DSW directory.  Prefer reusing any complete BIRD Train copy that is still
# available on the current instance before downloading another 8.8 GB archive.
BIRD_RECORD_PATH=""
for SEARCH_ROOT in "$BIRD_CACHE_ROOT" "$WORKSPACE_ROOT" /root; do
  [[ -d "$SEARCH_ROOT" ]] || continue
  CANDIDATE="$(find "$SEARCH_ROOT" -type f -name train.json -not -path '*__MACOSX*' -print -quit 2>/dev/null || true)"
  if [[ -n "$CANDIDATE" && -d "$(dirname "$CANDIDATE")/train_databases" ]]; then
    BIRD_RECORD_PATH="$CANDIDATE"
    BIRD_CACHE_ROOT="$(dirname "$CANDIDATE")"
    break
  fi
done
if [[ -z "$BIRD_RECORD_PATH" ]]; then
  echo "=== [1/5] Downloading or resuming official BIRD Train archive (one-time, about 8.8 GB) ==="
  curl --fail --location --retry 3 --retry-delay 5 --continue-at - \
    "$BIRD_TRAIN_URL" --output "$ARCHIVE"
  echo "=== [2/5] Extracting BIRD Train archive to persistent workspace ==="
  "$PYTHON_BIN" -m zipfile -e "$ARCHIVE" "$BIRD_CACHE_ROOT"
  BIRD_RECORD_PATH="$(find "$BIRD_CACHE_ROOT" -type f -name train.json -not -path '*__MACOSX*' -print -quit)"
else
  echo "=== [1/5] Reusing persistent BIRD Train data ==="
  echo "=== [2/5] Archive extraction skipped ==="
fi
if [[ -z "$BIRD_RECORD_PATH" ]]; then
  echo "ERROR: Could not find train.json below $BIRD_CACHE_ROOT after extraction." >&2
  exit 2
fi

echo "=== [3/5] Creating fixed train/dev/held-out split ==="
"$PYTHON_BIN" -m app.prepare_bird_heldout_experiment \
  --dataset "$BIRD_RECORD_PATH" \
  --databases-root "$BIRD_CACHE_ROOT" \
  --output-dir "$SPLIT_DIR" \
  --seed "$SEED" \
  --development-ratio 0.10 \
  --test-ratio 0.15

echo "=== [4/5] LoRA training; checkpoint is selected using only the development split ==="
CUDA_VISIBLE_DEVICES=0 swift sft \
  --model "$MODEL_ID" \
  --train_type lora \
  --dataset "$SPLIT_DIR/train.jsonl" \
  --val_dataset "$SPLIT_DIR/dev.jsonl" \
  --torch_dtype bfloat16 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 5e-5 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --target_modules q_proj k_proj v_proj o_proj \
  --max_length 4096 \
  --warmup_ratio 0.03 \
  --eval_strategy steps \
  --eval_steps 300 \
  --save_strategy steps \
  --save_steps 300 \
  --save_total_limit 2 \
  --logging_steps 10 \
  --dataloader_num_workers 4 \
  --output_dir "$TRAIN_OUTPUT"

ADAPTER="$("$PYTHON_BIN" - "$TRAIN_OUTPUT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for state_path in sorted(root.rglob('trainer_state.json')):
    try:
        best = json.loads(state_path.read_text(encoding='utf-8')).get('best_model_checkpoint')
    except (OSError, json.JSONDecodeError):
        continue
    if isinstance(best, str) and Path(best).is_dir():
        print(best)
        raise SystemExit(0)
checkpoints = sorted(root.rglob('checkpoint-*'), key=lambda item: item.name)
if checkpoints:
    print(checkpoints[-1])
    raise SystemExit(0)
raise SystemExit('No LoRA checkpoint found.')
PY
)"
if [[ ! -d "$ADAPTER" ]]; then
  echo "ERROR: A valid LoRA checkpoint was not found: $ADAPTER" >&2
  exit 2
fi
printf '%s\n' "$ADAPTER" > "$RUN_ROOT/selected-adapter.txt"

echo "=== [5/5] Paired fixed-held-out evaluation: Base Qwen then Qwen + LoRA ==="
EVAL_DIR="$RUN_ROOT/evaluation"
mkdir -p "$EVAL_DIR"

echo "--- Base Qwen inference: no adapter ---"
CUDA_VISIBLE_DEVICES=0 swift infer \
  --model "$MODEL_ID" \
  --val_dataset "$SPLIT_DIR/test-input.jsonl" \
  --stream false \
  --temperature 0 \
  --max_new_tokens 512 \
  --result_path "$EVAL_DIR/base-predictions.jsonl"
"$PYTHON_BIN" -m app.evaluate_bird_heldout_execution \
  --predictions "$EVAL_DIR/base-predictions.jsonl" \
  --gold-records "$SPLIT_DIR/test-gold.json" \
  --databases-root "$BIRD_CACHE_ROOT" \
  --split-manifest "$SPLIT_DIR/split-manifest.json" \
  --output "$EVAL_DIR/base-execution-report.json"

echo "--- Qwen + selected LoRA inference ---"
CUDA_VISIBLE_DEVICES=0 swift infer \
  --adapters "$ADAPTER" \
  --val_dataset "$SPLIT_DIR/test-input.jsonl" \
  --stream false \
  --temperature 0 \
  --max_new_tokens 512 \
  --result_path "$EVAL_DIR/lora-predictions.jsonl"
"$PYTHON_BIN" -m app.evaluate_bird_heldout_execution \
  --predictions "$EVAL_DIR/lora-predictions.jsonl" \
  --gold-records "$SPLIT_DIR/test-gold.json" \
  --databases-root "$BIRD_CACHE_ROOT" \
  --split-manifest "$SPLIT_DIR/split-manifest.json" \
  --output "$EVAL_DIR/lora-execution-report.json"

"$PYTHON_BIN" -m app.summarize_bird_heldout_comparison \
  --base-report "$EVAL_DIR/base-execution-report.json" \
  --lora-report "$EVAL_DIR/lora-execution-report.json" \
  --split-manifest "$SPLIT_DIR/split-manifest.json" \
  --output "$RUN_ROOT/experiment-summary.json"

cp "$PROJECT_ROOT/training/run_bird_heldout_lora_comparison.sh" "$RUN_ROOT/launch-script.sh"
echo "=== Experiment complete ==="
echo "Selected adapter: $ADAPTER"
echo "Summary: $RUN_ROOT/experiment-summary.json"
echo "All artifacts: $RUN_ROOT"
