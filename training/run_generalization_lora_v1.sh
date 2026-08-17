#!/usr/bin/env bash
# One controlled, generalisation-oriented LoRA experiment for DataPilot.
#
# Why this differs from the earlier smoke run:
#   - Train on the full official BIRD Train split instead of 461 examples.
#   - Use one epoch and a lower learning rate to preserve Qwen's general SQL skill.
#   - Attach LoRA to the four standard attention projections (q/k/v/o) rather
#     than every linear layer.
#
# The script persists both the BIRD archive and the trained adapter below
# /mnt/workspace, so an interrupted or restarted DSW instance does not need to
# download the large training archive again.  Mini-Dev is never used for SFT;
# it is run only after training as a fixed external re-evaluation.

set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/mnt/workspace/work/datapilot-lora}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/mnt/workspace}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}"
SEED="${SEED:-42}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_CACHE="${MODELSCOPE_CACHE:-$WORKSPACE_ROOT/modelscope-cache}"

# Persist the large official archive across DSW restarts.
BIRD_CACHE_ROOT="${BIRD_CACHE_ROOT:-$WORKSPACE_ROOT/bird-train-cache}"
BIRD_TRAIN_URL="https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip"
MINIDEV_DATASET="${MINIDEV_DATASET:-$WORKSPACE_ROOT/official-bird-mini-dev/mini_dev_sqlite.jsonl}"
MINIDEV_DATABASES_ROOT="${MINIDEV_DATABASES_ROOT:-$WORKSPACE_ROOT/official-bird-mini-dev/bird-dev/dev_20240627/dev_databases}"

RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-generalization-v1"
RUN_ROOT="$WORKSPACE_ROOT/generalization-lora/$RUN_ID"
SFT_DIR="$RUN_ROOT/sft"
TRAIN_OUTPUT="$RUN_ROOT/adapter"

if [[ ! -f "$PROJECT_ROOT/app/prepare_bird_train_data.py" ]]; then
  echo "ERROR: PROJECT_ROOT must contain app/prepare_bird_train_data.py. Got: $PROJECT_ROOT" >&2
  exit 2
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: Python 3 was not found: $PYTHON_BIN" >&2
  exit 2
fi
if ! command -v swift >/dev/null 2>&1; then
  echo "ERROR: ms-swift CLI was not found. Please use the DSW PyTorch environment." >&2
  exit 2
fi

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MODELSCOPE_CACHE="$MODEL_CACHE"
export PIP_DISABLE_PIP_VERSION_CHECK=1

mkdir -p "$RUN_ROOT" "$BIRD_CACHE_ROOT" "$MODEL_CACHE"

echo "=== DataPilot controlled LoRA optimisation v2 ==="
echo "Model: $MODEL_ID"
echo "Run directory: $RUN_ROOT"
echo "LoRA: q/k/v/o projections, rank=16, alpha=32, dropout=0.05, lr=2e-5, epochs=1"
echo "Training data: official BIRD Train only; Mini-Dev is excluded from SFT."
nvidia-smi || true
df -h "$WORKSPACE_ROOT" || true

ARCHIVE="$BIRD_CACHE_ROOT/train.zip"
BIRD_RECORD_PATH="$(find "$BIRD_CACHE_ROOT" -type f -name train.json -not -path '*MACOSX*' -print -quit)"
if [[ -z "$BIRD_RECORD_PATH" ]]; then
  echo "=== [1/4] Downloading or resuming official BIRD Train archive (one-time, about 8.8 GB) ==="
  # --continue-at - resumes an interrupted local download rather than starting
  # the 8.8 GB archive again from zero.
  curl --fail --location --retry 3 --retry-delay 5 --continue-at - \
    "$BIRD_TRAIN_URL" --output "$ARCHIVE"
  echo "=== [2/4] Extracting official BIRD Train archive ==="
  "$PYTHON_BIN" -m zipfile -e "$ARCHIVE" "$BIRD_CACHE_ROOT"
  BIRD_RECORD_PATH="$(find "$BIRD_CACHE_ROOT" -type f -name train.json -not -path '*MACOSX*' -print -quit)"
else
  echo "=== [1/4] Reusing extracted BIRD Train files ==="
  echo "=== [2/4] Archive download is skipped ==="
fi

if [[ -z "$BIRD_RECORD_PATH" ]]; then
  echo "ERROR: Could not find official train.json under $BIRD_CACHE_ROOT" >&2
  exit 2
fi

echo "=== [3/4] Preparing reproducible SFT train/validation data ==="
"$PYTHON_BIN" -m app.prepare_bird_train_data \
  --dataset "$BIRD_RECORD_PATH" \
  --databases-root "$BIRD_CACHE_ROOT" \
  --output-dir "$SFT_DIR" \
  --seed "$SEED" \
  --validation-ratio 0.10

echo "=== [4/4] Fine-tuning Qwen with the controlled LoRA configuration ==="
CUDA_VISIBLE_DEVICES=0 swift sft \
  --model "$MODEL_ID" \
  --tuner_type lora \
  --dataset "$SFT_DIR/train.jsonl" \
  --val_dataset "$SFT_DIR/valid.jsonl" \
  --torch_dtype bfloat16 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --learning_rate 2e-5 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --target_modules q_proj k_proj v_proj o_proj \
  --gradient_accumulation_steps 16 \
  --eval_strategy steps \
  --eval_steps 300 \
  --save_strategy steps \
  --save_steps 300 \
  --save_total_limit 2 \
  --logging_steps 10 \
  --max_length 4096 \
  --warmup_ratio 0.03 \
  --dataloader_num_workers 4 \
  --output_dir "$TRAIN_OUTPUT"

ADAPTER="$(find "$TRAIN_OUTPUT" -type d -name 'checkpoint-*' -print | sort -V | tail -n 1)"
if [[ -z "$ADAPTER" ]]; then
  echo "ERROR: Training finished but no adapter checkpoint was found below $TRAIN_OUTPUT" >&2
  exit 2
fi

cp "$SFT_DIR/split_manifest.json" "$RUN_ROOT/"
cp "$PROJECT_ROOT/training/run_generalization_lora_v1.sh" "$RUN_ROOT/launch-script.sh"
printf '%s\n' "$ADAPTER" > "$RUN_ROOT/adapter-path.txt"

echo "=== Training complete ==="
echo "Adapter: $ADAPTER"
echo "Internal validation is from BIRD Train only."

if [[ -f "$MINIDEV_DATASET" && -d "$MINIDEV_DATABASES_ROOT" ]]; then
  BENCHMARK_DIR="$RUN_ROOT/minidev-fixed-reevaluation"
  mkdir -p "$BENCHMARK_DIR"

  echo "=== Fixed Mini-Dev evaluation: preparing the same 500 answer-free prompts ==="
  "$PYTHON_BIN" -m app.prepare_independent_sqlite_eval \
    --dataset "$MINIDEV_DATASET" \
    --databases-root "$MINIDEV_DATABASES_ROOT" \
    --output-dir "$BENCHMARK_DIR/prepared"

  echo "=== Fixed Mini-Dev evaluation: original Qwen ==="
  CUDA_VISIBLE_DEVICES=0 swift infer \
    --model "$MODEL_ID" \
    --val_dataset "$BENCHMARK_DIR/prepared/eval-input.jsonl" \
    --stream false \
    --temperature 0 \
    --max_new_tokens 512 \
    --result_path "$BENCHMARK_DIR/base-predictions.jsonl"
  "$PYTHON_BIN" -m app.evaluate_independent_execution \
    --predictions "$BENCHMARK_DIR/base-predictions.jsonl" \
    --gold-records "$BENCHMARK_DIR/prepared/gold-records.json" \
    --databases-root "$MINIDEV_DATABASES_ROOT" \
    --output "$BENCHMARK_DIR/base-execution-report.json"

  echo "=== Fixed Mini-Dev evaluation: Qwen + optimised LoRA ==="
  CUDA_VISIBLE_DEVICES=0 swift infer \
    --adapters "$ADAPTER" \
    --val_dataset "$BENCHMARK_DIR/prepared/eval-input.jsonl" \
    --stream false \
    --temperature 0 \
    --max_new_tokens 512 \
    --result_path "$BENCHMARK_DIR/lora-predictions.jsonl"
  "$PYTHON_BIN" -m app.evaluate_independent_execution \
    --predictions "$BENCHMARK_DIR/lora-predictions.jsonl" \
    --gold-records "$BENCHMARK_DIR/prepared/gold-records.json" \
    --databases-root "$MINIDEV_DATABASES_ROOT" \
    --output "$BENCHMARK_DIR/lora-execution-report.json"

  echo "=== Fixed Mini-Dev paired comparison ==="
  "$PYTHON_BIN" -m app.compare_execution_reports \
    --base "$BENCHMARK_DIR/base-execution-report.json" \
    --lora "$BENCHMARK_DIR/lora-execution-report.json" \
    --show-limit 5 | tee "$BENCHMARK_DIR/base-vs-lora.txt"
  echo "Paired comparison: $BENCHMARK_DIR/base-vs-lora.txt"
else
  echo "Mini-Dev data was not found, so training is complete but re-evaluation was skipped."
  echo "Expected dataset: $MINIDEV_DATASET"
  echo "Expected databases: $MINIDEV_DATABASES_ROOT"
fi

echo "=== DataPilot controlled LoRA optimisation v2 complete ==="
echo "All reproducible artifacts: $RUN_ROOT"
