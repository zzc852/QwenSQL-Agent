#!/usr/bin/env bash
# DataPilot-LoRA: one-node Qwen LoRA SFT job for Alibaba Cloud PAI-DLC.
#
# PAI local code upload is mounted at the path selected in the DLC form.  The
# DLC startup command extracts that ZIP with Python's built-in zipfile module,
# then runs this file with CODE_ROOT set to the extracted directory. This avoids
# assuming that the training image has the optional `unzip` executable installed.
# Mount the default OSS bucket at /mnt/output.  The script downloads large,
# reproducible inputs to the temporary job disk and copies only useful artifacts
# (adapter, logs and manifests) to OSS at the end.

set -Eeuo pipefail

CODE_ROOT="${CODE_ROOT:-/mnt/code}"
WORK_ROOT="${WORK_ROOT:-/root/datapilot-work}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/output}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B-Instruct-2507}"
RUN_MODE="${RUN_MODE:-smoke}"  # smoke: 96 examples; formal: all filtered records.
SEED="${SEED:-42}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

BIRD_TRAIN_URL="https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: Python 3 is required but was not found: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -f "$CODE_ROOT/app/prepare_bird_train_data.py" ]]; then
  echo "ERROR: CODE_ROOT must contain app/prepare_bird_train_data.py; got $CODE_ROOT" >&2
  exit 2
fi
if [[ ! -d "$OUTPUT_ROOT" ]]; then
  echo "ERROR: OUTPUT_ROOT must be a writable DLC/OSS mount; got $OUTPUT_ROOT" >&2
  exit 2
fi
if [[ "$RUN_MODE" != "smoke" && "$RUN_MODE" != "formal" ]]; then
  echo "ERROR: RUN_MODE must be smoke or formal." >&2
  exit 2
fi

case "$RUN_MODE" in
  smoke)
    MAX_RECORDS=96
    EPOCHS=1
    MAX_LENGTH=2048
    ;;
  formal)
    MAX_RECORDS=0
    EPOCHS=2
    MAX_LENGTH=4096
    ;;
esac

RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-${RUN_MODE}"
RUN_ROOT="$WORK_ROOT/$RUN_ID"
SFT_DIR="$RUN_ROOT/sft"
TRAIN_OUTPUT="$RUN_ROOT/training-output"
PERSISTED_OUTPUT="$OUTPUT_ROOT/datapilot-lora/$RUN_ID"

mkdir -p "$RUN_ROOT" "$OUTPUT_ROOT"
trap 'status=$?; echo "Job failed with exit code $status"; exit "$status"' ERR

echo "=== DataPilot-LoRA DLC job ==="
echo "RUN_MODE=$RUN_MODE"
echo "MODEL_ID=$MODEL_ID"
echo "RUN_ROOT=$RUN_ROOT"
echo "PERSISTED_OUTPUT=$PERSISTED_OUTPUT"
nvidia-smi || true
df -h "$WORK_ROOT" "$OUTPUT_ROOT" || true

export PYTHONPATH="$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MODELSCOPE_CACHE="$WORK_ROOT/modelscope-cache"
export PIP_DISABLE_PIP_VERSION_CHECK=1

"$PYTHON_BIN" -m pip install --upgrade 'ms-swift>=4.0' 'datasets>=3.0,<4.8.5'

mkdir -p "$RUN_ROOT/downloads" "$RUN_ROOT/bird"
if [[ ! -f "$RUN_ROOT/downloads/bird-train.zip" ]]; then
  echo "Downloading official BIRD Train (large file; this is expected)."
  curl --fail --location --retry 3 --retry-delay 5 \
    "$BIRD_TRAIN_URL" --output "$RUN_ROOT/downloads/bird-train.zip"
fi
if [[ ! -d "$RUN_ROOT/bird/train" ]]; then
  "$PYTHON_BIN" -m zipfile -e "$RUN_ROOT/downloads/bird-train.zip" "$RUN_ROOT/bird"
fi

# The official BIRD archive includes train.json (question, evidence and gold
# SQL) alongside the train databases.  Using it here keeps the cloud job fully
# reproducible from Aliyun OSS and avoids a Hugging Face connection requirement
# in a mainland China training container.
BIRD_RECORD_PATH="$(find "$RUN_ROOT/bird" -type f -name 'train.json' -print -quit)"
if [[ -z "$BIRD_RECORD_PATH" ]]; then
  echo "ERROR: Official BIRD Train archive did not contain train.json." >&2
  exit 2
fi
echo "Using official BIRD Train supervision records: $BIRD_RECORD_PATH"

PREPARE_ARGS=(
  --dataset "$BIRD_RECORD_PATH"
  --databases-root "$RUN_ROOT/bird"
  --output-dir "$SFT_DIR"
  --seed "$SEED"
  --validation-ratio 0.10
)
if [[ "$MAX_RECORDS" -gt 0 ]]; then
  PREPARE_ARGS+=(--max-records "$MAX_RECORDS")
fi
"$PYTHON_BIN" -m app.prepare_bird_train_data "${PREPARE_ARGS[@]}"

echo "Starting Qwen LoRA fine-tuning."
CUDA_VISIBLE_DEVICES=0 swift sft \
  --model "$MODEL_ID" \
  --tuner_type lora \
  --dataset "$SFT_DIR/train.jsonl" \
  --val_dataset "$SFT_DIR/valid.jsonl" \
  --torch_dtype bfloat16 \
  --num_train_epochs "$EPOCHS" \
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
  --max_length "$MAX_LENGTH" \
  --warmup_ratio 0.05 \
  --dataloader_num_workers 4 \
  --output_dir "$TRAIN_OUTPUT"

mkdir -p "$PERSISTED_OUTPUT"
cp "$SFT_DIR/split_manifest.json" "$PERSISTED_OUTPUT/"
cp -a "$TRAIN_OUTPUT" "$PERSISTED_OUTPUT/adapter-and-logs"
cp "$CODE_ROOT/training/run_dlc_lora.sh" "$PERSISTED_OUTPUT/launch-script.sh"

echo "=== Success ==="
echo "Adapter and logs saved to: $PERSISTED_OUTPUT"
