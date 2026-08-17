#!/usr/bin/env bash
# One-command final held-out BIRD Mini-Dev SQLite evaluation for PAI-DSW.
#
# The Google Drive package is deliberately not used here.  The official
# Mini-Dev question file is fetched directly from the upstream repository, and
# the matching official BIRD Dev SQLite databases are fetched from the same
# Aliyun OSS host that serves BIRD Train.  This script never trains and never
# puts gold SQL into the model-visible input.
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/mnt/workspace}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/mnt/workspace}"
MINIDEV_ROOT="${MINIDEV_ROOT:-$WORKSPACE_ROOT/official-bird-mini-dev}"
DEV_ZIP="$MINIDEV_ROOT/bird-dev.zip"
DEV_EXTRACT="$MINIDEV_ROOT/bird-dev"
DEV_URL="${DEV_URL:-https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip}"
DATASET="$MINIDEV_ROOT/mini_dev_sqlite.jsonl"
PROMPT_URL="${PROMPT_URL:-https://raw.githubusercontent.com/bird-bench/mini_dev/main/finetuning/inference/mini_dev_prompt.jsonl}"

if [[ ! -d "$PROJECT_ROOT/app" || ! -f "$PROJECT_ROOT/training/run_final_minidev_evaluation.sh" ]]; then
  echo "ERROR: PROJECT_ROOT must contain app/ and training/run_final_minidev_evaluation.sh. Got: $PROJECT_ROOT" >&2
  exit 2
fi
mkdir -p "$MINIDEV_ROOT"

if [[ ! -f "$DATASET" ]]; then
  echo "=== [1/5] Downloading official Mini-Dev SQLite questions from GitHub ==="
  curl --fail --location --retry 3 --retry-all-errors --progress-bar \
    "$PROMPT_URL" --output "$DATASET"
else
  echo "=== [1/5] Reusing official Mini-Dev question file: $DATASET ==="
fi

if [[ ! -f "$DEV_ZIP" ]]; then
  echo "=== [2/5] Downloading official BIRD Dev SQLite archive from Aliyun OSS ==="
  curl --fail --location --retry 3 --retry-all-errors --progress-bar \
    "$DEV_URL" --output "$DEV_ZIP"
else
  echo "=== [2/5] Reusing existing archive: $DEV_ZIP ==="
fi

DATABASES_ROOT="$(find "$DEV_EXTRACT" -type d -name dev_databases -not -path '*/_MACOSX/*' -print -quit 2>/dev/null || true)"
if [[ -z "$DATABASES_ROOT" ]]; then
  echo "=== [3/5] Extracting BIRD Dev SQLite databases ==="
  mkdir -p "$DEV_EXTRACT"
  python3 -m zipfile -e "$DEV_ZIP" "$DEV_EXTRACT"
  # BIRD's public dev.zip contains a second dev_databases.zip.  Unpack that
  # nested archive as well; otherwise there are no SQLite files to evaluate.
  NESTED_DATABASE_ZIP="$(find "$DEV_EXTRACT" -type f -name dev_databases.zip -not -path '*/_MACOSX/*' -print -quit 2>/dev/null || true)"
  if [[ -n "$NESTED_DATABASE_ZIP" ]]; then
    python3 -m zipfile -e "$NESTED_DATABASE_ZIP" "$(dirname "$NESTED_DATABASE_ZIP")"
  fi
  DATABASES_ROOT="$(find "$DEV_EXTRACT" -type d -name dev_databases -not -path '*/_MACOSX/*' -print -quit 2>/dev/null || true)"
fi
if [[ -z "$DATABASES_ROOT" ]]; then
  echo "ERROR: dev.zip was downloaded but no dev_databases/ directory was found below $DEV_EXTRACT" >&2
  exit 2
fi

DATABASE_COUNT="$(find "$DATABASES_ROOT" -type f -name '*.sqlite' | wc -l | tr -d ' ')"
if [[ "$DATABASE_COUNT" -eq 0 ]]; then
  echo "ERROR: no SQLite files were found below $DATABASES_ROOT" >&2
  exit 2
fi

echo "=== [4/5] Official Mini-Dev source ready ==="
echo "Question file: $DATASET"
echo "SQLite root:   $DATABASES_ROOT"
echo "SQLite files:  $DATABASE_COUNT"
echo "=== [5/5] Starting held-out evaluation (Qwen + existing best LoRA, no training) ==="

exec bash "$PROJECT_ROOT/training/run_final_minidev_evaluation.sh" "$DATASET" "$DATABASES_ROOT"
