"""Self-contained PAI-DLC smoke/formal runner without project imports."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path


BIRD_TRAIN_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip"
FILTERED_TRAIN_URL = (
    "https://huggingface.co/datasets/birdsql/bird23-train-filtered/"
    "resolve/main/data/train-00000-of-00001.jsonl"
)
SYSTEM_PROMPT = (
    "You are a SQLite data analyst. Return exactly one read-only SQL query "
    "for the user question. Use only the supplied schema. Return SQL only: "
    "no Markdown and no explanation."
)


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def download(url: str, target: Path) -> None:
    if target.is_file():
        print(f"Reusing {target}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}", flush=True)
    urllib.request.urlretrieve(url, target)


def schema_for(database: Path) -> str:
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        tables = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        lines: list[str] = []
        for (table_name,) in tables:
            columns = connection.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            lines.append(
                f"{table_name}(" + ", ".join(f"{column[1]} ({column[2]})" for column in columns) + ")"
            )
    return "\n".join(lines)


def make_record(item: dict[str, object], schema: str) -> dict[str, object]:
    evidence = str(item.get("evidence") or "")
    question = str(item["question"])
    sql = str(item["SQL"])
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Database schema:\n{schema}\n\nQuestion:\n{question}\n\nBusiness hint:\n{evidence or 'None'}",
            },
            {"role": "assistant", "content": sql.strip()},
        ]
    }


def write_jsonl(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    mode = os.environ.get("RUN_MODE", "smoke")
    if mode not in {"smoke", "formal"}:
        raise SystemExit("RUN_MODE must be smoke or formal")
    max_records, epochs, max_length = (96, 1, 2048) if mode == "smoke" else (0, 2, 4096)
    run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{mode}"
    root = Path("/root/datapilot-inline") / run_id
    output_root = Path("/mnt/output") / "datapilot-lora" / run_id
    downloads, bird_root, sft_root = root / "downloads", root / "bird", root / "sft"
    output_root.parent.mkdir(parents=True, exist_ok=True)
    print(f"=== DataPilot-LoRA inline DLC job: {mode} ===", flush=True)
    run([sys.executable, "-m", "pip", "install", "--upgrade", "ms-swift>=4.0", "datasets>=3.0,<4.8.5"])

    train_zip = downloads / "bird-train.zip"
    download(BIRD_TRAIN_URL, train_zip)
    if not any(bird_root.rglob("*.sqlite")):
        print("Extracting official BIRD Train with Python zipfile", flush=True)
        bird_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(train_zip) as archive:
            archive.extractall(bird_root)
    filtered_path = downloads / "bird23-train-filtered.jsonl"
    download(FILTERED_TRAIN_URL, filtered_path)

    raw = [json.loads(line) for line in filtered_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    databases = {path.stem: path for path in bird_root.rglob("*.sqlite")}
    random.Random(42).shuffle(raw)
    selected = raw[:max_records or None]
    cache: dict[Path, str] = {}
    prepared: list[dict[str, object]] = []
    skipped = 0
    for item in selected:
        sql = str(item.get("SQL", item.get("sql", ""))).strip()
        db_id = str(item.get("db_id", ""))
        if not sql.lower().startswith(("select", "with")):
            skipped += 1
            continue
        if not db_id or db_id not in databases or not item.get("question"):
            raise SystemExit(f"Invalid BIRD training record or missing database: {db_id}")
        item["SQL"] = sql
        db = databases[db_id]
        cache.setdefault(db, schema_for(db))
        prepared.append(make_record(item, cache[db]))
    if len(prepared) < 2:
        raise SystemExit("Fewer than two eligible SELECT/WITH records")
    validation_count = max(1, int(len(prepared) * 0.10))
    valid, train = prepared[:validation_count], prepared[validation_count:]
    sft_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(train, sft_root / "train.jsonl")
    write_jsonl(valid, sft_root / "valid.jsonl")
    manifest = {
        "purpose": "BIRD Train only; Mini-Dev excluded",
        "mode": mode,
        "seed": 42,
        "source_records": len(raw),
        "selected_records": len(selected),
        "skipped_non_read_only": skipped,
        "training_records": len(train),
        "validation_records": len(valid),
        "database_count": len(databases),
        "training_sha256": hashlib.sha256("\n".join(json.dumps(row, sort_keys=True) for row in train).encode()).hexdigest(),
    }
    (sft_root / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)

    os.environ["MODELSCOPE_CACHE"] = str(root / "modelscope-cache")
    training_output = root / "training-output"
    run(
        [
            "swift", "sft", "--model", "Qwen/Qwen3-4B-Instruct-2507", "--tuner_type", "lora",
            "--dataset", str(sft_root / "train.jsonl"), "--val_dataset", str(sft_root / "valid.jsonl"),
            "--torch_dtype", "bfloat16", "--num_train_epochs", str(epochs),
            "--per_device_train_batch_size", "1", "--per_device_eval_batch_size", "1",
            "--learning_rate", "1e-4", "--lora_rank", "8", "--lora_alpha", "32",
            "--target_modules", "all-linear", "--gradient_accumulation_steps", "16",
            "--eval_strategy", "steps", "--eval_steps", "50", "--save_strategy", "steps",
            "--save_steps", "50", "--save_total_limit", "2", "--logging_steps", "5",
            "--max_length", str(max_length), "--warmup_ratio", "0.05",
            "--dataloader_num_workers", "4", "--output_dir", str(training_output),
        ]
    )
    output_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sft_root / "split_manifest.json", output_root / "split_manifest.json")
    shutil.copy2(Path(__file__), output_root / "run_dlc_inline.py")
    shutil.copytree(training_output, output_root / "adapter-and-logs", dirs_exist_ok=True)
    print(f"=== Success: adapter and logs saved to {output_root} ===", flush=True)


if __name__ == "__main__":
    main()
