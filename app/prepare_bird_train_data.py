"""Prepare the official BIRD *training* split for DataPilot-LoRA.

This is deliberately separate from ``prepare_sft_data.py``.  Mini-Dev is an
evaluation benchmark, never a training source.  This program takes the
official BIRD training records plus the official BIRD train databases, renders
each database schema, and writes ms-swift compatible
``messages`` JSONL files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

try:  # Supports both `python app/file.py` and `python -m app.file`.
    from .baseline_sql_agent import get_schema
    from .prepare_sft_data import make_training_record
except ImportError:
    from baseline_sql_agent import get_schema
    from prepare_sft_data import make_training_record


def load_records(dataset_path: Path) -> list[dict[str, Any]]:
    """Read either a JSON array or JSONL records from the official BIRD train set."""
    if not dataset_path.is_file():
        raise SystemExit(f"Training-record file does not exist: {dataset_path}")

    text = dataset_path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit(f"Training-record file is empty: {dataset_path}")

    if dataset_path.suffix.lower() == ".jsonl":
        raw_records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        raw_records = json.loads(text)

    if not isinstance(raw_records, list):
        raise SystemExit("Expected a JSON array or JSONL records.")

    normalised: list[dict[str, Any]] = []
    for index, raw_item in enumerate(raw_records):
        if not isinstance(raw_item, dict):
            raise SystemExit(f"Record {index} is not a JSON object.")

        sql = raw_item.get("SQL", raw_item.get("sql"))
        required = {"db_id", "question"}
        missing = sorted(key for key in required if not raw_item.get(key))
        if missing or not isinstance(sql, str) or not sql.strip():
            raise SystemExit(f"Record {index} is missing required BIRD fields: {missing or ['SQL']}")

        item = dict(raw_item)
        item["SQL"] = sql
        item["evidence"] = str(item.get("evidence") or "")
        normalised.append(item)
    return normalised


def ensure_training_source(dataset_path: Path) -> None:
    """Fail loudly if somebody accidentally points the trainer at Mini-Dev."""
    path_text = str(dataset_path).lower().replace("-", "_")
    if "mini_dev" in path_text or "minidev" in path_text:
        raise SystemExit(
            "Safety stop: Mini-Dev is final evaluation data, not LoRA training data. "
            "Use bird23-train-filtered instead."
        )


def build_database_index(databases_root: Path) -> dict[str, Path]:
    """Index BIRD's nested ``<db_id>/<db_id>.sqlite`` directory structure."""
    if not databases_root.is_dir():
        raise SystemExit(f"Database root does not exist: {databases_root}")

    index: dict[str, Path] = {}
    duplicate_ids: set[str] = set()
    for sqlite_path in databases_root.rglob("*.sqlite"):
        db_id = sqlite_path.stem
        previous = index.get(db_id)
        if previous is not None and previous != sqlite_path:
            duplicate_ids.add(db_id)
        else:
            index[db_id] = sqlite_path

    if duplicate_ids:
        examples = ", ".join(sorted(duplicate_ids)[:5])
        raise SystemExit(f"Duplicate SQLite database IDs under {databases_root}: {examples}")
    if not index:
        raise SystemExit(f"No .sqlite files found under {databases_root}")
    return index


def is_read_only_query(sql: str) -> bool:
    """Keep SFT targets compatible with this project's SELECT-only executor."""
    normalised = sql.strip().lower()
    return normalised.startswith("select") or normalised.startswith("with")


def write_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def fingerprint_records(records: list[dict[str, Any]]) -> str:
    """Return a reproducible, privacy-free fingerprint of a prepared split."""
    content = "\n".join(json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the BIRD training split for Qwen SFT.")
    parser.add_argument("--dataset", type=Path, required=True, help="Official BIRD Train JSON/JSONL")
    parser.add_argument("--databases-root", type=Path, required=True, help="Unzipped official BIRD Train directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for train/valid JSONL")
    parser.add_argument("--validation-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="For a smoke run only: deterministically keep this many records (0 keeps all).",
    )
    arguments = parser.parse_args()

    if not 0 < arguments.validation_ratio < 1:
        raise SystemExit("--validation-ratio must be between 0 and 1.")
    if arguments.max_records < 0:
        raise SystemExit("--max-records cannot be negative.")

    ensure_training_source(arguments.dataset)
    raw_records = load_records(arguments.dataset)
    database_index = build_database_index(arguments.databases_root)
    missing_databases = sorted({item["db_id"] for item in raw_records} - database_index.keys())
    if missing_databases:
        examples = ", ".join(missing_databases[:10])
        raise SystemExit(
            f"{len(missing_databases)} BIRD databases are missing below {arguments.databases_root}; "
            f"examples: {examples}"
        )

    # The filtered data is shuffled once with a recorded seed.  A small smoke
    # run samples from exactly the same order as a future formal run.
    random_generator = random.Random(arguments.seed)
    random_generator.shuffle(raw_records)
    selected_raw_records = raw_records[: arguments.max_records or None]

    schema_cache: dict[Path, str] = {}
    prepared_records: list[dict[str, Any]] = []
    skipped_non_read_only = 0
    for item in selected_raw_records:
        if not is_read_only_query(item["SQL"]):
            skipped_non_read_only += 1
            continue
        database_path = database_index[item["db_id"]]
        schema = schema_cache.get(database_path)
        if schema is None:
            schema = get_schema(database_path)
            schema_cache[database_path] = schema
        prepared_records.append(make_training_record(item, schema))

    if len(prepared_records) < 2:
        raise SystemExit("Fewer than two eligible SELECT/WITH records remain; cannot form train/validation splits.")

    validation_count = max(1, int(len(prepared_records) * arguments.validation_ratio))
    validation_records = prepared_records[:validation_count]
    training_records = prepared_records[validation_count:]

    train_path = arguments.output_dir / "train.jsonl"
    validation_path = arguments.output_dir / "valid.jsonl"
    write_jsonl(training_records, train_path)
    write_jsonl(validation_records, validation_path)

    manifest = {
        "purpose": "BIRD train only; Mini-Dev is excluded and reserved for final evaluation.",
        "source": str(arguments.dataset),
        "database_root": str(arguments.databases_root),
        "seed": arguments.seed,
        "validation_ratio": arguments.validation_ratio,
        "source_records": len(raw_records),
        "selected_records": len(selected_raw_records),
        "skipped_non_read_only": skipped_non_read_only,
        "training_records": len(training_records),
        "validation_records": len(validation_records),
        "training_sha256": fingerprint_records(training_records),
        "validation_sha256": fingerprint_records(validation_records),
        "database_count": len(database_index),
    }
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    (arguments.output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Wrote training data to {train_path}")
    print(f"Wrote validation data to {validation_path}")


if __name__ == "__main__":
    main()
