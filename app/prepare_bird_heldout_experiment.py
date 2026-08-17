"""Create a reproducible BIRD Train train/dev/held-out experiment split.

The project deliberately keeps three roles separate:

* ``train.jsonl`` is the only file used for LoRA supervision.
* ``dev.jsonl`` is used by the trainer to select a checkpoint.
* ``test-input.jsonl`` is passed to inference and contains no gold SQL.

``test-gold.json`` is evaluator-only.  It is paired with predictions by
position after inference completes.  The split manifest records the seed,
ratios, record identities, and hashes so that a resume metric can be audited
without claiming that this is an official hidden BIRD test set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

try:  # Supports both ``python app/file.py`` and ``python -m app.file``.
    from .baseline_sql_agent import get_schema
    from .prepare_bird_train_data import build_database_index, is_read_only_query, load_records
    from .prepare_sft_data import SYSTEM_PROMPT, make_training_record, make_user_prompt
except ImportError:
    from baseline_sql_agent import get_schema
    from prepare_bird_train_data import build_database_index, is_read_only_query, load_records
    from prepare_sft_data import SYSTEM_PROMPT, make_training_record, make_user_prompt


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def record_id(source_index: int, item: dict[str, Any]) -> str:
    """Return a stable identity without depending on a mutable JSON key order."""
    identity = {
        "source_index": source_index,
        "db_id": item["db_id"],
        "question": item["question"],
        "evidence": item.get("evidence", ""),
        "gold_sql": item["SQL"],
    }
    payload = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_hash(records: list[dict[str, Any]]) -> str:
    payload = "\n".join(record["record_id"] for record in records)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def database_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(record["db_id"] for record in records).items()))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create BIRD Train LoRA train/dev/fixed-held-out files without leaking gold SQL to inference."
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Official BIRD Train train.json")
    parser.add_argument("--databases-root", type=Path, required=True, help="Root containing BIRD Train SQLite files")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--development-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Smoke-run cap only; 0 keeps every eligible BIRD Train record.",
    )
    arguments = parser.parse_args()

    if not 0 < arguments.development_ratio < 1:
        raise SystemExit("--development-ratio must be between 0 and 1.")
    if not 0 < arguments.test_ratio < 1:
        raise SystemExit("--test-ratio must be between 0 and 1.")
    if arguments.development_ratio + arguments.test_ratio >= 1:
        raise SystemExit("Development and test ratios must leave records for training.")
    if arguments.max_records < 0:
        raise SystemExit("--max-records cannot be negative.")

    dataset_text = str(arguments.dataset).lower().replace("-", "_")
    if "mini_dev" in dataset_text or "minidev" in dataset_text:
        raise SystemExit("Safety stop: this experiment must use BIRD Train, never Mini-Dev.")

    raw_records = load_records(arguments.dataset)
    database_index = build_database_index(arguments.databases_root)
    candidates: list[tuple[int, dict[str, Any]]] = []
    skipped_non_read_only = 0
    for source_index, item in enumerate(raw_records):
        if not is_read_only_query(item["SQL"]):
            skipped_non_read_only += 1
            continue
        if item["db_id"] not in database_index:
            raise SystemExit(f"Missing SQLite database for BIRD record {source_index}: {item['db_id']}")
        candidates.append((source_index, item))

    random.Random(arguments.seed).shuffle(candidates)
    if arguments.max_records:
        candidates = candidates[: arguments.max_records]
    if len(candidates) < 10:
        raise SystemExit("Fewer than ten eligible BIRD Train records remain; cannot make a controlled split.")

    prepared: list[dict[str, Any]] = []
    schema_cache: dict[Path, str] = {}
    for source_index, item in candidates:
        database_path = database_index[item["db_id"]]
        schema = schema_cache.get(database_path)
        if schema is None:
            schema = get_schema(database_path)
            schema_cache[database_path] = schema
        prepared.append(
            {
                "record_id": record_id(source_index, item),
                "source_index": source_index,
                "db_id": item["db_id"],
                "question": item["question"],
                "evidence": str(item.get("evidence") or ""),
                "gold_sql": item["SQL"].strip(),
                "schema": schema,
            }
        )

    development_count = max(1, round(len(prepared) * arguments.development_ratio))
    test_count = max(1, round(len(prepared) * arguments.test_ratio))
    training_count = len(prepared) - development_count - test_count
    if training_count < 1:
        raise SystemExit("Split ratios leave no training examples.")

    development_records = prepared[:development_count]
    test_records = prepared[development_count : development_count + test_count]
    training_records = prepared[development_count + test_count :]

    def supervised(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            make_training_record(
                {
                    "question": record["question"],
                    "evidence": record["evidence"],
                    "SQL": record["gold_sql"],
                },
                record["schema"],
            )
            for record in records
        ]

    def inference(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": make_user_prompt(record["schema"], record["question"], record["evidence"]),
                    },
                    {"role": "assistant", "content": ""},
                ]
            }
            for record in records
        ]

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(arguments.output_dir / "train.jsonl", supervised(training_records))
    write_jsonl(arguments.output_dir / "dev.jsonl", supervised(development_records))
    write_jsonl(arguments.output_dir / "test-input.jsonl", inference(test_records))

    # No schema or gold SQL is written to the model-visible test JSONL above.
    evaluator_gold = [
        {
            "record_id": record["record_id"],
            "source_index": record["source_index"],
            "db_id": record["db_id"],
            "question": record["question"],
            "gold_sql": record["gold_sql"],
        }
        for record in test_records
    ]
    (arguments.output_dir / "test-gold.json").write_text(
        json.dumps(evaluator_gold, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "purpose": "Controlled in-domain BIRD Train record-level held-out comparison of base Qwen and Qwen + LoRA.",
        "scope_note": (
            "This is not the official hidden BIRD test set. Questions are held out from LoRA supervision, "
            "but databases may overlap between train, development, and test splits."
        ),
        "dataset": str(arguments.dataset),
        "databases_root": str(arguments.databases_root),
        "seed": arguments.seed,
        "source_records": len(raw_records),
        "eligible_read_only_records": len(prepared),
        "skipped_non_read_only": skipped_non_read_only,
        "max_records": arguments.max_records,
        "ratios": {"train": 1 - arguments.development_ratio - arguments.test_ratio, "development": arguments.development_ratio, "test": arguments.test_ratio},
        "counts": {"train": len(training_records), "development": len(development_records), "test": len(test_records)},
        "split_sha256": {
            "train": split_hash(training_records),
            "development": split_hash(development_records),
            "test": split_hash(test_records),
        },
        "test_record_ids": [record["record_id"] for record in test_records],
        "database_counts": {
            "train": database_counts(training_records),
            "development": database_counts(development_records),
            "test": database_counts(test_records),
        },
        "model_visible_test_input": str(arguments.output_dir / "test-input.jsonl"),
        "evaluator_only_gold": str(arguments.output_dir / "test-gold.json"),
    }
    (arguments.output_dir / "split-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"LoRA training input: {arguments.output_dir / 'train.jsonl'}")
    print(f"Checkpoint selection input: {arguments.output_dir / 'dev.jsonl'}")
    print(f"Model-visible held-out input: {arguments.output_dir / 'test-input.jsonl'}")
    print(f"Evaluator-only held-out gold: {arguments.output_dir / 'test-gold.json'}")


if __name__ == "__main__":
    main()
