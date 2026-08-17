"""Prepare a held-out BIRD Mini-Dev SQLite evaluation without leaking gold SQL.

The resulting ``eval-input.jsonl`` contains only the system prompt, a database
schema, the user question and optional evidence.  It is the *only* file passed
to ``swift infer``.  Gold SQL is kept separately in ``gold-records.json`` for
the execution evaluator after inference has completed.

DataPilot is intentionally a read-only SQLite agent.  Recent Mini-Dev releases
also include CRUD and non-SQLite-oriented examples, so this preparer explicitly
keeps only records whose official SQL passes the same SELECT/WITH safety policy
as the agent.  The manifest records exactly what was selected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

try:  # Supports both ``python app/file.py`` and ``python -m app.file``.
    from .baseline_sql_agent import ensure_read_only_sql, extract_sql, get_schema
    from .prepare_sft_data import SYSTEM_PROMPT, make_user_prompt
except ImportError:
    from baseline_sql_agent import ensure_read_only_sql, extract_sql, get_schema
    from prepare_sft_data import SYSTEM_PROMPT, make_user_prompt


def load_json_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"Mini-Dev dataset does not exist: {path}")
    text = path.read_text(encoding="utf-8").lstrip()
    if not text:
        raise SystemExit("Mini-Dev dataset is empty.")

    # The official Mini-Dev repository exposes its 500-record inference file
    # as JSONL, while the complete package uses a JSON array.  Supporting both
    # formats lets us retain an official source file unchanged.  In both cases
    # gold SQL is stripped before the file passed to the model is written.
    if text.startswith("["):
        raw = json.loads(text)
    else:
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(raw, list):
        raise SystemExit("Mini-Dev dataset must be a JSON array or JSONL records.")
    records = [item for item in raw if isinstance(item, dict)]
    if len(records) != len(raw):
        raise SystemExit("Mini-Dev dataset contains a non-object record.")
    return records


def index_sqlite_files(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        raise SystemExit(f"Mini-Dev database root does not exist: {root}")
    index: dict[str, Path] = {}
    duplicates: set[str] = set()
    for sqlite_path in root.rglob("*.sqlite"):
        previous = index.get(sqlite_path.stem)
        if previous is not None and previous != sqlite_path:
            duplicates.add(sqlite_path.stem)
        else:
            index[sqlite_path.stem] = sqlite_path
    if duplicates:
        examples = ", ".join(sorted(duplicates)[:5])
        raise SystemExit(f"Duplicate Mini-Dev database IDs: {examples}")
    if not index:
        raise SystemExit(f"No SQLite files found below: {root}")
    return index


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def fingerprint(records: list[dict[str, Any]]) -> str:
    content = "\n".join(json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare read-only BIRD Mini-Dev prompts without putting gold SQL in model input."
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Official mini_dev_sqlite.json")
    parser.add_argument("--databases-root", type=Path, required=True, help="Directory containing Mini-Dev SQLite files")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Keep this many eligible records in official order (0 keeps all eligible records).",
    )
    arguments = parser.parse_args()

    if arguments.max_records < 0:
        raise SystemExit("--max-records cannot be negative.")
    dataset_name = arguments.dataset.name.lower().replace("-", "_")
    if "mini_dev" not in dataset_name and "minidev" not in dataset_name:
        raise SystemExit("Safety stop: --dataset must be an explicitly named Mini-Dev dataset.")

    raw_records = load_json_records(arguments.dataset)
    database_index = index_sqlite_files(arguments.databases_root)

    selected: list[dict[str, Any]] = []
    skipped_non_read_only = 0
    skipped_missing_database = 0
    schema_cache: dict[Path, str] = {}
    inference_records: list[dict[str, Any]] = []

    for source_index, source in enumerate(raw_records):
        db_id = source.get("db_id")
        question = source.get("question")
        gold_sql = source.get("SQL", source.get("sql"))
        if not isinstance(db_id, str) or not isinstance(question, str) or not isinstance(gold_sql, str):
            raise SystemExit(f"Mini-Dev source record {source_index} is missing db_id, question or SQL.")
        try:
            safe_gold_sql = ensure_read_only_sql(extract_sql(gold_sql))
        except ValueError:
            skipped_non_read_only += 1
            continue
        database_path = database_index.get(db_id)
        if database_path is None:
            skipped_missing_database += 1
            continue

        schema = schema_cache.get(database_path)
        if schema is None:
            schema = get_schema(database_path)
            schema_cache[database_path] = schema

        evidence = str(source.get("evidence") or "")
        selected.append(
            {
                "source_index": source_index,
                "db_id": db_id,
                "question": question,
                "evidence": evidence,
                "gold_sql": safe_gold_sql,
            }
        )
        # Deliberately do not include db_id, source_index or gold_sql in the
        # model-visible request.  The evaluator pairs predictions by position.
        inference_records.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": make_user_prompt(schema, question, evidence)},
                    {"role": "assistant", "content": ""},
                ]
            }
        )
        if arguments.max_records and len(selected) >= arguments.max_records:
            break

    if not selected:
        raise SystemExit("No eligible read-only Mini-Dev SQLite records were prepared.")

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    input_path = arguments.output_dir / "eval-input.jsonl"
    gold_path = arguments.output_dir / "gold-records.json"
    manifest_path = arguments.output_dir / "manifest.json"
    write_jsonl(input_path, inference_records)
    gold_path.write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "purpose": "Held-out BIRD Mini-Dev SQLite SELECT/WITH evaluation only; never use for LoRA training.",
        "dataset": str(arguments.dataset),
        "databases_root": str(arguments.databases_root),
        "source_records": len(raw_records),
        "eligible_records": len(selected),
        "max_records": arguments.max_records,
        "skipped_non_read_only": skipped_non_read_only,
        "skipped_missing_database": skipped_missing_database,
        "database_count_used": len({record["db_id"] for record in selected}),
        "selection_fingerprint": fingerprint(selected),
        "model_input": str(input_path),
        "gold_records_for_evaluator_only": str(gold_path),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Model-visible Mini-Dev inputs: {input_path}")
    print(f"Evaluator-only gold records: {gold_path}")


if __name__ == "__main__":
    main()
