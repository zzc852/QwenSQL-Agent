"""Evaluate the baseline Text-to-SQL agent on selected BIRD questions.

This is deliberately a small learning evaluator.  It executes the model SQL
and the BIRD reference SQL against the same read-only SQLite database, then
compares their result rows.  The reported number is execution accuracy.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

try:  # Supports both `python app/file.py` and `python -m app.file`.
    from .baseline_sql_agent import (
        call_qwen,
        ensure_read_only_sql,
        get_schema,
        load_api_key,
    )
except ImportError:
    from baseline_sql_agent import (
        call_qwen,
        ensure_read_only_sql,
        get_schema,
        load_api_key,
    )


MAX_EVALUATION_ROWS = 10_000


def execute_for_evaluation(db_path: Path, sql: str) -> list[tuple[Any, ...]]:
    """Execute one safe query and return enough rows for this tiny benchmark."""
    safe_sql = ensure_read_only_sql(sql)
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        connection.set_progress_handler(lambda: 1, 1_000_000)
        rows = connection.execute(safe_sql).fetchmany(MAX_EVALUATION_ROWS + 1)
    if len(rows) > MAX_EVALUATION_ROWS:
        raise RuntimeError(f"Query returned over {MAX_EVALUATION_ROWS} rows.")
    return rows


def same_result(left: list[tuple[Any, ...]], right: list[tuple[Any, ...]]) -> bool:
    """Compare ordered SQL results, as needed for ranking and ORDER BY questions."""
    return left == right


def preview_rows(rows: list[tuple[Any, ...]], limit: int = 5) -> str:
    """Keep terminal output readable while still comparing every result row."""
    preview = repr(rows[:limit])
    if len(rows) > limit:
        preview = f"{preview[:-1]}, ...]"
    return f"{preview} (rows: {len(rows)})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure baseline execution accuracy on BIRD.")
    parser.add_argument("--dataset", type=Path, required=True, help="mini_dev_sqlite.json path")
    parser.add_argument("--db-dir", type=Path, required=True, help="Directory containing *.sqlite")
    parser.add_argument("--indices", type=int, nargs="+", required=True, help="Dataset indices to run")
    parser.add_argument("--model", default="qwen-plus", help="DashScope model ID")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    arguments = parser.parse_args()

    records = json.loads(arguments.dataset.read_text(encoding="utf-8"))
    api_key = load_api_key(arguments.env_file)
    correct = 0

    for index in arguments.indices:
        item = records[index]
        db_path = arguments.db_dir / f"{item['db_id']}.sqlite"
        if not db_path.is_file():
            raise SystemExit(f"Database not found for index {index}: {db_path}")

        print(f"\n{'=' * 72}\nBIRD index {index}: {item['question']}")
        try:
            model_sql = call_qwen(
                api_key=api_key,
                model=arguments.model,
                schema=get_schema(db_path),
                question=item["question"],
                evidence=item.get("evidence", ""),
            )
            predicted_rows = execute_for_evaluation(db_path, model_sql)
            reference_rows = execute_for_evaluation(db_path, item["SQL"])
            is_correct = same_result(predicted_rows, reference_rows)
        except (RuntimeError, ValueError, sqlite3.Error, KeyError) as error:
            model_sql = "<no executable SQL>"
            predicted_rows = []
            reference_rows = []
            is_correct = False
            print(f"Agent error: {error}")

        correct += int(is_correct)
        print("Model SQL:", model_sql)
        print("Model result:", preview_rows(predicted_rows))
        print("Reference result:", preview_rows(reference_rows))
        print("Result:", "CORRECT" if is_correct else "WRONG")

    total = len(arguments.indices)
    print(f"\nExecution accuracy: {correct}/{total} = {correct / total:.1%}")


if __name__ == "__main__":
    main()
