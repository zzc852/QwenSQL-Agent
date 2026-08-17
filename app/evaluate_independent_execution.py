"""Measure held-out Mini-Dev execution accuracy after local LoRA inference.

This evaluator is deliberately position-based: ``prepare_independent_sqlite_eval``
writes an answer-free inference JSONL in the same order as its separate gold
record file.  The gold SQL is never read by, or written into, the model input.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

try:  # Supports both ``python app/file.py`` and ``python -m app.file``.
    from .baseline_sql_agent import ensure_read_only_sql, extract_sql
except ImportError:
    from baseline_sql_agent import ensure_read_only_sql, extract_sql


DEFAULT_MAX_ROWS = 10_000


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
    return index


def execute_query(db_path: Path, sql: str, max_rows: int) -> list[tuple[Any, ...]]:
    safe_sql = ensure_read_only_sql(extract_sql(sql))
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        connection.set_progress_handler(lambda: 1, 1_000_000)
        rows = connection.execute(safe_sql).fetchmany(max_rows + 1)
    if len(rows) > max_rows:
        raise RuntimeError(f"Query returned more than {max_rows} rows; refusing an unbounded comparison.")
    return rows


def preview(rows: list[tuple[Any, ...]], limit: int = 3) -> str:
    text = repr(rows[:limit])
    return f"{text[:-1]}, ...]" if len(rows) > limit else text


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare held-out Mini-Dev predictions by SQLite execution.")
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL emitted by swift infer")
    parser.add_argument("--gold-records", type=Path, required=True, help="Evaluator-only gold-records.json")
    parser.add_argument("--databases-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    arguments = parser.parse_args()

    if arguments.max_rows < 1:
        raise SystemExit("--max-rows must be positive.")
    if not arguments.predictions.is_file() or not arguments.gold_records.is_file():
        raise SystemExit("Predictions and evaluator-only gold records must both exist.")

    predictions = [
        json.loads(line) for line in arguments.predictions.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    gold_records = json.loads(arguments.gold_records.read_text(encoding="utf-8"))
    if not isinstance(gold_records, list):
        raise SystemExit("--gold-records must be a JSON array.")
    if len(predictions) != len(gold_records):
        raise SystemExit(f"Prediction/gold count mismatch: {len(predictions)} predictions, {len(gold_records)} gold records.")
    database_index = index_sqlite_files(arguments.databases_root)

    cases: list[dict[str, Any]] = []
    correct = 0
    for position, (prediction, gold) in enumerate(zip(predictions, gold_records), start=1):
        case: dict[str, Any] = {
            "position": position,
            "source_index": gold.get("source_index"),
            "db_id": gold.get("db_id"),
            "question": gold.get("question"),
            "status": "ERROR",
        }
        try:
            db_id = str(gold["db_id"])
            db_path = database_index.get(db_id)
            if db_path is None:
                raise FileNotFoundError(f"Missing Mini-Dev SQLite database: {db_id}")
            predicted_sql = extract_sql(str(prediction.get("response") or ""))
            gold_sql = str(gold["gold_sql"])
            case.update({"predicted_sql": predicted_sql, "gold_sql": gold_sql})
            predicted_rows = execute_query(db_path, predicted_sql, arguments.max_rows)
            gold_rows = execute_query(db_path, gold_sql, arguments.max_rows)
            is_correct = predicted_rows == gold_rows
            correct += int(is_correct)
            case.update(
                {
                    "status": "CORRECT" if is_correct else "WRONG",
                    "predicted_row_count": len(predicted_rows),
                    "gold_row_count": len(gold_rows),
                    "predicted_preview": preview(predicted_rows),
                    "gold_preview": preview(gold_rows),
                }
            )
        except (KeyError, ValueError, sqlite3.Error, RuntimeError, FileNotFoundError) as error:
            case["error"] = str(error)

        cases.append(case)
        print(f"[{position}/{len(gold_records)}] {case['status']} | database: {case['db_id']}")
        if case["status"] == "ERROR":
            print(f"    error: {case['error']}")

    total = len(cases)
    report = {
        "metric": "strict ordered execution accuracy",
        "scope": "held-out BIRD Mini-Dev SQLite records whose gold SQL is SELECT/WITH only",
        "predictions": str(arguments.predictions),
        "gold_records": str(arguments.gold_records),
        "databases_root": str(arguments.databases_root),
        "total": total,
        "correct": correct,
        "execution_accuracy": correct / total if total else 0.0,
        "cases": cases,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nStrict execution accuracy: {correct}/{total} = {report['execution_accuracy']:.1%}")
    print(f"Detailed report saved to: {arguments.output}")


if __name__ == "__main__":
    main()
