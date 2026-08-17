"""Measure execution accuracy for Text-to-SQL predictions on BIRD Train.

``ms-swift`` can report exact text accuracy, but two SQL statements may use
different syntax and still return the same answer.  This evaluator maps each
saved prediction back to its official BIRD Train record, executes both the
prediction and gold SQL against the same read-only SQLite database, and
compares the ordered result rows.

This is intended for small, reproducible learning experiments.  BIRD Mini-Dev
must remain reserved for the final, held-out evaluation.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

try:  # Supports both `python app/file.py` and `python -m app.file`.
    from .baseline_sql_agent import ensure_read_only_sql, extract_sql
except ImportError:
    from baseline_sql_agent import ensure_read_only_sql, extract_sql


DEFAULT_MAX_ROWS = 10_000


def parse_user_prompt(content: str) -> tuple[str, str]:
    """Recover the question and evidence from this project's SFT prompt."""
    question_marker = "Question:\n"
    evidence_marker = "\n\nBusiness hint:\n"
    if question_marker not in content or evidence_marker not in content:
        raise ValueError("Prediction row does not contain the expected DataPilot prompt format.")

    after_question = content.split(question_marker, 1)[1]
    question, evidence = after_question.split(evidence_marker, 1)
    # ``make_user_prompt`` deliberately renders an absent BIRD hint as
    # ``None`` so the LLM sees an explicit field.  Official source records
    # store the same value as an empty string.  Normalise only this display
    # sentinel before locating the official record; otherwise a legitimate
    # zero-hint validation question would be reported as a missing source.
    return question, "" if evidence.strip() == "None" else evidence


def index_bird_records(records: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Index source records by the exact prompt fields used during training."""
    indexed: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in records:
        question = item.get("question")
        sql = item.get("SQL", item.get("sql"))
        db_id = item.get("db_id")
        if not isinstance(question, str) or not isinstance(sql, str) or not isinstance(db_id, str):
            continue
        key = (question, str(item.get("evidence") or ""))
        indexed.setdefault(key, []).append(item)
    return indexed


def execute_query(db_path: Path, sql: str, max_rows: int) -> list[tuple[Any, ...]]:
    """Run one guarded SELECT/WITH query against a read-only SQLite database."""
    safe_sql = ensure_read_only_sql(extract_sql(sql))
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        connection.set_progress_handler(lambda: 1, 1_000_000)
        rows = connection.execute(safe_sql).fetchmany(max_rows + 1)
    if len(rows) > max_rows:
        raise RuntimeError(f"Query returned more than {max_rows} rows; refusing an unbounded comparison.")
    return rows


def preview(rows: list[tuple[Any, ...]], limit: int = 3) -> str:
    """Keep the JSON report readable while retaining enough debugging context."""
    text = repr(rows[:limit])
    if len(rows) > limit:
        text = f"{text[:-1]}, ...]"
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare BIRD prediction and gold SQL by execution result.")
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL emitted by `swift infer`.")
    parser.add_argument("--bird-train", type=Path, required=True, help="Official BIRD Train train.json.")
    parser.add_argument(
        "--databases-root",
        type=Path,
        required=True,
        help="Directory containing BIRD Train <db_id>/<db_id>.sqlite folders.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Where to save the detailed JSON report.")
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    arguments = parser.parse_args()

    if arguments.max_rows < 1:
        raise SystemExit("--max-rows must be positive.")
    if not arguments.predictions.is_file():
        raise SystemExit(f"Prediction file does not exist: {arguments.predictions}")
    if not arguments.bird_train.is_file():
        raise SystemExit(f"BIRD Train record file does not exist: {arguments.bird_train}")
    if not arguments.databases_root.is_dir():
        raise SystemExit(f"BIRD database directory does not exist: {arguments.databases_root}")

    bird_records = json.loads(arguments.bird_train.read_text(encoding="utf-8"))
    if not isinstance(bird_records, list):
        raise SystemExit("--bird-train must contain a JSON array of BIRD records.")
    bird_index = index_bird_records(bird_records)
    prediction_rows = [
        json.loads(line)
        for line in arguments.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    cases: list[dict[str, Any]] = []
    correct = 0
    for position, prediction in enumerate(prediction_rows, start=1):
        case: dict[str, Any] = {"position": position, "status": "ERROR"}
        try:
            messages = prediction.get("messages", [])
            user_content = next(
                item["content"]
                for item in messages
                if isinstance(item, dict) and item.get("role") == "user" and isinstance(item.get("content"), str)
            )
            question, evidence = parse_user_prompt(user_content)
            matches = bird_index.get((question, evidence), [])
            if len(matches) != 1:
                raise ValueError(f"Expected one BIRD source record, found {len(matches)}.")

            source = matches[0]
            db_id = source["db_id"]
            db_path = arguments.databases_root / db_id / f"{db_id}.sqlite"
            if not db_path.is_file():
                raise FileNotFoundError(f"Missing database for {db_id}: {db_path}")

            predicted_sql = str(prediction.get("response") or "")
            gold_sql = str(source.get("SQL", source.get("sql")) or "")

            # Record the identity and both queries before executing either one.
            # A generated query may fail to parse or time out; retaining this
            # context makes an ERROR just as useful for error analysis as a
            # successful comparison.
            case.update(
                {
                    "db_id": db_id,
                    "question": question,
                    "predicted_sql": extract_sql(predicted_sql),
                    "gold_sql": extract_sql(gold_sql),
                }
            )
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
        except (KeyError, StopIteration, ValueError, sqlite3.Error, RuntimeError, FileNotFoundError) as error:
            case["error"] = str(error)

        cases.append(case)
        summary = case.get("status", "ERROR")
        db_name = case.get("db_id", "-")
        print(f"[{position}] {summary} | database: {db_name}")
        if summary == "ERROR":
            print(f"    error: {case['error']}")

    total = len(cases)
    execution_accuracy = correct / total if total else 0.0
    report = {
        "metric": "strict ordered execution accuracy",
        "predictions": str(arguments.predictions),
        "bird_train": str(arguments.bird_train),
        "databases_root": str(arguments.databases_root),
        "total": total,
        "correct": correct,
        "execution_accuracy": execution_accuracy,
        "cases": cases,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\nStrict execution accuracy: {correct}/{total} = {execution_accuracy:.1%}")
    print(f"Detailed report saved to: {arguments.output}")


if __name__ == "__main__":
    main()
