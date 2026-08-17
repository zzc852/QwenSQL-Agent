"""Classify RAG outcome errors using a matching gold-table coverage report."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"File does not exist: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("cases"), list):
        raise SystemExit(f"Expected a JSON report with cases: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify Schema RAG failures as retrieval misses or SQL-generation failures.")
    parser.add_argument("--execution-report", type=Path, required=True)
    parser.add_argument("--coverage-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    execution = load(arguments.execution_report)
    coverage = load(arguments.coverage_report)
    if len(execution["cases"]) != len(coverage["cases"]):
        raise SystemExit("Execution and coverage reports differ in size; do not classify mismatched runs.")

    counts: Counter[str] = Counter()
    cases: list[dict[str, Any]] = []
    for position, (outcome, retrieval) in enumerate(zip(execution["cases"], coverage["cases"]), start=1):
        if not isinstance(outcome, dict) or not isinstance(retrieval, dict):
            raise SystemExit(f"Position {position}: malformed report case")
        if retrieval.get("coverage_status") == "SOURCE_GOLD_UNEXECUTABLE":
            category = "SOURCE_GOLD_UNEXECUTABLE"
        elif outcome.get("status") == "CORRECT":
            category = "CORRECT"
        elif retrieval.get("missing_gold_tables"):
            category = "RETRIEVAL_MISS"
        elif outcome.get("status") == "ERROR":
            category = "SQL_EXECUTION_ERROR"
        else:
            category = "SQL_GENERATION_OR_JOIN_ERROR"
        counts[category] += 1
        cases.append(
            {
                "position": position,
                "category": category,
                "db_id": retrieval.get("db_id"),
                "question": retrieval.get("question"),
                "selected_tables": retrieval.get("selected_tables"),
                "required_gold_tables": retrieval.get("required_gold_tables"),
                "missing_gold_tables": retrieval.get("missing_gold_tables"),
                "execution_status": outcome.get("status"),
                "execution_error": outcome.get("error"),
                "predicted_sql": outcome.get("predicted_sql"),
            }
        )
    report = {
        "purpose": "Post-hoc diagnosis only; categories do not change execution accuracy.",
        "total": len(cases),
        "counts": dict(counts),
        "cases": cases,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== Schema RAG v3 error diagnosis ===")
    print(f"Correct: {counts['CORRECT']}")
    print(f"Source gold SQL unexecutable: {counts['SOURCE_GOLD_UNEXECUTABLE']}")
    print(f"Retrieval miss: {counts['RETRIEVAL_MISS']}")
    print(f"SQL execution error after coverage: {counts['SQL_EXECUTION_ERROR']}")
    print(f"SQL generation/JOIN error after coverage: {counts['SQL_GENERATION_OR_JOIN_ERROR']}")
    print(f"Detailed diagnosis: {arguments.output}")


if __name__ == "__main__":
    main()
