"""Measure whether Hybrid Schema RAG retrieves tables required by BIRD gold SQL.

This is evaluation-only: gold SQL is used after retrieval to measure table
coverage, never shown to the Agent.  SQLite's read-only authorizer records
which real base tables a gold query reads while it is compiled, avoiding a
fragile regular-expression parser for nested SQL and CTEs.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from .baseline_sql_agent import ensure_read_only_sql, extract_sql
    from .evaluate_bird_execution import index_bird_records, parse_user_prompt
    from .hybrid_schema_retriever import get_hybrid_schema_context
    from .semantic_schema_retriever import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbedder
except ImportError:
    from baseline_sql_agent import ensure_read_only_sql, extract_sql
    from evaluate_bird_execution import index_bird_records, parse_user_prompt
    from hybrid_schema_retriever import get_hybrid_schema_context
    from semantic_schema_retriever import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbedder


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"Validation JSONL does not exist: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise SystemExit(f"Validation JSONL must contain non-empty JSON objects: {path}")
    return rows


def user_prompt(row: dict[str, Any]) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list):
        raise ValueError("row does not contain messages")
    contents = [
        item.get("content")
        for item in messages
        if isinstance(item, dict) and item.get("role") == "user" and isinstance(item.get("content"), str)
    ]
    if len(contents) != 1:
        raise ValueError(f"expected one user message, found {len(contents)}")
    return contents[0]


def gold_tables(db_path: Path, gold_sql: str) -> list[str]:
    """Ask SQLite which base tables it reads while compiling a safe SELECT."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        available = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
    reads: set[str] = set()

    def authorizer(action: int, argument_one: str | None, _two: str | None, _three: str | None, _four: str | None) -> int:
        if action == sqlite3.SQLITE_READ and argument_one in available:
            reads.add(str(argument_one))
        return sqlite3.SQLITE_OK

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        connection.set_authorizer(authorizer)
        connection.execute(f"EXPLAIN QUERY PLAN {ensure_read_only_sql(extract_sql(gold_sql))}").fetchall()
    if not reads:
        raise RuntimeError("SQLite authorizer found no base-table reads.")
    return sorted(reads)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hybrid Schema RAG table coverage on a fixed BIRD Train validation subset.")
    parser.add_argument("--input-validation-jsonl", type=Path, required=True)
    parser.add_argument("--bird-train", type=Path, required=True)
    parser.add_argument("--databases-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tables", type=int, default=6)
    parser.add_argument("--adaptive-max-tables", action="store_true")
    parser.add_argument("--glossary", type=Path, default=None)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--modelscope-cache", type=Path, default=None)
    parser.add_argument("--keyword-weight", type=float, default=0.65)
    parser.add_argument("--semantic-weight", type=float, default=0.35)
    arguments = parser.parse_args()
    if arguments.max_tables < 1:
        raise SystemExit("--max-tables must be at least 1")
    if not arguments.bird_train.is_file() or not arguments.databases_root.is_dir():
        raise SystemExit("BIRD Train records or database directory does not exist.")

    raw_bird = json.loads(arguments.bird_train.read_text(encoding="utf-8"))
    if not isinstance(raw_bird, list):
        raise SystemExit("--bird-train must contain a JSON array")
    bird_index = index_bird_records(raw_bird)
    embedder = SentenceTransformerEmbedder(arguments.embedding_model, arguments.modelscope_cache, arguments.embedding_device)

    rows = load_jsonl(arguments.input_validation_jsonl)
    cases: list[dict[str, Any]] = []
    misses: Counter[str] = Counter()
    recalls: list[float] = []
    selected_counts: list[int] = []
    for position, row in enumerate(rows, start=1):
        question, evidence = parse_user_prompt(user_prompt(row))
        matches = bird_index.get((question, evidence), [])
        if len(matches) != 1:
            raise SystemExit(f"Row {position}: expected one BIRD source record, found {len(matches)}")
        source = matches[0]
        db_id = str(source["db_id"])
        db_path = arguments.databases_root / db_id / f"{db_id}.sqlite"
        if not db_path.is_file():
            raise SystemExit(f"Row {position}: database does not exist: {db_path}")
        _context, selected = get_hybrid_schema_context(
            db_path, question, evidence, embedder,
            max_tables=arguments.max_tables,
            keyword_weight=arguments.keyword_weight,
            semantic_weight=arguments.semantic_weight,
            glossary_path=arguments.glossary,
            context_format="compact",
            adaptive_max_tables=arguments.adaptive_max_tables,
        )
        selected_counts.append(len(selected))
        try:
            required = gold_tables(db_path, str(source["SQL"]))
        except sqlite3.Error as error:
            # A few BIRD Train source queries are not executable against their
            # bundled SQLite file (for example, they reference a missing
            # source column).  That is a data/evaluator anomaly, not a RAG
            # miss.  Preserve it transparently, exclude it from the coverage
            # denominator, and let the rest of the fixed subset proceed.
            required = []
            missing = []
            recall = None
            coverage_status = "SOURCE_GOLD_UNEXECUTABLE"
            coverage_error = str(error)
        else:
            missing = sorted(set(required) - set(selected))
            recall = len(set(required) & set(selected)) / len(required)
            recalls.append(recall)
            misses.update(missing)
            coverage_status = "MEASURED"
            coverage_error = None
        cases.append(
            {
                "position": position,
                "db_id": db_id,
                "question": question,
                "evidence": evidence,
                "required_gold_tables": required,
                "selected_tables": selected,
                "missing_gold_tables": missing,
                "table_recall": recall,
                "coverage_status": coverage_status,
                "coverage_error": coverage_error,
                "fully_covered": not missing if coverage_status == "MEASURED" else None,
            }
        )
        suffix = f"missing={','.join(missing) or '-'}" if coverage_status == "MEASURED" else f"source-gold-unexecutable={coverage_error}"
        print(f"[{position}/{len(rows)}] {db_id} | {suffix}")

    total = len(cases)
    measured_cases = [case for case in cases if case["coverage_status"] == "MEASURED"]
    measured_total = len(measured_cases)
    fully_covered = sum(case["fully_covered"] for case in measured_cases)
    source_gold_unexecutable = total - measured_total
    report = {
        "purpose": "Diagnostic only: gold SQL measures retrieval coverage after the fact and is never passed to the Agent.",
        "retrieval": "hybrid keyword+dense+relation-path",
        "max_tables": arguments.max_tables,
        "adaptive_max_tables": arguments.adaptive_max_tables,
        "total": total,
        "coverage_measured_cases": measured_total,
        "source_gold_unexecutable_cases": source_gold_unexecutable,
        "fully_covered": fully_covered,
        "fully_covered_rate": fully_covered / measured_total if measured_total else 0.0,
        "mean_gold_table_recall": sum(recalls) / measured_total if measured_total else 0.0,
        "mean_selected_table_count": sum(selected_counts) / total if total else 0.0,
        "most_frequently_missed_tables": misses.most_common(12),
        "cases": cases,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== Schema RAG retrieval coverage ===")
    print(f"Coverage measured: {measured_total}/{total}; source-gold-unexecutable: {source_gold_unexecutable}")
    print(f"Fully covered: {fully_covered}/{measured_total} = {report['fully_covered_rate']:.1%}" if measured_total else "Fully covered: 0/0")
    print(f"Mean gold-table recall: {report['mean_gold_table_recall']:.1%}")
    print(f"Mean selected tables: {report['mean_selected_table_count']:.2f}")
    print(f"Coverage report: {arguments.output}")


if __name__ == "__main__":
    main()
