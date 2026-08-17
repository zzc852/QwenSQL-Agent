"""Run the complete DataPilot Text-to-SQL Agent with a local LoRA adapter.

The command is deliberately an orchestration layer rather than another
training script.  It turns one user question into a compact, auditable flow:

    retrieve tables -> Qwen + LoRA generates SQL -> SQLite executes safely
        -> (optional) one error-guided repair -> JSON report

It invokes ``swift infer`` as a subprocess because the adapter is loaded by
ms-swift on the GPU.  All intermediate prompts and predictions are retained
in the chosen output directory, so an experiment can be inspected later.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:  # Supports both `python app/file.py` and `python -m app.file`.
    from .baseline_sql_agent import MAX_RETURNED_ROWS, extract_sql, get_schema, run_read_only_sql
    from .hybrid_schema_retriever import get_hybrid_schema_context
    from .prepare_sft_data import SYSTEM_PROMPT, make_user_prompt
    from .schema_retriever import get_relevant_schema
    from .semantic_schema_retriever import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbedder
except ImportError:
    from baseline_sql_agent import MAX_RETURNED_ROWS, extract_sql, get_schema, run_read_only_sql
    from hybrid_schema_retriever import get_hybrid_schema_context
    from prepare_sft_data import SYSTEM_PROMPT, make_user_prompt
    from schema_retriever import get_relevant_schema
    from semantic_schema_retriever import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbedder


def write_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Write exactly one ms-swift-compatible chat record."""
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")


def create_inference_record(system_prompt: str, user_prompt: str) -> dict[str, Any]:
    """Keep requests in the same messages format used in LoRA training."""
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            # swift infer strips the supervised answer before generation.  An
            # empty assistant turn preserves the exact SFT data structure.
            {"role": "assistant", "content": ""},
        ]
    }


def run_swift_infer(
    *,
    adapter: Path,
    request_path: Path,
    prediction_path: Path,
    max_new_tokens: int,
    modelscope_cache: Path | None,
) -> str:
    """Generate one SQL answer with a local adapter and return its response."""
    swift_path = shutil.which("swift")
    if swift_path is None:
        raise RuntimeError("The `swift` command is unavailable. Start this command inside the DSW environment.")

    command = [
        swift_path,
        "infer",
        "--adapters",
        str(adapter),
        "--val_dataset",
        str(request_path),
        "--stream",
        "false",
        "--temperature",
        "0",
        "--max_new_tokens",
        str(max_new_tokens),
        "--result_path",
        str(prediction_path),
    ]
    environment = os.environ.copy()
    if modelscope_cache is not None:
        environment["MODELSCOPE_CACHE"] = str(modelscope_cache)
    print("Running local Qwen + LoRA inference...", flush=True)
    subprocess.run(command, check=True, env=environment)

    rows = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one swift prediction, received {len(rows)} rows: {prediction_path}")
    response = rows[0].get("response")
    if not isinstance(response, str) or not response.strip():
        raise RuntimeError("swift infer returned an empty response.")
    return extract_sql(response)


def json_safe_rows(rows: list[tuple[Any, ...]]) -> list[list[Any]]:
    """Convert SQLite tuples to values that can be stored in a report JSON."""
    return [list(row) for row in rows]


def attempt_query(db_path: Path, sql: str) -> dict[str, Any]:
    """Execute generated SQL with the existing read-only guard and capture errors."""
    attempt: dict[str, Any] = {"sql": extract_sql(sql)}
    try:
        columns, rows = run_read_only_sql(db_path, attempt["sql"])
    except (ValueError, sqlite3.Error, RuntimeError) as error:
        attempt.update({"status": "ERROR", "error": str(error)})
    else:
        attempt.update(
            {
                "status": "SUCCESS",
                "columns": columns,
                "returned_rows": len(rows),
                "rows_preview": json_safe_rows(rows[:5]),
                "display_limit": MAX_RETURNED_ROWS,
            }
        )
    return attempt


def repair_prompt(*, schema: str, question: str, evidence: str, failed_sql: str, error_message: str) -> str:
    """Ask for one repair only after SQLite has supplied a concrete error."""
    return f"""Database schema:
{schema}

Original question:
{question}

Business hint:
{evidence or 'None'}

Failed SQL:
{failed_sql}

SQLite execution error:
{error_message}

Return one corrected read-only SQLite SQL query. Return SQL only, without Markdown or explanation."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DataPilot's retrieval + LoRA + SQLite Text-to-SQL Agent.")
    parser.add_argument("--adapter", type=Path, required=True, help="LoRA checkpoint directory, e.g. checkpoint-110")
    parser.add_argument("--db", type=Path, required=True, help="SQLite database to query")
    parser.add_argument("--question", required=True, help="Natural-language user question")
    parser.add_argument("--evidence", default="", help="Optional business rule / BIRD evidence")
    parser.add_argument(
        "--max-schema-tables",
        type=int,
        default=4,
        help="Retrieve this many candidate tables (0 sends the full schema; default: 4)",
    )
    parser.add_argument(
        "--schema-retrieval",
        choices=("full", "keyword", "hybrid"),
        default="keyword",
        help="Schema context mode: full schema, prior keyword retriever, or Hybrid Schema RAG.",
    )
    parser.add_argument(
        "--schema-glossary",
        type=Path,
        default=None,
        help="Optional JSON business glossary used only by Hybrid Schema RAG.",
    )
    parser.add_argument(
        "--hybrid-context-format",
        choices=("cards", "compact", "compact_joins"),
        default="cards",
        help="Hybrid prompt form: cards adds roles/JOIN hints; compact keeps LoRA format; compact_joins adds only concise JOIN hints.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="Embedding model used only by Hybrid Schema RAG.",
    )
    parser.add_argument(
        "--embedding-device",
        default="cpu",
        help="Embedding device for Hybrid Schema RAG (default: cpu, keeping GPU free for Qwen).",
    )
    parser.add_argument("--keyword-weight", type=float, default=0.65, help="Hybrid Schema RAG keyword weight.")
    parser.add_argument("--semantic-weight", type=float, default=0.35, help="Hybrid Schema RAG semantic weight.")
    parser.add_argument("--max-repairs", choices=(0, 1), type=int, default=1, help="Retry once after SQL error")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for request JSONL, prediction JSONL and final agent report",
    )
    parser.add_argument(
        "--modelscope-cache",
        type=Path,
        default=None,
        help="Optional existing ModelScope cache directory in DSW",
    )
    arguments = parser.parse_args()

    if not arguments.adapter.is_dir():
        raise SystemExit(f"LoRA adapter directory does not exist: {arguments.adapter}")
    if not arguments.db.is_file():
        raise SystemExit(f"SQLite database does not exist: {arguments.db}")
    if arguments.max_schema_tables < 0:
        raise SystemExit("--max-schema-tables cannot be negative.")
    if arguments.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be positive.")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = arguments.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    # ``--max-schema-tables 0`` keeps the original public behaviour: it always
    # sends the full schema, so earlier LoRA runs remain reproducible.
    if arguments.max_schema_tables == 0 or arguments.schema_retrieval == "full":
        schema = get_schema(arguments.db)
        selected_table_names = [line.split("(", 1)[0] for line in schema.splitlines() if line.strip()]
        retrieval_mode = "full"
    elif arguments.schema_retrieval == "keyword":
        schema = get_relevant_schema(
            db_path=arguments.db,
            question=arguments.question,
            evidence=arguments.evidence,
            max_tables=arguments.max_schema_tables,
        )
        selected_table_names = [line.split("(", 1)[0] for line in schema.splitlines() if line.strip()]
        retrieval_mode = "keyword"
    else:
        embedder = SentenceTransformerEmbedder(
            arguments.embedding_model,
            arguments.modelscope_cache,
            arguments.embedding_device,
        )
        schema, selected_table_names = get_hybrid_schema_context(
            db_path=arguments.db,
            question=arguments.question,
            evidence=arguments.evidence,
            embedder=embedder,
            max_tables=arguments.max_schema_tables,
            keyword_weight=arguments.keyword_weight,
            semantic_weight=arguments.semantic_weight,
            glossary_path=arguments.schema_glossary,
            context_format=arguments.hybrid_context_format,
        )
        retrieval_mode = "hybrid"
    selected_table_count = len(selected_table_names)
    initial_request_path = run_dir / "initial-request.jsonl"
    initial_prediction_path = run_dir / "initial-prediction.jsonl"
    write_jsonl(
        initial_request_path,
        create_inference_record(SYSTEM_PROMPT, make_user_prompt(schema, arguments.question, arguments.evidence)),
    )

    attempts: list[dict[str, Any]] = []
    try:
        initial_sql = run_swift_infer(
            adapter=arguments.adapter,
            request_path=initial_request_path,
            prediction_path=initial_prediction_path,
            max_new_tokens=arguments.max_new_tokens,
            modelscope_cache=arguments.modelscope_cache,
        )
        initial_attempt = attempt_query(arguments.db, initial_sql)
        initial_attempt["kind"] = "initial"
        attempts.append(initial_attempt)

        if initial_attempt["status"] == "SUCCESS" or not arguments.max_repairs:
            final_attempt = initial_attempt
        else:
            repair_request_path = run_dir / "repair-request.jsonl"
            repair_prediction_path = run_dir / "repair-prediction.jsonl"
            write_jsonl(
                repair_request_path,
                create_inference_record(
                    "You repair SQLite queries. Return exactly one read-only SQL query. Return SQL only.",
                    repair_prompt(
                        schema=schema,
                        question=arguments.question,
                        evidence=arguments.evidence,
                        failed_sql=initial_attempt["sql"],
                        error_message=initial_attempt["error"],
                    ),
                ),
            )
            repaired_sql = run_swift_infer(
                adapter=arguments.adapter,
                request_path=repair_request_path,
                prediction_path=repair_prediction_path,
                max_new_tokens=arguments.max_new_tokens,
                modelscope_cache=arguments.modelscope_cache,
            )
            final_attempt = attempt_query(arguments.db, repaired_sql)
            final_attempt["kind"] = "repair"
            attempts.append(final_attempt)
    except (RuntimeError, subprocess.CalledProcessError) as error:
        final_attempt = {"kind": "orchestration", "status": "ERROR", "error": str(error)}
        attempts.append(final_attempt)

    report = {
        "agent": "DataPilot retrieval + LoRA + SQLite execution",
        "run_id": run_id,
        "adapter": str(arguments.adapter),
        "database": str(arguments.db),
        "question": arguments.question,
        "evidence": arguments.evidence,
        "schema_retrieval": retrieval_mode,
        "max_schema_tables": arguments.max_schema_tables,
        "selected_table_count": selected_table_count,
        "selected_table_names": selected_table_names,
        "hybrid_context_format": arguments.hybrid_context_format if retrieval_mode == "hybrid" else None,
        "selected_schema": schema,
        "attempts": attempts,
        "final_status": final_attempt["status"],
    }
    report_path = run_dir / "agent-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== DataPilot Agent result ===")
    print(f"Retrieved tables: {selected_table_count}")
    print(f"Final status: {final_attempt['status']}")
    if final_attempt["status"] == "SUCCESS":
        print("Generated SQL:")
        print(final_attempt["sql"])
        print("Query result preview:")
        print(final_attempt["rows_preview"])
        print(f"Returned rows: {final_attempt['returned_rows']}")
    else:
        print(f"Error: {final_attempt['error']}")
    print(f"Full report: {report_path}")
    if final_attempt["status"] != "SUCCESS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
