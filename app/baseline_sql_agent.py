"""Minimal baseline Text-to-SQL agent.

This script intentionally uses only the Python standard library so the first
learning version has no package-install step. It calls an un-fine-tuned Qwen
model through DashScope, then executes only a guarded read-only SQLite query.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:  # Supports both `python app/file.py` and `python -m app.file`.
    from .schema_retriever import get_relevant_schema
except ImportError:
    from schema_retriever import get_relevant_schema


DASHSCOPE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
MAX_RETURNED_ROWS = 20
MAX_SQLITE_STEPS = 1_000_000


def load_api_key(env_path: Path) -> str:
    """Read only the API-key value from an ignored local .env file."""
    if not env_path.exists():
        raise RuntimeError(f"Missing key file: {env_path}")

    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("DASHSCOPE_API_KEY="):
            api_key = line.split("=", 1)[1].strip()
            if api_key:
                return api_key
    raise RuntimeError("DASHSCOPE_API_KEY is missing in .env")


def get_schema(db_path: Path) -> str:
    """Turn the actual SQLite schema into text that an LLM can read."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        tables = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()

        descriptions: list[str] = []
        for (table_name,) in tables:
            columns = connection.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            column_text = ", ".join(f"{column[1]} ({column[2]})" for column in columns)
            descriptions.append(f"{table_name}({column_text})")
    return "\n".join(descriptions)


def extract_sql(model_content: str) -> str:
    """Accept a plain SQL response or a fenced SQL block, and nothing else."""
    content = model_content.strip()
    if content.startswith("```sql") and content.endswith("```"):
        content = content[len("```sql") : -len("```")].strip()
    elif content.startswith("```") and content.endswith("```"):
        content = content[len("```") : -len("```")].strip()
    return content


def ensure_read_only_sql(sql: str) -> str:
    """Reject multiple statements and all SQL except SELECT / WITH ... SELECT."""
    normalized = sql.strip().rstrip(";").strip()
    if not normalized:
        raise ValueError("The model returned empty SQL.")
    if ";" in normalized:
        raise ValueError("Only one SQL statement is allowed.")

    lower_sql = normalized.lower()
    if not (lower_sql.startswith("select") or lower_sql.startswith("with")):
        raise ValueError("Only read-only SELECT queries are allowed.")

    blocked_keywords = (
        "insert",
        "update",
        "delete",
        "drop",
        "alter",
        "create",
        "attach",
        "detach",
        "pragma",
        "vacuum",
    )
    if any(keyword in lower_sql for keyword in blocked_keywords):
        raise ValueError("The generated SQL contains a blocked keyword.")
    return normalized


def call_qwen(api_key: str, model: str, schema: str, question: str, evidence: str) -> str:
    """Ask the baseline Qwen model to produce SQL from schema and question."""
    user_prompt = f"""Database schema:
{schema}

Question:
{question}

Optional evidence:
{evidence or 'None'}
"""
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a SQLite data analyst. Return exactly one read-only "
                    "SQL query for the user question. Use only the supplied schema. "
                    "Return SQL only: no Markdown and no explanation."
                ),
            },
            {"role": "user", "content": user_prompt},
        ],
    }
    request = Request(
        DASHSCOPE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"DashScope returned HTTP {error.code}.") from error
    except URLError as error:
        raise RuntimeError(f"Cannot reach DashScope: {error.reason}") from error

    return extract_sql(result["choices"][0]["message"]["content"])


def repair_sql(
    api_key: str,
    model: str,
    schema: str,
    question: str,
    evidence: str,
    failed_sql: str,
    error_message: str,
) -> str:
    """Ask once for a corrected query after execution or safety validation fails."""
    user_prompt = f"""Database schema:
{schema}

Original question:
{question}

Business hint:
{evidence or 'None'}

Failed SQL:
{failed_sql}

Execution or safety error:
{error_message}

Return one corrected read-only SQLite SQL query. Return SQL only."""
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You repair SQLite queries. Return exactly one read-only SQL query. "
                    "Use only the supplied schema. Return SQL only: no Markdown and no explanation."
                ),
            },
            {"role": "user", "content": user_prompt},
        ],
    }
    request = Request(
        DASHSCOPE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"DashScope returned HTTP {error.code} during repair.") from error
    except URLError as error:
        raise RuntimeError(f"Cannot reach DashScope during repair: {error.reason}") from error
    return extract_sql(result["choices"][0]["message"]["content"])


def run_read_only_sql(db_path: Path, sql: str) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Execute a single guarded query in a read-only SQLite connection."""
    safe_sql = ensure_read_only_sql(sql)
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        connection.set_progress_handler(lambda: 1, MAX_SQLITE_STEPS)
        cursor = connection.execute(safe_sql)
        column_names = [description[0] for description in cursor.description or []]
        rows = cursor.fetchmany(MAX_RETURNED_ROWS)
    return column_names, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the baseline Text-to-SQL agent.")
    parser.add_argument("--db", type=Path, required=True, help="Path to a SQLite database file.")
    parser.add_argument("--question", required=True, help="Natural-language data question.")
    parser.add_argument("--evidence", default="", help="Optional BIRD evidence or business rule.")
    parser.add_argument("--model", default="qwen-plus", help="DashScope model ID.")
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="Local ignored API-key file.")
    parser.add_argument(
        "--max-schema-tables",
        type=int,
        default=0,
        help="Use keyword retrieval and send this many tables (0 sends the full schema).",
    )
    parser.add_argument(
        "--max-repairs",
        choices=(0, 1),
        type=int,
        default=1,
        help="Maximum SQL repair attempts after a failed first execution.",
    )
    arguments = parser.parse_args()

    if not arguments.db.is_file():
        raise SystemExit(f"Database not found: {arguments.db}")

    schema = (
        get_relevant_schema(
            db_path=arguments.db,
            question=arguments.question,
            evidence=arguments.evidence,
            max_tables=arguments.max_schema_tables,
        )
        if arguments.max_schema_tables
        else get_schema(arguments.db)
    )
    api_key = load_api_key(arguments.env_file)
    generated_sql = call_qwen(api_key, arguments.model, schema, arguments.question, arguments.evidence)
    repair_attempts = 0
    try:
        column_names, rows = run_read_only_sql(arguments.db, generated_sql)
    except (ValueError, sqlite3.Error) as first_error:
        if not arguments.max_repairs:
            raise SystemExit(f"Generated SQL could not run safely: {first_error}") from first_error
        repair_attempts = 1
        generated_sql = repair_sql(
            api_key=api_key,
            model=arguments.model,
            schema=schema,
            question=arguments.question,
            evidence=arguments.evidence,
            failed_sql=generated_sql,
            error_message=str(first_error),
        )
        try:
            column_names, rows = run_read_only_sql(arguments.db, generated_sql)
        except (ValueError, sqlite3.Error) as repair_error:
            raise SystemExit(
                f"SQL could not run safely after one repair attempt: {repair_error}"
            ) from repair_error

    print("=== Schema sent to the model ===")
    print(schema)
    print("\n=== Generated SQL ===")
    print(generated_sql)
    print("\n=== Query result ===")
    print("Columns:", column_names)
    for row in rows:
        print(row)
    print(f"Returned rows: {len(rows)} (display limit: {MAX_RETURNED_ROWS})")
    print(f"Repair attempts: {repair_attempts}")


if __name__ == "__main__":
    main()
