"""Create a controlled Schema-RAG validation set from an existing BIRD split.

The LoRA experiment already has a deterministic, BIRD-Train-derived
``valid.jsonl``.  This tool deliberately keeps the *same questions, hints and
gold SQL* but replaces only the schema context given to the model.  That makes
the subsequent execution-accuracy comparison an ablation rather than a new
experiment with different data.

It supports three prompt conditions:

``full``
    The original complete SQLite schema.  This is the baseline prompt.
``keyword``
    The existing explainable keyword Top-K table selection.
``hybrid``
    Keyword plus dense semantic retrieval, rendered as Schema RAG cards with
    candidate JOIN hints.

This program does not train, infer, or execute SQL.  It only prepares an
ms-swift-compatible validation JSONL and an inspectable manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

try:  # Supports both `python app/file.py` and `python -m app.file`.
    from .baseline_sql_agent import get_schema
    from .evaluate_bird_execution import index_bird_records, parse_user_prompt
    from .hybrid_schema_retriever import get_hybrid_schema_context
    from .prepare_sft_data import make_training_record
    from .schema_retriever import get_relevant_schema
    from .semantic_schema_retriever import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbedder
except ImportError:
    from baseline_sql_agent import get_schema
    from evaluate_bird_execution import index_bird_records, parse_user_prompt
    from hybrid_schema_retriever import get_hybrid_schema_context
    from prepare_sft_data import make_training_record
    from schema_retriever import get_relevant_schema
    from semantic_schema_retriever import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbedder


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read and validate an existing ms-swift chat dataset."""
    if not path.is_file():
        raise SystemExit(f"Input validation JSONL does not exist: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"Input validation JSONL is empty: {path}")
    if not all(isinstance(row, dict) for row in rows):
        raise SystemExit("Every JSONL row must be an object.")
    return rows


def user_content(record: dict[str, Any]) -> str:
    """Return the single user message from this project's SFT record."""
    messages = record.get("messages")
    if not isinstance(messages, list):
        raise ValueError("Validation row has no messages list.")
    matches = [
        item.get("content")
        for item in messages
        if isinstance(item, dict) and item.get("role") == "user" and isinstance(item.get("content"), str)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one user message, found {len(matches)}.")
    return matches[0]


def table_names_from_compact_schema(schema: str) -> list[str]:
    """Recover names from the legacy ``table(column, ...)`` prompt format."""
    names: list[str] = []
    for line in schema.splitlines():
        name = line.split("(", 1)[0].strip()
        if name:
            names.append(name)
    return names


def fingerprint(path: Path) -> str:
    """Record the exact source validation file used by this ablation."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a same-question BIRD validation set with full, keyword, or Hybrid Schema RAG context."
    )
    parser.add_argument("--input-validation-jsonl", type=Path, required=True)
    parser.add_argument("--bird-train", type=Path, required=True, help="Official BIRD Train train.json.")
    parser.add_argument("--databases-root", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mode", choices=("full", "keyword", "hybrid"), required=True)
    parser.add_argument(
        "--hybrid-context-format",
        choices=("cards", "compact", "compact_joins"),
        default="cards",
        help="For --mode hybrid: cards adds roles/JOIN hints; compact preserves LoRA format; compact_joins adds only concise JOIN hints.",
    )
    parser.add_argument("--max-tables", type=int, default=4)
    parser.add_argument(
        "--adaptive-max-tables",
        action="store_true",
        help="For hybrid mode, choose 4 to --max-tables tables using transparent question-complexity cues.",
    )
    parser.add_argument("--glossary", type=Path, default=None)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--modelscope-cache", type=Path, default=None)
    parser.add_argument("--keyword-weight", type=float, default=0.65)
    parser.add_argument("--semantic-weight", type=float, default=0.35)
    arguments = parser.parse_args()

    if arguments.max_tables < 1:
        raise SystemExit("--max-tables must be at least 1.")
    if not arguments.bird_train.is_file():
        raise SystemExit(f"Official BIRD Train JSON does not exist: {arguments.bird_train}")
    if not arguments.databases_root.is_dir():
        raise SystemExit(f"BIRD database directory does not exist: {arguments.databases_root}")

    original_rows = load_jsonl(arguments.input_validation_jsonl)
    bird_records = json.loads(arguments.bird_train.read_text(encoding="utf-8"))
    if not isinstance(bird_records, list):
        raise SystemExit("--bird-train must be a JSON array.")
    bird_index = index_bird_records(bird_records)

    # Loading BGE once is important: it makes 51-question preparation a real
    # batch experiment rather than 51 expensive process restarts.  CPU keeps
    # the A10 completely free for the later Qwen + LoRA inference.
    embedder = None
    if arguments.mode == "hybrid":
        embedder = SentenceTransformerEmbedder(
            arguments.embedding_model,
            arguments.modelscope_cache,
            arguments.embedding_device,
        )

    prepared_rows: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    for position, original in enumerate(original_rows, start=1):
        question, evidence = parse_user_prompt(user_content(original))
        source_matches = bird_index.get((question, evidence), [])
        if len(source_matches) != 1:
            raise SystemExit(
                f"Row {position}: expected one official BIRD Train source record, found {len(source_matches)}. "
                "Stop rather than silently changing the evaluation set."
            )
        source = source_matches[0]
        db_id = str(source["db_id"])
        db_path = arguments.databases_root / db_id / f"{db_id}.sqlite"
        if not db_path.is_file():
            raise SystemExit(f"Row {position}: SQLite database does not exist: {db_path}")

        if arguments.mode == "full":
            schema = get_schema(db_path)
            selected_tables = table_names_from_compact_schema(schema)
        elif arguments.mode == "keyword":
            schema = get_relevant_schema(db_path, question, evidence, arguments.max_tables)
            selected_tables = table_names_from_compact_schema(schema)
        else:
            assert embedder is not None
            schema, selected_tables = get_hybrid_schema_context(
                db_path=db_path,
                question=question,
                evidence=evidence,
                embedder=embedder,
                max_tables=arguments.max_tables,
                keyword_weight=arguments.keyword_weight,
                semantic_weight=arguments.semantic_weight,
                glossary_path=arguments.glossary,
                context_format=arguments.hybrid_context_format,
                adaptive_max_tables=arguments.adaptive_max_tables,
            )

        # Re-render from the official source, never from a generated response.
        # Therefore only the schema context changes across experiment modes.
        prepared_rows.append(make_training_record(source, schema))
        cases.append(
            {
                "position": position,
                "db_id": db_id,
                "question": question,
                "evidence": evidence,
                "selected_table_names": selected_tables,
                "selected_table_count": len(selected_tables),
                "adaptive_max_tables": arguments.adaptive_max_tables if arguments.mode == "hybrid" else False,
            }
        )
        print(f"[{position}/{len(original_rows)}] {db_id}: " + " -> ".join(selected_tables))

    write_jsonl(prepared_rows, arguments.output_jsonl)
    manifest = {
        "purpose": "Controlled Schema RAG ablation on a fixed BIRD Train-derived validation subset; not Mini-Dev.",
        "mode": arguments.mode,
        "input_validation_jsonl": str(arguments.input_validation_jsonl),
        "input_validation_sha256": fingerprint(arguments.input_validation_jsonl),
        "bird_train": str(arguments.bird_train),
        "databases_root": str(arguments.databases_root),
        "output_jsonl": str(arguments.output_jsonl),
        "records": len(prepared_rows),
        "max_tables": arguments.max_tables,
        "adaptive_max_tables": arguments.adaptive_max_tables if arguments.mode == "hybrid" else False,
        "keyword_weight": arguments.keyword_weight if arguments.mode == "hybrid" else None,
        "semantic_weight": arguments.semantic_weight if arguments.mode == "hybrid" else None,
        "hybrid_context_format": arguments.hybrid_context_format if arguments.mode == "hybrid" else None,
        "embedding_model": arguments.embedding_model if arguments.mode == "hybrid" else None,
        "embedding_device": arguments.embedding_device if arguments.mode == "hybrid" else None,
        "glossary": str(arguments.glossary) if arguments.glossary is not None else None,
        "cases": cases,
    }
    arguments.manifest.parent.mkdir(parents=True, exist_ok=True)
    arguments.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nPrepared {len(prepared_rows)} fixed validation requests in mode={arguments.mode}.")
    print(f"Prompt JSONL: {arguments.output_jsonl}")
    print(f"Inspection manifest: {arguments.manifest}")


if __name__ == "__main__":
    main()
