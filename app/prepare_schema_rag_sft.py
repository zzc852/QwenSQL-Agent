"""Prepare retrieval-aware SFT data from an existing BIRD Train SFT split.

The first LoRA adapter was trained with each database's complete schema, then
was later asked to infer from a compact Schema-RAG context.  This utility
keeps the exact same BIRD Train-derived questions and SQL answers, replacing
only that schema context with the Hybrid RAG context used at inference time.

It is deliberately for *training data only*.  Mini-Dev must never be supplied
to this program or to LoRA training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

try:  # Supports both `python app/file.py` and `python -m app.file`.
    from .evaluate_bird_execution import index_bird_records, parse_user_prompt
    from .hybrid_schema_retriever import get_hybrid_schema_context
    from .prepare_sft_data import make_training_record
    from .semantic_schema_retriever import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbedder
except ImportError:
    from evaluate_bird_execution import index_bird_records, parse_user_prompt
    from hybrid_schema_retriever import get_hybrid_schema_context
    from prepare_sft_data import make_training_record
    from semantic_schema_retriever import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbedder


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"Input SFT JSONL does not exist: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"Input SFT JSONL is empty: {path}")
    if not all(isinstance(row, dict) for row in rows):
        raise SystemExit("Every JSONL row must be an object.")
    return rows


def user_content(record: dict[str, Any]) -> str:
    messages = record.get("messages")
    if not isinstance(messages, list):
        raise ValueError("SFT row has no messages list.")
    matches = [
        item.get("content")
        for item in messages
        if isinstance(item, dict) and item.get("role") == "user" and isinstance(item.get("content"), str)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one user message, found {len(matches)}.")
    return matches[0]


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a BIRD Train-only, Hybrid Schema-RAG-aligned SFT JSONL."
    )
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--bird-train", type=Path, required=True, help="Official BIRD Train train.json.")
    parser.add_argument("--databases-root", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--max-tables", type=int, default=6)
    parser.add_argument("--adaptive-max-tables", action="store_true")
    parser.add_argument("--glossary", type=Path, default=None)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--modelscope-cache", type=Path, default=None)
    parser.add_argument("--keyword-weight", type=float, default=0.65)
    parser.add_argument("--semantic-weight", type=float, default=0.35)
    arguments = parser.parse_args()

    if "mini_dev" in str(arguments.input_jsonl).lower().replace("-", "_"):
        raise SystemExit("Safety stop: Mini-Dev is reserved for final evaluation, never RAG-aligned LoRA training.")
    if arguments.max_tables < 1:
        raise SystemExit("--max-tables must be at least 1.")
    if not arguments.bird_train.is_file():
        raise SystemExit(f"Official BIRD Train JSON does not exist: {arguments.bird_train}")
    if not arguments.databases_root.is_dir():
        raise SystemExit(f"BIRD database directory does not exist: {arguments.databases_root}")

    source_rows = load_jsonl(arguments.input_jsonl)
    bird_records = json.loads(arguments.bird_train.read_text(encoding="utf-8"))
    if not isinstance(bird_records, list):
        raise SystemExit("--bird-train must be a JSON array.")
    bird_index = index_bird_records(bird_records)
    embedder = SentenceTransformerEmbedder(
        arguments.embedding_model,
        arguments.modelscope_cache,
        arguments.embedding_device,
    )

    prepared_rows: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    for position, original in enumerate(source_rows, start=1):
        question, evidence = parse_user_prompt(user_content(original))
        matches = bird_index.get((question, evidence), [])
        if len(matches) != 1:
            raise SystemExit(
                f"Row {position}: expected one official BIRD Train source record, found {len(matches)}. "
                "Stop rather than risking a mismatched SQL target."
            )
        source = matches[0]
        db_id = str(source["db_id"])
        db_path = arguments.databases_root / db_id / f"{db_id}.sqlite"
        if not db_path.is_file():
            raise SystemExit(f"Row {position}: SQLite database does not exist: {db_path}")

        schema, selected_tables = get_hybrid_schema_context(
            db_path=db_path,
            question=question,
            evidence=evidence,
            embedder=embedder,
            max_tables=arguments.max_tables,
            keyword_weight=arguments.keyword_weight,
            semantic_weight=arguments.semantic_weight,
            glossary_path=arguments.glossary,
            context_format="compact_joins",
            adaptive_max_tables=arguments.adaptive_max_tables,
        )
        prepared_rows.append(make_training_record(source, schema))
        cases.append(
            {
                "position": position,
                "db_id": db_id,
                "question": question,
                "selected_table_names": selected_tables,
                "selected_table_count": len(selected_tables),
            }
        )
        print(f"[{position}/{len(source_rows)}] {db_id}: " + " -> ".join(selected_tables))

    write_jsonl(prepared_rows, arguments.output_jsonl)
    manifest = {
        "purpose": "BIRD Train-only retrieval-aware LoRA SFT. Mini-Dev is excluded and reserved for final evaluation.",
        "input_jsonl": str(arguments.input_jsonl),
        "input_sha256": fingerprint(arguments.input_jsonl),
        "bird_train": str(arguments.bird_train),
        "databases_root": str(arguments.databases_root),
        "output_jsonl": str(arguments.output_jsonl),
        "records": len(prepared_rows),
        "retrieval": {
            "mode": "hybrid",
            "context_format": "compact_joins",
            "max_tables": arguments.max_tables,
            "adaptive_max_tables": arguments.adaptive_max_tables,
            "keyword_weight": arguments.keyword_weight,
            "semantic_weight": arguments.semantic_weight,
            "embedding_model": arguments.embedding_model,
            "embedding_device": arguments.embedding_device,
            "glossary": str(arguments.glossary) if arguments.glossary else None,
        },
        "cases": cases,
    }
    arguments.manifest.parent.mkdir(parents=True, exist_ok=True)
    arguments.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nPrepared {len(prepared_rows)} retrieval-aware SFT records.")
    print(f"Output JSONL: {arguments.output_jsonl}")
    print(f"Manifest: {arguments.manifest}")


if __name__ == "__main__":
    main()
