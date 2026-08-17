"""Convert allowed BIRD-style records into chat-format SFT JSONL data.

Important: this converter is generic.  Only use it with a training source.
The Mini-Dev example created in the lesson is deliberately labelled as a demo
and must never be supplied to LoRA training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:  # Supports both `python app/file.py` and `python -m app.file`.
    from .baseline_sql_agent import get_schema
except ImportError:
    from baseline_sql_agent import get_schema


SYSTEM_PROMPT = (
    "You are a SQLite data analyst. Return exactly one read-only SQL query "
    "for the user question. Use only the supplied schema. Return SQL only: "
    "no Markdown and no explanation."
)


def make_user_prompt(schema: str, question: str, evidence: str) -> str:
    """Make the exact input that the model should learn to answer."""
    return f"""Database schema:
{schema}

Question:
{question}

Business hint:
{evidence or 'None'}"""


def make_training_record(item: dict[str, Any], schema: str) -> dict[str, Any]:
    """Convert one raw BIRD item to Qwen-compatible chat supervision."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": make_user_prompt(
                    schema=schema,
                    question=item["question"],
                    evidence=item.get("evidence", ""),
                ),
            },
            {"role": "assistant", "content": item["SQL"].strip()},
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert BIRD records to SFT JSONL.")
    parser.add_argument("--dataset", type=Path, required=True, help="BIRD-style JSON dataset")
    parser.add_argument("--db-dir", type=Path, required=True, help="Directory containing *.sqlite")
    parser.add_argument("--indices", type=int, nargs="+", required=True, help="Records to convert")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    parser.add_argument(
        "--purpose",
        choices=("demo", "train", "validation"),
        required=True,
        help="Why this file is being prepared; Mini-Dev must use demo only.",
    )
    arguments = parser.parse_args()

    if "mini_dev" in arguments.dataset.name.lower() and arguments.purpose != "demo":
        raise SystemExit("Safety stop: BIRD Mini-Dev is evaluation-only; use --purpose demo.")

    raw_items = json.loads(arguments.dataset.read_text(encoding="utf-8"))
    output_records: list[dict[str, Any]] = []
    for index in arguments.indices:
        item = raw_items[index]
        db_path = arguments.db_dir / f"{item['db_id']}.sqlite"
        if not db_path.is_file():
            raise SystemExit(f"Database missing for index {index}: {db_path}")
        output_records.append(make_training_record(item, get_schema(db_path)))

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", encoding="utf-8") as output_file:
        for record in output_records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Wrote {len(output_records)} {arguments.purpose} record(s) to {arguments.output}")
    if arguments.purpose == "demo":
        print("This is a format demonstration only. Do not use it for LoRA training.")


if __name__ == "__main__":
    main()
