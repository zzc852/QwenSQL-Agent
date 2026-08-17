"""A small, explainable schema retriever for the first Text-to-SQL Agent.

It intentionally starts with keyword matching instead of a vector database:
given a question and a business hint, it selects schema tables whose names or
column names are most relevant.  This makes the first Agent easy to inspect
and avoids sending unrelated tables to the LLM.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


STOP_WORDS = {
    "a", "an", "and", "are", "by", "for", "from", "how", "in", "is", "of",
    "on", "or", "please", "the", "to", "what", "which", "with",
}


@dataclass(frozen=True)
class CandidateRelation:
    """One explainable, name-derived candidate join relationship.

    BIRD SQLite files do not always declare every business foreign key.  This
    object is deliberately called *candidate*: it is a useful join hint for
    the LLM, not a claim that the resulting SQL has already been verified.
    """

    source_table: str
    source_column: str
    target_table: str
    target_column: str

    def render(self) -> str:
        return (
            f"{self.source_table}.{self.source_column} -> "
            f"{self.target_table}.{self.target_column}"
        )


def normalize_token(token: str) -> str:
    """Apply a tiny English singularisation rule for matching table names."""
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def text_tokens(text: str) -> set[str]:
    """Turn human text or snake_case identifiers into useful lookup words."""
    raw_tokens = re.findall(r"[a-zA-Z]+|\d+", text.lower())
    return {
        normalize_token(token)
        for token in raw_tokens
        if token not in STOP_WORDS and len(token) > 1
    }


def read_schema(db_path: Path) -> dict[str, list[tuple[str, str]]]:
    """Read table and column names from SQLite without changing the database."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        table_rows = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        schema: dict[str, list[tuple[str, str]]] = {}
        for (table_name,) in table_rows:
            columns = connection.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            schema[table_name] = [(column[1], column[2]) for column in columns]
    return schema


def table_score(table_name: str, columns: list[tuple[str, str]], query_tokens: set[str]) -> int:
    """Score one table by overlaps with the natural-language question."""
    name_matches = text_tokens(table_name) & query_tokens
    column_matches = set().union(*(text_tokens(name) for name, _ in columns)) & query_tokens
    return len(name_matches) * 5 + len(column_matches) * 2


def is_bridge_table(table_name: str, selected_names: list[str]) -> bool:
    """Recognise a bridge such as hero_power between superhero and superpower."""
    bridge_parts = text_tokens(table_name)
    connected_count = 0
    for selected_name in selected_names:
        selected_parts = text_tokens(selected_name)
        if any(
            part in selected_part or selected_part in part
            for part in bridge_parts
            for selected_part in selected_parts
        ):
            connected_count += 1
    return connected_count >= 2


def render_schema(schema: dict[str, list[tuple[str, str]]], table_names: list[str]) -> str:
    """Render selected tables in the same simple format as the baseline prompt."""
    lines: list[str] = []
    for table_name in table_names:
        column_text = ", ".join(f"{name} ({column_type})" for name, column_type in schema[table_name])
        lines.append(f"{table_name}({column_text})")
    return "\n".join(lines)


def table_role(table_name: str, columns: list[tuple[str, str]]) -> str:
    """Give a cautious human-readable role to a table for a schema card."""
    identifier_columns = [name for name, _ in columns if name.lower().endswith("_id")]
    if "_" in table_name and len(identifier_columns) >= 2:
        return "possible bridge table linking business entities"
    return "business entity table"


def identifier_target_candidates(column_name: str) -> set[str]:
    """Turn ``game_publisher_id`` into likely target table names.

    The function intentionally uses only table/column naming conventions, so
    its output stays inspectable and does not pretend to know undeclared FKs.
    """
    normalized = column_name.lower()
    if normalized == "id" or not normalized.endswith("_id"):
        return set()
    stem = normalized.removesuffix("_id")
    return {stem, normalize_token(stem), f"{stem}s"}


def preferred_identifier_column(table_name: str, columns: list[tuple[str, str]]) -> str | None:
    """Pick a likely identifier field on a candidate target table."""
    names = [name for name, _ in columns]
    expected = ["id", f"{table_name}_id", f"{normalize_token(table_name)}_id"]
    for candidate in expected:
        if candidate in names:
            return candidate
    return None


def infer_candidate_relations(
    schema: dict[str, list[tuple[str, str]]],
    table_names: list[str],
) -> list[CandidateRelation]:
    """Infer join hints among selected tables from conventional ``*_id`` names."""
    selected = set(table_names)
    relations: list[CandidateRelation] = []
    seen: set[tuple[str, str, str, str]] = set()

    for source_table in table_names:
        for source_column, _ in schema[source_table]:
            target_candidates = identifier_target_candidates(source_column)
            for target_table in table_names:
                if target_table == source_table or target_table not in selected:
                    continue
                if target_table.lower() not in target_candidates:
                    continue
                target_column = preferred_identifier_column(target_table, schema[target_table])
                if target_column is None:
                    continue
                key = (source_table, source_column, target_table, target_column)
                if key not in seen:
                    seen.add(key)
                    relations.append(CandidateRelation(*key))
                break

    return relations


def render_schema_cards(
    schema: dict[str, list[tuple[str, str]]],
    table_names: list[str],
    table_descriptions: Mapping[str, str] | None = None,
) -> str:
    """Render selected tables as an LLM-readable Schema RAG context.

    This is the first Schema RAG milestone: cards contain table purpose,
    concrete columns and candidate join clues.  Vector semantic recall will be
    added later; the current table selection remains keyword based.
    """
    blocks: list[str] = ["Relevant schema cards:"]
    for table_name in table_names:
        columns = schema[table_name]
        column_text = ", ".join(f"{name} ({column_type})" for name, column_type in columns)
        description = (table_descriptions or {}).get(table_name, table_role(table_name, columns))
        blocks.extend(
            [
                f"Table: {table_name}",
                f"Columns: {column_text}",
                f"Role: {description}",
                "",
            ]
        )

    relations = infer_candidate_relations(schema, table_names)
    blocks.append("Candidate join relations:")
    if relations:
        blocks.extend(f"- {relation.render()}" for relation in relations)
    else:
        blocks.append("- No naming-based relation was inferred; do not invent a join.")
    blocks.append("Use only the tables and columns listed above. Candidate relations are hints to verify in SQL.")
    return "\n".join(blocks)


def render_compact_schema_with_join_hints(
    schema: dict[str, list[tuple[str, str]]],
    table_names: list[str],
) -> str:
    """Keep the LoRA-trained compact schema form and append only JOIN clues.

    This format is intentionally much smaller than full Schema RAG cards.  It
    preserves the familiar ``table(column, ...)`` context that the adapter saw
    during training, then supplies only the candidate relationships needed to
    reduce invented join keys.  Relationships remain naming-derived *hints*,
    not declared database constraints.
    """
    compact_schema = render_schema(schema, table_names)
    relations = infer_candidate_relations(schema, table_names)
    if not relations:
        return compact_schema
    join_hints = "\n".join(f"- {relation.render()}" for relation in relations)
    return (
        f"{compact_schema}\n\n"
        "Candidate JOIN relations (hints; verify in SQL):\n"
        f"{join_hints}"
    )


def load_database_glossary(glossary_path: Path | None, database_name: str) -> dict[str, str]:
    """Load optional human-maintained table meanings for one database.

    A schema's raw identifiers cannot always express business synonyms, such as
    ``device`` meaning a game ``platform``.  Keeping these short descriptions
    in JSON makes the added domain knowledge inspectable and editable without
    hard-coding it into the retrieval algorithm.
    """
    if glossary_path is None:
        return {}
    try:
        raw = json.loads(glossary_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"Schema glossary does not exist: {glossary_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Schema glossary is not valid JSON: {glossary_path}") from error
    descriptions = raw.get(database_name, {})
    if not isinstance(descriptions, dict) or not all(
        isinstance(table_name, str) and isinstance(description, str)
        for table_name, description in descriptions.items()
    ):
        raise ValueError(f"Glossary entry for {database_name!r} must map table names to text descriptions.")
    return descriptions


def get_relevant_schema(
    db_path: Path,
    question: str,
    evidence: str = "",
    max_tables: int = 4,
) -> str:
    """Select a compact schema context for a question.

    Positively matching tables come first.  If two entity tables are selected,
    a likely bridge table is added before any remaining score-0 fallback table.
    """
    if max_tables < 1:
        raise ValueError("max_tables must be at least 1")

    schema = read_schema(db_path)
    query_tokens = text_tokens(f"{question} {evidence}")
    scored = sorted(
        (
            (table_score(table_name, columns, query_tokens), table_name)
            for table_name, columns in schema.items()
        ),
        key=lambda item: (-item[0], item[1]),
    )
    selected = [table_name for score, table_name in scored if score > 0][:max_tables]

    # Add an explicit relationship table when two selected concepts need a join.
    if len(selected) >= 2 and len(selected) < max_tables:
        for _, candidate_name in scored:
            if candidate_name not in selected and is_bridge_table(candidate_name, selected):
                selected.append(candidate_name)
                break

    # Keep a deterministic fallback for vague questions with no schema vocabulary.
    for _, table_name in scored:
        if len(selected) >= max_tables:
            break
        if table_name not in selected:
            selected.append(table_name)

    return render_schema(schema, selected)


def get_schema_rag_context(
    db_path: Path,
    question: str,
    evidence: str = "",
    max_tables: int = 4,
) -> str:
    """Return first-version Schema RAG cards after the existing keyword recall.

    Keeping this separate from :func:`get_relevant_schema` makes the current
    keyword-only Agent a valid control group for later ablation experiments.
    """
    if max_tables < 1:
        raise ValueError("max_tables must be at least 1")

    schema = read_schema(db_path)
    query_tokens = text_tokens(f"{question} {evidence}")
    scored = sorted(
        (
            (table_score(table_name, columns, query_tokens), table_name)
            for table_name, columns in schema.items()
        ),
        key=lambda item: (-item[0], item[1]),
    )
    selected = [table_name for score, table_name in scored if score > 0][:max_tables]

    if len(selected) >= 2 and len(selected) < max_tables:
        for _, candidate_name in scored:
            if candidate_name not in selected and is_bridge_table(candidate_name, selected):
                selected.append(candidate_name)
                break

    for _, table_name in scored:
        if len(selected) >= max_tables:
            break
        if table_name not in selected:
            selected.append(table_name)

    return render_schema_cards(schema, selected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview keyword-based schema retrieval.")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--evidence", default="")
    parser.add_argument("--max-tables", type=int, default=4)
    parser.add_argument(
        "--format",
        choices=("keyword", "cards"),
        default="keyword",
        help="keyword keeps the existing compact schema; cards previews Schema RAG context.",
    )
    arguments = parser.parse_args()

    renderer = get_schema_rag_context if arguments.format == "cards" else get_relevant_schema
    print(renderer(arguments.db, arguments.question, arguments.evidence, arguments.max_tables))


if __name__ == "__main__":
    main()
