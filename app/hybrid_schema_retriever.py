"""Explainable hybrid Schema RAG for the DataPilot Text-to-SQL Agent.

The retriever deliberately combines three signals instead of treating vector
search as magic:

1. exact keyword overlap, useful for identifiers such as ``game_id``;
2. dense semantic similarity, useful for phrases such as ``release devices``;
3. a naming-derived graph path, useful for retaining bridge tables needed by a
   multi-table JOIN.

This module is a preview/inspection tool.  It does not alter the existing
Agent until its retrieval behaviour has been tested on the held-out subset.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

try:  # Supports both `python app/file.py` and `python -m app.file`.
    from .schema_retriever import (
        infer_candidate_relations,
        load_database_glossary,
        read_schema,
        render_schema,
        render_compact_schema_with_join_hints,
        render_schema_cards,
        table_score,
        text_tokens,
    )
    from .semantic_schema_retriever import (
        DEFAULT_EMBEDDING_MODEL,
        Embedder,
        SentenceTransformerEmbedder,
        build_schema_cards,
        rank_semantic_cards,
    )
except ImportError:
    from schema_retriever import infer_candidate_relations, load_database_glossary, read_schema, render_schema, render_compact_schema_with_join_hints, render_schema_cards, table_score, text_tokens
    from semantic_schema_retriever import (
        DEFAULT_EMBEDDING_MODEL,
        Embedder,
        SentenceTransformerEmbedder,
        build_schema_cards,
        rank_semantic_cards,
    )


@dataclass(frozen=True)
class HybridMatch:
    """All transparent signals used to rank one table."""

    table_name: str
    keyword_score: int
    keyword_component: float
    semantic_score: float
    semantic_component: float
    total_score: float


def adaptive_table_budget(
    question: str,
    evidence: str,
    max_tables: int,
    *,
    minimum_tables: int = 4,
) -> int:
    """Choose a transparent 4-to-K Schema RAG context budget.

    Text-to-SQL questions that aggregate or compare business entities commonly
    require one more table than a simple lookup.  This estimate is available
    at real inference time because it uses only the user question and optional
    evidence, never a gold SQL query.  It is deliberately modest: a RAG v3
    run with ``max_tables=6`` can select four, five, or six tables.
    """
    if max_tables < 1:
        raise ValueError("max_tables must be at least 1")
    baseline = min(minimum_tables, max_tables)
    text = f"{question} {evidence}".lower()
    aggregation_cues = (
        "how many", "number of", "count", "sum", "average", "total", "each", "every", "group", " per ",
    )
    relationship_cues = (
        "between", "compare", "across", "both", "difference", "including", "along with", "released on",
    )
    complexity = int(any(cue in text for cue in aggregation_cues)) + int(
        any(cue in text for cue in relationship_cues)
    )
    return min(max_tables, baseline + complexity)


def min_max_normalise(values: dict[str, float]) -> dict[str, float]:
    """Map a set of scores into [0, 1], while handling equal scores safely."""
    if not values:
        return {}
    low, high = min(values.values()), max(values.values())
    if high == low:
        return {name: 1.0 for name in values}
    return {name: (value - low) / (high - low) for name, value in values.items()}


def is_bridge_node(schema: dict[str, list[tuple[str, str]]], table_name: str) -> bool:
    """Identify a likely relation table from its multiple ``*_id`` columns.

    Bridge tables are valuable, but they should normally be inserted *between*
    two business entities.  Treating them as a question's destination was what
    previously let ``region_sales`` displace the requested ``platform`` table.
    """
    foreign_key_like_columns = [
        column_name
        for column_name, _ in schema[table_name]
        if column_name.lower().endswith("_id") and column_name.lower() not in {"id", f"{table_name}_id"}
    ]
    return "_" in table_name and len(foreign_key_like_columns) >= 2


def glossary_keyword_score(description: str, query_tokens: set[str]) -> int:
    """Reward exact business synonyms in a human-maintained table glossary."""
    return len(text_tokens(description) & query_tokens) * 3


def rank_hybrid_tables(
    db_path: Path,
    question: str,
    evidence: str,
    embedder: Embedder,
    *,
    keyword_weight: float = 0.65,
    semantic_weight: float = 0.35,
    table_descriptions: dict[str, str] | None = None,
) -> list[HybridMatch]:
    """Rank tables using normalised keyword and dense semantic scores."""
    if keyword_weight < 0 or semantic_weight < 0 or keyword_weight + semantic_weight <= 0:
        raise ValueError("weights must be non-negative and have a positive sum")

    schema = read_schema(db_path)
    query_tokens = text_tokens(f"{question} {evidence}")
    keyword_raw = {
        table_name: (
            table_score(table_name, columns, query_tokens)
            + glossary_keyword_score((table_descriptions or {}).get(table_name, ""), query_tokens)
        )
        for table_name, columns in schema.items()
    }
    keyword_max = max(keyword_raw.values(), default=0)
    keyword_normalised = {
        table_name: (score / keyword_max if keyword_max else 0.0)
        for table_name, score in keyword_raw.items()
    }

    semantic_matches = rank_semantic_cards(question, build_schema_cards(db_path, table_descriptions), embedder)
    semantic_raw = {match.table_name: match.score for match in semantic_matches}
    semantic_normalised = min_max_normalise(semantic_raw)

    denominator = keyword_weight + semantic_weight
    matches = [
        HybridMatch(
            table_name=table_name,
            keyword_score=keyword_raw[table_name],
            keyword_component=keyword_normalised[table_name],
            semantic_score=semantic_raw[table_name],
            semantic_component=semantic_normalised[table_name],
            total_score=(
                keyword_weight * keyword_normalised[table_name]
                + semantic_weight * semantic_normalised[table_name]
            )
            / denominator,
        )
        for table_name in schema
    ]
    return sorted(matches, key=lambda match: (-match.total_score, match.table_name))


def shortest_relation_path(
    schema: dict[str, list[tuple[str, str]]],
    start: str,
    target: str,
) -> list[str] | None:
    """Find an undirected shortest table path from naming-derived FK hints."""
    if start == target:
        return [start]
    graph: dict[str, set[str]] = {table_name: set() for table_name in schema}
    for relation in infer_candidate_relations(schema, list(schema)):
        graph[relation.source_table].add(relation.target_table)
        graph[relation.target_table].add(relation.source_table)

    queue: deque[list[str]] = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        current = path[-1]
        for neighbour in sorted(graph[current]):
            if neighbour in visited:
                continue
            candidate_path = [*path, neighbour]
            if neighbour == target:
                return candidate_path
            visited.add(neighbour)
            queue.append(candidate_path)
    return None


def select_hybrid_tables(
    schema: dict[str, list[tuple[str, str]]],
    matches: Sequence[HybridMatch],
    max_tables: int,
) -> list[str]:
    """Keep top candidates, preferring a complete short JOIN path when possible."""
    if max_tables < 1:
        raise ValueError("max_tables must be at least 1")
    if not matches:
        return []

    entity_matches = [match for match in matches if not is_bridge_node(schema, match.table_name)]
    if not entity_matches:
        return [matches[0].table_name]

    # Start from the entity with the clearest lexical evidence.  Then attach
    # every high-ranked entity whose *complete* naming-derived JOIN path fits
    # in the current budget.  This is a greedy relation-path closure: unlike
    # the earlier Top-4 heuristic, it can retain a third business endpoint for
    # a six-table question instead of merely appending an unrelated table.
    first = max(
        entity_matches,
        key=lambda match: (match.keyword_score, match.total_score, match.table_name),
    )
    selected = [first.table_name]
    for match in entity_matches:
        if match.table_name in selected:
            continue
        target = match.table_name
        # Find the shortest feasible route from any already selected node;
        # this permits a tree-like closure for multi-entity questions.
        candidate_paths = [
            path
            for source in selected
            if (path := shortest_relation_path(schema, source, target)) is not None
        ]
        if not candidate_paths:
            continue
        path = min(candidate_paths, key=lambda item: (len(item), item))
        added = [table_name for table_name in path if table_name not in selected]
        if len(selected) + len(added) <= max_tables:
            selected.extend(added)

    for match in matches:
        if len(selected) >= max_tables:
            break
        if match.table_name not in selected:
            selected.append(match.table_name)
    return selected


def get_hybrid_schema_context(
    db_path: Path,
    question: str,
    evidence: str,
    embedder: Embedder,
    *,
    max_tables: int = 4,
    keyword_weight: float = 0.65,
    semantic_weight: float = 0.35,
    glossary_path: Path | None = None,
    context_format: str = "cards",
    adaptive_max_tables: bool = False,
) -> tuple[str, list[str]]:
    """Return Hybrid Schema RAG context plus selected table names.

    ``cards`` includes roles and candidate JOIN hints.  ``compact`` returns
    the original ``table(column, ...)`` format used when the current LoRA
    adapter was trained. ``compact_joins`` preserves that compact form and
    appends only naming-derived candidate JOIN lines.

    The explicit table-name return value is important for Agent reports: it
    avoids inferring table names from arbitrary card lines.
    """
    if context_format not in {"cards", "compact", "compact_joins"}:
        raise ValueError("context_format must be 'cards', 'compact', or 'compact_joins'")
    descriptions = load_database_glossary(glossary_path, db_path.stem)
    matches = rank_hybrid_tables(
        db_path,
        question,
        evidence,
        embedder,
        keyword_weight=keyword_weight,
        semantic_weight=semantic_weight,
        table_descriptions=descriptions,
    )
    schema = read_schema(db_path)
    table_budget = adaptive_table_budget(question, evidence, max_tables) if adaptive_max_tables else max_tables
    selected = select_hybrid_tables(schema, matches, table_budget)
    if context_format == "compact":
        return render_schema(schema, selected), selected
    if context_format == "compact_joins":
        return render_compact_schema_with_join_hints(schema, selected), selected
    return render_schema_cards(schema, selected, descriptions), selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview explainable hybrid Schema RAG over a SQLite database.")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--evidence", default="")
    parser.add_argument("--max-tables", type=int, default=4)
    parser.add_argument("--keyword-weight", type=float, default=0.65)
    parser.add_argument("--semantic-weight", type=float, default=0.35)
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--modelscope-cache", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--glossary", type=Path, default=None, help="Optional JSON table glossary keyed by database name")
    parser.add_argument(
        "--context-format",
        choices=("cards", "compact", "compact_joins"),
        default="cards",
        help="cards shows roles/JOIN hints; compact preserves LoRA format; compact_joins adds only concise JOIN hints.",
    )
    arguments = parser.parse_args()

    if not arguments.db.is_file():
        raise SystemExit(f"SQLite database does not exist: {arguments.db}")
    if arguments.max_tables < 1:
        raise SystemExit("--max-tables must be at least 1")

    embedder = SentenceTransformerEmbedder(arguments.model, arguments.modelscope_cache, arguments.device)
    descriptions = load_database_glossary(arguments.glossary, arguments.db.stem)
    matches = rank_hybrid_tables(
        arguments.db,
        arguments.question,
        arguments.evidence,
        embedder,
        keyword_weight=arguments.keyword_weight,
        semantic_weight=arguments.semantic_weight,
        table_descriptions=descriptions,
    )
    schema = read_schema(arguments.db)
    selected = select_hybrid_tables(schema, matches, arguments.max_tables)

    print(f"Hybrid Schema RAG for: {arguments.question}")
    print(
        "Weights: "
        f"keyword={arguments.keyword_weight:.2f}, semantic={arguments.semantic_weight:.2f}\n"
    )
    print("Rank | table | keyword(raw/norm) | semantic(raw/norm) | hybrid | selected")
    for rank, match in enumerate(matches, start=1):
        marker = "*" if match.table_name in selected else ""
        print(
            f"{rank:>4} | {match.table_name} | "
            f"{match.keyword_score:>2}/{match.keyword_component:.2f} | "
            f"{match.semantic_score:.4f}/{match.semantic_component:.2f} | "
            f"{match.total_score:.4f} | {marker}"
        )

    print("\nSelected tables (including any join path): " + " -> ".join(selected))
    if arguments.context_format == "compact":
        print("\n" + render_schema(schema, selected))
    elif arguments.context_format == "compact_joins":
        print("\n" + render_compact_schema_with_join_hints(schema, selected))
    else:
        print("\n" + render_schema_cards(schema, selected, descriptions))


if __name__ == "__main__":
    main()
