"""Dense semantic retrieval over SQLite schema cards.

This module is intentionally independent from ``schema_retriever.py``.  The
existing keyword retriever remains a control group; this module lets us inspect
semantic recall before combining the two into a hybrid Schema RAG retriever.

For a BIRD database there are normally only tens of table cards, so an
in-memory cosine search is simpler and more transparent than operating a
vector database.  It is still genuine dense-vector retrieval: a compact
embedding model maps the question and every table card into the same vector
space, then cosine similarity ranks the cards.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

try:  # Supports both `python app/file.py` and `python -m app.file`.
    from .schema_retriever import infer_candidate_relations, load_database_glossary, read_schema, table_role
except ImportError:
    from schema_retriever import infer_candidate_relations, load_database_glossary, read_schema, table_role


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """Small interface that makes the ranking logic testable without a model."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one L2-normalised dense vector per input text."""


@dataclass(frozen=True)
class SchemaCard:
    """A table description that can be embedded and shown to the LLM."""

    table_name: str
    text: str


@dataclass(frozen=True)
class SemanticMatch:
    """One table card ranked by cosine similarity to a user question."""

    table_name: str
    score: float
    card: str


def build_schema_cards(db_path: Path, table_descriptions: dict[str, str] | None = None) -> list[SchemaCard]:
    """Create one self-contained retrieval document per SQLite table."""
    schema = read_schema(db_path)
    table_names = sorted(schema)
    relations = infer_candidate_relations(schema, table_names)
    outgoing: dict[str, list[str]] = {name: [] for name in table_names}
    incoming: dict[str, list[str]] = {name: [] for name in table_names}
    for relation in relations:
        outgoing[relation.source_table].append(relation.render())
        incoming[relation.target_table].append(relation.render())

    cards: list[SchemaCard] = []
    for table_name in table_names:
        columns = schema[table_name]
        column_text = ", ".join(f"{name} ({column_type})" for name, column_type in columns)
        relation_lines = outgoing[table_name] + incoming[table_name]
        relation_text = "; ".join(relation_lines) if relation_lines else "No naming-based relation inferred."
        role = (table_descriptions or {}).get(table_name, table_role(table_name, columns))
        cards.append(
            SchemaCard(
                table_name=table_name,
                text=(
                    f"Table: {table_name}\n"
                    f"Columns: {column_text}\n"
                    f"Role: {role}\n"
                    f"Candidate relations: {relation_text}"
                ),
            )
        )
    return cards


def dot_product(left: Sequence[float], right: Sequence[float]) -> float:
    """Compute cosine similarity for already L2-normalised vectors."""
    if len(left) != len(right):
        raise ValueError(f"Embedding dimensions differ: {len(left)} versus {len(right)}")
    return sum(a * b for a, b in zip(left, right))


def rank_semantic_cards(question: str, cards: Sequence[SchemaCard], embedder: Embedder) -> list[SemanticMatch]:
    """Rank cards with dense cosine similarity, highest score first."""
    if not question.strip():
        raise ValueError("question cannot be blank")
    if not cards:
        return []

    vectors = embedder.encode([f"{QUERY_INSTRUCTION}{question}", *(card.text for card in cards)])
    if len(vectors) != len(cards) + 1:
        raise ValueError("Embedder returned an unexpected number of vectors")
    question_vector, card_vectors = vectors[0], vectors[1:]
    matches = [
        SemanticMatch(card.table_name, dot_product(question_vector, vector), card.text)
        for card, vector in zip(cards, card_vectors)
    ]
    return sorted(matches, key=lambda match: (-match.score, match.table_name))


class SentenceTransformerEmbedder:
    """Lazy local BGE wrapper, downloaded from ModelScope on first DSW use."""

    def __init__(self, model_id: str, modelscope_cache: Path | None, device: str | None) -> None:
        self.model_id = model_id
        self.modelscope_cache = modelscope_cache
        self.device = device
        self._model = None

    def _load(self):
        try:
            from modelscope import snapshot_download
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Semantic retrieval requires `modelscope` and `sentence-transformers`. "
                "Install them in DSW before running this command."
            ) from error

        if self.modelscope_cache is not None:
            os.environ["MODELSCOPE_CACHE"] = str(self.modelscope_cache)
        model_dir = snapshot_download(
            self.model_id,
            cache_dir=str(self.modelscope_cache) if self.modelscope_cache is not None else None,
        )
        self._model = SentenceTransformer(model_dir, device=self.device)
        return self._model

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._model or self._load()
        vectors = model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview dense semantic retrieval over SQLite schema cards.")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--modelscope-cache", type=Path, default=None)
    parser.add_argument("--device", default=None, help="Optional SentenceTransformer device, e.g. cpu or cuda")
    parser.add_argument("--glossary", type=Path, default=None, help="Optional JSON table glossary keyed by database name")
    arguments = parser.parse_args()

    if not arguments.db.is_file():
        raise SystemExit(f"SQLite database does not exist: {arguments.db}")
    if arguments.top_k < 1:
        raise SystemExit("--top-k must be at least 1")

    embedder = SentenceTransformerEmbedder(arguments.model, arguments.modelscope_cache, arguments.device)
    descriptions = load_database_glossary(arguments.glossary, arguments.db.stem)
    matches = rank_semantic_cards(arguments.question, build_schema_cards(arguments.db, descriptions), embedder)
    print(f"Semantic Schema RAG results for: {arguments.question}\n")
    for rank, match in enumerate(matches[: arguments.top_k], start=1):
        print(f"=== Rank {rank}: {match.table_name} | cosine={match.score:.4f} ===")
        print(match.card)
        print()


if __name__ == "__main__":
    main()
