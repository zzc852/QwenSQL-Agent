"""Explain a fixed-split Text-to-SQL Schema-RAG ablation result.

This compares two execution reports produced by ``evaluate_bird_execution``
on exactly the same BIRD Train-derived validation rows.  The first condition
is normally Qwen + LoRA with the original full schema; the second condition is
the *same* Qwen + LoRA adapter with a retrieved Schema RAG context.

The aim is not merely to print an accuracy delta.  For every changed outcome
we retain the question, SQL outcomes and retrieved table set, so an engineer
can distinguish likely retrieval loss from SQL-generation loss before tuning
Top-K, weights or prompt format.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:  # Supports both `python app/file.py` and `python -m app.file`.
    from .baseline_sql_agent import extract_sql
    from .evaluate_bird_execution import index_bird_records, parse_user_prompt
except ImportError:
    from baseline_sql_agent import extract_sql
    from evaluate_bird_execution import index_bird_records, parse_user_prompt


def load_json(path: Path, *, expected_key: str) -> dict[str, Any]:
    """Load one report/manifest and fail clearly on a wrong input file."""
    if not path.is_file():
        raise SystemExit(f"File does not exist: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"Not valid JSON: {path}: {error}") from error
    if not isinstance(value, dict) or not isinstance(value.get(expected_key), list):
        raise SystemExit(f"Expected a JSON object containing a {expected_key!r} list: {path}")
    return value


def status(case: dict[str, Any]) -> str:
    value = case.get("status")
    return value if isinstance(value, str) else "ERROR"


def report_identity(case: dict[str, Any]) -> tuple[str, str, str]:
    """Use prompt identity rather than row order or SQL formatting.

    Gold SQL in evaluator reports is an *execution-normalised display value*;
    it may have its trailing semicolon removed.  It must never be used as an
    exact identity key.  BIRD's source identity is database plus the original
    question and evidence, which were already verified as unique while
    preparing the fixed validation set.
    """
    return (
        str(case.get("db_id") or ""),
        str(case.get("question") or ""),
        str(case.get("evidence") or ""),
    )


def user_message(prediction: dict[str, Any]) -> str:
    """Recover the saved source prompt from one ms-swift prediction row."""
    messages = prediction.get("messages")
    if not isinstance(messages, list):
        raise ValueError("prediction does not contain a messages list")
    contents = [
        item.get("content")
        for item in messages
        if isinstance(item, dict) and item.get("role") == "user" and isinstance(item.get("content"), str)
    ]
    if len(contents) != 1:
        raise ValueError(f"expected exactly one user message, found {len(contents)}")
    return contents[0]


def load_predictions(path: Path, label: str) -> list[dict[str, Any]]:
    """Read a saved ms-swift prediction JSONL without trusting report order alone."""
    if not path.is_file():
        raise SystemExit(f"{label} prediction JSONL does not exist: {path}")
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except json.JSONDecodeError as error:
        raise SystemExit(f"{label} prediction JSONL is invalid: {path}: {error}") from error
    if not all(isinstance(row, dict) for row in rows):
        raise SystemExit(f"{label} prediction JSONL must contain JSON objects: {path}")
    return rows


def hydrate_identities(
    report: dict[str, Any],
    *,
    label: str,
    bird_index: dict[tuple[str, str], list[dict[str, Any]]],
    predictions_override: Path | None,
) -> list[dict[str, Any]]:
    """Fill identity for legacy ERROR rows from their original prediction prompt.

    An execution evaluator cannot set ``db_id`` or ``gold_sql`` when prompt
    lookup itself fails, so older reports may have blank identity fields on an
    ERROR case.  The report still stores its predictions path.  Re-reading
    that immutable prediction JSONL and looking up the official BIRD record
    restores identity *without changing the model outcome*.  This makes error
    rows safe to include in an ablation rather than silently dropping them.
    """
    raw_cases = report["cases"]
    prediction_path = predictions_override or Path(str(report.get("predictions") or ""))
    if not str(prediction_path):
        raise SystemExit(f"{label} report has no predictions path; supply the explicit predictions argument.")
    predictions = load_predictions(prediction_path, label)
    if len(predictions) != len(raw_cases):
        raise SystemExit(
            f"{label} has {len(raw_cases)} evaluation cases but {len(predictions)} saved predictions; cannot align safely."
        )

    hydrated: list[dict[str, Any]] = []
    for position, (case, prediction) in enumerate(zip(raw_cases, predictions), start=1):
        if not isinstance(case, dict):
            raise SystemExit(f"{label} position {position}: report case must be a JSON object.")
        try:
            question, evidence = parse_user_prompt(user_message(prediction))
        except ValueError as error:
            raise SystemExit(f"{label} position {position}: cannot recover saved prompt: {error}") from error
        matches = bird_index.get((question, evidence), [])
        if len(matches) != 1:
            raise SystemExit(
                f"{label} position {position}: expected one BIRD source record after prompt recovery, found {len(matches)}."
            )
        source = matches[0]
        expected_db_id = str(source["db_id"])
        # Older evaluator reports do not include ``evidence`` and may render
        # gold SQL through ``extract_sql``.  Check only fields that retain
        # stable source meaning, then rehydrate all fields from the immutable
        # prediction prompt and official BIRD record.
        observed_db_id = str(case.get("db_id") or "")
        observed_question = str(case.get("question") or "")
        if (observed_db_id and observed_db_id != expected_db_id) or (
            observed_question and observed_question != question
        ):
            raise SystemExit(
                f"{label} position {position}: report identity conflicts with its saved prediction prompt. Stop for review."
            )
        enriched = dict(case)
        enriched.update(
            {
                "db_id": expected_db_id,
                "question": question,
                "evidence": evidence,
                # Normalise only for consistent reporting.  The score/status
                # remains exactly the status saved in the original report.
                "gold_sql": extract_sql(str(source["SQL"])),
            }
        )
        hydrated.append(enriched)
    return hydrated


def build_identity_index(cases: list[Any], label: str) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Index report cases by source-question identity, not output row order.

    ``swift infer`` outputs normally preserve input order, but an older saved
    evaluation may have been generated from the same validation subset in a
    different order.  Row position is presentation metadata, not experiment
    identity.  We still reject blank or duplicate identities so reordering can
    never hide a genuinely different validation set.
    """
    indexed: dict[tuple[str, str, str], dict[str, Any]] = {}
    for position, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            raise SystemExit(f"{label} position {position}: report case must be a JSON object.")
        identity = report_identity(case)
        if not all(identity):
            raise SystemExit(f"{label} position {position}: missing database, question, or gold SQL identity.")
        if identity in indexed:
            raise SystemExit(f"{label} contains a duplicate source-question identity at position {position}.")
        indexed[identity] = case
    return indexed


def compact_sql(case: dict[str, Any], field: str) -> str:
    value = str(case.get(field) or "-").replace("\n", " ").strip()
    return value if len(value) <= 360 else value[:357] + "..."


def print_change(
    title: str,
    before: dict[str, Any],
    after: dict[str, Any],
    retrieval: dict[str, Any] | None,
) -> None:
    """Print a concrete, reviewable changed question."""
    print(f"\n=== {title} | 第 {after.get('position', '?')} 题 ===")
    print("数据库：", after.get("db_id", "-"))
    print("问题：", after.get("question", "-"))
    print("完整 Schema + LoRA：", status(before))
    print("Hybrid Schema RAG + LoRA：", status(after))
    if retrieval is not None:
        selected = retrieval.get("selected_table_names", [])
        print("Hybrid 检索表：", " -> ".join(map(str, selected)) or "-")
    print("标准 SQL：", compact_sql(after, "gold_sql"))
    print("Hybrid SQL：", compact_sql(after, "predicted_sql"))
    if status(after) == "ERROR":
        print("Hybrid 执行错误：", after.get("error", "-"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare full-schema and Hybrid Schema RAG execution reports on the same BIRD validation subset."
    )
    parser.add_argument("--full-report", type=Path, required=True)
    parser.add_argument("--hybrid-report", type=Path, required=True)
    parser.add_argument("--hybrid-manifest", type=Path, required=True)
    parser.add_argument("--bird-train", type=Path, required=True, help="Official BIRD Train train.json used for source identity.")
    parser.add_argument("--full-predictions", type=Path, default=None, help="Optional override for prediction JSONL recorded by full report.")
    parser.add_argument("--hybrid-predictions", type=Path, default=None, help="Optional override for prediction JSONL recorded by Hybrid report.")
    parser.add_argument("--show-limit", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True, help="Detailed JSON ablation report.")
    arguments = parser.parse_args()
    if arguments.show_limit < 0:
        raise SystemExit("--show-limit must be non-negative.")

    full = load_json(arguments.full_report, expected_key="cases")
    hybrid = load_json(arguments.hybrid_report, expected_key="cases")
    manifest = load_json(arguments.hybrid_manifest, expected_key="cases")
    if not arguments.bird_train.is_file():
        raise SystemExit(f"Official BIRD Train JSON does not exist: {arguments.bird_train}")
    raw_bird = json.loads(arguments.bird_train.read_text(encoding="utf-8"))
    if not isinstance(raw_bird, list):
        raise SystemExit("--bird-train must contain a JSON array.")
    bird_index = index_bird_records(raw_bird)
    full_cases = hydrate_identities(
        full,
        label="Full-schema report",
        bird_index=bird_index,
        predictions_override=arguments.full_predictions,
    )
    hybrid_cases = hydrate_identities(
        hybrid,
        label="Hybrid report",
        bird_index=bird_index,
        predictions_override=arguments.hybrid_predictions,
    )
    manifest_cases = manifest["cases"]

    if len(full_cases) != len(hybrid_cases):
        raise SystemExit(
            f"Cannot compare different report sizes: full={len(full_cases)}, hybrid={len(hybrid_cases)}."
        )
    if len(hybrid_cases) != len(manifest_cases):
        raise SystemExit(
            f"Hybrid report and retrieval manifest have different sizes: {len(hybrid_cases)} vs {len(manifest_cases)}."
        )

    retrieval_by_position = {
        int(item.get("position")): item
        for item in manifest_cases
        if isinstance(item, dict) and isinstance(item.get("position"), int)
    }

    full_by_identity = build_identity_index(full_cases, "Full-schema report")
    hybrid_by_identity = build_identity_index(hybrid_cases, "Hybrid report")
    if full_by_identity.keys() != hybrid_by_identity.keys():
        only_full = full_by_identity.keys() - hybrid_by_identity.keys()
        only_hybrid = hybrid_by_identity.keys() - full_by_identity.keys()
        raise SystemExit(
            "Reports contain different source questions after identity alignment; "
            f"only_full={len(only_full)}, only_hybrid={len(only_hybrid)}. "
            "Do not compare different validation sets."
        )

    improved: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    unchanged: list[dict[str, Any]] = []
    # Iterate in Hybrid order because that position is the one associated with
    # the RAG manifest and selected table list.  The full-schema outcome is
    # joined by identity, so different report ordering is harmless.
    for position, after in enumerate(hybrid_cases, start=1):
        assert isinstance(after, dict)
        before = full_by_identity[report_identity(after)]
        retrieval = retrieval_by_position.get(position)
        record = {
            "position": position,
            "full": before,
            "hybrid": after,
            "retrieval": retrieval,
            "full_report_position": before.get("position"),
            "hybrid_report_position": after.get("position"),
        }
        if status(before) != "CORRECT" and status(after) == "CORRECT":
            improved.append(record)
        elif status(before) == "CORRECT" and status(after) != "CORRECT":
            regressed.append(record)
        else:
            unchanged.append(record)

    full_correct = sum(status(case) == "CORRECT" for case in full_cases)
    hybrid_correct = sum(status(case) == "CORRECT" for case in hybrid_cases)
    total = len(full_cases)
    summary = {
        "metric": "strict ordered execution accuracy",
        "purpose": "Schema RAG ablation; the adapter and questions are fixed, only schema context changes.",
        "total": total,
        "full_schema_correct": full_correct,
        "full_schema_accuracy": full_correct / total if total else 0.0,
        "hybrid_schema_rag_correct": hybrid_correct,
        "hybrid_schema_rag_accuracy": hybrid_correct / total if total else 0.0,
        "net_change": hybrid_correct - full_correct,
        "improved_count": len(improved),
        "regressed_count": len(regressed),
        "unchanged_count": len(unchanged),
        "improved": improved,
        "regressed": regressed,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== DataPilot Schema RAG 消融分析 ===")
    print(f"固定样本：{total}")
    print(f"完整 Schema + LoRA：{full_correct}/{total} = {summary['full_schema_accuracy']:.1%}" if total else "完整 Schema + LoRA：0/0")
    print(
        f"Hybrid Schema RAG + LoRA：{hybrid_correct}/{total} = {summary['hybrid_schema_rag_accuracy']:.1%}"
        if total
        else "Hybrid Schema RAG + LoRA：0/0"
    )
    print(f"净变化：{summary['net_change']:+d} 题")
    print(f"Hybrid 新答对：{len(improved)} 题")
    print(f"Hybrid 退步：{len(regressed)} 题")
    print(f"结果未变：{len(unchanged)} 题")

    for item in improved[: arguments.show_limit]:
        print_change("Hybrid 改进", item["full"], item["hybrid"], item["retrieval"])
    for item in regressed[: arguments.show_limit]:
        print_change("Hybrid 退步", item["full"], item["hybrid"], item["retrieval"])
    print(f"\n详细分析已保存：{arguments.output}")


if __name__ == "__main__":
    main()
