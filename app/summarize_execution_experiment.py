"""Print one concise, reproducible summary for two execution reports.

This intentionally compares aggregate execution accuracy only.  It is used at
the end of a controlled batch experiment where the orchestration script has
already regenerated both reports from the same fixed BIRD validation set using
the same evaluator.  Per-question root-cause analysis is a separate chapter,
not a reason to block the experiment result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"Execution report does not exist: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("cases"), list):
        raise SystemExit(f"Not a DataPilot execution report: {path}")
    return report


def correct_count(report: dict[str, Any]) -> int:
    return sum(isinstance(case, dict) and case.get("status") == "CORRECT" for case in report["cases"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise two same-split DataPilot execution reports.")
    parser.add_argument("--reference", type=Path, required=True, help="Full-schema LoRA execution report.")
    parser.add_argument("--candidate", type=Path, required=True, help="Schema RAG LoRA execution report.")
    parser.add_argument("--candidate-label", required=True)
    parser.add_argument("--title", default="DataPilot Text-to-SQL 实验结论")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    reference = load_report(arguments.reference)
    candidate = load_report(arguments.candidate)
    reference_total = len(reference["cases"])
    candidate_total = len(candidate["cases"])
    if reference_total != candidate_total:
        raise SystemExit(
            f"Cannot compare different sample counts: reference={reference_total}, candidate={candidate_total}."
        )
    reference_correct = correct_count(reference)
    candidate_correct = correct_count(candidate)
    total = reference_total
    summary = {
        "metric": "strict ordered execution accuracy",
        "reference_label": "Full schema + LoRA",
        "candidate_label": arguments.candidate_label,
        "total": total,
        "reference_correct": reference_correct,
        "reference_accuracy": reference_correct / total if total else 0.0,
        "candidate_correct": candidate_correct,
        "candidate_accuracy": candidate_correct / total if total else 0.0,
        "net_change_questions": candidate_correct - reference_correct,
        "net_change_percentage_points": (
            (candidate_correct - reference_correct) / total * 100 if total else 0.0
        ),
        "reference_report": str(arguments.reference),
        "candidate_report": str(arguments.candidate),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== {arguments.title} ===")
    print(f"固定验证题：{total}")
    print(f"完整 Schema + LoRA：{reference_correct}/{total} = {summary['reference_accuracy']:.1%}" if total else "完整 Schema + LoRA：0/0")
    print(
        f"{arguments.candidate_label}：{candidate_correct}/{total} = {summary['candidate_accuracy']:.1%}"
        if total
        else f"{arguments.candidate_label}：0/0"
    )
    print(f"净变化：{summary['net_change_questions']:+d} 题 ({summary['net_change_percentage_points']:+.1f} 个百分点)")
    print(f"总结 JSON：{arguments.output}")


if __name__ == "__main__":
    main()
