"""Compare two DataPilot execution-evaluation reports.

Use this after evaluating a base model and a LoRA adapter on exactly the same
held-out JSONL file.  It reports net accuracy change plus the questions that
improved or regressed, without requiring a notebook or ad-hoc terminal code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_report(path: Path) -> dict[str, Any]:
    """Load and minimally validate one report made by evaluate_bird_execution."""
    if not path.is_file():
        raise SystemExit(f"Execution report does not exist: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("cases"), list):
        raise SystemExit(f"Not a DataPilot execution report: {path}")
    return report


def status(case: dict[str, Any]) -> str:
    """Treat absent/malformed status values as a failed prediction."""
    value = case.get("status")
    return value if isinstance(value, str) else "ERROR"


def print_case(title: str, before: dict[str, Any], after: dict[str, Any]) -> None:
    """Print only enough detail for a human to begin examining a change."""
    print(f"\n[{title}] 第 {after.get('position', '?')} 题")
    print("数据库：", after.get("db_id", before.get("db_id", "-")))
    print("问题：", after.get("question", before.get("question", "-")))
    print("基线：", status(before))
    print("LoRA：", status(after))
    print("标准 SQL：", after.get("gold_sql", before.get("gold_sql", "-")))
    print("LoRA SQL：", after.get("predicted_sql", "-"))
    if status(after) == "ERROR":
        print("LoRA 错误：", after.get("error", "-"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare base-model and LoRA execution reports on the same validation split."
    )
    parser.add_argument("--base", type=Path, required=True, help="Base-model execution JSON report")
    parser.add_argument("--lora", type=Path, required=True, help="LoRA execution JSON report")
    parser.add_argument(
        "--show-limit",
        type=int,
        default=5,
        help="Maximum improved and regressed examples to print (default: 5)",
    )
    arguments = parser.parse_args()
    if arguments.show_limit < 0:
        raise SystemExit("--show-limit must be non-negative.")

    base = load_report(arguments.base)
    lora = load_report(arguments.lora)
    base_cases = base["cases"]
    lora_cases = lora["cases"]
    if len(base_cases) != len(lora_cases):
        raise SystemExit(
            "Reports contain different numbers of cases "
            f"({len(base_cases)} vs {len(lora_cases)}); do not compare them."
        )

    improved: list[tuple[dict[str, Any], dict[str, Any]]] = []
    regressed: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for before, after in zip(base_cases, lora_cases):
        if not isinstance(before, dict) or not isinstance(after, dict):
            raise SystemExit("Each report case must be a JSON object.")
        if status(before) != "CORRECT" and status(after) == "CORRECT":
            improved.append((before, after))
        elif status(before) == "CORRECT" and status(after) != "CORRECT":
            regressed.append((before, after))

    total = len(base_cases)
    base_correct = sum(status(case) == "CORRECT" for case in base_cases)
    lora_correct = sum(status(case) == "CORRECT" for case in lora_cases)
    delta = lora_correct - base_correct
    print("=== DataPilot LoRA 对比 ===")
    print(f"样本数：{total}")
    print(f"原始 Qwen：{base_correct}/{total} = {base_correct / total:.1%}" if total else "原始 Qwen：0/0")
    print(f"Qwen + LoRA：{lora_correct}/{total} = {lora_correct / total:.1%}" if total else "Qwen + LoRA：0/0")
    print(f"净变化：{delta:+d} 题")
    print(f"LoRA 新答对：{len(improved)} 题")
    print(f"LoRA 退步：{len(regressed)} 题")

    for before, after in improved[: arguments.show_limit]:
        print_case("改进", before, after)
    for before, after in regressed[: arguments.show_limit]:
        print_case("退步", before, after)


if __name__ == "__main__":
    main()
