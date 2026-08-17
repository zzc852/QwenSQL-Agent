"""Write one auditable Base-Qwen versus Qwen+LoRA held-out summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"Execution report does not exist: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("cases"), list):
        raise SystemExit(f"Not a DataPilot execution report: {path}")
    return value


def status(case: dict[str, Any]) -> str:
    value = case.get("status")
    return value if isinstance(value, str) else "ERROR"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise a paired BIRD Train held-out base/LoRA experiment.")
    parser.add_argument("--base-report", type=Path, required=True)
    parser.add_argument("--lora-report", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    base = load_report(arguments.base_report)
    lora = load_report(arguments.lora_report)
    if not arguments.split_manifest.is_file():
        raise SystemExit(f"Split manifest does not exist: {arguments.split_manifest}")
    manifest = json.loads(arguments.split_manifest.read_text(encoding="utf-8"))

    base_cases = base["cases"]
    lora_cases = lora["cases"]
    if len(base_cases) != len(lora_cases):
        raise SystemExit("Base and LoRA reports contain different sample counts; no paired comparison is allowed.")
    expected_ids = manifest.get("test_record_ids")
    base_ids = [case.get("record_id") for case in base_cases]
    lora_ids = [case.get("record_id") for case in lora_cases]
    if not isinstance(expected_ids, list) or base_ids != expected_ids or lora_ids != expected_ids:
        raise SystemExit("Report identity mismatch: Base, LoRA, and the fixed held-out manifest must match exactly.")

    base_correct = sum(status(case) == "CORRECT" for case in base_cases)
    lora_correct = sum(status(case) == "CORRECT" for case in lora_cases)
    improved = [
        after["record_id"]
        for before, after in zip(base_cases, lora_cases)
        if status(before) != "CORRECT" and status(after) == "CORRECT"
    ]
    regressed = [
        after["record_id"]
        for before, after in zip(base_cases, lora_cases)
        if status(before) == "CORRECT" and status(after) != "CORRECT"
    ]
    total = len(base_cases)
    summary = {
        "metric": "strict ordered execution accuracy",
        "scope": manifest.get("scope_note"),
        "seed": manifest.get("seed"),
        "test_count": total,
        "split_test_sha256": manifest.get("split_sha256", {}).get("test"),
        "base": {"correct": base_correct, "accuracy": base_correct / total if total else 0.0},
        "lora": {"correct": lora_correct, "accuracy": lora_correct / total if total else 0.0},
        "net_change_questions": lora_correct - base_correct,
        "net_change_percentage_points": ((lora_correct - base_correct) / total * 100) if total else 0.0,
        "lora_improved_question_count": len(improved),
        "lora_regressed_question_count": len(regressed),
        "base_report": str(arguments.base_report),
        "lora_report": str(arguments.lora_report),
        "split_manifest": str(arguments.split_manifest),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== DataPilot 大规模固定留出实验 ===")
    print(f"固定留出测试题：{total}")
    print(f"原始 Qwen：{base_correct}/{total} = {summary['base']['accuracy']:.1%}" if total else "原始 Qwen：0/0")
    print(f"Qwen + LoRA：{lora_correct}/{total} = {summary['lora']['accuracy']:.1%}" if total else "Qwen + LoRA：0/0")
    print(f"净变化：{summary['net_change_questions']:+d} 题 ({summary['net_change_percentage_points']:+.1f} 个百分点)")
    print(f"LoRA 新答对：{len(improved)}；LoRA 退步：{len(regressed)}")
    print(f"总结 JSON：{arguments.output}")


if __name__ == "__main__":
    main()
