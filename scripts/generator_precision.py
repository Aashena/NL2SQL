"""
Compute per-generator oracle precision from detailed_traces.json.

For each question, re-executes every candidate's final_sql against the
database and compares to the gold result. Reports precision (% questions
where generator produced a correct answer) per generator_id.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.database import execute_sql
from src.evaluation.evaluator import compare_results

TRACES_PATH = ROOT / "results" / "smoke_test_66q" / "detailed_traces.json"
BIRD_DEV_DB_DIR = ROOT / "data" / "bird" / "dev" / "dev_databases"


def db_path(db_id: str) -> str:
    return str(BIRD_DEV_DB_DIR / db_id / f"{db_id}.sqlite")


def main() -> None:
    with open(TRACES_PATH) as f:
        traces = json.load(f)

    # generator_id -> {appeared, correct}
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"appeared": 0, "correct": 0})

    skipped = 0
    for trace in traces:
        q_id = trace["question_id"]
        db_id = trace["db_id"]
        truth_sql = trace.get("truth_sql", "")
        gold_ok = trace.get("gold_exec_success", False)

        if not gold_ok or not truth_sql:
            skipped += 1
            continue

        path = db_path(db_id)

        # Execute gold once
        gold_result = execute_sql(path, truth_sql)
        if not gold_result.success:
            skipped += 1
            continue

        candidates = trace.get("op8", {}).get("candidates", [])
        if not candidates:
            skipped += 1
            continue

        for cand in candidates:
            gen_id = cand["generator_id"]
            final_sql = cand.get("final_sql", "")
            exec_ok = cand.get("execution_success", False)

            stats[gen_id]["appeared"] += 1

            if not exec_ok or not final_sql:
                continue

            pred_result = execute_sql(path, final_sql)
            if not pred_result.success:
                continue

            if compare_results(pred_result.rows, gold_result.rows):
                stats[gen_id]["correct"] += 1

    total_questions = len(traces) - skipped
    print(f"\nPer-generator oracle precision  (n={total_questions} questions, {skipped} skipped)\n")
    print(f"{'Generator':<22}  {'Correct':>7}  {'Appeared':>8}  {'Precision':>9}  {'Coverage%':>9}")
    print("-" * 62)

    # Order: A1-A4, B1_s1, B1_s2, B2_s1, B2_s2, C1, C2, C3
    order = [
        "reasoning_A1", "reasoning_A2", "reasoning_A3", "reasoning_A4",
        "standard_B1_s1", "standard_B1_s2",
        "complex_B2_s1", "complex_B2_s2",
        "icl_C1", "icl_C2", "icl_C3",
    ]

    groups = {
        "reasoning_A1": "Generator A",
        "reasoning_A2": "Generator A",
        "reasoning_A3": "Generator A",
        "reasoning_A4": "Generator A",
        "standard_B1_s1": "Generator B1",
        "standard_B1_s2": "Generator B1",
        "complex_B2_s1": "Generator B2",
        "complex_B2_s2": "Generator B2",
        "icl_C1": "Generator C",
        "icl_C2": "Generator C",
        "icl_C3": "Generator C",
    }

    prev_group = None
    for gen_id in order:
        s = stats.get(gen_id, {"appeared": 0, "correct": 0})
        appeared = s["appeared"]
        correct = s["correct"]
        precision = correct / appeared if appeared else 0.0
        coverage = appeared / total_questions * 100 if total_questions else 0.0

        group = groups.get(gen_id, "")
        if group != prev_group:
            if prev_group is not None:
                print()
            print(f"  [{group}]")
            prev_group = group

        print(f"  {gen_id:<20}  {correct:>7}  {appeared:>8}  {precision:>8.1%}  {coverage:>8.1f}%")

    # Group-level rollup
    print("\n\nGroup-level rollup (oracle: ≥1 candidate correct)\n")
    print(f"{'Group':<14}  {'At-least-1 correct':>18}  {'Questions':>9}  {'Oracle%':>7}")
    print("-" * 52)

    group_ids = {
        "Generator A":  ["reasoning_A1", "reasoning_A2", "reasoning_A3", "reasoning_A4"],
        "Generator B1": ["standard_B1_s1", "standard_B1_s2"],
        "Generator B2": ["complex_B2_s1", "complex_B2_s2"],
        "Generator C":  ["icl_C1", "icl_C2", "icl_C3"],
    }

    # Need to redo per-question tracking for group oracle
    group_oracle: dict[str, dict[str, int]] = defaultdict(lambda: {"oracle": 0, "total": 0})

    for trace in traces:
        db_id = trace["db_id"]
        truth_sql = trace.get("truth_sql", "")
        gold_ok = trace.get("gold_exec_success", False)
        if not gold_ok or not truth_sql:
            continue
        path = db_path(db_id)
        gold_result = execute_sql(path, truth_sql)
        if not gold_result.success:
            continue
        candidates = trace.get("op8", {}).get("candidates", [])
        if not candidates:
            continue

        # Build correctness map for this question
        correct_set: dict[str, bool] = {}
        for cand in candidates:
            gen_id = cand["generator_id"]
            final_sql = cand.get("final_sql", "")
            exec_ok = cand.get("execution_success", False)
            if not exec_ok or not final_sql:
                correct_set[gen_id] = False
                continue
            pred_result = execute_sql(path, final_sql)
            correct_set[gen_id] = (
                pred_result.success and
                compare_results(pred_result.rows, gold_result.rows)
            )

        for group, ids in group_ids.items():
            group_oracle[group]["total"] += 1
            if any(correct_set.get(g, False) for g in ids):
                group_oracle[group]["oracle"] += 1

    for group in ["Generator A", "Generator B1", "Generator B2", "Generator C"]:
        go = group_oracle[group]
        pct = go["oracle"] / go["total"] if go["total"] else 0.0
        print(f"  {group:<14}  {go['oracle']:>18}  {go['total']:>9}  {pct:>6.1%}")


if __name__ == "__main__":
    main()
