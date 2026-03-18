#!/usr/bin/env python3
"""
check_query.py — Check if a given SQL query is the correct answer for a BIRD question.

Usage:
    python check_query.py <question_id> "<sql_query>" [--split dev|train|mini_dev]

Example:
    python check_query.py 42 "SELECT COUNT(*) FROM employees"
"""

import argparse
import sys
import threading
import time
from decimal import Decimal
from pathlib import Path

# Make sure src/ is importable when running from project root or scripts/
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import settings
from src.data.bird_loader import load_bird_split
from src.data.database import execute_sql


def _normalize_cell(v) -> str:
    if v is None:
        return "NULL_SENTINEL"
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float):
        return str(Decimal(f"{v:.6f}"))
    return str(v)


def _normalize_rows(rows: list) -> list[tuple]:
    """Normalize and sort rows for set-based comparison (column-order independent)."""
    def _normalize_row(row) -> tuple:
        return tuple(sorted(_normalize_cell(v) for v in row))
    return sorted(_normalize_row(r) for r in rows)


def _row_set(rows: list) -> set[tuple]:
    """Return a set of normalized rows (for intersection computation)."""
    def _normalize_row(row) -> tuple:
        return tuple(sorted(_normalize_cell(v) for v in row))
    return {_normalize_row(r) for r in rows}


def _timed_execute(label: str, db_path: str, sql: str, timeout: float):
    """Execute SQL while showing a live elapsed-time counter on stderr."""
    result_holder: list = [None]
    exc_holder: list = [None]

    def _run():
        try:
            result_holder[0] = execute_sql(db_path, sql, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            exc_holder[0] = exc

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    start = time.monotonic()
    while thread.is_alive():
        elapsed = time.monotonic() - start
        print(f"\r  {label}: {elapsed:6.1f}s elapsed...", end="", flush=True)
        time.sleep(0.1)

    elapsed = time.monotonic() - start
    print(f"\r  {label}: {elapsed:.1f}s elapsed — done.        ")

    if exc_holder[0] is not None:
        raise exc_holder[0]
    return result_holder[0]


def _print_rows(rows: list, column_names: list[str], label: str, max_rows: int = 10):
    print(f"  {label} ({len(rows)} row(s)):")
    if not rows:
        print("    (empty)")
        return
    # Build column widths
    headers = column_names if column_names else [f"col{i}" for i in range(len(rows[0]))]
    col_widths = [len(h) for h in headers]
    str_rows = [[str(v) if v is not None else "NULL" for v in row] for row in rows[:max_rows]]
    for r in str_rows:
        for i, cell in enumerate(r):
            col_widths[i] = max(col_widths[i], len(cell))
    sep = "  +-" + "-+-".join("-" * w for w in col_widths) + "-+"
    header_line = "  | " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
    print(sep)
    print(header_line)
    print(sep)
    for r in str_rows:
        print("  | " + " | ".join(cell.ljust(col_widths[i]) for i, cell in enumerate(r)) + " |")
    print(sep)
    if len(rows) > max_rows:
        print(f"    ... ({len(rows) - max_rows} more row(s) not shown)")


def main():
    parser = argparse.ArgumentParser(description="Check if a SQL query answers a BIRD question correctly.")
    parser.add_argument("question_id", type=int, help="BIRD question_id")
    parser.add_argument("query", type=str, help="SQL query to evaluate")
    parser.add_argument(
        "--split",
        default="dev",
        choices=["dev", "train", "mini_dev"],
        help="BIRD split to look up the question in (default: dev)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=10,
        help="Max rows to display per result set (default: 10)",
    )
    args = parser.parse_args()

    # Load the split and find the question
    entries = load_bird_split(args.split, data_dir=settings.bird_data_dir)
    entry = next((e for e in entries if e.question_id == args.question_id), None)

    if entry is None:
        print(f"ERROR: question_id {args.question_id} not found in split '{args.split}'.")
        sys.exit(1)

    print(f"Question ID : {entry.question_id}")
    print(f"Database    : {entry.db_id}")
    print(f"Difficulty  : {entry.difficulty}")
    print(f"Question    : {entry.question}")
    if entry.evidence:
        print(f"Evidence    : {entry.evidence}")
    print(f"Ground truth: {entry.SQL}")
    print(f"Your query  : {args.query}")
    print()

    # Locate the SQLite file
    db_path = Path(settings.bird_data_dir) / args.split / "databases" / entry.db_id / f"{entry.db_id}.sqlite"
    if not db_path.exists():
        # Fallback: dev databases are sometimes in dev_databases/
        db_path = Path(settings.bird_data_dir) / args.split / "dev_databases" / entry.db_id / f"{entry.db_id}.sqlite"
    if not db_path.exists():
        # Try without split sub-directory
        db_path = Path(settings.bird_data_dir) / "databases" / entry.db_id / f"{entry.db_id}.sqlite"
    if not db_path.exists():
        print(f"ERROR: SQLite file not found for db_id '{entry.db_id}'.")
        print(f"  Tried: {db_path}")
        sys.exit(1)

    # Execute both queries
    pred_result = _timed_execute("Your query    ", str(db_path), args.query, timeout=600.0)
    truth_result = _timed_execute("Ground truth  ", str(db_path), entry.SQL, timeout=600.0)

    # --- Ground truth execution status ---
    if not truth_result.success:
        print(f"WARNING: Ground truth query failed: {truth_result.error}")
        sys.exit(1)

    # --- Predicted query execution status ---
    if not pred_result.success:
        print("RESULT: INCORRECT  (query execution failed)")
        print(f"  Error: {pred_result.error}")
        print()
        print("Ground truth result:")
        _print_rows(truth_result.rows, truth_result.column_names, "Ground truth", args.max_rows)
        sys.exit(0)

    pred_rows = pred_result.rows
    truth_rows = truth_result.rows

    # Exact match (normalized, order-independent)
    pred_normalized = _normalize_rows(pred_rows)
    truth_normalized = _normalize_rows(truth_rows)
    is_correct = pred_normalized == truth_normalized

    # Intersection-based ratios
    pred_set = _row_set(pred_rows)
    truth_set = _row_set(truth_rows)
    intersection = pred_set & truth_set
    intersection_size = len(intersection)

    ratio_over_pred  = intersection_size / len(pred_set)  if pred_set  else (1.0 if not truth_set else 0.0)
    ratio_over_truth = intersection_size / len(truth_set) if truth_set else (1.0 if not pred_set  else 0.0)

    # --- Output ---
    result_label = "CORRECT" if is_correct else "INCORRECT"
    if not pred_rows:
        result_label += "  (your query returned empty results)"
    elif not truth_rows:
        result_label += "  (ground truth returned empty results)"
    print(f"RESULT: {result_label}")
    print()

    _print_rows(pred_rows, pred_result.column_names, "Your query", args.max_rows)
    print()
    _print_rows(truth_rows, truth_result.column_names, "Ground truth", args.max_rows)
    print()

    print(f"  Unique rows  — your query: {len(pred_set)}  |  ground truth: {len(truth_set)}  |  intersection: {intersection_size}")
    print()
    print(f"  |intersection| / |your result|    = {ratio_over_pred:.4f}  ({intersection_size}/{len(pred_set) if pred_set else 0})")
    print(f"  |intersection| / |ground truth|   = {ratio_over_truth:.4f}  ({intersection_size}/{len(truth_set) if truth_set else 0})")


if __name__ == "__main__":
    main()
