"""Compute per-candidate oracle accuracy from smoke test detailed traces."""
import json
import sqlite3
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

TRACES_PATH = "results/smoke_test_66q/detailed_traces.json"
BIRD_DEV = "data/bird/dev/dev_databases"


def _run_sql(db_path, sql):
    conn = sqlite3.connect(db_path, timeout=5)
    cursor = conn.execute(sql)
    rows = cursor.fetchall()
    conn.close()
    return sorted([tuple(str(v).lower().strip() for v in r) for r in rows])


def execute_sql(db_id, sql, timeout=5):
    db_path = os.path.join(BIRD_DEV, db_id, f"{db_id}.sqlite")
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_run_sql, db_path, sql)
        try:
            return future.result(timeout=timeout)
        except Exception:
            return None


def main():
    with open(TRACES_PATH) as f:
        traces = json.load(f)

    gen_stats = defaultdict(lambda: {"appeared": 0, "correct": 0})

    processed = 0
    for i, t in enumerate(traces):
        if t.get("error_stage"):
            continue
        db_id = t["db_id"]
        gold_sql = t["truth_sql"]
        gold_result = execute_sql(db_id, gold_sql)
        if gold_result is None:
            continue
        processed += 1
        sys.stdout.write(f"\rProcessing question {processed} ({i+1}/{len(traces)})...")
        sys.stdout.flush()
        op8 = t.get("op8", {})
        candidates = op8.get("candidates", [])
        for c in candidates:
            gid = c["generator_id"]
            final_sql = c.get("final_sql", "")
            gen_stats[gid]["appeared"] += 1
            if final_sql:
                pred_result = execute_sql(db_id, final_sql)
                if pred_result == gold_result:
                    gen_stats[gid]["correct"] += 1

    print(f"\n\nProcessed {processed} questions\n")
    print(f"{'Generator ID':<22} {'Appeared':>8} {'Correct':>8} {'Accuracy':>10}")
    print("-" * 52)
    for gid in sorted(gen_stats.keys()):
        s = gen_stats[gid]
        acc = s["correct"] / s["appeared"] if s["appeared"] > 0 else 0
        print(f"{gid:<22} {s['appeared']:>8} {s['correct']:>8} {acc:>10.1%}")


if __name__ == "__main__":
    main()
