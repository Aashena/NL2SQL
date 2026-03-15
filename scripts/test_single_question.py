"""
Quick single-question end-to-end pipeline test.

Picks one BIRD dev question and runs Ops 5-9, printing the result.
Usage:
    python -m scripts.test_single_question
"""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.bird_loader import load_bird_split, BirdEntry
from src.pipeline.offline_pipeline import run_offline_pipeline
from src.pipeline.online_pipeline import answer_question
from src.data.database import execute_sql

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

BIRD_DEV_DIR = ROOT / "data" / "bird" / "dev"
BIRD_TRAIN_DIR = ROOT / "data" / "bird" / "train"
DB_DIR = BIRD_DEV_DIR / "dev_databases"


async def main() -> None:
    # Load dev questions
    dev_entries = load_bird_split("dev", str(ROOT / "data" / "bird"))
    logger.info("Loaded %d dev entries", len(dev_entries))

    # Pick question index 0 (or pass via argv)
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    entry = dev_entries[idx]
    logger.info(
        "Question #%d [%s/%s]: %s",
        entry.question_id, entry.db_id, entry.difficulty, entry.question,
    )
    logger.info("Gold SQL: %s", entry.SQL)

    db_path = str(DB_DIR / entry.db_id / f"{entry.db_id}.sqlite")

    # Load training data for example store
    train_entries = load_bird_split("train", str(ROOT / "data" / "bird"))

    # Run offline pipeline (will load from cache if available)
    logger.info("Running offline pipeline for %s ...", entry.db_id)
    artifacts = await run_offline_pipeline(
        db_id=entry.db_id,
        db_path=db_path,
        train_data=train_entries,
    )
    logger.info("Offline artifacts ready.")

    # Run online pipeline
    logger.info("Running online pipeline (Ops 5-9) ...")
    result = await answer_question(entry, artifacts, db_path)

    # Print result
    logger.info("=" * 60)
    logger.info("RESULT")
    logger.info("  Selection method: %s", result.selection_method)
    logger.info("  Cluster count:    %d", result.cluster_count)
    logger.info("  Candidates eval:  %d", result.candidates_evaluated)
    logger.info("  Generator wins:   %s", result.generator_wins)
    logger.info("  Final SQL: %s", result.final_sql)

    # Execute predicted and gold, compare
    pred_exec = execute_sql(db_path, result.final_sql)
    gold_exec = execute_sql(db_path, entry.SQL)

    logger.info("  Predicted exec success: %s, rows: %d",
                pred_exec.success, len(pred_exec.rows) if pred_exec.success else 0)
    logger.info("  Gold exec success:      %s, rows: %d",
                gold_exec.success, len(gold_exec.rows) if gold_exec.success else 0)

    if pred_exec.success and gold_exec.success:
        from src.evaluation.evaluator import compare_results
        match = compare_results(pred_exec.rows, gold_exec.rows)
        logger.info("  MATCH: %s", match)
    else:
        logger.info("  Cannot compare (execution failed)")

    logger.info("=" * 60)
    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    asyncio.run(main())
