#!/usr/bin/env python3
"""
show_s2_schema.py — Show S2 schema for any BIRD question by question_id.

Looks up the question from the BIRD dataset, loads the prebuilt offline
artifacts for the database, runs Op5 (context grounding) + Op6 (schema
linking) live, then prints the rendered S2 DDL.

Usage:
    python show_s2_schema.py <question_id> [options]

Options:
    --split         BIRD split to search: dev | train | mini_dev  (default: dev)
    --bird-dir      Root of BIRD data                              (default: data/bird)
    --preprocessed  Root of preprocessed artifacts                 (default: data/preprocessed)

Examples:
    python show_s2_schema.py 36
    python show_s2_schema.py 42 --split mini_dev
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Ensure src/ is importable when running from the project root.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.bird_loader import load_bird_split, BirdEntry
from pipeline.offline_pipeline import run_offline_pipeline, OfflineArtifacts
from grounding.context_grounder import ground_context
from schema_linking.schema_linker import link_schema, LinkedSchemas


# Silence noisy loggers; keep WARNING+ for everything, ERROR+ for LLM noise.
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpcore", "anthropic", "google", "sentence_transformers"):
    logging.getLogger(noisy).setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_entry(entries: list[BirdEntry], question_id: int) -> BirdEntry | None:
    for e in entries:
        if e.question_id == question_id:
            return e
    return None


def _db_path(bird_dir: Path, split: str, db_id: str) -> Path:
    """Return the .sqlite path for a given db_id inside a BIRD split."""
    split_to_subdir = {
        "dev":      "dev/dev_databases",
        "train":    "train/train_databases",
        "mini_dev": "mini_dev/mini_dev_databases",
    }
    subdir = split_to_subdir.get(split, f"{split}/{split}_databases")
    candidates = [
        bird_dir / subdir / db_id / f"{db_id}.sqlite",
        bird_dir / subdir / f"{db_id}.sqlite",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"SQLite file for '{db_id}' not found. Tried:\n" +
        "\n".join(f"  {p}" for p in candidates)
    )


def _available_fields(artifacts: OfflineArtifacts) -> list[tuple[str, str, str, str]]:
    return [
        (
            f["table"],
            f["column"],
            f.get("short_summary", ""),
            f.get("long_summary", ""),
        )
        for f in artifacts.faiss_index._fields
    ]


# ---------------------------------------------------------------------------
# Core async logic
# ---------------------------------------------------------------------------

async def _run(
    entry: BirdEntry,
    db_sqlite: Path,
    train_data: list[BirdEntry],
    preprocessed_dir: str,
) -> tuple[LinkedSchemas, OfflineArtifacts]:
    """Load offline artifacts (async), run Op5 + Op6, return LinkedSchemas."""
    artifacts = await run_offline_pipeline(
        db_id=entry.db_id,
        db_path=str(db_sqlite),
        train_data=train_data,
        preprocessed_dir=preprocessed_dir,
    )
    grounding = await ground_context(
        question=entry.question,
        evidence=entry.evidence or "",
        db_id=entry.db_id,
        lsh_index=artifacts.lsh_index,
        example_store=artifacts.example_store,
    )
    schemas = await link_schema(
        question=entry.question,
        evidence=entry.evidence or "",
        grounding_context=grounding,
        faiss_index=artifacts.faiss_index,
        full_ddl=artifacts.schemas.ddl,
        full_markdown=artifacts.schemas.markdown,
        available_fields=_available_fields(artifacts),
    )
    return schemas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Show S2 schema for a BIRD question (runs Op5+Op6 live)"
    )
    parser.add_argument("question_id", type=int)
    parser.add_argument("--split", default="dev", choices=["dev", "train", "mini_dev"])
    parser.add_argument("--bird-dir", default="data/bird")
    parser.add_argument("--preprocessed", default="data/preprocessed")
    args = parser.parse_args()

    bird_dir = Path(args.bird_dir)
    preprocessed_dir = args.preprocessed

    # 1. Load BIRD split and find the entry.
    print(f"Loading BIRD {args.split} split …")
    entries = load_bird_split(args.split, str(bird_dir))
    entry = _find_entry(entries, args.question_id)
    if entry is None:
        print(
            f"ERROR: question_id {args.question_id} not found in BIRD {args.split} split.",
            file=sys.stderr,
        )
        sys.exit(1)

    # 2. Resolve the SQLite path.
    db_id = entry.db_id
    db_sqlite = _db_path(bird_dir, args.split, db_id)
    print(f"Database    : {db_sqlite}")

    # Load train data only if example store not yet built.
    train_data: list[BirdEntry] = []
    ex_store = Path(preprocessed_dir) / "indices" / "example_store.faiss"
    if not ex_store.exists():
        print("  (example store not found — loading train split to build it)")
        train_data = load_bird_split("train", str(bird_dir))

    # 3. Run Op5 + Op6 (loads offline artifacts inside the async call).
    print("Running Op5 (context grounding) + Op6 (schema linking) …\n")
    schemas: LinkedSchemas = asyncio.run(
        _run(entry, db_sqlite, train_data, preprocessed_dir)
    )

    # 4. Print results.
    print("=" * 72)
    print(f"question_id : {entry.question_id}")
    print(f"db_id       : {entry.db_id}")
    print()
    print("QUESTION")
    print("--------")
    print(entry.question)
    if entry.evidence:
        print()
        print("EVIDENCE")
        print("--------")
        print(entry.evidence)
    print()
    print(f"S2 SCHEMA  ({len(schemas.s2_fields)} fields)")
    print("-" * 72)
    print(schemas.s2_ddl)


if __name__ == "__main__":
    main()
