"""
Generator E: Review Generator

Runs after generators A, B1, C have produced candidates.  Executes each
candidate, clusters them by result equivalence (same logic as the adaptive
selector), picks the simplest representative per cluster, and asks an LLM to
review whether the SQL correctly addresses the question.

If the LLM determines the SQL is wrong it provides a corrected query.  The
output is one SQLCandidate per cluster with generator_id ``review_E{i}``.

These candidates are appended to the pool *before* the fixer (Op 8) runs.
"""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from src.config.settings import settings
from src.data.database import ExecutionResult, execute_sql
from src.generation.base_generator import (
    SQLCandidate,
    clean_sql,
    format_execution_preview,
    validate_sql_syntax,
)
from src.llm import CacheableText, LLMError, get_client
from src.monitoring.fallback_tracker import FallbackEvent, get_tracker

if TYPE_CHECKING:
    from src.schema_linking.schema_linker import LinkedSchemas

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# JSON response schema (structured output, no tool calling)
# ---------------------------------------------------------------------------

_REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "analysis": {
            "type": "string",
            "description": "Analysis of whether the SQL correctly addresses the question",
        },
        "is_correct": {
            "type": "boolean",
            "description": "Whether the SQL correctly answers the question",
        },
        "correct_sql": {
            "type": "string",
            "description": (
                "The corrected SQL query if the answer was wrong; "
                "empty string if the answer was correct"
            ),
        },
    },
    "required": ["analysis", "is_correct", "correct_sql"],
}

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_REVIEW_SYSTEM_PREAMBLE = CacheableText(
    text=(
        "You are a database expert reviewing SQL queries written by students.\n"
        "You will be given a database schema, a natural-language question, "
        "a student's SQL answer, and the actual execution results produced "
        "by that SQL.\n"
        "Analyze whether the SQL correctly addresses the information need "
        "(the question). Use the execution results to verify your analysis.\n"
        "If the SQL is incorrect, provide the correct SQL query based on "
        "your analysis of the schema and the question."
    ),
    cache=False,
)

# ---------------------------------------------------------------------------
# Clustering helpers (same logic as adaptive_selector)
# ---------------------------------------------------------------------------


def _normalize_value(v: Any) -> str:
    """Normalize a single cell value to a consistent string representation."""
    if v is None:
        return "NULL"
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


def _cluster_key(rows: list) -> str:
    """Compute a stable cluster key from execution result rows.

    Rows are sorted so that different orderings of the same result set
    map to the same cluster.
    """
    normalized_rows = [
        tuple(_normalize_value(cell) for cell in row) for row in rows
    ]
    sorted_rows = sorted(normalized_rows)
    return str(sorted_rows)


def _generator_rank(generator_id: str) -> int:
    """Mirror of adaptive_selector._generator_rank for tie-breaking."""
    gid = generator_id.lower()
    if gid.startswith("reasoning"):
        return 0
    if gid.startswith("review"):
        return 1
    if gid.startswith("semantic"):
        return 1
    if gid.startswith("icl"):
        return 2
    return 3


# ---------------------------------------------------------------------------
# ReviewGenerator
# ---------------------------------------------------------------------------


class ReviewGenerator:
    """
    Generator E — review/correct existing candidates via LLM analysis.

    Usage::

        gen = ReviewGenerator()
        e_candidates = await gen.generate(
            candidates=candidates,
            question=question,
            evidence=evidence,
            schemas=schemas,
            db_path=db_path,
        )
    """

    async def generate(
        self,
        candidates: list[SQLCandidate],
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        db_path: str,
    ) -> list[SQLCandidate]:
        """
        Execute, cluster, and review existing candidates.

        Parameters
        ----------
        candidates:
            SQLCandidate pool from generators A, B1, C.
        question:
            Natural-language question.
        evidence:
            Auxiliary evidence (may be empty).
        schemas:
            LinkedSchemas from Op 6 (S2 DDL used for review prompt).
        db_path:
            Filesystem path to the SQLite database.

        Returns
        -------
        List of review SQLCandidate objects (one per cluster).
        """
        # 1. Filter out error / empty candidates
        valid = [c for c in candidates if not c.error_flag and c.sql.strip()]
        if not valid:
            logger.debug("ReviewGenerator: no valid candidates to review.")
            return []

        # 2. Execute all valid candidates
        loop = asyncio.get_event_loop()
        exec_pairs: list[tuple[SQLCandidate, ExecutionResult]] = []
        for cand in valid:
            result = await loop.run_in_executor(None, execute_sql, db_path, cand.sql)
            exec_pairs.append((cand, result))

        # 3. Cluster by execution results
        clusters: dict[str, list[tuple[SQLCandidate, ExecutionResult]]] = {}
        for cand, result in exec_pairs:
            if result.success:
                key = _cluster_key(result.rows)
            else:
                key = f"__failed__{cand.generator_id}"
            clusters.setdefault(key, []).append((cand, result))

        if not clusters:
            return []

        # 4. Pick simplest representative per cluster
        representatives: list[tuple[str, SQLCandidate, ExecutionResult]] = []
        for cluster_key_str, members in clusters.items():
            rep_cand, rep_result = min(
                members,
                key=lambda cr: (len(cr[0].sql), _generator_rank(cr[0].generator_id)),
            )
            representatives.append((cluster_key_str, rep_cand, rep_result))

        # 5. Run LLM review calls concurrently
        review_tasks = [
            self._review_candidate(
                rep_cand=rep_cand,
                exec_result=rep_result,
                question=question,
                evidence=evidence,
                s2_ddl=schemas.s2_ddl,
                cluster_index=i,
            )
            for i, (_, rep_cand, rep_result) in enumerate(representatives)
        ]
        results = await asyncio.gather(*review_tasks, return_exceptions=True)

        # 6. Build output candidates
        output: list[SQLCandidate] = []
        for i, res in enumerate(results):
            if isinstance(res, Exception):
                logger.warning(
                    "ReviewGenerator: LLM call failed for cluster %d: %s", i, res
                )
                continue
            if res is not None:
                output.append(res)

        logger.info(
            "ReviewGenerator: produced %d review candidates from %d clusters.",
            len(output),
            len(representatives),
        )
        return output

    async def _review_candidate(
        self,
        rep_cand: SQLCandidate,
        exec_result: ExecutionResult,
        question: str,
        evidence: str,
        s2_ddl: str,
        cluster_index: int,
    ) -> SQLCandidate | None:
        """Run a single review LLM call for one cluster representative.

        Returns an SQLCandidate on success, None on failure.
        """
        generator_id = f"review_E{cluster_index + 1}"

        schema_block = CacheableText(text=s2_ddl, cache=True)

        exec_preview = format_execution_preview(exec_result)

        user_msg = (
            f"## Question\n{question}\n\n"
            f"## Evidence\n{evidence if evidence else 'None'}\n\n"
            f"## Student's SQL Answer\n{rep_cand.sql}\n\n"
            f"{exec_preview}\n\n"
            "Analyze the student's SQL query. Use the execution results to "
            "verify your analysis. Determine whether it correctly "
            "answers the question based on the database schema provided. "
            "If it does not correctly address the information need, provide "
            "the correct SQL query.\n\n"
            "Respond in JSON format with these fields:\n"
            "- analysis: your reasoning about the query's correctness\n"
            "- is_correct: true/false\n"
            "- correct_sql: the correct SQL if wrong, empty string if correct"
        )

        try:
            client = get_client()
            response = await client.generate(
                model=settings.model_powerful_list,
                system=[_REVIEW_SYSTEM_PREAMBLE, schema_block],
                messages=[{"role": "user", "content": user_msg}],
                tools=[],
                response_schema=_REVIEW_SCHEMA,
                temperature=0.0,
                max_tokens=8192,
            )
        except LLMError as exc:
            logger.warning(
                "ReviewGenerator: LLM error for %s: %s", generator_id, exc
            )
            get_tracker().record(FallbackEvent(
                component="review_generator",
                trigger="llm_error",
                action="skip_cluster",
                severity="warning",
                details={"generator_id": generator_id, "error": str(exc)},
            ))
            return None

        # Parse structured response
        if not response.tool_inputs:
            logger.warning(
                "ReviewGenerator: empty tool_inputs for %s", generator_id
            )
            return None

        review_data = response.tool_inputs[0]
        is_correct = review_data.get("is_correct", True)

        if is_correct:
            # LLM confirmed the candidate is correct — keep original SQL
            final_sql = rep_cand.sql
        else:
            # LLM provided a corrected SQL
            raw_sql = review_data.get("correct_sql", "")
            final_sql = clean_sql(raw_sql)
            if not final_sql or not validate_sql_syntax(final_sql):
                # Corrected SQL is invalid — fall back to original
                logger.warning(
                    "ReviewGenerator: corrected SQL for %s is invalid, "
                    "keeping original.",
                    generator_id,
                )
                final_sql = rep_cand.sql

        return SQLCandidate(
            sql=final_sql,
            generator_id=generator_id,
            schema_used="s2",
            schema_format="ddl",
            reasoning_trace=review_data.get("analysis"),
            error_flag=False,
        )
