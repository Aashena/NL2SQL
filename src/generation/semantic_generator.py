"""
Generator F: Semantic Review Generator

Runs after generators A, B1, C have produced candidates (in parallel with
Generator E).  Executes each candidate, clusters them by result equivalence,
picks the simplest representative per cluster, and asks an LLM to perform a
*semantic gap analysis*:

1. Describe what the SQL actually does (exact semantic).
2. Compare that semantic with the natural-language question.
3. Decide whether they are aligned.
4. If not, provide the correct SQL.

The output is one SQLCandidate per cluster with generator_id ``semantic_F{i}``.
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

_SEMANTIC_REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sql_semantic": {
            "type": "string",
            "description": (
                "A natural-language description of what the student's SQL query "
                "is actually doing — its exact semantic behavior, step by step."
            ),
        },
        "semantic_differences": {
            "type": "string",
            "description": (
                "Description of the differences between the SQL's actual semantic "
                "and the intent expressed in the given question. "
                "Empty string if they are aligned."
            ),
        },
        "semantics_aligned": {
            "type": "boolean",
            "description": (
                "Whether the SQL's semantic and the question's intent are the same."
            ),
        },
        "correct_sql": {
            "type": "string",
            "description": (
                "The correct SQL query if semantics_aligned is false; "
                "empty string if semantics_aligned is true."
            ),
        },
    },
    "required": ["sql_semantic", "semantic_differences", "semantics_aligned", "correct_sql"],
}

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SEMANTIC_SYSTEM_PREAMBLE = CacheableText(
    text=(
        "You are a database expert performing semantic review of SQL queries.\n"
        "You will be given a database schema, a natural-language question with "
        "optional evidence, a student's SQL answer, and the actual execution "
        "results produced by that SQL.\n\n"
        "Your task:\n"
        "1. Convert the student's SQL into natural language explaining what "
        "exactly the SQL query is doing (its exact semantic behavior).\n"
        "2. Examine the actual execution results to verify your understanding "
        "of the SQL's behavior.\n"
        "3. Describe the differences between the SQL's semantic and the "
        "given question's intent.\n"
        "4. Decide whether the SQL's semantic and the question are aligned.\n"
        "5. If they differ, provide the correct SQL that matches the "
        "question's intent."
    ),
    cache=False,
)

# ---------------------------------------------------------------------------
# Clustering helpers (same logic as adaptive_selector / review_generator)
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
# SemanticGenerator
# ---------------------------------------------------------------------------


class SemanticGenerator:
    """
    Generator F — semantic gap analysis of existing candidates via LLM.

    Usage::

        gen = SemanticGenerator()
        f_candidates = await gen.generate(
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
        Execute, cluster, and semantically review existing candidates.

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
        List of semantic review SQLCandidate objects (one per cluster).
        """
        # 1. Filter out error / empty candidates
        valid = [c for c in candidates if not c.error_flag and c.sql.strip()]
        if not valid:
            logger.debug("SemanticGenerator: no valid candidates to review.")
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

        # 5. Run LLM semantic review calls concurrently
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
                    "SemanticGenerator: LLM call failed for cluster %d: %s", i, res
                )
                continue
            if res is not None:
                output.append(res)

        logger.info(
            "SemanticGenerator: produced %d semantic candidates from %d clusters.",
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
        """Run a single semantic review LLM call for one cluster representative.

        Returns an SQLCandidate on success, None on failure.
        """
        generator_id = f"semantic_F{cluster_index + 1}"

        schema_block = CacheableText(text=s2_ddl, cache=True)

        exec_preview = format_execution_preview(exec_result)

        user_msg = (
            f"## Question\n{question}\n\n"
            f"## Evidence\n{evidence if evidence else 'None'}\n\n"
            f"## Student's SQL Answer\n```sql\n{rep_cand.sql}\n```\n\n"
            f"{exec_preview}\n\n"
            "The following database schema and the question was given to a student "
            "and the student has answered the question with the SQL query provided "
            "above.\n\n"
            "First, convert the student's SQL into a natural language explaining "
            "what exactly the student's SQL query is doing (exact semantic). "
            "Then examine the execution results to verify your understanding. "
            "Then describe the differences between the student's SQL semantic "
            "with the given question and decide whether the provided SQL semantic "
            "is the same as the given question. If the semantics are different, "
            "then provide the correct SQL at the end.\n\n"
            "Respond in JSON format with these fields:\n"
            "- sql_semantic: description of what the SQL does\n"
            "- semantic_differences: differences between SQL semantic and question "
            "(empty string if aligned)\n"
            "- semantics_aligned: true/false\n"
            "- correct_sql: the correct SQL if not aligned, empty string if aligned"
        )

        try:
            client = get_client()
            response = await client.generate(
                model=settings.model_powerful_list,
                system=[_SEMANTIC_SYSTEM_PREAMBLE, schema_block],
                messages=[{"role": "user", "content": user_msg}],
                tools=[],
                response_schema=_SEMANTIC_REVIEW_SCHEMA,
                temperature=0.0,
                max_tokens=8192,
            )
        except LLMError as exc:
            logger.warning(
                "SemanticGenerator: LLM error for %s: %s", generator_id, exc
            )
            get_tracker().record(FallbackEvent(
                component="semantic_generator",
                trigger="llm_error",
                action="skip_cluster",
                severity="warning",
                details={"generator_id": generator_id, "error": str(exc)},
            ))
            return None

        # Parse structured response
        if not response.tool_inputs:
            logger.warning(
                "SemanticGenerator: empty tool_inputs for %s", generator_id
            )
            return None

        review_data = response.tool_inputs[0]
        semantics_aligned = review_data.get("semantics_aligned", True)

        if semantics_aligned:
            # LLM confirmed the candidate is semantically correct — keep original SQL
            final_sql = rep_cand.sql
        else:
            # LLM provided a corrected SQL
            raw_sql = review_data.get("correct_sql", "")
            final_sql = clean_sql(raw_sql)
            if not final_sql or not validate_sql_syntax(final_sql):
                # Corrected SQL is invalid — fall back to original
                logger.warning(
                    "SemanticGenerator: corrected SQL for %s is invalid, "
                    "keeping original.",
                    generator_id,
                )
                final_sql = rep_cand.sql

        # Build reasoning trace from the semantic analysis fields
        sql_semantic = review_data.get("sql_semantic", "")
        semantic_differences = review_data.get("semantic_differences", "")
        reasoning_trace = sql_semantic
        if semantic_differences:
            reasoning_trace += f"\n\n---\n\n{semantic_differences}"

        return SQLCandidate(
            sql=final_sql,
            generator_id=generator_id,
            schema_used="s2",
            schema_format="ddl",
            reasoning_trace=reasoning_trace,
            error_flag=False,
        )
