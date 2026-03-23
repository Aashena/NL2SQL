"""
Op 7D: Chain-of-Thought Review SQL Generator.

Two-conversation generator using model_fast:

Conversation 1 — Initial SQL generation:
  Step 1: Free-text reasoning about the SQL query.
  Step 2: "So the final answer will be:" → structured output (SQL Query).

Conversation 2 — SELECT clause review:
  Step 3: Review whether the SELECT clause selects the right columns (free text).
  Step 4: "So the final answer will be:" → structured output (SQL Query).

The final candidate is the SQL from step 4.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from src.generation.base_generator import (
    SQLCandidate,
    clean_sql,
)
from src.llm import CacheableText, get_client
from src.config.settings import settings
from src.monitoring.fallback_tracker import FallbackEvent, get_tracker

if TYPE_CHECKING:
    from src.grounding.context_grounder import GroundingContext
    from src.schema_linking.schema_linker import LinkedSchemas

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = CacheableText(
    text="You are an expert SQL writer.",
    cache=False,
)

_SQL_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "SQL Query": {
            "type": "string",
            "description": "The SQL query that answers the question",
        }
    },
    "required": ["SQL Query"],
}

_MAX_TOKENS = 65536
_TEMPERATURE = 0.0


def _build_step1_prompt(question: str, evidence: str, s2_schema: str) -> str:
    """Build the initial generation prompt (step 1)."""
    return (
        "Write the SQL query that answers the following question "
        "with respect to the given evidence and schema:\n\n"
        "QUESTION\n"
        "--------\n"
        f"{question}\n\n"
        "EVIDENCE\n"
        "--------\n"
        f"{evidence or 'None'}\n\n"
        "SCHEMA\n"
        "------------------------------------------------------------------------\n"
        f"{s2_schema}"
    )


def _build_step3_prompt(
    question: str, evidence: str, s2_schema: str, sql_answer: str,
) -> str:
    """Build the SELECT-clause review prompt (step 3)."""
    return (
        "The following SQL answer is given to the below question. "
        "Do you think the SELECT clause is selecting the right columns? "
        "If not, what are the columns that should be selected? "
        "Please answer the question based on the given question, evidence and schema.\n\n"
        "QUESTION\n"
        "--------\n"
        f"{question}\n\n"
        "EVIDENCE\n"
        "--------\n"
        f"{evidence or 'None'}\n\n"
        "SCHEMA\n"
        "------------------------------------------------------------------------\n"
        f"{s2_schema}\n\n"
        "SQL ANSWER\n"
        "--------\n"
        f"{sql_answer}"
    )


_STEP2_PROMPT = "So the final answer will be:"


class CotReviewGenerator:
    """Generator D (CoT + SELECT review) — S2 Markdown schema, fast model, 1 candidate."""

    async def generate(
        self,
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        grounding: "GroundingContext",
    ) -> list[SQLCandidate]:
        """Generate 1 candidate via two-conversation CoT + review flow."""
        candidate_id = "cot_review_D1"
        s2_schema = schemas.s2_markdown

        client = get_client()

        try:
            # ==============================================================
            # Conversation 1 — Initial SQL generation
            # ==============================================================

            # Step 1: Free-text reasoning
            step1_prompt = _build_step1_prompt(question, evidence, s2_schema)

            response1 = await client.generate(
                model=settings.model_fast_list,
                system=[_SYSTEM_PROMPT],
                messages=[{"role": "user", "content": step1_prompt}],
                tools=[],
                max_tokens=_MAX_TOKENS,
                temperature=_TEMPERATURE,
            )

            step1_text = response1.text or ""
            logger.debug(
                "CotReviewGenerator step 1: got %d chars of reasoning",
                len(step1_text),
            )

            # Step 2: Structured extraction — continue same conversation
            response2 = await client.generate(
                model=settings.model_fast_list,
                system=[_SYSTEM_PROMPT],
                messages=[
                    {"role": "user", "content": step1_prompt},
                    {"role": "assistant", "content": step1_text},
                    {"role": "user", "content": _STEP2_PROMPT},
                ],
                tools=[],
                response_schema=_SQL_RESPONSE_SCHEMA,
                max_tokens=_MAX_TOKENS,
                temperature=_TEMPERATURE,
            )

            initial_sql = _extract_sql(response2, "step 2")
            if not initial_sql:
                logger.warning(
                    "CotReviewGenerator: step 2 returned no SQL; "
                    "falling back to step 1 free text"
                )
                initial_sql = clean_sql(step1_text)

            if not initial_sql:
                return [self._error_candidate(candidate_id)]

            logger.debug(
                "CotReviewGenerator step 2 SQL: %.200s", initial_sql,
            )

            # ==============================================================
            # Conversation 2 — SELECT clause review
            # ==============================================================

            # Step 3: Free-text review of SELECT clause
            step3_prompt = _build_step3_prompt(
                question, evidence, s2_schema, initial_sql,
            )

            response3 = await client.generate(
                model=settings.model_fast_list,
                system=[_SYSTEM_PROMPT],
                messages=[{"role": "user", "content": step3_prompt}],
                tools=[],
                max_tokens=_MAX_TOKENS,
                temperature=_TEMPERATURE,
            )

            step3_text = response3.text or ""
            logger.debug(
                "CotReviewGenerator step 3: got %d chars of review",
                len(step3_text),
            )

            # Step 4: Structured extraction — continue same conversation
            response4 = await client.generate(
                model=settings.model_fast_list,
                system=[_SYSTEM_PROMPT],
                messages=[
                    {"role": "user", "content": step3_prompt},
                    {"role": "assistant", "content": step3_text},
                    {"role": "user", "content": _STEP2_PROMPT},
                ],
                tools=[],
                response_schema=_SQL_RESPONSE_SCHEMA,
                max_tokens=_MAX_TOKENS,
                temperature=_TEMPERATURE,
            )

            final_sql = _extract_sql(response4, "step 4")
            if not final_sql:
                logger.warning(
                    "CotReviewGenerator: step 4 returned no SQL; "
                    "falling back to step 2 SQL"
                )
                final_sql = initial_sql

            final_sql = clean_sql(final_sql)
            if not final_sql:
                return [self._error_candidate(candidate_id)]

            logger.info(
                "CotReviewGenerator: produced candidate (%.120s…)",
                final_sql,
            )

            return [
                SQLCandidate(
                    sql=final_sql,
                    generator_id=candidate_id,
                    schema_used="s2",
                    schema_format="markdown",
                    reasoning_trace=step1_text,
                    error_flag=False,
                )
            ]

        except Exception as exc:
            logger.error("CotReviewGenerator failed: %s", exc)
            get_tracker().record(FallbackEvent(
                component="cot_review_generator",
                trigger="llm_error",
                action="empty_result",
                details={"candidate_id": candidate_id, "error": str(exc)},
                severity="error",
            ))
            return [self._error_candidate(candidate_id)]

    @staticmethod
    def _error_candidate(candidate_id: str) -> SQLCandidate:
        return SQLCandidate(
            sql="",
            generator_id=candidate_id,
            schema_used="s2",
            schema_format="markdown",
            reasoning_trace=None,
            error_flag=True,
        )


def _extract_sql(response, step_label: str) -> str:
    """Extract SQL from a structured-output response."""
    if response.tool_inputs:
        raw = response.tool_inputs[0].get("SQL Query", "")
        if raw:
            return clean_sql(raw)
    # Fallback: try free text (model may have ignored tool)
    if response.text:
        return clean_sql(response.text)
    logger.warning("CotReviewGenerator %s: no SQL in response", step_label)
    return ""
