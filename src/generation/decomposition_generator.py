"""
Op 7G: Decomposition SQL Generator.

Single-conversation generator using model_fast that decomposes the question
into sub-questions, writes SQL for each, combines them, and extracts the
final SQL via structured output.

Conversation flow (all in one multi-turn conversation):
  Step 1: Break the question into sub-questions (free text).
  Step 2: Write SQL for each sub-question (free text).
  Step 3: Combine sub-questions and SQL to answer the original question (free text).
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
    """Build the decomposition prompt (step 1)."""
    return (
        "A question is given with some evidence on the given schema. "
        "Please break down the question into as many subquestions as you can.\n\n"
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


_STEP2_PROMPT = (
    "Now, for each sub-question above that needs an SQL query to be answered, "
    "write the SQL query."
)

_STEP3_PROMPT = (
    "Now, use the sub-questions and SQL queries above in addition to the "
    "evidence and schema to answer the original question."
)

_STEP4_PROMPT = "So the final answer will be:"


class DecompositionGenerator:
    """Generator G (Decomposition) — S2 Markdown schema, fast model, 1 candidate."""

    async def generate(
        self,
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        grounding: "GroundingContext",
    ) -> list[SQLCandidate]:
        """Generate 1 candidate via 4-step decomposition conversation."""
        candidate_id = "decomposition_G1"
        s2_schema = schemas.s2_markdown

        client = get_client()

        try:
            # ==============================================================
            # Step 1: Break the question into sub-questions (free text)
            # ==============================================================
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
                "DecompositionGenerator step 1: got %d chars of sub-questions",
                len(step1_text),
            )

            # ==============================================================
            # Step 2: Write SQL for each sub-question (free text)
            # ==============================================================
            response2 = await client.generate(
                model=settings.model_fast_list,
                system=[_SYSTEM_PROMPT],
                messages=[
                    {"role": "user", "content": step1_prompt},
                    {"role": "assistant", "content": step1_text},
                    {"role": "user", "content": _STEP2_PROMPT},
                ],
                tools=[],
                max_tokens=_MAX_TOKENS,
                temperature=_TEMPERATURE,
            )

            step2_text = response2.text or ""
            logger.debug(
                "DecompositionGenerator step 2: got %d chars of sub-SQLs",
                len(step2_text),
            )

            # ==============================================================
            # Step 3: Combine to answer the original question (free text)
            # ==============================================================
            response3 = await client.generate(
                model=settings.model_fast_list,
                system=[_SYSTEM_PROMPT],
                messages=[
                    {"role": "user", "content": step1_prompt},
                    {"role": "assistant", "content": step1_text},
                    {"role": "user", "content": _STEP2_PROMPT},
                    {"role": "assistant", "content": step2_text},
                    {"role": "user", "content": _STEP3_PROMPT},
                ],
                tools=[],
                max_tokens=_MAX_TOKENS,
                temperature=_TEMPERATURE,
            )

            step3_text = response3.text or ""
            logger.debug(
                "DecompositionGenerator step 3: got %d chars of combined answer",
                len(step3_text),
            )

            # ==============================================================
            # Step 4: Structured extraction — "So the final answer will be:"
            # ==============================================================
            response4 = await client.generate(
                model=settings.model_fast_list,
                system=[_SYSTEM_PROMPT],
                messages=[
                    {"role": "user", "content": step1_prompt},
                    {"role": "assistant", "content": step1_text},
                    {"role": "user", "content": _STEP2_PROMPT},
                    {"role": "assistant", "content": step2_text},
                    {"role": "user", "content": _STEP3_PROMPT},
                    {"role": "assistant", "content": step3_text},
                    {"role": "user", "content": _STEP4_PROMPT},
                ],
                tools=[],
                response_schema=_SQL_RESPONSE_SCHEMA,
                max_tokens=_MAX_TOKENS,
                temperature=_TEMPERATURE,
            )

            final_sql = _extract_sql(response4, "step 4")
            if not final_sql:
                logger.warning(
                    "DecompositionGenerator: step 4 returned no SQL; "
                    "falling back to step 3 free text"
                )
                final_sql = clean_sql(step3_text)

            if not final_sql:
                logger.warning(
                    "DecompositionGenerator: step 3 also had no SQL; "
                    "falling back to step 2 free text"
                )
                final_sql = clean_sql(step2_text)

            if not final_sql:
                return [self._error_candidate(candidate_id)]

            final_sql = clean_sql(final_sql)
            if not final_sql:
                return [self._error_candidate(candidate_id)]

            logger.info(
                "DecompositionGenerator: produced candidate (%.120s…)",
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
            logger.error("DecompositionGenerator failed: %s", exc)
            get_tracker().record(FallbackEvent(
                component="decomposition_generator",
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
    logger.warning("DecompositionGenerator %s: no SQL in response", step_label)
    return ""
