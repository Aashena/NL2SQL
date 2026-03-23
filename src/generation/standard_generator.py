"""
Op 7B: Standard SQL Generator (B1).

Generator B1 (model_fast, standard prompt): 2 candidates using S1 and S2 Markdown schemas.

SQL comes in response.text (no tool-use).
"""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from src.generation.base_generator import (
    SQLCandidate,
    build_base_prompt,
    clean_sql,
)
from src.llm import CacheableText, get_client
from src.config.settings import settings
from src.monitoring.fallback_tracker import FallbackEvent, get_tracker

if TYPE_CHECKING:
    from src.grounding.context_grounder import GroundingContext
    from src.schema_linking.schema_linker import LinkedSchemas

logger = logging.getLogger(__name__)

_B1_SYSTEM_TEMPLATE = (
    "You are an expert SQL writer. Given a database schema and a question, write a correct SQL query.\n"
    "Focus on accuracy. Use the schema metadata to understand column meanings.\n\n"
    "Database Schema:\n"
    "{markdown_schema}"
)

# Alternative template used when S₁ == S₂ (schema linker found no recall-only fields).
# Instead of feeding the same schema twice and getting duplicate SQL, this template
# steers the model toward a structurally different solution approach.
_B1_ALT_SYSTEM_TEMPLATE = (
    "You are an expert SQL writer. Given a database schema and a question, write a correct SQL query.\n"
    "Explore an alternative approach: consider a different JOIN order, use a subquery where you\n"
    "would normally use a JOIN (or vice versa), or handle edge cases the straightforward solution\n"
    "might miss (e.g. NULLs, ties, empty groups).\n\n"
    "Database Schema:\n"
    "{markdown_schema}"
)


class StandardGenerator:
    """Generator B1 (standard) — Markdown schemas, fast model, no extended thinking."""

    async def generate(
        self,
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        grounding: "GroundingContext",
    ) -> list[SQLCandidate]:
        """Generate 2 candidates concurrently (B1_s1, B1_s2)."""
        user_prompt = build_base_prompt(question, evidence, grounding.matched_cells)

        # When the schema linker's recall expansion (S₂) adds no new fields, S₁ and S₂
        # are identical. Feeding the same schema twice with the same prompt produces
        # duplicate SQL and wastes API calls. Use an alternative prompt template for the
        # s2 variant instead so the model explores a different structural approach.
        s1_eq_s2 = set(schemas.s1_fields) == set(schemas.s2_fields)
        if s1_eq_s2:
            logger.debug(
                "S1==S2 detected (%d fields); using alternative prompt for B1_s2",
                len(schemas.s1_fields),
            )
        b1_s2_template = _B1_ALT_SYSTEM_TEMPLATE if s1_eq_s2 else _B1_SYSTEM_TEMPLATE

        tasks = [
            # B1: standard prompt, fast model — temperature=0.3 for slight variation while reducing duplicates
            self._generate_one(
                candidate_id="standard_B1_s1",
                schema_used="s1",
                markdown_schema=schemas.s1_markdown,
                system_template=_B1_SYSTEM_TEMPLATE,
                model=settings.model_fast_list,
                user_prompt=user_prompt,
                max_tokens=4096,
                temperature=0.3,
            ),
            self._generate_one(
                candidate_id="standard_B1_s2",
                schema_used="s2",
                markdown_schema=schemas.s2_markdown,
                system_template=b1_s2_template,
                model=settings.model_fast_list,
                user_prompt=user_prompt,
                max_tokens=4096,
                temperature=0.3,
            ),
        ]

        candidates = await asyncio.gather(*tasks)
        return list(candidates)

    async def _generate_one(
        self,
        candidate_id: str,
        schema_used: str,
        markdown_schema: str,
        system_template: str,
        model: str,
        user_prompt: str,
        max_tokens: int = 2000,
        temperature: float = 1.0,
    ) -> SQLCandidate:
        """Generate a single candidate using the given model and system template."""
        system_text = system_template.format(markdown_schema=markdown_schema)
        system_prompt = CacheableText(text=system_text, cache=True)

        client = get_client()
        try:
            response = await client.generate(
                model=model,
                system=[system_prompt],
                messages=[{"role": "user", "content": user_prompt}],
                tools=[],
                tool_choice_name=None,
                thinking=None,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception as exc:
            logger.error(
                "StandardGenerator %s failed: %s", candidate_id, exc
            )
            get_tracker().record(FallbackEvent(
                component="standard_generator",
                trigger="llm_error",
                action="empty_result",
                details={"candidate_id": candidate_id, "error": str(exc), "schema_used": schema_used},
                severity="error",
            ))
            return SQLCandidate(
                sql="",
                generator_id=candidate_id,
                schema_used=schema_used,
                schema_format="markdown",
                reasoning_trace=None,
                error_flag=True,
            )

        raw_text = response.text

        # Detect and discard truncated responses: finish_reason=MAX_TOKENS with
        # partial text means the SQL was cut off mid-statement.  A truncated SQL
        # always fails SQLite with "incomplete input"; better to mark error_flag
        # than to pass broken SQL to the query fixer.
        if "MAX_TOKENS" in str(response.finish_reason):
            logger.warning(
                "StandardGenerator %s: response truncated at MAX_TOKENS "
                "(partial text discarded)",
                candidate_id,
            )
            get_tracker().record(FallbackEvent(
                component="standard_generator",
                trigger="max_tokens",
                action="empty_result",
                details={"candidate_id": candidate_id, "schema_used": schema_used},
            ))
            return SQLCandidate(
                sql="",
                generator_id=candidate_id,
                schema_used=schema_used,
                schema_format="markdown",
                reasoning_trace=None,
                error_flag=True,
            )

        if raw_text is None:
            logger.warning(
                "StandardGenerator %s: response.text is None", candidate_id
            )
            return SQLCandidate(
                sql="",
                generator_id=candidate_id,
                schema_used=schema_used,
                schema_format="markdown",
                reasoning_trace=None,
                error_flag=True,
            )

        sql = clean_sql(raw_text)
        if not sql:
            logger.warning(
                "StandardGenerator %s: clean_sql() returned empty string",
                candidate_id,
            )
            return SQLCandidate(
                sql="",
                generator_id=candidate_id,
                schema_used=schema_used,
                schema_format="markdown",
                reasoning_trace=None,
                error_flag=True,
            )

        return SQLCandidate(
            sql=sql,
            generator_id=candidate_id,
            schema_used=schema_used,
            schema_format="markdown",
            reasoning_trace=None,
            error_flag=False,
        )


# Backwards-compatible alias (used by older imports)
StandardAndComplexGenerator = StandardGenerator
