"""
Op 7C: ICL (In-Context Learning) Generator.

Uses few-shot examples retrieved by ExampleStore (from GroundingContext) to generate SQL.
Always uses S2 Markdown schema (recall-oriented).
Generates 2 candidates (C1, C2) concurrently.

Prompt caching applied to the examples block.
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
    from src.grounding.context_grounder import GroundingContext, ExampleEntry
    from src.schema_linking.schema_linker import LinkedSchemas

logger = logging.getLogger(__name__)

# Token limit for examples block (4 chars ≈ 1 token)
_MAX_EXAMPLE_TOKENS = 6000
_MAX_EXAMPLE_CHARS = _MAX_EXAMPLE_TOKENS * 4
_MAX_EXAMPLES_KEPT = 6

# User prompt instructions for each candidate variant
_C1_INSTRUCTION = "Write the SQL query for this question."
_C2_INSTRUCTION = "First, identify which tables and joins are needed. Then write the SQL query."


class ICLGenerator:
    """Generator C: Few-shot in-context learning with 3 prompt variations."""

    async def generate(
        self,
        question: str,
        evidence: str,
        schemas: "LinkedSchemas",
        grounding: "GroundingContext",
    ) -> list[SQLCandidate]:
        """Generate 2 candidates concurrently (C1, C2).

        C1 and C2 receive different few-shot examples for diversity:
        C1 gets even-indexed examples (0, 2, 4, …) and C2 gets odd-indexed (1, 3, 5, …).
        """
        all_examples = list(grounding.few_shot_examples)
        c1_examples = [all_examples[i] for i in range(0, len(all_examples), 2)]
        c2_examples = [all_examples[i] for i in range(1, len(all_examples), 2)]

        # Format and apply token guard per variant
        c1_formatted = self._format_examples(c1_examples)
        if len(c1_formatted) // 4 > _MAX_EXAMPLE_TOKENS:
            c1_examples = c1_examples[:_MAX_EXAMPLES_KEPT]
            c1_formatted = self._format_examples(c1_examples)

        c2_formatted = self._format_examples(c2_examples)
        if len(c2_formatted) // 4 > _MAX_EXAMPLE_TOKENS:
            c2_examples = c2_examples[:_MAX_EXAMPLES_KEPT]
            c2_formatted = self._format_examples(c2_examples)

        # Build the base user prompt (question + evidence + cell matches)
        base_prompt = build_base_prompt(question, evidence, grounding.matched_cells)

        # Build system prompt blocks — one set per variant (different examples)
        instruction_block = CacheableText(
            text=(
                "You are an expert SQL writer. Given a database schema, examples, and a question, "
                "write a correct SQL query.\n\n"
                "Database Schema:\n"
                f"{schemas.s2_markdown}"
            ),
            cache=True,
        )

        c1_system = [instruction_block, CacheableText(text=c1_formatted, cache=True)]
        c2_system = [instruction_block, CacheableText(text=c2_formatted, cache=True)]

        tasks = [
            self._generate_one(
                candidate_id="icl_C1",
                system_blocks=c1_system,
                base_prompt=base_prompt,
                instruction=_C1_INSTRUCTION,
            ),
            self._generate_one(
                candidate_id="icl_C2",
                system_blocks=c2_system,
                base_prompt=base_prompt,
                instruction=_C2_INSTRUCTION,
            ),
        ]

        candidates = await asyncio.gather(*tasks)
        return list(candidates)

    def _format_examples(self, examples: list) -> str:
        """Format ExampleEntry list into numbered ## Example N blocks."""
        if not examples:
            return ""

        blocks: list[str] = []
        for i, ex in enumerate(examples, start=1):
            evidence_str = ex.evidence if ex.evidence else "None"
            block = (
                f"## Example {i}\n"
                f"Question: {ex.question}\n"
                f"Evidence: {evidence_str}\n"
                f"SQL: {ex.sql}"
            )
            blocks.append(block)

        return "\n\n".join(blocks)

    async def _generate_one(
        self,
        candidate_id: str,
        system_blocks: list[CacheableText],
        base_prompt: str,
        instruction: str,
        temperature: float = 0.7,
    ) -> SQLCandidate:
        """Generate a single ICL candidate.

        Retries with doubled max_tokens on MAX_TOKENS finish reason, up to a cap
        of 32768 tokens (attempts: 8192 → 16384 → 32768, then give up).
        """
        # Combine base prompt with per-variant instruction
        user_prompt = f"{base_prompt}\n\n{instruction}"

        client = get_client()
        max_tokens = 8192
        _MAX_TOKENS_CAP = 32768

        while True:
            try:
                response = await client.generate(
                    model=settings.model_powerful_list,
                    system=system_blocks,
                    messages=[{"role": "user", "content": user_prompt}],
                    tools=[],
                    tool_choice_name=None,
                    thinking=None,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except Exception as exc:
                logger.error("ICLGenerator %s failed: %s", candidate_id, exc)
                get_tracker().record(FallbackEvent(
                    component="icl_generator",
                    trigger="llm_error",
                    action="empty_result",
                    details={"candidate_id": candidate_id, "error": str(exc), "max_tokens": max_tokens},
                    severity="error",
                ))
                return SQLCandidate(
                    sql="",
                    generator_id=candidate_id,
                    schema_used="s2",
                    schema_format="markdown",
                    reasoning_trace=None,
                    error_flag=True,
                )

            # Retry with doubled max_tokens if response was truncated.
            # A truncated SQL always fails SQLite; retrying is cheaper than discarding.
            if "MAX_TOKENS" in str(response.finish_reason):
                next_tokens = max_tokens * 2
                if next_tokens > _MAX_TOKENS_CAP:
                    logger.warning(
                        "ICLGenerator %s: MAX_TOKENS at cap %d, discarding truncated response",
                        candidate_id,
                        max_tokens,
                    )
                    get_tracker().record(FallbackEvent(
                        component="icl_generator",
                        trigger="max_tokens",
                        action="empty_result",
                        details={"candidate_id": candidate_id, "max_tokens_cap": _MAX_TOKENS_CAP, "at_tokens": max_tokens},
                    ))
                    return SQLCandidate(
                        sql="",
                        generator_id=candidate_id,
                        schema_used="s2",
                        schema_format="markdown",
                        reasoning_trace=None,
                        error_flag=True,
                    )
                logger.warning(
                    "ICLGenerator %s: MAX_TOKENS at %d tokens, retrying with %d",
                    candidate_id,
                    max_tokens,
                    next_tokens,
                )
                get_tracker().record(FallbackEvent(
                    component="icl_generator",
                    trigger="max_tokens",
                    action="token_escalation",
                    details={"candidate_id": candidate_id, "from_max_tokens": max_tokens, "to_max_tokens": next_tokens},
                ))
                max_tokens = next_tokens
                continue

            break

        raw_text = response.text

        if raw_text is None:
            logger.warning(
                "ICLGenerator %s: response.text is None", candidate_id
            )
            return SQLCandidate(
                sql="",
                generator_id=candidate_id,
                schema_used="s2",
                schema_format="markdown",
                reasoning_trace=None,
                error_flag=True,
            )

        sql = clean_sql(raw_text)
        if not sql:
            logger.warning(
                "ICLGenerator %s: clean_sql() returned empty string", candidate_id
            )
            return SQLCandidate(
                sql="",
                generator_id=candidate_id,
                schema_used="s2",
                schema_format="markdown",
                reasoning_trace=None,
                error_flag=True,
            )

        return SQLCandidate(
            sql=sql,
            generator_id=candidate_id,
            schema_used="s2",
            schema_format="markdown",
            reasoning_trace=None,
            error_flag=False,
        )
