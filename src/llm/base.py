"""
Abstract base class and shared dataclasses for the LLM abstraction layer.

All LLM interactions in the pipeline go through LLMClient.generate(). Each
provider (Anthropic, Gemini) implements this interface so the rest of the
codebase stays provider-agnostic.
"""

import logging
import re as _re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from src.monitoring.fallback_tracker import FallbackEvent, get_tracker

logger = logging.getLogger(__name__)

# Session-level blacklist for rate-limited models.
# Models added here have returned HTTP 429 (rate limit / quota exhaustion)
# and are skipped in all future generate() calls for the process lifetime.
# Thread-safe for asyncio: single event loop, no preemptive context switches.
_rate_limited_models: set[str] = set()


def reset_rate_limited_models() -> None:
    """Clear the session blacklist. For test isolation only."""
    _rate_limited_models.clear()


@dataclass
class ToolParam:
    """Provider-agnostic tool definition (JSON Schema style)."""
    name: str
    description: str
    input_schema: dict[str, Any]  # JSON Schema object


def _apply_response_schema(
    response_schema: Optional[dict[str, Any]],
    tools: list["ToolParam"],
    tool_choice_name: Optional[str],
) -> tuple[list["ToolParam"], Optional[str]]:
    """Wrap response_schema as a single forced ToolParam when no tools are provided.

    Used by Anthropic and MLX clients, which implement structured output via
    tool calling.  Gemini has its own native JSON mode and does not call this.

    Returns the (possibly updated) tools list and tool_choice_name.
    """
    if response_schema is not None and not tools:
        return (
            [ToolParam(
                name="structured_output",
                description="Respond with the JSON structure defined by the schema.",
                input_schema=response_schema,
            )],
            "structured_output",
        )
    return tools, tool_choice_name


@dataclass
class CacheableText:
    """
    A system prompt block with an optional caching hint.

    When cache=True, the Anthropic client applies prompt caching
    (cache_control: ephemeral). The Gemini client ignores this hint.
    """
    text: str
    cache: bool = True


@dataclass
class ThinkingConfig:
    """
    Configuration for extended thinking / reasoning mode.

    budget_tokens maps to Anthropic's budget_tokens and Gemini's thinking_budget.
    When enabled=False this config is ignored entirely.
    """
    enabled: bool = False
    budget_tokens: int = 8000


@dataclass
class LLMResponse:
    """Normalized response from any LLM provider."""
    tool_inputs: list[dict[str, Any]]  # one dict per tool call (usually just one)
    text: Optional[str] = None         # non-tool text content, if any
    thinking: Optional[str] = None     # reasoning trace when thinking is enabled
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: Optional[str] = None  # raw finish_reason from provider (diagnostic)


class LLMClient(ABC):
    """
    Minimal async interface for LLM providers.

    All structured outputs use tool_use. Retry logic is handled internally
    by each implementation — callers do not need to retry.

    Model fallback:
        Pass model as a list[str] to enable automatic fallback. If the first
        model raises LLMRateLimitError (rate limit after all retries), the next
        model in the list is tried. Non-rate-limit errors propagate immediately.
    """

    async def generate(
        self,
        *,
        model: "str | list[str]",
        system: list[CacheableText],
        messages: list[dict[str, Any]],
        tools: list[ToolParam],
        tool_choice_name: Optional[str] = None,
        thinking: Optional[ThinkingConfig] = None,
        max_tokens: int = 2000,
        temperature: float = 1.0,
        response_schema: Optional[dict[str, Any]] = None,
    ) -> LLMResponse:
        """
        Send a structured LLM request and return a normalized response.

        Parameters
        ----------
        model:
            Model identifier string (e.g. "claude-sonnet-4-6") or a list of
            model identifiers for automatic fallback. When a list is supplied,
            models are tried in order; fallback only occurs on LLMRateLimitError.
        system:
            Ordered list of system prompt blocks. Use CacheableText(cache=True)
            on large blocks to enable prompt caching where supported.
        messages:
            Conversation turns in [{"role": "user"|"assistant", "content": "..."}] format.
        tools:
            List of tool definitions the model may call. Pass [] when using
            response_schema (the two modes are mutually exclusive).
        tool_choice_name:
            If set, forces the model to call exactly this tool. If None, the model
            may call any tool or none (auto).
        thinking:
            Extended thinking configuration. Only meaningful for model_reasoning tier.
        max_tokens:
            Maximum output tokens.
        temperature:
            Sampling temperature. Ignored when thinking is enabled on Anthropic
            (API forces temperature=1).
        response_schema:
            Optional JSON Schema dict. When provided, the provider uses native
            structured-output / constrained-decoding mode instead of tool calling.
            For Gemini: uses response_mime_type="application/json" (no MALFORMED
            possible). For Anthropic: wraps the schema as a single tool (already
            reliable). Result is always in response.tool_inputs[0]. Mutually
            exclusive with tools — pass tools=[] when this is set.

        Raises
        ------
        LLMError
            When the call fails after all internal retries are exhausted.
        LLMRateLimitError
            When all models in the fallback list are rate-limited after retries.
        """
        models: list[str] = [model] if isinstance(model, str) else list(model)

        # Filter out permanently rate-limited models, preserving order.
        # If ALL models are blacklisted, fall back to the original list
        # (the rate limit might have expired; better to try than crash).
        available = [m for m in models if m not in _rate_limited_models]
        if not available:
            if _rate_limited_models:
                logger.warning(
                    "All models blacklisted (%s); falling back to original list %r",
                    sorted(_rate_limited_models), models,
                )
            available = models

        last_exc: Optional[LLMError] = None

        for idx, m in enumerate(available):
            try:
                return await self._generate_single(
                    model=m,
                    system=system,
                    messages=messages,
                    tools=tools,
                    tool_choice_name=tool_choice_name,
                    thinking=thinking,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    response_schema=response_schema,
                )
            except LLMRateLimitError as exc:
                # Permanent: blacklist this model for the rest of the session.
                _rate_limited_models.add(m)
                last_exc = exc
                if idx < len(available) - 1:
                    logger.warning(
                        "Rate limit (429) on %r — blacklisted for session; "
                        "falling back to %r (%d models remaining)",
                        m, available[idx + 1], len(available) - idx - 1,
                    )
                    get_tracker().record(FallbackEvent(
                        component="llm_base",
                        trigger="rate_limit",
                        action="model_fallback_blacklist",
                        details={
                            "from_model": m,
                            "to_model": available[idx + 1],
                            "blacklisted": sorted(_rate_limited_models),
                        },
                        severity="warning",
                    ))
                else:
                    logger.error(
                        "Rate limit (429) on %r — blacklisted; no more models to try", m,
                    )
            except LLMOverloadedError as exc:
                # Temporary: try next model for this call only (no blacklist).
                last_exc = exc
                if idx < len(available) - 1:
                    logger.warning(
                        "Overloaded (503/529) on %r — temporarily falling back to %r "
                        "(no blacklist); %d models remaining",
                        m, available[idx + 1], len(available) - idx - 1,
                    )
                    get_tracker().record(FallbackEvent(
                        component="llm_base",
                        trigger="overloaded",
                        action="model_fallback_transient",
                        details={
                            "from_model": m,
                            "to_model": available[idx + 1],
                        },
                        severity="warning",
                    ))
                else:
                    logger.error(
                        "Overloaded (503/529) on %r — no more models to try", m,
                    )
            # Non-rate-limit, non-overloaded LLMError propagates immediately

        raise last_exc  # type: ignore[misc]  # reached only when all models are exhausted

    @abstractmethod
    async def _generate_single(
        self,
        *,
        model: str,
        system: list[CacheableText],
        messages: list[dict[str, Any]],
        tools: list[ToolParam],
        tool_choice_name: Optional[str] = None,
        thinking: Optional[ThinkingConfig] = None,
        max_tokens: int = 2000,
        temperature: float = 1.0,
        response_schema: Optional[dict[str, Any]] = None,
    ) -> LLMResponse:
        """Single-model generate call. Implemented by each provider."""
        ...


class LLMError(Exception):
    """Raised when an LLM call fails after all retries are exhausted."""
    pass


class LLMRateLimitError(LLMError):
    """
    Raised when a call fails specifically due to a rate limit (HTTP 429 / quota
    exhaustion), after all per-model retries are exhausted.

    When model is passed as a list to generate(), this error triggers fallback
    to the next model AND permanently blacklists the model for the session.
    This is a subclass of LLMError so code that only catches LLMError is unaffected.
    """
    pass


class LLMOverloadedError(LLMError):
    """
    Raised when a call fails due to server overload (HTTP 503/529),
    after all per-model retries are exhausted.

    When model is passed as a list to generate(), this error triggers fallback
    to the next model WITHOUT blacklisting. The overloaded condition is transient
    — future calls should still try the original model first.
    """
    pass


class LLMMalformedToolError(LLMError):
    """
    Raised when a tool-use response is malformed: the model returned a tool
    call but its arguments are missing, truncated, or unparseable
    (e.g. Gemini MALFORMED_FUNCTION_CALL finish_reason).
    Subclass of LLMError so existing `except LLMError` clauses are unaffected.
    """
    pass


def sanitize_prompt_text(text: str) -> str:
    """
    Sanitize user-provided strings before embedding in tool-use prompts.

    Gemini's function-call parser is sensitive to backtick-quoted identifiers,
    null bytes, and certain control characters in the prompt.  This function
    normalises them without altering semantic content:
      1. Backtick-quoted tokens → single-quoted:  `col` → 'col'
      2. Null bytes → space
      3. Non-printable control chars (except \\n \\t) → space
      4. Double-quotes → single-quotes (prevents model from repeating them
         verbatim inside JSON string values, which would produce malformed JSON)
      5. All backslashes → space.
         SQL LIKE escape chars and Windows-style paths break JSON string encoding
         when the model copies them into the 'reason' field.  Replacing every
         backslash (including \\) is safe because these strings are only read by
         the model — they are never executed as SQL or parsed as JSON themselves.
    """
    if not text:
        return text
    text = _re.sub(r'`([^`]*)`', r"'\1'", text)
    text = text.replace('\x00', ' ')
    text = _re.sub(r'[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]', ' ', text)
    text = text.replace('"', "'")
    text = text.replace('\\', ' ')
    return text
