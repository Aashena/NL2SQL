"""
Google Gemini implementation of LLMClient.

Uses the google-genai SDK (install with: pip install -e ".[gemini]").
Features:
- Async calls via client.aio.models.generate_content
- Function calling (tool use) with forced tool selection
- Thinking mode via ThinkingConfig (Gemini 2.5+ models)
- Tenacity retry: 3 attempts, exponential backoff 2–30 seconds
- Context caching: CacheableText(cache=True) blocks are cached via the
  Gemini context caching API (requires ≥1,024 tokens; silently skipped if
  the model or content doesn't meet the threshold).
"""

import asyncio
import hashlib
import json as _json
import logging
import os
from typing import Any, Optional

from tenacity import (
    retry,
    retry_if_exception,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.llm.base import CacheableText, LLMClient, LLMError, LLMMalformedToolError, LLMOverloadedError, LLMRateLimitError, LLMResponse, ThinkingConfig, ToolParam
from src.monitoring.fallback_tracker import FallbackEvent, get_tracker

logger = logging.getLogger(__name__)

# Gemini context caching requires a minimum of 1024 tokens in the cached block.
# We use a conservative character-based proxy (~4 chars per token for English/SQL)
# to skip cache creation when the content is clearly below the threshold, avoiding
# a guaranteed 400 INVALID_ARGUMENT round-trip.
_GEMINI_MIN_CACHE_TOKENS = 1024
_CHARS_PER_TOKEN_ESTIMATE = 4


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if exc is a Gemini quota exhaustion / rate limit error."""
    try:
        from google.api_core.exceptions import ResourceExhausted  # type: ignore[import]
        if isinstance(exc, ResourceExhausted):
            return True
    except ImportError:
        pass
    s = str(exc).lower()
    return "resource_exhausted" in s or "429" in s or "quota" in s


def _is_overloaded_error(exc: Exception) -> bool:
    """Return True if exc is a Gemini 503 / service unavailable / overloaded error."""
    try:
        from google.api_core.exceptions import ServiceUnavailable  # type: ignore[import]
        if isinstance(exc, ServiceUnavailable):
            return True
    except ImportError:
        pass
    s = str(exc).lower()
    return "503" in s or "service unavailable" in s or "overloaded" in s


class GeminiClient(LLMClient):

    def __init__(self, api_key: str) -> None:
        try:
            from google import genai  # type: ignore[import]
            from google.genai import types as genai_types  # type: ignore[import]
            self._genai = genai
            # No HTTP-level read timeout — let asyncio.wait_for (the generator-level
            # timeout) be the sole deadline, avoiding CancelledError races at the
            # HTTP layer.  NOTE: HttpOptions.timeout is in MILLISECONDS.
            # 3_600_000 ms = 1 hour (effectively unbounded for any realistic call).
            self._client = genai.Client(
                api_key=api_key,
                http_options=genai_types.HttpOptions(timeout=3_600_000),
            )
        except ImportError as exc:
            raise ImportError(
                "google-genai is required for Gemini support. "
                "Install it with: pip install -e '.[gemini]'"
            ) from exc
        # Maps SHA256(model:cacheable_text) → Gemini cache name
        self._cache_store: dict[str, str] = {}
        # Lazy-initialized semaphore limiting concurrent calls (prevents rate limit errors)
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._max_concurrent = int(os.environ.get("GEMINI_MAX_CONCURRENT", "5"))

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
        from google.genai import types  # type: ignore[import]

        tool_defs = [_to_gemini_tool(t) for t in tools]
        contents = _to_gemini_contents(messages, types)

        # Only build tool_config when there are actual function declarations;
        # Gemini API rejects ToolConfig with mode=ANY and empty function_declarations.
        if tool_defs:
            tool_config = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY",
                    allowed_function_names=[tool_choice_name] if tool_choice_name else None,
                )
            )
        else:
            tool_config = None

        # --- Context caching logic ---
        cacheable_blocks = [b for b in system if b.cache]
        non_cacheable_blocks = [b for b in system if not b.cache]

        # Gemini API restriction: when cached_content is present in GenerateContent,
        # the request must NOT also set system_instruction, tools, or tool_config.
        # We can only safely use caching when:
        #   (a) all system blocks are cacheable (no non_cacheable_blocks) — avoids
        #       the system_instruction conflict
        #   (b) no explicit tools are needed — avoids the tools/tool_config conflict
        #   (c) response_schema is not set — JSON mode also conflicts with caching
        # Schema linker (has tools) and any mixed-block caller bypass caching here;
        # the fallback path below sends everything as a plain system_instruction.
        can_use_cache = (
            bool(cacheable_blocks)
            and not non_cacheable_blocks
            and not tool_defs
            and response_schema is None
        )

        cache_name: Optional[str] = None
        if can_use_cache:
            cacheable_text = "\n\n".join(b.text for b in cacheable_blocks)
            cache_key = hashlib.sha256(f"{model}:{cacheable_text}".encode()).hexdigest()

            if cache_key in self._cache_store:
                cache_name = self._cache_store[cache_key]
                logger.debug("Gemini context cache hit: %s", cache_name)
            else:
                # Pre-flight token estimate: skip cache creation entirely if the
                # content is clearly below Gemini's 1024-token minimum, avoiding
                # a guaranteed 400 INVALID_ARGUMENT round-trip.
                estimated_tokens = len(cacheable_text) // _CHARS_PER_TOKEN_ESTIMATE
                if estimated_tokens < _GEMINI_MIN_CACHE_TOKENS:
                    logger.debug(
                        "Gemini cache skipped: estimated tokens %d < %d minimum "
                        "(text len=%d chars) — proceeding without cache",
                        estimated_tokens,
                        _GEMINI_MIN_CACHE_TOKENS,
                        len(cacheable_text),
                    )
                else:
                    cache_name = await self._try_create_cache(model, cacheable_text)
                    if cache_name is not None:
                        self._cache_store[cache_key] = cache_name

        # --- Build tool/tool_config kwargs (omit entirely when no tools or JSON mode) ---
        # When response_schema is set, we use Gemini's native JSON mode (constrained
        # token decoding) instead of tool calling.  Tool defs and tool_config must be
        # absent in that case — the two modes are mutually exclusive in the Gemini API.
        tool_kwargs: dict = {
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if tool_defs and response_schema is None:
            tool_kwargs["tools"] = [types.Tool(function_declarations=tool_defs)]
            tool_kwargs["tool_config"] = tool_config

        # --- Build GenerateContentConfig ---
        if cache_name is not None:
            # can_use_cache guarantees: no non_cacheable_blocks, no tool_defs, no response_schema.
            # GenerateContent must only set cached_content — no system_instruction or tools.
            gen_config = types.GenerateContentConfig(
                cached_content=cache_name,
                max_output_tokens=max_tokens,
                temperature=temperature,
                **tool_kwargs,
            )
        else:
            # No cache (either bypass or cache creation failed): combine all system blocks
            # into a plain system_instruction alongside any tools.
            system_instruction = "\n\n".join(b.text for b in system)
            gen_config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                max_output_tokens=max_tokens,
                temperature=temperature,
                **tool_kwargs,
            )

        # --- Attach JSON mode when response_schema is provided ---
        # response_mime_type + response_schema enables Gemini's constrained token
        # decoding: the model can only emit tokens that form valid JSON matching
        # the schema.  MALFORMED_FUNCTION_CALL is impossible in this mode.
        if response_schema is not None:
            gen_config.response_mime_type = "application/json"
            gen_config.response_schema = _sanitize_schema_for_gemini(response_schema)

        if thinking and thinking.enabled:
            gen_config.thinking_config = types.ThinkingConfig(
                thinking_budget=thinking.budget_tokens,
                include_thoughts=True,
            )

        try:
            async with self._get_semaphore():
                raw = await self._call_with_retry(model=model, contents=contents, config=gen_config)
            parsed = _parse_response(raw)

            # Multi-step MAX_TOKENS retry: up to 3 escalations, each doubling max_tokens.
            # The old one-shot retry used min(max_tokens * 2, 8192), which was a no-op when
            # max_tokens was already 8192 (e.g. schema linker S2 calls). We now escalate
            # without an artificial cap so 8192 → 16384 → 32768 are all tried.
            _MAX_TOKEN_ESCALATIONS = 3
            _current_max = max_tokens
            for _attempt in range(_MAX_TOKEN_ESCALATIONS):
                if not (
                    parsed.text is None
                    and not parsed.tool_inputs
                    and "MAX_TOKENS" in str(parsed.finish_reason)
                ):
                    break
                _retry_max = _current_max * 2
                logger.warning(
                    "MAX_TOKENS hit with no output "
                    "(escalation %d/%d, max_tokens=%d → %d); retrying",
                    _attempt + 1,
                    _MAX_TOKEN_ESCALATIONS,
                    _current_max,
                    _retry_max,
                )
                get_tracker().record(FallbackEvent(
                    component="gemini_client",
                    trigger="max_tokens",
                    action="token_escalation",
                    details={
                        "model": model,
                        "escalation_attempt": _attempt + 1,
                        "from_max_tokens": _current_max,
                        "to_max_tokens": _retry_max,
                    },
                    severity="warning",
                ))
                _current_max = _retry_max
                gen_config.max_output_tokens = _current_max
                async with self._get_semaphore():
                    raw = await self._call_with_retry(model=model, contents=contents, config=gen_config)
                parsed = _parse_response(raw)

            # --- Normalize JSON mode response into tool_inputs[0] ---
            # When response_schema is set, Gemini returns the structured output as
            # plain text (valid JSON string) rather than a function_call part.
            # Normalize it into tool_inputs[0] so all callers access structured data
            # via response.tool_inputs[0] regardless of whether tools or JSON mode
            # was used.
            if response_schema is not None and not parsed.tool_inputs and parsed.text:
                try:
                    parsed = LLMResponse(
                        tool_inputs=[_json.loads(parsed.text)],
                        text=None,
                        thinking=parsed.thinking,
                        input_tokens=parsed.input_tokens,
                        output_tokens=parsed.output_tokens,
                        finish_reason=parsed.finish_reason,
                    )
                except _json.JSONDecodeError as exc:
                    raise LLMError(
                        f"Gemini JSON mode returned non-JSON text: {parsed.text!r}"
                    ) from exc

            return parsed
        except LLMError:
            raise
        except Exception as exc:
            if _is_rate_limit_error(exc):
                raise LLMRateLimitError(
                    f"Gemini rate limit after retries (model={model}): {exc}"
                ) from exc
            if _is_overloaded_error(exc):
                raise LLMOverloadedError(
                    f"Gemini overloaded after retries (model={model}): {exc}"
                ) from exc
            raise LLMError(f"Gemini API call failed after retries: {exc}") from exc

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Lazily create the concurrency semaphore (must be called from async context)."""
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._max_concurrent)
        return self._semaphore

    async def _try_create_cache(self, model: str, system_text: str) -> Optional[str]:
        """Try to create a Gemini context cache. Returns cache name on success, None on failure."""
        from google.genai import types  # type: ignore[import]
        try:
            cached = await self._client.aio.caches.create(
                model=model,
                config=types.CreateCachedContentConfig(
                    system_instruction=system_text,
                    ttl="3600s",
                ),
            )
            logger.debug("Created Gemini context cache: %s", cached.name)
            return cached.name
        except Exception as exc:
            # Common failures: too few tokens (< 1024), model doesn't support caching
            logger.debug("Gemini context caching failed (proceeding without cache): %s", exc)
            get_tracker().record(FallbackEvent(
                component="gemini_client",
                trigger="cache_creation_failure",
                action="plain_system_instruction",
                details={"model": model, "error": str(exc)},
                severity="warning",
            ))
            return None

    @retry(
        retry=retry_if_exception(lambda exc: not _is_rate_limit_error(exc)),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _call_with_retry(self, *, model: str, contents: Any, config: Any) -> Any:
        return await self._client.aio.models.generate_content(
            model=model, contents=contents, config=config
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_gemini_tool(t: ToolParam) -> dict[str, Any]:
    """Convert a ToolParam to a Gemini function_declaration dict.

    Gemini uses "parameters" where Anthropic uses "input_schema" — same JSON Schema object.
    Gemini's SDK validates schemas with Pydantic and rejects several standard JSON Schema
    keywords (oneOf, additionalProperties, const, minLength), so we sanitize them first.
    """
    return {
        "name": t.name,
        "description": t.description,
        "parameters": _sanitize_schema_for_gemini(t.input_schema),
    }


def _sanitize_schema_for_gemini(schema: Any) -> Any:
    """Recursively remove JSON Schema keywords unsupported by Gemini's SDK.

    Transformations applied:
      - ``oneOf``            → merge all variant ``properties`` into one permissive object
      - ``additionalProperties`` → removed (Gemini rejects it)
      - ``const: v``         → ``enum: [v]``  (Gemini only supports enum syntax)
      - ``minLength``        → removed
      - ``maxLength``        → removed
    """
    if not isinstance(schema, dict):
        return schema

    result: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "oneOf":
            # Merge all oneOf variants into a single permissive object schema so the
            # Gemini SDK sees a plain Schema object rather than an unsupported keyword.
            merged = _merge_one_of(value)
            result.update(merged)
        elif key in ("additionalProperties", "minLength", "maxLength"):
            pass  # unsupported — drop silently
        elif key == "const":
            result["enum"] = [value]
        elif isinstance(value, dict):
            result[key] = _sanitize_schema_for_gemini(value)
        elif isinstance(value, list):
            result[key] = [
                _sanitize_schema_for_gemini(item) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            result[key] = value

    return result


def _merge_one_of(variants: list[Any]) -> dict[str, Any]:
    """Merge a list of oneOf object schemas into a single permissive object schema.

    All properties from every variant are gathered into a single ``properties``
    dict.  No field is marked ``required`` in the merged schema — the LLM is
    guided by the tool description and system prompt instead.

    When the same property appears in multiple variants with different ``enum``
    values (e.g. ``test_type`` with ``const: "grain"`` / ``const: "null"`` / …),
    the enum lists are merged so Gemini knows all valid values are allowed.
    """
    if not variants:
        return {"type": "object"}

    merged_properties: dict[str, Any] = {}
    for variant in variants:
        if not isinstance(variant, dict):
            continue
        for prop_name, prop_schema in variant.get("properties", {}).items():
            sanitized = _sanitize_schema_for_gemini(prop_schema)
            if prop_name not in merged_properties:
                merged_properties[prop_name] = sanitized
            else:
                # When both schemas carry enum values (e.g. test_type with one const
                # value per variant), merge them so Gemini sees all legal values.
                existing = merged_properties[prop_name]
                new_enums = sanitized.get("enum", [])
                existing_enums = existing.get("enum", [])
                if new_enums and existing_enums:
                    merged_properties[prop_name] = {
                        **existing,
                        "enum": existing_enums + [v for v in new_enums if v not in existing_enums],
                    }

    # Propagate fields that are required in every variant (intersection).
    all_required: list[set[str]] = [
        set(v.get("required", [])) for v in variants if isinstance(v, dict)
    ]
    common_required = sorted(set.intersection(*all_required)) if all_required else []

    result: dict[str, Any] = {"type": "object"}
    if merged_properties:
        result["properties"] = merged_properties
    if common_required:
        result["required"] = common_required
    return result


def _to_gemini_contents(messages: list[dict[str, Any]], types: Any) -> list[Any]:
    """Convert standard messages list to Gemini Content objects."""
    role_map = {"user": "user", "assistant": "model"}
    result = []
    for msg in messages:
        role = role_map.get(msg["role"], "user")
        content = msg["content"]
        if isinstance(content, str):
            parts = [types.Part(text=content)]
        else:
            # Handle list-of-blocks format (e.g. tool result blocks)
            parts = [
                types.Part(text=b.get("text", ""))
                for b in content
                if b.get("type") == "text"
            ]
        result.append(types.Content(role=role, parts=parts))
    return result


def _parse_response(raw: Any) -> LLMResponse:
    from src.llm.base import LLMError  # avoid circular at module level

    tool_inputs: list[dict[str, Any]] = []
    text_parts: list[str] = []
    thinking_text: Optional[str] = None

    if not raw.candidates:
        raise LLMError("Gemini returned no candidates")

    candidate = raw.candidates[0]
    finish_reason = str(getattr(candidate, "finish_reason", "UNKNOWN"))

    # Detect MALFORMED_FUNCTION_CALL before checking content — the content field
    # is often None when this finish_reason is set, so we must check it first.
    # Retrying with the same prompt will not help; callers should simplify the schema.
    if "MALFORMED_FUNCTION_CALL" in finish_reason:
        get_tracker().record(FallbackEvent(
            component="gemini_client",
            trigger="malformed_function_call",
            action="raise_llm_malformed_tool_error",
            details={"finish_reason": finish_reason},
            severity="error",
        ))
        raise LLMMalformedToolError(
            f"Gemini returned MALFORMED_FUNCTION_CALL (finish_reason={finish_reason})"
        )

    if candidate.content is None:
        raise LLMError(
            f"Gemini candidate has no content (finish_reason={finish_reason})"
        )

    for part in (candidate.content.parts or []):
        if hasattr(part, "function_call") and part.function_call:
            # function_call.args is a MapComposite; convert to plain dict
            tool_inputs.append(dict(part.function_call.args))
        elif getattr(part, "thought", False):
            thinking_text = part.text
        elif part.text:
            text_parts.append(part.text)

    if not text_parts and not tool_inputs:
        safety_ratings = getattr(candidate, "safety_ratings", None)
        parts_summary = [
            (getattr(p, "thought", False), bool(getattr(p, "text", None)))
            for p in (candidate.content.parts or [])
        ]
        logger.warning(
            "Gemini response has no text or tool output: "
            "finish_reason=%s, safety_ratings=%s, parts(thought,has_text)=%s",
            finish_reason,
            safety_ratings,
            parts_summary,
        )

    return LLMResponse(
        tool_inputs=tool_inputs,
        text="\n".join(text_parts) or None,
        thinking=thinking_text,
        input_tokens=getattr(raw.usage_metadata, "prompt_token_count", 0) or 0,
        output_tokens=getattr(raw.usage_metadata, "candidates_token_count", 0) or 0,
        finish_reason=finish_reason,
    )
