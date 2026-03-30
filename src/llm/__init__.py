"""
LLM abstraction layer.

Usage:
    from src.llm import get_client, ToolParam, CacheableText, ThinkingConfig, LLMResponse

    client = get_client()
    response = await client.generate(
        model=settings.model_fast,
        system=[CacheableText(text="You are a SQL expert.", cache=True)],
        messages=[{"role": "user", "content": "..."}],
        tools=[ToolParam(name="...", description="...", input_schema={...})],
        tool_choice_name="...",
    )
    result = response.tool_inputs[0]  # dict with tool output

Provider is selected via LLM_PROVIDER env var ("anthropic", "gemini", or "mlx").
Model tier defaults are applied automatically; override with MODEL_FAST,
MODEL_POWERFUL, MODEL_REASONING env vars.
"""

from src.llm.base import (
    CacheableText,
    LLMClient,
    LLMError,
    LLMMalformedToolError,
    LLMOverloadedError,
    LLMRateLimitError,
    LLMResponse,
    ThinkingConfig,
    ToolParam,
    reset_rate_limited_models,
    sanitize_prompt_text,
)
from src.config.settings import settings


def get_client() -> LLMClient:
    """Return an LLMClient for the configured provider.

    Imports are lazy so that google-genai is not required when using Anthropic.
    """
    if settings.llm_provider == "anthropic":
        from src.llm.anthropic_client import AnthropicClient
        return AnthropicClient(api_key=settings.anthropic_api_key)
    elif settings.llm_provider == "gemini":
        from src.llm.gemini_client import GeminiClient
        return GeminiClient(api_key=settings.gemini_api_key)
    elif settings.llm_provider == "mlx":
        from src.llm.mlx_client import MLXClient
        return MLXClient(
            server_url=settings.mlx_server_url,
            model_name=settings.mlx_model_name,
        )
    else:
        raise ValueError(
            f"Unknown LLM provider: {settings.llm_provider!r}. "
            "Set LLM_PROVIDER=anthropic, LLM_PROVIDER=gemini, or LLM_PROVIDER=mlx in .env"
        )


__all__ = [
    "get_client",
    "LLMClient",
    "LLMResponse",
    "LLMError",
    "LLMMalformedToolError",
    "LLMOverloadedError",
    "LLMRateLimitError",
    "ToolParam",
    "CacheableText",
    "ThinkingConfig",
    "reset_rate_limited_models",
    "sanitize_prompt_text",
]
