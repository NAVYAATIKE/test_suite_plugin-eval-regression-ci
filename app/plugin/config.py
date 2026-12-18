"""
Plugin configuration — env vars for the comparison + eval plugin.

.env keys:
  LLM_API_KEY / LLM_BASE_URL    default model (litellm proxy)
  COMPARE_HAIKU_MODEL            Bedrock model ID for second comparison model
  JUDGE_PROVIDER                 Judge provider (default: anthropic)
  JUDGE_MODEL                    Judge model (default: claude-sonnet-4-6)
  JUDGE_API_KEY                  Override API key (auto-resolved from provider if not set)
  ANTHROPIC_API_KEY / COHERE_API_KEY / GROQ_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY
"""

from __future__ import annotations

import os
import re

from app.core.config import settings


def _friendly_label(model: str, provider: str) -> str:
    if provider == "bedrock" or "bedrock" in model or model.startswith("arn:"):
        slug = model.split("/")[-1]
        slug = re.sub(r":\d+$", "", slug)
        slug = re.sub(r"^(?:global|us|eu|ap)\.", "", slug)
        slug = re.sub(r"^(?:anthropic|meta|amazon|mistral)\.", "", slug, count=1)
        slug = re.sub(r"-\d{8}", "", slug)
        return f"{slug.capitalize()} (Bedrock)"
    return f"{model} ({provider})"


def _env(key: str) -> str | None:
    return os.environ.get(key) or None


def _bedrock_litellm_id(raw: str) -> str:
    if raw.startswith("bedrock/"):
        return raw
    return f"bedrock/{raw}"


def _resolve_judge_api_key(provider: str) -> str | None:
    explicit = _env("JUDGE_API_KEY")
    if explicit:
        return explicit
    provider_key_map = {
        "anthropic": "ANTHROPIC_API_KEY",
        "cohere":    "COHERE_API_KEY",
        "groq":      "GROQ_API_KEY",
        "openai":    "OPENAI_API_KEY",
        "gemini":    "GEMINI_API_KEY",
    }
    env_var = provider_key_map.get(provider)
    return _env(env_var) if env_var else None


_judge_provider  = _env("JUDGE_PROVIDER")  or "anthropic"
_judge_model_raw = _env("JUDGE_MODEL")     or "claude-sonnet-4-6"
_judge_model     = _bedrock_litellm_id(_judge_model_raw) if _judge_provider == "bedrock" else _judge_model_raw

JUDGE_CONFIG: dict = {
    "provider": _judge_provider,
    "model":    _judge_model,
    "api_key":  _resolve_judge_api_key(_judge_provider),
    "api_base": _env("JUDGE_BASE_URL"),
}


PLUGIN_MODELS: list[dict] = [
    {
        "model":    settings.llm_model,
        "provider": settings.llm_provider,
        "label":    _friendly_label(settings.llm_model, settings.llm_provider),
        "api_key":  _env("LLM_API_KEY"),
        "api_base": _env("LLM_BASE_URL"),
    },
]

_haiku_raw = _env("COMPARE_HAIKU_MODEL")
if _haiku_raw:
    PLUGIN_MODELS.append({
        "model":    _bedrock_litellm_id(_haiku_raw),
        "provider": "bedrock",
        "label":    _friendly_label(_haiku_raw, "bedrock"),
        "api_key":  None,
        "api_base": None,
    })
