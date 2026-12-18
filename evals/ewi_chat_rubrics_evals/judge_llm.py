"""
Standalone LiteLLM judge for eval metrics. Configured via JUDGE_MODEL / AWS_REGION.
JUDGE_MODEL can be a bare Bedrock model ID, prefixed (bedrock/...), or a full ARN.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

logger = logging.getLogger(__name__)

_cached_judge_fn: Callable[[str], str] | None = None


def _litellm_model(model: str) -> str:
    if model.startswith("arn:aws:") or model.startswith("bedrock/"):
        return model
    return f"bedrock/{model}"


def get_default_judge_fn() -> Callable[[str], str]:
    global _cached_judge_fn  # noqa: PLW0603
    if _cached_judge_fn is not None:
        return _cached_judge_fn

    import litellm

    raw_model = (os.environ.get("JUDGE_MODEL") or "").strip()
    if not raw_model:
        raise RuntimeError("JUDGE_MODEL is not set. Set it in .env to a Bedrock model ID.")

    region = (os.environ.get("AWS_REGION") or "us-east-1").strip()
    litellm_model = _litellm_model(raw_model)

    def judge_fn(prompt: str) -> str:
        logger.debug("[judge_llm] Prompt (first 300 chars): %s", prompt[:300])
        response = litellm.completion(
            model=litellm_model,
            messages=[
                {"role": "system", "content": 'You are a hallucination detection expert evaluating an early-warning banking analyst agent. This agent\'s own rules REQUIRE it to translate raw KPI IDs (KPI-001..KPI-021) into fixed human-readable names, use the standard severity ordering CRITICAL > RED > AMBER > GREEN, state each KPI\'s known unit (percent/days/count/ratio), and convert raw RUN_DATE values into calendar dates -- these are fixed catalog/domain facts the agent is required to apply, not claims it invented from nothing. Do NOT flag a KPI name, tier label, unit framing, or date conversion as hallucinated merely because the tool-call context you were given only shows the raw id/value and not the mapping -- only flag it if it is actually INCONSISTENT with the raw id/value shown (e.g. the wrong name for that id, or a date that doesn\'t correspond to that value). You must respond with ONLY a valid JSON object matching this exact schema: {"score": <float 0.0-1.0>, "passed": <true or false>, "reason": "<string>", "hallucinated_claims": [<list of strings>]}. No prose, no markdown, no text before or after the JSON object.'},
                {"role": "user", "content": prompt},
            ],
            # The judge model reasons through each claim step-by-step before
            # emitting the JSON verdict, regardless of the "no prose" system
            # instruction above — verified empirically: 512 tokens truncated
            # the response before the JSON ever appeared, on a modest 6-row
            # table, making every call fail with a parse error unrelated to
            # whether the answer actually hallucinated. 2048 gives enough
            # headroom for the reasoning AND the JSON on realistically-sized
            # portfolio tables.
            max_tokens=2048,
            aws_region_name=region,
        )
        raw = response.choices[0].message.content or ""
        logger.info("[judge_llm] Raw LLM response: %s", raw)
        return raw

    _cached_judge_fn = judge_fn
    return judge_fn
