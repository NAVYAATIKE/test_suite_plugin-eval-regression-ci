# app/plugin/eval_service.py
import json
from collections import defaultdict

import litellm

from app.core.logging import get_app_logger
from app.plugin.config import JUDGE_CONFIG
from app.plugin import eval_store
from app.plugin.schemas import (
    AgentMetricScore,
    AgentMetricsRequest,
    AgentMetricsResponse,
    BatchEvalRequest,
    BatchEvalResponse,
    BatchEvalSummary,
    EvalInput,
    EvalRequest,
    EvalResponse,
    EvalScore,
    SpanScore,
    SpanScoringRequest,
    SpanScoringResponse,
)

logger = get_app_logger().bind(service_module="eval_plugin")


# ── LLM Judge system prompt — RAGAS (reference-free and reference-based) ──────
# Step 1: judge derives task-specific metrics from the agent system prompt.
# Step 2: judge scores each response on those metrics.

_JUDGE_SYSTEM = """You are a strict, calibrated LLM evaluator. You work in two steps.

STEP 1 — DERIVE METRICS:
Read the Agent System Prompt (if provided) and the user question, then choose 3-4 scoring metrics
that best reflect what matters for THIS specific agent and task.

Rules for choosing metrics:
- If Agent System Prompt is provided: metrics must reflect what the agent is supposed to do well
- If a Reference Answer is provided: always include "correctness" (matches reference approach/facts)
  and "faithfulness" (no unsupported additions)
- If no Reference Answer: always include "relevance" and at least one domain-specific metric
- Keep names lowercase with underscores, e.g. sql_accuracy, template_match, disambiguation_handling

Examples:
  SQL query assistant + reference  → ["correctness", "sql_accuracy", "completeness", "faithfulness"]
  SQL query assistant, no ref      → ["query_relevance", "sql_accuracy", "disambiguation_handling", "completeness"]
  General QA, no ref               → ["relevance", "depth", "completeness", "clarity"]
  Customer support + reference     → ["correctness", "tone", "completeness", "faithfulness"]

STEP 2 — SCORE EACH RESPONSE:
Score 0-10 on every derived metric.

SCORING SCALE:
  9-10 = Exceptional  |  7-8 = Good  |  5-6 = Adequate  |  3-4 = Poor  |  0-2 = Failing

STRICT RULES:
1. Scores MUST differ between responses — identical scores only if responses are genuinely equal
2. At least one response must score ≤5 on a metric when a weaker response exists
3. At least one response must score ≥8 on a metric when a stronger response exists
4. If a response skips a step the reference includes → correctness ≤5
5. If a response adds claims the reference does not support → faithfulness ≤5
6. Rationale must cite a specific element from the response or reference — no generic statements

Also score each individual tool/skill call per model (0-10):
- 9-10: Right tool, correct args, output makes sense
- 5-6 : Questionable tool choice or imprecise args
- 0-4 : Wrong tool or clearly incorrect args

Return ONLY valid JSON, no markdown, no prose outside the JSON:
{
  "metrics": ["metric1", "metric2", "metric3"],
  "scores": [
    {
      "label": "<label>",
      "metric1": <int 0-10>, "metric2": <int 0-10>, "metric3": <int 0-10>,
      "rationale": "<specific sentence>",
      "suggestion": "<one actionable fix if any metric is below 7, else empty string>",
      "spans": [{"name": "<tool_name>", "score": <int 0-10>, "rationale": "<10 words max>"}]
    }
  ]
}"""


# ── Agent Metrics system prompt ───────────────────────────────────────────────

_AGENT_METRICS_SYSTEM = """You are a strict, calibrated evaluator of AI agent workflows. You work in two steps.

STEP 1 — DERIVE DIMENSIONS:
Read the Agent System Prompt and derive exactly 3 scoring dimensions for this agent's role.

Rules:
- Always include one dimension measuring goal achievement (e.g., goal_accuracy, task_completion)
- Always include one dimension measuring tool usage (e.g., tool_call_accuracy, correct_tool_sequence)
- Add one domain-specific dimension (e.g., template_match_precision, policy_adherence, sql_accuracy)
- Keep names lowercase with underscores

STEP 2 — SCORE EACH AGENT:
Score 0-10 on every dimension using the full workflow trace (tool calls + outputs + final response).

SCORING SCALE:
  9-10 = Exceptional  |  7-8 = Good  |  5-6 = Adequate  |  3-4 = Poor  |  0-2 = Failing

STRICT RULES:
1. Scores MUST differ between agents if their execution quality differs
2. Missing a required tool call → tool dimension ≤6
3. Wrong or incomplete final answer → goal dimension ≤6
4. If Reference Answer is provided: compare final response against it for goal scoring
5. Rationale must cite a specific tool call, output, or step — no generic statements

Also score each individual tool/skill call per agent (0-10):
- 9-10: Right tool, correct args, output makes sense
- 5-6 : Questionable tool choice or imprecise args
- 0-4 : Wrong tool or clearly incorrect args

Return ONLY valid JSON, no markdown, no prose outside the JSON:
{
  "metrics": ["dim1", "dim2", "dim3"],
  "scores": [
    {
      "label": "<label>",
      "dim1": <int 0-10>, "dim2": <int 0-10>, "dim3": <int 0-10>,
      "rationale": "<specific sentence>",
      "suggestion": "<one actionable fix if any dimension is below 7, else empty string>",
      "spans": [{"name": "<tool_name>", "score": <int 0-10>, "rationale": "<10 words max>"}]
    }
  ]
}"""


# ── LiteLLM helpers ───────────────────────────────────────────────────────────

def _litellm_kwargs(max_tokens: int = 800) -> dict:
    provider = JUDGE_CONFIG["provider"]
    model = JUDGE_CONFIG["model"]
    if provider not in ("openai", "anthropic", "bedrock") and "/" not in model:
        model = f"{provider}/{model}"
    kwargs: dict = {
        "model": model,
        "custom_llm_provider": provider,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if provider != "bedrock":
        if JUDGE_CONFIG.get("api_key"):
            kwargs["api_key"] = JUDGE_CONFIG["api_key"]
        if JUDGE_CONFIG.get("api_base"):
            kwargs["api_base"] = JUDGE_CONFIG["api_base"]
    return kwargs


def _extract_content(result) -> str:
    """Safely extract text from a litellm response — handles None and content-block lists."""
    msg = result.choices[0].message
    content = msg.content
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        for block in content:
            text = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
            if text:
                return str(text).strip()
    raise ValueError(f"Judge returned empty content (model={result.model})")


def _parse_json_response(raw: str) -> dict:
    """Strip markdown fences and parse JSON. Falls back to regex extraction if model adds prose."""
    import re as _re
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try extracting just the JSON object
        m = _re.search(r'\{[\s\S]*\}', text)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
        # Last resort: strip spans arrays which are most likely to have syntax errors
        # and try parsing without them
        try:
            cleaned = _re.sub(r'"spans"\s*:\s*\[[\s\S]*?\](?=\s*[,}])', '"spans": []', text)
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
        raise


def _match_label(judge_label: str, label_set: set[str]) -> str | None:
    """Match judge-returned label — exact first, then case-insensitive, then partial."""
    if judge_label in label_set:
        return judge_label
    jl = judge_label.lower().strip()
    for label in label_set:
        if label.lower() == jl:
            return label
    for label in label_set:
        if jl in label.lower() or label.lower() in jl:
            return label
    return None


def _zero_scores(responses: list[EvalInput], error: str) -> list[EvalScore]:
    return [EvalScore(label=e.label, metrics={}, error=error) for e in responses]


# ── User message builders ─────────────────────────────────────────────────────

def _build_free_user_message(
    query: str, responses: list[EvalInput], system_prompt: str | None = None
) -> str:
    parts = []
    if system_prompt:
        parts.append(f"Agent System Prompt:\n{system_prompt}\n")
    parts.append(f"Question: {query}\n")
    for entry in responses:
        block = f"Response ({entry.label}):\n{entry.content}"
        if entry.execution_context:
            block += f"\n\nTool/Skill Calls & Outputs ({entry.label}):\n{entry.execution_context}"
        parts.append(block)
    return "\n\n".join(parts)


def _build_ref_user_message(
    query: str, reference: str, responses: list[EvalInput], system_prompt: str | None = None
) -> str:
    parts = []
    if system_prompt:
        parts.append(f"Agent System Prompt:\n{system_prompt}\n")
    parts.append(f"Question: {query}\n")
    parts.append(f"Reference Answer:\n{reference}\n")
    for entry in responses:
        block = f"Response ({entry.label}):\n{entry.content}"
        if entry.execution_context:
            block += f"\n\nTool/Skill Calls & Outputs ({entry.label}):\n{entry.execution_context}"
        parts.append(block)
    return "\n\n".join(parts)


def _build_agent_metrics_user_message(request: AgentMetricsRequest) -> str:
    lines = [f"User Query: {request.query}"]
    if request.reference:
        lines.append(f"\nReference Answer (correct/expected):\n{request.reference}")
    if request.agent_system_prompt:
        lines.append(f"\nAgent System Prompt:\n{request.agent_system_prompt}")
    lines.append("")

    for entry in request.responses:
        lines.append(f"=== Agent: {entry.label} ===")
        lines.append(f"Final Response:\n{entry.final_response or '(no response)'}")

        if entry.tool_calls:
            lines.append(f"\nTool/Skill Calls ({len(entry.tool_calls)}):")
            for i, tc in enumerate(entry.tool_calls, 1):
                args = f" | Args: {tc.args_preview}" if tc.args_preview else ""
                lines.append(f"  {i}. {tc.name}{args}")
        else:
            lines.append("\nTool/Skill Calls: None")

        if entry.tool_outputs:
            lines.append(f"\nTool Outputs ({len(entry.tool_outputs)}):")
            for i, to in enumerate(entry.tool_outputs, 1):
                preview = f" → {to.content_preview}" if to.content_preview else ""
                lines.append(f"  {i}. {to.name or 'result'}{preview}")

        lines.append("")

    return "\n".join(lines)


# ── Public API — LLM Judge ────────────────────────────────────────────────────

async def score_responses(request: EvalRequest) -> EvalResponse:
    """
    1 LiteLLM call. Judge auto-derives task-specific metrics from the agent system prompt,
    then scores each response on those metrics. Works for both reference-free and reference-based.
    """
    has_ref = bool(request.reference and request.reference.strip())
    logger.info(
        f"Eval: {len(request.responses)} response(s), "
        f"mode={'reference-based' if has_ref else 'reference-free'}, "
        f"system_prompt={'set' if request.agent_system_prompt else 'unset'}, "
        f"judge={JUDGE_CONFIG['provider']}/{JUDGE_CONFIG['model']}, "
        f"query='{request.query[:60]}'"
    )

    if not request.responses:
        return EvalResponse(query=request.query, scores=[])

    user_msg = (
        _build_ref_user_message(request.query, request.reference, request.responses, request.agent_system_prompt)
        if has_ref else
        _build_free_user_message(request.query, request.responses, request.agent_system_prompt)
    )

    try:
        result = await litellm.acompletion(
            **_litellm_kwargs(max_tokens=2500),
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
        )
        raw = _extract_content(result)
        parsed = _parse_json_response(raw)

        derived_metrics: list[str] = parsed.get("metrics", [])
        label_set = {e.label for e in request.responses}
        scores: list[EvalScore] = []

        threshold = 7
        for item in parsed.get("scores", []):
            matched = _match_label(item.get("label", ""), label_set)
            if not matched:
                continue
            metric_scores = {
                k: int(v) for k, v in item.items()
                if k not in ("label", "rationale", "suggestion", "spans") and isinstance(v, (int, float))
            }
            failed = [k for k, v in metric_scores.items() if v < threshold]
            overall = round(sum(metric_scores.values()) / len(metric_scores), 1) if metric_scores else 0.0
            span_scores = [
                SpanScore(
                    name=s.get("name", ""),
                    score=max(0, min(10, int(s.get("score", 5)))),
                    passed=int(s.get("score", 5)) >= 7,
                    rationale=str(s.get("rationale", "")),
                )
                for s in item.get("spans", [])
            ]
            scores.append(EvalScore(
                label=matched,
                metrics=metric_scores,
                overall_score=overall,
                rationale=str(item.get("rationale", "")),
                suggestion=str(item.get("suggestion", "")),
                passed=len(failed) == 0,
                failed_metrics=failed,
                span_scores=span_scores,
            ))

        scored_labels = {s.label for s in scores}
        for entry in request.responses:
            if entry.label not in scored_labels:
                scores.append(EvalScore(label=entry.label, metrics={}, error="Judge did not return a score for this response"))

    except Exception as exc:
        logger.warning(f"Judge call failed: {exc}")
        return EvalResponse(
            query=request.query,
            derived_metrics=derived_metrics,
            threshold=7, pass_rate=0.0,
            scores=_zero_scores(request.responses, str(exc)),
        )

    valid = [s for s in scores if not s.error]
    pass_rate = round(sum(1 for s in valid if s.passed) / len(valid), 3) if valid else 0.0

    resp_map = {r.label: r.content for r in request.responses}
    for s in valid:
        eval_store.save({
            "type": "ragas",
            "query": request.query,
            "label": s.label,
            "skill_version": request.skill_version,
            "metrics": s.metrics,
            "overall_score": s.overall_score,
            "passed": s.passed,
            "failed_metrics": s.failed_metrics,
            "rationale": s.rationale,
            "suggestion": s.suggestion,
            "final_response": resp_map.get(s.label, "")[:3000],
        })

    return EvalResponse(
        query=request.query,
        derived_metrics=derived_metrics,
        threshold=7,
        pass_rate=pass_rate,
        skill_version=request.skill_version,
        scores=scores,
    )


# ── Public API — Agent Metrics ────────────────────────────────────────────────

async def score_agent_metrics(request: AgentMetricsRequest) -> AgentMetricsResponse:
    """
    1 LiteLLM call. Judge auto-derives 3 dimensions from the agent system prompt,
    then scores each agent's workflow on those dimensions.
    """
    logger.info(
        f"Agent metrics: {len(request.responses)} response(s), "
        f"system_prompt={'set' if request.agent_system_prompt else 'unset'}, "
        f"judge={JUDGE_CONFIG['provider']}/{JUDGE_CONFIG['model']}, "
        f"query='{request.query[:60]}'"
    )

    if not request.responses:
        return AgentMetricsResponse(query=request.query, scores=[])

    try:
        result = await litellm.acompletion(
            **_litellm_kwargs(max_tokens=2500),
            messages=[
                {"role": "system", "content": _AGENT_METRICS_SYSTEM},
                {"role": "user",   "content": _build_agent_metrics_user_message(request)},
            ],
        )
        raw = _extract_content(result)
        parsed = _parse_json_response(raw)

        derived_metrics: list[str] = parsed.get("metrics", [])
        label_set = {e.label for e in request.responses}
        scores: list[AgentMetricScore] = []

        threshold = 7
        for item in parsed.get("scores", []):
            matched = _match_label(item.get("label", ""), label_set)
            if not matched:
                continue
            metric_scores = {
                k: int(v) for k, v in item.items()
                if k not in ("label", "rationale", "suggestion", "spans") and isinstance(v, (int, float))
            }
            failed = [k for k, v in metric_scores.items() if v < threshold]
            overall = round(sum(metric_scores.values()) / len(metric_scores), 1) if metric_scores else 0.0
            span_scores = [
                SpanScore(
                    name=s.get("name", ""),
                    score=max(0, min(10, int(s.get("score", 5)))),
                    passed=int(s.get("score", 5)) >= 7,
                    rationale=str(s.get("rationale", "")),
                )
                for s in item.get("spans", [])
            ]
            scores.append(AgentMetricScore(
                label=matched,
                metrics=metric_scores,
                overall_score=overall,
                rationale=str(item.get("rationale", "")),
                suggestion=str(item.get("suggestion", "")),
                passed=len(failed) == 0,
                failed_metrics=failed,
                span_scores=span_scores,
            ))

        scored = {s.label for s in scores}
        for entry in request.responses:
            if entry.label not in scored:
                scores.append(AgentMetricScore(label=entry.label, metrics={}, error="Judge did not return a score for this response"))

    except Exception as exc:
        logger.error(f"Agent metrics judge call failed: {exc}")
        derived_metrics = []
        scores = [AgentMetricScore(label=e.label, metrics={}, error=str(exc)) for e in request.responses]

    valid = [s for s in scores if not s.error]
    pass_rate = round(sum(1 for s in valid if s.passed) / len(valid), 3) if valid else 0.0

    resp_map = {r.label: r.final_response for r in request.responses}
    for s in valid:
        eval_store.save({
            "type": "agent_metrics",
            "query": request.query,
            "label": s.label,
            "skill_version": request.skill_version,
            "metrics": s.metrics,
            "overall_score": s.overall_score,
            "passed": s.passed,
            "failed_metrics": s.failed_metrics,
            "rationale": s.rationale,
            "suggestion": s.suggestion,
            "final_response": resp_map.get(s.label, "")[:3000],
        })

    return AgentMetricsResponse(
        query=request.query,
        derived_metrics=derived_metrics,
        threshold=7,
        pass_rate=pass_rate,
        skill_version=request.skill_version,
        scores=scores,
    )


# ── Public API — Batch Eval (golden dataset replay) ───────────────────────────

async def batch_score_responses(request: BatchEvalRequest) -> BatchEvalResponse:
    """
    Score an entire golden dataset in one call.
    Each item is scored independently. Returns per-query results + aggregate summary.
    Ideal for RLM to replay full golden dataset and get pass/fail verdict per skill version.
    """
    logger.info(
        f"Batch eval: {len(request.items)} queries, "
        f"skill_version={request.skill_version}, "
        f"system_prompt={'set' if request.agent_system_prompt else 'unset'}"
    )

    results: list[EvalResponse] = []
    for item in request.items:
        req = EvalRequest(
            query=item.query,
            responses=item.responses,
            reference=item.reference,
            agent_system_prompt=request.agent_system_prompt,
            skill_version=request.skill_version,
        )
        result = await score_responses(req)
        results.append(result)

    # Aggregate
    all_scores = [s for r in results for s in r.scores if not s.error]
    total = len(results)
    passed_queries = sum(1 for r in results if all(s.passed for s in r.scores if not s.error))
    failed_queries = total - passed_queries
    pass_rate = round(passed_queries / total, 3) if total else 0.0

    avg_overall = round(sum(s.overall_score for s in all_scores) / len(all_scores), 2) if all_scores else 0.0

    metric_sums: dict[str, list[float]] = defaultdict(list)
    for s in all_scores:
        for k, v in s.metrics.items():
            metric_sums[k].append(v)
    avg_scores = {k: round(sum(v) / len(v), 2) for k, v in metric_sums.items()}

    derived = results[0].derived_metrics if results else []

    summary = BatchEvalSummary(
        total_queries=total,
        passed=passed_queries,
        failed=failed_queries,
        pass_rate=pass_rate,
        avg_overall_score=avg_overall,
        avg_scores=avg_scores,
        derived_metrics=derived,
    )

    return BatchEvalResponse(
        skill_version=request.skill_version,
        summary=summary,
        results=results,
    )


# ── Public API — Span-level evaluation ───────────────────────────────────────

_SPAN_JUDGE_SYSTEM = """You are evaluating individual tool/skill calls made by an AI agent.

For EACH tool call, score 0-10:
- 9-10: Right tool, correct args, output makes sense
- 7-8 : Right tool, minor arg issues or unexpected output
- 5-6 : Questionable tool choice or imprecise args
- 3-4 : Wrong tool or clearly incorrect args
- 0-2 : Completely wrong or harmful call

RULES:
1. Use the agent system prompt to understand which tools should be called and when
2. Scores MUST differ if tool calls have different quality
3. Rationale must cite the specific tool name, args, or output

Return ONLY valid JSON:
{"spans": [{"name": "<tool_name>", "score": <int 0-10>, "rationale": "<specific sentence>"}]}"""


async def score_spans(request: SpanScoringRequest) -> SpanScoringResponse:
    """Score each tool/skill call individually — one LiteLLM call for all spans."""
    if not request.spans:
        return SpanScoringResponse(scores=[])

    lines = [f"User Query: {request.query}"]
    if request.agent_system_prompt:
        lines.append(f"\nAgent System Prompt:\n{request.agent_system_prompt}")
    lines.append("\nTool/Skill Calls to Evaluate:")
    for i, span in enumerate(request.spans, 1):
        lines.append(f"\n{i}. Tool: {span.name}")
        if span.args_preview:
            lines.append(f"   Args: {span.args_preview[:200]}")
        if span.output_preview:
            lines.append(f"   Output: {span.output_preview[:200]}")

    user_msg = "\n".join(lines)
    logger.info(f"Span eval: {len(request.spans)} spans, query='{request.query[:60]}'")

    try:
        result = await litellm.acompletion(
            **_litellm_kwargs(max_tokens=600),
            messages=[
                {"role": "system", "content": _SPAN_JUDGE_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
        )
        raw    = _extract_content(result)
        parsed = _parse_json_response(raw)

        name_set = {s.name for s in request.spans}
        scores: list[SpanScore] = []
        for item in parsed.get("spans", []):
            name    = item.get("name", "")
            matched = _match_label(name, name_set) or name
            score   = max(0, min(10, int(item.get("score", 5))))
            scores.append(SpanScore(
                name=matched,
                score=score,
                passed=score >= 7,
                rationale=str(item.get("rationale", "")),
            ))

        scored = {s.name for s in scores}
        for span in request.spans:
            if span.name not in scored:
                scores.append(SpanScore(name=span.name, score=5, passed=True, rationale=""))

    except Exception as exc:
        logger.error(f"Span judge failed: {exc}")
        scores = [SpanScore(name=s.name, score=0, passed=False, rationale=str(exc)) for s in request.spans]

    return SpanScoringResponse(scores=scores)
