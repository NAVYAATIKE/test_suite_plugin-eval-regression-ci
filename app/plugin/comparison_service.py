# app/plugin/comparison_service.py
"""
Full-workflow LLM comparison service.

ROOT CAUSE FIX (v2):
  BaseAgent.run() calls _save_agent_state() after every chunk.
  _save_agent_state() calls agent_protocol_manager.update_thread(thread_id, ...)
  which raises an error for comparison thread IDs (not real Agent Protocol threads).
  That exception is caught by BaseAgent.run(), which yields an error chunk and stops.

FIX:
  Bypass BaseAgent.run() entirely. Call compiled_graph.astream() directly.
  This runs the FULL LangGraph workflow (all nodes, same system prompts, same middleware,
  same checkpointer) without triggering the PocketBase thread-save that breaks comparison runs.

For each model:
  1. Fetch agent class from registry
  2. Patch ClassVar config with new LLMConfig (same generation params, different model/provider)
  3. Instantiate fresh agent — triggers build_graph() → new LLM service created
  4. Restore original ClassVar immediately (synchronous, no await = asyncio-safe)
  5. Call compiled_graph.astream() directly with a comparison-scoped thread_id
  6. Collect raw node outputs, extract AIMessage usage_metadata per step
  7. Aggregate total tokens, cost, latency across all workflow steps
"""

import asyncio
import time
import uuid
from typing import Any

import litellm

litellm.drop_params = True  # silently drop unsupported params (e.g. temperature for Opus 4.7+)

# Per-agent-class lock — protects the ClassVar patch during parallel runs
_agent_patch_locks: dict[str, asyncio.Lock] = {}
from app.agents.registry import agent_registry
from app.core.logging import get_app_logger
from app.plugin.schemas import (
    BatchCompareRequest,
    BatchCompareResponse,
    BatchModelAggregate,
    CompareRequest,
    CompareResponse,
    CompareSummary,
    ModelConfig,
    ModelResult,
    ToolCallInfo,
    ToolOutputInfo,
    TraceStep,
)
from app.schemas.llm import LLMConfig
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph, RunnableConfig

logger = get_app_logger().bind(service_module="comparison_plugin")


# ---------------------------------------------------------------------------
# Token counting helper
# ---------------------------------------------------------------------------

def _count_query_tokens(query: str, model_str: str, provider: str) -> int:
    """
    Count tokens in the user query text using litellm.token_counter.
    Falls back to a rough word-based estimate on failure.
    """
    try:
        if provider and provider not in ("openai", "bedrock"):
            full_model = f"{provider}/{model_str}" if not model_str.startswith(f"{provider}/") else model_str
        else:
            full_model = model_str
        return litellm.token_counter(model=full_model, text=query)
    except Exception:
        # ~1.3 tokens per word as rough fallback
        return max(1, int(len(query.split()) * 1.3))


# ---------------------------------------------------------------------------
# Cost calculation
# ---------------------------------------------------------------------------

def _calculate_cost(model_str: str, provider: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate USD cost via litellm.cost_per_token. Returns 0.0 on any failure."""
    if input_tokens == 0 and output_tokens == 0:
        return 0.0
    try:
        # Build the model string litellm understands (e.g. "groq/llama-3.1-8b-instant")
        if provider and provider != "openai":
            if not model_str.startswith(f"{provider}/"):
                full_model = f"{provider}/{model_str}"
            else:
                full_model = model_str
        else:
            full_model = model_str

        prompt_cost, completion_cost = litellm.cost_per_token(
            model=full_model,
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
        )
        return float(prompt_cost or 0.0) + float(completion_cost or 0.0)
    except Exception as e:
        logger.debug(f"cost_per_token failed for '{model_str}': {e}")
        return 0.0


# ---------------------------------------------------------------------------
# Usage metadata extraction (handles dict, TypedDict, and dataclass formats)
# ---------------------------------------------------------------------------

def _get_usage(msg: AIMessage) -> tuple[int, int]:
    """
    Return (input_tokens, output_tokens) from an AIMessage.

    Checks three locations in order because providers store usage differently:
      1. usage_metadata (LangChain standard — bedrock, openai, anthropic, groq)
      2. response_metadata.token_usage / .usage (openai-compat, groq, mistral)
      3. response_metadata.usage_metadata (Gemini raw API response)
    """
    # ── 1. LangChain standard usage_metadata ───────────────────────────────
    usage = getattr(msg, "usage_metadata", None)
    if usage:
        if isinstance(usage, dict):
            inp = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        else:
            inp = int(getattr(usage, "input_tokens", None) or 0)
            out = int(getattr(usage, "output_tokens", None) or 0)
        if inp or out:
            return inp, out

    # ── 2 & 3. Raw response_metadata fallback ──────────────────────────────
    meta = getattr(msg, "response_metadata", None) or {}
    if isinstance(meta, dict):
        # OpenAI-compatible providers (groq, mistral, together, etc.)
        tu = meta.get("token_usage") or meta.get("usage") or {}
        if tu:
            inp = int(tu.get("prompt_tokens") or tu.get("input_tokens") or 0)
            out = int(tu.get("completion_tokens") or tu.get("output_tokens") or 0)
            if inp or out:
                return inp, out

        # Gemini: response_metadata.usage_metadata.{prompt_token_count, candidates_token_count}
        gu = meta.get("usage_metadata") or {}
        if gu:
            inp = int(gu.get("prompt_token_count") or 0)
            out = int(gu.get("candidates_token_count") or 0)
            if inp or out:
                return inp, out

    return 0, 0


def _get_content(msg: AIMessage) -> str:
    """Return string content from an AIMessage (handles str or list content)."""
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Multi-modal: extract text parts
        parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
        return " ".join(parts).strip()
    return str(content)


# ---------------------------------------------------------------------------
# Metrics extraction from raw astream chunks
# ---------------------------------------------------------------------------

def _extract_metrics(
    raw_chunks: list[dict[str, Any]],
    model_str: str,
    provider: str,
    user_query_tokens: int = 0,
) -> tuple[int, int, int, int, float, str, list[TraceStep]]:
    """
    Walk the raw LangGraph node outputs and extract:
      system_prompt_tokens, user_input_tokens,
      total_input_tokens, total_output_tokens, total_cost_usd,
      final_response (last non-empty AI message), traces (per step)

    Tool-call steps (ToolMessage chunks) produce is_tool_node=True TraceSteps
    with zero tokens but populated tool_outputs for UI display.

    system_prompt_tokens = first_step_input_tokens - user_query_tokens
    """
    total_input = 0
    total_output = 0
    total_cost = 0.0
    final_response = ""
    traces: list[TraceStep] = []
    first_step_input: int | None = None
    last_output = 0

    for chunk in raw_chunks:
        node_name: str = chunk.get("_node_name", "step")
        latency_ms: float = chunk.get("_latency_ms", 0.0)
        messages: list = chunk.get("messages", [])

        # Separate AIMessages from ToolMessages in this chunk
        ai_msgs: list[AIMessage] = []
        tool_msgs: list[ToolMessage] = []
        for msg in messages:
            if isinstance(msg, AIMessage):
                ai_msgs.append(msg)
            elif isinstance(msg, ToolMessage):
                tool_msgs.append(msg)

        # ── Tool-execution node (only ToolMessages, no LLM call) ────────────
        if tool_msgs and not ai_msgs:
            tool_outputs = []
            for m in tool_msgs:
                full_content = _get_content(m)
                tool_name = getattr(m, "name", "") or ""
                logger.debug(f"[TOOL OUTPUT] name={tool_name!r} content_len={len(full_content)}")
                tool_outputs.append(ToolOutputInfo(
                    name=tool_name,
                    content_preview=full_content,
                    tool_call_id=getattr(m, "tool_call_id", "") or "",
                ))
            traces.append(TraceStep(
                node_name=node_name,
                latency_ms=latency_ms,
                tool_outputs=tool_outputs,
                is_tool_node=True,
            ))
            continue

        # ── LLM call node (AIMessages) ───────────────────────────────────────
        for msg in ai_msgs:
            content = _get_content(msg)
            if content and content.strip():
                final_response = content

            inp, out = _get_usage(msg)
            if inp == 0 and out == 0:
                continue

            cost = _calculate_cost(model_str, provider, inp, out)
            total_cost += cost
            if first_step_input is None and inp > 0:
                first_step_input = inp
                total_input = inp
            last_output = out
            total_output = last_output

            # Extract tool calls the model requested in this message
            tool_calls: list[ToolCallInfo] = []
            for tc in (getattr(msg, "tool_calls", None) or []):
                args_raw = str(tc.get("args", {}))
                tool_calls.append(ToolCallInfo(
                    name=tc.get("name", ""),
                    args_preview=args_raw,
                ))

            traces.append(TraceStep(
                node_name=node_name,
                input_tokens=inp,
                output_tokens=out,
                cost_usd=cost,
                latency_ms=latency_ms,
                content_preview=content[:200],
                tool_calls=tool_calls,
            ))

    # Derive system_prompt_tokens and user_input_tokens
    if first_step_input is not None and user_query_tokens > 0:
        system_prompt_tokens = max(0, first_step_input - user_query_tokens)
        user_input_tokens = user_query_tokens
    elif first_step_input is not None:
        system_prompt_tokens = first_step_input
        user_input_tokens = 0
    else:
        system_prompt_tokens = 0
        user_input_tokens = user_query_tokens

    return system_prompt_tokens, user_input_tokens, total_input, total_output, total_cost, final_response, traces


# ---------------------------------------------------------------------------
# Single model — full workflow run
# ---------------------------------------------------------------------------

async def run_workflow_with_model(
    agent_id: str,
    query: str,
    model_cfg: ModelConfig,
) -> ModelResult:
    """
    Run the FULL agent workflow with a given model.

    Uses compiled_graph.astream() directly (not BaseAgent.run()) to avoid
    the _save_agent_state() call that breaks comparison-scoped thread IDs.
    """
    agent_class = agent_registry.get_agent_class(agent_id)
    if agent_class is None:
        return ModelResult(
            model=model_cfg.model,
            provider=model_cfg.provider,
            label=model_cfg.label,
            error=f"Agent '{agent_id}' not found in registry",
        )

    # ── Build patched LLM config ────────────────────────────────────────────
    base_llm: LLMConfig = agent_class.config.llm
    same_provider = model_cfg.provider == base_llm.provider
    # Only inherit api_key/api_base from the base LLM when providers match.
    # If providers differ (e.g. bedrock→groq), inheriting the base api_base
    # (e.g. http://localhost:4000/) would route the wrong provider through
    # the Bedrock proxy and cause a connection error.
    # Providers that return usage_metadata in streaming mode (via stream_options).
    # All others must use streaming=False so the final AIMessage carries usage stats.
    _streaming_usage_providers = {"bedrock", "anthropic", "openai", "azure"}

    patched_llm = LLMConfig(
        model=model_cfg.model,
        provider=model_cfg.provider,
        api_key=model_cfg.api_key or (base_llm.api_key if same_provider else None),
        api_base=model_cfg.api_base or (base_llm.api_base if same_provider else None),
        temperature=base_llm.temperature,
        max_tokens=base_llm.max_tokens,
        top_p=base_llm.top_p,
        frequency_penalty=base_llm.frequency_penalty,
        presence_penalty=base_llm.presence_penalty,
        streaming=model_cfg.provider in _streaming_usage_providers,
    )
    patched_config = agent_class.config.model_copy(update={"llm": patched_llm})

    # ── Create fresh agent instance — lock only the ClassVar mutation (~1ms) ──
    lock = _agent_patch_locks.setdefault(agent_id, asyncio.Lock())
    async with lock:
        original_config = agent_class.config
        agent_class.config = patched_config
        try:
            temp_agent = agent_class()  # build_graph() → new LLM service with patched model
        except Exception as e:
            logger.error(f"Failed to instantiate '{agent_id}' with model '{model_cfg.model}': {e}")
            return ModelResult(
                model=model_cfg.model,
                provider=model_cfg.provider,
                label=model_cfg.label,
                error=f"Agent instantiation failed: {e}",
            )
        finally:
            agent_class.config = original_config  # Restore before releasing lock

    if not temp_agent.compiled_graph:
        return ModelResult(
            model=model_cfg.model,
            provider=model_cfg.provider,
            label=model_cfg.label,
            error="Agent has no compiled graph",
        )

    # ── Run the full workflow directly on compiled_graph ────────────────────
    # We do NOT call agent.run() because it calls _save_agent_state(), which
    # tries to update a non-existent Agent Protocol thread and raises an error.
    # compiled_graph.astream() runs the exact same LangGraph workflow.
    thread_id = f"cmp_{uuid.uuid4().hex[:10]}"
    run_config = RunnableConfig(
        configurable={"thread_id": thread_id, "checkpoint_ns": ""}
    )
    agent_input = {"messages": [HumanMessage(content=query)]}

    # Count user query tokens before running — used to split system prompt vs user input
    user_query_tokens = _count_query_tokens(query, model_cfg.model, model_cfg.provider)

    start_time = time.perf_counter()
    raw_chunks: list[dict[str, Any]] = []

    _step_start = [start_time]  # mutable container so inner function can update it

    async def _stream():
        async for raw_chunk in temp_agent.compiled_graph.astream(agent_input, config=run_config):
            step_end = time.perf_counter()
            node_name = next(iter(raw_chunk.keys()))
            node_output: dict = raw_chunk[node_name]
            annotated = dict(node_output)
            annotated["_node_name"] = node_name
            annotated["_latency_ms"] = (step_end - _step_start[0]) * 1000
            raw_chunks.append(annotated)
            _step_start[0] = step_end

    try:
        await asyncio.wait_for(_stream(), timeout=120.0)
    except asyncio.TimeoutError:
        latency_ms = (time.perf_counter() - start_time) * 1000
        logger.warning(f"[{model_cfg.label}] timed out after 120s")
        return ModelResult(
            model=model_cfg.model,
            provider=model_cfg.provider,
            label=model_cfg.label,
            latency_ms=latency_ms,
            error="Timed out after 120s",
        )
    except Exception as e:
        latency_ms = (time.perf_counter() - start_time) * 1000
        logger.error(f"Workflow execution error for model '{model_cfg.label}': {e}")
        return ModelResult(
            model=model_cfg.model,
            provider=model_cfg.provider,
            label=model_cfg.label,
            latency_ms=latency_ms,
            error=str(e),
        )

    latency_ms = (time.perf_counter() - start_time) * 1000

    # ── Aggregate metrics — derive system_prompt / user_input split ────────
    sys_tokens, user_tokens, total_input, total_output, total_cost, final_response, traces = (
        _extract_metrics(raw_chunks, model_cfg.model, model_cfg.provider, user_query_tokens)
    )

    logger.info(
        f"[{model_cfg.label}] done — "
        f"sys_prompt={sys_tokens}, user_input={user_tokens}, "
        f"total_in={total_input}, out={total_output}, "
        f"cost=${total_cost:.6f}, latency={latency_ms:.0f}ms"
    )

    return ModelResult(
        model=model_cfg.model,
        provider=model_cfg.provider,
        label=model_cfg.label,
        final_response=final_response,
        system_prompt_tokens=sys_tokens,
        user_input_tokens=user_tokens,
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        total_tokens=total_input + total_output,
        total_cost_usd=total_cost,
        latency_ms=latency_ms,
        traces=traces,
    )


# ---------------------------------------------------------------------------
# Summary builder
# ---------------------------------------------------------------------------

def _build_summary(results: list[ModelResult]) -> CompareSummary:
    valid = [r for r in results if not r.error]
    if not valid:
        return CompareSummary()

    cheapest = min(valid, key=lambda r: r.total_cost_usd)
    fastest = min(valid, key=lambda r: r.latency_ms)
    most_verbose = max(valid, key=lambda r: r.total_tokens)
    most_concise = min(valid, key=lambda r: r.total_tokens)
    most_expensive = max(valid, key=lambda r: r.total_cost_usd)

    return CompareSummary(
        cheapest_model=cheapest.label,
        fastest_model=fastest.label,
        most_verbose_model=most_verbose.label,
        most_concise_model=most_concise.label,
        total_cost_all_models_usd=sum(r.total_cost_usd for r in valid),
        avg_latency_ms=sum(r.latency_ms for r in valid) / len(valid),
        cost_savings_vs_most_expensive=most_expensive.total_cost_usd - cheapest.total_cost_usd,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def compare_models(request: CompareRequest) -> CompareResponse:
    """Run the full agent workflow for all models in parallel."""
    logger.info(
        f"Comparison start: agent='{request.agent_id}', "
        f"models={[m.label for m in request.models]}, "
        f"query='{request.query[:80]}'"
    )
    results: list[ModelResult] = list(await asyncio.gather(
        *[run_workflow_with_model(request.agent_id, request.query, m) for m in request.models]
    ))

    return CompareResponse(
        query=request.query,
        agent_id=request.agent_id,
        results=results,
        summary=_build_summary(results),
    )


async def batch_compare_models(request: BatchCompareRequest) -> BatchCompareResponse:
    """Run comparison across multiple queries and return per-query + aggregate results."""
    results_per_query: list[CompareResponse] = []

    for query in request.queries:
        resp = await compare_models(
            CompareRequest(agent_id=request.agent_id, query=query, models=request.models)
        )
        results_per_query.append(resp)

    # Build per-model aggregates
    agg_map: dict[str, BatchModelAggregate] = {
        m.label: BatchModelAggregate(
            model=m.model,
            provider=m.provider,
            label=m.label,
            total_queries=len(request.queries),
        )
        for m in request.models
    }

    for qr in results_per_query:
        for mr in qr.results:
            agg = agg_map.get(mr.label)
            if not agg:
                continue
            if mr.error:
                agg.error_count += 1
            else:
                agg.successful_queries += 1
                agg.total_input_tokens += mr.total_input_tokens
                agg.total_output_tokens += mr.total_output_tokens
                agg.total_tokens += mr.total_tokens
                agg.total_cost_usd += mr.total_cost_usd
                agg.avg_latency_ms += mr.latency_ms

    for agg in agg_map.values():
        if agg.successful_queries > 0:
            agg.avg_latency_ms /= agg.successful_queries

    return BatchCompareResponse(
        agent_id=request.agent_id,
        total_queries=len(request.queries),
        results_per_query=results_per_query,
        aggregate_per_model=list(agg_map.values()),
    )
