# app/plugin/test_comparison.py
"""
Plugin tests: unit (helper functions) + integration (mocked LangGraph).

Run all:
    pytest src/app/plugin/test_comparison.py -v

The LLM-as-judge eval lives in eval_service.py and is exercised via
the Evals tab in the UI (POST /plugin/eval).
"""

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage

from app.plugin.comparison_service import (
    _build_summary,
    _calculate_cost,
    _count_query_tokens,
    _extract_metrics,
    _get_usage,
    batch_compare_models,
    compare_models,
    run_workflow_with_model,
)
from app.plugin.schemas import BatchCompareRequest, CompareRequest, ModelConfig, ModelResult


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _msg(content: str, inp: int = 0, out: int = 0) -> AIMessage:
    if inp or out:
        return AIMessage(content=content, usage_metadata={"input_tokens": inp, "output_tokens": out})
    return AIMessage(content=content)


def _chunk(node: str, messages: list, latency: float = 100.0) -> dict:
    return {"_node_name": node, "_latency_ms": latency, "messages": messages}


def _result(label: str, cost: float, latency: float, tokens: int, error: str | None = None) -> ModelResult:
    return ModelResult(
        model="m", provider="p", label=label,
        total_cost_usd=cost, latency_ms=latency, total_tokens=tokens,
        error=error,
    )


OPENAI_MODEL = ModelConfig(model="gpt-4o", provider="openai", label="GPT-4o")
ANTHROPIC_MODEL = ModelConfig(model="claude-3-5-sonnet-20241022", provider="anthropic", label="Claude Sonnet")
TEST_QUERY = "What is the revenue for Q1?"


def _make_agent_class(content: str = "Revenue was $500M in Q1.") -> MagicMock:
    """Mock agent class that mimics the interface comparison_service expects."""
    mock_llm = MagicMock()
    mock_llm.provider = "openai"
    mock_llm.api_key = None
    mock_llm.api_base = None
    mock_llm.temperature = 0.7
    mock_llm.max_tokens = 1000
    mock_llm.top_p = 1.0
    mock_llm.frequency_penalty = 0.0
    mock_llm.presence_penalty = 0.0

    mock_config = MagicMock()
    mock_config.llm = mock_llm
    mock_config.model_copy.return_value = MagicMock()

    async def _astream(*args, **kwargs):
        yield {"router": {"messages": [AIMessage(content=content, usage_metadata={"input_tokens": 120, "output_tokens": 40})]}}

    mock_graph = MagicMock()
    mock_graph.astream = _astream

    mock_instance = MagicMock()
    mock_instance.compiled_graph = mock_graph

    mock_class = MagicMock()
    mock_class.config = mock_config
    mock_class.return_value = mock_instance
    return mock_class


# ─────────────────────────────────────────────────────────────────────────────
# _count_query_tokens
# ─────────────────────────────────────────────────────────────────────────────

class TestCountQueryTokens:
    def test_known_openai_model_returns_positive(self):
        assert _count_query_tokens("Hello world", "gpt-3.5-turbo", "openai") > 0

    def test_empty_string_returns_at_least_one(self):
        assert _count_query_tokens("", "gpt-3.5-turbo", "openai") >= 1

    def test_groq_provider_adds_prefix(self):
        with patch("app.plugin.comparison_service.litellm.token_counter", return_value=10) as mock_tc:
            count = _count_query_tokens("Hello", "llama-3.1-8b-instant", "groq")
        assert count == 10
        mock_tc.assert_called_once_with(model="groq/llama-3.1-8b-instant", text="Hello")

    def test_already_prefixed_not_double_prefixed(self):
        with patch("app.plugin.comparison_service.litellm.token_counter", return_value=3) as mock_tc:
            _count_query_tokens("hi", "groq/llama-3.1-8b-instant", "groq")
        mock_tc.assert_called_once_with(model="groq/llama-3.1-8b-instant", text="hi")

    def test_unknown_model_falls_back_to_word_count(self):
        with patch("app.plugin.comparison_service.litellm.token_counter", side_effect=Exception("unknown")):
            count = _count_query_tokens("hello world foo bar", "unknown-model", "unknown")
        assert count == max(1, int(4 * 1.3))


# ─────────────────────────────────────────────────────────────────────────────
# _calculate_cost
# ─────────────────────────────────────────────────────────────────────────────

class TestCalculateCost:
    def test_zero_tokens_returns_zero(self):
        assert _calculate_cost("gpt-4o", "openai", 0, 0) == 0.0

    def test_positive_tokens_returns_sum(self):
        with patch("app.plugin.comparison_service.litellm.cost_per_token", return_value=(0.001, 0.002)):
            assert _calculate_cost("gpt-4o", "openai", 100, 50) == pytest.approx(0.003)

    def test_groq_provider_prefixed(self):
        with patch("app.plugin.comparison_service.litellm.cost_per_token", return_value=(0.0, 0.0)) as mock_cpt:
            _calculate_cost("llama-3.1-8b-instant", "groq", 10, 5)
        mock_cpt.assert_called_once_with(model="groq/llama-3.1-8b-instant", prompt_tokens=10, completion_tokens=5)

    def test_unknown_model_returns_zero(self):
        with patch("app.plugin.comparison_service.litellm.cost_per_token", side_effect=Exception("unknown")):
            assert _calculate_cost("unknown-xyz", "unknown", 100, 50) == 0.0

    def test_none_component_treated_as_zero(self):
        with patch("app.plugin.comparison_service.litellm.cost_per_token", return_value=(None, 0.002)):
            assert _calculate_cost("gpt-4o", "openai", 10, 5) == pytest.approx(0.002)


# ─────────────────────────────────────────────────────────────────────────────
# _get_usage
# ─────────────────────────────────────────────────────────────────────────────

class TestGetUsage:
    def test_standard_input_output_keys(self):
        assert _get_usage(_msg("hi", inp=10, out=5)) == (10, 5)

    def test_no_usage_returns_zero_tuple(self):
        assert _get_usage(AIMessage(content="no usage")) == (0, 0)

    def test_response_metadata_token_usage_fallback(self):
        msg = AIMessage(content="hi", response_metadata={"token_usage": {"prompt_tokens": 15, "completion_tokens": 7}})
        assert _get_usage(msg) == (15, 7)

    def test_gemini_response_metadata_format(self):
        msg = AIMessage(content="hi", response_metadata={"usage_metadata": {"prompt_token_count": 30, "candidates_token_count": 12}})
        assert _get_usage(msg) == (30, 12)

    def test_usage_metadata_takes_priority(self):
        msg = AIMessage(
            content="hi",
            usage_metadata={"input_tokens": 100, "output_tokens": 50},
            response_metadata={"token_usage": {"prompt_tokens": 999, "completion_tokens": 999}},
        )
        assert _get_usage(msg) == (100, 50)


# ─────────────────────────────────────────────────────────────────────────────
# _extract_metrics
# ─────────────────────────────────────────────────────────────────────────────

class TestExtractMetrics:
    def test_single_step_totals(self):
        chunks = [_chunk("router", [_msg("hello", 50, 20)])]
        sys_t, user_t, total_in, total_out, cost, resp, traces = _extract_metrics(chunks, "gpt-4o", "openai", user_query_tokens=10)
        assert total_in == 50 and total_out == 20 and resp == "hello"
        assert len(traces) == 1 and traces[0].node_name == "router"

    def test_system_prompt_tokens_derived_as_first_input_minus_query(self):
        chunks = [_chunk("router", [_msg("r", 100, 30)])]
        sys_t, user_t, *_ = _extract_metrics(chunks, "gpt-4o", "openai", user_query_tokens=20)
        assert sys_t == 80 and user_t == 20

    def test_multi_step_accumulates_all_tokens(self):
        chunks = [
            _chunk("router", [_msg("step1", 100, 20)]),
            _chunk("tool_call", [_msg("step2", 120, 15)]),
            _chunk("final", [_msg("step3", 200, 50)]),
        ]
        _, _, total_in, total_out, _, _, traces = _extract_metrics(chunks, "gpt-4o", "openai", user_query_tokens=10)
        assert total_in == 420 and total_out == 85 and len(traces) == 3

    def test_final_response_is_last_non_empty_content(self):
        chunks = [
            _chunk("step1", [_msg("first answer", 50, 10)]),
            _chunk("step2", [_msg("", 30, 5)]),
            _chunk("step3", [_msg("final answer", 80, 20)]),
        ]
        _, _, _, _, _, resp, _ = _extract_metrics(chunks, "gpt-4o", "openai")
        assert resp == "final answer"

    def test_content_preview_truncated_to_200_chars(self):
        chunks = [_chunk("router", [_msg("x" * 500, 50, 10)])]
        _, _, _, _, _, _, traces = _extract_metrics(chunks, "gpt-4o", "openai")
        assert len(traces[0].content_preview) == 200

    def test_cost_accumulated_per_step(self):
        with patch("app.plugin.comparison_service._calculate_cost", return_value=0.01) as mock_cost:
            chunks = [_chunk("step1", [_msg("r1", 10, 5)]), _chunk("step2", [_msg("r2", 10, 5)])]
            _, _, _, _, total_cost, _, _ = _extract_metrics(chunks, "gpt-4o", "openai")
        assert total_cost == pytest.approx(0.02) and mock_cost.call_count == 2


# ─────────────────────────────────────────────────────────────────────────────
# _build_summary
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildSummary:
    def test_all_errored_returns_empty_summary(self):
        summary = _build_summary([_result("A", 0, 0, 0, error="fail"), _result("B", 0, 0, 0, error="fail")])
        assert summary.cheapest_model == "" and summary.total_cost_all_models_usd == 0.0

    def test_cheapest_and_fastest_identified(self):
        results = [_result("A", cost=0.05, latency=500, tokens=200), _result("B", cost=0.01, latency=100, tokens=150)]
        summary = _build_summary(results)
        assert summary.cheapest_model == "B" and summary.fastest_model == "B"

    def test_cost_savings_and_total(self):
        results = [_result("A", cost=0.10, latency=100, tokens=200), _result("B", cost=0.02, latency=200, tokens=150)]
        summary = _build_summary(results)
        assert summary.cost_savings_vs_most_expensive == pytest.approx(0.08)
        assert summary.total_cost_all_models_usd == pytest.approx(0.12)

    def test_errored_results_excluded(self):
        results = [_result("A", cost=0.05, latency=100, tokens=200), _result("B", cost=0, latency=0, tokens=0, error="failed")]
        summary = _build_summary(results)
        assert summary.cheapest_model == "A" and summary.total_cost_all_models_usd == pytest.approx(0.05)


# ─────────────────────────────────────────────────────────────────────────────
# run_workflow_with_model
# ─────────────────────────────────────────────────────────────────────────────

class TestRunWorkflowWithModel:
    @pytest.mark.asyncio
    async def test_unknown_agent_returns_error(self):
        with patch("app.plugin.comparison_service.agent_registry") as reg:
            reg.get_agent_class.return_value = None
            result = await run_workflow_with_model("nonexistent", TEST_QUERY, OPENAI_MODEL)
        assert result.error is not None and "nonexistent" in result.error
        assert result.total_tokens == 0

    @pytest.mark.asyncio
    async def test_successful_run_populates_result(self):
        with patch("app.plugin.comparison_service.agent_registry") as reg:
            reg.get_agent_class.return_value = _make_agent_class("Revenue was $500M.")
            result = await run_workflow_with_model("test_agent", TEST_QUERY, OPENAI_MODEL)
        assert result.error is None
        assert result.final_response == "Revenue was $500M."
        assert result.total_input_tokens == 120 and result.total_output_tokens == 40
        assert result.latency_ms > 0 and result.label == OPENAI_MODEL.label

    @pytest.mark.asyncio
    async def test_original_config_restored_after_run(self):
        mock_class = _make_agent_class()
        original_config = mock_class.config
        with patch("app.plugin.comparison_service.agent_registry") as reg:
            reg.get_agent_class.return_value = mock_class
            await run_workflow_with_model("test_agent", TEST_QUERY, OPENAI_MODEL)
        assert mock_class.config is original_config

    @pytest.mark.asyncio
    async def test_config_restored_even_on_failure(self):
        mock_class = _make_agent_class()
        mock_class.side_effect = RuntimeError("constructor exploded")
        original_config = mock_class.config
        with patch("app.plugin.comparison_service.agent_registry") as reg:
            reg.get_agent_class.return_value = mock_class
            result = await run_workflow_with_model("test_agent", TEST_QUERY, OPENAI_MODEL)
        assert mock_class.config is original_config
        assert "constructor exploded" in result.error

    @pytest.mark.asyncio
    async def test_graph_exception_returns_error_with_latency(self):
        async def _failing(*args, **kwargs):
            raise ValueError("rate limit exceeded")
            yield {}

        mock_class = _make_agent_class()
        mock_class.return_value.compiled_graph.astream = _failing
        with patch("app.plugin.comparison_service.agent_registry") as reg:
            reg.get_agent_class.return_value = mock_class
            result = await run_workflow_with_model("test_agent", TEST_QUERY, OPENAI_MODEL)
        assert "rate limit" in result.error and result.latency_ms > 0

    @pytest.mark.asyncio
    async def test_none_compiled_graph_returns_error(self):
        mock_class = _make_agent_class()
        mock_class.return_value.compiled_graph = None
        with patch("app.plugin.comparison_service.agent_registry") as reg:
            reg.get_agent_class.return_value = mock_class
            result = await run_workflow_with_model("test_agent", TEST_QUERY, OPENAI_MODEL)
        assert result.error is not None and "compiled graph" in result.error.lower()

    @pytest.mark.asyncio
    async def test_multi_step_traces(self):
        async def _two_step(*args, **kwargs):
            yield {"router": {"messages": [AIMessage(content="step1", usage_metadata={"input_tokens": 80, "output_tokens": 15})]}}
            yield {"final": {"messages": [AIMessage(content="done", usage_metadata={"input_tokens": 100, "output_tokens": 35})]}}

        mock_class = _make_agent_class()
        mock_class.return_value.compiled_graph.astream = _two_step
        with patch("app.plugin.comparison_service.agent_registry") as reg:
            reg.get_agent_class.return_value = mock_class
            result = await run_workflow_with_model("test_agent", TEST_QUERY, OPENAI_MODEL)
        assert len(result.traces) == 2
        assert result.total_input_tokens == 180 and result.total_output_tokens == 50


# ─────────────────────────────────────────────────────────────────────────────
# compare_models + batch_compare_models
# ─────────────────────────────────────────────────────────────────────────────

class TestCompareModels:
    @pytest.mark.asyncio
    async def test_all_models_produce_results(self):
        with patch("app.plugin.comparison_service.agent_registry") as reg:
            reg.get_agent_class.return_value = _make_agent_class("Answer.")
            response = await compare_models(CompareRequest(agent_id="test_agent", query=TEST_QUERY, models=[OPENAI_MODEL, ANTHROPIC_MODEL]))
        assert len(response.results) == 2
        assert response.results[0].label == "GPT-4o" and response.results[1].label == "Claude Sonnet"
        assert response.summary is not None

    @pytest.mark.asyncio
    async def test_one_failing_model_does_not_abort_others(self):
        call_count = 0

        async def _selective(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("first model failed")
            yield {"router": {"messages": [AIMessage(content="good answer", usage_metadata={"input_tokens": 10, "output_tokens": 5})]}}

        mock_class = _make_agent_class()
        mock_class.return_value.compiled_graph.astream = _selective
        with patch("app.plugin.comparison_service.agent_registry") as reg:
            reg.get_agent_class.return_value = mock_class
            response = await compare_models(CompareRequest(agent_id="test_agent", query=TEST_QUERY, models=[OPENAI_MODEL, ANTHROPIC_MODEL]))
        assert response.results[0].error is not None
        assert response.results[1].final_response == "good answer"


class TestBatchCompareModels:
    @pytest.mark.asyncio
    async def test_per_query_count_matches_input(self):
        with patch("app.plugin.comparison_service.agent_registry") as reg:
            reg.get_agent_class.return_value = _make_agent_class("Answer.")
            response = await batch_compare_models(BatchCompareRequest(agent_id="test_agent", queries=["Q1?", "Q2?", "Q3?"], models=[OPENAI_MODEL]))
        assert response.total_queries == 3 and len(response.results_per_query) == 3

    @pytest.mark.asyncio
    async def test_multiple_models_aggregated_separately(self):
        with patch("app.plugin.comparison_service.agent_registry") as reg:
            reg.get_agent_class.return_value = _make_agent_class("Answer.")
            response = await batch_compare_models(BatchCompareRequest(agent_id="test_agent", queries=["Q1?", "Q2?"], models=[OPENAI_MODEL, ANTHROPIC_MODEL]))
        assert len(response.aggregate_per_model) == 2
        assert {a.label for a in response.aggregate_per_model} == {"GPT-4o", "Claude Sonnet"}

    @pytest.mark.asyncio
    async def test_error_count_incremented_for_failed_queries(self):
        call_count = 0

        async def _sometimes_failing(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count % 2 == 0:
                raise RuntimeError("intermittent failure")
            yield {"router": {"messages": [AIMessage(content="ok", usage_metadata={"input_tokens": 10, "output_tokens": 5})]}}

        mock_class = _make_agent_class()
        mock_class.return_value.compiled_graph.astream = _sometimes_failing
        with patch("app.plugin.comparison_service.agent_registry") as reg:
            reg.get_agent_class.return_value = mock_class
            response = await batch_compare_models(BatchCompareRequest(agent_id="test_agent", queries=["Q1?", "Q2?", "Q3?"], models=[OPENAI_MODEL]))
        agg = response.aggregate_per_model[0]
        assert agg.error_count > 0 and agg.successful_queries + agg.error_count == 3
