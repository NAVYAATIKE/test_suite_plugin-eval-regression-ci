# app/plugin/schemas.py

from pydantic import BaseModel, Field
from typing import Any


class ModelConfig(BaseModel):
    model: str = Field(description="Model identifier, e.g. 'llama-3.1-8b-instant'")
    provider: str = Field(description="Provider, e.g. 'groq', 'bedrock', 'gemini'")
    label: str = Field(description="Human-readable label, e.g. 'Llama 3.1 8B'")
    api_key: str | None = Field(default=None, description="Override API key (optional)")
    api_base: str | None = Field(default=None, description="Override API base URL (optional)")


class ToolCallInfo(BaseModel):
    name: str = Field(description="Tool/skill name the model requested")
    args_preview: str = Field(default="", description="First 120 chars of the tool arguments")


class ToolOutputInfo(BaseModel):
    name: str = Field(default="", description="Tool/skill name that returned this result")
    content_preview: str = Field(default="", description="Full tool output content")
    tool_call_id: str = Field(default="")


class TraceStep(BaseModel):
    node_name: str = Field(description="LangGraph node name that produced this step")
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    content_preview: str = Field(default="", description="First 200 chars of the AI response")
    tool_calls: list[ToolCallInfo] = Field(default_factory=list, description="Tools the model requested in this step")
    tool_outputs: list[ToolOutputInfo] = Field(default_factory=list, description="Tool results returned in this step")
    is_tool_node: bool = Field(default=False, description="True for tool-execution steps (no LLM tokens)")


class ModelResult(BaseModel):
    model: str
    provider: str
    label: str
    final_response: str = ""
    system_prompt_tokens: int = 0      # first-step input minus user query tokens
    user_input_tokens: int = 0         # user query token count only
    total_input_tokens: int = 0        # all input tokens across all steps
    total_output_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    latency_ms: float = 0.0
    traces: list[TraceStep] = []
    error: str | None = None


class CompareRequest(BaseModel):
    agent_id: str = Field(description="ID of the agent to run (e.g. 'chat_agent')")
    query: str = Field(description="User query to run through the workflow")
    models: list[ModelConfig] = Field(description="List of models to compare")



class BatchCompareRequest(BaseModel):
    agent_id: str
    queries: list[str]
    models: list[ModelConfig]


class CompareSummary(BaseModel):
    cheapest_model: str = ""
    fastest_model: str = ""
    most_verbose_model: str = ""
    most_concise_model: str = ""
    total_cost_all_models_usd: float = 0.0
    avg_latency_ms: float = 0.0
    cost_savings_vs_most_expensive: float = 0.0


class CompareResponse(BaseModel):
    query: str
    agent_id: str
    results: list[ModelResult]
    summary: CompareSummary = Field(default_factory=CompareSummary)


class BatchModelAggregate(BaseModel):
    model: str
    provider: str
    label: str
    total_queries: int = 0
    successful_queries: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    avg_latency_ms: float = 0.0
    error_count: int = 0


class BatchCompareResponse(BaseModel):
    agent_id: str
    total_queries: int
    results_per_query: list[CompareResponse]
    aggregate_per_model: list[BatchModelAggregate]


# ---------------------------------------------------------------------------
# Eval (LLM-as-judge) schemas
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Span-level eval schemas
# ---------------------------------------------------------------------------

class SpanInput(BaseModel):
    name: str = Field(description="Tool or skill name")
    args_preview: str = Field(default="", description="Tool arguments")
    output_preview: str = Field(default="", description="Tool output preview")


class SpanScoringRequest(BaseModel):
    query: str = Field(description="The original user query")
    agent_system_prompt: str | None = Field(default=None)
    spans: list[SpanInput] = Field(description="All tool/skill calls to score")


class SpanScore(BaseModel):
    name: str
    score: int = Field(ge=0, le=10)
    passed: bool = Field(default=True)
    rationale: str = Field(default="")


class SpanScoringResponse(BaseModel):
    scores: list[SpanScore]


class EvalInput(BaseModel):
    label: str = Field(description="Model label, matches ModelResult.label")
    content: str = Field(description="The response text to evaluate")
    execution_context: str | None = Field(default=None, description="Auto-built from traces: tool calls and outputs. Used by judge to verify faithfulness.")


class EvalRequest(BaseModel):
    query: str = Field(description="The original user query")
    responses: list[EvalInput] = Field(description="One entry per model response to score")
    reference: str | None = Field(default=None, description="Optional ground-truth answer — enables correctness scoring")
    agent_system_prompt: str | None = Field(default=None, description="Agent system prompt — enables domain-aware scoring")
    skill_version: str | None = Field(default=None, description="Skill version tag e.g. v1, v2 — stored for regression analysis")


class EvalScore(BaseModel):
    label: str
    metrics: dict[str, int] = Field(default_factory=dict, description="Dynamic metric scores keyed by metric name")
    overall_score: float = Field(default=0.0, description="Average of all metric scores — single quality number")
    rationale: str = Field(default="", description="One-sentence judge rationale")
    suggestion: str = Field(default="", description="Actionable improvement suggestion — only populated on failure")
    passed: bool = Field(default=True, description="True if all metrics >= threshold")
    failed_metrics: list[str] = Field(default_factory=list, description="Metric names that scored below threshold")
    span_scores: list[SpanScore] = Field(default_factory=list, description="Per-tool-call scores from the same judge call")
    error: str | None = None


class EvalResponse(BaseModel):
    query: str
    derived_metrics: list[str] = Field(default_factory=list, description="Metric names the judge derived for this agent/task")
    threshold: int = Field(default=7, description="Pass/fail threshold applied to scores")
    pass_rate: float = Field(default=0.0, description="Fraction of responses that passed (0.0–1.0)")
    skill_version: str | None = Field(default=None, description="Skill version tag e.g. v1, v2")
    scores: list[EvalScore]


# ---------------------------------------------------------------------------
# Batch Eval schemas (golden dataset replay)
# ---------------------------------------------------------------------------

class BatchEvalItem(BaseModel):
    query: str = Field(description="A single question from the golden dataset")
    responses: list[EvalInput] = Field(description="Model responses for this query")
    reference: str | None = Field(default=None, description="Ground-truth reference answer")


class BatchEvalRequest(BaseModel):
    items: list[BatchEvalItem] = Field(description="List of query+response pairs to evaluate")
    agent_system_prompt: str | None = Field(default=None, description="Agent system prompt for domain-aware scoring")
    skill_version: str | None = Field(default=None, description="Skill version tag — stored for regression analysis")


class BatchEvalSummary(BaseModel):
    total_queries: int
    passed: int
    failed: int
    pass_rate: float
    avg_overall_score: float
    avg_scores: dict[str, float] = Field(default_factory=dict, description="Per-metric averages across all queries")
    derived_metrics: list[str] = Field(default_factory=list)


class BatchEvalResponse(BaseModel):
    skill_version: str | None = None
    summary: BatchEvalSummary
    results: list[EvalResponse]


# ---------------------------------------------------------------------------
# Agent Metrics schemas
# ---------------------------------------------------------------------------

class AgentMetricsInput(BaseModel):
    label: str = Field(description="Model label")
    final_response: str = Field(default="", description="Agent's final response text")
    tool_calls: list[ToolCallInfo] = Field(default_factory=list, description="All tool calls across all steps")
    tool_outputs: list[ToolOutputInfo] = Field(default_factory=list, description="All tool outputs across all steps")


class AgentMetricsRequest(BaseModel):
    query: str = Field(description="The original user query")
    reference: str | None = Field(default=None, description="Optional correct answer — enables accurate Goal Accuracy scoring")
    agent_system_prompt: str | None = Field(default=None, description="Agent system prompt — enables domain-aware scoring")
    skill_version: str | None = Field(default=None, description="Skill version tag e.g. v1, v2 — stored for regression analysis")
    responses: list[AgentMetricsInput] = Field(description="One entry per model to score")


class AgentMetricScore(BaseModel):
    label: str
    metrics: dict[str, int] = Field(default_factory=dict, description="Dynamic metric scores keyed by dimension name")
    overall_score: float = Field(default=0.0, description="Average of all metric scores — single quality number")
    rationale: str = Field(default="", description="One-sentence evaluation rationale")
    suggestion: str = Field(default="", description="Actionable improvement suggestion — only populated on failure")
    passed: bool = Field(default=True, description="True if all metrics >= threshold")
    failed_metrics: list[str] = Field(default_factory=list, description="Metric names that scored below threshold")
    span_scores: list[SpanScore] = Field(default_factory=list, description="Per-tool-call scores from the same judge call")
    error: str | None = None


class AgentMetricsResponse(BaseModel):
    query: str
    derived_metrics: list[str] = Field(default_factory=list, description="Dimension names the judge derived for this agent")
    threshold: int = Field(default=7, description="Pass/fail threshold applied to scores")
    pass_rate: float = Field(default=0.0, description="Fraction of responses that passed (0.0–1.0)")
    skill_version: str | None = Field(default=None, description="Skill version tag e.g. v1, v2")
    scores: list[AgentMetricScore]


# ---------------------------------------------------------------------------
# Feedback (Monitor tab) schemas
# ---------------------------------------------------------------------------

class FeedbackRequest(BaseModel):
    feedback: str = Field(description="'positive' or 'negative'")
    query: str = Field(description="The original user query")
    model_label: str = Field(description="Label of the model being rated")
    eval_mode: str = Field(description="'ragas' or 'agent_metrics'")
    scores: dict = Field(default_factory=dict, description="Score dict from the eval result")
    comment: str | None = Field(default=None, description="Optional free-text comment from the user")
    final_response: str | None = Field(default=None, description="The model's final response text")
    agent_id: str | None = Field(default=None, description="Agent ID if known")


# ---------------------------------------------------------------------------
# VQR (Verified Query Repository) schemas
# ---------------------------------------------------------------------------

class VQRSaveRequest(BaseModel):
    question: str = Field(description="The original user question")
    agent_id: str = Field(description="Agent that produced this result")
    model_label: str = Field(description="Human-readable model label")
    model: str = Field(description="Model identifier")
    provider: str = Field(description="Provider, e.g. bedrock, anthropic")
    expected_answer: str = Field(description="The golden/verified answer text")
    expected_sql: list[str] = Field(default_factory=list, description="SQL strings extracted from tool call traces")
    expected_latency_ms: float = Field(default=0.0, description="Baseline latency in ms")
    expected_tokens: int = Field(default=0, description="Baseline total token count")
    traces_json: list[dict] = Field(default_factory=list, description="Serialized trace steps for reference")
    tags: list[str] = Field(default_factory=list, description="Optional tags e.g. ['deposits', 'risk']")


class VQRRunRequest(BaseModel):
    entry_ids: list[str] | None = Field(default=None, description="Run only these IDs; omit to run all")


class VQRObsoleteRequest(BaseModel):
    obsolete: bool = Field(description="True to mark obsolete, False to restore")


class RLMPromoteRequest(BaseModel):
    thread_id: str
    question: str
    answer: str
    agent_id: str = ""
    skill_name: str = ""
    latency_ms: float = 0.0
    total_tokens: int = 0


class GoldenDatasetEntry(BaseModel):
    id: str
    thread_id: str
    agent_id: str
    skill_name: str = ""
    question: str
    approved_output: str
    tool_calls: list = Field(default_factory=list)
    skill_version_id: str = ""
    parent_version_id: str = ""
    skill_version_label: str = ""
    iteration: int = 1
    created_at: str = ""


class RegressionResult(BaseModel):
    question: str
    skill_name: str
    skill_version_label: str
    approved_output: str
    new_output: str
    approved_tool_calls: list = Field(default_factory=list)
    new_tool_calls: list = Field(default_factory=list)
    passed: bool
    overall_score: float
    metrics: dict[str, int] = Field(default_factory=dict)
    rationale: str = ""


class RegressionRunRequest(BaseModel):
    agent_id: str
    skill_name: str = ""
    version_label: str = ""


class RegressionRunResponse(BaseModel):
    agent_id: str
    total: int
    passed: int
    failed: int
    results: list[RegressionResult]
