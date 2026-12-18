# app/routers/comparison_router.py
"""
Plug-and-play LLM comparison plugin router.

Auto-loaded by main.py's dynamic router discovery (looks for `router` variable).

Endpoints:
  GET    /plugin/compare              - Comparison UI page
  POST   /plugin/compare              - Single-query full-workflow comparison
  POST   /plugin/compare/batch        - Batch full-workflow comparison
  GET    /plugin/compare/meta         - List agents + models in one call
  POST   /plugin/eval                 - LLM-as-judge RAGAS scoring
  POST   /plugin/eval/agent           - Agent metrics scoring
  POST   /plugin/eval/batch           - Batch scoring (golden dataset replay)
  GET    /plugin/eval/analytics       - History / versions / regression / trends via ?type=
  POST   /plugin/feedback             - Submit thumbs up/down feedback
  GET    /plugin/monitor              - Retrieve all feedback entries
  GET    /plugin/logs                 - Stream plugin logs (polling)
  DELETE /plugin/logs                 - Clear log buffer
  GET    /plugin/live                 - Real-time LLM call stats + traces
"""

from collections import defaultdict
from datetime import datetime

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.agents.registry import agent_registry
from app.core.config import settings
from app.core.logging import get_app_logger
from app.plugin import eval_store, feedback_store, log_buffer
from app.plugin.tracer import get_live_stats, get_live_traces
from app.plugin.comparison_service import batch_compare_models, compare_models
from app.plugin.config import PLUGIN_MODELS
from app.plugin.eval_service import batch_score_responses, score_agent_metrics, score_responses, score_spans
from app.plugin.schemas import (
    AgentMetricsRequest,
    AgentMetricsResponse,
    BatchCompareRequest,
    BatchCompareResponse,
    BatchEvalRequest,
    BatchEvalResponse,
    CompareRequest,
    CompareResponse,
    EvalRequest,
    EvalResponse,
    FeedbackRequest,
    SpanScoringRequest,
    SpanScoringResponse,
)

logger = get_app_logger().bind(router="comparison_plugin")
router = APIRouter(prefix="/plugin", tags=["Plugin"])
templates = Jinja2Templates(directory="app/templates", auto_reload=True)


# ---------------------------------------------------------------------------
# Landing
# ---------------------------------------------------------------------------

@router.get("", response_class=HTMLResponse, name="plugin_landing", include_in_schema=False)
@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def plugin_landing(request: Request):
    """Landing page — choose between Comparison Service and RLM Regression."""
    response = templates.TemplateResponse("plugin/landing.jinja.html", {"request": request})
    response.headers["Cache-Control"] = "no-store"
    return response


# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------

@router.get("/compare", response_class=HTMLResponse, name="comparison_page")
async def comparison_page(request: Request):
    """Render the comparison plugin UI."""
    enabled_agents = [a for a in agent_registry.list_agents() if a.enabled]
    response = templates.TemplateResponse(
        "plugin/comparison.jinja.html",
        {"request": request, "settings": settings,
         "agents": enabled_agents, "preconfigured_models": PLUGIN_MODELS},
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/compare", response_model=CompareResponse, summary="Single-query comparison")
async def run_compare(request: CompareRequest):
    """Run one query through the full agent workflow for each model."""
    logger.info(f"Compare: agent={request.agent_id}, models={[m.label for m in request.models]}, query='{request.query[:60]}'")
    return await compare_models(request)


@router.post("/compare/batch", response_model=BatchCompareResponse, summary="Batch comparison")
async def run_batch_compare(request: BatchCompareRequest):
    """Run multiple queries through the full agent workflow for each model."""
    logger.info(f"Batch compare: agent={request.agent_id}, queries={len(request.queries)}, models={len(request.models)}")
    return await batch_compare_models(request)


@router.get("/compare/meta", summary="List agents and models")
async def get_compare_meta():
    """Return registered agents + pre-configured models in one call."""
    return {
        "agents": [
            {"id": a.id, "name": a.name, "description": a.description}
            for a in agent_registry.list_agents() if a.enabled
        ],
        "models": PLUGIN_MODELS,
    }


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------

@router.post("/eval", response_model=EvalResponse, summary="RAGAS scoring")
async def run_eval(request: EvalRequest):
    """Score responses with LLM-as-judge — auto-derives metrics from agent system prompt."""
    logger.info(f"Eval: {len(request.responses)} response(s), query='{request.query[:60]}'")
    return await score_responses(request)


@router.post("/eval/agent", response_model=AgentMetricsResponse, summary="Agent metrics scoring")
async def run_agent_eval(request: AgentMetricsRequest):
    """Score agents on workflow execution — goal accuracy, tool calls, domain adherence."""
    logger.info(f"Agent metrics: {len(request.responses)} response(s), query='{request.query[:60]}'")
    return await score_agent_metrics(request)


@router.post("/eval/spans", response_model=SpanScoringResponse, summary="Span-level tool call scoring")
async def run_span_eval(request: SpanScoringRequest):
    """Score each tool/skill call individually — one LLM call for all spans."""
    logger.info(f"Span eval: {len(request.spans)} spans, query='{request.query[:60]}'")
    return await score_spans(request)


@router.post("/eval/batch", response_model=BatchEvalResponse, summary="Batch eval — golden dataset replay")
async def run_batch_eval(request: BatchEvalRequest):
    """Score an entire golden dataset in one call. Designed for RLM to replay against a new skill version."""
    logger.info(f"Batch eval: {len(request.items)} queries, skill_version={request.skill_version}")
    return await batch_score_responses(request)


@router.get("/eval/analytics", summary="Eval analytics — history / versions / regression / trends")
async def get_eval_analytics(
    type: str = Query(
        description="What to return: 'history' | 'versions' | 'regression' | 'trends'",
    ),
    version: str | None = Query(default=None, description="Filter history by skill version"),
    eval_type: str | None = Query(default=None, description="Filter history by type: ragas | agent_metrics"),
    limit: int = Query(default=100, description="Max entries (history only)"),
    v1: str | None = Query(default=None, description="Baseline version (regression only)"),
    v2: str | None = Query(default=None, description="New version (regression only)"),
):
    """
    Single analytics endpoint — use ?type= to select what you need:

      ?type=history    → all past eval runs (filter with ?version=, ?eval_type=, ?limit=)
      ?type=versions   → list all skill versions that have been evaluated
      ?type=regression → compare two versions (?v1=v1&v2=v2 required)
      ?type=trends     → daily avg score, pass rate, call count for charts
    """
    if type == "history":
        entries = eval_store.load_by_version(version) if version else eval_store.load_all(limit=limit)
        if eval_type:
            entries = [e for e in entries if e.get("type") == eval_type]
        return {"total": len(entries), "entries": entries[-limit:]}

    if type == "versions":
        return {"versions": eval_store.list_versions()}

    if type == "regression":
        if not v1 or not v2:
            raise HTTPException(status_code=400, detail="Both ?v1= and ?v2= are required for regression")
        return eval_store.regression_report(v1, v2)

    if type == "trends":
        entries = eval_store.load_all(limit=10000)
        if not entries:
            return {"dates": [], "avg_scores": [], "pass_rates": [], "call_counts": []}
        daily: dict[str, list] = defaultdict(list)
        for e in entries:
            ts  = e.get("ts", 0)
            day = datetime.fromtimestamp(ts).strftime("%Y-%m-%d") if ts else "unknown"
            daily[day].append(e)
        dates, avg_scores, pass_rates, call_counts = [], [], [], []
        for day in sorted(daily.keys()):
            group = daily[day]
            valid = [g for g in group if g.get("overall_score") is not None]
            dates.append(day)
            avg_scores.append(round(sum(g["overall_score"] for g in valid) / len(valid), 2) if valid else 0)
            pass_rates.append(round(sum(1 for g in group if g.get("passed")) / len(group) * 100, 1) if group else 0)
            call_counts.append(len(group))
        return {"dates": dates, "avg_scores": avg_scores, "pass_rates": pass_rates, "call_counts": call_counts}

    raise HTTPException(status_code=400, detail=f"Unknown type '{type}'. Use: history | versions | regression | trends")


# ---------------------------------------------------------------------------
# Feedback + Monitor
# ---------------------------------------------------------------------------

@router.post("/feedback", summary="Submit thumbs-up/down feedback")
async def submit_feedback(request: FeedbackRequest):
    """Store a feedback entry — consumed by GET /plugin/monitor."""
    entry_id = feedback_store.push(request.model_dump())
    logger.info(f"Feedback: {request.feedback} | model={request.model_label} | mode={request.eval_mode} | query='{request.query[:60]}'")
    return {"id": entry_id, "status": "ok"}


@router.get("/monitor", summary="Retrieve all feedback entries")
async def get_monitor():
    """Return all feedback entries for the Monitor tab."""
    return feedback_store.all_entries()


# ---------------------------------------------------------------------------
# Logs
# ---------------------------------------------------------------------------

@router.get("/logs", summary="Stream plugin logs")
async def get_logs(
    since: float = Query(default=0.0, description="Return only entries newer than this Unix timestamp"),
    level: str = Query(default="TRACE", description="Minimum log level"),
):
    """Return buffered log entries since the given timestamp."""
    return log_buffer.query(since=since, min_level=level)


@router.delete("/logs", summary="Clear plugin log buffer")
async def clear_logs():
    """Flush the in-memory log buffer."""
    log_buffer.clear()
    return {"status": "cleared"}


# ---------------------------------------------------------------------------
# Live
# ---------------------------------------------------------------------------

@router.get("/live", summary="Real-time LLM call stats and traces")
async def get_live(
    since: float = Query(default=0.0, description="Return only traces newer than this Unix timestamp"),
):
    """Live LiteLLM call stats + recent traces. Auto-captured by the plugin tracer."""
    return {
        "stats":  get_live_stats(),
        "traces": get_live_traces(since=since, limit=50),
    }
