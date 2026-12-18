# app/routers/plugin/rlm_router.py
"""
RLM Regression Testing router.

Endpoints:
  GET  /plugin/rlm              - Regression testing UI page
  GET  /plugin/rlm/skill-versions  - List skill versions from rlm.db
  GET  /plugin/rlm/skill-diff      - Prompt diff between two versions
  GET  /plugin/rlm/version-compare - Compare golden dataset entries across versions
  POST /plugin/rlm/run             - Re-run golden dataset and score results
"""

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.agents.registry import agent_registry
from app.core.logging import get_app_logger
from app.plugin.schemas import RegressionRunRequest, RegressionRunResponse

logger = get_app_logger().bind(router="rlm")
router = APIRouter(prefix="/plugin/rlm", tags=["RLM"])
templates = Jinja2Templates(directory="app/templates", auto_reload=True)


@router.get("", response_class=HTMLResponse, name="rlm_page", include_in_schema=False)
@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def rlm_page(request: Request):
    response = templates.TemplateResponse("plugin/rlm.jinja.html", {"request": request})
    response.headers["Cache-Control"] = "no-store"
    return response


@router.get("/agents", summary="List registered agents")
async def list_agents():
    """Return all registered agents for the agent dropdown."""
    return {
        "agents": [
            {"id": a.id, "name": a.name, "description": a.description}
            for a in agent_registry.list_agents()
        ]
    }


@router.get("/skill-versions", summary="List skill versions from RLM database")
async def get_skill_versions():
    """Return all skill version labels and current production version from rlm.db."""
    from app.plugin.regression_service import read_skill_versions
    return read_skill_versions()


@router.get("/skill-diff", summary="Skill prompt diff between two versions")
async def get_skill_diff(
    v1: str = Query(..., description="Baseline version label"),
    v2: str = Query(..., description="New version label"),
):
    """Return a line-by-line diff of the skill prompt_template between v1 and v2."""
    from app.plugin.regression_service import read_skill_diff
    return read_skill_diff(v1, v2)


@router.get("/version-compare", summary="Compare two skill versions using golden dataset")
async def version_compare(
    v1: str = Query(..., description="Baseline version label"),
    v2: str = Query(..., description="New version label"),
):
    """Compare approved outputs and tool calls between two skill versions directly from rlm.db — no agent re-run needed."""
    from app.plugin.regression_service import read_version_compare
    return read_version_compare(v1, v2)


@router.post("/run", response_model=RegressionRunResponse, summary="Run regression against golden dataset")
async def run_regression_endpoint(request: RegressionRunRequest) -> RegressionRunResponse:
    """Re-run all approved questions for an agent and score them against their approved outputs."""
    from app.plugin.regression_service import read_golden_dataset, run_regression as _run
    logger.info(f"Regression run: agent={request.agent_id}, skill={request.skill_name!r}, version={request.version_label!r}")
    entries = read_golden_dataset(request.agent_id, request.skill_name)
    if not entries:
        return RegressionRunResponse(agent_id=request.agent_id, total=0, passed=0, failed=0, results=[])
    results = await _run(request.agent_id, entries, version_label=request.version_label)
    passed = sum(1 for r in results if r.passed)
    return RegressionRunResponse(
        agent_id=request.agent_id,
        total=len(results),
        passed=passed,
        failed=len(results) - passed,
        results=results,
    )
