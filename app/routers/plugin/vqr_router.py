"""
VQR (Verified Query Repository) router.
Auto-discovered by main.py's include_routers_dynamically().

Endpoints:
  GET    /plugin/vqr              — list all golden entries
  POST   /plugin/vqr              — save new golden entry
  DELETE /plugin/vqr/{entry_id}   — delete entry + its run history
  GET    /plugin/vqr/runs         — list past run summaries (newest first)
  POST   /plugin/vqr/run          — trigger regression run (all or subset)
  GET    /plugin/vqr/run/{run_id} — get full results for one run
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.logging import get_app_logger
from app.plugin import golden_store
from app.plugin.schemas import RLMPromoteRequest, VQRObsoleteRequest, VQRRunRequest, VQRSaveRequest
from app.plugin.vqr_runner import run_regression

logger = get_app_logger().bind(router="vqr")
router = APIRouter(prefix="/plugin", tags=["VQR"])


@router.get("/vqr", summary="List all golden entries (VQR + RLM)")
async def list_vqr():
    return {"entries": golden_store.load_entries()}


@router.post("/vqr", summary="Save a new VQR golden entry")
async def save_vqr(body: VQRSaveRequest):
    entry_id = golden_store.save_entry(
        question=body.question,
        agent_id=body.agent_id,
        model_label=body.model_label,
        model=body.model,
        provider=body.provider,
        expected_answer=body.expected_answer,
        expected_sql=body.expected_sql,
        expected_latency_ms=body.expected_latency_ms,
        expected_tokens=body.expected_tokens,
        traces_json=body.traces_json,
        tags=body.tags,
    )
    logger.info(f"VQR saved: {entry_id} — '{body.question[:60]}'")
    return {"id": entry_id, "status": "saved"}


@router.delete("/vqr/{entry_id}", summary="Delete a golden entry and its run history")
async def delete_vqr(entry_id: str):
    if not golden_store.delete_entry(entry_id):
        raise HTTPException(status_code=404, detail=f"Entry '{entry_id}' not found")
    return {"status": "deleted"}


@router.patch("/vqr/{entry_id}/obsolete", summary="Toggle obsolete flag on a golden entry")
async def set_obsolete(entry_id: str, body: VQRObsoleteRequest):
    if not golden_store.set_obsolete(entry_id, body.obsolete):
        raise HTTPException(status_code=404, detail=f"Entry '{entry_id}' not found")
    return {"id": entry_id, "obsolete": body.obsolete}


@router.get("/vqr/rlm-traces", summary="List all RLM query history with in_golden flag")
async def get_rlm_traces():
    return {"traces": golden_store.load_rlm_traces()}


@router.post("/vqr/rlm-promote", summary="Promote an RLM trace into the golden dataset")
async def promote_rlm_trace(body: RLMPromoteRequest):
    entry_id = golden_store.promote_rlm_trace(
        thread_id=body.thread_id,
        question=body.question,
        answer=body.answer,
        agent_id=body.agent_id,
        skill_name=body.skill_name,
        latency_ms=body.latency_ms,
        total_tokens=body.total_tokens,
    )
    logger.info(f"RLM trace promoted: {entry_id} — '{body.question[:60]}'")
    return {"id": entry_id, "status": "saved"}


@router.get("/vqr/runs", summary="List past regression run summaries")
async def list_runs():
    return {"runs": golden_store.load_all_runs()}


@router.post("/vqr/run", summary="Trigger regression run — all entries or a subset")
async def trigger_run(body: VQRRunRequest | None = None):
    ids = body.entry_ids if body else None
    run_id, results = await run_regression(ids)
    if not results:
        raise HTTPException(status_code=404, detail="No runnable VQR entries found")
    passed    = sum(1 for r in results if r.get("status") == "PASS")
    failed    = sum(1 for r in results if r.get("status") == "FAIL")
    regressed = sum(1 for r in results if r.get("status") == "REGRESSION")
    return {
        "run_id": run_id,
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "regressed": regressed,
        "results": results,
    }


@router.get("/vqr/run/{run_id}", summary="Get full results for a specific regression run")
async def get_run(run_id: str):
    results = golden_store.load_run_results(run_id)
    if not results:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return {"run_id": run_id, "results": results}


@router.get("/vqr/{entry_id}/runs", summary="Get run history for a specific golden entry")
async def get_entry_runs(entry_id: str):
    results = golden_store.load_entry_runs(entry_id)
    return {"entry_id": entry_id, "runs": results}
