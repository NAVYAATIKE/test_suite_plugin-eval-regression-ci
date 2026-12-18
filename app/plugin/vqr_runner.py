"""
VQR regression runner — re-runs golden queries against current agent and compares results.

For each entry:
  1. Re-run through agent (same run_workflow_with_model used by comparison plugin)
  2. Extract SQL from tool call traces
  3. Compare: column-level SQL validation (execute both, compare output columns),
     answer hash, semantic equivalence (LLM judge), latency regression
  4. Status: PASS | REGRESSION (columns/latency changed but answer OK) | FAIL (answer degraded)

Column-level validation mirrors Snowflake Cortex Analyst's eval approach:
  - Execute expected SQL and new SQL against Snowflake (LIMIT 1 wrapper)
  - Compare output column name sets via precision/recall
  - Falls back to text comparison if Snowflake is unavailable
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import uuid

from app.core.logging import get_app_logger
from app.plugin import golden_store
from app.plugin.comparison_service import run_workflow_with_model
from app.plugin.config import JUDGE_CONFIG
from app.plugin.schemas import ModelConfig

logger = get_app_logger().bind(service_module="vqr_runner")

_LATENCY_REGRESSION_PCT = 25.0  # >25% slower → REGRESSION
_COL_MATCH_THRESHOLD = 0.8      # both precision and recall must meet this


def _extract_sql(traces: list[dict]) -> list[str]:
    sqls: list[str] = []
    for t in traces:
        for tc in t.get("tool_calls", []):
            args = tc.get("args_preview", "")
            m = re.search(r"((?:SELECT|WITH|INSERT|UPDATE|DELETE)\s[\s\S]+?)(?:\}|$)", args, re.IGNORECASE)
            if m:
                sqls.append(m.group(1).strip()[:500])
    return sqls


async def _execute_sql_get_columns(sql: str) -> list[str] | None:
    """Execute SQL against Snowflake and return output column names (LIMIT 1 wrapper).
    Returns None if Snowflake is unavailable or the SQL errors.
    """
    try:
        import app.services.lidar_db as _lidar
        from sqlalchemy import text as _sa_text

        if _lidar.SessionLocal is None:
            _lidar.init_db_engine()
        if _lidar.SessionLocal is None:
            return None

        clean_sql = sql.strip().rstrip(";")
        wrapped = f"SELECT * FROM ({clean_sql}) AS __vqr_col_check LIMIT 1"
        _sl = _lidar.SessionLocal

        def _run():
            with _sl() as session:
                result = session.execute(_sa_text(wrapped))
                return [c.upper() for c in result.keys()]

        return await asyncio.to_thread(_run)
    except Exception as exc:
        logger.warning(f"VQR column extraction failed: {exc}")
        return None


async def _column_level_compare(
    exp_sqls: list[str],
    new_sqls: list[str],
) -> tuple[float, float, list[str], list[str], str]:
    """Compare output columns of expected vs new SQL against Snowflake.

    Uses the last SQL from each list (the final result query).
    Falls back to exact-text match if Snowflake execution fails.

    Returns (precision, recall, exp_cols, actual_cols, method)
      where method is "column_execution" or "text_fallback".
    """
    exp_sql = exp_sqls[-1] if exp_sqls else None
    new_sql = new_sqls[-1] if new_sqls else None

    if not exp_sql or not new_sql:
        match = exp_sqls == new_sqls
        score = 1.0 if match else 0.0
        return score, score, [], [], "text_fallback"

    exp_cols, act_cols = await asyncio.gather(
        _execute_sql_get_columns(exp_sql),
        _execute_sql_get_columns(new_sql),
    )

    if exp_cols is None or act_cols is None:
        # Snowflake unavailable — fall back to text comparison
        match = new_sql.strip() == exp_sql.strip()
        score = 1.0 if match else 0.0
        logger.debug("VQR column validation: Snowflake unavailable, using text fallback")
        return score, score, [], [], "text_fallback"

    exp_set = set(exp_cols)
    act_set = set(act_cols)

    if not exp_set and not act_set:
        return 1.0, 1.0, exp_cols, act_cols, "column_execution"

    if not exp_set or not act_set:
        return 0.0, 0.0, exp_cols, act_cols, "column_execution"

    intersection = exp_set & act_set
    precision = len(intersection) / len(act_set)
    recall = len(intersection) / len(exp_set)
    return precision, recall, exp_cols, act_cols, "column_execution"


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _summarize_traces(traces: list[dict]) -> str:
    """Extract ordered tool call names (with SQL preview) from traces."""
    parts = []
    for t in traces:
        for tc in t.get("tool_calls", []):
            name = tc.get("name", "unknown")
            args = tc.get("args_preview", "")
            sql_m = re.search(r"(SELECT|WITH)\s.{0,60}", args, re.IGNORECASE)
            suffix = f"({sql_m.group(0)[:60]}…)" if sql_m else ""
            parts.append(f"{name}{suffix}")
    return " → ".join(parts) if parts else "(no tool calls)"


async def _semantic_judge(
    question: str,
    expected: str,
    actual: str,
    exp_traces: list[dict] | None = None,
    new_traces: list[dict] | None = None,
) -> tuple[int, str, str]:
    """Ask LLM judge if the two answers are semantically equivalent.
    Returns (score 1-10, rationale, suggestion).
    """
    import litellm

    if not expected.strip() or not actual.strip():
        return 1, "One answer is empty", "Ensure the agent returns a non-empty response."

    trace_block = ""
    if exp_traces is not None and new_traces is not None:
        golden_seq = _summarize_traces(exp_traces)
        new_seq    = _summarize_traces(new_traces)
        trace_block = (
            f"\nGolden tool sequence: {golden_seq}\n"
            f"New tool sequence:    {new_seq}\n"
            "If tool sequences differ significantly (skipped tools, different SQL), penalise score by 1-2 points.\n"
        )

    prompt = (
        "You evaluate semantic equivalence of two AI agent answers to the same question.\n\n"
        f"Question: {question}\n"
        f"{trace_block}\n"
        f"Golden answer:\n{expected[:1200]}\n\n"
        f"New answer:\n{actual[:1200]}\n\n"
        "Score 1-10:\n"
        "10 = identical meaning, same facts, same conclusions, same tool path\n"
        "7-9 = equivalent — same core answer, minor wording or tool differences OK\n"
        "4-6 = partial — some facts match but key information or tools differ\n"
        "1-3 = different — different conclusions, missing critical data, or wrong tool path\n\n"
        'Respond ONLY with JSON: {"score": <1-10>, "rationale": "<one sentence why>", '
        '"suggestion": "<one actionable sentence on what to fix, or null if score >= 7>"}'
    )
    cfg = JUDGE_CONFIG
    try:
        resp = await asyncio.to_thread(
            litellm.completion,
            model=cfg["model"],
            messages=[{"role": "user", "content": prompt}],
            api_key=cfg.get("api_key"),
            api_base=cfg.get("api_base"),
            max_tokens=200,
            temperature=0,
        )
        raw = resp.choices[0].message.content.strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        data = json.loads(raw)
        suggestion = data.get("suggestion") or ""
        if suggestion == "null":
            suggestion = ""
        return int(data.get("score", 5)), str(data.get("rationale", "")), str(suggestion)
    except Exception as exc:
        logger.warning(f"VQR judge failed: {exc}")
        return 5, f"Judge unavailable: {exc}", ""


async def _run_one(entry: dict, run_id: str) -> dict:
    vqr_id   = entry["id"]
    question = entry["question"]
    agent_id = entry["agent_id"]
    run_at   = time.time()

    cfg = ModelConfig(
        model=entry["model"],
        provider=entry["provider"],
        label=entry["model_label"],
    )

    try:
        result = await run_workflow_with_model(agent_id, question, cfg)
    except Exception as exc:
        rec = {
            "run_id": run_id, "vqr_id": vqr_id, "question": question,
            "status": "FAIL", "error": str(exc), "run_at": run_at,
        }
        golden_store.save_run_result(rec)
        golden_store.update_entry_status(vqr_id, "FAIL", run_at)
        return rec

    if result.error:
        rec = {
            "run_id": run_id, "vqr_id": vqr_id, "question": question,
            "status": "FAIL", "error": result.error, "run_at": run_at,
        }
        golden_store.save_run_result(rec)
        golden_store.update_entry_status(vqr_id, "FAIL", run_at)
        return rec

    new_answer = result.final_response
    new_traces = [t.model_dump() for t in result.traces]
    new_sql    = _extract_sql(new_traces)
    new_hash   = _hash(new_answer)

    exp_answer = entry.get("expected_answer", "")
    exp_sql    = entry.get("expected_sql", [])
    exp_hash   = entry.get("expected_answer_hash") or _hash(exp_answer)
    exp_lat    = float(entry.get("expected_latency_ms") or 0)
    exp_tokens = int(entry.get("expected_tokens") or 0)

    hash_changed       = new_hash != exp_hash
    latency_delta_pct  = ((result.latency_ms - exp_lat) / exp_lat * 100) if exp_lat > 0 else 0.0
    latency_regressed  = latency_delta_pct > _LATENCY_REGRESSION_PCT

    # Column-level SQL validation: execute both SQLs, compare output column sets
    col_precision, col_recall, col_exp_cols, col_act_cols, col_method = await _column_level_compare(
        exp_sql, new_sql
    )
    col_match = col_precision >= _COL_MATCH_THRESHOLD and col_recall >= _COL_MATCH_THRESHOLD
    sql_changed = not col_match

    sem_score, sem_rationale, sem_suggestion = await _semantic_judge(
        question, exp_answer, new_answer,
        exp_traces=entry.get("traces_json", []),
        new_traces=new_traces,
    )
    semantic_passed = sem_score >= 7

    if not semantic_passed:
        status = "FAIL"
    elif sql_changed or latency_regressed:
        status = "REGRESSION"
    else:
        status = "PASS"

    rec = {
        "run_id": run_id,
        "vqr_id": vqr_id,
        "question": question,
        "status": status,
        "new_answer": new_answer[:2000],
        "expected_answer": exp_answer[:2000],
        "new_sql": new_sql,
        "expected_sql": exp_sql,
        "new_hash": new_hash,
        "expected_hash": exp_hash,
        "sql_changed": sql_changed,
        "hash_changed": hash_changed,
        "col_precision": round(col_precision, 3),
        "col_recall": round(col_recall, 3),
        "col_expected": col_exp_cols,
        "col_actual": col_act_cols,
        "col_validation_method": col_method,
        "semantic_score": sem_score,
        "semantic_rationale": sem_rationale,
        "semantic_suggestion": sem_suggestion,
        "semantic_passed": semantic_passed,
        "latency_ms": result.latency_ms,
        "expected_latency_ms": exp_lat,
        "latency_delta_pct": round(latency_delta_pct, 1),
        "latency_regressed": latency_regressed,
        "tokens": result.total_tokens,
        "expected_tokens": exp_tokens,
        "error": None,
        "run_at": run_at,
    }

    golden_store.save_run_result(rec)
    golden_store.update_entry_status(vqr_id, status, run_at)
    logger.info(
        f"VQR {vqr_id} → {status} "
        f"(semantic={sem_score}, col_p={col_precision:.2f}/r={col_recall:.2f} [{col_method}], "
        f"latency_delta={latency_delta_pct:.1f}%)"
    )
    return rec


async def run_regression(entry_ids: list[str] | None = None) -> tuple[str, list[dict]]:
    """Run all (or a subset) golden entries in parallel. Skips obsolete and entries without a model."""
    entries = golden_store.load_entries()
    if entry_ids:
        entries = [e for e in entries if e["id"] in entry_ids]
    # skip obsolete and RLM entries that have no model configured
    entries = [e for e in entries if not e.get("obsolete") and e.get("model")]
    if not entries:
        return "", []

    run_id = f"run_{uuid.uuid4().hex[:10]}"
    logger.info(f"VQR regression run {run_id}: {len(entries)} entries")
    results = list(await asyncio.gather(*[_run_one(e, run_id) for e in entries]))
    return run_id, results
