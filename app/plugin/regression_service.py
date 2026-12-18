"""
app/plugin/regression_service.py
Reads approved questions from the RLM golden_dataset and re-runs them
against the current skill to detect regressions.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from app.agents.registry import agent_registry
from app.core.logging import get_app_logger
from app.plugin import eval_store
from app.plugin.eval_service import score_responses
from app.plugin.schemas import (
    EvalInput,
    EvalRequest,
    GoldenDatasetEntry,
    RegressionResult,
)

logger = get_app_logger().bind(service="regression")


def _get_db_path() -> Path:
    return Path(os.environ.get("RLM_DB_PATH", "rlm.db"))


def read_skill_versions() -> dict:
    """Return all skill version labels + current production version from rlm.db."""
    conn = sqlite3.connect(str(_get_db_path()))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT version, status FROM skill_versions ORDER BY created_at ASC"
        ).fetchall()
        versions: list[str] = [r["version"] for r in rows if r["version"]]
        production = next((r["version"] for r in rows if r["status"] == "production"), "")
        gd_rows = conn.execute(
            "SELECT DISTINCT skill_version_label FROM golden_dataset WHERE skill_version_label != ''"
        ).fetchall()
        for r in gd_rows:
            label = r["skill_version_label"]
            if label and label not in versions:
                versions.append(label)
    finally:
        conn.close()
    return {"versions": versions, "current_production": production}


def read_version_compare(v1: str, v2: str) -> dict:
    """Compare two skill versions directly from the golden dataset — no agent re-run needed."""
    conn = sqlite3.connect(str(_get_db_path()))
    conn.row_factory = sqlite3.Row
    try:
        def _get_entries(version: str) -> list[dict]:
            rows = conn.execute(
                "SELECT question, approved_output, tool_calls FROM golden_dataset "
                "WHERE skill_version_label = ? ORDER BY created_at ASC",
                (version,),
            ).fetchall()
            result = []
            for r in rows:
                tc = json.loads(r["tool_calls"] or "[]")
                result.append({
                    "question": r["question"],
                    "approved_output": r["approved_output"],
                    "tool_calls": tc,
                })
            return result

        entries_v1 = _get_entries(v1)
        entries_v2 = _get_entries(v2)
    finally:
        conn.close()

    map1 = {e["question"]: e for e in entries_v1}
    map2 = {e["question"]: e for e in entries_v2}
    common_qs = set(map1) & set(map2)

    matched = [{"question": q, "v1": map1[q], "v2": map2[q]} for q in sorted(common_qs)]
    only_v1 = [map1[q] for q in sorted(set(map1) - common_qs)]
    only_v2 = [map2[q] for q in sorted(set(map2) - common_qs)]

    diff_data = read_skill_diff(v1, v2)

    return {
        "v1": v1,
        "v2": v2,
        "skill_diff": diff_data["diff"],
        "has_skill_changes": diff_data["has_changes"],
        "matched": matched,
        "only_v1": only_v1,
        "only_v2": only_v2,
        "matched_count": len(matched),
        "only_v1_count": len(only_v1),
        "only_v2_count": len(only_v2),
        "v1_total": len(entries_v1),
        "v2_total": len(entries_v2),
    }


def read_skill_diff(v1: str, v2: str) -> dict:
    """Return a line-by-line unified diff of the skill prompt between two versions."""
    import difflib

    conn = sqlite3.connect(str(_get_db_path()))
    conn.row_factory = sqlite3.Row
    try:
        def _get_prompt(version: str) -> str:
            row = conn.execute(
                "SELECT prompt_template FROM skill_versions WHERE version = ? LIMIT 1", (version,)
            ).fetchone()
            return row["prompt_template"] if row else ""
        text1 = _get_prompt(v1)
        text2 = _get_prompt(v2)
    finally:
        conn.close()

    lines1 = text1.splitlines()
    lines2 = text2.splitlines()
    diff = [
        line for line in difflib.unified_diff(lines1, lines2, lineterm="")
        if not (line.startswith("+++") or line.startswith("---") or line.startswith("@@"))
    ]
    return {"v1": v1, "v2": v2, "diff": diff, "has_changes": bool(diff)}


def read_golden_dataset(agent_id: str, skill_name: str = "") -> list[GoldenDatasetEntry]:
    db_path = _get_db_path()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        params: list = [agent_id]
        query = "SELECT * FROM golden_dataset WHERE agent_id = ?"
        if skill_name:
            query += " AND skill_name = ?"
            params.append(skill_name)
        query += " ORDER BY created_at DESC"
        rows = conn.execute(query, params).fetchall()
    finally:
        conn.close()

    entries = []
    for row in rows:
        d = dict(row)
        if isinstance(d.get("tool_calls"), str):
            d["tool_calls"] = json.loads(d["tool_calls"] or "[]")
        entries.append(GoldenDatasetEntry(**d))
    return entries


async def _run_agent_once(agent_id: str, question: str) -> tuple[str, list[dict]]:
    agent_class = agent_registry.get_agent_class(agent_id)
    agent = agent_class()
    thread_id = f"rgr_{agent_id}_{abs(hash(question)) % 10**9}"
    run_config = RunnableConfig(configurable={"thread_id": thread_id})
    final_output = ""
    tool_calls: list[dict] = []
    async for chunk in agent.compiled_graph.astream(
        {"messages": [HumanMessage(content=question)]}, config=run_config
    ):
        for node_output in chunk.values():
            msgs = node_output.get("messages", [])
            for msg in msgs:
                if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        if isinstance(tc, dict):
                            name = tc.get("name", "")
                            args_str = json.dumps(tc.get("args", {}))
                        else:
                            name = getattr(tc, "name", "")
                            args_str = json.dumps(getattr(tc, "args", {}))
                        tool_calls.append({"name": name, "args_preview": args_str})
                if isinstance(msg, AIMessage) and msg.content:
                    content = msg.content if isinstance(msg.content, str) else str(msg.content)
                    if content:
                        final_output = content
    return final_output, tool_calls


async def run_regression(
    agent_id: str, entries: list[GoldenDatasetEntry], version_label: str = ""
) -> list[RegressionResult]:
    results = []
    for entry in entries:
        logger.info(f"regression: running q={entry.question[:60]!r}")
        try:
            new_output, new_tool_calls = await _run_agent_once(agent_id, entry.question)
        except Exception as exc:
            logger.warning(f"regression: agent run failed: {exc}")
            new_output, new_tool_calls = "", []

        overall, metrics, rationale, passed = 0.0, {}, "", False
        try:
            approved_tc_lines = "\n".join(
                f"  {i+1}. {tc.get('tool_name', tc.get('name', ''))} | {json.dumps(tc.get('tool_input', tc.get('args_preview', '')))[:200]}"
                for i, tc in enumerate(entry.tool_calls)
            ) or "  (none recorded)"
            new_tc_lines = "\n".join(
                f"  {i+1}. {tc.get('name', '')} | {tc.get('args_preview', '')}"
                for i, tc in enumerate(new_tool_calls)
            ) or "  (none)"
            methodology_prompt = (
                "You are evaluating a REGRESSION TEST for a data-driven analytics agent.\n\n"
                "The agent queries a live database. The underlying data changes over time "
                "(new customers added, values updated). Different numbers or a longer borrower "
                "list in the new response are EXPECTED — do NOT penalise for data changes.\n\n"
                "Score the new response on exactly these 3 metrics:\n"
                "  - sql_logic_match: Does the new SQL use the same filters / aggregation / "
                "ranking direction as the approved SQL? (e.g. correct year filter, correct ORDER BY)\n"
                "  - output_structure: Does the new response follow the same format — table, "
                "key insights section, suggested next question?\n"
                "  - completeness: Does it answer all parts of the question without skipping steps?\n\n"
                "APPROVED TOOL CALLS (from golden dataset — reference methodology):\n"
                f"{approved_tc_lines}\n\n"
                "NEW TOOL CALLS (current run — evaluate these):\n"
                f"{new_tc_lines}"
            )
            eval_req = EvalRequest(
                query=entry.question,
                responses=[EvalInput(label="current", content=new_output)],
                agent_system_prompt=methodology_prompt,
                skill_version=entry.skill_version_label or None,
            )
            eval_resp = await score_responses(eval_req)
            if eval_resp.scores:
                s = eval_resp.scores[0]
                overall = s.overall_score
                metrics = s.metrics
                rationale = s.rationale
                passed = s.passed
        except Exception as exc:
            logger.warning(f"regression: eval failed: {exc}")

        if version_label and overall > 0:
            eval_store.save({
                "type": "ragas",
                "query": entry.question,
                "label": agent_id,
                "skill_version": version_label,
                "metrics": {k: int(v) for k, v in metrics.items()},
                "overall_score": overall,
                "passed": passed,
                "failed_metrics": [k for k, v in metrics.items() if int(v) < 7],
            })

        results.append(RegressionResult(
            question=entry.question,
            skill_name=entry.skill_name,
            skill_version_label=entry.skill_version_label,
            approved_output=entry.approved_output,
            new_output=new_output,
            approved_tool_calls=entry.tool_calls,
            new_tool_calls=new_tool_calls,
            passed=passed,
            overall_score=overall,
            metrics=metrics,
            rationale=rationale,
        ))
    return results
