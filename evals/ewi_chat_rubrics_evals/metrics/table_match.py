"""
TableMatchScore: checks whether the agent's markdown table faithfully represents
the SQL data it received from run-slayer-query-and-execute.

Score = fraction of SQL rows found in agent's markdown table (row_value_score).
Pass threshold = 0.8.
"""

from __future__ import annotations

import json
import logging
import re

import pandas as pd
from rubriceval import BaseMetric
from rubriceval.core.results import MetricResult
from rubriceval.core.test_case import AgentTestCase

logger = logging.getLogger(__name__)

SLAYER_TOOL_NAMES = {"run-slayer-query-and-execute", "run_slayer_query_and_execute"}

TABLE_COL_ALIAS: dict[str, str] = {}


def _normalise_col(name: str) -> str:
    return name.lower().replace("_", " ").strip()


def _col_to_alias(col: str) -> str:
    norm = _normalise_col(col)
    return TABLE_COL_ALIAS.get(norm, norm).upper().replace(" ", "_")


def _normalise_value(v: str) -> str:
    v = v.replace("−", "-")
    v = re.sub(r"[^\x00-\x7F]", "", v)
    v = re.sub(r"[$,%✅❌⚠️]", "", v).strip()
    try:
        f = float(v.replace(",", ""))
        rounded = round(f, 1)
        return str(int(rounded)) if rounded == int(rounded) else f"{rounded:.1f}"
    except ValueError:
        return v.lower().strip()


def _parse_md_table(text: str) -> tuple[list[str], list[list[str]]]:
    sep_re = re.compile(r"^[-: ]*$")
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if all(sep_re.match(c) for c in cells):
            continue
        rows.append(cells)
    if len(rows) < 2:
        return [], []
    return [c for c in rows[0] if c], rows[1:]


def _norm_df(df: pd.DataFrame) -> pd.DataFrame:
    return df.astype(str).apply(lambda s: s.map(_normalise_value))


def _safe_select(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Select `cols` from `df` by first occurrence only — the agent may produce
    duplicate column names if two headers alias to the same target, which would
    otherwise cause a tuple-length mismatch against the SQL side."""
    seen: set[str] = set()
    unique_idx = []
    for i, c in enumerate(df.columns):
        if c in cols and c not in seen:
            seen.add(c)
            unique_idx.append(i)
    return df.iloc[:, unique_idx]


def _compare_sql_vs_md(sql_output: dict, agent_text: str, case_name: str = "") -> dict:
    tag = f"[table_match]{' ' + case_name if case_name else ''}"
    headers, data_rows = _parse_md_table(agent_text)
    if not headers:
        logger.warning("%s No markdown table found in agent output.", tag)
        return {
            "md_table_found": False,
            "col_count_match": False, "col_name_match": False, "col_name_score": 0.0,
            "col_mismatches": [], "matched_cols": [],
            "row_count_match": False, "sql_row_count": 0, "agent_row_count": 0,
            "row_value_score": 0.0, "unmatched_sql_rows": 0, "unmatched_row_details": [],
        }

    columns = sql_output.get("columns", [])
    rows = sql_output.get("rows", [])
    logger.info("%s SQL columns (%d): %s", tag, len(columns), columns)
    logger.info("%s SQL rows: %d", tag, len(rows))
    logger.info("%s Agent headers (raw): %s", tag, headers)

    sql_df = pd.DataFrame(rows, columns=columns) if columns else pd.DataFrame()
    agent_df = pd.DataFrame(data_rows, columns=headers[: len(data_rows[0])] if data_rows else headers)

    if sql_df.empty:
        logger.info("%s SQL result is empty — skipping row match.", tag)
        return {
            "md_table_found": True,
            "col_count_match": True, "col_name_match": True, "col_name_score": 1.0,
            "col_mismatches": [], "matched_cols": [],
            "row_count_match": True, "sql_row_count": 0,
            "agent_row_count": len(agent_df), "row_value_score": 1.0,
            "unmatched_sql_rows": 0, "unmatched_row_details": [],
        }

    sql_df = sql_df.rename(columns=str.upper)
    col_mapping = {h: _col_to_alias(h) for h in agent_df.columns}
    logger.info("%s Agent header → alias mapping: %s", tag, col_mapping)
    agent_df = agent_df.rename(columns=col_mapping)
    sql_cols = list(sql_df.columns)
    agent_cols = list(agent_df.columns)
    matched_cols = [c for c in sql_cols if c in agent_cols]
    missing_cols = [c for c in sql_cols if c not in agent_cols]
    col_name_score = len(matched_cols) / len(sql_cols) if sql_cols else 1.0
    logger.info("%s SQL cols: %s", tag, sql_cols)
    logger.info("%s Agent cols (after alias): %s", tag, agent_cols)
    logger.info("%s Matched cols: %s", tag, matched_cols)
    logger.info("%s Missing cols (in SQL but not agent): %s", tag, missing_cols)

    sql_keys = _norm_df(sql_df[matched_cols]).apply(tuple, axis=1).tolist() if matched_cols else []
    agent_keys = (
        set(_norm_df(_safe_select(agent_df, matched_cols)).apply(tuple, axis=1).tolist())
        if matched_cols else set()
    )

    if sql_keys:
        logger.debug("%s SQL keys (first 3): %s", tag, sql_keys[:3])
        logger.debug("%s Agent keys (first 3): %s", tag, list(agent_keys)[:3])

    unmatched = (
        [sql_df[matched_cols].iloc[i].to_dict() for i, k in enumerate(sql_keys) if k not in agent_keys]
        if matched_cols else []
    )
    row_value_score = (len(sql_keys) - len(unmatched)) / len(sql_keys) if sql_keys else 0.0
    logger.info(
        "%s row_value_score=%.2f  matched=%d/%d  col_name_score=%.2f",
        tag, row_value_score, len(sql_keys) - len(unmatched), len(sql_keys), col_name_score,
    )
    if unmatched:
        logger.warning("%s Unmatched SQL rows (%d): %s", tag, len(unmatched), unmatched)

    return {
        "md_table_found": True,
        "col_count_match": len(sql_cols) == len(agent_cols),
        "col_name_match": not missing_cols,
        "col_name_score": col_name_score,
        "col_mismatches": missing_cols,
        "matched_cols": matched_cols,
        "row_count_match": len(sql_df) == len(agent_df),
        "sql_row_count": len(sql_df),
        "agent_row_count": len(agent_df),
        "sql_col_count": len(sql_cols),
        "agent_col_count": len(agent_df.columns),
        "row_value_score": row_value_score,
        "unmatched_sql_rows": len(unmatched),
        "unmatched_row_details": unmatched,
    }


class TableMatchScore(BaseMetric):
    """
    Checks whether the agent's markdown table matches the SQL data it received.
    Extracts the last run-slayer-query-and-execute output from the current run's
    tool calls, then scores row/column coverage. No golden needed — this is a
    faithfulness check against the agent's own tool outputs.
    Pass threshold: row_value_score >= 0.8.
    """

    name = "table_match"

    def measure(self, test_case: AgentTestCase) -> MetricResult:
        tag = f"[table_match] {getattr(test_case, 'name', '')}"
        sql_output: dict | None = None
        for tc in reversed(test_case.tool_calls or []):
            tc_name = tc["name"] if isinstance(tc, dict) else getattr(tc, "name", "")
            if tc_name in SLAYER_TOOL_NAMES:
                raw = tc["output"] if isinstance(tc, dict) else getattr(tc, "output", None)
                if isinstance(raw, dict) and "columns" in raw:
                    sql_output = raw
                elif isinstance(raw, str):
                    logger.debug("%s Raw slayer output (str): %s", tag, raw[:500])
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict) and "columns" in parsed:
                            sql_output = parsed
                    except (json.JSONDecodeError, ValueError):
                        logger.warning("%s Could not parse slayer output as JSON: %s", tag, raw[:200])
                if sql_output:
                    logger.info(
                        "%s Found SQL output from tool '%s': %d cols, %d rows",
                        tag, tc_name,
                        len(sql_output.get("columns", [])),
                        len(sql_output.get("rows", [])),
                    )
                    break

        if sql_output is None:
            logger.info("%s No SQL tool call found — skipping table check.", tag)
            return MetricResult(
                metric_name=self.name,
                score=1.0,
                passed=True,
                reason="No SQL tool call found in this run — table check skipped.",
            )

        result = _compare_sql_vs_md(sql_output, test_case.actual_output or "", getattr(test_case, "name", ""))
        score = result.get("row_value_score", 0.0)
        col_score = result.get("col_name_score", 0.0)

        return MetricResult(
            metric_name=self.name,
            score=score,
            passed=score >= 0.8,
            reason=(
                f"row_value_score={score:.2f}, col_name_score={col_score:.2f}. "
                f"SQL: {result['sql_row_count']} rows × {result.get('sql_col_count', '?')} cols. "
                f"Unmatched rows: {result['unmatched_sql_rows']}."
            ),
            metadata=result,
        )
