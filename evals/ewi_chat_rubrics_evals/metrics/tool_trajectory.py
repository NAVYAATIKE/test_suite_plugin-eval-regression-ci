"""
ToolTrajectoryScore: full-sequence tool call matching against a golden trace.

Matches the current run's tool calls positionally against the golden — same index,
same tool name, same input args, same output. A tool called twice in the golden must
appear twice in the current run at the same positions.

Score per position = (name_match + input_match + output_match) / 3.
Overall score = mean across max(len(golden), len(current)) positions.
Pass threshold: > 0.0 (strict 1.0 unlikely due to nondeterminism in outputs).

Stored in test_case.metadata["golden_tool_calls"] as a list of dicts:
  {"index": int, "name": str, "input": dict, "output": any}
"""

from __future__ import annotations

import json

from rubriceval import BaseMetric
from rubriceval.core.results import MetricResult
from rubriceval.core.test_case import AgentTestCase


def _json_equal(a, b) -> bool:
    def norm(x):
        if isinstance(x, dict):
            return json.dumps(x, sort_keys=True)
        return str(x).strip()

    return norm(a) == norm(b)


def _get(tc, key: str):
    """Get field from either a dict (golden) or ToolCall object (rubriceval current)."""
    return tc[key] if isinstance(tc, dict) else getattr(tc, key, None)


def _tool_name(tc) -> str:
    return _get(tc, "name") or _get(tc, "tool") or ""


def _tool_input(tc) -> dict:
    return _get(tc, "input") or _get(tc, "args") or _get(tc, "arguments") or {}


def _tool_output(tc):
    return _get(tc, "output") or ""


class ToolTrajectoryScore(BaseMetric):
    name = "tool_trajectory"

    def measure(self, test_case: AgentTestCase) -> MetricResult:
        golden_calls: list = (test_case.metadata or {}).get("golden_tool_calls", [])
        if not golden_calls:
            return MetricResult(
                metric_name=self.name,
                score=1.0,
                passed=True,
                reason="No golden tool calls recorded — skipping trajectory check.",
            )

        current_calls = test_case.tool_calls or []
        max_len = max(len(golden_calls), len(current_calls), 1)

        step_scores: list[float] = []
        mismatches: list[str] = []

        for i in range(max_len):
            g_missing = i >= len(golden_calls)
            c_missing = i >= len(current_calls)

            if g_missing:
                c_name = _tool_name(current_calls[i])
                mismatches.append(f"pos {i}: extra current call '{c_name}' (no golden)")
                step_scores.append(0.0)
                continue

            if c_missing:
                g_name = _tool_name(golden_calls[i])
                mismatches.append(f"pos {i}: golden '{g_name}' missing in current")
                step_scores.append(0.0)
                continue

            g_tc = golden_calls[i]
            c_tc = current_calls[i]

            g_name = _tool_name(g_tc)
            c_name = _tool_name(c_tc)
            name_match = int(g_name == c_name)

            g_in = _tool_input(g_tc)
            c_in = _tool_input(c_tc)
            input_match = int(_json_equal(g_in, c_in))

            g_out = _tool_output(g_tc)
            c_out = _tool_output(c_tc)
            output_match = int(_json_equal(g_out, c_out))

            step_score = (name_match + input_match + output_match) / 3
            step_scores.append(step_score)

            if not name_match:
                mismatches.append(f"pos {i}: tool '{c_name}' != golden '{g_name}'")
            elif not input_match or not output_match:
                parts = []
                if not input_match:
                    parts.append("input")
                if not output_match:
                    parts.append("output")
                mismatches.append(f"pos {i}: '{g_name}' {'/'.join(parts)} mismatch")

        overall = sum(step_scores) / len(step_scores) if step_scores else 0.0

        mismatch_summary = f" Mismatches: {mismatches[:5]}" if mismatches else ""
        return MetricResult(
            metric_name=self.name,
            score=overall,
            passed=overall > 0.0,
            reason=(
                f"sequence_score={overall:.2f}. "
                f"Golden: {len(golden_calls)} calls, current: {len(current_calls)} calls."
                + mismatch_summary
            ),
            metadata={
                "golden_len": len(golden_calls),
                "current_len": len(current_calls),
                "mismatches": mismatches,
                "step_scores": step_scores,
            },
        )
