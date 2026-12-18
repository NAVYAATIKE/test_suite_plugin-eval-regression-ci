"""
Convert Evals_traces.xlsx (Sheet2) to scenarios JSON.

Output: evals/ewi_chat_rubrics_evals/scenarios/ewi_chat_scenarios.json

Embeds golden_tool_calls in metadata so rubrics_evals can load it
directly without a snapshot run.

Usage:
    python evals/ewi_chat_rubrics_evals/xlsx_to_scenarios.py
    python evals/ewi_chat_rubrics_evals/xlsx_to_scenarios.py --xlsx path/to/other.xlsx
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XLSX = ROOT / "Evals_traces.xlsx"
DEFAULT_OUT = ROOT / "evals" / "ewi_chat_rubrics_evals" / "scenarios" / "ewi_chat_scenarios.json"


def _parse_tool_call(raw: str) -> dict | None:
    """Parse one tool call cell: '<name>\nArguments:\n<json>\nResult:\n<json>'."""
    if not raw or not raw.strip():
        return None
    text = raw.strip()

    # Split name from rest
    parts = re.split(r"\nArguments:\n", text, maxsplit=1)
    if len(parts) != 2:
        return {"name": text.splitlines()[0].strip(), "input": {}, "output": text}

    name = parts[0].strip()
    rest = parts[1]

    # Split args from result
    arg_result = re.split(r"\nResult:\n", rest, maxsplit=1)
    raw_args = arg_result[0].strip()
    raw_out = arg_result[1].strip() if len(arg_result) > 1 else ""

    def _try_json(s: str):
        try:
            return json.loads(s)
        except (json.JSONDecodeError, ValueError):
            return s

    return {
        "name": name,
        "input": _try_json(raw_args),
        "output": _try_json(raw_out),
    }


# max_steps must count full LangGraph trace steps (human msg + every AI/tool
# message pair + final answer), not raw tool-call cells. Empirically ~12 for a
# 2-call trace (list-cube-fields + run-slayer, plus skill-load overhead not
# captured in the xlsx trace excerpt) and a small ceiling for a no-tool refusal.
MAX_STEPS_WITH_TOOLS = 12
MAX_STEPS_NO_TOOLS = 3


def convert(xlsx_path: Path, out_path: Path, skip_sno: set[int] = frozenset()) -> list[dict]:
    try:
        import openpyxl
    except ImportError:
        sys.exit("openpyxl not installed. Run: pip install openpyxl")

    wb = openpyxl.load_workbook(str(xlsx_path))
    ws = wb["Sheet2"]

    scenarios: list[dict] = []

    for row_idx, row in enumerate(ws.iter_rows(values_only=True)):
        if row_idx < 2:
            continue  # skip header rows

        cells = (row + (None,) * 8)[:8]
        sno, question, response, tc_col_d, tc_col_e, tc_col_f, keyword, revised_question = cells

        if not sno or not question:
            continue
        sno = int(sno)
        if sno in skip_sno:
            continue

        question = str(question).strip()
        expected_output = str(response).strip() if response else ""
        keyword = str(keyword).strip() if keyword else None
        revised_question = str(revised_question).strip() if revised_question else None

        # Parse tool call columns in order: list-cube-fields, run-slayer, get-doc
        raw_cols = [tc_col_d, tc_col_e, tc_col_f]
        tool_calls: list[dict] = []
        for raw in raw_cols:
            if not raw:
                continue
            parsed = _parse_tool_call(str(raw))
            if parsed:
                tool_calls.append(parsed)

        # Skip corrupted trace rows: same tool called twice in a row with no
        # run-slayer call at all (source data missing the real second cell).
        if len(tool_calls) >= 2 and tool_calls[0]["name"] == tool_calls[1]["name"]:
            print(f"SKIP Q{sno}: duplicate '{tool_calls[0]['name']}' cells, source trace incomplete")
            continue

        golden_tool_calls = [
            {"index": i, "name": tc["name"], "input": tc["input"], "output": tc["output"]}
            for i, tc in enumerate(tool_calls)
        ]

        expected_tools = list(dict.fromkeys(tc["name"] for tc in tool_calls))
        max_steps = MAX_STEPS_WITH_TOOLS if tool_calls else MAX_STEPS_NO_TOOLS

        scenario_input = revised_question or question

        scenario = {
            "name": f"Q{sno} - {scenario_input[:70]}",
            "input": scenario_input,
            "expected_output": expected_output,
            "expected_tools": expected_tools,
            "max_steps": max_steps,
            "metadata": {
                "source": "xlsx",
                "sno": sno,
                "keyword_category": keyword,
                "original_question": question,
                "golden_tool_calls": golden_tool_calls,
            },
        }
        scenarios.append(scenario)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scenarios, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(scenarios)} scenarios to {out_path}")
    return scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Evals_traces.xlsx to scenarios JSON")
    parser.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--skip-sno",
        type=str,
        default="",
        help="Comma-separated S.No values to skip (e.g. already-present golden scenarios)",
    )
    args = parser.parse_args()
    skip_sno = {int(s) for s in args.skip_sno.split(",") if s.strip()}
    convert(args.xlsx, args.out, skip_sno=skip_sno)


if __name__ == "__main__":
    main()
