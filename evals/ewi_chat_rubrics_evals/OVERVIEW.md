# ewi_chat_rubrics_evals — Structure Overview

Root: `evals/ewi_chat_rubrics_evals/`

## Entry point

| File | Role |
|------|------|
| `cli.py` | Two-mode CLI: `snapshot`, `scenarios`. Builds metric list, runs agent, writes HTML+JSON report. Start here. |

## Core modules

| File | Role |
|------|------|
| `runner.py` | `init_agent()` — compiles FiservAgent, patches PocketbaseCheckpointSaver with MemorySaver. `run_one()` — calls `graph.ainvoke()`, returns `(state, latency_ms, error)`. |
| `judge_llm.py` | Transport layer. Builds and caches a LiteLLM/Bedrock call function. Reads `JUDGE_MODEL` and `AWS_REGION` from env. Used by `metrics/hallucination.py`. |

## Fixes applied on merge into this repo (vs. the original harness)

Two bugs were found by diffing this harness against a parallel implementation built directly in this repo, and confirmed against this harness's own saved reports before fixing:

1. **Hallucination judge context was bloated to 100k+ characters.** `cli.py`'s `_build_case()` used to concatenate *every* tool output into `case.context` — `load_skill` (the full SKILL.md body, ~57KB), `list-cubes` (~22KB catalog), `list-cube-fields` (~20-23KB field metadata) — alongside the actual ~1-3KB `run-slayer-query-and-execute` result. Fixed: `context` now only includes `run-slayer-query-and-execute` output (see `_DATA_TOOL_NAMES` in `cli.py`) — the only tool call that's actual answer-grounding data.
2. **Judge `max_tokens=512` silently truncated responses.** The judge model reasons step-by-step through each claim before emitting its JSON verdict, regardless of the "no prose" system instruction. On a small 2-row table this fit under 512 tokens and worked; on a larger 6-row/6-column table it didn't, and `HallucinationScore` failed every case with a JSON-parse error unrelated to whether the answer actually hallucinated. Fixed: `max_tokens=2048` in `judge_llm.py`.

Also fixed: `RECURSION_LIMIT` was `30` in `cli.py`; production (`app/agents/base.py`) actually compiles the graph with `recursion_limit=100`. Bumped to match — the harness must invoke the agent identically to production, not with a tighter ceiling that could fail a run production would complete.

## Metrics (`metrics/`)

| File | Metric name | What it checks |
|------|-------------|----------------|
| `hallucination.py` | `hallucination` | Wraps `rubriceval.HallucinationScore` with the Bedrock judge from `judge_llm.py`. Score = fraction of claims supported by tool output. Pass ≥ 0.7. |
| `pii.py` | `pii_exposure` | Regex scan for SSN, credit card, email, phone, raw account IDs in agent output. Pass = 1.0 (zero tolerance). |
| `table_match.py` | `table_match` | Parses agent markdown table, checks every SQL row from `run-slayer-query-and-execute` appears with correct values. Pass ≥ 0.8. |
| `timeout.py` | `timeout` | Scoring-only SLA check — fails if observed latency > 3 min (180,000ms). Nothing is ever cancelled; this doesn't impose new execution behavior, it's a stricter binary version of `LatencyMetric`. |
| `tool_trajectory.py` | `tool_trajectory` | Matches the full ordered sequence of tool calls against the golden, position by position. Each position scores (name + input + output match) / 3. A tool called twice must appear twice at the same positions. Extra or missing calls score 0.0. Pass > 0.0. |

Metrics from `rubriceval` (no custom file):
- `ToolCallAccuracy` — required tools called, no forbidden tools.
- `ToolCallEfficiency` — penalises redundant and failed calls.
- `TraceQuality` — detects reasoning loops.

## Data directories

| Path | Contents |
|------|----------|
| `questions/ewi_questions.json` | Input questions for `snapshot` mode. |
| `scenarios/ewi_chat_scenarios.json` | Xlsx-derived scenarios (golden + expected tools). Used by `scenarios` mode. |
| `scenarios/snapshot_<ts>.json` | Snapshots produced by `snapshot` mode. Latest is auto-selected. |
| `reports/` | HTML and JSON eval reports. Named `ewichat_*_eval_report_<ts>.*`. |
| `logs/` | Per-run log files. Named `ewichat_<mode>_<ts>.log`. DEBUG level to file, INFO to stderr. Created on first run. |

## Key env vars

| Var | Default | Used by |
|-----|---------|---------|
| `JUDGE_MODEL` | (required) | `judge_llm.py` — Bedrock model ID for hallucination judge. |
| `AWS_REGION` | `us-east-1` | `judge_llm.py` |
| `EVAL_CONCURRENCY` | `4` | `cli.py` — parallel agent runs. |
| `EVAL_LOG_LEVEL` | `INFO` | `cli.py` — controls stderr level. File always gets DEBUG. |

## Running it

```bash
# Snapshot mode: run the agent live on questions/ewi_questions.json, save traces as a scenarios file
venv/Scripts/python.exe evals/ewi_chat_rubrics_evals/cli.py --mode snapshot

# Scenarios mode: score the agent against a scenarios file (defaults to the latest snapshot, else ewi_chat_scenarios.json)
venv/Scripts/python.exe evals/ewi_chat_rubrics_evals/cli.py --mode scenarios
```

No PocketBase needed — `runner.py`'s `init_agent()` patches `PocketbaseCheckpointSaver` out with LangGraph's in-memory `MemorySaver` before compiling the graph.
