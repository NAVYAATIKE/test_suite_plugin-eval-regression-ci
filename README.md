# LLM Comparison & Eval Plugin

A plug-and-play plugin for the [sp-starter-app-template](https://github.com/ReKnew-Data-and-AI/sp-starter-app-template) that lets you run any registered agent through multiple LLMs side by side, measure cost/latency/tokens, and score responses with an AI judge.

---

## What It Does

### Compare Tab
Run the same user query through multiple LLMs simultaneously using the same agent workflow. For each model you get:
- Final response
- Token breakdown (system prompt tokens, user input tokens, output tokens)
- Cost in USD
- Latency in ms
- Per-step traces (LangGraph node level)
- Skills / Tool Calls viewer — clickable chips separated by Skills and Tools, expandable with full arguments and result
- Summary: cheapest, fastest, most verbose, most concise

### Evals Tab — RAGAS (LLM-as-Judge)
Score model responses automatically using Cohere `command-a-reasoning-08-2025` as the judge.

The judge automatically reads the agent's system prompt to score domain-specifically — no manual rubric writing needed.

**Reference-free mode** (no ground truth):
- 1 LLM call — all responses scored together comparatively
- Scores: Relevance, Depth, Completeness, Topic Adherence (0–10)

**Reference-based mode** (with ground truth):
- RAGAS `RubricsScore` — 3 concurrent LLM calls per model
- Scores: Relevance, Correctness, Completeness, Topic Adherence (0–10)
- Agent system prompt is passed into RAGAS `user_input` so correctness is judged in domain context
- Upload a CSV/TXT dataset with `query,reference` columns for batch evaluation

### Evals Tab — Agent Metrics
Evaluates the full agent workflow, not just the final response.

- **Goal Accuracy** — did the agent achieve the user's goal? (uses reference if provided)
- **Tool Call Accuracy** — right tools, right parameters?
- **Topic Adherence** — stayed within the agent's domain?

Agent's system prompt is automatically passed to the judge — scoring is domain-aware without any configuration.

Optional reference answer improves Goal Accuracy scoring precision.

### Batch Tab
Run multiple queries at once, get per-query results and aggregate stats per model.

### Logs Tab
Live log viewer showing all application logs including warnings and errors from httpx, fastmcp, and other libraries.

---

## Folder Structure

```
test_suite_plugin/
├── app/
│   ├── plugin/
│   │   ├── config.py              # All plugin env vars + JUDGE_CONFIG + PLUGIN_MODELS
│   │   ├── schemas.py             # Pydantic models for requests/responses
│   │   ├── comparison_service.py  # Runs agent workflow per model, collects metrics
│   │   ├── eval_service.py        # LLM-as-judge (RAGAS + Agent Metrics)
│   │   ├── log_buffer.py          # In-memory ring buffer for live log viewer
│   │   └── test_comparison.py     # Unit + integration tests
│   ├── core/
│   │   └── logging.py             # Logging config with httpx/fastmcp interception
│   ├── routers/
│   │   └── comparison_router.py   # FastAPI router (embedded mode)
│   └── templates/
│       └── plugin/
│           ├── comparison.jinja.html            # Embedded UI (extends base.jinja.html)
│           └── comparison_standalone.jinja.html # Standalone UI (no auth, no sidebar)
└── run_plugin.py                  # Standalone runner (no PocketBase needed)
```

---

## Installation

### 1. Copy into your sp-starter-app-template project

Copy the following into your project's `src/` directory:
- `app/plugin/`
- `app/core/logging.py` (replace existing)
- `app/routers/comparison_router.py`
- `app/templates/plugin/`

Copy `run_plugin.py` to your project root.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Create and configure `.env`

```env
# ── Required (always) ────────────────────────────────────────────────────────
LLM_API_KEY=your_litellm_proxy_api_key
LLM_BASE_URL=http://your-litellm-proxy-url

# Judge LLM (Cohere — used for all eval scoring)
COHERE_API_KEY=your_cohere_api_key

# ── Required only if comparing Claude Haiku via AWS Bedrock ──────────────────
AWS_ACCESS_KEY_ID=your_aws_access_key
AWS_SECRET_ACCESS_KEY=your_aws_secret_key
AWS_REGION=us-east-1
COMPARE_HAIKU_MODEL=us.anthropic.claude-3-5-haiku-20241022-v1:0

# ── Optional overrides ────────────────────────────────────────────────────────
# JUDGE_PROVIDER=cohere
# JUDGE_MODEL=command-a-reasoning-08-2025
# PLUGIN_PORT=8765
```

### 4. Run standalone

```bash
cd your-project-root
python run_plugin.py
```

Open: [http://localhost:8765/plugin/compare](http://localhost:8765/plugin/compare)

---

## How It Adapts to Any Agent

The plugin never touches agent code. It:
1. Calls `agent_registry.list_agents()` — auto-discovers all registered agents
2. Reads the agent's system prompt automatically from `agent.config.prompts.system_prompt`
3. Patches only the LLM config (model/provider) on the agent class
4. Runs `compiled_graph.astream()` directly — same graph, same system prompt, same tools, different LLM
5. Collects AIMessage usage metadata from every node output

Works with: single-node chat agents, multi-node ReAct agents, multi-agent supervisor patterns, tool-using agents — anything built on LangGraph.

---

## Eval Architecture

```
Score with AI Judge
       │
       ├─ RAGAS mode
       │     │
       │     ├─ No reference → 1 litellm call (all models together, comparative)
       │     │                  Scores: Relevance, Depth, Completeness, Topic Adherence
       │     │
       │     └─ Has reference → N_models × 3 RAGAS calls (concurrent per model)
       │                        + 1 litellm call for Topic Adherence
       │                        Scores: Relevance, Correctness, Completeness, Topic Adherence
       │
       └─ Agent Metrics mode
              1 litellm call (all models together)
              Scores: Goal Accuracy, Tool Call Accuracy, Topic Adherence
              Reference answer → improves Goal Accuracy precision
```

All paths receive the agent's system prompt as context — scoring is domain-aware automatically.

Judge model: Cohere `command-a-reasoning-08-2025`

RAGAS scale (1–5) mapped to 0–10: `int(round((score - 1) * 2.5))`

---

## Skills / Tool Calls Viewer

Each model card shows a Skills / Tool Calls section with:
- **Skills** (purple chips) — `load_skill` calls
- **Tools** (blue chips) — all other tool calls

Click any chip to expand a detail card showing full arguments (JSON) and full scrollable result. Click the ✕ button to close.

---

## Dataset Format (CSV/TXT)

For reference-based eval, upload a file with these columns:

```csv
query,reference
What is the capacity status?,Team A is over capacity by 15%.
Which teams need rebalancing?,Teams B and C require immediate rebalancing.
```

Tab-separated `.txt` files also supported. Header row is auto-detected and skipped.

---

## LLM Calls Summary

| Action | Calls | Model |
|--------|-------|-------|
| Compare N models | N | User-selected from UI |
| RAGAS reference-free (N models) | 1 | Cohere command-a-reasoning-08-2025 |
| RAGAS reference-based (N models) | N×3 + 1 | Cohere command-a-reasoning-08-2025 |
| Agent Metrics (N models) | 1 | Cohere command-a-reasoning-08-2025 |

---

## Requirements

- Python 3.11+
- sp-starter-app-template (provides agent registry, core config, logging)
- LangGraph-based agents (plugin calls `compiled_graph.astream()`)
- Cohere API key (for judge)
