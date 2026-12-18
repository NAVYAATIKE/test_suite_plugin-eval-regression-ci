"""
Agent initialization and execution for ewi_chat_rubrics_evals.
Uses graph.ainvoke() — rubric.from_langgraph() converts the result to AgentTestCase.
PocketBase is patched out with MemorySaver so evals run without a live PocketBase instance.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid

logger = logging.getLogger(__name__)


def init_agent():
    """Initialize FiservAgent, replacing PocketbaseCheckpointSaver with MemorySaver."""
    import litellm as _litellm

    model = os.getenv("LLM_MODEL", "")
    api_base = os.getenv("LLM_BASE_URL", "")
    if model and api_base and "/" not in model:
        prefixed = f"openai/{model}"
        try:
            _litellm.register_model({prefixed: {"mode": "chat", "litellm_provider": "openai"}})
        except Exception:
            pass
        os.environ["LLM_MODEL"] = prefixed
        logger.info("[RUNNER] Patched LLM_MODEL to %s", prefixed)

    from app.services.EWI_db import init_db_engine

    try:
        init_db_engine()
        logger.info("[DB] Snowflake engine initialized")
    except Exception as exc:
        logger.warning("[DB] Snowflake init failed: %s", exc)

    from langgraph.checkpoint.memory import MemorySaver
    import app.agents.base as _agent_base

    class _EvalSaver(MemorySaver):
        def __init__(self, agent_id=None, **kwargs):
            super().__init__()

    _agent_base.PocketbaseCheckpointSaver = _EvalSaver

    from app.agents.implementations.EWI_Chat_Agent.graph import FiservAgent

    graph = FiservAgent().compiled_graph
    logger.info("[RUNNER] EWI Chat Agent compiled")
    return graph


async def run_one(
    graph, question: str, recursion_limit: int = 30
) -> tuple[dict, float, Exception | None]:
    """Run one question through the agent. Returns (langgraph_state, latency_ms, error)."""
    thread_id = uuid.uuid4().hex[:15]
    config = {
        "configurable": {"thread_id": thread_id, "checkpoint_ns": ""},
        "recursion_limit": recursion_limit,
    }
    start = time.perf_counter()
    error: Exception | None = None
    try:
        state = await graph.ainvoke(
            {"messages": [{"role": "user", "content": question}]}, config=config
        )
    except Exception as exc:
        error = exc
        logger.warning("[RUNNER] Question failed (%s): %s", thread_id, exc)
        s = await graph.aget_state(config)
        state = s.values if s and s.values else {"messages": []}
    latency_ms = (time.perf_counter() - start) * 1000
    return state, latency_ms, error
