"""
Framework-agnostic LiteLLM trace collector for the eval plugin.

Works with ANY project that uses LiteLLM — starter app, BI agent, Fiserv, anything.
No middleware registration needed. Call setup_plugin_tracing() once at app startup.

Usage:
    from app.plugin.tracer import setup_plugin_tracing
    setup_plugin_tracing()

That's it. All LiteLLM calls are captured automatically.
"""
from __future__ import annotations

import threading
import time
from collections import deque

from litellm.integrations.custom_logger import CustomLogger

_LIVE_BUFFER: deque = deque(maxlen=500)
_LOCK = threading.Lock()


class PluginTracer(CustomLogger):
    """LiteLLM CustomLogger — captures every LLM call into the plugin's live buffer."""

    def _record(self, kwargs: dict, response_obj, start_time, end_time, status: str) -> None:
        try:
            usage      = getattr(response_obj, "usage", None)
            in_tok     = getattr(usage, "prompt_tokens", 0) if usage else 0
            out_tok    = getattr(usage, "completion_tokens", 0) if usage else 0
            cost       = float(kwargs.get("response_cost") or 0)
            latency    = 0.0
            if start_time and end_time:
                try:
                    latency = (end_time - start_time).total_seconds() * 1000
                except Exception:
                    latency = 0.0
            model      = str(kwargs.get("model", ""))
            messages   = kwargs.get("messages", [])
            user_msg   = next((m.get("content", "")[:120] for m in messages if m.get("role") == "user"), "")

            entry = {
                "ts":           time.time(),
                "model":        model,
                "input_tokens": int(in_tok),
                "output_tokens": int(out_tok),
                "total_tokens": int(in_tok) + int(out_tok),
                "cost":         cost,
                "latency_ms":   round(latency, 1),
                "status":       status,
                "user_preview": user_msg,
            }
            if status == "error":
                entry["error"] = str(response_obj)[:200]

            with _LOCK:
                _LIVE_BUFFER.append(entry)
        except Exception:
            pass

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs, response_obj, start_time, end_time, "success")

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs, response_obj, start_time, end_time, "error")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs, response_obj, start_time, end_time, "success")

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs, response_obj, start_time, end_time, "error")


_tracer_instance: PluginTracer | None = None


def setup_plugin_tracing() -> None:
    """Call once at app startup. Registers the tracer with LiteLLM globally."""
    global _tracer_instance
    import litellm
    if _tracer_instance is None:
        _tracer_instance = PluginTracer()
        litellm.callbacks.append(_tracer_instance)


def get_live_traces(since: float = 0.0, limit: int = 100) -> list[dict]:
    with _LOCK:
        entries = [e for e in _LIVE_BUFFER if e["ts"] > since]
    return entries[-limit:]


async def capture_traces(
    graph,
    query: str,
    config: dict | None = None,
) -> tuple[str, str | None]:
    """Run a LangGraph agent and return (final_response, execution_context).

    Tool names, skill names, and outputs are picked up dynamically at runtime —
    whatever tools the agent actually calls for this query get captured automatically.
    Nothing is hardcoded. Works with any LangGraph agent regardless of which tools
    or skills it uses.

    Plug into any project:
        from app.plugin.tracer import capture_traces
        response, exec_ctx = await capture_traces(agent.compiled_graph, query)
        # POST exec_ctx to /plugin/eval as execution_context

    Args:
        graph:  Compiled LangGraph graph (agent.compiled_graph)
        query:  The user query string
        config: Optional RunnableConfig dict, e.g. {"configurable": {"thread_id": "..."}}

    Returns:
        (final_response, execution_context)
        execution_context is None if no tool calls were made.
    """
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    parts: list[str] = []
    final_response = ""
    input_dict = {"messages": [HumanMessage(content=query)]}

    async for raw_chunk in graph.astream(input_dict, config=config or {}):
        for node_output in raw_chunk.values():
            messages  = node_output.get("messages", [])
            ai_msgs   = [m for m in messages if isinstance(m, AIMessage)]
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]

            # Tool execution node — capture FULL output (skill files, SQL results, etc.)
            # tool_name and content are read from the actual runtime message, not hardcoded
            if tool_msgs and not ai_msgs:
                for m in tool_msgs:
                    content   = m.content if isinstance(m.content, str) else str(m.content)
                    tool_name = getattr(m, "name", "") or "tool"
                    parts.append(f"  Result from {tool_name}: {content}")

            # LLM call node — capture whatever tools the model chose to call for this query
            for msg in ai_msgs:
                content = msg.content if isinstance(msg.content, str) else ""
                if content and content.strip():
                    final_response = content
                for tc in (getattr(msg, "tool_calls", None) or []):
                    parts.append(f"  Called: {tc.get('name', '')} ({tc.get('args', {})})")

    return final_response, "\n".join(parts) if parts else None


def get_live_stats() -> dict:
    with _LOCK:
        entries = list(_LIVE_BUFFER)
    if not entries:
        return {
            "total_calls": 0, "success_calls": 0, "error_calls": 0,
            "total_cost": 0.0, "total_tokens": 0,
            "avg_latency_ms": 0.0, "error_rate": 0.0,
        }
    total   = len(entries)
    success = sum(1 for e in entries if e["status"] == "success")
    errors  = total - success
    return {
        "total_calls":    total,
        "success_calls":  success,
        "error_calls":    errors,
        "total_cost":     round(sum(e["cost"] for e in entries), 6),
        "total_tokens":   sum(e["total_tokens"] for e in entries),
        "avg_latency_ms": round(sum(e["latency_ms"] for e in entries) / total, 1),
        "error_rate":     round(errors / total, 3),
    }
