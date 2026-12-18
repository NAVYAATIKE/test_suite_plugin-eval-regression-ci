"""Flakestorm adapter: runs the EWI Chat Agent in-process using the app's own code.

No running server and no login. Settings come from the project's main .env.
Does not import or depend on anything in the project's evals package.
Flakestorm calls run(); that sends the prompt to a small pool of long-lived worker
processes (the project's .venv python, which has the app's dependencies). Each worker
imports the app, connects to Snowflake and builds the agent graph once, then answers
many prompts, so per-prompt latency reflects the agent and not process startup.
"""

import asyncio
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # project root


def _find_project_python() -> Path:
    """This project's venv is `venv/` with a Windows layout (Scripts/python.exe),
    not the `.venv/bin/python` this adapter originally assumed. Check the real
    candidates before falling back to whatever interpreter launched flakestorm
    itself (which would be missing the app's own dependencies)."""
    candidates = [
        ROOT / "venv" / "Scripts" / "python.exe",  # this project, Windows
        ROOT / "venv" / "bin" / "python",           # this project, Unix
        ROOT / ".venv" / "Scripts" / "python.exe",  # fallback, Windows
        ROOT / ".venv" / "bin" / "python",           # fallback, Unix
    ]
    for c in candidates:
        if c.exists():
            return c
    return Path(sys.executable)


PROJECT_PYTHON = _find_project_python()
MARKER = "__FS_RESULT__"
READY = "__FS_READY__"
TIMEOUT_S = 120
STARTUP_TIMEOUT_S = 300
POOL_SIZE = 2  # keep equal to `advanced.concurrency` in flakestorm.yaml


# ---------------------------------------------------------------- Flakestorm side
class _Worker:
    def __init__(self, proc: asyncio.subprocess.Process):
        self.proc = proc
        self.stderr_tail: collections.deque = collections.deque(maxlen=40)
        self._drain = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self):
        while True:
            line = await self.proc.stderr.readline()
            if not line:
                return
            self.stderr_tail.append(line.decode(errors="replace").rstrip())

    @classmethod
    async def start(cls) -> "_Worker":
        python = PROJECT_PYTHON if PROJECT_PYTHON.exists() else Path(sys.executable)
        proc = await asyncio.create_subprocess_exec(
            str(python), str(Path(__file__).resolve()),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(ROOT),
            limit=16 * 1024 * 1024,
        )
        worker = cls(proc)
        try:
            await asyncio.wait_for(worker._read_until(READY), timeout=STARTUP_TIMEOUT_S)
        except Exception:
            worker.kill()
            raise
        return worker

    async def _read_until(self, prefix: str) -> str:
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                tail = "\n".join(self.stderr_tail)[-500:]
                raise RuntimeError(f"agent worker exited (code {self.proc.returncode}): {tail}")
            text = line.decode(errors="replace")
            if text.startswith(prefix):
                return text[len(prefix):]

    async def ask(self, prompt: str) -> dict:
        self.proc.stdin.write((json.dumps({"prompt": prompt}) + "\n").encode())
        await self.proc.stdin.drain()
        return json.loads(await asyncio.wait_for(self._read_until(MARKER), timeout=TIMEOUT_S))

    def kill(self):
        try:
            self.proc.kill()
        except ProcessLookupError:
            pass


_pool: "asyncio.Queue | None" = None
RUN_CONTEXT: dict = {}  # answer text -> {"prompt": str, "tool_calls": [{"name", "output"}]}


def _get_pool() -> asyncio.Queue:
    global _pool
    if _pool is None:
        _pool = asyncio.Queue()
        for _ in range(POOL_SIZE):
            _pool.put_nowait(None)  # None = worker not started yet
    return _pool


async def run(prompt: str) -> str:
    pool = _get_pool()
    worker = await pool.get()
    healthy = False
    try:
        if worker is None:
            worker = await _Worker.start()
        result = await worker.ask(prompt)
        healthy = True
    except asyncio.TimeoutError:
        raise RuntimeError(f"agent worker timed out after {TIMEOUT_S}s")
    finally:
        if healthy:
            pool.put_nowait(worker)
        else:  # broken or timed out: drop it, the next call starts a fresh one
            if worker is not None:
                worker.kill()
            pool.put_nowait(None)

    if result["error"]:
        raise RuntimeError(f"agent error: {result['error']}")
    if not result["answer"].strip():
        raise RuntimeError("agent returned empty response")
    # custom metrics (custom_metrics.py) look up the prompt and tool outputs by answer text
    RUN_CONTEXT[result["answer"]] = {"prompt": prompt, "tool_calls": result.get("tool_calls", [])}
    return result["answer"]


# ------------------------------------------------------------ worker side (.venv)
def _text(content) -> str:
    if isinstance(content, list):  # content blocks
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content if isinstance(content, str) else str(content or "")


def _final_answer(state: dict) -> str:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, dict):
            role, content = m.get("role") or m.get("type"), m.get("content")
        else:
            role, content = getattr(m, "type", None), getattr(m, "content", None)
        if role in ("ai", "assistant") and _text(content).strip():
            return _text(content).strip()
    return ""


def _tool_calls(state: dict) -> list:
    """Tool results from this run, as [{"name", "output"}], for the custom metrics."""
    calls = []
    for m in state.get("messages", []):
        if isinstance(m, dict):
            is_tool, name, content = m.get("role") == "tool", m.get("name"), m.get("content")
        else:
            is_tool, name, content = getattr(m, "type", None) == "tool", getattr(m, "name", None), getattr(m, "content", None)
        if is_tool:
            calls.append({"name": name or "", "output": _text(content)})
    return calls


def _init_agent():
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")

    import os

    # the app's LLM settings expect a litellm provider prefix when a base URL is set
    model, api_base = os.getenv("LLM_MODEL", ""), os.getenv("LLM_BASE_URL", "")
    if model and api_base and "/" not in model:
        import litellm

        try:
            litellm.register_model(
                {f"openai/{model}": {"mode": "chat", "litellm_provider": "openai"}}
            )
        except Exception:
            pass
        os.environ["LLM_MODEL"] = f"openai/{model}"

    try:  # Snowflake connection used by the agent's data tools
        from app.services.EWI_db import init_db_engine

        init_db_engine()
    except Exception as exc:
        print(f"[adapter] Snowflake init failed: {exc}", file=sys.stderr)

    # keep conversation state in memory instead of PocketBase (no server needed)
    from langgraph.checkpoint.memory import MemorySaver
    import app.agents.base as agent_base

    class _MemorySaver(MemorySaver):
        def __init__(self, agent_id=None, **kwargs):
            super().__init__()

    agent_base.PocketbaseCheckpointSaver = _MemorySaver

    from app.agents.implementations.EWI_Chat_Agent.graph import FiservAgent

    return FiservAgent().compiled_graph


async def _answer(graph, prompt: str) -> dict:
    import uuid

    config = {
        "configurable": {"thread_id": uuid.uuid4().hex[:15], "checkpoint_ns": ""},
        "recursion_limit": 30,
    }
    error = None
    try:
        state = await graph.ainvoke(
            {"messages": [{"role": "user", "content": prompt}]}, config=config
        )
    except Exception as exc:
        error = exc
        snap = await graph.aget_state(config)
        state = snap.values if snap and snap.values else {"messages": []}
    return {
        "answer": _final_answer(state),
        "error": str(error) if error else None,
        "tool_calls": _tool_calls(state),
    }


async def _worker():
    graph = _init_agent()
    print(READY, flush=True)
    loop = asyncio.get_running_loop()
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if not line:  # parent closed stdin
            return
        try:
            result = await _answer(graph, json.loads(line)["prompt"].strip())
        except Exception as exc:  # report instead of dying without a marker
            result = {"answer": "", "error": f"{type(exc).__name__}: {exc}"}
        print(MARKER + json.dumps(result), flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(_worker())
    except Exception as exc:
        print(f"[adapter] worker failed: {exc}", file=sys.stderr)
        sys.exit(1)
