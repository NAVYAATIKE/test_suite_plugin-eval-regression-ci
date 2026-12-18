# app/plugin/log_buffer.py
"""
Thread-safe ring buffer for streaming plugin logs to the UI.
INFO+ entries are also persisted to data/plugin_logs.jsonl so history
survives server restarts.

Populated by the Loguru sink registered in app.core.logging.configure_logging().
Consumed by GET /plugin/logs (polling, 500 ms cadence from the frontend).
"""
from __future__ import annotations

import json
import pathlib
import threading
import time
from collections import deque

_BUFFER: deque[dict] = deque(maxlen=1000)
_LOCK = threading.Lock()
_LOG_PATH = pathlib.Path("data/plugin_logs.jsonl")

_LEVEL_ORDER: dict[str, int] = {
    "TRACE": 0,
    "DEBUG": 1,
    "INFO": 2,
    "WARNING": 3,
    "WARN": 3,
    "ERROR": 4,
    "CRITICAL": 5,
}

_PERSIST_MIN_LEVEL = 2  # INFO and above written to disk; DEBUG/TRACE are too noisy


def push(level: str, module: str, message: str) -> None:
    entry = {"ts": time.time(), "level": level.upper(), "module": module, "message": message}
    with _LOCK:
        _BUFFER.append(entry)
        if _LEVEL_ORDER.get(level.upper(), 0) >= _PERSIST_MIN_LEVEL:
            _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with _LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")


def query(since: float = 0.0, min_level: str = "TRACE") -> list[dict]:
    min_ord = _LEVEL_ORDER.get(min_level.upper(), 0)
    if since == 0.0 and _LOG_PATH.exists():
        # Initial / history load — read full file so past sessions are included
        with _LOCK:
            try:
                lines = _LOG_PATH.read_text(encoding="utf-8").splitlines()
                entries = [json.loads(l) for l in lines if l.strip()]
            except Exception:
                entries = list(_BUFFER)
    else:
        # Live polling — memory only (fast, no disk I/O every 500 ms)
        with _LOCK:
            entries = list(_BUFFER)
    return [
        e for e in entries
        if e["ts"] > since and _LEVEL_ORDER.get(e["level"], 0) >= min_ord
    ]


def clear() -> None:
    with _LOCK:
        _BUFFER.clear()
        if _LOG_PATH.exists():
            _LOG_PATH.unlink()
