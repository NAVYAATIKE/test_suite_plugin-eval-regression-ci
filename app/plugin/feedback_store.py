# app/plugin/feedback_store.py
"""
Thread-safe persistent store for eval feedback entries (thumbs up/down).
Entries are written to data/feedback.jsonl so history survives restarts.

Populated by POST /plugin/feedback.
Consumed by GET /plugin/monitor (Monitor tab).
"""
from __future__ import annotations

import json
import pathlib
import threading
import time
import uuid
from collections import deque

_BUFFER: deque[dict] = deque(maxlen=500)
_LOCK = threading.Lock()
_FEEDBACK_PATH = pathlib.Path("data/feedback.jsonl")


def push(entry: dict) -> str:
    entry_id = str(uuid.uuid4())[:8]
    record = {**entry, "id": entry_id, "ts": time.time()}
    with _LOCK:
        _BUFFER.append(record)
        _FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _FEEDBACK_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    return entry_id


def all_entries() -> list[dict]:
    """Return all feedback entries — reads from file so history is included."""
    if _FEEDBACK_PATH.exists():
        with _LOCK:
            try:
                lines = _FEEDBACK_PATH.read_text(encoding="utf-8").splitlines()
                return [json.loads(l) for l in lines if l.strip()]
            except Exception:
                pass
    with _LOCK:
        return list(_BUFFER)


def clear() -> None:
    with _LOCK:
        _BUFFER.clear()
        if _FEEDBACK_PATH.exists():
            _FEEDBACK_PATH.unlink()
