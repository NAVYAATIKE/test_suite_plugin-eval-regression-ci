"""
VQR (Verified Query Repository) store — append-only JSONL persistence.

Two files:
  data/vqr_entries.jsonl  — golden query ground truth
  data/vqr_runs.jsonl     — regression run results
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import threading
import time
import uuid

_ENTRIES_PATH = pathlib.Path("data/vqr_entries.jsonl")
_RUNS_PATH    = pathlib.Path("data/vqr_runs.jsonl")
_LOCK = threading.Lock()


def _answer_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _write(path: pathlib.Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def _read_all(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    with _LOCK:
        lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lines if l.strip()]


def _rewrite(path: pathlib.Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------------------
# Entries — CRUD
# ---------------------------------------------------------------------------

def save_entry(
    question: str,
    agent_id: str,
    model_label: str,
    model: str,
    provider: str,
    expected_answer: str,
    expected_sql: list[str],
    expected_latency_ms: float,
    expected_tokens: int,
    traces_json: list[dict],
    tags: list[str] | None = None,
) -> str:
    entry_id = f"vqr_{uuid.uuid4().hex[:12]}"
    record = {
        "id": entry_id,
        "question": question,
        "agent_id": agent_id,
        "model_label": model_label,
        "model": model,
        "provider": provider,
        "expected_answer": expected_answer,
        "expected_answer_hash": _answer_hash(expected_answer),
        "expected_sql": expected_sql,
        "expected_latency_ms": expected_latency_ms,
        "expected_tokens": expected_tokens,
        "traces_json": traces_json,
        "tags": tags or [],
        "created_at": time.time(),
        "last_run_status": None,
        "last_run_at": None,
    }
    _write(_ENTRIES_PATH, record)
    return entry_id


def load_entries() -> list[dict]:
    """Deduplicated by id — last write wins."""
    seen: dict[str, dict] = {}
    for e in _read_all(_ENTRIES_PATH):
        seen[e["id"]] = e
    return list(seen.values())


def get_entry(entry_id: str) -> dict | None:
    for e in load_entries():
        if e["id"] == entry_id:
            return e
    return None


def delete_entry(entry_id: str) -> bool:
    entries = _read_all(_ENTRIES_PATH)
    remaining = [e for e in entries if e["id"] != entry_id]
    if len(remaining) == len(entries):
        return False
    _rewrite(_ENTRIES_PATH, remaining)
    runs = [r for r in _read_all(_RUNS_PATH) if r.get("vqr_id") != entry_id]
    _rewrite(_RUNS_PATH, runs)
    return True


def update_entry_status(entry_id: str, status: str, run_at: float) -> None:
    entries = _read_all(_ENTRIES_PATH)
    for e in entries:
        if e["id"] == entry_id:
            e["last_run_status"] = status
            e["last_run_at"] = run_at
    _rewrite(_ENTRIES_PATH, entries)


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def save_run_result(result: dict) -> None:
    _write(_RUNS_PATH, result)


def load_run_results(run_id: str) -> list[dict]:
    return [r for r in _read_all(_RUNS_PATH) if r.get("run_id") == run_id]


def load_entry_runs(entry_id: str) -> list[dict]:
    """All run results for a specific VQR entry, newest first."""
    runs = [r for r in _read_all(_RUNS_PATH) if r.get("vqr_id") == entry_id]
    return sorted(runs, key=lambda r: r.get("run_at", 0), reverse=True)


def load_all_runs() -> list[dict]:
    """One summary dict per run_id, newest first."""
    grouped: dict[str, dict] = {}
    for r in _read_all(_RUNS_PATH):
        rid = r.get("run_id", "")
        if rid not in grouped:
            grouped[rid] = {
                "run_id": rid,
                "run_at": r.get("run_at", 0),
                "total": 0,
                "passed": 0,
                "failed": 0,
                "regressed": 0,
            }
        grouped[rid]["total"] += 1
        s = r.get("status", "")
        if s == "PASS":            grouped[rid]["passed"]    += 1
        elif s == "FAIL":          grouped[rid]["failed"]    += 1
        elif s == "REGRESSION":    grouped[rid]["regressed"] += 1
    return sorted(grouped.values(), key=lambda x: x.get("run_at", 0), reverse=True)
