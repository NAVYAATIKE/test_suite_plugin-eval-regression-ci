"""
Golden Dataset Store — unified SQLite persistence for VQR + RLM entries.

Replaces vqr_store.py.  Tables:
  golden_entries  — all golden queries (source='vqr'|'rlm', obsolete=0|1)
  vqr_runs        — regression run results (one JSON blob per result row)
  _migrations     — tracks one-time JSONL migrations

On first use:
  - Creates DB and tables
  - Migrates existing data/vqr_entries.jsonl + data/vqr_runs.jsonl

On every load_entries():
  - Syncs new rows from $RLM_DB_PATH::golden_dataset (INSERT OR IGNORE)
    so existing obsolete flags are preserved and no RLM code is touched
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import sqlite3
import threading
import time
import uuid

_DB_PATH    = pathlib.Path("data/golden_dataset.db")
_WRITE_LOCK = threading.Lock()
_INIT_LOCK  = threading.Lock()
_initialized = False

_last_rlm_sync    = 0.0
_RLM_SYNC_INTERVAL = 30  # seconds between rlm.db polls


# ──────────────────────────────────────── DB context ──────────────────────────

@contextlib.contextmanager
def _db():
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ──────────────────────────────────────── schema ──────────────────────────────

def _init_schema() -> None:
    with _db() as conn:
        conn.executescript("""
            PRAGMA journal_mode=WAL;

            CREATE TABLE IF NOT EXISTS _migrations (
                name    TEXT PRIMARY KEY,
                done_at REAL
            );

            CREATE TABLE IF NOT EXISTS golden_entries (
                id                   TEXT PRIMARY KEY,
                question             TEXT NOT NULL DEFAULT '',
                agent_id             TEXT NOT NULL DEFAULT '',
                model_label          TEXT DEFAULT '',
                model                TEXT DEFAULT '',
                provider             TEXT DEFAULT '',
                expected_answer      TEXT DEFAULT '',
                expected_answer_hash TEXT DEFAULT '',
                expected_sql         TEXT DEFAULT '[]',
                expected_latency_ms  REAL DEFAULT 0,
                expected_tokens      INTEGER DEFAULT 0,
                traces_json          TEXT DEFAULT '[]',
                tags                 TEXT DEFAULT '[]',
                source               TEXT DEFAULT 'vqr',
                obsolete             INTEGER DEFAULT 0,
                created_at           REAL DEFAULT 0,
                last_run_status      TEXT,
                last_run_at          REAL
            );

            CREATE TABLE IF NOT EXISTS vqr_runs (
                rowid  INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                vqr_id TEXT NOT NULL,
                data   TEXT NOT NULL,
                run_at REAL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_runs_run_id ON vqr_runs(run_id);
            CREATE INDEX IF NOT EXISTS idx_runs_vqr_id ON vqr_runs(vqr_id);
        """)


# ──────────────────────────────────────── helpers ─────────────────────────────

def _answer_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    for field in ("expected_sql", "traces_json", "tags"):
        try:
            d[field] = json.loads(d[field] or "[]")
        except Exception:
            d[field] = []
    d["obsolete"] = bool(d.get("obsolete", 0))
    return d


# ──────────────────────────────────────── init / migrate ──────────────────────

def _ensure_init() -> None:
    global _initialized
    if _initialized:
        return
    with _INIT_LOCK:
        if _initialized:
            return
        _init_schema()
        _migrate_jsonl()
        _initialized = True


def _migrate_jsonl() -> None:
    with _db() as conn:
        done = {r[0] for r in conn.execute("SELECT name FROM _migrations")}

    # ── entries ───────────────────────────────────────────────────────────────
    if "entries_jsonl" not in done:
        jsonl = pathlib.Path("data/vqr_entries.jsonl")
        if jsonl.exists():
            try:
                records: dict[str, dict] = {}
                for line in jsonl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        records[r["id"]] = r
                with _db() as conn:
                    for e in records.values():
                        conn.execute("""
                            INSERT OR IGNORE INTO golden_entries
                            (id, question, agent_id, model_label, model, provider,
                             expected_answer, expected_answer_hash, expected_sql,
                             expected_latency_ms, expected_tokens, traces_json, tags,
                             source, obsolete, created_at, last_run_status, last_run_at)
                            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'vqr',0,?,?,?)
                        """, (
                            e["id"], e.get("question",""), e.get("agent_id",""),
                            e.get("model_label",""), e.get("model",""), e.get("provider",""),
                            e.get("expected_answer",""), e.get("expected_answer_hash",""),
                            json.dumps(e.get("expected_sql",[])),
                            e.get("expected_latency_ms",0), e.get("expected_tokens",0),
                            json.dumps(e.get("traces_json",[])),
                            json.dumps(e.get("tags",[])),
                            e.get("created_at", time.time()),
                            e.get("last_run_status"), e.get("last_run_at"),
                        ))
                    conn.execute(
                        "INSERT OR REPLACE INTO _migrations VALUES ('entries_jsonl', ?)",
                        (time.time(),)
                    )
            except Exception:
                pass
        else:
            with _db() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO _migrations VALUES ('entries_jsonl', ?)",
                    (time.time(),)
                )

    # ── runs ──────────────────────────────────────────────────────────────────
    if "runs_jsonl" not in done:
        jsonl = pathlib.Path("data/vqr_runs.jsonl")
        if jsonl.exists():
            try:
                with _db() as conn:
                    for line in jsonl.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            r = json.loads(line)
                            conn.execute(
                                "INSERT INTO vqr_runs (run_id, vqr_id, data, run_at) VALUES (?,?,?,?)",
                                (r.get("run_id",""), r.get("vqr_id",""),
                                 json.dumps(r), r.get("run_at",0)),
                            )
                    conn.execute(
                        "INSERT OR REPLACE INTO _migrations VALUES ('runs_jsonl', ?)",
                        (time.time(),)
                    )
            except Exception:
                pass
        else:
            with _db() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO _migrations VALUES ('runs_jsonl', ?)",
                    (time.time(),)
                )


# ──────────────────────────────────────── RLM sync ────────────────────────────

def _parse_rlm_tool_calls(tool_calls_json: str | None) -> list[dict]:
    try:
        calls = json.loads(tool_calls_json or "[]")
        if not isinstance(calls, list):
            return []
        return [
            {
                "node_name": tc.get("tool_name", "tool"),
                "tool_calls": [{"name": tc.get("tool_name",""), "args_preview": str(tc.get("tool_input",""))[:120]}],
                "tool_outputs": [{"name": tc.get("tool_name",""), "content_preview": str(tc.get("tool_output",""))[:200]}],
                "is_tool_node": True,
                "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "latency_ms": 0.0,
            }
            for tc in calls
        ]
    except Exception:
        return []


def _sync_rlm() -> None:
    global _last_rlm_sync
    now = time.time()
    if now - _last_rlm_sync < _RLM_SYNC_INTERVAL:
        return

    rlm_path = os.environ.get("RLM_DB_PATH", "")
    if not rlm_path or not pathlib.Path(rlm_path).exists():
        _last_rlm_sync = now
        return

    try:
        rlm = sqlite3.connect(rlm_path, timeout=5)
        rlm.row_factory = sqlite3.Row
        rows = rlm.execute(
            "SELECT thread_id, agent_id, skill_name, question, approved_output, tool_calls "
            "FROM golden_dataset"
        ).fetchall()
        rlm.close()
    except Exception:
        _last_rlm_sync = now
        return

    with _WRITE_LOCK, _db() as conn:
        for row in rows:
            conn.execute("""
                INSERT OR IGNORE INTO golden_entries
                (id, question, agent_id, model_label, model, provider,
                 expected_answer, expected_answer_hash, expected_sql,
                 expected_latency_ms, expected_tokens, traces_json, tags,
                 source, obsolete, created_at, last_run_status, last_run_at)
                VALUES (?,?,?,?,'','',?,?,?,0,0,?,?,'rlm',0,?,NULL,NULL)
            """, (
                f"rlm_{row['thread_id']}",
                row["question"] or "",
                row["agent_id"] or "",
                row["skill_name"] or "",
                row["approved_output"] or "",
                _answer_hash(row["approved_output"] or ""),
                "[]",
                json.dumps(_parse_rlm_tool_calls(row["tool_calls"])),
                json.dumps([]),
                now,
            ))

    _last_rlm_sync = now


# ──────────────────────────────────── Entries — CRUD ──────────────────────────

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
    _ensure_init()
    entry_id = f"vqr_{uuid.uuid4().hex[:12]}"
    with _WRITE_LOCK, _db() as conn:
        conn.execute("""
            INSERT INTO golden_entries
            (id, question, agent_id, model_label, model, provider,
             expected_answer, expected_answer_hash, expected_sql,
             expected_latency_ms, expected_tokens, traces_json, tags,
             source, obsolete, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'vqr',0,?)
        """, (
            entry_id, question, agent_id, model_label, model, provider,
            expected_answer, _answer_hash(expected_answer),
            json.dumps(expected_sql), expected_latency_ms, expected_tokens,
            json.dumps(traces_json), json.dumps(tags or []), time.time(),
        ))
    return entry_id


def load_entries() -> list[dict]:
    _ensure_init()
    _sync_rlm()
    with _db() as conn:
        rows = conn.execute(
            "SELECT * FROM golden_entries ORDER BY created_at DESC"
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_entry(entry_id: str) -> dict | None:
    _ensure_init()
    with _db() as conn:
        row = conn.execute(
            "SELECT * FROM golden_entries WHERE id = ?", (entry_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def delete_entry(entry_id: str) -> bool:
    _ensure_init()
    deleted = False
    with _WRITE_LOCK, _db() as conn:
        cur = conn.execute("DELETE FROM golden_entries WHERE id = ?", (entry_id,))
        deleted = cur.rowcount > 0
        conn.execute("DELETE FROM vqr_runs WHERE vqr_id = ?", (entry_id,))
    return deleted


def load_rlm_traces() -> list[dict]:
    """Return all traces from rlm.db with in_golden flag (already in our golden_entries)."""
    _ensure_init()
    rlm_path = os.environ.get("RLM_DB_PATH", "")
    if not rlm_path or not pathlib.Path(rlm_path).exists():
        return []
    try:
        rlm = sqlite3.connect(rlm_path, timeout=5)
        rlm.row_factory = sqlite3.Row
        rows = rlm.execute("""
            SELECT t.thread_id, t.question,
                   COALESCE(t.final_output, t.generated_output, '') AS answer,
                   CAST(COALESCE(t.latency_ms, 0) AS REAL)          AS latency_ms,
                   COALESCE(t.input_tokens, 0) + COALESCE(t.output_tokens, 0) AS total_tokens,
                   t.created_at,
                   COALESCE(g.agent_id, '')    AS agent_id,
                   COALESCE(g.skill_name, '')  AS skill_name
            FROM traces t
            LEFT JOIN golden_dataset g ON t.thread_id = g.thread_id
            WHERE t.question IS NOT NULL AND t.question != ''
            ORDER BY t.created_at DESC
        """).fetchall()
        rlm.close()
    except Exception:
        return []

    traces = [dict(r) for r in rows]

    with _db() as conn:
        existing = {row[0] for row in conn.execute(
            "SELECT id FROM golden_entries WHERE source='rlm'"
        )}
    for t in traces:
        t["in_golden"] = f"rlm_{t['thread_id']}" in existing

    return traces


def promote_rlm_trace(
    thread_id: str,
    question: str,
    answer: str,
    agent_id: str,
    skill_name: str,
    latency_ms: float,
    total_tokens: int,
) -> str:
    """Save an RLM trace as a golden entry. INSERT OR IGNORE — won't overwrite existing."""
    _ensure_init()
    entry_id = f"rlm_{thread_id}"
    with _WRITE_LOCK, _db() as conn:
        conn.execute("""
            INSERT OR IGNORE INTO golden_entries
            (id, question, agent_id, model_label, model, provider,
             expected_answer, expected_answer_hash, expected_sql,
             expected_latency_ms, expected_tokens, traces_json, tags,
             source, obsolete, created_at)
            VALUES (?,?,?,?,'','',?,?,?,?,?,'[]','[]','rlm',0,?)
        """, (
            entry_id, question, agent_id, skill_name,
            answer, _answer_hash(answer), "[]",
            latency_ms, total_tokens, time.time(),
        ))
    return entry_id


def set_obsolete(entry_id: str, obsolete: bool) -> bool:
    _ensure_init()
    updated = False
    with _WRITE_LOCK, _db() as conn:
        cur = conn.execute(
            "UPDATE golden_entries SET obsolete = ? WHERE id = ?",
            (1 if obsolete else 0, entry_id),
        )
        updated = cur.rowcount > 0
    return updated


def update_entry_status(entry_id: str, status: str, run_at: float) -> None:
    _ensure_init()
    with _WRITE_LOCK, _db() as conn:
        conn.execute(
            "UPDATE golden_entries SET last_run_status = ?, last_run_at = ? WHERE id = ?",
            (status, run_at, entry_id),
        )


# ──────────────────────────────────────── Runs ────────────────────────────────

def save_run_result(result: dict) -> None:
    _ensure_init()
    with _WRITE_LOCK, _db() as conn:
        conn.execute(
            "INSERT INTO vqr_runs (run_id, vqr_id, data, run_at) VALUES (?,?,?,?)",
            (result.get("run_id",""), result.get("vqr_id",""),
             json.dumps(result), result.get("run_at", 0)),
        )


def load_run_results(run_id: str) -> list[dict]:
    _ensure_init()
    with _db() as conn:
        rows = conn.execute(
            "SELECT data FROM vqr_runs WHERE run_id = ?", (run_id,)
        ).fetchall()
    return [json.loads(r["data"]) for r in rows]


def load_entry_runs(entry_id: str) -> list[dict]:
    _ensure_init()
    with _db() as conn:
        rows = conn.execute(
            "SELECT data FROM vqr_runs WHERE vqr_id = ? ORDER BY run_at DESC",
            (entry_id,),
        ).fetchall()
    return [json.loads(r["data"]) for r in rows]


def load_all_runs() -> list[dict]:
    _ensure_init()
    with _db() as conn:
        rows = conn.execute(
            "SELECT run_id, run_at, data FROM vqr_runs ORDER BY run_at DESC"
        ).fetchall()

    grouped: dict[str, dict] = {}
    for row in rows:
        rid = row["run_id"]
        if rid not in grouped:
            grouped[rid] = {
                "run_id": rid, "run_at": row["run_at"],
                "total": 0, "passed": 0, "failed": 0, "regressed": 0,
            }
        data = json.loads(row["data"])
        grouped[rid]["total"] += 1
        s = data.get("status", "")
        if s == "PASS":         grouped[rid]["passed"]    += 1
        elif s == "FAIL":       grouped[rid]["failed"]    += 1
        elif s == "REGRESSION": grouped[rid]["regressed"] += 1

    return sorted(grouped.values(), key=lambda x: x.get("run_at", 0), reverse=True)
