"""
Persistent eval history store — append-only JSONL at data/eval_history.jsonl.
Survives server restarts. Used by history, regression, and batch endpoints.
"""
from __future__ import annotations

import json
import pathlib
import threading
import time
from collections import defaultdict

_PATH = pathlib.Path("data/eval_history.jsonl")
_LOCK = threading.Lock()


def save(entry: dict) -> None:
    _PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with _PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**entry, "ts": time.time()}) + "\n")


def load_all(limit: int = 1000) -> list[dict]:
    if not _PATH.exists():
        return []
    with _LOCK:
        lines = _PATH.read_text(encoding="utf-8").splitlines()
    entries = [json.loads(l) for l in lines if l.strip()]
    return entries[-limit:]


def load_by_version(version: str) -> list[dict]:
    return [e for e in load_all(limit=10000) if e.get("skill_version") == version]


def list_versions() -> list[str]:
    seen: list[str] = []
    for e in load_all(limit=10000):
        v = e.get("skill_version")
        if v and v not in seen:
            seen.append(v)
    return seen


def regression_report(v1: str, v2: str) -> dict:
    """Compare two skill versions — returns metric deltas and per-query verdict."""
    entries_v1 = load_by_version(v1)
    entries_v2 = load_by_version(v2)

    # Build query → scores map per version
    def _build_map(entries: list[dict]) -> dict[str, dict]:
        result: dict[str, dict] = {}
        for e in entries:
            q = e.get("query", "")
            if q:
                result[q] = e
        return result

    map1 = _build_map(entries_v1)
    map2 = _build_map(entries_v2)
    common = set(map1) & set(map2)

    if not common:
        return {
            "version_a": v1, "version_b": v2,
            "error": "No common queries found between versions",
            "common_queries": 0,
        }

    # Per-metric averages
    metric_sums_v1: dict[str, list[float]] = defaultdict(list)
    metric_sums_v2: dict[str, list[float]] = defaultdict(list)
    improved, degraded, unchanged = [], [], []

    for q in common:
        s1 = map1[q].get("overall_score", 0)
        s2 = map2[q].get("overall_score", 0)
        delta = round(s2 - s1, 2)
        if delta > 0.5:
            improved.append({"query": q[:80], "v1": s1, "v2": s2, "delta": delta})
        elif delta < -0.5:
            degraded.append({"query": q[:80], "v1": s1, "v2": s2, "delta": delta})
        else:
            unchanged.append(q[:80])

        for k, v in map1[q].get("metrics", {}).items():
            metric_sums_v1[k].append(v)
        for k, v in map2[q].get("metrics", {}).items():
            metric_sums_v2[k].append(v)

    metric_deltas = []
    all_metrics = set(metric_sums_v1) | set(metric_sums_v2)
    for m in sorted(all_metrics):
        avg1 = round(sum(metric_sums_v1[m]) / len(metric_sums_v1[m]), 2) if metric_sums_v1[m] else 0
        avg2 = round(sum(metric_sums_v2[m]) / len(metric_sums_v2[m]), 2) if metric_sums_v2[m] else 0
        metric_deltas.append({
            "metric": m,
            "v1_avg": avg1,
            "v2_avg": avg2,
            "delta": round(avg2 - avg1, 2),
            "improved": avg2 > avg1,
        })

    pass_v1 = sum(1 for e in entries_v1 if e.get("passed")) / len(entries_v1) if entries_v1 else 0
    pass_v2 = sum(1 for e in entries_v2 if e.get("passed")) / len(entries_v2) if entries_v2 else 0

    net_delta = round(pass_v2 - pass_v1, 3)
    verdict = "improved" if net_delta > 0.05 else "degraded" if net_delta < -0.05 else "neutral"

    return {
        "version_a": v1,
        "version_b": v2,
        "overall_verdict": verdict,
        "common_queries": len(common),
        "pass_rate_a": round(pass_v1, 3),
        "pass_rate_b": round(pass_v2, 3),
        "pass_rate_delta": net_delta,
        "metric_deltas": metric_deltas,
        "improved_queries": improved,
        "degraded_queries": degraded,
        "unchanged_count": len(unchanged),
    }
