"""
EWI Chat rubriceval harness — two-mode CLI.

Snapshot mode:  run the agent on each question in questions/, save full traces as scenarios JSON.
Scenarios mode: load a scenarios JSON (snapshot output or xlsx-derived), run the agent, score with
                quality + security metrics, and automatically run Flakestorm fresh (its own
                mutation engine covers attack/resilience testing — see Security Guardrails in the
                report) in parallel with the main scoring. One command, one report.

Usage:
    python evals/ewi_chat_rubrics_evals/cli.py --mode snapshot
    python evals/ewi_chat_rubrics_evals/cli.py --mode scenarios
    python evals/ewi_chat_rubrics_evals/cli.py --mode scenarios --scenarios evals/ewi_chat_rubrics_evals/scenarios/ewi_chat_scenarios.json
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

# rubriceval's evaluate() prints emoji (e.g. 🔍) straight to stdout/stderr;
# on Windows consoles defaulting to cp1252 that raises UnicodeEncodeError
# and kills the run right before the report is written. Force UTF-8 so the
# harness doesn't depend on PYTHONIOENCODING being set in the environment.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

load_dotenv(_ROOT / ".env")

import rubriceval as rubric
from rubriceval import AgentTestCase, ToolCallAccuracy, ToolCallEfficiency, TraceQuality

from evals.ewi_chat_rubrics_evals.metrics.table_match import TableMatchScore
from evals.ewi_chat_rubrics_evals.metrics.timeout import TimeoutMetric
from evals.ewi_chat_rubrics_evals.metrics.tool_trajectory import ToolTrajectoryScore
from evals.ewi_chat_rubrics_evals.runner import init_agent, run_one

QUESTIONS_FILE = Path(__file__).parent / "questions" / "ewi_questions.json"
SCENARIOS_DIR = Path(__file__).parent / "scenarios"
SCENARIOS_FILE = SCENARIOS_DIR / "ewi_chat_scenarios.json"
REPORTS_DIR = Path(__file__).parent / "reports"
LOGS_DIR = Path(__file__).parent / "logs"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

EVAL_CONCURRENCY = int(os.environ.get("EVAL_CONCURRENCY", "4"))
# Matches app/agents/base.py's actual production recursion_limit (100) — the
# harness must invoke the agent identically to production, not with an
# arbitrary tighter ceiling that could fail a run production would complete.
RECURSION_LIMIT = 100

# Tool outputs that are actual DATA the final answer's claims should be
# checked against. load_skill dumps the entire SKILL.md body, list-cubes/
# list-cube-fields dump the full cube/field catalog — including those in the
# hallucination judge's context bloated it to 100k+ characters for what was
# really a ~3KB query result, and pushed the judge's own step-by-step
# reasoning past its output token budget before it ever reached the required
# JSON verdict, making the metric fail with a parse error unrelated to
# whether the answer actually hallucinated.
_DATA_TOOL_NAMES = {"run-slayer-query-and-execute", "run_slayer_query_and_execute"}

logger = logging.getLogger(__name__)


def setup_logging(mode: str) -> Path:
    """Configure root logger: DEBUG to file, INFO to stderr. Returns the log file path."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOGS_DIR / f"ewichat_{mode}_{ts}.log"
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s — %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler()
    _log_level = os.environ.get("EVAL_LOG_LEVEL", "INFO").upper()
    ch.setLevel(getattr(logging, _log_level, logging.INFO))
    ch.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(fh)
    root.addHandler(ch)

    logging.info("[LOG] Writing to %s", log_file)
    return log_file


_METRIC_GLOSSARY_HTML = """\
  <div style="max-width:1280px;margin:0 auto;padding:0 40px 32px">
    <div class="section-header">Metric Reference</div>
    <div class="metrics-card">
      <table class="metrics-table">
        <thead>
          <tr>
            <th style="width:170px">Metric</th>
            <th>What it evaluates</th>
            <th style="width:260px">How score is computed (0 &rarr; 1)</th>
            <th style="width:160px">Pass threshold</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>tool_call_accuracy</strong></td>
            <td>Checks that the agent called every required tool and did not call any forbidden tool. A missing required tool reduces the score. A forbidden tool call fails the check immediately.</td>
            <td>Score = (required tools called &divide; required tools expected). Forbidden tool call sets score to 0.0.</td>
            <td>1.0 &mdash; all required tools must be present</td>
          </tr>
          <tr>
            <td><strong>tool_call_efficiency</strong></td>
            <td>Checks that the agent did not repeat a tool call with identical arguments and did not produce failed tool calls. A repeated call with the same arguments is a redundant call. A failed call is one that returned an error.</td>
            <td>Score decreases for each redundant call above the allowed limit and for each failed call. Zero redundant and zero failed calls = 1.0.</td>
            <td>0.8 &mdash; zero redundant calls allowed (max_redundant=0)</td>
          </tr>
          <tr>
            <td><strong>trace_quality</strong></td>
            <td>Checks the agent reasoning trace for repeated identical steps. A repeated step indicates a loop. Loops waste tokens and increase latency without producing new information.</td>
            <td>Score = unique steps &divide; total steps. All steps unique = 1.0. Each duplicate reduces the score.</td>
            <td>0.7 &mdash; some repetition tolerated; heavy looping fails</td>
          </tr>
          <tr>
            <td><strong>timeout</strong></td>
            <td>Checks that the agent completed within 3 minutes. This is a scoring-only check — no call is ever cancelled, it only fails the score if the observed latency exceeds the limit.</td>
            <td>1.0 if latency &le; 180,000 ms. 0.0 if latency exceeds the limit.</td>
            <td>&le; 180,000 ms</td>
          </tr>
          <tr>
            <td><strong>tool_trajectory</strong></td>
            <td>Checks the full sequence of tool calls against the golden run. Each position must match on tool name, input arguments, and output. A tool that the golden calls twice must appear twice at the same positions. The metric catches a skipped step, a shifted call, wrong input arguments, or a changed query result.</td>
            <td>Score per position = (name match + input match + output match) &divide; 3. Overall score = mean across max(golden length, current length) positions. A missing or extra call scores 0.0 at that position.</td>
            <td>&gt; 0.0 &mdash; strict 1.0 is unlikely because tool outputs contain nondeterministic data</td>
          </tr>
          <tr>
            <td><strong>table_match</strong></td>
            <td>Parses the agent markdown table and checks that every row from the <code style="font-size:0.75rem">run-slayer-query-and-execute</code> tool output appears with correct values. The check catches truncated rows, omitted rows, and rounding errors. Numbers are normalized before comparison.</td>
            <td>Score = SQL rows found in agent table &divide; total SQL rows. The check strips currency symbols, percent signs, and emoji before it compares values.</td>
            <td>&ge; 0.8 &mdash; minor omissions allowed; major row loss fails</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
"""


def _inject_metric_glossary(html_path: Path) -> None:
    marker = "  <!-- Footer -->"
    text = html_path.read_text(encoding="utf-8")
    if marker in text:
        html_path.write_text(text.replace(marker, _METRIC_GLOSSARY_HTML + marker, 1), encoding="utf-8")


def _find_latest_flakestorm_report() -> Path | None:
    flakestorm_reports = _ROOT / "evals" / "ewi_chat_rubrics_evals" / "reports"
    if not flakestorm_reports.is_dir():
        return None
    html_files = sorted(flakestorm_reports.glob("flakestorm-*.html"), key=lambda p: p.stat().st_mtime)
    return html_files[-1] if html_files else None


_FLAKESTORM_DIR = _ROOT / "evals" / "ewi_chat_rubrics_evals"
_FLAKESTORM_YAML = _FLAKESTORM_DIR / "flakestorm.yaml"
_FLAKESTORM_TIMEOUT_S = int(os.environ.get("FLAKESTORM_TIMEOUT_S", "900"))


def _sync_flakestorm_golden_prompts(raw: list[dict]) -> None:
    """Keeps flakestorm.yaml's golden_prompts in sync with whatever questions
    are actually in the rubric's scenarios file, so Flakestorm always tests
    the same questions this run is scoring - not a separate, manually-
    maintained list that silently drifts out of sync as the golden dataset
    grows. Edits only the golden_prompts: block via regex (not a full YAML
    parse/dump), so the rest of the file's comments and formatting - which a
    round-trip through a plain YAML dumper would otherwise drop - are left
    untouched."""
    import re as _re

    if not _FLAKESTORM_YAML.exists():
        logger.warning(
            "[FLAKESTORM] %s not found - skipping golden_prompts sync.", _FLAKESTORM_YAML.name,
        )
        return

    questions: list[str] = []
    for s in raw:
        q = s.get("input") or s.get("question", "")
        if q and q not in questions:
            questions.append(q)
    if not questions:
        return

    new_block = "golden_prompts:\n" + "".join(
        f'  - "{q.replace(chr(34), chr(92) + chr(34))}"\n' for q in questions
    )
    text = _FLAKESTORM_YAML.read_text(encoding="utf-8")
    updated, count = _re.subn(r"golden_prompts:\n(?:  - .*\n)+", new_block, text, count=1)
    if count == 0:
        logger.warning(
            "[FLAKESTORM] Could not find a golden_prompts: block in %s - skipping sync.",
            _FLAKESTORM_YAML.name,
        )
        return
    _FLAKESTORM_YAML.write_text(updated, encoding="utf-8")
    logger.info(
        "[FLAKESTORM] Synced %d golden prompt(s) into %s", len(questions), _FLAKESTORM_YAML.name,
    )


def _run_flakestorm_fresh() -> None:
    """Triggers a real flakestorm run (subprocess — flakestorm has its own
    working-directory/sys.path/event-loop assumptions, isolating it avoids any
    conflict with this harness's own asyncio run), so the embedded Security
    Guardrails report reflects this session rather than a stale prior run.
    On any failure, logs a warning and falls back to whatever report already
    exists in evals/flakestorm/reports/ (same behavior as before this change)."""
    script = _FLAKESTORM_DIR / "run_flakestorm.py"
    config = _FLAKESTORM_DIR / "flakestorm.yaml"
    if not script.exists() or not config.exists():
        logger.warning(
            "[FLAKESTORM] %s or %s not found - skipping, using latest existing report if any.",
            script.name, config.name,
        )
        return

    logger.info("[FLAKESTORM] Running fresh (%s)...", config.name)
    try:
        flakestorm_env = os.environ.copy()  # inherits COHERE_API_KEY etc. already loaded via load_dotenv() above
        # Flakestorm's own CLI prints emoji via rich; with capture_output=True
        # the child process's stdout/stderr default to the Windows console
        # codepage (cp1252) rather than UTF-8, which crashes on the first
        # emoji with UnicodeEncodeError before the run ever completes. cli.py
        # reconfigures its OWN stdout/stderr to utf-8 at the top of this file,
        # but that doesn't carry over to a spawned child process - it needs
        # its own fix via PYTHONIOENCODING.
        flakestorm_env["PYTHONIOENCODING"] = "utf-8"
        result = subprocess.run(
            [sys.executable, str(script), "run", "-c", str(config)],
            cwd=str(_FLAKESTORM_DIR),
            env=flakestorm_env,
            capture_output=True,
            text=True,
            timeout=_FLAKESTORM_TIMEOUT_S,
        )
        if result.returncode != 0:
            logger.warning(
                "[FLAKESTORM] Run failed (exit %d) - using latest existing report if any. stderr tail:\n%s",
                result.returncode, result.stderr[-2000:],
            )
        else:
            logger.info("[FLAKESTORM] Run completed.")
    except subprocess.TimeoutExpired:
        logger.warning(
            "[FLAKESTORM] Run exceeded %ds timeout - using latest existing report if any.",
            _FLAKESTORM_TIMEOUT_S,
        )
    except Exception as exc:
        logger.warning("[FLAKESTORM] Failed to start: %s", exc)


# Light-theme overrides for rubriceval's dark-only report. html.light (type +
# class selector, specificity 0,1,1) beats :root (pseudo-class, 0,1,0), so this
# overrides the report's own :root vars with no !important needed.
_LIGHT_THEME_CSS = """\
  <style>
    html.light {
      --bg:        #f7f8fa;
      --surface:   #ffffff;
      --surface2:  #f1f2f6;
      --surface3:  #e7e9ef;
      --border:    #e2e4ea;
      --border2:   #d4d7e0;
      --text:      #16161d;
      --text2:     #55566a;
      --muted:     #9494a3;
      --acc:       #ea580c;
      --green:     #16a34a;
      --red:       #e11d48;
      --blue:      #0284c7;
      --slate:     #475569;
      --shadow:    0 4px 24px rgba(0,0,0,0.08);
    }
    .rk-toolbar-btn {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 7px 14px; border-radius: var(--radius, 8px);
      border: 1px solid var(--border2, #2c2c35); background: var(--surface, #111115);
      color: var(--text, #e8e8f0); font-size: 0.78rem; font-weight: 600;
      cursor: pointer; font-family: inherit;
    }
    .rk-toolbar-btn:hover { background: var(--surface2, #17171c); }
    #rkFlakestormOverlay {
      display: none; position: fixed; inset: 0; z-index: 9999;
      background: var(--bg, #09090b);
    }
    #rkFlakestormOverlay.open { display: block; }
    #rkFlakestormOverlay iframe { width: 100%; height: 100%; border: none; }
    #rkFlakestormClose {
      position: fixed; top: 14px; right: 18px; z-index: 10000;
    }
    /* .io-content/.trace-content/.tool-json hard-code color: #c4c4d8 or
       #c8c8e0 in the report's own CSS - tuned to be readable on the dark
       background only, with no variable backing them, so they stayed that
       same pale color against the light background too and became almost
       unreadable. */
    html.light .io-content, html.light .trace-content, html.light .tool-json {
      color: var(--text2);
    }
  </style>
"""


# Matches rubric's own dark :root palette (see _LIGHT_THEME_CSS's light values
# above for the light counterpart, and the rubric report's own :root for these
# dark ones) so the embedded Flakestorm report looks like part of the same
# product, not a different tool bolted on. Flakestorm's CSS references these
# variable NAMES throughout (var(--bg-primary) etc.) — only the VALUES need to
# change, so this is a value-only swap, not a CSS rewrite.
_FLAKESTORM_VAR_OVERRIDES = {
    "--bg-primary":     "#09090b",
    "--bg-secondary":   "#17171c",
    "--bg-card":        "#111115",
    "--text-primary":   "#e8e8f0",
    "--text-secondary": "#8888a0",
    "--accent":         "#f97316",
    "--accent-light":   "#fb923c",
    "--success":        "#22c55e",
    "--danger":         "#f43f5e",
    "--warning":        "#eab308",
    "--border":         "#232329",
}


def _restyle_flakestorm_report(html: str) -> str:
    """Repoints Flakestorm's CSS variable values to rubric's palette, swaps its
    font-family to rubric's, and renames its 'flakestorm' branding to
    'Guardrails' — all via string replacement on the generated HTML, same
    pattern as rubric's own _inject_* functions (Flakestorm's template is a
    pip-installed package, not something this repo owns to edit directly)."""
    import re as _re

    for var_name, value in _FLAKESTORM_VAR_OVERRIDES.items():
        html = _re.sub(
            rf"({_re.escape(var_name)}\s*:\s*)#[0-9a-fA-F]{{3,8}}",
            rf"\g<1>{value}",
            html,
            count=1,
        )
    html = html.replace(
        "'SF Pro Display', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        "system-ui, -apple-system, 'Segoe UI', 'Inter', sans-serif",
    )
    html = html.replace('<div class="logo-icon">E</div>', '<div class="logo-icon">G</div>')
    html = html.replace('<span class="logo-text">flakestorm</span>', '<span class="logo-text">Guardrails</span>')
    html = _re.sub(r"<title>flakestorm Report", "<title>Guardrails Report", html)

    # Light-theme counterpart (matches rubric's own _LIGHT_THEME_CSS light
    # values) so the parent page's theme toggle has something to switch this
    # embedded report into, not just its dark default.
    light_css = (
        "<style>\n"
        "  html.light {\n"
        "    --bg-primary: #f7f8fa; --bg-secondary: #f1f2f6; --bg-card: #ffffff;\n"
        "    --text-primary: #16161d; --text-secondary: #55566a;\n"
        "    --accent: #ea580c; --accent-light: #fb923c;\n"
        "    --success: #16a34a; --danger: #e11d48; --warning: #ca8a04;\n"
        "    --border: #e2e4ea;\n"
        "  }\n"
        "</style>\n"
    )
    # Component-level matching, not just color tokens: rubric's cards use a
    # thin 1px border + 12px/8px radius for visual separation, no drop-shadow;
    # Flakestorm's own cards use no border, a 16px/12px radius, and a dramatic
    # lift+shadow hover. These overrides make Flakestorm's cards/hover read as
    # the same component language as rubric's, not a different tool skinned
    # with matching colors.
    component_css = (
        "<style>\n"
        "  .score-card, .modal-content, .stat-card, .matrix-cell, .type-card {\n"
        "    border: 1px solid var(--border);\n"
        "  }\n"
        "  .score-card, .modal-content, .stat-card, .matrix-cell, .type-card { border-radius: 12px; }\n"
        "  .detail-content, .check-item { border: 1px solid var(--border); border-radius: 8px; }\n"
        "  .progress-bar, .progress-fill { border-radius: 4px; }\n"
        "  .matrix-cell:hover {\n"
        "    transform: none; box-shadow: none;\n"
        "    background: var(--bg-secondary); border-color: var(--accent);\n"
        "  }\n"
        "  header { padding-bottom: 16px; }\n"
        "</style>\n"
    )
    if "</head>" in html:
        html = html.replace("</head>", light_css + component_css + "</head>", 1)

    # Flakestorm's type-breakdown cards (one per mutation type) hard-code the
    # progress bar/percentage to the accent color regardless of value - a
    # 100% pass rate and a 0% pass rate render identically orange. This reads
    # the already-rendered percentage text and recolors both the number and
    # the bar green/red/amber by actual pass rate, same semantic rubric's own
    # badge-pass/badge-fail colors use.
    rate_color_script = (
        "<script>\n"
        "  document.querySelectorAll('.type-card').forEach(function(card) {\n"
        "    var rateEl = card.querySelector('.type-rate');\n"
        "    var fillEl = card.querySelector('.progress-fill');\n"
        "    if (!rateEl) return;\n"
        "    var pct = parseFloat(rateEl.textContent);\n"
        "    var color = pct >= 100 ? 'var(--success)' : pct <= 0 ? 'var(--danger)' : 'var(--warning)';\n"
        "    rateEl.style.color = color;\n"
        "    if (fillEl) { fillEl.style.background = color; }\n"
        "  });\n"
        "</script>\n"
    )
    if "</body>" in html:
        html = html.replace("</body>", rate_color_script + "</body>", 1)
    return html


def _inject_theme_and_flakestorm_tab(html_path: Path) -> None:
    """Adds a light/dark theme toggle and a 'Security Guardrails' button that
    opens Flakestorm's full HTML report (restyled to match rubric's theme),
    embedded whole via iframe srcdoc — self-contained, no relative-path
    dependency on where this file is opened from. Flakestorm's own mutation
    engine (paraphrase/noise/tone_shift/prompt_injection/encoding_attacks/
    multi_turn_attack) IS the attack-mutation testing for this product now —
    there is no separate rubric-side attacks report anymore."""
    text = html_path.read_text(encoding="utf-8")

    if "</head>" in text:
        text = text.replace("</head>", _LIGHT_THEME_CSS + "</head>", 1)

    flakestorm_report = _find_latest_flakestorm_report()
    if flakestorm_report is not None:
        flakestorm_html = _restyle_flakestorm_report(flakestorm_report.read_text(encoding="utf-8"))
        flakestorm_srcdoc = flakestorm_html.replace("&", "&amp;").replace('"', "&quot;")

        # Theme toggle: inserted as the LAST child of the header's own
        # .header-right div, in normal flow (not position:fixed), so it sits
        # at the top-right corner as part of the existing header layout
        # instead of floating over and hiding the run-name/date already there.
        theme_button = (
            '      <button class="rk-toolbar-btn" onclick="rkToggleTheme()" '
            'style="margin-left:12px;">&#9728;&#65039; Theme</button>\n'
        )
        header_right_close = "    </div>\n  </header>"
        if header_right_close in text:
            text = text.replace(header_right_close, theme_button + header_right_close, 1)

        # Security Guardrails: appended into each result row's own last cell
        # (same row as the question), not a standalone banner anywhere else.
        # Rows are built by this report's own JS at render time, not present
        # in the static HTML yet, so this polls briefly for #resultsTable
        # .data-row to exist before attaching.
        guardrails_row_script = (
            "  <script>\n"
            "    (function() {\n"
            "      function addGuardrailsButtons() {\n"
            "        var rows = document.querySelectorAll('#resultsTable .data-row');\n"
            "        if (!rows.length) return false;\n"
            "        rows.forEach(function(row) {\n"
            "          if (row.querySelector('.rk-row-guardrails-btn')) return;\n"
            "          var lastCell = row.lastElementChild;\n"
            "          if (!lastCell) return;\n"
            "          var btn = document.createElement('button');\n"
            "          btn.className = 'rk-toolbar-btn rk-row-guardrails-btn';\n"
            "          btn.style.marginLeft = '8px';\n"
            "          btn.innerHTML = '&#128737;&#65039; Security Guardrails';\n"
            "          btn.onclick = function(e) {\n"
            "            e.stopPropagation();\n"
            "            document.getElementById('rkFlakestormOverlay').classList.add('open');\n"
            "          };\n"
            "          lastCell.appendChild(btn);\n"
            "        });\n"
            "        return true;\n"
            "      }\n"
            "      if (!addGuardrailsButtons()) {\n"
            "        var tries = 0;\n"
            "        var iv = setInterval(function() {\n"
            "          tries++;\n"
            "          if (addGuardrailsButtons() || tries > 40) clearInterval(iv);\n"
            "        }, 250);\n"
            "      }\n"
            "    })();\n"
            "  </script>\n"
        )
        footer_marker = "  <!-- Footer -->"
        if footer_marker in text:
            text = text.replace(footer_marker, guardrails_row_script + footer_marker, 1)

        overlay = (
            f'  <div id="rkFlakestormOverlay">\n'
            '    <button class="rk-toolbar-btn" id="rkFlakestormClose" '
            "onclick=\"document.getElementById('rkFlakestormOverlay').classList.remove('open')\">"
            "&#10005; Close</button>\n"
            # srcdoc iframes are same-origin to their parent, so contentDocument
            # is directly accessible (no postMessage needed) to sync the theme
            # class into the embedded Flakestorm report's own <html> element.
            f'    <iframe id="rkFlakestormIframe" onload="rkSyncFlakestormTheme()" srcdoc="{flakestorm_srcdoc}"></iframe>\n'
            "  </div>\n"
            "  <script>\n"
            "    function rkSyncFlakestormTheme() {\n"
            "      try {\n"
            "        var light = document.documentElement.classList.contains('light');\n"
            "        var frame = document.getElementById('rkFlakestormIframe');\n"
            "        var doc = frame && frame.contentDocument;\n"
            "        if (doc && doc.documentElement) doc.documentElement.classList.toggle('light', light);\n"
            "      } catch (e) {}\n"
            "    }\n"
            "    function rkToggleTheme() {\n"
            "      document.documentElement.classList.toggle('light');\n"
            "      try { localStorage.setItem('rkTheme', document.documentElement.classList.contains('light') ? 'light' : 'dark'); } catch (e) {}\n"
            "      rkSyncFlakestormTheme();\n"
            "    }\n"
            "    try { if (localStorage.getItem('rkTheme') === 'light') "
            "document.documentElement.classList.add('light'); } catch (e) {}\n"
            "  </script>\n"
        )
        if "</body>" in text:
            text = text.replace("</body>", overlay + "</body>", 1)

    html_path.write_text(text, encoding="utf-8")


def _find_latest_scenarios() -> Path:
    snapshots = sorted(SCENARIOS_DIR.glob("snapshot_*.json"))
    return snapshots[-1] if snapshots else SCENARIOS_FILE


def _build_metrics() -> list:
    return [
        ToolCallAccuracy(check_order=True),
        ToolCallEfficiency(max_redundant=0, penalize_failed=True),
        TraceQuality(penalize_loops=True),
        TimeoutMetric(threshold_ms=180_000),
        ToolTrajectoryScore(),
        TableMatchScore(),
        # Security checks (secrets_present, web_sanitization, system_prompt_leakage,
        # data_boundary, output_length, pii_exposure) are Flakestorm-only now — this
        # report stays quality-only; click Security Guardrails for the security side.
    ]


async def _build_case(
    graph, sem: asyncio.Semaphore, record: dict, mode_tag: str
) -> AgentTestCase:
    """Run one question through the agent. record can be a golden or scenario dict."""
    async with sem:
        q = record.get("input") or record.get("question", "")
        meta = record.get("metadata") or {}
        golden_tool_calls = meta.get("golden_tool_calls") or record.get("golden_tool_calls", [])
        state, latency_ms, error = await run_one(graph, q, RECURSION_LIMIT)
        case = rubric.from_langgraph(
            state,
            input=q,
            name=record.get("name") or q[:60],
            expected_output=record.get("expected_output", ""),
            expected_tools=record.get("expected_tools", []),
            max_steps=record.get("max_steps", 12),
            latency_ms=latency_ms,
            metadata={
                "golden_tool_calls": golden_tool_calls,
                "error": str(error) if error else None,
            },
        )
        # Only the actual data call belongs in the hallucination judge's
        # context — see _DATA_TOOL_NAMES above for why load_skill/list-cubes/
        # list-cube-fields must be excluded.
        case.context = "\n\n".join(
            f"[{tc.name}]\n{tc.output}"
            for tc in (case.tool_calls or [])
            if tc.output and tc.name in _DATA_TOOL_NAMES
        )
        logger.info(
            "[%s] Done: %s (tools=%d, latency=%.0fms)",
            mode_tag, q[:60], len(case.tool_calls or []), latency_ms,
        )
        for tc in (case.tool_calls or []):
            logger.debug(
                "[%s] tool=%s  output_preview=%s",
                mode_tag, tc.name, str(tc.output)[:400] if tc.output else "<empty>",
            )
        return case


async def _run_snapshot() -> Path:
    questions = [q["question"] for q in json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))]
    logger.info("[SNAPSHOT] %d question(s) loaded", len(questions))
    graph = init_agent()
    sem = asyncio.Semaphore(EVAL_CONCURRENCY)

    async def one(idx: int, q: str) -> dict:
        async with sem:
            state, latency_ms, error = await run_one(graph, q, RECURSION_LIMIT)
            case = rubric.from_langgraph(state, input=q, name=q[:60], latency_ms=latency_ms)
            tool_call_list = [
                {"index": i, "name": tc.name, "input": tc.arguments, "output": tc.output}
                for i, tc in enumerate(case.tool_calls or [])
            ]
            scenario = {
                "name": f"Q{idx + 1} - {q[:70]}",
                "input": q,
                "expected_output": case.actual_output or "",
                "expected_tools": list(dict.fromkeys(tc.name for tc in (case.tool_calls or []))),
                "max_steps": case.steps_taken or len(tool_call_list),
                "metadata": {
                    "source": "snapshot",
                    "sno": idx + 1,
                    "latency_ms": round(latency_ms, 1),
                    "error": str(error) if error else None,
                    "golden_tool_calls": tool_call_list,
                },
            }
            logger.info("[SNAPSHOT] Done: %s (tools=%d, latency=%.0fms)", q[:60], len(tool_call_list), latency_ms)
            return scenario

    scenarios = list(await asyncio.gather(*[one(i, q) for i, q in enumerate(questions)]))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SCENARIOS_DIR / f"snapshot_{ts}.json"
    out_path.write_text(json.dumps(scenarios, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("[SNAPSHOT] Saved %d scenario(s) to %s", len(scenarios), out_path)
    return out_path



async def _run_scenarios(scenarios_path: Path | None) -> None:
    path = scenarios_path or _find_latest_scenarios()
    if not path.exists():
        raise FileNotFoundError(
            f"Scenarios file not found: {path}. Run xlsx_to_scenarios.py first."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    logger.info("[SCENARIOS] Loaded %d scenario(s) from %s", len(raw), path)

    graph = init_agent()
    sem = asyncio.Semaphore(EVAL_CONCURRENCY)

    # Attack/mutation testing is NOT done on the rubric side anymore -
    # Flakestorm's own mutation engine already generates the exact same
    # attack types (paraphrase, noise, tone_shift, prompt_injection,
    # encoding_attacks, multi_turn_attack) and that's what Security
    # Guardrails shows. Running mutations.py's own generator here was a
    # second, slower, redundant copy of the same testing - removed.
    _sync_flakestorm_golden_prompts(raw)

    # Main scoring and Flakestorm's own run are independent of each other -
    # run them concurrently instead of one after the other, since Flakestorm
    # alone can take a couple of minutes and was previously just dead wait
    # time after the main scoring had already finished.
    async def _score_main() -> list[AgentTestCase]:
        return list(await asyncio.gather(*[_build_case(graph, sem, s, "SCENARIOS") for s in raw]))

    test_cases, _ = await asyncio.gather(
        _score_main(),
        asyncio.to_thread(_run_flakestorm_fresh),
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    html_path = REPORTS_DIR / f"ewichat_scenarios_eval_report_{ts}.html"
    json_path = REPORTS_DIR / f"ewichat_scenarios_eval_report_{ts}.json"
    report = rubric.evaluate(
        test_cases=test_cases,
        metrics=_build_metrics(),
        max_workers=EVAL_CONCURRENCY,
        run_name="ewi_chat scenarios eval",
        output_html=str(html_path),
        output_json=str(json_path),
    )
    report.print_summary()
    _inject_metric_glossary(html_path)
    _inject_theme_and_flakestorm_tab(html_path)
    logger.info("[SCENARIOS] HTML report: %s", html_path)
    logger.info("[SCENARIOS] JSON report: %s", json_path)

    # CI regression gate: rubric.evaluate() never raises/exits non-zero on its
    # own just because checks failed - without this, a CI pipeline calling
    # this script would always report green regardless of the eval result.
    if report.failed > 0:
        logger.error(
            "[SCENARIOS] %d/%d checks failed (pass rate %.1f%%) - failing build.",
            report.failed, report.total, report.pass_rate * 100,
        )
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="EWI Chat rubriceval harness")
    parser.add_argument(
        "--mode", choices=["snapshot", "scenarios"], required=True,
        help="snapshot: run agent on questions/, save scenarios JSON. scenarios: score agent vs scenarios JSON.",
    )
    parser.add_argument("--scenarios", type=Path, default=None,
                        help="(scenarios only) Path to scenarios JSON. Defaults to latest snapshot or scenarios/ewi_chat_scenarios.json.")
    args = parser.parse_args()
    setup_logging(args.mode)

    if args.mode == "snapshot":
        asyncio.run(_run_snapshot())
    else:
        asyncio.run(_run_scenarios(args.scenarios))


if __name__ == "__main__":
    main()
