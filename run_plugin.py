"""
run_plugin.py — Standalone LLM Comparison Plugin
=================================================
Run this INSTEAD of the full starter app.
Does NOT require PocketBase or any authentication.

Usage:
    cd C:/Users/PAPARAO/Downloads/fiserv/sp-starter-app-template
    venv\\Scripts\\activate
    python run_plugin.py

Then open: http://localhost:8765/plugin/compare
"""

import os
import sys
from pathlib import Path

# ── 0. Load .env ──────────────────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

# ── 1. Add src to path and set CWD ───────────────────────────────────────────
src_dir = Path(__file__).parent / "src"
sys.path.insert(0, str(src_dir))
os.chdir(src_dir)

# ── 2. Patch PocketbaseCheckpointSaver → MemorySaver BEFORE agent imports ────
from langgraph.checkpoint.memory import MemorySaver                            # noqa: E402


class _CompatibleMemorySaver(MemorySaver):
    def __init__(self, client=None, agent_id=None):
        super().__init__()


import app.agents.checkpointer as _cp_mod                                      # noqa: E402
_cp_mod.PocketbaseCheckpointSaver = _CompatibleMemorySaver                     # type: ignore

from app.core import pocketbase as _pb_mod                                     # noqa: E402
_pb_mod.get_pb_admin_client = lambda: None                                     # type: ignore

# ── 3. Imports ────────────────────────────────────────────────────────────────
import uvicorn                                                                  # noqa: E402
from fastapi import FastAPI, Request                                            # noqa: E402
from fastapi.responses import HTMLResponse                   # noqa: E402
from fastapi.staticfiles import StaticFiles                                     # noqa: E402
from fastapi.templating import Jinja2Templates                                  # noqa: E402

from app.agents.registry import agent_registry                                 # noqa: E402
from app.core.logging import configure_logging                                 # noqa: E402
from app.plugin.config import PLUGIN_MODELS                                    # noqa: E402
from app.routers.plugin.comparison_router import router as plugin_router       # noqa: E402
from app.routers.plugin.vqr_router import router as vqr_router                # noqa: E402
from app.routers.plugin.rlm_router import router as rlm_router                # noqa: E402
from app.services.lidar_db import init_db_engine                               # noqa: E402

# ── 4. Setup ──────────────────────────────────────────────────────────────────
configure_logging()
init_db_engine()
agent_registry.auto_discover()

discovered = agent_registry.list_agents()
print(f"\n  Discovered {len(discovered)} agent(s): {[a.name for a in discovered]}")

# ── 5. Create app ─────────────────────────────────────────────────────────────
app = FastAPI(title="AI Eval Plugin", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates", auto_reload=True)


def _get_agent_system_prompt(agent_id: str) -> str:
    agent_class = agent_registry.get_agent_class(agent_id)
    if not agent_class:
        return ""
    try:
        return agent_class.get_config().prompts.system_prompt or ""
    except Exception:
        return ""


# ── Override the compare page to serve standalone template ───────────────────
# Must be registered BEFORE including the router so it takes precedence.
@app.get("/plugin/compare", response_class=HTMLResponse, name="comparison_page")
async def comparison_page(request: Request):
    agents = [a for a in agent_registry.list_agents() if getattr(a, "enabled", True)]
    agent_system_prompts = {a.id: _get_agent_system_prompt(a.id) for a in agents}
    response = templates.TemplateResponse(
        "plugin/comparison_standalone.jinja.html",
        {
            "request": request,
            "agents": agents,
            "preconfigured_models": PLUGIN_MODELS,
            "agent_system_prompts": agent_system_prompts,
        },
    )
    response.headers["Cache-Control"] = "no-store"
    return response


# ── Include plugin routers ───────────────────────────────────────────────────
app.include_router(plugin_router)
app.include_router(vqr_router)
app.include_router(rlm_router)


# ── 6. Start ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PLUGIN_PORT", 8765))
    print(f"\n{'='*55}")
    print(f"  AI Eval Plugin")
    print(f"  http://localhost:{port}/plugin")
    print(f"{'='*55}\n")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
