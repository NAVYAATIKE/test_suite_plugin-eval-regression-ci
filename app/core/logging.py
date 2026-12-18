# app/core/logging.py

"""
Logging configuration for the application using Loguru.
This module sets up multiple loggers for different components of the application,
including the main application, agent framework, web requests, and individual agents.
It also intercepts standard logging messages and redirects them to Loguru.
"""

import logging
import sys
import traceback
from pathlib import Path
from threading import Lock

import logfire
from app.core.config import settings
from loguru import logger

# Globals for on-demand agent sink creation
_agent_sinks = set()
_agent_sink_lock = Lock()

# configure logfire
logfire.configure(
    send_to_logfire="if-token-present",
    service_name=settings.app_title,
    # never send logs to the console
    console=False,
)


class InterceptHandler(logging.Handler):
    """
    Intercepts standard logging messages and redirects them to Loguru.
    """

    def emit(self, record):
        # Get corresponding Loguru level if it exists
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # Find caller from where originated the logged message
        frame, depth = logging.currentframe(), 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        # Bind the original logger name to the extra dict and log
        logger.bind(original_name=record.name).opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def configure_logging():
    """
    Configures Loguru loggers.
    This function sets up sinks for console, application, agent framework,
    and intercepted uvicorn access logs.
    """

    # This patcher ensures that all records have a 'component', defaulting to 'app'.
    def component_patcher(record):
        if "extra" not in record:
            record["extra"] = {}
        if "component" not in record["extra"]:
            record["extra"]["component"] = "app"

    logger.patch(component_patcher)

    # Remove default handler
    logger.remove()

    # Console logger
    if settings.log_to_console:
        logger.add(
            sys.stdout,
            level=settings.app_log_level,
            format=(
                "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
                "<level>{message}</level>"
            ),
            colorize=True,
        )

    log_dir = Path(settings.logfile_path)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Main application file logger
    logger.add(
        log_dir / "app.log",
        level=settings.app_log_level,
        rotation="10 MB",
        retention="10 days",
        enqueue=True,
        backtrace=True,
        diagnose=True,
        format="{time} {level} {name}:{function}:{line} {message}",
        filter=lambda record: record["extra"].get("component") not in ["agent", "agent_framework"]
        and record["extra"].get("original_name") != "uvicorn.access",
    )

    # General agents file logger
    logger.add(
        log_dir / "agents.log",
        level=settings.agent_framework_log_level,
        rotation="10 MB",
        retention="10 days",
        enqueue=True,
        backtrace=True,
        diagnose=True,
        format="{time} {level} {name}:{function}:{line} {message}",
        filter=lambda record: record["extra"].get("component") == "agent_framework",
    )

    # Uvicorn access logs file logger
    logger.add(
        log_dir / "requests.log",
        level=settings.request_log_level,
        rotation="10 MB",
        retention="10 days",
        enqueue=True,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
        filter=lambda record: record["extra"].get("original_name") == "uvicorn.access",
    )

    # Intercept standard logging messages after all loguru sinks are configured
    logging.basicConfig(handlers=[InterceptHandler()], level=settings.app_log_level, force=True)

    # Add Logfire handler to existing Loguru configuration
    logger.add(logfire.loguru_handler()["sink"], level=settings.app_log_level)
    logfire.instrument_litellm()
    logfire.instrument_pydantic(record="failure")
    logfire.instrument_openai()

    # In-memory ring buffer for the plugin log viewer (GET /plugin/logs)
    try:
        from app.plugin.log_buffer import push as _logbuf_push  # noqa: PLC0415

        def _logbuf_sink(message):  # noqa: ANN001
            record = message.record
            # Skip uvicorn HTTP access logs — they are request noise, not app logs
            if record["extra"].get("original_name") == "uvicorn.access":
                return
            # Skip litellm's noisy HTTP request lines (LiteLLM-namespaced and root logger)
            msg = record["message"]
            original = record["extra"].get("original_name", "")
            if record["level"].name == "INFO" and (
                "LiteLLM completion() model=" in msg
                or "router.completion() model=" in msg
                or (original.startswith("LiteLLM") and ("completion()" in msg or "router.completion()" in msg))
            ):
                return
            _logbuf_push(
                level=record["level"].name,
                module=(
                    record["extra"].get("service_module")
                    or record["extra"].get("router")
                    or record["name"].split(".")[-1]
                ),
                message=record["message"],
            )

        logger.add(_logbuf_sink, level="DEBUG", format="{message}", enqueue=False)
    except ImportError:
        pass

    # Manually override uvicorn's access logger to use our interceptor
    uvicorn_access_logger = logging.getLogger("uvicorn.access")
    uvicorn_access_logger.handlers = [InterceptHandler()]
    uvicorn_access_logger.propagate = False

    # Manually override litellm's logger to use our interceptor
    litellm_logger = logging.getLogger("LiteLLM")
    litellm_logger.handlers = [InterceptHandler()]
    litellm_logger.propagate = False

    # Intercept httpx/httpcore/fastmcp so their warnings/errors appear in the plugin log UI
    for _lib in ["httpx", "httpcore", "fastmcp", "anyio"]:
        _lib_logger = logging.getLogger(_lib)
        _lib_logger.handlers = [InterceptHandler()]
        _lib_logger.propagate = False

    # Capture uncaught exceptions and stderr tracebacks into loguru
    _original_excepthook = sys.excepthook

    def _loguru_excepthook(exc_type, exc_value, exc_tb):
        logger.opt(exception=(exc_type, exc_value, exc_tb)).error("Uncaught exception")
        _original_excepthook(exc_type, exc_value, exc_tb)

    sys.excepthook = _loguru_excepthook


# Bind the main application logger
app_logger = logger.bind(component="app")
agent_framework_logger = logger.bind(component="agent_framework")


def get_app_logger():
    """
    Retrieves and returns the application-specific logger.
    """
    return app_logger


def get_agent_framework_logger():
    """
    Retrieves and returns the agent framework logger.
    """
    return agent_framework_logger


def get_agent_logger(agent_id: str):
    """
    Retrieves a logger for a specific agent.
    """
    global _agent_sinks  # noqa: PLW0602
    with _agent_sink_lock:
        if agent_id not in _agent_sinks:
            log_dir = Path(settings.logfile_path)
            logger.add(
                log_dir / f"agent_{agent_id}.log",
                level=settings.agent_log_level,
                rotation="10 MB",
                retention="10 days",
                enqueue=True,
                backtrace=True,
                diagnose=True,
                format="{time} {level} [{extra[component]}:{extra[agent_id]}] {name}:{function}:{line} {message}",
                filter=lambda record: record.get("extra", {}).get("agent_id") == agent_id,
            )
            _agent_sinks.add(agent_id)

    return logger.bind(component="agent", agent_id=agent_id)


def shutdown_logging():
    """
    Waits for all enqueued messages to be processed.
    """
    logger.complete()


def instrument_requests(app):
    """
    Instruments FastAPI app to log requests using Loguru.
    """
    logfire.instrument_fastapi(app)
