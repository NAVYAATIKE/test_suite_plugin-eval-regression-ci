# app/main.py

import importlib
import logging
from pathlib import Path

from app.core.config import settings
from app.core.events import lifespan
from app.core.pocketbase import get_pb_client
from app.middlewares.add_https_proxy import add_https_proxy_middleware
from app.middlewares.add_user_menu import AddUserMenuMiddleware
from app.middlewares.app_logging import add_logging_middleware
from app.routers.exception_handler import ExceptionResponseFactory, validation_exception_handler
from app.services.auth import SessionPocketBaseAuthBackend
from fastapi import APIRouter, FastAPI, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.middleware.sessions import SessionMiddleware

logger = logging.Logger("APP")


def include_routers_dynamically(app: FastAPI):
    """
    Dynamically loads and includes all FastAPI APIRouters found in the 'app.routers' directory.

    This uses a configuration map for routers that require specific prefixes or tags,
    and falls back to simple inclusion for all other routers.

    IMPORTANT: Routers with catch-all patterns (like default_router) must be included last
    to avoid intercepting routes from other routers.
    """
    # 1. Define custom configurations for routers that need specific prefixes/tags
    # Use the module stem name (e.g., 'auth_router' from 'auth_router.py') as the key.
    router_configs = {
        # module_name: (prefix, tags)
        "auth_router": ("/auth", ["Auth"]),
        "agents_router": ("/agents/ui", ["Agents, UI"]),
        "agent_protocol_router": ("/agents", ["Agents"]),
    }

    # 2. Locate the routers directory relative to this file (app/main.py)
    # Assumes app/main.py is in the 'app' directory, and routers are in 'app/routers'.
    router_dir = Path(__file__).parent / "routers"

    # 3. Base package name for dynamic imports
    base_package = "app.routers"

    # 4. Collect all router modules first, then sort them so default_router is last
    router_files = []
    for file_path in router_dir.rglob("*.py"):
        module_name_raw = file_path.stem

        # Skip __init__.py and exception_handler.py (which is imported explicitly below)
        if module_name_raw in ["__init__", "exception_handler"]:
            continue

        # Build dotted suffix relative to router_dir so subdirectories work correctly
        # e.g. plugin/comparison_router.py → "plugin.comparison_router"
        module_suffix = ".".join(file_path.relative_to(router_dir).with_suffix("").parts)
        router_files.append((file_path, module_name_raw, module_suffix))

    # Sort router files: default_router must be last (catch-all route)
    # All other routers are sorted alphabetically for consistent ordering
    router_files.sort(key=lambda x: (x[1] == "default_router", x[1]))

    # 5. Iterate over sorted router files
    for file_path, module_name_raw, module_suffix in router_files:
        module_full_path = f"{base_package}.{module_suffix}"

        try:
            # Dynamically import the module
            router_module = importlib.import_module(module_full_path)
        except ImportError as e:
            logger.error(f"Error importing router module {module_full_path}: {e}")
            continue

        # 6. Check if a variable named 'router' of type APIRouter exists
        if hasattr(router_module, "router") and isinstance(
            getattr(router_module, "router"), APIRouter
        ):
            router = getattr(router_module, "router")

            # 7. Apply custom configuration or default inclusion
            if module_name_raw in router_configs:
                prefix, tags = router_configs[module_name_raw]
                app.include_router(router, prefix=prefix, tags=tags)  # pyright: ignore[reportArgumentType]
                logger.debug(
                    f"[Dynamic Router] Included: {module_name_raw} with prefix='{prefix}' and tags={tags}"
                )
            else:
                # Default inclusion (matches original behavior for misc/page/examples routers)
                app.include_router(router)
                logger.debug(f"[Dynamic Router] Included: {module_name_raw} (default inclusion)")

        else:
            logger.warning(
                f"[Dynamic Router] Skipped: {module_name_raw} (No 'router' object found)"
            )


def create_application() -> FastAPI:
    """
    Create the FastAPI application with all the configurations, including:
    - Add middlewares
    - Dynamically load routers in the app.routers package
    - Configure lifespan
    - Mount static path
    - Set up exception handlers
    """
    app = FastAPI(
        title=settings.app_title,
        description=settings.app_title,
        debug=settings.development_mode,
        openapi_url="/openapi.json" if settings.development_mode else None,
        lifespan=lifespan,
        generate_unique_id_function=lambda router: f"{router.tags[0]}-{router.name}",
    )

    # IMPORTANT: Middleware order matters! Add in reverse order of execution

    # 7. User menu middleware
    app.add_middleware(AddUserMenuMiddleware)

    # 1. Authentication middleware (processed last, needs session)
    pb_client_instance = get_pb_client()
    auth_backend = SessionPocketBaseAuthBackend(pb_client=pb_client_instance)
    app.add_middleware(AuthenticationMiddleware, backend=auth_backend)

    # 2. HTTPS proxy middleware
    add_https_proxy_middleware(app)

    # 3. Compression middleware
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    # 4. Logging middleware
    add_logging_middleware(app)

    # 5. CORS middleware
    if settings.backend_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[settings.backend_cors_origins],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # 6. Session middleware (processed first, must be available for auth)
    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.secret_key,
        session_cookie="rk_session",
        max_age=30 * 24 * 60 * 60,  # 30 days
        same_site="lax",
        https_only=not settings.development_mode,
    )

    # Static files mount
    app.mount(
        path="/static",
        app=StaticFiles(directory="app/static"),
        name="static",
    )

    # Include routers
    include_routers_dynamically(app)

    # Exception handlers
    app.add_exception_handler(
        status.HTTP_401_UNAUTHORIZED, ExceptionResponseFactory(status.HTTP_401_UNAUTHORIZED)
    )
    app.add_exception_handler(
        status.HTTP_404_NOT_FOUND, ExceptionResponseFactory(status.HTTP_404_NOT_FOUND)
    )
    app.add_exception_handler(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        ExceptionResponseFactory(status.HTTP_500_INTERNAL_SERVER_ERROR),
    )
    app.add_exception_handler(RequestValidationError, validation_exception_handler)  # pyright: ignore[reportArgumentType]

    return app


# The main FastAPI application instance
reknew_app = create_application()
