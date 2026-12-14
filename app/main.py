"""FastAPI app factory: `uvicorn app.main:app`.

At startup: create audit.db's tables and build the graph, loading the filings_kb embedding and
rerank models once (SPEC.md: load models once at startup).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import routes
from app.core.config import get_settings
from app.core.db import init_audit_db


def create_app(warm: bool = True) -> FastAPI:
    s = get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        init_audit_db(s.AUDIT_DB_PATH).close()
        if warm:
            routes._graph()  # builds the graph and warms filings_kb models (cached)
        yield
        if routes._executor is not None:
            routes._executor.shutdown(wait=False, cancel_futures=True)
            routes._executor = None

    app = FastAPI(title="Equity Research Copilot", version="0.5.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in s.STREAMLIT_ORIGIN.split(",") if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.include_router(routes.router)
    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
