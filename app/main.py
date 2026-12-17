"""FastAPI application."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from sqlalchemy import text

from app import __version__
from app.api import articles, decks, ingest
from app.db.session import get_engine, session_scope
from app.jobs import fail_interrupted_jobs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        await fail_interrupted_jobs()
    except Exception:  # stay up, so /health can report what is wrong
        logger.exception("Startup could not reach the database. Has `alembic upgrade head` run?")
    yield
    await get_engine().dispose()


app = FastAPI(
    title="NewsDeck AI",
    version=__version__,
    description="Turns news coverage into cited PowerPoint decks. No claim without a source.",
    lifespan=lifespan,
)
for module in (ingest, articles, decks):
    app.include_router(module.router)


@app.get("/health", tags=["system"])
async def health(response: Response) -> dict[str, str]:
    """Liveness plus a database round trip."""
    try:
        async with session_scope() as session:
            await session.execute(text("SELECT 1"))
    except Exception:
        logger.exception("Health check could not reach the database")
        response.status_code = 503
        return {"status": "degraded", "database": "unavailable"}
    return {"status": "ok", "database": "ok"}
