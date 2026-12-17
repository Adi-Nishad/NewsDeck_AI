"""FastAPI application."""

import logging

from fastapi import FastAPI, Response
from sqlalchemy import text

from app import __version__
from app.api import ingest
from app.db.session import session_scope

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="NewsDeck AI",
    version=__version__,
    description="Turns news coverage into cited PowerPoint decks. No claim without a source.",
)
app.include_router(ingest.router)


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
