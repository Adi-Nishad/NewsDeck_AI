"""Ingestion endpoint."""

import asyncio

from fastapi import APIRouter, HTTPException, Query

from app.ingestion.pipeline import IngestReport, run_ingestion

router = APIRouter(prefix="/ingest", tags=["ingestion"])
_lock = asyncio.Lock()


@router.post("/run")
async def run(
    topic: str | None = Query(None, max_length=200, description="Keyword for NewsAPI, if set up"),
) -> IngestReport:
    """Run ingestion now and return what happened to every item."""
    if _lock.locked():
        raise HTTPException(409, "An ingestion run is already in progress")
    async with _lock:
        return await run_ingestion(topic)
