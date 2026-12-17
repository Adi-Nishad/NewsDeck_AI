"""Test setup: offline providers and a throwaway Postgres + pgvector.

Database tests use TEST_DATABASE_URL if it is set (its tables are truncated!), otherwise an
embedded Postgres from the `pgserver` dev dependency. With neither, they are skipped.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["LLM_PROVIDER"] = "fake"
os.environ["EMBED_PROVIDER"] = "fake"
os.environ["NEWSAPI_KEY"] = ""

import pytest
from sqlalchemy import text

from app.config import get_settings
from app.db.session import get_engine, session_scope

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def database_url():
    server = None
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pgserver = pytest.importorskip("pgserver", reason="needs pgserver or TEST_DATABASE_URL")
        from scripts.dev_db import asyncpg_url

        server = pgserver.get_server(tempfile.mkdtemp(prefix="nd-pg-"), cleanup_mode="delete")
        url = asyncpg_url(server)
    os.environ["DATABASE_URL"] = url
    get_settings.cache_clear()
    get_engine.cache_clear()
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, check=True, env=os.environ
    )
    yield url
    if server:
        server.cleanup()


@pytest.fixture
async def db(database_url):
    """A clean database for one test."""
    async with session_scope() as session:
        await session.execute(
            text(
                "TRUNCATE sources, articles, chunks, deck_jobs, deck_citations, llm_calls "
                "RESTART IDENTITY CASCADE"
            )
        )
    yield
