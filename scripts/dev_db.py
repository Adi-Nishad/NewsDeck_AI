"""Run an embedded Postgres + pgvector for local development, without Docker.

    python scripts/dev_db.py

Data lives in .devdb/. Copy the printed DATABASE_URL into .env. Stop with Ctrl+C.
"""

import signal
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pgserver

DATA_DIR = Path(__file__).resolve().parent.parent / ".devdb"


def asyncpg_url(server) -> str:
    """Convert pgserver's libpq URI (a Unix socket or TCP) to a SQLAlchemy asyncpg URL."""
    parts = urlsplit(server.get_uri())
    host = parse_qs(parts.query).get("host")
    if host:
        return f"postgresql+asyncpg://postgres@/postgres?host={host[0]}"
    return f"postgresql+asyncpg://postgres@{parts.hostname}:{parts.port}/postgres"


if __name__ == "__main__":
    db = pgserver.get_server(DATA_DIR)
    print(f"DATABASE_URL={asyncpg_url(db)}", flush=True)
    try:
        signal.pause()
    except KeyboardInterrupt:
        # db.cleanup() leaves Postgres up if an earlier run was killed, so stop it directly.
        pgserver.pg_ctl(["-m", "fast", "stop"], pgdata=DATA_DIR)
