"""The migration is exercised for real: the `db` fixture runs `alembic upgrade head`."""

from sqlalchemy import text

from app.db.session import get_engine, session_scope


async def test_migration_creates_hnsw_index(db):
    async with session_scope() as session:
        definition = await session.scalar(
            text("SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_chunks_embedding_hnsw'")
        )
    assert "USING hnsw" in definition
    assert "vector_cosine_ops" in definition


async def test_models_match_migration(db):
    """Autogenerate finds nothing to add or drop, so models and migration agree."""
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from app.db.models import Base

    async with get_engine().connect() as connection:
        diff = await connection.run_sync(
            lambda sync: compare_metadata(MigrationContext.configure(sync), Base.metadata)
        )
    assert diff == []
