"""Async SQLAlchemy engine/session setup for the telemetry store."""

from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings


class Base(DeclarativeBase):
    pass


settings = get_settings()

_connect_args = {}
if settings.database_url.startswith("sqlite"):
    # Allow the connection to be shared across the async event loop threads
    # that aiosqlite uses internally.
    _connect_args = {"check_same_thread": False}

engine = create_async_engine(
    settings.database_url,
    connect_args=_connect_args,
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


def _ensure_sqlite_request_log_columns(sync_conn) -> None:
    """SQLite's create_all won't ADD columns to an existing table. Patch in
    any RequestLog columns that were introduced after the local DB file was
    first created, so schema upgrades don't require deleting the file."""
    if not settings.database_url.startswith("sqlite"):
        return

    from sqlalchemy import inspect, text

    inspector = inspect(sync_conn)
    if "request_logs" not in inspector.get_table_names():
        return

    existing = {col["name"] for col in inspector.get_columns("request_logs")}
    # Keep in sync with app.models.RequestLog nullable columns added after
    # the initial schema. Types are SQLite-friendly approximations.
    additions = {
        "optimization_mode": "VARCHAR(16)",
        "optimization_techniques": "VARCHAR(256)",
        "tokens_before_optimization": "INTEGER",
        "tokens_after_optimization": "INTEGER",
        "tokens_saved": "INTEGER",
        "cost_saved_usd": "FLOAT",
        "optimized_messages": "JSON",
    }
    for name, sql_type in additions.items():
        if name not in existing:
            sync_conn.execute(text(f"ALTER TABLE request_logs ADD COLUMN {name} {sql_type}"))


async def init_db() -> None:
    """Create tables on startup. For production, prefer Alembic migrations."""
    from app import models  # noqa: F401  (ensure models are registered)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_ensure_sqlite_request_log_columns)


async def get_session() -> AsyncIterator[AsyncSession]:
    async with AsyncSessionLocal() as session:
        yield session
