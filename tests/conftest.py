import os

os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./test_efficiency_resolver.db")
os.environ.setdefault("PROXY_API_KEYS", "test_tenant:sk-proxy-test-123")

import pytest
from sqlalchemy import delete

from app.db import AsyncSessionLocal, engine, init_db
from app.models import RequestLog


@pytest.fixture(autouse=True)
async def _prepare_db():
    await init_db()
    async with AsyncSessionLocal() as session:
        await session.execute(delete(RequestLog))
        await session.commit()
    yield


@pytest.fixture(scope="session", autouse=True)
def _dispose_engine_at_end():
    yield
    db_path = "./test_efficiency_resolver.db"
    if os.path.exists(db_path):
        try:
            os.remove(db_path)
        except OSError:
            pass
