"""Database connection. Routes ask for a session with `DbSession`."""

from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

from app.config import settings


@lru_cache
def get_engine() -> Engine:
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is empty. Set it in .env.")
    return create_engine(settings.database_url, pool_pre_ping=True)


def get_db() -> Iterator[Session]:
    """One session per request. It is closed automatically afterwards."""
    with Session(get_engine()) as session:
        yield session


DbSession = Annotated[Session, Depends(get_db)]
