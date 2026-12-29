"""Alembic setup: finds our tables and the database URL from the app settings."""

from sqlalchemy import create_engine, pool

from alembic import context
from app.config import settings
from app.db import models  # noqa: F401  (importing registers the tables)
from app.db.base import Base

target_metadata = Base.metadata


def get_url() -> str:
    if not settings.database_url:
        raise SystemExit("DATABASE_URL is empty. Set it in .env first.")
    return settings.database_url


def run_migrations_offline() -> None:
    """Print the SQL instead of running it."""
    context.configure(
        url=get_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(get_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
